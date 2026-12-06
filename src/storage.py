"""Долговременное хранение публикаций NewsDigest в JSON.

Одна дата сбора — один файл: ``data/processed/publications_YYYY-MM-DD.json``.
Несколько запусков за день дописывают новые публикации в тот же файл.

Формат файла::

    {
      "schema_version": 2,
      "publications": [
        {"publication_id": "...", "source_id": "...", ...}
      ]
    }

Свойства:

* UTF-8 без экранирования кириллицы (``ensure_ascii=False``);
* сериализация берётся из :meth:`Publication.to_dict`, без дублирования;
* запись атомарная: данные пишутся во временный файл в том же каталоге и
  подменяют основной только после успешной записи;
* повторное сохранение публикации с тем же ``publication_id`` игнорируется;
* порядок детерминирован: сначала публикации с датой (новые сверху), затем
  без даты, при равенстве — по ``publication_id``;
* файлы версии 1 читаются: поля активного поиска получают значения по
  умолчанию, миграция не требуется.

Пример::

    from src.storage import append_publications, publications_path

    path = publications_path("2026-12-03")
    append_publications(path, publications)
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import fields
from datetime import date
from pathlib import Path
from typing import Any, Iterable

from .publication import Publication

__all__ = [
    "DEFAULT_DIRECTORY",
    "SCHEMA_VERSION",
    "StorageError",
    "append_publications",
    "load_publications",
    "publications_path",
    "save_publications",
]

#: Версия формата файла. Меняется при несовместимом изменении структуры.
#:
#: * 1 — исходная схема: публикации только из RSS;
#: * 2 — добавлены ``origin``, ``search_topic``, ``authority``,
#:   ``rerank_score`` и ``description_source`` (активный поиск);
#: * 3 — добавлены ``source_domain`` и ``source_metadata``: домен источника
#:   по адресу и исходные метаданные поиска.
#:
#: Файлы версий 1 и 2 по-прежнему читаются: добавленные поля необязательны и
#: получают значения по умолчанию.
SCHEMA_VERSION = 3

#: Версии формата, которые умеет читать загрузчик.
SUPPORTED_SCHEMA_VERSIONS = frozenset({1, 2, 3})

#: Каталог хранения по умолчанию (относительно корня проекта).
DEFAULT_DIRECTORY = Path("data/processed")

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

#: Все поля Publication — ровно их и ждём в JSON.
_FIELD_NAMES: tuple[str, ...] = tuple(field.name for field in fields(Publication))

#: Поля, добавленные в версии 2: в файлах версии 1 их нет.
_ADDED_IN_V2: tuple[str, ...] = (
    "origin",
    "search_topic",
    "authority",
    "rerank_score",
    "description_source",
)

#: Значения по умолчанию для полей, которых нет в файлах версии 1.
_V2_DEFAULTS: dict[str, Any] = {
    "origin": "rss",
    "search_topic": None,
    "authority": None,
    "rerank_score": None,
    "description_source": None,
}

#: Поля, добавленные в версии 3: в файлах версий 1 и 2 их нет.
_ADDED_IN_V3: tuple[str, ...] = (
    "source_domain",
    "source_metadata",
)

#: Значения по умолчанию для полей версии 3.
_V3_DEFAULTS: dict[str, Any] = {
    "source_domain": None,
    "source_metadata": None,
}

_ALLOWED_ORIGINS = frozenset({"rss", "search"})

#: Поля, которые обязаны быть непустыми строками.
_REQUIRED_TEXT = (
    "publication_id",
    "source_id",
    "feed_url",
    "title",
    "link",
    "normalized_link",
    "collected_at",
)

#: Поля, которые могут быть строкой или None.
_OPTIONAL_TEXT = (
    "source_name",
    "independence_group",
    "dedupe_group",
    "reliability",
    "summary",
    "published",
)


class StorageError(Exception):
    """Ошибка чтения или записи хранилища публикаций."""


def publications_path(day: str, directory: str | Path = DEFAULT_DIRECTORY) -> Path:
    """Путь к файлу публикаций за конкретную дату сбора.

    Аргументы:
        day: Дата в формате ``YYYY-MM-DD``.
        directory: Каталог хранения.

    Исключения:
        ValueError: дата задана не в формате ``YYYY-MM-DD``.
    """
    if not isinstance(day, str) or not _DATE_RE.match(day):
        raise ValueError(f"Дата должна быть в формате YYYY-MM-DD, получено {day!r}")
    try:
        # Проверяем не только формат, но и календарную корректность:
        # 2026-13-01 выглядит как дата, но ею не является.
        date.fromisoformat(day)
    except ValueError as exc:
        raise ValueError(f"Некорректная дата {day!r}: {exc}") from exc
    return Path(directory) / f"publications_{day}.json"


def _require_text(value: Any, field: str, index: int) -> str:
    """Проверить обязательное текстовое поле записи."""
    if not isinstance(value, str) or not value.strip():
        raise StorageError(
            f"publications[{index}], поле {field!r}: ожидалась непустая строка, "
            f"получено {value!r}"
        )
    return value


def _optional_text(value: Any, field: str, index: int) -> str | None:
    """Проверить необязательное текстовое поле записи."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise StorageError(
            f"publications[{index}], поле {field!r}: ожидалась строка или None, "
            f"получено {value!r}"
        )
    return value


def _publication_from_dict(data: Any, index: int, version: int = SCHEMA_VERSION) -> Publication:
    """Собрать Publication из словаря с проверкой структуры.

    Файлы версии 1 не содержат полей активного поиска, файлы версий 1–2 —
    полей домена и исходных метаданных: они заполняются значениями по
    умолчанию (``origin="rss"``, ``source_domain=None``), поэтому старые
    выпуски читаются без миграции.
    """
    if not isinstance(data, dict):
        raise StorageError(
            f"publications[{index}]: ожидался объект, получено {type(data).__name__}"
        )

    record = dict(data)
    if version == 1:
        for name in _ADDED_IN_V2:
            record.setdefault(name, _V2_DEFAULTS[name])
    if version <= 2:
        for name in _ADDED_IN_V3:
            record.setdefault(name, _V3_DEFAULTS[name])

    missing = [name for name in _FIELD_NAMES if name not in record]
    if missing:
        raise StorageError(
            f"publications[{index}]: отсутствуют поля {', '.join(missing)}"
        )
    unknown = [name for name in record if name not in _FIELD_NAMES]
    if unknown:
        raise StorageError(
            f"publications[{index}]: неизвестные поля {', '.join(sorted(unknown))}"
        )

    for field in _REQUIRED_TEXT:
        _require_text(record[field], field, index)
    for field in _OPTIONAL_TEXT:
        _optional_text(record[field], field, index)

    tier = record["tier"]
    if tier is not None and (isinstance(tier, bool) or not isinstance(tier, int)):
        raise StorageError(
            f"publications[{index}], поле 'tier': ожидалось целое число или None, "
            f"получено {tier!r}"
        )

    topics = record["topics"]
    if not isinstance(topics, list) or any(
        not isinstance(topic, str) for topic in topics
    ):
        raise StorageError(
            f"publications[{index}], поле 'topics': ожидался список строк, "
            f"получено {topics!r}"
        )

    origin = record["origin"]
    if origin not in _ALLOWED_ORIGINS:
        raise StorageError(
            f"publications[{index}], поле 'origin': ожидалось одно из "
            f"{sorted(_ALLOWED_ORIGINS)}, получено {origin!r}"
        )

    search_topic = _optional_text(record["search_topic"], "search_topic", index)

    authority = record["authority"]
    if authority is not None and (
        isinstance(authority, bool) or not isinstance(authority, int)
    ):
        raise StorageError(
            f"publications[{index}], поле 'authority': ожидалось целое число "
            f"или None, получено {authority!r}"
        )

    rerank_score = record["rerank_score"]
    if rerank_score is not None and (
        isinstance(rerank_score, bool) or not isinstance(rerank_score, (int, float))
    ):
        raise StorageError(
            f"publications[{index}], поле 'rerank_score': ожидалось число "
            f"или None, получено {rerank_score!r}"
        )

    description_source = _optional_text(
        record["description_source"], "description_source", index
    )

    source_domain = _optional_text(record["source_domain"], "source_domain", index)
    source_metadata = record["source_metadata"]
    if source_metadata is not None and not isinstance(source_metadata, dict):
        raise StorageError(
            f"publications[{index}], поле 'source_metadata': ожидался объект "
            f"или None, получено {type(source_metadata).__name__}"
        )
    if isinstance(source_metadata, dict):
        # Исходные метаданные поиска — JSON-объект: значения должны быть
        # сериализуемыми, иначе файл не запишется.
        for key in source_metadata:
            if not isinstance(key, str):
                raise StorageError(
                    f"publications[{index}], поле 'source_metadata': "
                    f"ключи должны быть строками, получено {key!r}"
                )
        source_metadata = dict(source_metadata)

    return Publication(
        publication_id=record["publication_id"],
        source_id=record["source_id"],
        source_name=record["source_name"],
        feed_url=record["feed_url"],
        independence_group=record["independence_group"],
        dedupe_group=record["dedupe_group"],
        topics=list(topics),
        tier=tier,
        reliability=record["reliability"],
        title=record["title"],
        link=record["link"],
        normalized_link=record["normalized_link"],
        summary=record["summary"],
        published=record["published"],
        collected_at=record["collected_at"],
        origin=origin,
        search_topic=search_topic,
        authority=authority,
        rerank_score=float(rerank_score) if rerank_score is not None else None,
        description_source=description_source,
        source_domain=source_domain,
        source_metadata=source_metadata,
    )


def _parse_payload(payload: Any, path: Path) -> list[Publication]:
    """Разобрать и проверить содержимое файла целиком."""
    if not isinstance(payload, dict):
        raise StorageError(
            f"{path}: ожидался объект верхнего уровня, "
            f"получено {type(payload).__name__}"
        )

    version = payload.get("schema_version")
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        supported = ", ".join(str(item) for item in sorted(SUPPORTED_SCHEMA_VERSIONS))
        raise StorageError(
            f"{path}: неподдерживаемая версия схемы {version!r}, "
            f"ожидалась одна из {supported}"
        )

    if "publications" not in payload:
        raise StorageError(f"{path}: отсутствует поле 'publications'")

    raw_publications = payload["publications"]
    if not isinstance(raw_publications, list):
        raise StorageError(
            f"{path}: поле 'publications' должно быть списком, "
            f"получено {type(raw_publications).__name__}"
        )

    return [
        _publication_from_dict(item, index, version)
        for index, item in enumerate(raw_publications)
    ]


def _sort_publications(publications: Iterable[Publication]) -> list[Publication]:
    """Детерминированный порядок и удаление повторов по publication_id.

    Сначала публикации с датой (новые сверху), затем без даты. При равной
    дате порядок задаёт ``publication_id``, поэтому результат не зависит от
    порядка добавления.
    """
    seen: set[str] = set()
    unique: list[Publication] = []
    for publication in publications:
        if not isinstance(publication, Publication):
            raise StorageError(
                f"Ожидался Publication, получено {type(publication).__name__}"
            )
        if publication.publication_id in seen:
            continue
        seen.add(publication.publication_id)
        unique.append(publication)

    dated = [item for item in unique if item.published]
    undated = [item for item in unique if not item.published]

    dated.sort(key=lambda item: (item.published, item.publication_id), reverse=True)
    undated.sort(key=lambda item: item.publication_id)
    return dated + undated


def _write_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Записать JSON атомарно: временный файл, затем замена основного."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise StorageError(f"Не удалось создать каталог {path.parent}: {exc}") from exc

    tmp_path: Path | None = None
    try:
        descriptor, tmp_name = tempfile.mkstemp(
            prefix=f"{path.name}.", suffix=".tmp", dir=path.parent
        )
        tmp_path = Path(tmp_name)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    except OSError as exc:
        raise StorageError(f"Не удалось записать {path}: {exc}") from exc
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def save_publications(path: str | Path, publications: Iterable[Publication]) -> Path:
    """Полностью сохранить набор публикаций в файл.

    Существующий файл заменяется атомарно: при ошибке записи старые данные
    остаются нетронутыми.

    Аргументы:
        path: Путь к JSON-файлу.
        publications: Публикации для сохранения. Повторы по
            ``publication_id`` игнорируются.

    Возвращает:
        Путь к записанному файлу.

    Исключения:
        StorageError: не удалось создать каталог, записать или заменить файл.
    """
    target = Path(path)
    ordered = _sort_publications(publications)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "publications": [item.to_dict() for item in ordered],
    }
    _write_atomic(target, payload)
    return target


def load_publications(path: str | Path) -> list[Publication]:
    """Прочитать публикации из файла.

    Отсутствующий файл — это пустое хранилище, а не ошибка.

    Аргументы:
        path: Путь к JSON-файлу.

    Возвращает:
        Список публикаций в детерминированном порядке.

    Исключения:
        StorageError: файл не читается, JSON повреждён или структура
            не соответствует схеме.
    """
    target = Path(path)
    if not target.exists():
        return []

    try:
        # utf-8-sig терпит BOM, который может появиться после ручного
        # редактирования файла в Windows-редакторе.
        text = target.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise StorageError(f"Не удалось прочитать {target}: {exc}") from exc

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise StorageError(
            f"{target}: некорректный JSON — {exc.msg} (строка {exc.lineno})"
        ) from exc

    return _parse_payload(payload, target)


def append_publications(
    path: str | Path, publications: Iterable[Publication]
) -> list[Publication]:
    """Добавить публикации к уже накопленным за эту дату.

    Публикации с уже сохранённым ``publication_id`` пропускаются, поэтому
    повторный запуск за день безопасен.

    Аргументы:
        path: Путь к JSON-файлу.
        publications: Новые публикации.

    Возвращает:
        Список публикаций, которые действительно были добавлены.

    Исключения:
        StorageError: файл повреждён или записать объединённый набор
            не удалось. Старый файл при ошибке записи не меняется.
    """
    target = Path(path)
    existing = load_publications(target)
    known = {item.publication_id for item in existing}

    added: list[Publication] = []
    for publication in _sort_publications(publications):
        if publication.publication_id in known:
            continue
        known.add(publication.publication_id)
        added.append(publication)

    save_publications(target, existing + added)
    return added
