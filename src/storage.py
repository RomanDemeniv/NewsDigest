"""Долговременное хранение публикаций NewsDigest в JSON.

Одна дата сбора — один файл: ``data/processed/publications_YYYY-MM-DD.json``.
Несколько запусков за день дописывают новые публикации в тот же файл.

Формат файла::

    {
      "schema_version": 1,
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
  без даты, при равенстве — по ``publication_id``.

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
SCHEMA_VERSION = 1

#: Каталог хранения по умолчанию (относительно корня проекта).
DEFAULT_DIRECTORY = Path("data/processed")

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

#: Все поля Publication — ровно их и ждём в JSON.
_FIELD_NAMES: tuple[str, ...] = tuple(field.name for field in fields(Publication))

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


def _publication_from_dict(data: Any, index: int) -> Publication:
    """Собрать Publication из словаря с проверкой структуры."""
    if not isinstance(data, dict):
        raise StorageError(
            f"publications[{index}]: ожидался объект, получено {type(data).__name__}"
        )

    missing = [name for name in _FIELD_NAMES if name not in data]
    if missing:
        raise StorageError(
            f"publications[{index}]: отсутствуют поля {', '.join(missing)}"
        )
    unknown = [name for name in data if name not in _FIELD_NAMES]
    if unknown:
        raise StorageError(
            f"publications[{index}]: неизвестные поля {', '.join(sorted(unknown))}"
        )

    for field in _REQUIRED_TEXT:
        _require_text(data[field], field, index)
    for field in _OPTIONAL_TEXT:
        _optional_text(data[field], field, index)

    tier = data["tier"]
    if tier is not None and (isinstance(tier, bool) or not isinstance(tier, int)):
        raise StorageError(
            f"publications[{index}], поле 'tier': ожидалось целое число или None, "
            f"получено {tier!r}"
        )

    topics = data["topics"]
    if not isinstance(topics, list) or any(
        not isinstance(topic, str) for topic in topics
    ):
        raise StorageError(
            f"publications[{index}], поле 'topics': ожидался список строк, "
            f"получено {topics!r}"
        )

    return Publication(
        publication_id=data["publication_id"],
        source_id=data["source_id"],
        source_name=data["source_name"],
        feed_url=data["feed_url"],
        independence_group=data["independence_group"],
        dedupe_group=data["dedupe_group"],
        topics=list(topics),
        tier=tier,
        reliability=data["reliability"],
        title=data["title"],
        link=data["link"],
        normalized_link=data["normalized_link"],
        summary=data["summary"],
        published=data["published"],
        collected_at=data["collected_at"],
    )


def _parse_payload(payload: Any, path: Path) -> list[Publication]:
    """Разобрать и проверить содержимое файла целиком."""
    if not isinstance(payload, dict):
        raise StorageError(
            f"{path}: ожидался объект верхнего уровня, "
            f"получено {type(payload).__name__}"
        )

    version = payload.get("schema_version")
    if version != SCHEMA_VERSION:
        raise StorageError(
            f"{path}: неподдерживаемая версия схемы {version!r}, "
            f"ожидалась {SCHEMA_VERSION}"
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
        _publication_from_dict(item, index)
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
