"""Загрузка и проверка каталога RSS-источников NewsDigest.

Модуль читает ``config/sources.yaml``, проверяет структуру и значения полей
и возвращает список включённых источников. Сетевых запросов не выполняет.

Пример использования::

    from src.source_config import load_sources_config, get_enabled_sources

    config = load_sources_config("config/sources.yaml")
    for source in get_enabled_sources(config):
        print(source["id"], source["feed_url"])

Справочники значений повторяют документацию из шапки ``sources.yaml``.
Если в конфигурации появится новое значение — сначала обновите справочник
здесь, иначе загрузчик сообщит об ошибке.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

from .themes import LEGACY_TOPICS, TOPIC_CODES

#: Поля, которые обязаны присутствовать у каждого источника.
REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "name",
    "homepage",
    "feed_url",
    "access",
    "country",
    "language",
    "type",
    "topics",
    "tier",
    "independence_group",
    "dedupe_group",
    "reliability",
    "enabled",
    "verify",
)

#: Способы сбора. На этом этапе поддерживается только RSS/Atom.
ALLOWED_ACCESS = frozenset({"rss"})

#: Типы источников из документации ``sources.yaml``.
ALLOWED_TYPES = frozenset(
    {"official_agency", "regulator", "industry_media", "tech_media"}
)

#: Темы выпуска: восемь направлений политики и старые коды.
#:
#: Старые коды (``economy``, ``tech`` и общие с новой схемой) остаются
#: допустимыми, чтобы уже проверенные файлы ``sources.yaml`` читались без
#: переписывания. Новые файлы должны использовать восемь направлений.
ALLOWED_TOPICS = frozenset(TOPIC_CODES) | frozenset(LEGACY_TOPICS)

#: Приоритет источника: 1 — первичный, 4 — агрегатор.
ALLOWED_TIERS = frozenset({1, 2, 3, 4})

#: Качественная оценка надёжности.
ALLOWED_RELIABILITY = frozenset({"high", "medium", "limited"})

#: Статусы проверки ленты.
ALLOWED_VERIFY_STATUS = frozenset({"confirmed", "unverified", "failed"})


class SourceConfigError(ValueError):
    """Ошибка в конфигурации источников.

    Наследуется от ``ValueError``: конфигурация — это данные, переданные
    функции, и вызывающий код вправе ловить обычный ``ValueError``.
    """


def _describe(index: int, source: Any) -> str:
    """Собрать понятное описание места ошибки: номер записи и её id.

    Пример: ``sources[2] (id='cbr_press')``. Если id ещё не прочитан,
    остаётся только номер — этого достаточно, чтобы найти запись глазами.
    """
    if isinstance(source, dict):
        source_id = source.get("id")
        if isinstance(source_id, str) and source_id.strip():
            return f"sources[{index}] (id={source_id!r})"
    return f"sources[{index}]"


def _fail(label: str, field: str, message: str) -> SourceConfigError:
    """Собрать ошибку с указанием источника и проблемного поля."""
    return SourceConfigError(f"{label}, поле {field!r}: {message}")


def _require_text(label: str, source: dict[str, Any], field: str) -> str:
    """Проверить, что поле — непустая строка, и вернуть её."""
    value = source.get(field)
    if not isinstance(value, str) or not value.strip():
        raise _fail(label, field, f"ожидалась непустая строка, получено {value!r}")
    return value.strip()


def _is_http_url(value: str) -> bool:
    """Проверить, что строка — абсолютный адрес http:// или https://."""
    parts = urlsplit(value)
    return parts.scheme in {"http", "https"} and bool(parts.netloc)


def _validate_verify(label: str, source: dict[str, Any]) -> None:
    """Проверить блок ``verify``: словарь с известным статусом проверки."""
    verify = source.get("verify")
    if not isinstance(verify, dict):
        raise _fail(label, "verify", f"ожидался словарь, получено {verify!r}")

    status = verify.get("status")
    if status not in ALLOWED_VERIFY_STATUS:
        allowed = ", ".join(sorted(ALLOWED_VERIFY_STATUS))
        raise _fail(
            label,
            "verify.status",
            f"неизвестный статус {status!r}; допустимо: {allowed}",
        )

    checked_at = verify.get("checked_at")
    if checked_at is not None and (
        not isinstance(checked_at, str) or not checked_at.strip()
    ):
        raise _fail(
            label, "verify.checked_at", f"ожидалась непустая строка, получено {checked_at!r}"
        )

    http_status = verify.get("http_status")
    if http_status is not None and (
        isinstance(http_status, bool) or not isinstance(http_status, int)
    ):
        raise _fail(
            label,
            "verify.http_status",
            f"ожидалось целое число, получено {http_status!r}",
        )


def _validate_source(label: str, source: dict[str, Any]) -> None:
    """Проверить значения полей одного источника."""
    # Обязательные текстовые поля.
    for field in ("name", "homepage", "country", "language"):
        _require_text(label, source, field)

    # Адрес ленты: непустая строка и корректный HTTP(S)-адрес.
    feed_url = _require_text(label, source, "feed_url")
    if not _is_http_url(feed_url):
        raise _fail(
            label,
            "feed_url",
            f"ожидался адрес http:// или https:// с доменом, получено {feed_url!r}",
        )

    # Справочники.
    access = source.get("access")
    if access not in ALLOWED_ACCESS:
        raise _fail(
            label,
            "access",
            f"неизвестное значение {access!r}; допустимо: {sorted(ALLOWED_ACCESS)}",
        )

    source_type = source.get("type")
    if source_type not in ALLOWED_TYPES:
        raise _fail(
            label,
            "type",
            f"неизвестное значение {source_type!r}; допустимо: {sorted(ALLOWED_TYPES)}",
        )

    reliability = source.get("reliability")
    if reliability not in ALLOWED_RELIABILITY:
        raise _fail(
            label,
            "reliability",
            f"неизвестное значение {reliability!r}; "
            f"допустимо: {sorted(ALLOWED_RELIABILITY)}",
        )

    tier = source.get("tier")
    # bool — подтип int, поэтому проверяем его отдельно.
    if isinstance(tier, bool) or not isinstance(tier, int) or tier not in ALLOWED_TIERS:
        raise _fail(
            label, "tier", f"неизвестное значение {tier!r}; допустимо: {sorted(ALLOWED_TIERS)}"
        )

    # Список тем: непустой список известных значений.
    topics = source.get("topics")
    if not isinstance(topics, list) or not topics:
        raise _fail(label, "topics", f"ожидался непустой список, получено {topics!r}")
    for topic in topics:
        if topic not in ALLOWED_TOPICS:
            raise _fail(
                label,
                "topics",
                f"неизвестная тема {topic!r}; допустимо: {sorted(ALLOWED_TOPICS)}",
            )

    # Группы независимости и дедупликации не должны быть пустыми.
    _require_text(label, source, "independence_group")
    _require_text(label, source, "dedupe_group")

    # enabled — строго логическое значение, не строка и не число.
    enabled = source.get("enabled")
    if not isinstance(enabled, bool):
        raise _fail(label, "enabled", f"ожидалось true/false, получено {enabled!r}")

    _validate_verify(label, source)


def load_sources_config(path: str | Path) -> dict[str, Any]:
    """Прочитать YAML-файл конфигурации и вернуть его как словарь.

    Аргументы:
        path: Путь к файлу (строка или ``Path``).

    Возвращает:
        Разобранный словарь верхнего уровня. Проверка структуры здесь
        не выполняется — для этого есть :func:`validate_sources_config`.

    Исключения:
        SourceConfigError: файл не найден, не читается, содержит
            синтаксическую ошибку YAML или верхний уровень — не словарь.
    """
    config_path = Path(path)

    if not config_path.is_file():
        raise SourceConfigError(f"Файл конфигурации не найден: {config_path}")

    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SourceConfigError(
            f"Не удалось прочитать файл конфигурации {config_path}: {exc}"
        ) from exc

    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SourceConfigError(
            f"{config_path}: некорректный YAML — {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise SourceConfigError(
            f"{config_path}: ожидался словарь верхнего уровня, "
            f"получено {type(data).__name__}"
        )

    return data


def validate_sources_config(config: Any) -> None:
    """Проверить структуру и значения конфигурации источников.

    Аргументы:
        config: Результат :func:`load_sources_config`.

    Возвращает:
        ``None``. Функция ничего не возвращает — она либо проходит,
        либо выбрасывает исключение.

    Исключения:
        SourceConfigError: с указанием источника (``sources[N] (id='...')``)
            и проблемного поля.
    """
    if not isinstance(config, dict):
        raise SourceConfigError(
            f"Ожидался словарь конфигурации, получено {type(config).__name__}"
        )

    if "sources" not in config:
        raise SourceConfigError("В конфигурации отсутствует поле 'sources'")

    sources = config["sources"]
    if not isinstance(sources, list):
        raise SourceConfigError(
            f"Поле 'sources' должно быть списком, получено {type(sources).__name__}"
        )
    if not sources:
        raise SourceConfigError("Список 'sources' пуст — нечего собирать")

    seen_ids: dict[str, int] = {}

    for index, source in enumerate(sources):
        label = _describe(index, source)

        if not isinstance(source, dict):
            raise SourceConfigError(
                f"{label}: ожидался словарь источника, получено {type(source).__name__}"
            )

        # Обязательные поля проверяем до значений: так ошибка «нет поля»
        # не маскируется ошибкой «поле пустое».
        for field in REQUIRED_FIELDS:
            if field not in source:
                raise _fail(label, field, "обязательное поле отсутствует")

        source_id = _require_text(label, source, "id")

        if source_id in seen_ids:
            raise _fail(
                label,
                "id",
                f"повторяющийся id {source_id!r}, впервые встречается "
                f"в sources[{seen_ids[source_id]}]",
            )
        seen_ids[source_id] = index

        _validate_source(label, source)


def get_enabled_sources(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Вернуть только включённые источники.

    Конфигурация предварительно проверяется целиком: даже выключенный
    источник с ошибкой должен быть исправлен, иначе он «сломается» в момент
    включения.

    Аргументы:
        config: Результат :func:`load_sources_config`.

    Возвращает:
        Список словарей источников с ``enabled: true`` в порядке файла.

    Исключения:
        SourceConfigError: если конфигурация некорректна.
    """
    validate_sources_config(config)
    return [source for source in config["sources"] if source["enabled"] is True]
