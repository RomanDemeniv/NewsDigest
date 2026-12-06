"""Сквозной запуск NewsDigest: сбор → публикации → сохранение.

Один запуск делает ровно то, что нужно ежедневному расписанию:

1. загружает ``config/sources.yaml`` (внутри :func:`collect_news`);
2. собирает новости по включённым источникам;
3. превращает результат в список :class:`Publication`;
4. дописывает новые публикации в ``data/processed/publications_YYYY-MM-DD.json``;
5. печатает статистику.

Запуск из корня проекта::

    python -m src.main

Модуль использует уже готовые функции и не дублирует их логику.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .candidate_pool import build_candidate_pool
from .news_pipeline import collect_news
from .publication import Publication, build_publications
from .storage import DEFAULT_DIRECTORY, append_publications, publications_path

__all__ = [
    "CONFIG_PATH",
    "EXIT_ALL_SOURCES_FAILED",
    "EXIT_CRITICAL",
    "SUMMARY_LIMIT",
    "SUMMARY_MARKER",
    "RunStats",
    "format_stats",
    "main",
    "prepare_for_storage",
    "run_collection",
    "truncate_summary",
]

#: Максимальная длина summary в сохраняемом JSON (включая маркер).
SUMMARY_LIMIT = 500

#: Маркер того, что текст был сокращён перед сохранением.
SUMMARY_MARKER = "… [усечено]"

#: Код возврата, когда все источники завершились ошибкой.
EXIT_ALL_SOURCES_FAILED = 1

#: Код возврата при критической ошибке: конфигурация, хранилище, сбой.
EXIT_CRITICAL = 2

#: Путь к конфигурации по умолчанию (относительно корня проекта).
CONFIG_PATH = Path("config/sources.yaml")


@dataclass(frozen=True, slots=True)
class RunStats:
    """Статистика одного запуска.

    Атрибуты:
        path: Файл, в который сохранялись публикации.
        sources_ok: Источников обработано без ошибок.
        sources_failed: Источников завершилось ошибкой.
        collected: Сколько публикаций собрано в этом запуске.
        saved: Сколько публикаций добавлено в хранилище.
        skipped: Сколько публикаций уже были в хранилище.
        coverage: Компактные строки покрытия пула кандидатов: каналы, темы,
            точность дат, исключения и ошибки.
    """

    path: str
    sources_ok: int
    sources_failed: int
    collected: int
    saved: int
    skipped: int
    coverage: tuple[str, ...] = field(default_factory=tuple)


def truncate_summary(
    text: str | None, limit: int = SUMMARY_LIMIT
) -> str | None:
    """Сократить summary для сохранения в публичный JSON.

    Правила:
        * ``None`` и пустая строка возвращаются как есть;
        * текст короче лимита не меняется;
        * длинный текст обрезается по границе слова (если это не отнимает
          больше половины доступного места) и получает маркер
          :data:`SUMMARY_MARKER`;
        * итоговая длина никогда не превышает ``limit``.

    Аргументы:
        text: Исходный текст.
        limit: Предел длины вместе с маркером.

    Возвращает:
        Сокращённый текст или ``None``.
    """
    if text is None:
        return None
    if len(text) <= limit:
        return text

    if limit <= len(SUMMARY_MARKER):
        # Вырожденный случай: места хватает только на маркер.
        return SUMMARY_MARKER[:limit]

    room = limit - len(SUMMARY_MARKER)
    head = text[:room]

    # По возможности не разрываем слово, но не теряем больше половины места.
    space = head.rfind(" ")
    if space >= room // 2:
        head = head[:space]

    return head.rstrip() + SUMMARY_MARKER


def prepare_for_storage(
    publications: Iterable[Publication],
) -> list[Publication]:
    """Подготовить публикации к записи: сократить summary.

    Создаются **новые** объекты через :func:`dataclasses.replace`, поэтому
    исходные публикации сохраняют полный текст для аналитики. Обрезка
    делается только здесь, на границе сохранения: после загрузки из JSON
    полного текста уже не будет.

    Аргументы:
        publications: Публикации из :func:`build_publications`.

    Возвращает:
        Список копий с ограниченным ``summary``.
    """
    return [
        replace(publication, summary=truncate_summary(publication.summary))
        for publication in publications
    ]


def run_collection(
    config_path: str | Path = CONFIG_PATH,
    *,
    directory: str | Path = DEFAULT_DIRECTORY,
    day: str | None = None,
    max_entries: int = 100,
    window_hours: float = 48,
) -> RunStats:
    """Выполнить полный цикл сбора и сохранения публикаций.

    Аргументы:
        config_path: Путь к ``sources.yaml``.
        directory: Каталог хранения (по умолчанию ``data/processed``).
        day: Дата файла в формате ``YYYY-MM-DD``. ``None`` — текущая дата
            в UTC (время сбора в проекте тоже хранится в UTC).
        max_entries: Лимит публикаций с одной ленты.
        window_hours: Окно публикации в часах.

    Возвращает:
        :class:`RunStats` со статистикой запуска.

    Исключения:
        SourceConfigError: конфигурация не найдена или некорректна.
        StorageError: не удалось прочитать или записать хранилище.
    """
    result = collect_news(
        config_path,
        max_entries=max_entries,
        window_hours=window_hours,
    )
    publications = build_publications(result)

    # Единый пул кандидатов: сегодня в нём только RSS, потому что активный
    # поиск в производственном workflow выключен. Пул не ограничен лимитом
    # аналитики и даёт компактную статистику охвата. Подключение поиска —
    # задача следующего этапа, без изменения этой точки.
    pool = build_candidate_pool(publications)
    publications = pool.publications

    # Полный summary остаётся в publications (нужен аналитике в памяти),
    # а в файл уходят копии с сокращённым текстом.
    stored = prepare_for_storage(publications)

    if day is None:
        day = datetime.now(timezone.utc).date().isoformat()

    path = publications_path(day, directory)
    added = append_publications(path, stored)

    return RunStats(
        path=str(path),
        sources_ok=result.sources_ok,
        sources_failed=result.sources_failed,
        collected=len(publications),
        saved=len(added),
        skipped=len(stored) - len(added),
        coverage=tuple(pool.coverage_lines()),
    )


def format_stats(stats: RunStats) -> str:
    """Собрать человекочитаемую сводку запуска."""
    lines = [
        "Сбор завершён.",
        f"Файл: {stats.path}",
        f"Источников обработано: {stats.sources_ok}",
        f"Источников с ошибкой: {stats.sources_failed}",
        f"Публикаций собрано: {stats.collected}",
        f"Сохранено новых: {stats.saved}",
        f"Пропущено (уже были): {stats.skipped}",
    ]
    lines.extend(stats.coverage)
    return "\n".join(lines)


def main() -> int:
    """Точка входа: запуск из командной строки.

    Коды возврата:
        ``0`` — выполнение успешно, независимо от того, были ли новые
            публикации. Пустой день — это не ошибка.
        ``1`` — все источники завершились ошибкой, данных нет.
        ``2`` — критическая ошибка: конфигурация, хранилище или
            непредвиденный сбой.

    Отсутствие новых публикаций не считается сбоем: если ленты
    недоступны, это видно по ``sources_failed``.
    """
    try:
        stats = run_collection(CONFIG_PATH)
    except Exception as exc:  # noqa: BLE001 — точка входа не должна падать трейсбеком
        print(f"Критическая ошибка: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_CRITICAL

    print(format_stats(stats))

    # Ошибка выполнения — только когда не осталось ни одного рабочего
    # источника. Частичные сбои допустимы: данные всё равно сохранены.
    if stats.sources_ok == 0 and stats.sources_failed > 0:
        print("Все источники завершились ошибкой — данных нет.", file=sys.stderr)
        return EXIT_ALL_SOURCES_FAILED

    return 0


if __name__ == "__main__":
    # На Windows консоль может не уметь печатать кириллицу.
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

    raise SystemExit(main())
