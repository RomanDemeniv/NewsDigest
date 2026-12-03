"""Сбор новостей NewsDigest с сохранением происхождения и метаданных.

Модуль связывает ``source_config`` и ``rss_collector`` и собирает каждую
ленту отдельно, поэтому каждая публикация однозначно связана со своим
``source_id`` из ``config/sources.yaml`` — без сопоставления по свободному
тексту ``NewsItem.source``.

Два разных понятия независимости
--------------------------------
1. **Техническая независимость ленты.** Два ``source_id`` с одинаковым
   ``feed_url`` — это одна и та же лента, скачанная один раз. Второй
   источник помечается ``duplicate_of``, публикаций не получает и не
   считается независимым: свойство :attr:`SourceResult.has_unique_feed`
   возвращает ``False``.
2. **Общий источник информации.** Два ``source_id`` с одинаковым
   ``independence_group`` могут публиковать разные материалы, но происходят
   из одного информационного центра (например, обе ленты EIA). Их нельзя
   автоматически считать независимыми подтверждениями одного события —
   свойство :meth:`SourceResult.shares_information_group` показывает такую
   связь.

Обратное неверно: разные ``independence_group`` **не доказывают**, что
конкретные публикации независимы. Совпадение ссылок лишь делает публикации
кандидатами на перекрёстную проверку (:meth:`PipelineResult.duplicate_links`),
и окончательное решение принимается на следующих этапах.

На этом этапе ничего не удаляется и не объединяется: публикации из разных
лент сохраняются все, даже если ссылки совпадают.

Пример::

    from src.news_pipeline import collect_news

    result = collect_news("config/sources.yaml")
    for source_id, batch in result.results.items():
        print(source_id, batch.independence_group, len(batch.items))
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import httpx

from .rss_collector import DEFAULT_TIMEOUT, FeedError, NewsItem, collect_feed
from .source_config import get_enabled_sources, load_sources_config

__all__ = [
    "PipelineResult",
    "SourceFailure",
    "SourceResult",
    "collect_by_source",
    "collect_news",
]


@dataclass(slots=True)
class SourceResult:
    """Результат сбора одной ленты вместе с метаданными источника.

    Метаданные (``independence_group``, ``dedupe_group``, ``topics``,
    ``tier``, ``reliability``) переносятся из конфигурации как есть —
    ничего не пересчитывается и не выводится заново.

    Атрибуты:
        source_id: Идентификатор источника из ``sources.yaml``.
        source_name: Человеческое название источника.
        feed_url: Адрес ленты, с которого собирались данные.
        items: Публикации этой ленты. Для технического дубликата по
            ``feed_url`` список пуст — данные находятся в первом
            результате с тем же адресом.
        independence_group: Группа общего источника информации. Совпадение
            группы означает общее происхождение, а не независимость.
        dedupe_group: Группа для будущей склейки перепечаток.
        topics: Темы источника из конфигурации.
        tier: Приоритет источника (1 — первичный, 4 — агрегатор).
        reliability: Качественная оценка надёжности из конфигурации.
        error: Текст ошибки, если сбор не удался, иначе ``None``.
        error_type: Имя класса исключения (``FeedFetchError`` и т.п.).
        duplicate_of: ``source_id`` первого источника с таким же
            ``feed_url``. ``None`` означает, что адрес уникален.
    """

    source_id: str
    source_name: str | None
    feed_url: str
    items: list[NewsItem]
    # Метаданные из конфигурации — без пересчёта.
    independence_group: str | None = None
    dedupe_group: str | None = None
    topics: list[str] = field(default_factory=list)
    tier: int | None = None
    reliability: str | None = None
    # Результат сбора.
    error: str | None = None
    error_type: str | None = None
    duplicate_of: str | None = None

    @property
    def ok(self) -> bool:
        """Источник обработан без ошибки и владеет своими данными."""
        return self.error is None and self.duplicate_of is None

    @property
    def is_technical_duplicate(self) -> bool:
        """``True``, если такой ``feed_url`` уже встречался в этом проходе.

        Это **техническая** характеристика загрузки, а не оценка
        достоверности: она не говорит ничего о содержании публикаций.
        """
        return self.duplicate_of is not None

    @property
    def has_unique_feed(self) -> bool:
        """``True``, если у источника собственный ``feed_url``.

        Только это и означает «техническая независимость ленты».
        Свойство не утверждает, что публикации источника независимы от
        других: для этого есть :attr:`independence_group`.
        """
        return self.duplicate_of is None

    def shares_information_group(self, other: "SourceResult") -> bool:
        """Принадлежат ли источники одной информационной группе.

        ``True`` означает общий источник информации (например, две ленты
        одного агентства). Это **не** дубликат ленты и **не** независимое
        подтверждение — публикации при этом не удаляются.
        """
        return (
            bool(self.independence_group)
            and self.independence_group == other.independence_group
        )


@dataclass(slots=True)
class SourceFailure:
    """Краткое представление ошибки источника (совместимость).

    Используется свойством :attr:`PipelineResult.errors`.
    """

    source_id: str | None
    name: str | None
    url: str
    error_type: str
    message: str


@dataclass(slots=True)
class PipelineResult:
    """Итог одного запуска сбора.

    Атрибуты:
        results: Результаты по источникам в порядке конфигурации.
            Ключ — ``source_id``. Основной способ узнать происхождение
            публикации и её метаданные.

    Свойства:
        items: **Плоский объединённый список** публикаций всех источников.
            Оставлен для совместимости. Происхождение здесь потеряно:
            у ``NewsItem`` нет ``source_id``. Для анализа используйте
            :attr:`results`.
        errors: Ошибки по источникам в виде :class:`SourceFailure`.
        enabled_sources: Сколько источников было включено.
        sources_ok: Сколько источников обработано без ошибок (технические
            дубликаты сюда не входят).
        sources_failed: Сколько источников завершилось ошибкой.
        technical_duplicates: Источники с повторяющимся ``feed_url``.
    """

    results: dict[str, SourceResult] = field(default_factory=dict)

    @property
    def items(self) -> list[NewsItem]:
        """Плоский список публикаций всех источников (без происхождения)."""
        merged: list[NewsItem] = []
        for batch in self.results.values():
            merged.extend(batch.items)
        return merged

    @property
    def errors(self) -> list[SourceFailure]:
        """Ошибки источников в старом формате."""
        return [
            SourceFailure(
                source_id=batch.source_id,
                name=batch.source_name,
                url=batch.feed_url,
                error_type=batch.error_type or "Error",
                message=batch.error or "",
            )
            for batch in self.results.values()
            if batch.error is not None
        ]

    @property
    def enabled_sources(self) -> int:
        """Сколько источников было включено в конфигурации."""
        return len(self.results)

    @property
    def sources_ok(self) -> int:
        """Сколько источников обработано без ошибок."""
        return sum(1 for batch in self.results.values() if batch.ok)

    @property
    def sources_failed(self) -> int:
        """Сколько источников завершилось ошибкой."""
        return sum(1 for batch in self.results.values() if batch.error is not None)

    @property
    def technical_duplicates(self) -> list[SourceResult]:
        """Источники с повторяющимся ``feed_url`` (не независимые ленты)."""
        return [
            batch for batch in self.results.values() if batch.is_technical_duplicate
        ]

    def independence_groups(self) -> dict[str | None, list[str]]:
        """Сгруппировать ``source_id`` по ``independence_group``.

        Одна группа — общий источник информации. Ключ ``None`` означает,
        что группа не задана (в валидной конфигурации такого быть не должно).
        """
        groups: dict[str | None, list[str]] = {}
        for source_id, batch in self.results.items():
            groups.setdefault(batch.independence_group, []).append(source_id)
        return groups

    def same_group_sources(self, source_id: str) -> list[str]:
        """Другие источники той же информационной группы.

        Пустой список означает, что у источника нет «родственников» по
        группе. Наличие родственников — повод не считать их подтверждения
        независимыми, но не повод удалять их публикации.
        """
        group = self.results[source_id].independence_group
        if not group:
            return []
        return [
            other_id
            for other_id, batch in self.results.items()
            if other_id != source_id and batch.independence_group == group
        ]

    def duplicate_links(self) -> dict[str, list[str]]:
        """Ссылки, встречающиеся более чем в одном источнике.

        Возвращает словарь ``link -> [source_id, ...]``. Это **кандидаты**
        на перекрёстную проверку, а не доказательство независимости:
        источники одной ``independence_group`` могут пересказывать один
        и тот же пресс-релиз, а источники разных групп — тоже.
        """
        by_link: dict[str, list[str]] = {}
        for source_id, batch in self.results.items():
            for item in batch.items:
                by_link.setdefault(item.link, []).append(source_id)
        return {link: ids for link, ids in by_link.items() if len(ids) > 1}


def _make_result(
    source: dict,
    items: list[NewsItem],
    *,
    error: str | None = None,
    error_type: str | None = None,
    duplicate_of: str | None = None,
) -> SourceResult:
    """Собрать :class:`SourceResult`, перенеся метаданные из конфигурации."""
    return SourceResult(
        source_id=source["id"],
        source_name=source.get("name"),
        feed_url=source["feed_url"],
        items=items,
        independence_group=source.get("independence_group"),
        dedupe_group=source.get("dedupe_group"),
        topics=list(source.get("topics") or []),
        tier=source.get("tier"),
        reliability=source.get("reliability"),
        error=error,
        error_type=error_type,
        duplicate_of=duplicate_of,
    )


def collect_by_source(
    sources: list[dict],
    max_entries: int = 100,
    window_hours: float = 48,
) -> dict[str, SourceResult]:
    """Собрать каждую ленту отдельно, сохранив происхождение и метаданные.

    Аргументы:
        sources: Список источников из
            :func:`~src.source_config.get_enabled_sources`.
        max_entries: Лимит публикаций с одной ленты.
        window_hours: Окно публикации в часах, одинаковое для всех лент.

    Возвращает:
        Словарь ``source_id -> SourceResult`` в порядке конфигурации.

    Поведение при совпадении ``feed_url``:
        Лента скачивается **один раз**. Первый источник получает
        публикации, каждый следующий — пустой список и
        ``duplicate_of=<source_id первого>``. Метаданные дубликата при этом
        сохраняются: он по-прежнему принадлежит своей
        ``independence_group``, просто его лента технически совпала.

    Исключения:
        FeedError не пробрасывается: ошибка ленты сохраняется в
        ``SourceResult.error`` и не прерывает сбор остальных источников.
    """
    if not sources:
        return {}

    # Одно опорное время на весь проход: иначе окно у разных лент
    # считалось бы от слегка разных «сейчас».
    reference_now = datetime.now(timezone.utc)

    results: dict[str, SourceResult] = {}
    first_source_by_url: dict[str, str] = {}

    # Один клиент на проход: соединения и TLS переиспользуются.
    with httpx.Client(timeout=DEFAULT_TIMEOUT, follow_redirects=True) as client:
        for source in sources:
            feed_url = source["feed_url"]
            known_source_id = first_source_by_url.get(feed_url)

            if known_source_id is not None:
                # Тот же адрес уже обработан: не скачиваем повторно
                # и не выдаём копию публикаций за независимые данные.
                results[source["id"]] = _make_result(
                    source, [], duplicate_of=known_source_id
                )
                continue

            first_source_by_url[feed_url] = source["id"]

            try:
                items = collect_feed(
                    feed_url,
                    client=client,
                    max_entries=max_entries,
                    window_hours=window_hours,
                    now=reference_now,
                )
            except FeedError as exc:
                results[source["id"]] = _make_result(
                    source, [], error=str(exc), error_type=type(exc).__name__
                )
                continue

            results[source["id"]] = _make_result(source, items)

    return results


def collect_news(
    config_path: str | Path,
    max_entries: int = 100,
    window_hours: float = 48,
) -> PipelineResult:
    """Собрать новости по всем включённым источникам конфигурации.

    Аргументы:
        config_path: Путь к ``sources.yaml``.
        max_entries: Лимит публикаций с одной ленты.
        window_hours: Окно публикации в часах.

    Возвращает:
        :class:`PipelineResult` с результатами и метаданными по источникам.

    Исключения:
        SourceConfigError: файл не найден, YAML битый или конфигурация
            не прошла проверку. Ошибка передаётся вызывающему коду как есть.
    """
    config = load_sources_config(config_path)
    sources = get_enabled_sources(config)
    return PipelineResult(
        results=collect_by_source(
            sources,
            max_entries=max_entries,
            window_hours=window_hours,
        )
    )
