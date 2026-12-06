"""Единый пул кандидатов NewsDigest для последующей аналитики.

Пул собирается из двух каналов:

* RSS — пассивный мониторинг, самостоятельный и не заменяемый поиском;
* активный поиск — дополнение, которое приносит материалы вне лент.

Пул **не** ограничен лимитом аналитики: 18 публикаций — это бюджет промпта
(:data:`src.analytics.DEFAULT_LIMIT`), а не предел сбора. Ограничение
применяется позже, при отборе кандидатов для модели, поэтому здесь
сохраняется всё, что прошло собственные фильтры каналов.

Пул сохраняет происхождение и метки каждой публикации:

* ``origin`` — ``rss`` или ``search``;
* ``search_topic`` и ``topics`` — направление поиска и тематические метки;
* ``published`` — дата в том виде, в каком её дал канал: точное время или
  только день; точность считается отдельно;
* ``source_domain`` и ``source_metadata`` — домен по адресу и исходные
  метаданные поиска.

Тематическое покрытие считается по содержанию (:mod:`src.topic_classifier`),
а не по профилю источника. Это даёт компактную сводку «сколько материалов
пришло по каждому из восьми направлений» без обращения к сети и без
модели.

Пример::

    from src.candidate_pool import build_candidate_pool

    pool = build_candidate_pool(rss_publications, search_result.publications)
    for line in pool.coverage_lines():
        print(line)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from .active_search import PoolMerge, SearchStats, merge_publication_pools
from .publication import (
    DATE_PRECISION_DAY,
    DATE_PRECISION_EXACT,
    DATE_PRECISION_UNKNOWN,
    ORIGIN_RSS,
    Publication,
    date_precision,
)
from .themes import OTHER_TOPIC, TOPIC_CODES, TOPIC_LABELS
from .topic_classifier import TopicHint, classify_publication

__all__ = [
    "CandidatePool",
    "PoolStats",
    "build_candidate_pool",
    "coverage_lines",
]

#: Бюджет промпта аналитики — не предел пула, а напоминание в статистике.
ANALYTICS_PROMPT_LIMIT = 18


@dataclass(slots=True)
class PoolStats:
    """Компактная статистика пула.

    Атрибуты:
        total: Размер пула.
        rss_count: Сколько публикаций пришло из RSS.
        search_count: Сколько публикаций пришло из активного поиска.
        rss_sources: Сколько разных RSS-источников дали публикации.
        search_added: Сколько поисковых публикаций добавлено после сверки
            ссылок с RSS.
        search_duplicates: Сколько поисковых публикаций совпало с RSS.
        queries_planned: Сколько запросов было построено.
        queries_ok: Сколько запросов завершилось без ошибки.
        queries_failed: Сколько запросов завершилось ошибкой.
        by_topic: Число публикаций по темам содержания (8 направлений и
            ``other``).
        themes_covered: Сколько направлений из восьми представлено хотя бы
            одной публикацией.
        date_exact: Публикаций с точным временем.
        date_day: Публикаций, у которых известен только день.
        date_unknown: Публикаций без разбираемой даты.
        excluded_old: Отброшено поиском как слишком старое.
        excluded_duplicate: Отброшено поиском как повтор ссылки.
        excluded_invalid: Отброшено поиском как непригодное.
        excluded_non_news: Отброшено поиском как очевидно неновостная
            страница.
        non_news_reasons: Расшифровка исключённых неновостных страниц.
        errors: Ошибки поиска (без ключа API).
    """

    total: int = 0
    rss_count: int = 0
    search_count: int = 0
    rss_sources: int = 0
    search_added: int = 0
    search_duplicates: int = 0
    queries_planned: int = 0
    queries_ok: int = 0
    queries_failed: int = 0
    by_topic: dict[str, int] = field(default_factory=dict)
    themes_covered: int = 0
    date_exact: int = 0
    date_day: int = 0
    date_unknown: int = 0
    excluded_old: int = 0
    excluded_duplicate: int = 0
    excluded_invalid: int = 0
    excluded_non_news: int = 0
    non_news_reasons: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Статистика обычным словарём."""
        return {
            "total": self.total,
            "rss_count": self.rss_count,
            "search_count": self.search_count,
            "rss_sources": self.rss_sources,
            "search_added": self.search_added,
            "search_duplicates": self.search_duplicates,
            "queries_planned": self.queries_planned,
            "queries_ok": self.queries_ok,
            "queries_failed": self.queries_failed,
            "by_topic": dict(self.by_topic),
            "themes_covered": self.themes_covered,
            "date_exact": self.date_exact,
            "date_day": self.date_day,
            "date_unknown": self.date_unknown,
            "excluded_old": self.excluded_old,
            "excluded_duplicate": self.excluded_duplicate,
            "excluded_invalid": self.excluded_invalid,
            "excluded_non_news": self.excluded_non_news,
            "non_news_reasons": dict(self.non_news_reasons),
            "errors": list(self.errors),
        }


@dataclass(slots=True)
class CandidatePool:
    """Пул кандидатов и его статистика.

    Атрибуты:
        publications: Публикации обоих каналов без лимита аналитики.
        hints: Тема содержания по ``publication_id`` (для аналитики и
            покрытия).
        stats: Компактная статистика.
    """

    publications: list[Publication] = field(default_factory=list)
    hints: dict[str, TopicHint] = field(default_factory=dict)
    stats: PoolStats = field(default_factory=PoolStats)

    def __len__(self) -> int:
        """Размер пула."""
        return len(self.publications)

    def coverage_lines(self) -> list[str]:
        """Компактные строки покрытия для логов и отчётов."""
        return coverage_lines(self.stats)


def _topic_order_key(code: str) -> int:
    """Порядок тем: восемь направлений, затем ``other``."""
    if code in TOPIC_CODES:
        return TOPIC_CODES.index(code)
    return len(TOPIC_CODES)


def _count_dates(publications: Iterable[Publication]) -> tuple[int, int, int]:
    """Посчитать точность дат публикаций."""
    exact = day = unknown = 0
    for publication in publications:
        precision = date_precision(publication.published)
        if precision == DATE_PRECISION_EXACT:
            exact += 1
        elif precision == DATE_PRECISION_DAY:
            day += 1
        elif precision == DATE_PRECISION_UNKNOWN:
            unknown += 1
    return exact, day, unknown


def build_candidate_pool(
    rss_publications: Iterable[Publication],
    search_publications: Iterable[Publication] = (),
    *,
    search_stats: SearchStats | None = None,
) -> CandidatePool:
    """Собрать единый пул кандидатов из RSS и активного поиска.

    RSS-публикации сохраняются все: разные ленты с одной ссылкой — разные
    способы доставки, и их различие описывает ``source_id``. Поисковая
    публикация с уже известной ссылкой отбрасывается в пользу RSS-версии:
    у неё есть метаданные ленты.

    Лимит аналитики здесь не применяется. Темы содержания считаются для
    каждой публикации и сохраняются в :attr:`CandidatePool.hints`, чтобы
    последующий отбор не классифицировал те же материалы повторно.

    Аргументы:
        rss_publications: Публикации пассивного мониторинга.
        search_publications: Публикации активного поиска.
        search_stats: Статистика прогона поиска (для ошибок и исключений).

    Возвращает:
        :class:`CandidatePool`.
    """
    rss = list(rss_publications)
    search = list(search_publications)
    merged: PoolMerge = merge_publication_pools(rss, search)

    hints: dict[str, TopicHint] = {}
    by_topic = {code: 0 for code in TOPIC_CODES}
    by_topic[OTHER_TOPIC] = 0
    for publication in merged.publications:
        hint = classify_publication(publication)
        hints[publication.publication_id] = hint
        by_topic[hint.topic] = by_topic.get(hint.topic, 0) + 1

    exact, day, unknown = _count_dates(merged.publications)
    rss_sources = {
        publication.source_id
        for publication in merged.publications
        if publication.origin == ORIGIN_RSS
    }
    stats = PoolStats(
        total=merged.total,
        rss_count=merged.rss_count,
        search_count=merged.search_count,
        rss_sources=len(rss_sources),
        search_added=merged.search_added,
        search_duplicates=merged.search_dropped,
        by_topic={code: by_topic[code] for code in sorted(by_topic, key=_topic_order_key)},
        themes_covered=sum(1 for code in TOPIC_CODES if by_topic.get(code, 0) > 0),
        date_exact=exact,
        date_day=day,
        date_unknown=unknown,
    )
    if search_stats is not None:
        stats.queries_planned = search_stats.queries_planned
        stats.queries_ok = search_stats.queries_ok
        stats.queries_failed = search_stats.queries_failed
        stats.excluded_old = search_stats.dropped_old
        stats.excluded_duplicate = search_stats.dropped_duplicate
        stats.excluded_invalid = search_stats.dropped_invalid
        stats.excluded_non_news = search_stats.dropped_non_news
        stats.non_news_reasons = dict(search_stats.non_news_reasons)
        stats.errors = list(search_stats.errors)

    return CandidatePool(
        publications=merged.publications,
        hints=hints,
        stats=stats,
    )


def _format_breakdown(values: dict[str, int], labels: dict[str, str]) -> str:
    """Компактная расшифровка счётчиков через ``·``."""
    parts = [
        f"{labels.get(code, code)} {count}"
        for code, count in values.items()
        if count
    ]
    return " · ".join(parts) if parts else "нет"


def coverage_lines(stats: PoolStats) -> list[str]:
    """Человекочитаемые строки покрытия пула.

    Формат рассчитан на лог прогона: несколько коротких строк вместо
    большого отчёта.
    """
    channels = (
        f"RSS {stats.rss_sources} ист. / {stats.rss_count} публ.; "
        f"поиск {stats.queries_ok} запр. / {stats.search_count} публ."
    )
    lines = [
        f"Пул кандидатов: {stats.total} "
        f"(лимит аналитики {ANALYTICS_PROMPT_LIMIT} не применяется)",
        f"Каналы: {channels}"
        + (
            f"; запросов с ошибкой: {stats.queries_failed}"
            if stats.queries_failed
            else ""
        ),
        f"Темы: {_format_breakdown(stats.by_topic, TOPIC_LABELS)}; "
        f"покрыто {stats.themes_covered} из {len(TOPIC_CODES)}",
        f"Даты: точное время {stats.date_exact} · только день {stats.date_day}"
        f" · без даты {stats.date_unknown}",
    ]

    excluded = (
        stats.excluded_old
        + stats.excluded_duplicate
        + stats.excluded_invalid
        + stats.excluded_non_news
    )
    if excluded:
        parts = [f"старые {stats.excluded_old}" if stats.excluded_old else ""]
        if stats.excluded_duplicate:
            parts.append(f"повторы {stats.excluded_duplicate}")
        if stats.excluded_invalid:
            parts.append(f"непригодные {stats.excluded_invalid}")
        if stats.excluded_non_news:
            reasons = " · ".join(
                f"{code} {count}" for code, count in stats.non_news_reasons.items()
            )
            parts.append(f"неновостные {stats.excluded_non_news}" + (f" ({reasons})" if reasons else ""))
        lines.append("Исключено: " + "; ".join(part for part in parts if part))

    lines.append("Ошибки: " + ("; ".join(stats.errors) if stats.errors else "нет"))
    return lines
