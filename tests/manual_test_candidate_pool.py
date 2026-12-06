"""Офлайн-тест единого пула кандидатов ``src/candidate_pool.py``.

Проверяются объединение каналов без лимита аналитики, сохранение
происхождения, покрытие по темам и датам и компактная статистика.
Сети нет.

Запуск из корня проекта::

    python tests/manual_test_candidate_pool.py
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.active_search import SearchStats  # noqa: E402
from src.candidate_pool import (  # noqa: E402
    ANALYTICS_PROMPT_LIMIT,
    build_candidate_pool,
    coverage_lines,
)
from src.publication import (  # noqa: E402
    DATE_PRECISION_DAY,
    DATE_PRECISION_EXACT,
    DATE_PRECISION_UNKNOWN,
    ORIGIN_RSS,
    ORIGIN_SEARCH,
    Publication,
    date_precision,
    freshness_key,
    make_publication_id,
)
from src.rss_collector import _normalize_link  # noqa: E402


def make_publication(
    index: int,
    *,
    title: str,
    origin: str = ORIGIN_RSS,
    topics: tuple[str, ...] = ("tech",),
    published: str | None = "2026-12-04T10:00:00Z",
    source_id: str | None = None,
    search_topic: str | None = None,
) -> Publication:
    """Публикация с заданным происхождением и датой."""
    link = f"https://example.org/{origin}/{index}/{title}"
    normalized = _normalize_link(link)
    source = source_id or f"{origin}_source"
    return Publication(
        publication_id=make_publication_id(source, normalized),
        source_id=source,
        source_name=source,
        feed_url=f"https://example.org/{source}.xml",
        independence_group=source,
        dedupe_group=source,
        topics=list(topics),
        tier=3,
        reliability="medium",
        title=title,
        link=link,
        normalized_link=normalized,
        summary="Краткое описание",
        published=published,
        collected_at="2026-12-06T09:00:00Z",
        origin=origin,
        search_topic=search_topic,
        source_domain="example.org" if origin == ORIGIN_SEARCH else None,
    )


class DatePrecisionTest(unittest.TestCase):
    """Точность даты и порядок свежести."""

    def test_precision_of_iso_values(self) -> None:
        """Точное время, день и мусор различаются."""
        self.assertEqual(date_precision("2026-12-04T10:00:00Z"), DATE_PRECISION_EXACT)
        self.assertEqual(date_precision("2026-12-04"), DATE_PRECISION_DAY)
        self.assertEqual(date_precision(None), DATE_PRECISION_UNKNOWN)
        self.assertEqual(date_precision("вчера"), DATE_PRECISION_UNKNOWN)

    def test_day_does_not_outrank_exact_time(self) -> None:
        """День не обгоняет подтверждённое время того же дня."""
        day = freshness_key("2026-12-04")
        exact = freshness_key("2026-12-04T09:00:00Z")
        late = freshness_key("2026-12-04T23:00:00Z")

        self.assertGreater(exact, day)
        self.assertGreater(late, exact)

    def test_unknown_date_is_last(self) -> None:
        """Без даты — в конце, а не «сейчас»."""
        self.assertLess(freshness_key(None), freshness_key("2026-11-01"))
        self.assertLess(freshness_key("вчера"), freshness_key("2026-11-01"))


class PoolTest(unittest.TestCase):
    """Сборка пула и статистика."""

    def setUp(self) -> None:
        self.rss = [
            make_publication(
                1,
                title="Нефть дорожает",
                topics=("oil_gas",),
                source_id="energy_today",
            ),
            make_publication(
                2,
                title="Samsung представила Galaxy S26",
                topics=("tech",),
                source_id="ixbt_news",
            ),
        ]
        self.search = [
            make_publication(
                1,
                title="Банк России снизил ставку",
                origin=ORIGIN_SEARCH,
                topics=("economy_ru",),
                published="2026-12-04",
                search_topic="economy_ru",
            ),
            make_publication(
                2,
                title="Продажи Xbox выросли",
                origin=ORIGIN_SEARCH,
                topics=("gaming",),
                published="2026-12-05",
                search_topic="gaming",
            ),
        ]

    def test_pool_is_not_limited_to_prompt_budget(self) -> None:
        """Пул не обрезается лимитом 18 публикаций на этапе сбора."""
        rss = [
            make_publication(i, title=f"Новость {i}") for i in range(30)
        ]

        pool = build_candidate_pool(rss)

        self.assertEqual(len(pool), 30)
        self.assertEqual(ANALYTICS_PROMPT_LIMIT, 18)
        self.assertGreater(len(pool), ANALYTICS_PROMPT_LIMIT)

    def test_both_channels_are_preserved(self) -> None:
        """Происхождение каждой публикации сохраняется."""
        pool = build_candidate_pool(self.rss, self.search)
        origins = [item.origin for item in pool.publications]

        self.assertEqual(origins.count(ORIGIN_RSS), 2)
        self.assertEqual(origins.count(ORIGIN_SEARCH), 2)
        self.assertEqual(pool.stats.total, 4)
        self.assertEqual(pool.stats.rss_count, 2)
        self.assertEqual(pool.stats.search_count, 2)

    def test_search_copy_of_rss_is_dropped(self) -> None:
        """Поисковая копия RSS-ссылки не дублирует пул."""
        same = make_publication(
            1, title="Нефть дорожает", topics=("oil_gas",), source_id="energy_today"
        )
        copy = make_publication(
            1,
            title="Нефть дорожает",
            origin=ORIGIN_SEARCH,
            topics=("oil_gas",),
            search_topic="oil_gas",
        )
        copy = replace(
            copy,
            link=same.link,
            normalized_link=same.normalized_link,
            publication_id=make_publication_id("search:copy", same.normalized_link),
        )

        pool = build_candidate_pool([same], [copy])

        self.assertEqual(pool.stats.total, 1)
        self.assertEqual(pool.stats.search_duplicates, 1)
        self.assertEqual(pool.stats.search_added, 0)

    def test_hints_are_kept_for_analytics(self) -> None:
        """Темы содержания сохранены для последующего отбора."""
        pool = build_candidate_pool(self.rss, self.search)

        self.assertEqual(len(pool.hints), len(pool.publications))
        for publication in pool.publications:
            self.assertIn(publication.publication_id, pool.hints)

    def test_topic_coverage_is_compact(self) -> None:
        """Покрытие по темам считается и не теряет направления."""
        pool = build_candidate_pool(self.rss, self.search)
        covered = {code for code, count in pool.stats.by_topic.items() if count}

        self.assertIn("oil_gas", covered)
        self.assertIn("economy_ru", covered)
        self.assertIn("gadgets", covered)
        self.assertIn("gaming", covered)
        self.assertEqual(pool.stats.themes_covered, len(covered))

    def test_date_precision_is_counted(self) -> None:
        """Даты с точным временем и только днём считаются отдельно."""
        pool = build_candidate_pool(self.rss, self.search)

        self.assertEqual(pool.stats.date_exact, 2)
        self.assertEqual(pool.stats.date_day, 2)
        self.assertEqual(pool.stats.date_unknown, 0)

    def test_search_exclusions_are_propagated(self) -> None:
        """Исключения поиска видны в статистике пула."""
        stats = SearchStats(
            enabled=True,
            queries_planned=36,
            queries_ok=35,
            queries_failed=1,
            dropped_old=10,
            dropped_duplicate=2,
            dropped_invalid=1,
            dropped_non_news=3,
            non_news_reasons={"vacancy": 2, "comments": 1},
            errors=["tech: boom"],
        )

        pool = build_candidate_pool(self.rss, self.search, search_stats=stats)
        data = pool.stats.as_dict()

        self.assertEqual(data["queries_planned"], 36)
        self.assertEqual(data["queries_failed"], 1)
        self.assertEqual(data["excluded_old"], 10)
        self.assertEqual(data["excluded_non_news"], 3)
        self.assertEqual(data["non_news_reasons"]["vacancy"], 2)
        self.assertEqual(data["errors"], ["tech: boom"])

    def test_coverage_lines_are_compact(self) -> None:
        """Сводка — несколько коротких строк без полного списка пула."""
        pool = build_candidate_pool(self.rss, self.search)
        lines = coverage_lines(pool.stats)

        self.assertLessEqual(len(lines), 6)
        self.assertTrue(any("Пул кандидатов" in line for line in lines))
        self.assertTrue(any("Темы:" in line for line in lines))
        self.assertTrue(any("Даты:" in line for line in lines))
        self.assertTrue(any("Ошибки:" in line for line in lines))

    def test_empty_pool(self) -> None:
        """Пустой вход даёт пустой пул без ошибок."""
        pool = build_candidate_pool([])

        self.assertEqual(len(pool), 0)
        self.assertEqual(pool.stats.total, 0)
        self.assertEqual(pool.stats.themes_covered, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
