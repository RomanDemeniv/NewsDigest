"""Офлайн-тест оркестрации активного поиска ``src/active_search.py``.

Проверяются конвертация результатов, окно дат, отключённый режим, отказ
отдельных запросов и объединение с пулом RSS. Сеть не используется:
функция поиска подменяется.

Запуск из корня проекта::

    python tests/manual_test_active_search.py
"""

from __future__ import annotations

import sys
import unittest
from datetime import date, datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.active_search import (  # noqa: E402
    DATE_DAY,
    DATE_EXACT,
    DATE_INVALID,
    DATE_UNKNOWN,
    SearchStats,
    collect_search_publications,
    is_window_edge,
    merge_publication_pools,
    normalize_hit_date,
    parse_hit_date,
    publication_from_hit,
)
from src.deepseek_client import DeepSeekHTTPError  # noqa: E402
from src.publication import ORIGIN_RSS, ORIGIN_SEARCH, Publication, make_publication_id  # noqa: E402
from src.rss_collector import _normalize_link  # noqa: E402
from src.search_client import SearchHit  # noqa: E402
from src.search_config import QuerySpec, SearchConfig, SearchPlan, SearchTopic  # noqa: E402

LEGACY = {
    "oil_gas": "oil_gas",
    "economy_ru": "economy",
    "economy_global": "economy",
    "energy": "energy",
    "tech": "tech",
    "gadgets": "tech",
    "auto": "auto",
    "gaming": "tech",
}

NOW = datetime(2026, 12, 6, 9, 0, tzinfo=timezone.utc)
COLLECTED_AT = "2026-12-06T09:00:00Z"


def make_config(
    queries: dict[str, list[tuple[str, str]]] | None = None,
    *,
    enabled: bool = True,
    lookback_days: int = 2,
    max_description_chars: int = 1200,
) -> SearchConfig:
    """Конфигурация с одним запросом на направление, если не задано иное."""
    if queries is None:
        queries = {
            "oil_gas": [("нефть добыча", "ru")],
            "economy_ru": [("ключевая ставка", "ru")],
        }
    topics = tuple(
        SearchTopic(
            code=code,
            label=code,
            legacy_topic=LEGACY[code],
            queries=tuple(QuerySpec(text=text, language=language) for text, language in items),
        )
        for code, items in queries.items()
    )
    total = sum(len(topic.queries) for topic in topics)
    return SearchConfig(
        enabled=enabled,
        max_queries_per_run=total,
        hard_query_limit=max(total, 1),
        results_per_query=5,
        lookback_days=lookback_days,
        lookahead_days=1,
        timeout_seconds=10.0,
        max_retries=0,
        max_description_chars=max_description_chars,
        topics=topics,
    )


def make_plan(topic: str = "oil_gas", text: str = "нефть добыча") -> SearchPlan:
    """План запроса для проверок конвертации."""
    return SearchPlan(
        topic=topic,
        label=topic,
        legacy_topic=LEGACY[topic],
        group="thematic",
        language="ru",
        text=text,
        query=f"{text} lang:ru after:2026-12-04 before:2026-12-07",
        results=5,
        after=date(2026, 12, 4),
        before=date(2026, 12, 7),
    )


def make_hit(**overrides: object) -> SearchHit:
    """Результат поиска с разумными значениями по умолчанию."""
    values = {
        "title": "Заголовок",
        "url": "https://example.org/news/1",
        "snippet": "Короткая выдержка",
        "summary": "Расширенное описание события.",
        "site_name": "Example",
        "date": "2026-12-05T10:00:00+00:00",
        "authority": 3,
        "rerank_score": 2.0,
    }
    values.update(overrides)
    return SearchHit(**values)


class FakeSearch:
    """Подмена функции поиска: ответы по префиксу запроса."""

    def __init__(self, responses: dict[str, list[SearchHit] | Exception]) -> None:
        self.responses = responses
        self.calls: list[dict] = []

    def __call__(self, query: str, **kwargs):
        """Вернуть заготовленный ответ или ошибку."""
        self.calls.append({"query": query, **kwargs})
        for prefix, value in self.responses.items():
            if query.startswith(prefix):
                if isinstance(value, Exception):
                    raise value
                return list(value)
        return []


class DateNormalizationTest(unittest.TestCase):
    """Даты публикаций из поиска."""

    def test_rfc3339_is_converted_to_utc(self) -> None:
        """Смещение приводится к UTC с суффиксом Z."""
        self.assertEqual(
            normalize_hit_date("2026-12-03T16:00:00+03:00"),
            "2026-12-03T13:00:00Z",
        )

    def test_naive_datetime_is_treated_as_utc(self) -> None:
        """Дата без зоны считается UTC, а не локальной."""
        self.assertEqual(
            normalize_hit_date("2026-12-03T10:00:00"), "2026-12-03T10:00:00Z"
        )

    def test_missing_or_broken_date_is_none(self) -> None:
        """Неизвестная дата остаётся неизвестной."""
        for value in (None, "", "вчера", "2026-13-40"):
            with self.subTest(value=value):
                self.assertIsNone(normalize_hit_date(value))


class DatePrecisionTest(unittest.TestCase):
    """Точность даты: календарный день ≠ время публикации."""

    def test_api_midnight_is_a_calendar_day(self) -> None:
        """16:00 UTC — полночь календаря API, то есть день 4 декабря."""
        parsed = parse_hit_date("2026-12-03T16:00:00+00:00")

        self.assertEqual(parsed.status, DATE_DAY)
        self.assertEqual(parsed.precision, "day")
        self.assertEqual(parsed.date, date(2026, 12, 4))
        self.assertEqual(parsed.iso, "2026-12-04")
        self.assertIsNone(parsed.instant)
        self.assertEqual(parsed.raw, "2026-12-03T16:00:00+00:00")

    def test_day_precision_never_contains_a_time(self) -> None:
        """Нормализованный день не выдаётся за момент публикации."""
        for value in (
            "2026-12-04",
            "2026-12-03T16:00:00+00:00",
            "2026-12-04T00:00:00+00:00",
        ):
            with self.subTest(value=value):
                parsed = parse_hit_date(value)
                self.assertEqual(parsed.status, DATE_DAY)
                self.assertNotIn("T", parsed.iso or "")
                self.assertIsNone(parsed.instant)

    def test_exact_time_is_not_shifted(self) -> None:
        """Точное время остаётся собой: часы не прибавляются."""
        parsed = parse_hit_date("2026-12-04T10:10:00+03:00")

        self.assertEqual(parsed.status, DATE_EXACT)
        self.assertEqual(parsed.precision, "second")
        self.assertEqual(parsed.iso, "2026-12-04T07:10:00Z")
        self.assertEqual(parsed.date, date(2026, 12, 4))
        self.assertIsNotNone(parsed.instant)

    def test_unknown_and_invalid_are_distinguished(self) -> None:
        """Отсутствие даты и мусор — разные причины, обе без даты."""
        self.assertEqual(parse_hit_date(None).status, DATE_UNKNOWN)
        self.assertEqual(parse_hit_date("").status, DATE_UNKNOWN)
        self.assertEqual(parse_hit_date("вчера").status, DATE_INVALID)
        self.assertEqual(parse_hit_date("2026-13-40").status, DATE_INVALID)
        for value in (None, "", "вчера"):
            with self.subTest(value=value):
                self.assertIsNone(parse_hit_date(value).iso)

    def test_day_precision_publication_has_no_time(self) -> None:
        """У публикации с датой API стоит день, а не 00:00 или 16:00."""
        publication = publication_from_hit(
            make_hit(date="2026-12-03T16:00:00+00:00"),
            make_plan(),
            collected_at=COLLECTED_AT,
        )

        assert publication is not None
        self.assertEqual(publication.published, "2026-12-04")


class WindowDateTest(unittest.TestCase):
    """Фильтр окна сравнивает календарные даты, а не полночь UTC."""

    def test_material_on_window_start_is_kept(self) -> None:
        """Материал от 4 декабря (16:00 UTC 3-го) не отбрасывается."""
        config = make_config(lookback_days=2)
        fake = FakeSearch(
            {"нефть": [make_hit(date="2026-12-03T16:00:00+00:00")]}
        )

        result = collect_search_publications(
            "2026-12-06", config=config, search_func=fake, now=NOW
        )

        self.assertEqual(len(result.publications), 1)
        self.assertEqual(result.publications[0].published, "2026-12-04")
        self.assertEqual(result.stats.dropped_old, 0)
        self.assertEqual(result.stats.hits_dated_day, 1)
        self.assertEqual(result.stats.hits_dated_exact, 0)

    def test_window_start_day_is_not_confirmed_fresh(self) -> None:
        """День на границе окна учитывается отдельно, а не как свежий час."""
        config = make_config(lookback_days=2)
        fake = FakeSearch(
            {"нефть": [make_hit(date="2026-12-03T16:00:00+00:00")]}
        )

        result = collect_search_publications(
            "2026-12-06", config=config, search_func=fake, now=NOW
        )

        self.assertEqual(result.stats.hits_window_edge, 1)
        self.assertTrue(is_window_edge("2026-12-04", date(2026, 12, 4)))
        self.assertFalse(
            is_window_edge("2026-12-04T10:00:00Z", date(2026, 12, 4)),
            "точное время — подтверждённая дата, а не граница дня",
        )

    def test_previous_day_is_dropped(self) -> None:
        """Материал от 3 декабря (16:00 UTC 2-го) старше окна."""
        config = make_config(lookback_days=2)
        fake = FakeSearch(
            {"нефть": [make_hit(date="2026-12-02T16:00:00+00:00")]}
        )

        result = collect_search_publications(
            "2026-12-06", config=config, search_func=fake, now=NOW
        )

        self.assertEqual(result.publications, [])
        self.assertEqual(result.stats.dropped_old, 1)

    def test_exact_time_before_window_is_dropped(self) -> None:
        """Точное время до начала окна по-прежнему отбрасывается."""
        config = make_config(lookback_days=2)
        fake = FakeSearch(
            {"нефть": [make_hit(date="2026-12-03T23:00:00Z")]}
        )

        result = collect_search_publications(
            "2026-12-06", config=config, search_func=fake, now=NOW
        )

        self.assertEqual(result.publications, [])
        self.assertEqual(result.stats.dropped_old, 1)
        self.assertEqual(result.stats.hits_dated_exact, 1)

    def test_unknown_date_is_kept_and_counted(self) -> None:
        """Материал без даты не отбрасывается и считается отдельно."""
        config = make_config()
        fake = FakeSearch(
            {
                "нефть": [make_hit(url="https://a.example/1", date=None)],
                "ключевая": [
                    make_hit(url="https://b.example/2", date="вчера")
                ],
            }
        )

        result = collect_search_publications(
            "2026-12-06", config=config, search_func=fake, now=NOW
        )

        self.assertEqual(len(result.publications), 2)
        self.assertEqual(result.stats.hits_undated, 1)
        self.assertEqual(result.stats.hits_date_invalid, 1)
        self.assertEqual(result.stats.dropped_old, 0)


class SourceMetadataTest(unittest.TestCase):
    """Источник описывается доменом, а метаданные поиска не подменяют факты."""

    def test_source_is_domain_not_site_name(self) -> None:
        """``site_name`` не становится названием издания, домен берётся из URL."""
        publication = publication_from_hit(
            make_hit(site_name="Якобы Издание"),
            make_plan(),
            collected_at=COLLECTED_AT,
        )

        assert publication is not None
        self.assertEqual(publication.source_name, "example.org")
        self.assertEqual(publication.source_domain, "example.org")
        self.assertEqual(publication.source_id, "search:example.org")

    def test_raw_metadata_is_preserved(self) -> None:
        """Исходные поля поиска сохраняются отдельно, включая site_name."""
        publication = publication_from_hit(
            make_hit(site_name="Example News", authority=4, rerank_score=1.25),
            make_plan("tech", "чипы"),
            collected_at=COLLECTED_AT,
        )

        assert publication is not None
        metadata = publication.source_metadata or {}
        self.assertEqual(metadata["site_name"], "Example News")
        self.assertEqual(metadata["authority"], 4)
        self.assertEqual(metadata["rerank_score"], 1.25)
        self.assertEqual(metadata["topic"], "tech")
        self.assertEqual(metadata["query"], "чипы")

    def test_authority_does_not_become_tier_or_reliability(self) -> None:
        """Authority — вспомогательный признак, а не проверенный приоритет."""
        for authority in (4, 3, 0, -1, None):
            with self.subTest(authority=authority):
                publication = publication_from_hit(
                    make_hit(authority=authority),
                    make_plan(),
                    collected_at=COLLECTED_AT,
                )
                assert publication is not None
                self.assertIsNone(publication.tier)
                self.assertIsNone(publication.reliability)

    def test_out_of_range_authority_is_dropped(self) -> None:
        """Некорректная авторитетность не сохраняется как факт."""
        publication = publication_from_hit(
            make_hit(authority=9), make_plan(), collected_at=COLLECTED_AT
        )

        assert publication is not None
        self.assertIsNone(publication.authority)
        self.assertIsNone(publication.source_metadata["authority"])


class PublicationConversionTest(unittest.TestCase):
    """Конвертация результата поиска в публикацию."""

    def test_all_provenance_is_preserved(self) -> None:
        """Происхождение, тема новой схемы и метаданные поиска сохраняются."""
        publication = publication_from_hit(
            make_hit(), make_plan("gadgets"), collected_at=COLLECTED_AT
        )

        self.assertIsNotNone(publication)
        assert publication is not None
        self.assertEqual(publication.origin, ORIGIN_SEARCH)
        self.assertEqual(publication.search_topic, "gadgets")
        self.assertEqual(publication.topics, ["gadgets"])
        self.assertEqual(publication.authority, 3)
        self.assertIsNone(publication.tier)
        self.assertIsNone(publication.reliability)
        self.assertEqual(publication.description_source, "search_summary")
        self.assertEqual(publication.published, "2026-12-05T10:00:00Z")
        self.assertEqual(publication.collected_at, COLLECTED_AT)
        self.assertEqual(publication.feed_url, "search:gadgets")
        self.assertTrue(publication.source_id.startswith("search:"))
        self.assertEqual(publication.source_domain, "example.org")

    def test_snippet_used_without_summary(self) -> None:
        """Без расширенного описания берётся выдержка и это видно."""
        publication = publication_from_hit(
            make_hit(summary="", snippet="Только выдержка"),
            make_plan(),
            collected_at=COLLECTED_AT,
        )

        assert publication is not None
        self.assertEqual(publication.summary, "Только выдержка")
        self.assertEqual(publication.description_source, "search_snippet")

    def test_no_description_is_none(self) -> None:
        """Если описания нет вовсе, поле пустое и это отмечено."""
        publication = publication_from_hit(
            make_hit(summary="", snippet=""),
            make_plan(),
            collected_at=COLLECTED_AT,
        )

        assert publication is not None
        self.assertIsNone(publication.summary)
        self.assertIsNone(publication.description_source)

    def test_description_is_truncated(self) -> None:
        """Длина описания ограничивается конфигурацией."""
        publication = publication_from_hit(
            make_hit(summary="слово " * 100),
            make_plan(),
            collected_at=COLLECTED_AT,
            description_limit=20,
        )

        assert publication is not None
        self.assertEqual(len(publication.summary or ""), 20)

    def test_unknown_date_stays_unknown(self) -> None:
        """Время сбора не подменяет неизвестную дату публикации."""
        publication = publication_from_hit(
            make_hit(date=None), make_plan(), collected_at=COLLECTED_AT
        )

        assert publication is not None
        self.assertIsNone(publication.published)
        self.assertEqual(publication.collected_at, COLLECTED_AT)

    def test_unknown_authority_is_not_invented(self) -> None:
        """Авторитетность -1 не превращается в придуманный tier."""
        publication = publication_from_hit(
            make_hit(authority=-1), make_plan(), collected_at=COLLECTED_AT
        )

        assert publication is not None
        self.assertIsNone(publication.authority)
        self.assertIsNone(publication.tier)
        self.assertIsNone(publication.reliability)

    def test_empty_title_or_url_is_rejected(self) -> None:
        """Без заголовка или адреса публикация не строится."""
        self.assertIsNone(
            publication_from_hit(
                make_hit(title=""), make_plan(), collected_at=COLLECTED_AT
            )
        )
        self.assertIsNone(
            publication_from_hit(
                make_hit(url=""), make_plan(), collected_at=COLLECTED_AT
            )
        )

    def test_www_is_one_independence_group(self) -> None:
        """www и без www — одна редакционная группа, но разные ссылки."""
        plain = publication_from_hit(
            make_hit(url="https://example.org/a"),
            make_plan(),
            collected_at=COLLECTED_AT,
        )
        with_www = publication_from_hit(
            make_hit(url="https://www.example.org/a"),
            make_plan(),
            collected_at=COLLECTED_AT,
        )

        assert plain is not None and with_www is not None
        self.assertEqual(plain.independence_group, "example.org")
        self.assertEqual(with_www.independence_group, "example.org")
        self.assertNotEqual(plain.publication_id, with_www.publication_id)


class NonNewsFilterTest(unittest.TestCase):
    """Узкие исключения неновостных страниц поиска."""

    def test_non_news_pages_are_dropped(self) -> None:
        """Вакансии, профили, хабы, каталоги и комментарии не становятся пулом."""
        config = make_config()
        hits = [
            make_hit(
                title="Sales Manager Germany at Volkswagen AG | ApplyTOP",
                url="https://applytop.com/job/sales-manager-germany",
            ),
            make_hit(
                title="Beam Global (BEEM) Company Profile & Facts",
                url="https://finance.yahoo.com/quote/BEEM/profile/",
            ),
            make_hit(
                title="jsw car launch: Latest News & Videos",
                url="https://economictimes.indiatimes.com/topic/jsw-car-launch",
            ),
            make_hit(
                title="Презентация Lada Azimut - обсуждение новости",
                url="https://161.ru/text/auto/2026/12/04/76809118/comments/",
            ),
            make_hit(
                title="Каталог смартфонов: цены и скидки",
                url="https://shop.example.org/catalog/smartfony",
            ),
        ]
        fake = FakeSearch({"нефть": hits})

        result = collect_search_publications(
            "2026-12-06", config=config, search_func=fake, now=NOW
        )

        self.assertEqual(result.publications, [])
        self.assertEqual(result.stats.dropped_non_news, 5)
        self.assertEqual(
            set(result.stats.non_news_reasons),
            {"vacancy", "company_profile", "reference_hub", "comments", "catalog"},
        )

    def test_keyword_alone_does_not_exclude(self) -> None:
        """Слово «вакансия» в статье не исключает значимый материал."""
        config = make_config()
        hit = make_hit(
            title="Нефтяная компания сокращает вакансии на фоне сделки",
            url="https://example.org/news/oil-jobs-cuts",
        )
        fake = FakeSearch({"нефть": [hit]})

        result = collect_search_publications(
            "2026-12-06", config=config, search_func=fake, now=NOW
        )

        self.assertEqual(len(result.publications), 1)
        self.assertEqual(result.stats.dropped_non_news, 0)

    def test_comment_section_in_middle_is_not_a_comment_page(self) -> None:
        """Рубрика ``comments`` в середине пути — аналитика, а не обсуждение."""
        config = make_config()
        hit = make_hit(
            title="Промышленность на пороге 2027 года",
            url=(
                "https://www.rzd-partner.ru/other/comments/"
                "promyshlennost-na-poroge-2027-goda/"
            ),
        )
        fake = FakeSearch({"нефть": [hit]})

        result = collect_search_publications(
            "2026-12-06", config=config, search_func=fake, now=NOW
        )

        self.assertEqual(len(result.publications), 1)
        self.assertEqual(result.stats.dropped_non_news, 0)

    def test_comment_anchor_does_not_trigger_rule(self) -> None:
        """Якорь ``#comments`` не превращает статью в страницу комментариев."""
        config = make_config()
        hit = make_hit(
            title="Gran Turismo 7 стала самой продаваемой частью серии",
            url="https://gamemag.ru/news/202418/gran-turismo-7#comments",
        )
        fake = FakeSearch({"нефть": [hit]})

        result = collect_search_publications(
            "2026-12-06", config=config, search_func=fake, now=NOW
        )

        self.assertEqual(len(result.publications), 1)
        self.assertEqual(result.stats.dropped_non_news, 0)


class CollectTest(unittest.TestCase):
    """Прогон активного поиска."""

    def test_disabled_mode_makes_no_requests(self) -> None:
        """Выключенный режим не строит запросы и не зовёт сеть."""
        config = make_config(enabled=False)
        fake = FakeSearch({})

        result = collect_search_publications(
            "2026-12-06", config=config, search_func=fake, now=NOW
        )

        self.assertEqual(result.publications, [])
        self.assertFalse(result.stats.enabled)
        self.assertEqual(result.stats.queries_planned, 0)
        self.assertEqual(fake.calls, [])

    def test_enabled_mode_collects_publications(self) -> None:
        """Результаты двух запросов становятся публикациями."""
        config = make_config()
        fake = FakeSearch(
            {
                "нефть": [make_hit(url="https://a.example/1", title="Нефть")],
                "ключевая": [make_hit(url="https://b.example/2", title="Ставка")],
            }
        )

        result = collect_search_publications(
            "2026-12-06", config=config, search_func=fake, now=NOW
        )

        self.assertEqual(len(result.publications), 2)
        self.assertEqual(result.stats.queries_planned, 2)
        self.assertEqual(result.stats.queries_ok, 2)
        self.assertEqual(result.stats.hits_total, 2)
        self.assertEqual(result.stats.hits_kept, 2)
        self.assertEqual(
            [item.search_topic for item in result.publications],
            ["oil_gas", "economy_ru"],
        )
        self.assertEqual(fake.calls[0]["count"], 5)
        self.assertEqual(fake.calls[0]["timeout"], 10.0)

    def test_old_publication_is_dropped(self) -> None:
        """Материал раньше начала окна не попадает в пул."""
        config = make_config(lookback_days=2)
        fake = FakeSearch(
            {"нефть": [make_hit(date="2026-12-01T10:00:00Z")]}
        )

        result = collect_search_publications(
            "2026-12-06", config=config, search_func=fake, now=NOW
        )

        self.assertEqual(result.publications, [])
        self.assertEqual(result.stats.dropped_old, 1)

    def test_unknown_date_is_kept(self) -> None:
        """Материал без даты не отбрасывается как старый."""
        config = make_config()
        fake = FakeSearch({"нефть": [make_hit(date=None)]})

        result = collect_search_publications(
            "2026-12-06", config=config, search_func=fake, now=NOW
        )

        self.assertEqual(len(result.publications), 1)
        self.assertIsNone(result.publications[0].published)

    def test_same_link_from_two_queries_is_collapsed(self) -> None:
        """Одна ссылка из разных запросов даёт одну публикацию."""
        config = make_config()
        same = make_hit(url="https://example.org/same")
        fake = FakeSearch({"нефть": [same], "ключевая": [same]})

        result = collect_search_publications(
            "2026-12-06", config=config, search_func=fake, now=NOW
        )

        self.assertEqual(len(result.publications), 1)
        self.assertEqual(result.stats.dropped_duplicate, 1)

    def test_invalid_hit_is_counted(self) -> None:
        """Непригодный результат не роняет прогон."""
        config = make_config()
        fake = FakeSearch({"нефть": [make_hit(title="")]})

        result = collect_search_publications(
            "2026-12-06", config=config, search_func=fake, now=NOW
        )

        self.assertEqual(result.publications, [])
        self.assertEqual(result.stats.dropped_invalid, 1)

    def test_one_failed_query_does_not_stop_others(self) -> None:
        """Сбой одной темы не отменяет остальные."""
        config = make_config()
        fake = FakeSearch(
            {
                "нефть": DeepSeekHTTPError("boom", status_code=500),
                "ключевая": [make_hit(url="https://b.example/2")],
            }
        )

        result = collect_search_publications(
            "2026-12-06", config=config, search_func=fake, now=NOW
        )

        self.assertEqual(len(result.publications), 1)
        self.assertEqual(result.stats.queries_failed, 1)
        self.assertEqual(result.stats.queries_ok, 1)
        self.assertEqual(len(result.stats.errors), 1)
        self.assertIn("oil_gas", result.stats.errors[0])

    def test_total_failure_returns_empty_pool(self) -> None:
        """Полный отказ API оставляет вызывающему только RSS."""
        config = make_config(
            {"oil_gas": [("нефть", "ru")], "energy": [("энергия", "ru")]}
        )
        fake = FakeSearch(
            {
                "нефть": DeepSeekHTTPError("down", status_code=503),
                "энергия": DeepSeekHTTPError("down", status_code=503),
            }
        )

        result = collect_search_publications(
            "2026-12-06", config=config, search_func=fake, now=NOW
        )

        self.assertEqual(result.publications, [])
        self.assertEqual(result.stats.queries_failed, 2)
        self.assertEqual(result.stats.queries_ok, 0)

    def test_empty_search_results_are_not_errors(self) -> None:
        """Пустая выдача — норма, а не сбой."""
        config = make_config()
        result = collect_search_publications(
            "2026-12-06", config=config, search_func=FakeSearch({}), now=NOW
        )

        self.assertEqual(result.stats.queries_ok, 2)
        self.assertEqual(result.stats.errors, [])


def make_publication(
    link: str, *, origin: str = ORIGIN_RSS, source_id: str = "src_a"
) -> Publication:
    """Публикация для проверок объединения пулов."""
    normalized = _normalize_link(link)
    return Publication(
        publication_id=make_publication_id(source_id, normalized),
        source_id=source_id,
        source_name=source_id,
        feed_url="https://example.org/feed.xml",
        independence_group=source_id,
        dedupe_group=source_id,
        topics=["tech"],
        tier=3,
        reliability="medium",
        title="Заголовок",
        link=link,
        normalized_link=normalized,
        summary="Описание",
        published="2026-12-05T10:00:00Z",
        collected_at="2026-12-06T09:00:00Z",
        origin=origin,
    )


class MergeTest(unittest.TestCase):
    """Объединение пулов RSS и активного поиска."""

    def test_search_does_not_duplicate_rss(self) -> None:
        """Поисковая копия RSS-материала отбрасывается."""
        rss = [make_publication("https://example.org/a")]
        search = [make_publication("https://example.org/a", origin=ORIGIN_SEARCH)]

        merged = merge_publication_pools(rss, search)

        self.assertEqual(merged.total, 1)
        self.assertEqual(merged.rss_count, 1)
        self.assertEqual(merged.search_count, 1)
        self.assertEqual(merged.search_added, 0)
        self.assertEqual(merged.search_dropped, 1)
        self.assertEqual(merged.publications[0].origin, ORIGIN_RSS)

    def test_new_search_material_is_appended(self) -> None:
        """Новый материал поиска добавляется к пулу RSS."""
        rss = [make_publication("https://example.org/a")]
        search = [make_publication("https://example.org/b", origin=ORIGIN_SEARCH)]

        merged = merge_publication_pools(rss, search)

        self.assertEqual(merged.total, 2)
        self.assertEqual(merged.search_added, 1)
        self.assertEqual(merged.publications[1].origin, ORIGIN_SEARCH)

    def test_tracking_parameters_do_not_create_duplicate(self) -> None:
        """Ссылка с utm-метками считается той же страницей."""
        rss = [make_publication("https://example.org/a")]
        search = [
            make_publication(
                "https://example.org/a?utm_source=search", origin=ORIGIN_SEARCH
            )
        ]

        merged = merge_publication_pools(rss, search)

        self.assertEqual(merged.total, 1)
        self.assertEqual(merged.search_dropped, 1)

    def test_rss_duplicates_are_preserved(self) -> None:
        """Две ленты с одной ссылкой — разные публикации, их не склеиваем."""
        rss = [
            make_publication("https://example.org/a", source_id="src_a"),
            make_publication("https://example.org/a", source_id="src_b"),
        ]

        merged = merge_publication_pools(rss, [])

        self.assertEqual(merged.total, 2)
        self.assertEqual(merged.rss_count, 2)

    def test_search_duplicates_are_collapsed(self) -> None:
        """Две поисковые копии одной ссылки схлопываются в первую."""
        search = [
            make_publication("https://example.org/a", origin=ORIGIN_SEARCH),
            make_publication("https://example.org/a", origin=ORIGIN_SEARCH),
        ]

        merged = merge_publication_pools([], search)

        self.assertEqual(merged.total, 1)
        self.assertEqual(merged.search_dropped, 1)

    def test_empty_pools(self) -> None:
        """Пустые пулы дают пустой результат без ошибок."""
        merged = merge_publication_pools([], [])

        self.assertEqual(merged.total, 0)
        self.assertIsInstance(merged.publications, list)


class StatsTest(unittest.TestCase):
    """Статистика прогона."""

    def test_as_dict_is_plain(self) -> None:
        """Статистика сериализуется в простой словарь."""
        stats = SearchStats(enabled=True, queries_planned=3, errors=["a"])
        data = stats.as_dict()

        self.assertEqual(data["queries_planned"], 3)
        self.assertEqual(data["errors"], ["a"])
        self.assertIsInstance(data, dict)


if __name__ == "__main__":
    unittest.main(verbosity=2)
