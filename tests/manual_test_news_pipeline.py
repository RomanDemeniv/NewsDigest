"""Автономный офлайн-тест модуля ``src/news_pipeline.py``.

Сеть не используется: ``collect_feed`` подменяется заглушкой, кроме одного
теста, где проверяется настоящая внутренняя дедупликация — там подменяется
только сетевая функция ``_fetch``.

Запуск из корня проекта::

    python tests/manual_test_news_pipeline.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

# При прямом запуске файла корень проекта не попадает в sys.path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.news_pipeline import (  # noqa: E402
    PipelineResult,
    SourceFailure,
    SourceResult,
    collect_by_source,
    collect_news,
)
from src.rss_collector import FeedFetchError, NewsItem  # noqa: E402
from src.source_config import SourceConfigError  # noqa: E402

#: Настоящий файл конфигурации (только читается).
CONFIG_PATH = PROJECT_ROOT / "config" / "sources.yaml"

PATCH_FEED = "src.news_pipeline.collect_feed"
PATCH_LOAD = "src.news_pipeline.load_sources_config"
PATCH_CLIENT = "src.news_pipeline.httpx.Client"
PATCH_FETCH = "src.rss_collector._fetch"


def make_source(
    source_id: str,
    url: str,
    enabled: bool = True,
    *,
    independence_group: str | None = None,
    dedupe_group: str | None = None,
    topics: list[str] | None = None,
    tier: int = 3,
    reliability: str = "medium",
) -> dict:
    """Источник, проходящий валидацию source_config."""
    return {
        "id": source_id,
        "name": f"Источник {source_id}",
        "homepage": "https://example.org/",
        "feed_url": url,
        "access": "rss",
        "country": "RU",
        "language": "ru",
        "type": "tech_media",
        "topics": topics if topics is not None else ["tech"],
        "tier": tier,
        "independence_group": independence_group or source_id,
        "dedupe_group": dedupe_group or source_id,
        "reliability": reliability,
        "enabled": enabled,
        "verify": {
            "status": "confirmed",
            "checked_at": "2026-12-02",
            "http_status": 200,
        },
    }


def make_item(title: str, link: str, source: str = "Лента") -> NewsItem:
    """Настоящий NewsItem: структура публикации не подменяется."""
    return NewsItem(
        title=title,
        link=link,
        published="2026-12-02T10:00:00Z",
        summary="Краткое описание",
        source=source,
        collected_at="2026-12-02T12:00:00Z",
    )


class _FakeClient:
    """Минимальная замена httpx.Client: считает созданные экземпляры."""

    instances: list["_FakeClient"] = []

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.init_args = args
        self.init_kwargs = kwargs
        _FakeClient.instances.append(self)

    def __enter__(self) -> "_FakeClient":
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False


class CollectBySourceTest(unittest.TestCase):
    """Проверки сбора, происхождения и метаданных."""

    def test_two_sources_return_items(self) -> None:
        """Две ленты отдают публикации, каждая в свой результат."""
        sources = [
            make_source("src_a", "https://example.org/a.xml"),
            make_source("src_b", "https://example.org/b.xml"),
        ]

        def fake_feed(url: str, **kwargs: object) -> list[NewsItem]:
            return [make_item(f"Новость {url}", f"{url}/1")]

        with patch(PATCH_FEED, side_effect=fake_feed):
            results = collect_by_source(sources)

        self.assertEqual(set(results), {"src_a", "src_b"})
        self.assertIsInstance(results["src_a"], SourceResult)
        self.assertEqual(results["src_a"].feed_url, "https://example.org/a.xml")
        self.assertEqual(results["src_a"].source_name, "Источник src_a")

    def test_items_keep_their_source_id(self) -> None:
        """Публикация остаётся в результате именно своего источника."""
        item_a = make_item("Новость A", "https://example.org/a/1")
        item_b = make_item("Новость B", "https://example.org/b/1")
        by_url = {
            "https://example.org/a.xml": [item_a],
            "https://example.org/b.xml": [item_b],
        }

        with patch(PATCH_FEED, side_effect=lambda url, **kw: by_url[url]):
            results = collect_by_source(
                [
                    make_source("src_a", "https://example.org/a.xml"),
                    make_source("src_b", "https://example.org/b.xml"),
                ]
            )

        self.assertIs(results["src_a"].items[0], item_a)
        self.assertIs(results["src_b"].items[0], item_b)

    def test_metadata_transferred_from_config(self) -> None:
        """Метаданные переносятся из конфигурации без пересчёта."""
        source = make_source(
            "src_a",
            "https://example.org/a.xml",
            independence_group="eia",
            dedupe_group="us_energy_stats",
            topics=["oil_gas", "energy"],
            tier=1,
            reliability="high",
        )

        with patch(PATCH_FEED, return_value=[]):
            result = collect_by_source([source])["src_a"]

        self.assertEqual(result.independence_group, "eia")
        self.assertEqual(result.dedupe_group, "us_energy_stats")
        self.assertEqual(result.topics, ["oil_gas", "energy"])
        self.assertEqual(result.tier, 1)
        self.assertEqual(result.reliability, "high")
        self.assertEqual(result.source_id, "src_a")
        self.assertEqual(result.source_name, "Источник src_a")
        self.assertEqual(result.feed_url, "https://example.org/a.xml")
        self.assertIsNot(
            result.topics,
            source["topics"],
            "Список тем должен копироваться, а не ссылаться на конфигурацию",
        )

    def test_same_link_kept_for_two_sources(self) -> None:
        """Одинаковая ссылка из разных лент сохраняется дважды."""
        shared = "https://example.org/shared"

        def fake_feed(url: str, **kwargs: object) -> list[NewsItem]:
            return [make_item("Одно событие", shared)]

        with patch(PATCH_FEED, side_effect=fake_feed):
            results = collect_by_source(
                [
                    make_source("src_a", "https://example.org/a.xml"),
                    make_source("src_b", "https://example.org/b.xml"),
                ]
            )

        self.assertEqual(len(results["src_a"].items), 1)
        self.assertEqual(len(results["src_b"].items), 1)

        result = PipelineResult(results=results)
        self.assertEqual(len(result.items), 2)
        self.assertEqual(result.duplicate_links(), {shared: ["src_a", "src_b"]})

    def test_internal_dedupe_still_works(self) -> None:
        """Внутри одной ленты дубли по ссылке по-прежнему схлопываются."""
        feed = """<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0"><channel><title>Тестовая лента</title>
<item><title>Первая</title><link>https://example.org/1</link></item>
<item><title>Дубль</title><link>https://example.org/1</link></item>
<item><title>Вторая</title><link>https://example.org/2</link></item>
</channel></rss>""".encode("utf-8")

        with patch(PATCH_FETCH, return_value=feed):
            results = collect_by_source(
                [make_source("src_a", "https://example.org/a.xml")],
                window_hours=None,
            )

        items = results["src_a"].items
        self.assertEqual(len(items), 2, f"Ожидались 2 новости, получено {len(items)}")

    def test_error_does_not_stop_others(self) -> None:
        """Ошибка одной ленты не прерывает сбор остальных."""

        def fake_feed(url: str, **kwargs: object) -> list[NewsItem]:
            if url.endswith("bad.xml"):
                raise FeedFetchError("Сеть недоступна")
            return [make_item("Рабочая новость", "https://example.org/ok")]

        with patch(PATCH_FEED, side_effect=fake_feed):
            results = collect_by_source(
                [
                    make_source("src_a", "https://example.org/a.xml"),
                    make_source("src_bad", "https://example.org/bad.xml"),
                    make_source("src_c", "https://example.org/c.xml"),
                ]
            )

        self.assertEqual(len(results), 3)
        self.assertEqual(len(results["src_a"].items), 1)
        self.assertEqual(len(results["src_c"].items), 1)
        self.assertEqual(len(results["src_bad"].items), 0)
        self.assertIsNotNone(results["src_bad"].error)

    def test_error_is_attached_to_source(self) -> None:
        """Ошибка связана именно с тем источником, который упал."""

        def fake_feed(url: str, **kwargs: object) -> list[NewsItem]:
            if url.endswith("bad.xml"):
                raise FeedFetchError("Сервер вернул статус 500")
            return []

        with patch(PATCH_FEED, side_effect=fake_feed):
            results = collect_by_source(
                [
                    make_source("src_a", "https://example.org/a.xml"),
                    make_source("src_b", "https://example.org/bad.xml"),
                ]
            )

        failure = results["src_b"]
        self.assertEqual(failure.error_type, "FeedFetchError")
        self.assertIn("500", failure.error or "")
        self.assertIsNone(results["src_a"].error)

        result = PipelineResult(results=results)
        self.assertEqual(result.sources_failed, 1)
        self.assertEqual(result.sources_ok, 1)
        self.assertIsInstance(result.errors[0], SourceFailure)
        self.assertEqual(result.errors[0].source_id, "src_b")

    def test_single_http_client_for_pass(self) -> None:
        """На весь проход создаётся один httpx.Client и он же передаётся всем."""
        _FakeClient.instances = []
        received: list[object] = []

        def fake_feed(url: str, **kwargs: object) -> list[NewsItem]:
            received.append(kwargs.get("client"))
            return []

        with patch(PATCH_CLIENT, _FakeClient), patch(PATCH_FEED, side_effect=fake_feed):
            collect_by_source(
                [
                    make_source("src_a", "https://example.org/a.xml"),
                    make_source("src_b", "https://example.org/b.xml"),
                ]
            )

        self.assertEqual(len(_FakeClient.instances), 1)
        self.assertIs(received[0], _FakeClient.instances[0])
        self.assertIs(received[1], _FakeClient.instances[0])

    def test_same_reference_time_for_all_sources(self) -> None:
        """Всем лентам передаётся одно и то же опорное время."""
        nows: list[object] = []

        def fake_feed(url: str, **kwargs: object) -> list[NewsItem]:
            nows.append(kwargs.get("now"))
            return []

        with patch(PATCH_FEED, side_effect=fake_feed):
            collect_by_source(
                [
                    make_source("src_a", "https://example.org/a.xml"),
                    make_source("src_b", "https://example.org/b.xml"),
                    make_source("src_c", "https://example.org/c.xml"),
                ],
                window_hours=48,
            )

        self.assertIsNotNone(nows[0])
        self.assertEqual(len(set(nows)), 1)

    def test_parameters_are_passed(self) -> None:
        """max_entries и window_hours доходят до каждой ленты."""
        received: list[dict] = []

        def fake_feed(url: str, **kwargs: object) -> list[NewsItem]:
            received.append(kwargs)
            return []

        with patch(PATCH_FEED, side_effect=fake_feed):
            collect_by_source(
                [make_source("src_a", "https://example.org/a.xml")],
                max_entries=7,
                window_hours=24,
            )

        self.assertEqual(received[0].get("max_entries"), 7)
        self.assertEqual(received[0].get("window_hours"), 24)

    def test_no_sources(self) -> None:
        """Пустой список источников даёт пустой результат без вызовов."""
        with patch(PATCH_FEED) as feed_mock:
            results = collect_by_source([])

        feed_mock.assert_not_called()
        self.assertEqual(results, {})

    # ------------------------------------------------------------------
    # Семантика независимости
    # ------------------------------------------------------------------

    def test_duplicate_feed_url_is_technical_duplicate(self) -> None:
        """Одинаковый feed_url — технический дубликат, а не независимый источник."""
        same_url = "https://example.org/same.xml"

        with patch(PATCH_FEED) as feed_mock:
            feed_mock.return_value = [make_item("Новость", "https://example.org/1")]
            results = collect_by_source(
                [make_source("src_a", same_url), make_source("src_b", same_url)]
            )

        self.assertEqual(feed_mock.call_count, 1, "Адрес должен скачиваться один раз")

        owner = results["src_a"]
        duplicate = results["src_b"]
        self.assertTrue(owner.has_unique_feed)
        self.assertFalse(owner.is_technical_duplicate)
        self.assertTrue(duplicate.is_technical_duplicate)
        self.assertFalse(duplicate.has_unique_feed)
        self.assertEqual(duplicate.duplicate_of, "src_a")
        self.assertEqual(duplicate.items, [], "Дубликат не получает копию данных")

        result = PipelineResult(results=results)
        self.assertEqual(result.sources_ok, 1, "Дубликат не считается успешным источником")
        self.assertEqual(len(result.technical_duplicates), 1)
        self.assertEqual(len(result.items), 1, "Публикации не должны удваиваться")

    def test_same_group_sources_keep_their_items(self) -> None:
        """Одна independence_group — разные ленты, публикации сохраняются обе."""
        sources = [
            make_source(
                "eia_today", "https://example.org/eia1.xml", independence_group="eia"
            ),
            make_source(
                "eia_press", "https://example.org/eia2.xml", independence_group="eia"
            ),
        ]

        def fake_feed(url: str, **kwargs: object) -> list[NewsItem]:
            return [make_item(f"Материал {url}", f"{url}/1")]

        with patch(PATCH_FEED, side_effect=fake_feed):
            result = PipelineResult(results=collect_by_source(sources))

        first = result.results["eia_today"]
        second = result.results["eia_press"]

        self.assertEqual(first.independence_group, "eia")
        self.assertEqual(second.independence_group, "eia")
        self.assertEqual(len(first.items), 1, "Публикации не удаляются из-за общей группы")
        self.assertEqual(len(second.items), 1)
        self.assertFalse(first.is_technical_duplicate)
        self.assertFalse(second.is_technical_duplicate)

        self.assertTrue(first.shares_information_group(second))
        self.assertEqual(result.same_group_sources("eia_today"), ["eia_press"])
        self.assertEqual(result.independence_groups(), {"eia": ["eia_today", "eia_press"]})

    def test_different_groups_do_not_prove_independence(self) -> None:
        """Разные группы — не доказательство независимости публикаций.

        Обе публикации сохраняются и попадают в кандидаты на проверку,
        но никакого автоматического «подтверждено» никто не выставляет.
        """
        shared = "https://example.org/shared"
        sources = [
            make_source("src_a", "https://example.org/a.xml", independence_group="group_a"),
            make_source("src_b", "https://example.org/b.xml", independence_group="group_b"),
        ]

        with patch(PATCH_FEED, return_value=[make_item("Событие", shared)]):
            result = PipelineResult(results=collect_by_source(sources))

        first = result.results["src_a"]
        second = result.results["src_b"]

        self.assertNotEqual(first.independence_group, second.independence_group)
        self.assertFalse(first.shares_information_group(second))
        self.assertEqual(result.same_group_sources("src_a"), [])

        # Технически ленты уникальны, но это не делает публикации
        # независимыми автоматически.
        self.assertTrue(first.has_unique_feed)
        self.assertTrue(second.has_unique_feed)

        self.assertEqual(
            result.duplicate_links(),
            {shared: ["src_a", "src_b"]},
            "Совпадение ссылок должно оставаться кандидатом, а не выводом",
        )
        self.assertEqual(len(result.items), 2, "Публикации не объединяются и не отбрасываются")

    def test_same_group_and_same_url_are_different_cases(self) -> None:
        """Общая группа и общий feed_url обрабатываются по-разному."""
        same_group = [
            make_source("g1", "https://example.org/1.xml", independence_group="shared"),
            make_source("g2", "https://example.org/2.xml", independence_group="shared"),
        ]
        same_url = [
            make_source("u1", "https://example.org/same.xml", independence_group="group_x"),
            make_source("u2", "https://example.org/same.xml", independence_group="group_y"),
        ]

        def fake_feed(url: str, **kwargs: object) -> list[NewsItem]:
            return [make_item(f"Материал {url}", f"{url}/1")]

        with patch(PATCH_FEED, side_effect=fake_feed):
            group_result = collect_by_source(same_group)
            url_result = collect_by_source(same_url)

        # Общая группа: разные ленты, данные есть у обеих.
        self.assertEqual(len(group_result["g1"].items), 1)
        self.assertEqual(len(group_result["g2"].items), 1)
        self.assertFalse(group_result["g2"].is_technical_duplicate)

        # Общий адрес: данные только у первой, вторая — технический дубликат.
        self.assertEqual(len(url_result["u1"].items), 1)
        self.assertEqual(len(url_result["u2"].items), 0)
        self.assertTrue(url_result["u2"].is_technical_duplicate)
        self.assertEqual(url_result["u2"].duplicate_of, "u1")
        # Группы при этом остаются своими и не пересчитываются.
        self.assertEqual(url_result["u1"].independence_group, "group_x")
        self.assertEqual(url_result["u2"].independence_group, "group_y")


class CollectNewsTest(unittest.TestCase):
    """Проверки высокой функции collect_news."""

    def test_uses_enabled_sources_only(self) -> None:
        """Выключенный источник не попадает в сбор."""
        config = {
            "sources": [
                make_source("src_a", "https://example.org/a.xml", True),
                make_source("src_b", "https://example.org/b.xml", False),
            ]
        }
        with patch(PATCH_LOAD, return_value=config), patch(PATCH_FEED) as feed_mock:
            feed_mock.return_value = []
            result = collect_news("config.yaml")

        self.assertEqual(feed_mock.call_count, 1)
        self.assertEqual(result.enabled_sources, 1)
        self.assertEqual(set(result.results), {"src_a"})

    def test_no_enabled_sources(self) -> None:
        """Если всё выключено, сборщик не вызывается."""
        config = {"sources": [make_source("src_a", "https://example.org/a.xml", False)]}
        with patch(PATCH_LOAD, return_value=config), patch(PATCH_FEED) as feed_mock:
            result = collect_news("config.yaml")

        feed_mock.assert_not_called()
        self.assertEqual(result.enabled_sources, 0)
        self.assertEqual(result.items, [])
        self.assertEqual(result.errors, [])

    def test_config_load_error_propagates(self) -> None:
        """Ошибка загрузки конфигурации не подменяется."""
        with patch(PATCH_LOAD) as load_mock:
            load_mock.side_effect = SourceConfigError("Файл конфигурации не найден")
            with self.assertRaises(SourceConfigError) as ctx:
                collect_news("missing.yaml")

        self.assertIn("не найден", str(ctx.exception))

    def test_validation_error_propagates(self) -> None:
        """Ошибка валидации тоже доходит до вызывающего кода."""
        broken = make_source("src_a", "https://example.org/a.xml")
        del broken["feed_url"]
        with patch(PATCH_LOAD, return_value={"sources": [broken]}):
            with self.assertRaises(SourceConfigError) as ctx:
                collect_news("config.yaml")

        self.assertIn("feed_url", str(ctx.exception))

    def test_real_config_is_not_modified(self) -> None:
        """Настоящий sources.yaml читается, но не изменяется."""
        before = CONFIG_PATH.read_bytes()
        with patch(PATCH_FEED, return_value=[]):
            result = collect_news(CONFIG_PATH)
        after = CONFIG_PATH.read_bytes()

        self.assertEqual(before, after, "Файл конфигурации изменился во время сбора")
        self.assertEqual(result.enabled_sources, 9)
        self.assertEqual(len(result.results), 9)

    def test_eia_feeds_share_independence_group(self) -> None:
        """Обе ленты EIA из настоящей конфигурации входят в группу ``eia``."""
        with patch(PATCH_FEED, return_value=[]):
            result = collect_news(CONFIG_PATH)

        today = result.results["eia_today"]
        press = result.results["eia_press"]

        self.assertEqual(today.independence_group, "eia")
        self.assertEqual(press.independence_group, "eia")
        self.assertTrue(today.has_unique_feed, "У лент разные адреса")
        self.assertTrue(press.has_unique_feed)
        self.assertEqual(result.same_group_sources("eia_today"), ["eia_press"])
        self.assertEqual(result.same_group_sources("eia_press"), ["eia_today"])

    def test_real_config_groups_are_distinct(self) -> None:
        """Девять источников образуют восемь независимых групп."""
        with patch(PATCH_FEED, return_value=[]):
            result = collect_news(CONFIG_PATH)

        groups = result.independence_groups()
        self.assertEqual(len(groups), 8, f"Ожидалось 8 групп, получено {groups}")
        self.assertEqual(sorted(groups["eia"]), ["eia_press", "eia_today"])
        self.assertEqual(groups["scmp"], ["scmp_news"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
