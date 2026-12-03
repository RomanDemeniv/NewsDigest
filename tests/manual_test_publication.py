"""Автономный офлайн-тест модели публикации ``src/publication.py``.

Сеть не используется: объекты ``SourceResult`` и ``NewsItem`` создаются
напрямую в тесте. Ничего не сохраняется на диск.

Запуск из корня проекта::

    python tests/manual_test_publication.py
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import asdict
from pathlib import Path

# При прямом запуске файла корень проекта не попадает в sys.path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.news_pipeline import PipelineResult, SourceResult  # noqa: E402
from src.publication import (  # noqa: E402
    Publication,
    build_publication,
    build_publications,
    make_publication_id,
)
from src.rss_collector import NewsItem  # noqa: E402


def make_item(
    title: str = "Заголовок новости",
    link: str = "https://example.org/news/1",
    summary: str | None = "Краткое описание",
    published: str | None = "2026-12-02T10:00:00Z",
    source: str = "Свободный текст из ленты",
    collected_at: str = "2026-12-02T12:00:00Z",
) -> NewsItem:
    """Настоящий NewsItem: структура публикации не подменяется."""
    return NewsItem(
        title=title,
        link=link,
        published=published,
        summary=summary,
        source=source,
        collected_at=collected_at,
    )


def make_batch(
    source_id: str = "src_a",
    feed_url: str = "https://example.org/a.xml",
    items: list[NewsItem] | None = None,
    independence_group: str | None = None,
    dedupe_group: str | None = None,
    topics: list[str] | None = None,
    tier: int = 3,
    reliability: str = "medium",
    duplicate_of: str | None = None,
) -> SourceResult:
    """SourceResult с метаданными, как их отдаёт news_pipeline."""
    return SourceResult(
        source_id=source_id,
        source_name=f"Источник {source_id}",
        feed_url=feed_url,
        items=items if items is not None else [],
        independence_group=independence_group or f"group_{source_id}",
        dedupe_group=dedupe_group or f"dedupe_{source_id}",
        topics=topics if topics is not None else ["tech"],
        tier=tier,
        reliability=reliability,
        duplicate_of=duplicate_of,
    )


class PublicationBuildTest(unittest.TestCase):
    """Проверки преобразования пары (SourceResult, NewsItem) в Publication."""

    def test_converts_all_fields(self) -> None:
        """Все поля публикации заполняются из пары источник + новость."""
        item = make_item(
            title="Запущено месторождение",
            link="https://example.org/oil/1",
            summary="Краткое описание события",
            published="2026-12-02T10:00:00Z",
            collected_at="2026-12-02T12:00:00Z",
        )
        batch = make_batch(
            source_id="eia_today",
            feed_url="https://www.eia.gov/rss/todayinenergy.xml",
            independence_group="eia",
            dedupe_group="eia_us_energy",
            topics=["oil_gas", "energy"],
            tier=1,
            reliability="high",
        )

        publication = build_publication(batch, item)

        self.assertIsInstance(publication, Publication)
        self.assertEqual(publication.source_id, "eia_today")
        self.assertEqual(publication.source_name, "Источник eia_today")
        self.assertEqual(
            publication.feed_url, "https://www.eia.gov/rss/todayinenergy.xml"
        )
        self.assertEqual(publication.independence_group, "eia")
        self.assertEqual(publication.dedupe_group, "eia_us_energy")
        self.assertEqual(publication.topics, ["oil_gas", "energy"])
        self.assertEqual(publication.tier, 1)
        self.assertEqual(publication.reliability, "high")
        self.assertEqual(publication.title, "Запущено месторождение")
        self.assertEqual(publication.link, "https://example.org/oil/1")
        self.assertEqual(
            publication.normalized_link, "https://example.org/oil/1"
        )
        self.assertEqual(publication.summary, "Краткое описание события")
        self.assertEqual(publication.published, "2026-12-02T10:00:00Z")
        self.assertEqual(publication.collected_at, "2026-12-02T12:00:00Z")
        self.assertEqual(len(publication.publication_id), 16)

    def test_topics_are_copied_not_shared(self) -> None:
        """Список тем копируется: публикация не меняет конфигурацию источника."""
        batch = make_batch(topics=["tech", "auto"])
        publication = build_publication(batch, make_item())

        self.assertEqual(publication.topics, ["tech", "auto"])
        self.assertIsNot(publication.topics, batch.topics)

        publication.topics.append("oil_gas")
        self.assertEqual(batch.topics, ["tech", "auto"])

    def test_source_id_comes_from_source_result_not_from_item(self) -> None:
        """source_id берётся из SourceResult, а не из свободного текста NewsItem."""
        item = make_item(source="Сырьевая игла")
        batch = make_batch(source_id="eia_today")

        publication = build_publication(batch, item)

        self.assertEqual(publication.source_id, "eia_today")
        self.assertNotEqual(publication.source_id, item.source)

    def test_none_summary_and_published_preserved(self) -> None:
        """Отсутствующие summary и published остаются None, а не подменяются."""
        publication = build_publication(
            make_batch(), make_item(summary=None, published=None)
        )

        self.assertIsNone(publication.summary)
        self.assertIsNone(publication.published)
        self.assertEqual(
            publication.collected_at,
            "2026-12-02T12:00:00Z",
            "Время сбора не должно попадать в published",
        )

    def test_normalized_link_and_id_ignore_tracking(self) -> None:
        """Разные формы одной ссылки дают одинаковый normalized_link и id."""
        batch = make_batch(source_id="gsmarena_news")
        first = build_publication(
            batch,
            make_item(link="https://Example.ORG/news/1/?utm_source=tg#top"),
        )
        second = build_publication(
            batch,
            make_item(link="https://example.org/news/1?fbclid=abc"),
        )

        self.assertEqual(first.normalized_link, "https://example.org/news/1")
        self.assertEqual(second.normalized_link, "https://example.org/news/1")
        self.assertEqual(first.publication_id, second.publication_id)

    # ------------------------------------------------------------------
    # Идентификаторы
    # ------------------------------------------------------------------

    def test_publication_ids_are_unique(self) -> None:
        """Разные ссылки дают разные идентификаторы."""
        batch = make_batch()
        first = build_publication(batch, make_item(link="https://example.org/1"))
        second = build_publication(batch, make_item(link="https://example.org/2"))

        self.assertNotEqual(first.publication_id, second.publication_id)

    def test_publication_id_depends_on_source(self) -> None:
        """Одна ссылка из разных источников даёт разные идентификаторы."""
        link = "https://example.org/shared"
        first = build_publication(make_batch("src_a"), make_item(link=link))
        second = build_publication(make_batch("src_b"), make_item(link=link))

        self.assertNotEqual(first.publication_id, second.publication_id)
        self.assertEqual(
            first.publication_id,
            make_publication_id("src_a", "https://example.org/shared"),
        )

    def test_publication_ids_are_stable_between_runs(self) -> None:
        """Повторная обработка тех же данных даёт те же идентификаторы."""
        item = make_item(link="https://example.org/stable")

        first = build_publication(make_batch("src_a"), item)
        second = build_publication(make_batch("src_a"), item)

        self.assertEqual(first.publication_id, second.publication_id)
        self.assertEqual(first.to_dict(), second.to_dict())

    # ------------------------------------------------------------------
    # Преобразование PipelineResult
    # ------------------------------------------------------------------

    def test_same_link_from_two_sources_kept_as_two_publications(self) -> None:
        """Одинаковая ссылка из разных источников не склеивается."""
        shared = "https://example.org/shared"
        result = PipelineResult(
            results={
                "src_a": make_batch("src_a", items=[make_item(link=shared)]),
                "src_b": make_batch("src_b", items=[make_item(link=shared)]),
            }
        )

        publications = build_publications(result)

        self.assertEqual(len(publications), 2, "Обе публикации должны сохраниться")
        self.assertEqual({p.source_id for p in publications}, {"src_a", "src_b"})
        self.assertEqual(len({p.publication_id for p in publications}), 2)
        self.assertEqual({p.normalized_link for p in publications}, {shared})

    def test_technical_duplicate_sources_produce_no_publications(self) -> None:
        """Источник-дубликат по feed_url не создаёт публикаций."""
        result = PipelineResult(
            results={
                "src_a": make_batch(
                    "src_a", items=[make_item(link="https://example.org/1")]
                ),
                "src_b": make_batch("src_b", duplicate_of="src_a"),
            }
        )

        publications = build_publications(result)

        self.assertEqual(len(publications), 1)
        self.assertEqual(publications[0].source_id, "src_a")

    def test_technical_duplicate_with_items_is_still_skipped(self) -> None:
        """Даже если у дубликата оказались публикации, они не учитываются."""
        result = PipelineResult(
            results={
                "src_b": make_batch(
                    "src_b",
                    items=[make_item(link="https://example.org/2")],
                    duplicate_of="src_a",
                )
            }
        )

        self.assertEqual(build_publications(result), [])

    def test_empty_pipeline_result(self) -> None:
        """Пустой результат даёт пустой список публикаций."""
        self.assertEqual(build_publications(PipelineResult()), [])

    def test_order_follows_configuration_and_feed(self) -> None:
        """Порядок: источники как в конфигурации, внутри — как в ленте."""
        first = make_item(title="A1", link="https://example.org/a1")
        second = make_item(title="A2", link="https://example.org/a2")
        third = make_item(title="B1", link="https://example.org/b1")
        result = PipelineResult(
            results={
                "src_a": make_batch("src_a", items=[first, second]),
                "src_b": make_batch("src_b", items=[third]),
            }
        )

        titles = [p.title for p in build_publications(result)]

        self.assertEqual(titles, ["A1", "A2", "B1"])

    def test_source_objects_are_not_modified(self) -> None:
        """Исходные NewsItem и SourceResult остаются прежними."""
        item = make_item(
            title="Исходная",
            link="https://example.org/keep?utm_source=x",
            summary="Описание",
        )
        batch = make_batch("src_a", items=[item])

        item_before = asdict(item)
        batch_before = asdict(batch)

        build_publications(PipelineResult(results={"src_a": batch}))

        self.assertEqual(asdict(item), item_before, "NewsItem изменился")
        self.assertEqual(asdict(batch), batch_before, "SourceResult изменился")
        self.assertIs(batch.items[0], item)


if __name__ == "__main__":
    unittest.main(verbosity=2)
