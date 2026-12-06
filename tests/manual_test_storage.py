"""Автономный офлайн-тест хранилища ``src/storage.py``.

Сеть не используется. Все файлы создаются во временном каталоге
(``tempfile.TemporaryDirectory``), реальный ``data/processed/`` не трогается.

Запуск из корня проекта::

    python tests/manual_test_storage.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

# При прямом запуске файла корень проекта не попадает в sys.path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.publication import Publication, make_publication_id  # noqa: E402
from src.storage import (  # noqa: E402
    SCHEMA_VERSION,
    StorageError,
    append_publications,
    load_publications,
    publications_path,
    save_publications,
)


def make_publication(
    title: str = "Запущено месторождение",
    link: str = "https://example.org/news/1",
    source_id: str = "src_a",
    summary: str | None = "Краткое описание",
    published: str | None = "2026-12-03T10:00:00Z",
    origin: str = "rss",
    search_topic: str | None = None,
    authority: int | None = None,
    rerank_score: float | None = None,
    description_source: str | None = None,
    source_domain: str | None = None,
    source_metadata: dict | None = None,
) -> Publication:
    """Публикация с полным набором полей."""
    return Publication(
        publication_id=make_publication_id(source_id, link),
        source_id=source_id,
        source_name=f"Источник {source_id}",
        feed_url=f"https://example.org/{source_id}.xml",
        independence_group=f"group_{source_id}",
        dedupe_group=f"dedupe_{source_id}",
        topics=["tech"],
        tier=3,
        reliability="medium",
        title=title,
        link=link,
        normalized_link=link,
        summary=summary,
        published=published,
        collected_at="2026-12-03T12:00:00Z",
        origin=origin,
        search_topic=search_topic,
        authority=authority,
        rerank_score=rerank_score,
        description_source=description_source,
        source_domain=source_domain,
        source_metadata=source_metadata,
    )


class StorageTest(unittest.TestCase):
    """Проверки сохранения, загрузки и добавления публикаций."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        self.path = self.directory / "publications_2026-12-03.json"

    # ------------------------------------------------------------------
    # Базовые сценарии
    # ------------------------------------------------------------------

    def test_save_and_load_roundtrip(self) -> None:
        """Все поля публикации сохраняются и читаются без потерь."""
        original = make_publication()
        save_publications(self.path, [original])

        loaded = load_publications(self.path)

        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0], original)
        self.assertEqual(asdict(loaded[0]), asdict(original))

    def test_russian_characters_are_readable(self) -> None:
        """Кириллица пишется как есть, без \\u-экранирования."""
        save_publications(self.path, [make_publication(title="Запущено месторождение")])

        raw = self.path.read_text(encoding="utf-8")

        self.assertIn("Запущено месторождение", raw)
        self.assertNotIn("\\u04", raw)

    def test_empty_list_is_saved(self) -> None:
        """Пустой список создаёт корректный файл с пустым массивом."""
        save_publications(self.path, [])

        self.assertTrue(self.path.exists())
        self.assertEqual(load_publications(self.path), [])

    def test_missing_file_is_empty_storage(self) -> None:
        """Отсутствующий файл — это пустое хранилище, а не ошибка."""
        self.assertEqual(load_publications(self.directory / "nope.json"), [])

    def test_append_adds_new_publications(self) -> None:
        """Добавление дописывает новые публикации, не теряя старые."""
        first = make_publication(link="https://example.org/1")
        second = make_publication(link="https://example.org/2")
        third = make_publication(link="https://example.org/3")

        save_publications(self.path, [first])
        added = append_publications(self.path, [second, third])

        self.assertEqual({item.publication_id for item in added}, {second.publication_id, third.publication_id})
        stored = load_publications(self.path)
        self.assertEqual(len(stored), 3)
        self.assertEqual(
            {item.publication_id for item in stored},
            {first.publication_id, second.publication_id, third.publication_id},
        )

    def test_append_ignores_already_saved_publications(self) -> None:
        """Повторное добавление той же публикации ничего не меняет."""
        publication = make_publication()
        save_publications(self.path, [publication])
        before = self.path.read_text(encoding="utf-8")

        added = append_publications(self.path, [publication])

        self.assertEqual(added, [])
        self.assertEqual(len(load_publications(self.path)), 1)
        self.assertEqual(self.path.read_text(encoding="utf-8"), before)

    def test_same_link_from_different_sources(self) -> None:
        """Одинаковая ссылка из разных источников хранится как две записи."""
        shared = "https://example.org/shared"
        left = make_publication(link=shared, source_id="src_a")
        right = make_publication(link=shared, source_id="src_b")

        save_publications(self.path, [left, right])
        stored = load_publications(self.path)

        self.assertEqual(len(stored), 2)
        self.assertEqual({item.source_id for item in stored}, {"src_a", "src_b"})
        self.assertNotEqual(left.publication_id, right.publication_id)

    def test_duplicate_ids_within_input_are_collapsed(self) -> None:
        """Повторы по publication_id внутри одного вызова не дублируются."""
        publication = make_publication()

        save_publications(self.path, [publication, publication])

        self.assertEqual(len(load_publications(self.path)), 1)

    # ------------------------------------------------------------------
    # Ошибки чтения
    # ------------------------------------------------------------------

    def test_corrupted_json_raises(self) -> None:
        """Повреждённый JSON даёт понятную ошибку."""
        self.path.write_text("{не json", encoding="utf-8")

        with self.assertRaises(StorageError) as ctx:
            load_publications(self.path)

        self.assertIn("некорректный JSON", str(ctx.exception))

    def test_invalid_structure_raises(self) -> None:
        """Некорректная структура файла отклоняется с указанием причины."""
        base_publication = asdict(make_publication())

        cases = {
            "root_list": [],
            "bad_schema": {"schema_version": 99, "publications": []},
            "publications_not_list": {"schema_version": SCHEMA_VERSION, "publications": {}},
            "missing_field": {
                "schema_version": SCHEMA_VERSION,
                "publications": [
                    {key: value for key, value in base_publication.items() if key != "link"}
                ],
            },
            "unknown_field": {
                "schema_version": SCHEMA_VERSION,
                "publications": [{**base_publication, "extra": 1}],
            },
            "bad_tier": {
                "schema_version": SCHEMA_VERSION,
                "publications": [{**base_publication, "tier": True}],
            },
            "bad_topics": {
                "schema_version": SCHEMA_VERSION,
                "publications": [{**base_publication, "topics": "tech"}],
            },
            "bad_title": {
                "schema_version": SCHEMA_VERSION,
                "publications": [{**base_publication, "title": 123}],
            },
        }

        for name, payload in cases.items():
            with self.subTest(case=name):
                self.path.write_text(
                    json.dumps(payload, ensure_ascii=False), encoding="utf-8"
                )
                with self.assertRaises(StorageError):
                    load_publications(self.path)

    # ------------------------------------------------------------------
    # Ошибки записи
    # ------------------------------------------------------------------

    def test_write_error_keeps_old_data(self) -> None:
        """При ошибке записи старый файл остаётся нетронутым."""
        old = make_publication(link="https://example.org/old")
        save_publications(self.path, [old])
        before = self.path.read_text(encoding="utf-8")

        with patch("src.storage.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(StorageError):
                save_publications(self.path, [make_publication(link="https://example.org/new")])

        self.assertEqual(self.path.read_text(encoding="utf-8"), before)
        self.assertEqual(
            [item.publication_id for item in load_publications(self.path)],
            [old.publication_id],
        )
        self.assertEqual(
            sorted(item.name for item in self.directory.iterdir()),
            [self.path.name],
            "Временный файл должен быть удалён",
        )

    def test_write_error_does_not_create_file(self) -> None:
        """Неудачная запись не оставляет ни файла, ни временных обломков."""
        with patch("src.storage.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(StorageError):
                save_publications(self.path, [make_publication()])

        self.assertFalse(self.path.exists())
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_append_write_error_keeps_old_data(self) -> None:
        """Ошибка записи при добавлении не портит накопленный файл."""
        old = make_publication(link="https://example.org/old")
        save_publications(self.path, [old])
        before = self.path.read_text(encoding="utf-8")

        with patch("src.storage.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(StorageError):
                append_publications(self.path, [make_publication(link="https://example.org/new")])

        self.assertEqual(self.path.read_text(encoding="utf-8"), before)

    # ------------------------------------------------------------------
    # Детерминированность и неизменность данных
    # ------------------------------------------------------------------

    def test_order_is_deterministic(self) -> None:
        """Порядок не зависит от порядка добавления."""
        first = make_publication(link="https://example.org/1", published="2026-12-03T09:00:00Z")
        second = make_publication(link="https://example.org/2", published="2026-12-03T11:00:00Z")
        third = make_publication(link="https://example.org/3", published=None)

        left = self.directory / "left.json"
        right = self.directory / "right.json"
        save_publications(left, [first, second, third])
        save_publications(right, [third, second, first])

        self.assertEqual(left.read_bytes(), right.read_bytes())

        stored = load_publications(left)
        self.assertEqual(stored[0].publication_id, second.publication_id, "Свежие сверху")
        self.assertEqual(stored[-1].publication_id, third.publication_id, "Без даты — в конце")

    def test_publications_are_not_modified(self) -> None:
        """Сохранение не меняет исходные объекты Publication."""
        publication = make_publication()
        before = asdict(publication)

        save_publications(self.path, [publication])
        append_publications(self.path, [publication])
        load_publications(self.path)

        self.assertEqual(asdict(publication), before)

    def test_publications_path_builds_name(self) -> None:
        """Имя файла собирается из даты сбора."""
        path = publications_path("2026-12-03", self.directory)

        self.assertEqual(path.name, "publications_2026-12-03.json")
        self.assertEqual(path.parent, self.directory)

    def test_publications_path_rejects_bad_date(self) -> None:
        """Некорректная дата отклоняется."""
        for bad in ("2026-13-01", "03.12.2026", "", "2026-12-3"):
            with self.subTest(day=bad):
                with self.assertRaises(ValueError):
                    publications_path(bad, self.directory)


class SchemaVersionTest(unittest.TestCase):
    """Совместимость схемы: файлы версий 1–2 читаются, версия 3 пишется."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        self.path = self.directory / "publications_2026-12-03.json"

    def test_saved_file_declares_v3(self) -> None:
        """Новый файл пишется со схемой версии 3."""
        save_publications(self.path, [make_publication()])
        payload = json.loads(self.path.read_text(encoding="utf-8"))

        self.assertEqual(payload["schema_version"], SCHEMA_VERSION)
        self.assertEqual(SCHEMA_VERSION, 3)

    def test_search_origin_roundtrip(self) -> None:
        """Поля активного поиска и метаданные источника сохраняются."""
        original = make_publication(
            origin="search",
            search_topic="gadgets",
            authority=3,
            rerank_score=1.75,
            description_source="search_summary",
            source_domain="example.org",
            source_metadata={
                "site_name": "Example News",
                "authority": 3,
                "rerank_score": 1.75,
                "topic": "gadgets",
            },
        )

        save_publications(self.path, [original])
        loaded = load_publications(self.path)[0]

        self.assertEqual(loaded.origin, "search")
        self.assertEqual(loaded.search_topic, "gadgets")
        self.assertEqual(loaded.authority, 3)
        self.assertAlmostEqual(loaded.rerank_score or 0.0, 1.75)
        self.assertEqual(loaded.description_source, "search_summary")
        self.assertEqual(loaded.source_domain, "example.org")
        self.assertEqual(loaded.source_metadata["site_name"], "Example News")

    def test_v1_file_without_new_fields_is_readable(self) -> None:
        """Файл старой схемы не требует миграции и получает значения по умолчанию."""
        legacy = asdict(make_publication())
        for name in (
            "origin",
            "search_topic",
            "authority",
            "rerank_score",
            "description_source",
            "source_domain",
            "source_metadata",
        ):
            legacy.pop(name)
        payload = {"schema_version": 1, "publications": [legacy]}
        self.path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        loaded = load_publications(self.path)

        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].origin, "rss")
        self.assertIsNone(loaded[0].search_topic)
        self.assertIsNone(loaded[0].authority)
        self.assertIsNone(loaded[0].rerank_score)
        self.assertIsNone(loaded[0].description_source)
        self.assertIsNone(loaded[0].source_domain)
        self.assertIsNone(loaded[0].source_metadata)

    def test_v2_file_without_source_fields_is_readable(self) -> None:
        """Файл версии 2 читается: домен и метаданные получают None."""
        record = asdict(make_publication(origin="search", search_topic="tech"))
        record.pop("source_domain")
        record.pop("source_metadata")
        payload = {"schema_version": 2, "publications": [record]}
        self.path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        loaded = load_publications(self.path)

        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].origin, "search")
        self.assertIsNone(loaded[0].source_domain)
        self.assertIsNone(loaded[0].source_metadata)

    def test_unknown_origin_raises(self) -> None:
        """origin ограничен значениями rss/search."""
        record = asdict(make_publication())
        record["origin"] = "telegram"
        payload = {"schema_version": SCHEMA_VERSION, "publications": [record]}
        self.path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        with self.assertRaises(StorageError):
            load_publications(self.path)

    def test_unsupported_schema_raises(self) -> None:
        """Незнакомая версия схемы отклоняется."""
        payload = {"schema_version": SCHEMA_VERSION + 1, "publications": []}
        self.path.write_text(json.dumps(payload), encoding="utf-8")

        with self.assertRaises(StorageError):
            load_publications(self.path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
