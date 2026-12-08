"""Автономный офлайн-тест сквозного сценария ``src/main.py``.

Сеть не используется: пакетный сбор подменяется заглушкой на уровне
``news_pipeline.collect_by_source``. Конфигурация при этом читается
настоящая — проверяется и она. Все файлы пишутся во временный каталог.

Запуск из корня проекта::

    python tests/manual_test_main.py
"""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

# При прямом запуске файла корень проекта не попадает в sys.path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.main import (  # noqa: E402
    CONFIG_PATH,
    EXIT_ALL_SOURCES_FAILED,
    EXIT_CRITICAL,
    SUMMARY_LIMIT,
    SUMMARY_MARKER,
    RunStats,
    format_stats,
    main,
    prepare_for_storage,
    run_collection,
    truncate_summary,
)
from src.news_pipeline import SourceResult  # noqa: E402
from src.publication import Publication, make_publication_id  # noqa: E402
from src.rss_collector import NewsItem  # noqa: E402
from src.storage import StorageError, load_publications  # noqa: E402

PATCH_COLLECT = "src.news_pipeline.collect_by_source"
PATCH_REPLACE = "src.storage.os.replace"


def make_item(title: str, link: str, summary: str | None = "Краткое описание") -> NewsItem:
    """Настоящая новость с полями, которые ожидает сборщик."""
    return NewsItem(
        title=title,
        link=link,
        published="2026-12-03T09:00:00Z",
        summary=summary,
        source="Лента",
        collected_at="2026-12-03T10:00:00Z",
    )


def make_batch(
    source: dict,
    items: list[NewsItem] | None = None,
    error: str | None = None,
) -> SourceResult:
    """Результат сбора для источника из конфигурации."""
    return SourceResult(
        source_id=source["id"],
        source_name=source.get("name"),
        feed_url=source["feed_url"],
        items=items if items is not None else [],
        independence_group=source.get("independence_group"),
        dedupe_group=source.get("dedupe_group"),
        topics=list(source.get("topics") or []),
        tier=source.get("tier"),
        reliability=source.get("reliability"),
        error=error,
        error_type="FeedFetchError" if error else None,
    )


def make_collector(
    items_per_source: int = 1,
    failing: frozenset[str] = frozenset(),
    summary: str | None = "Краткое описание",
):
    """Заглушка collect_by_source: реальные источники конфигурации + фейковые данные."""

    def fake(sources: list[dict], **kwargs: object) -> dict[str, SourceResult]:
        results: dict[str, SourceResult] = {}
        for source in sources:
            source_id = source["id"]
            if source_id in failing:
                results[source_id] = make_batch(source, error="Сеть недоступна")
                continue
            items = [
                make_item(
                    f"Новость {source_id} {index}",
                    f"https://example.org/{source_id}/{index}",
                    summary=summary,
                )
                for index in range(items_per_source)
            ]
            results[source_id] = make_batch(source, items=items)
        return results

    return fake


def make_publication(summary: str | None, link: str = "https://example.org/pub/1") -> Publication:
    """Публикация с заданным summary для проверок усечения."""
    return Publication(
        publication_id=make_publication_id("src_a", link),
        source_id="src_a",
        source_name="Источник src_a",
        feed_url="https://example.org/src_a.xml",
        independence_group="group_src_a",
        dedupe_group="dedupe_src_a",
        topics=["tech"],
        tier=3,
        reliability="medium",
        title="Заголовок",
        link=link,
        normalized_link=link,
        summary=summary,
        published="2026-12-03T09:00:00Z",
        collected_at="2026-12-03T10:00:00Z",
    )


class RunCollectionTest(unittest.TestCase):
    """Проверки сквозного прохода до файла."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        self.day = "2026-12-03"
        self.path = self.directory / f"publications_{self.day}.json"

    def run_once(self, collector) -> RunStats:
        with patch(PATCH_COLLECT, side_effect=collector):
            return run_collection(CONFIG_PATH, directory=self.directory, day=self.day)

    def test_successful_run_saves_publications(self) -> None:
        """Сбор, преобразование и сохранение проходят целиком."""
        stats = self.run_once(make_collector(items_per_source=2))

        self.assertTrue(self.path.exists(), "Файл публикаций должен быть создан")
        self.assertEqual(stats.sources_ok, 9, "В конфигурации девять активных источников")
        self.assertEqual(stats.sources_failed, 0)
        self.assertEqual(stats.collected, 18)
        self.assertEqual(stats.saved, 18)
        self.assertEqual(stats.skipped, 0)
        self.assertEqual(len(load_publications(self.path)), 18)

    def test_repeat_run_does_not_duplicate(self) -> None:
        """Повторный запуск не создаёт дубликатов."""
        collector = make_collector(items_per_source=2)
        self.run_once(collector)

        stats = self.run_once(collector)

        self.assertEqual(stats.collected, 18)
        self.assertEqual(stats.saved, 0, "Все публикации уже сохранены")
        self.assertEqual(stats.skipped, 18)
        self.assertEqual(len(load_publications(self.path)), 18)

    def test_error_source_does_not_stop_others(self) -> None:
        """Ошибка одного источника не мешает сохранить остальные."""
        stats = self.run_once(
            make_collector(items_per_source=1, failing=frozenset({"ixbt_news"}))
        )

        self.assertEqual(stats.sources_ok, 8)
        self.assertEqual(stats.sources_failed, 1)
        self.assertEqual(stats.collected, 8)
        self.assertEqual(stats.saved, 8)

        stored = load_publications(self.path)
        self.assertEqual(len(stored), 8)
        self.assertNotIn("ixbt_news", {item.source_id for item in stored})

    def test_empty_result(self) -> None:
        """Пустой результат создаёт пустое хранилище без ошибок."""
        stats = self.run_once(lambda sources, **kwargs: {})

        self.assertEqual(stats.collected, 0)
        self.assertEqual(stats.saved, 0)
        self.assertEqual(stats.skipped, 0)
        self.assertEqual(stats.sources_ok, 0)
        self.assertTrue(self.path.exists())
        self.assertEqual(load_publications(self.path), [])

    def test_saved_publications_match_collected(self) -> None:
        """В файл попадают те же публикации, что вернул конвейер."""
        stats = self.run_once(make_collector(items_per_source=1))

        stored = load_publications(stats.path)
        expected_links = {
            f"https://example.org/{source_id}/0"
            for source_id in (
                "energy_today",
                "eia_today",
                "eia_press",
                "cbr_press",
                "ixbt_news",
                "gsmarena_news",
                "kanobu_games",
                "gamesindustry_biz",
                "scmp_news",
            )
        }

        self.assertEqual({item.link for item in stored}, expected_links)
        self.assertEqual(len({item.publication_id for item in stored}), 9)

    def test_write_error_keeps_existing_data(self) -> None:
        """Ошибка записи не портит уже сохранённые публикации."""
        self.run_once(make_collector(items_per_source=1))
        before = self.path.read_text(encoding="utf-8")

        with patch(PATCH_REPLACE, side_effect=OSError("disk full")):
            with self.assertRaises(StorageError):
                self.run_once(make_collector(items_per_source=2))

        self.assertEqual(self.path.read_text(encoding="utf-8"), before)
        self.assertEqual(len(load_publications(self.path)), 9)

    def test_default_day_is_utc_today(self) -> None:
        """Без явной даты файл именуется текущей датой UTC."""
        before = datetime.now(timezone.utc).date().isoformat()
        with patch(PATCH_COLLECT, side_effect=make_collector(items_per_source=1)):
            stats = run_collection(CONFIG_PATH, directory=self.directory)
        after = datetime.now(timezone.utc).date().isoformat()

        name = Path(stats.path).name
        self.assertIn(
            name,
            {f"publications_{before}.json", f"publications_{after}.json"},
        )


class ReportingTest(unittest.TestCase):
    """Проверки сводки и кода возврата."""

    def test_format_stats_contains_numbers(self) -> None:
        """Сводка содержит все показатели запуска."""
        text = format_stats(
            RunStats(
                path="data/processed/publications_2026-12-03.json",
                sources_ok=6,
                sources_failed=1,
                collected=42,
                saved=17,
                skipped=25,
            )
        )

        for fragment in ("Источников обработано: 6", "Источников с ошибкой: 1",
                         "Публикаций собрано: 42", "Сохранено новых: 17",
                         "Пропущено (уже были): 25"):
            self.assertIn(fragment, text)

    def test_main_returns_zero_with_publications(self) -> None:
        """Успешный сбор с публикациями даёт код 0."""
        stats = RunStats("p.json", 6, 0, 10, 10, 0)
        out, err = io.StringIO(), io.StringIO()

        with patch("src.main.run_collection", return_value=stats), \
                redirect_stdout(out), redirect_stderr(err):
            code = main()

        self.assertEqual(code, 0)
        self.assertIn("Публикаций собрано: 10", out.getvalue())
        self.assertEqual(err.getvalue(), "")

    def test_main_returns_zero_when_no_news(self) -> None:
        """Пустой день — успешное выполнение, а не ошибка."""
        stats = RunStats("p.json", 6, 0, 0, 0, 0)
        out, err = io.StringIO(), io.StringIO()

        with patch("src.main.run_collection", return_value=stats), \
                redirect_stdout(out), redirect_stderr(err):
            code = main()

        self.assertEqual(code, 0, "Отсутствие новостей не является сбоем")
        self.assertIn("Публикаций собрано: 0", out.getvalue())
        self.assertEqual(err.getvalue(), "")

    def test_main_returns_zero_on_partial_failure(self) -> None:
        """Частичный сбой источников не делает запуск неуспешным."""
        stats = RunStats("p.json", 5, 1, 5, 5, 0)
        out, err = io.StringIO(), io.StringIO()

        with patch("src.main.run_collection", return_value=stats), \
                redirect_stdout(out), redirect_stderr(err):
            code = main()

        self.assertEqual(code, 0)
        self.assertEqual(err.getvalue(), "")

    def test_main_returns_nonzero_when_all_sources_failed(self) -> None:
        """Если все источники упали, запуск считается неуспешным."""
        stats = RunStats("p.json", 0, 6, 0, 0, 0)
        out, err = io.StringIO(), io.StringIO()

        with patch("src.main.run_collection", return_value=stats), \
                redirect_stdout(out), redirect_stderr(err):
            code = main()

        self.assertEqual(code, EXIT_ALL_SOURCES_FAILED)
        self.assertIn("Все источники завершились ошибкой", err.getvalue())

    def test_main_returns_critical_on_storage_error(self) -> None:
        """Ошибка хранилища даёт критический код возврата."""
        out, err = io.StringIO(), io.StringIO()

        with patch("src.main.run_collection", side_effect=StorageError("диск недоступен")), \
                redirect_stdout(out), redirect_stderr(err):
            code = main()

        self.assertEqual(code, EXIT_CRITICAL)
        self.assertIn("Критическая ошибка", err.getvalue())
        self.assertIn("диск недоступен", err.getvalue())

    def test_main_returns_critical_on_unexpected_error(self) -> None:
        """Непредвиденный сбой тоже даёт критический код, а не трейсбек."""
        out, err = io.StringIO(), io.StringIO()

        with patch("src.main.run_collection", side_effect=RuntimeError("сбой")), \
                redirect_stdout(out), redirect_stderr(err):
            code = main()

        self.assertEqual(code, EXIT_CRITICAL)
        self.assertIn("RuntimeError", err.getvalue())


class SummaryLimitTest(unittest.TestCase):
    """Проверки ограничения длины summary перед сохранением."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        self.day = "2026-12-03"
        self.path = self.directory / f"publications_{self.day}.json"

    def test_short_summary_kept(self) -> None:
        """Короткий summary сохраняется без изменений."""
        text = "Короткая аннотация без изменений"
        self.assertEqual(truncate_summary(text), text)

        border = "я" * SUMMARY_LIMIT
        self.assertEqual(truncate_summary(border), border, "Ровно лимит — уже не обрезаем")

    def test_long_summary_limited(self) -> None:
        """Длинный summary ограничивается и получает маркер."""
        text = "слово " * 400
        result = truncate_summary(text)

        self.assertIsNotNone(result)
        assert result is not None
        self.assertLessEqual(len(result), SUMMARY_LIMIT)
        self.assertTrue(result.endswith(SUMMARY_MARKER))
        self.assertTrue(text.startswith(result[: -len(SUMMARY_MARKER)]))

    def test_cut_on_word_boundary(self) -> None:
        """Обрезка идёт по границе слова, а не посреди слова."""
        text = "слово " * 400
        result = truncate_summary(text)

        assert result is not None
        body = result[: -len(SUMMARY_MARKER)]
        self.assertTrue(text.startswith(body + " "), "Слово не должно быть разорвано")

    def test_none_and_empty(self) -> None:
        """None и пустая строка обрабатываются корректно."""
        self.assertIsNone(truncate_summary(None))
        self.assertEqual(truncate_summary(""), "")

    def test_prepare_does_not_modify_original(self) -> None:
        """Подготовка к сохранению не меняет исходную Publication."""
        original = make_publication(summary="д" * 2000)

        prepared = prepare_for_storage([original])

        self.assertIsNot(prepared[0], original)
        self.assertEqual(
            len(original.summary or ""), 2000, "Полный текст остаётся в исходном объекте"
        )
        self.assertLessEqual(len(prepared[0].summary or ""), SUMMARY_LIMIT)
        self.assertEqual(prepared[0].publication_id, original.publication_id)

    def test_saved_json_has_limited_summary(self) -> None:
        """В сохранённом JSON summary не длиннее лимита."""
        long_summary = "текст " * 300
        collector = make_collector(items_per_source=1, summary=long_summary)

        with patch(PATCH_COLLECT, side_effect=collector):
            stats = run_collection(CONFIG_PATH, directory=self.directory, day=self.day)

        stored = load_publications(stats.path)
        self.assertEqual(len(stored), 9)
        for publication in stored:
            self.assertLessEqual(len(publication.summary or ""), SUMMARY_LIMIT)
            self.assertTrue((publication.summary or "").endswith(SUMMARY_MARKER))

    def test_repeat_save_after_truncation(self) -> None:
        """Повторное сохранение уже усечённых публикаций не меняет файл."""
        collector = make_collector(items_per_source=1, summary="т" * 1200)

        with patch(PATCH_COLLECT, side_effect=collector):
            first = run_collection(CONFIG_PATH, directory=self.directory, day=self.day)
            before = self.path.read_text(encoding="utf-8")
            second = run_collection(CONFIG_PATH, directory=self.directory, day=self.day)

        self.assertEqual(first.saved, 9)
        self.assertEqual(second.saved, 0)
        self.assertEqual(second.skipped, 9)
        self.assertEqual(self.path.read_text(encoding="utf-8"), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
