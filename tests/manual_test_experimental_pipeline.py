"""Офлайн-интеграционный тест экспериментальной точки входа 3.4.

Проверяется соединение этапов в одном прогоне и сохранение диагностики:
передача остатка поискового бюджета, воронка, артефакты, отсутствие полных
текстов в ``evidence.json``, композиция и C/R в ``edition.json``, устойчивость
к ошибке этапа. Сети и платных запросов нет: этапы подменяются заготовками.

Запуск из корня проекта::

    python tests/manual_test_experimental_pipeline.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import experimental_pipeline as ep  # noqa: E402
from src.active_search import SearchRunResult, SearchStats  # noqa: E402
from src.analytical_edition import (  # noqa: E402
    ISSUE_READY,
    AnalyticalConfig,
    AnalyticalIssue,
    AnalyticalMaterial,
    AnalyticalStats,
    MaterialFact,
)
from src.editorial_selection import (  # noqa: E402
    SFactors,
    SelectedEvent,
    SelectionConfig,
    SelectionError,
    SelectionResult,
    SelectionStats,
)
from src.enrichment import (  # noqa: E402
    ACCESS_READ,
    FETCH_OK,
    EnrichmentConfig,
    EnrichmentResult,
    EnrichmentStats,
    EventEvidence,
    EventEnrichmentStats,
    EvidenceSource,
)
from src.news_pipeline import PipelineResult  # noqa: E402
from src.publication import ORIGIN_RSS, ORIGIN_SEARCH, Publication  # noqa: E402
from src.rss_collector import _normalize_link  # noqa: E402

ISSUE_DATE = "2026-12-06"
CUTOFF = datetime(2026, 12, 6, 10, 0, tzinfo=timezone.utc)


def make_publication(
    publication_id: str,
    title: str,
    *,
    origin: str = ORIGIN_RSS,
    summary: str | None = "Краткое описание материала.",
) -> Publication:
    """Публикация с заданным происхождением и описанием."""
    link = f"https://example.org/{publication_id}"
    search = origin == ORIGIN_SEARCH
    return Publication(
        publication_id=publication_id,
        source_id="search:example.org" if search else "example",
        source_name="Пример" if not search else "example.org",
        feed_url="https://example.org/feed.xml",
        independence_group="example",
        dedupe_group="example",
        topics=["tech"],
        tier=2,
        reliability="high",
        title=title,
        link=link,
        normalized_link=_normalize_link(link),
        summary=summary,
        published="2026-12-06T08:00:00Z",
        collected_at="2026-12-06T10:00:00Z",
        origin=origin,
        search_topic="tech" if search else None,
        source_domain="example.org" if search else None,
    )


def make_event(publication_ids: tuple[str, ...]) -> SelectedEvent:
    """Отобранное событие с высокой значимостью."""
    return SelectedEvent(
        event_id="ev-01",
        title="Событие для проверки конвейера",
        kind="event",
        change="Существенное изменение.",
        publication_ids=publication_ids,
        primary_topic="tech",
        secondary_topics=(),
        factors=SFactors(
            scale=5, relevance=5, economics=4, novelty=4, long_term=4
        ),
        significance=90.0,
        significance_rationale="Высокий масштаб.",
        evidence_limits="Один источник.",
        verification=("Проверить первоисточник",),
        batches=(0,),
    )


def make_source(publication_id: str) -> EvidenceSource:
    """Прочитанный источник без текста в объекте."""
    return EvidenceSource(
        source_id=publication_id,
        url=f"https://example.org/{publication_id}",
        normalized_url=_normalize_link(f"https://example.org/{publication_id}"),
        domain="example.org",
        origin=ORIGIN_RSS,
        discovery="event_publication",
        title="Источник",
        date="2026-12-06T08:00:00Z",
        date_precision="exact",
        independence_group="example",
        access=ACCESS_READ,
        fetch_status=FETCH_OK,
        failure_kind=None,
        text="Текст источника остаётся только в памяти.",
        description="Описание источника.",
        truncated=False,
        limits=(),
        error=None,
        reused=False,
        authority=None,
        tier=2,
        reliability="high",
    )


def make_material() -> AnalyticalMaterial:
    """Материал выпуска с C/R и ссылкой на публикацию."""
    return AnalyticalMaterial(
        event_id="ev-01",
        title="Материал экспериментального выпуска",
        info_type="fact",
        facts=(MaterialFact(text="Проверенный факт.", source_ids=("pub-1",)),),
        statements=(),
        analysis=("Аналитический вывод.",),
        context="Контекст события.",
        figures=("42",),
        consequences="Последствия для читателя.",
        personal_relevance=None,
        checkpoints=("Следить за развитием",),
        uncertainty="Данных мало.",
        confidence=3,
        readiness=2,
        confidence_rationale="Один источник.",
        readiness_rationale="Факт подтверждён.",
        format="B",
        significance=90.0,
        primary_topic="tech",
        source_ids=("pub-1",),
    )


def make_issue(material: AnalyticalMaterial) -> AnalyticalIssue:
    """Выпуск с одним материалом в главном блоке."""
    stats = AnalyticalStats(
        events_input=1,
        events_sent=1,
        batches=1,
        batch_sizes=[1],
        materials_returned=1,
        materials_kept=1,
        lead_present=True,
        main_count=1,
        requests=1,
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        usage_available=True,
    )
    return AnalyticalIssue(
        day_picture="Картина дня для проверки.",
        lead=material,
        main=(material,),
        additional=(),
        checkpoints=("Контрольная точка",),
        coverage_limits=("Ограничение охвата",),
        status=ISSUE_READY,
        stats=stats,
        config=AnalyticalConfig(),
    )


def make_search_result(publications: list[Publication]) -> SearchRunResult:
    """Успешный активный поиск с израсходованным бюджетом."""
    return SearchRunResult(
        publications=publications,
        stats=SearchStats(
            enabled=True,
            queries_planned=36,
            queries_run=36,
            queries_ok=36,
            queries_failed=0,
            hits_total=40,
            hits_kept=len(publications),
        ),
    )


def make_selection(publication: Publication) -> SelectionResult:
    """Результат отбора с одним событием."""
    event = make_event((publication.publication_id,))
    return SelectionResult(
        events=[event],
        publications={publication.publication_id: publication},
        stats=SelectionStats(
            input_publications=2,
            candidates=2,
            sent=2,
            batches=1,
            batch_sizes=[2],
            events_returned=1,
            events_kept=1,
            prompt_tokens=100,
            completion_tokens=50,
        ),
        config=SelectionConfig(),
    )


def make_enrichment(
    selection: SelectionResult,
) -> EnrichmentResult:
    """Результат обогащения с одним полным событием."""
    event = selection.events[0]
    item = EventEvidence(
        event=event,
        sources=(make_source(event.publication_ids[0]),),
        status="enriched",
        constraints=("Независимость не подтверждена.",),
        search_queries=(),
        stats=EventEnrichmentStats(
            fetches_attempted=1,
            fetches_ok=1,
            sources_total=1,
            sources_read=1,
            text_chars=40,
        ),
    )
    return EnrichmentResult(
        items=[item],
        stats=EnrichmentStats(
            events_total=1,
            events_enriched=1,
            fetches_attempted=1,
            fetches_ok=1,
            sources_total=1,
            sources_read=1,
            text_chars=40,
        ),
        config=EnrichmentConfig(),
    )


class PipelineRunTest(unittest.TestCase):
    """Сквозное соединение этапов и артефакты эксперимента."""

    def _run(self, directory: str, captured: dict | None = None, probe=None):
        """Выполнить прогон с подменёнными этапами."""
        rss_publication = make_publication("pub-1", "RSS-материал")
        search_publication = make_publication(
            "pub-2", "Поисковый материал", origin=ORIGIN_SEARCH
        )
        search_result = make_search_result([search_publication])
        selection = make_selection(rss_publication)
        enrichment = make_enrichment(selection)
        issue = make_issue(make_material())

        def fake_enrich(selection_arg, *, config, client=None):
            if captured is not None:
                captured["enrichment_config"] = config
            return enrichment

        with patch.object(
            ep,
            "_collect_rss",
            return_value=(PipelineResult(results={}), [rss_publication]),
        ), patch.object(ep, "_collect_search", return_value=search_result), \
                patch.object(ep, "select_events", return_value=selection), \
                patch.object(ep, "enrich_events", side_effect=fake_enrich), \
                patch.object(ep, "run_analytical_edition", return_value=issue):
            run = ep.run_experiment(
                issue_date=ISSUE_DATE, cutoff=CUTOFF, probe=probe
            )
        paths = ep.write_artifacts(run, directory)
        return run, paths

    def test_artifacts_and_funnel(self) -> None:
        """Все шесть файлов создаются, воронка посчитана."""
        with tempfile.TemporaryDirectory() as directory:
            captured: dict = {}
            run, paths = self._run(directory, captured)

            self.assertFalse(run.errors)
            self.assertEqual(
                {path.name for path in paths.values()},
                {
                    "digest.md",
                    "report.md",
                    "candidates.json",
                    "selection.json",
                    "evidence.json",
                    "edition.json",
                },
            )
            for path in paths.values():
                self.assertTrue(path.is_file(), path)
                self.assertGreater(path.stat().st_size, 0, path)

            report = paths["report"].read_text(encoding="utf-8")
            self.assertIn("## Воронка", report)
            self.assertIn("| Собрано | 2 публикаций", report)
            self.assertIn("| Отобрано событий | 1 |", report)
            self.assertIn("## API, токены и стоимость", report)

            digest = paths["digest"].read_text(encoding="utf-8")
            self.assertIn("Материал экспериментального выпуска", digest)
            self.assertIn("## Служебный раздел выпуска", digest)
            self.assertIn("C-3, R-2", digest)

    def test_probe_metrics_are_reported(self) -> None:
        """Пробный запрос и полная длительность попадают в отчёт."""
        with tempfile.TemporaryDirectory() as directory:
            _, paths = self._run(
                directory,
                probe={
                    "duration_seconds": 16.7,
                    "finish_reasons": {"stop": 1},
                    "events_returned": 18,
                    "prompt_tokens": 5448,
                    "completion_tokens": 4420,
                    "total_tokens": 9868,
                },
            )
            report = paths["report"].read_text(encoding="utf-8")
            self.assertIn("Пробный запрос отбора до возобновления", report)
            self.assertIn("16.7 с", report)
            self.assertIn("событий 18", report)
            self.assertIn("Полная длительность эксперимента", report)

    def test_budget_handoff_and_candidates(self) -> None:
        """Остаток поиска передан обогащению; пул сохранён с описаниями."""
        with tempfile.TemporaryDirectory() as directory:
            captured: dict = {}
            _, paths = self._run(directory, captured)

            config = captured["enrichment_config"]
            self.assertEqual(config.shared_search_used, 36)
            self.assertEqual(config.effective_search_budget, 4)

            candidates = json.loads(
                paths["candidates"].read_text(encoding="utf-8")
            )
            self.assertEqual(len(candidates["publications"]), 2)
            titles = [item["title"] for item in candidates["publications"]]
            self.assertIn("RSS-материал", titles)
            self.assertIn("Поисковый материал", titles)
            for item in candidates["publications"]:
                self.assertIn("link", item)
                self.assertIn("published", item)
                self.assertIn("description", item)

    def test_evidence_has_no_full_texts(self) -> None:
        """В evidence.json нет ключа text и полных текстов статей."""
        with tempfile.TemporaryDirectory() as directory:
            _, paths = self._run(directory)
            payload = json.loads(
                paths["evidence"].read_text(encoding="utf-8")
            )
            self.assertFalse(payload["texts_included"])

            def walk(value) -> None:
                if isinstance(value, dict):
                    self.assertNotIn("text", value)
                    for child in value.values():
                        walk(child)
                elif isinstance(value, list):
                    for child in value:
                        walk(child)

            walk(payload)

    def test_edition_contains_cr_and_composition(self) -> None:
        """edition.json содержит C/R, композицию и блоки выпуска."""
        with tempfile.TemporaryDirectory() as directory:
            _, paths = self._run(directory)
            payload = json.loads(
                paths["edition"].read_text(encoding="utf-8")
            )
            self.assertEqual(payload["status"], ISSUE_READY)
            self.assertEqual(payload["lead"]["confidence"]["label"], "C-3")
            self.assertEqual(payload["lead"]["readiness"]["label"], "R-2")
            self.assertEqual(payload["main_event_ids"], ["ev-01"])
            self.assertIn("materials_not_rendered", payload)
            self.assertEqual(payload["day_picture"], "Картина дня для проверки.")

    def test_naive_cutoff_rejected(self) -> None:
        """Cutoff без часового пояса не принимается."""
        with self.assertRaises(ValueError):
            ep.run_experiment(
                issue_date=ISSUE_DATE,
                cutoff=datetime(2026, 12, 6, 10, 0),
            )


class StageFailureTest(unittest.TestCase):
    """Ошибка этапа не мешает сохранить диагностику."""

    def test_selection_error_is_reported(self) -> None:
        """Сбой отбора без статистики попадает в report.md и digest.md."""
        with tempfile.TemporaryDirectory() as directory:
            publication = make_publication("pub-1", "RSS-материал")
            search_result = make_search_result([])
            with patch.object(
                ep,
                "_collect_rss",
                return_value=(PipelineResult(results={}), [publication]),
            ), patch.object(
                ep, "_collect_search", return_value=search_result
            ), patch.object(
                ep,
                "select_events",
                side_effect=SelectionError("модель вернула ошибку"),
            ):
                run = ep.run_experiment(
                    issue_date=ISSUE_DATE, cutoff=CUTOFF
                )
                paths = ep.write_artifacts(run, directory)

            self.assertIn("selection", run.errors)
            report = paths["report"].read_text(encoding="utf-8")
            self.assertIn("план восстановлен", report)
            self.assertIn("модель вернула ошибку", report)
            digest = paths["digest"].read_text(encoding="utf-8")
            self.assertIn("не сформирован", digest)

    def test_selection_error_keeps_stats_usage_and_finish_reason(self) -> None:
        """SelectionError несёт статистику, usage и причину отказа."""
        with tempfile.TemporaryDirectory() as directory:
            publication = make_publication("pub-1", "RSS-материал")
            stats = SelectionStats(
                input_publications=1,
                candidates=1,
                sent=1,
                batches=1,
                batch_sizes=[1],
                failed_batches=[
                    "пакет 1: ответ обрезан (finish_reason=length, "
                    "max_tokens=8192)"
                ],
                requests=1,
                parsed_batches=0,
                finish_reasons={"length": 1},
                prompt_tokens=900,
                completion_tokens=8192,
                total_tokens=9092,
            )
            error = SelectionError(
                "Отбор не выполнен: пакет 1: ответ обрезан",
                stats=stats,
                failures=stats.failed_batches,
                finish_reasons=stats.finish_reasons,
                usage={
                    "prompt_tokens": 900,
                    "completion_tokens": 8192,
                    "total_tokens": 9092,
                },
            )
            with patch.object(
                ep,
                "_collect_rss",
                return_value=(PipelineResult(results={}), [publication]),
            ), patch.object(
                ep, "_collect_search", return_value=make_search_result([])
            ), patch.object(ep, "select_events", side_effect=error):
                run = ep.run_experiment(
                    issue_date=ISSUE_DATE, cutoff=CUTOFF
                )
                paths = ep.write_artifacts(run, directory)

            self.assertIs(run.selection_stats, stats)
            self.assertEqual(run.selection_requests, 1)
            selection = json.loads(
                paths["selection"].read_text(encoding="utf-8")
            )
            self.assertEqual(selection["status"], "failed")
            self.assertEqual(selection["requests"], 1)
            self.assertEqual(selection["finish_reasons"], {"length": 1})
            self.assertEqual(selection["usage"]["completion_tokens"], 8192)
            self.assertIn("обрезан", "; ".join(selection["failures"]))

            report = paths["report"].read_text(encoding="utf-8")
            self.assertIn("ответ обрезан", report)
            self.assertIn("Статистика отбора сохранена из исключения", report)
            self.assertIn("finish_reason=length", report)
            self.assertIn("8192", report)

    def test_resume_from_candidates_skips_rss_and_search(self) -> None:
        """Возобновление читает пул из candidates.json и передаёт checkpoint."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidates.json"
            payload = {
                "issue_date": ISSUE_DATE,
                "cutoff": "2026-12-06T10:00:00Z",
                "description_limit": 500,
                "stats": {
                    "total": 1,
                    "rss_count": 1,
                    "search_count": 0,
                    "queries_planned": 36,
                    "queries_ok": 36,
                    "themes_covered": 8,
                },
                "rss": {
                    "sources_enabled": 7,
                    "sources_ok": 7,
                    "sources_failed": 0,
                    "technical_duplicates": 0,
                    "errors": [],
                },
                "search": {
                    "enabled": True,
                    "queries_planned": 36,
                    "queries_run": 36,
                    "queries_ok": 36,
                    "queries_failed": 0,
                    "hits_total": 40,
                    "hits_kept": 0,
                },
                "publications": [
                    {
                        "publication_id": "pub-r1",
                        "title": "RSS-материал",
                        "description": "Описание",
                        "published": "2026-12-06T09:00:00Z",
                        "link": "https://example.org/r1",
                        "origin": "rss",
                        "source_id": "src1",
                        "source_name": "Источник",
                        "tier": 3,
                        "reliability": "medium",
                        "topic": "tech",
                        "topic_label": "Технологии и ИИ",
                    }
                ],
            }
            path.write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
            captured: dict = {}

            def fake_select(pool, *, config, client, checkpoint=None):
                captured["pool"] = pool
                captured["checkpoint"] = checkpoint
                return SelectionResult(
                    events=[],
                    publications={},
                    stats=SelectionStats(
                        input_publications=len(pool.publications),
                        candidates=len(pool.publications),
                        sent=len(pool.publications),
                        batches=1,
                    ),
                    config=config,
                )

            checkpoint_path = Path(directory) / "selection_checkpoint.json"
            with patch.object(
                ep,
                "_collect_rss",
                side_effect=AssertionError("RSS не должен запускаться"),
            ), patch.object(
                ep,
                "_collect_search",
                side_effect=AssertionError("поиск не должен запускаться"),
            ), patch.object(ep, "select_events", side_effect=fake_select):
                run = ep.run_experiment(
                    issue_date=ISSUE_DATE,
                    cutoff=CUTOFF,
                    resume_from=path,
                    checkpoint_path=checkpoint_path,
                )

            self.assertEqual(len(captured["pool"].publications), 1)
            self.assertEqual(
                captured["pool"].publications[0].origin, ORIGIN_RSS
            )
            self.assertIsNotNone(captured["checkpoint"])
            self.assertEqual(run.resume["saved_cutoff"], "2026-12-06T10:00:00Z")
            self.assertEqual(run.resume["publications"], 1)
            self.assertEqual(run.search.stats.queries_run, 36)
            self.assertEqual(run.enrichment_config.effective_search_budget, 4)
            self.assertNotIn("rss", run.errors)
            self.assertNotIn("search", run.errors)

    def test_resume_cutoff_mismatch_is_rejected(self) -> None:
        """Сохранённый cutoff нельзя молча заменить другим."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidates.json"
            path.write_text(
                json.dumps(
                    {
                        "issue_date": ISSUE_DATE,
                        "cutoff": "2026-12-05T10:00:00Z",
                        "stats": {"total": 0},
                        "publications": [],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                ep.run_experiment(
                    issue_date=ISSUE_DATE,
                    cutoff=CUTOFF,
                    resume_from=path,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
