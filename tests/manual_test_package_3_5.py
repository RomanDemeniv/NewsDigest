"""Офлайн-проверки пакета 3.5: производственное внедрение.

Тест не обращается к сети, не запускает платных запросов и не публикует
выпуск. Проверяются исправления ревью и производственная схема:

1. межвыпускная дедупликация новой структуры материалов с допуском
   существенного развития;
2. разделение авторитетности и первичности для C-4;
3. критические предупреждения (R и допуск), некритические ограничения
   читателю, реальный краткий формат C;
4. итоговый статус по всему конвейеру и приоритет нарушений целостности;
5. контрольная точка аналитики по фактическим доказательствам;
6. таймаут Chat API под бюджет генерации, редактирование секрета до
   усечения, метаданные источников при восстановлении пула;
7. cutoff в целевом поиске и доказательствах;
8. штатный выпуск и сценарии отказа производственной точки входа.

Запуск из корня проекта::

    python tests/manual_test_package_3_5.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tests.manual_test_analytical_edition as ana  # noqa: E402
import tests.manual_test_enrichment as enrich_base  # noqa: E402
import tests.manual_test_experimental_pipeline as pipe_base  # noqa: E402
from src import daily as daily_module  # noqa: E402
from src import digest_status as status_module  # noqa: E402
from src import editorial  # noqa: E402
from src import experimental_pipeline as ep  # noqa: E402
from src.analytical_edition import (  # noqa: E402
    FORMAT_A,
    FORMAT_B,
    FORMAT_C,
    ISSUE_READY,
    ISSUE_REDUCED,
    AnalyticalCheckpoint,
    AnalyticalConfig,
    AnalyticalIssue,
    AnalyticalStats,
    analytical_batch_signature,
    c_label,
    render_issue_markdown,
    run_analytical_edition,
)
from src.deepseek_client import (  # noqa: E402
    CHAT_TIMEOUT_MAX,
    ChatResult,
    DeepSeekHTTPError,
    chat_completion,
    chat_timeout,
)
from src.digest_status import (  # noqa: E402
    PipelineFacts,
    STATUS_NOT_READY,
    STATUS_READY,
    STATUS_REDUCED,
    apply_status_markdown,
    evaluate_pipeline_status,
    facts_from_run,
)
from src.editorial import (  # noqa: E402
    IssueHistory,
    PublishedEvent,
    repeat_reason,
    title_tokens,
    url_key,
)
from src.enrichment import (  # noqa: E402
    EnrichmentConfig,
    _with_window,
    enrich_events,
    is_primary_evidence,
    is_primary_source,
)
from src.experimental_pipeline import (  # noqa: E402
    RssSnapshot,
    load_candidates_pool,
)

TEMP_DIR = PROJECT_ROOT / ".tmp-tests"
CUTOFF = datetime(2026, 12, 6, 10, 0, tzinfo=timezone.utc)
ISSUE_DATE = "2026-12-06"


def _temp_path(name: str) -> Path:
    """Путь в существующем временном каталоге проекта."""
    TEMP_DIR.mkdir(exist_ok=True)
    return TEMP_DIR / f"p35-{uuid.uuid4().hex}-{name}"


# ----------------------------------------------------------------------
# 6. Таймаут Chat API и удаление секретов
# ----------------------------------------------------------------------


class FakeClient:
    """Клиент, который запоминает таймаут и возвращает ошибку."""

    def __init__(self, status: int = 500, body: str = "") -> None:
        self.request: dict = {}
        self.status = status
        self.body = body

    def post(self, url, *, headers=None, json=None, timeout=None):
        self.request = {"timeout": timeout, "json": json}
        response = type(
            "Response",
            (),
            {
                "status_code": self.status,
                "text": self.body,
            },
        )()
        return response


class ChatTimeoutTest(unittest.TestCase):
    """Таймаут согласован с бюджетом ответа, а не равен 60 секундам."""

    def test_timeout_grows_with_output_budget(self) -> None:
        small = chat_timeout(4_000)
        large = chat_timeout(16_384)
        self.assertGreater(large, small)
        self.assertGreater(large, 60.0)
        self.assertLessEqual(large, CHAT_TIMEOUT_MAX)

    def test_thinking_extends_timeout(self) -> None:
        self.assertGreater(
            chat_timeout(8_192, thinking=True),
            chat_timeout(8_192),
        )

    def test_request_uses_budget_timeout(self) -> None:
        client = FakeClient(status=500, body="error")
        with self.assertRaises(DeepSeekHTTPError):
            chat_completion(
                "запрос",
                api_key="test-key",
                max_tokens=16_384,
                client=client,
            )
        self.assertGreater(client.request["timeout"], 60.0)

    def test_explicit_timeout_is_kept(self) -> None:
        client = FakeClient(status=500, body="error")
        with self.assertRaises(DeepSeekHTTPError):
            chat_completion(
                "запрос",
                api_key="test-key",
                max_tokens=16_384,
                timeout=30.0,
                client=client,
            )
        self.assertEqual(client.request["timeout"], 30.0)

    def test_secret_is_redacted_before_truncation(self) -> None:
        secret = "sk-" + "x" * 20
        # Секрет начинается до границы 300 символов, но не помещается
        # целиком: при усечении до редактирования он утёк бы обрезком.
        body = "a" * 280 + secret + "y" * 100
        client = FakeClient(status=400, body=body)
        with self.assertRaises(DeepSeekHTTPError) as caught:
            chat_completion("запрос", api_key=secret, client=client)
        message = str(caught.exception)
        self.assertNotIn(secret[:12], message)
        self.assertIn("***", message)


# ----------------------------------------------------------------------
# 1. Межвыпускная дедупликация
# ----------------------------------------------------------------------


def _history(
    title: str,
    links: list[str],
    *,
    numbers: frozenset[str] = frozenset(),
) -> IssueHistory:
    """История одного уже вышедшего события."""
    return IssueHistory(
        events=[
            PublishedEvent(
                date="2026-12-05",
                title=title,
                fact="",
                tokens=title_tokens(title),
                numbers=numbers,
            )
        ],
        link_keys={url_key(link) for link in links},
    )


class CrossIssueRepeatTest(unittest.TestCase):
    """Повтор предыдущего выпуска исключается, развитие допускается."""

    def test_repeat_reason_matches_published_event(self) -> None:
        history = _history(
            "Компания X сократила добычу нефти",
            ["https://example.org/a", "https://example.org/b"],
        )
        reason = repeat_reason(
            title="Компания X сократила добычу нефти",
            fact="Добыча нефти сокращена.",
            links=["https://example.org/a", "https://example.org/b"],
            history=history,
        )
        self.assertIsNotNone(reason)

    def test_new_numbers_are_development(self) -> None:
        history = _history(
            "Компания X сократила добычу нефти",
            ["https://example.org/a"],
        )
        reason = repeat_reason(
            title="Компания X сократила добычу нефти",
            fact="Добыча нефти сокращена на 5%.",
            links=["https://example.org/a"],
            history=history,
        )
        self.assertIsNone(reason)

    def _material(self, title: str, fact_text: str) -> dict:
        return ana.material_payload(
            "ev-01",
            ["src-01-0", "src-01-1"],
            title=title,
            facts=[
                {"text": fact_text, "source_ids": ["src-01-0", "src-01-1"]}
            ],
            confidence=3,
            material_format=FORMAT_B,
        )

    def _links(self) -> list[str]:
        return [
            "https://src-01-0.example/src-01-0",
            "https://src-01-1.example/src-01-1",
        ]

    def test_material_repeat_is_excluded(self) -> None:
        history = _history(
            "Компания сократила добычу нефти", self._links()
        )
        issue = run_analytical_edition(
            ana.make_enrichment(ana.simple_evidence(1, significance=70.0)),
            api_key="test-key",
            client=ana.FakeClient(
                [
                    ana.materials_json(
                        [self._material(
                            "Компания сократила добычу нефти",
                            "Добыча нефти сокращена.",
                        )]
                    )
                ]
            ),
            history=history,
        )
        self.assertEqual(issue.materials, ())
        self.assertEqual(issue.stats.cross_issue_repeats, 1)
        self.assertEqual(
            issue.stats.materials_excluded.get("repeat_previous_issue"), 1
        )
        self.assertEqual(issue.status, STATUS_NOT_READY)

    def test_material_development_is_kept(self) -> None:
        history = _history(
            "Компания сократила добычу нефти", self._links()
        )
        issue = run_analytical_edition(
            ana.make_enrichment(ana.simple_evidence(1, significance=70.0)),
            api_key="test-key",
            client=ana.FakeClient(
                [
                    ana.materials_json(
                        [self._material(
                            "Компания сократила добычу нефти",
                            "Добыча нефти сокращена на 5%.",
                        )]
                    )
                ]
            ),
            history=history,
        )
        self.assertEqual(len(issue.materials), 1)
        self.assertEqual(issue.stats.cross_issue_repeats, 0)


# ----------------------------------------------------------------------
# 2. Авторитетность и первичность
# ----------------------------------------------------------------------


class AuthorityVsPrimacyTest(unittest.TestCase):
    """authority ≥ 3 не доказывает первичность; C-4 требует прочитанного
    первоисточника и подходящего характера утверждения."""

    def test_authority_without_primary_is_not_c4(self) -> None:
        # Авторитетность поиска 4 при tier 2 — признак качества, но не
        # первичности: C-4 понижается, C-3 остаётся за счёт двух разных
        # материалов.
        sources = (
            ana.make_source(
                "auth-a",
                authority=4,
                tier=2,
                text="Первый независимый материал. " * 20,
                description="Первый независимый материал о событии",
            ),
            ana.make_source(
                "auth-b",
                authority=4,
                tier=2,
                text="Второй независимый материал. " * 20,
                description="Второй независимый материал о событии",
            ),
        )
        event = ana.make_evidence(
            ana.make_event(1, significance=80.0, publication_ids=()),
            sources,
        )
        issue, _ = ana.run_one(
            ana.make_enrichment(event),
            [
                ana.material_payload(
                    "ev-01",
                    ["auth-a", "auth-b"],
                    confidence=4,
                    material_format=FORMAT_A,
                )
            ],
        )
        material = issue.materials[0]
        self.assertEqual(material.c, "C-3")
        self.assertTrue(
            any("первичност" in warning.lower() for warning in material.warnings)
        )

    def test_read_primary_source_supports_c4(self) -> None:
        source = ana.make_source(
            "primary", authority=4, tier=1
        )
        self.assertTrue(is_primary_evidence(source))
        event = ana.make_evidence(
            ana.make_event(1, significance=80.0, publication_ids=()),
            (source,),
        )
        issue, _ = ana.run_one(
            ana.make_enrichment(event),
            [
                ana.material_payload(
                    "ev-01",
                    ["primary"],
                    confidence=4,
                    material_format=FORMAT_A,
                )
            ],
        )
        self.assertEqual(issue.materials[0].c, "C-4")

    def test_primary_does_not_confirm_forecast_content(self) -> None:
        source = ana.make_source("primary", authority=4, tier=1)
        event = ana.make_evidence(
            ana.make_event(1, significance=80.0, publication_ids=()),
            (source,),
        )
        issue, _ = ana.run_one(
            ana.make_enrichment(event),
            [
                ana.material_payload(
                    "ev-01",
                    ["primary"],
                    confidence=4,
                    material_format=FORMAT_A,
                    info_type="forecast",
                    facts=[],
                    statements=[
                        {
                            "text": "Регулятор ожидает роста на 2%",
                            "kind": "forecast",
                            "source_ids": ["primary"],
                        }
                    ],
                )
            ],
        )
        self.assertEqual(issue.materials[0].c, "C-3")

    def test_unread_primary_is_not_primary_evidence(self) -> None:
        source = ana.make_source(
            "primary", access="description_only", tier=1
        )
        self.assertTrue(is_primary_source(source))
        self.assertFalse(is_primary_evidence(source))


# ----------------------------------------------------------------------
# 3. Критические предупреждения, ограничения и формат C
# ----------------------------------------------------------------------


class WarningSeverityTest(unittest.TestCase):
    """Критическое предупреждение влияет на R и допуск."""

    def test_unattributed_statement_blocks_publication(self) -> None:
        material = ana.material_payload(
            "ev-01",
            ["src-01-0"],
            confidence=3,
            readiness=2,
            material_format=FORMAT_B,
            statements=[
                {
                    "text": "Рынок вырастет вдвое",
                    "kind": "statement",
                    "source_ids": ["src-01-0"],
                }
            ],
        )
        issue, _ = ana.run_one(
            ana.make_enrichment(ana.simple_evidence(1, significance=80.0)),
            [material],
        )
        self.assertEqual(issue.materials, ())
        self.assertEqual(issue.stats.critical_warnings_blocked, 1)
        self.assertEqual(
            issue.stats.materials_excluded.get("critical_editorial_warning"), 1
        )

    def test_advisory_warnings_are_shown_to_reader(self) -> None:
        # confidence=4 при tier-2 источниках понижается до C-3: это
        # некритическое ограничение и оно должно быть видно читателю.
        issue, _ = ana.run_one(
            ana.make_enrichment(ana.simple_evidence(1, significance=80.0)),
            [
                ana.material_payload(
                    "ev-01",
                    ["src-01-0", "src-01-1"],
                    confidence=4,
                    material_format=FORMAT_B,
                )
            ],
        )
        material = issue.materials[0]
        self.assertTrue(material.warnings)
        self.assertEqual(issue.stats.critical_warnings_blocked, 0)
        markdown = render_issue_markdown(
            issue, ana.make_enrichment(ana.simple_evidence(1)), ISSUE_DATE
        )
        self.assertIn("**Ограничения материала.**", markdown)

    def test_format_c_is_short_and_marked(self) -> None:
        issue, _ = ana.run_one(
            ana.make_enrichment(ana.simple_evidence(1, significance=80.0)),
            [
                ana.material_payload(
                    "ev-01",
                    ["src-01-0"],
                    confidence=1,
                    material_format=FORMAT_A,
                    figures=["Рост на 5%"],
                )
            ],
        )
        material = issue.additional[0]
        self.assertEqual(material.format, FORMAT_C)
        markdown = render_issue_markdown(
            issue, ana.make_enrichment(ana.simple_evidence(1)), ISSUE_DATE
        )
        self.assertIn("- **Суть.**", markdown)
        self.assertIn("- **Цифра.**", markdown)
        self.assertNotIn("**Факты.**", markdown)
        self.assertNotIn("**Контекст и механизм.**", markdown)


# ----------------------------------------------------------------------
# 4. Итоговый статус конвейера
# ----------------------------------------------------------------------


def _issue(*, status: str = ISSUE_READY, materials: int = 1, **stats):
    """Выпуск с заданным числом материалов."""
    items = []
    for index in range(materials):
        items.append(
            pipe_base.make_material()
        )
    main = tuple(items[:1])
    additional = tuple(items[1:])
    issue_stats = AnalyticalStats(
        events_input=max(1, materials),
        events_sent=max(1, materials),
        batches=1,
        materials_returned=materials,
        materials_kept=materials,
        main_count=len(main),
        additional_count=len(additional),
        **stats,
    )
    return AnalyticalIssue(
        day_picture="Картина дня.",
        lead=main[0] if main else None,
        main=main,
        additional=additional,
        status=status,
        stats=issue_stats,
    )


class PipelineStatusTest(unittest.TestCase):
    """Статус выпуска учитывает весь конвейер, а не только аналитику."""

    def test_clean_run_is_ready(self) -> None:
        status = evaluate_pipeline_status(
            PipelineFacts(
                rss_sources_ok=7,
                search_queries_ok=36,
                pool_publications=250,
                issue=_issue(),
            )
        )
        self.assertEqual(status.status, STATUS_READY)
        self.assertTrue(status.publishable)

    def test_partial_collection_failure_is_reduced(self) -> None:
        status = evaluate_pipeline_status(
            PipelineFacts(
                rss_sources_ok=6,
                rss_sources_failed=1,
                search_queries_ok=35,
                search_queries_failed=1,
                pool_publications=200,
                issue=_issue(),
            )
        )
        self.assertEqual(status.status, STATUS_REDUCED)
        self.assertTrue(status.limits)
        self.assertEqual(status.stage("rss"), "degraded")

    def test_render_integrity_violation_is_not_ready(self) -> None:
        status = evaluate_pipeline_status(
            PipelineFacts(
                rss_sources_ok=7,
                pool_publications=200,
                issue=_issue(status=ISSUE_REDUCED),
                render_problems=("Не отрендерены материалы композиции: ev-01",),
            )
        )
        self.assertEqual(status.status, STATUS_NOT_READY)
        self.assertTrue(
            any("целостность" in reason for reason in status.blocking)
        )

    def test_unresolved_links_are_not_ready(self) -> None:
        status = evaluate_pipeline_status(
            PipelineFacts(
                pool_publications=200,
                issue=_issue(),
                unresolved_links=("pub-1",),
            )
        )
        self.assertEqual(status.status, STATUS_NOT_READY)

    def test_no_materials_is_not_ready(self) -> None:
        status = evaluate_pipeline_status(
            PipelineFacts(pool_publications=200, issue=_issue(materials=0))
        )
        self.assertEqual(status.status, STATUS_NOT_READY)

    def test_analytics_error_is_not_ready(self) -> None:
        status = evaluate_pipeline_status(
            PipelineFacts(
                pool_publications=200,
                issue=None,
                extra_errors={"analytical": "потерян ответ"},
            )
        )
        self.assertEqual(status.status, STATUS_NOT_READY)

    def test_partial_analytics_batch_failure_is_reduced(self) -> None:
        issue = _issue()
        issue.stats.failed_batches.append("запрос 2: ошибка ответа")
        status = evaluate_pipeline_status(
            PipelineFacts(pool_publications=200, issue=issue)
        )
        self.assertEqual(status.status, STATUS_REDUCED)
        self.assertTrue(
            any("аналитических запросов" in limit for limit in status.limits)
        )

    def test_selection_error_is_not_ready(self) -> None:
        status = evaluate_pipeline_status(
            PipelineFacts(
                pool_publications=200,
                issue=None,
                selection_error="пакеты не разобраны",
            )
        )
        self.assertEqual(status.status, STATUS_NOT_READY)

    def test_reduced_markdown_shows_status_and_limits(self) -> None:
        status = status_module.IssueStatus(
            status=STATUS_REDUCED,
            limits=("Часть RSS-источников недоступна: 1.",),
        )
        markdown = apply_status_markdown(
            "# NewsDigest — 2026-12-06\n\nТекст выпуска.\n", status
        )
        self.assertIn("Статус выпуска: сокращённый", markdown)
        self.assertIn("## Ограничения выпуска", markdown)
        self.assertIn("Часть RSS-источников недоступна", markdown)

    def test_ready_markdown_has_no_banner(self) -> None:
        status = status_module.IssueStatus(status=STATUS_READY)
        markdown = apply_status_markdown("# Заголовок\n\nТекст.\n", status)
        self.assertNotIn("Статус выпуска", markdown)

    def test_ready_issue_still_shows_evidence_limits(self) -> None:
        issue = _issue()
        issue.coverage_limits = ("Часть источников доступна только описанием.",)
        status = evaluate_pipeline_status(
            PipelineFacts(
                rss_sources_ok=7,
                pool_publications=200,
                issue=issue,
            )
        )
        self.assertEqual(status.status, STATUS_READY)
        markdown = apply_status_markdown("# Заголовок\n\nТекст.\n", status)
        self.assertNotIn("Статус выпуска", markdown)
        self.assertIn("## Ограничения выпуска", markdown)
        self.assertIn("только описанием", markdown)


# ----------------------------------------------------------------------
# 5. Контрольная точка аналитики
# ----------------------------------------------------------------------


class AnalyticalCheckpointCompatibilityTest(unittest.TestCase):
    """Совместимость пакета проверяется по фактическим доказательствам."""

    def _run(self, evidence, materials, path, client=None):
        client = client or ana.FakeClient([ana.materials_json(materials)])
        return run_analytical_edition(
            evidence,
            api_key="test-key",
            client=client,
            checkpoint=AnalyticalCheckpoint.load(path),
        )

    def test_signature_depends_on_actual_text_not_length(self) -> None:
        from src.analytical_edition import _PlannedEvent

        first = ana.make_enrichment(ana.simple_evidence(1))
        original = ana.simple_evidence(1)
        changed = ana.make_source(
            "src-01-0",
            text="А" * len(ana.DEFAULT_TEXT),
        )
        second = ana.make_enrichment(
            ana.make_evidence(
                original.event,
                (changed, original.sources[1]),
                status=original.status,
                constraints=original.constraints,
            )
        )
        config = AnalyticalConfig()
        left = [_PlannedEvent(first.items[0], config.source_text_chars)]
        right = [_PlannedEvent(second.items[0], config.source_text_chars)]
        self.assertNotEqual(
            analytical_batch_signature(left, config),
            analytical_batch_signature(right, config),
        )

    def test_changed_same_length_text_requests_batch_again(self) -> None:
        path = _temp_path("checkpoint.json")
        materials = [
            ana.material_payload(
                "ev-01",
                ["src-01-0", "src-01-1"],
                title="Событие для проверки",
                confidence=3,
                material_format=FORMAT_B,
            )
        ]
        self._run(
            ana.make_enrichment(ana.simple_evidence(1)), materials, path
        )

        original = ana.simple_evidence(1)
        changed = ana.make_source(
            "src-01-0", text="Б" * len(ana.DEFAULT_TEXT)
        )
        evidence = ana.make_evidence(
            original.event,
            (changed, original.sources[1]),
            status=original.status,
            constraints=original.constraints,
        )
        client = ana.FakeClient([ana.materials_json(materials)])
        self._run(ana.make_enrichment(evidence), materials, path, client)
        self.assertEqual(len(client.requests), 1)
        path.unlink(missing_ok=True)

    def test_model_change_makes_checkpoint_incompatible(self) -> None:
        path = _temp_path("checkpoint-model.json")
        materials = [ana.material_payload("ev-01", ["src-01-0"])]
        self._run(
            ana.make_enrichment(ana.simple_evidence(1)), materials, path
        )
        client = ana.FakeClient([ana.materials_json(materials)])
        with patch.dict("os.environ", {"DEEPSEEK_MODEL": "another-model"}):
            issue = run_analytical_edition(
                ana.make_enrichment(ana.simple_evidence(1)),
                config=AnalyticalConfig(),
                api_key="test-key",
                client=client,
                checkpoint=AnalyticalCheckpoint(path),
            )
        self.assertEqual(len(client.requests), 1)
        self.assertEqual(issue.stats.reused_batches, 0)
        path.unlink(missing_ok=True)


# ----------------------------------------------------------------------
# 6. Метаданные источников при восстановлении пула
# ----------------------------------------------------------------------


class PoolMetadataTest(unittest.TestCase):
    """Восстановленный пул сохраняет значимые метаданные источника."""

    def test_pool_restores_independence_and_feed_metadata(self) -> None:
        path = _temp_path("candidates.json")
        payload = {
            "issue_date": ISSUE_DATE,
            "cutoff": "2026-12-06T10:00:00Z",
            "stats": {"total": 1},
            "publications": [
                {
                    "publication_id": "pub-1",
                    "title": "Материал",
                    "description": "Описание",
                    "link": "https://example.org/a",
                    "origin": "rss",
                    "source_id": "src-1",
                    "source_name": "Источник",
                    "feed_url": "https://example.org/feed.xml",
                    "independence_group": "example",
                    "dedupe_group": "example-dedupe",
                    "topics": ["tech", "energy"],
                    "collected_at": "2026-12-06T09:00:00Z",
                    "tier": 2,
                    "reliability": "high",
                }
            ],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        _payload, pool, _search, _rss = load_candidates_pool(path)
        publication = pool.publications[0]
        self.assertEqual(publication.independence_group, "example")
        self.assertEqual(publication.dedupe_group, "example-dedupe")
        self.assertEqual(publication.feed_url, "https://example.org/feed.xml")
        self.assertEqual(publication.topics, ["tech", "energy"])
        self.assertEqual(publication.collected_at, "2026-12-06T09:00:00Z")
        path.unlink(missing_ok=True)

    def test_candidates_payload_keeps_metadata(self) -> None:
        publication = pipe_base.make_publication("pub-1", "Материал")
        run = ep.ExperimentRun(
            issue_date=ISSUE_DATE,
            cutoff=CUTOFF,
            started_at=CUTOFF,
            rss_publications=[publication],
        )
        payload = ep.build_candidates_payload(run)
        record = payload["publications"][0]
        self.assertIn("independence_group", record)
        self.assertIn("dedupe_group", record)
        self.assertIn("feed_url", record)
        self.assertIn("topics", record)


# ----------------------------------------------------------------------
# 7. Cutoff в целевом поиске и доказательствах
# ----------------------------------------------------------------------


class CutoffEvidenceTest(unittest.TestCase):
    """Сведения позже информационного окна не попадают в доказательства."""

    def test_window_is_added_to_targeted_query(self) -> None:
        config = EnrichmentConfig(
            window_after=date(2026, 12, 4),
            window_before=date(2026, 12, 7),
        )
        query = _with_window("запрос о событии", config)
        self.assertIn("after:2026-12-04", query)
        self.assertIn("before:2026-12-07", query)

    def test_post_cutoff_hit_is_excluded(self) -> None:
        publication = enrich_base.make_publication(90)
        event = enrich_base.make_event(
            publication_ids=[publication.publication_id]
        )
        search = enrich_base.FakeSearch(
            [
                [
                    enrich_base.make_hit(
                        "Поздний материал",
                        "https://late.example/news",
                        date="2026-12-06T12:00:00Z",
                    )
                ]
            ]
        )
        result = enrich_events(
            enrich_base.make_selection([event], [publication]),
            config=EnrichmentConfig(
                fetch_budget=5,
                extra_search_budget=2,
                cutoff=CUTOFF,
            ),
            search_func=search,
            fetch_func=enrich_base.FakeFetch(),
        )
        self.assertGreaterEqual(result.stats.search_hits_after_cutoff, 1)
        self.assertIn(
            "после окончания информационного окна",
            " ".join(result.items[0].constraints),
        )

    def test_post_cutoff_publication_is_excluded(self) -> None:
        publication = enrich_base.make_publication(91)
        publication.published = "2026-12-07T09:00:00Z"
        event = enrich_base.make_event(
            publication_ids=[publication.publication_id]
        )
        result = enrich_events(
            enrich_base.make_selection([event], [publication]),
            config=EnrichmentConfig(
                fetch_budget=0,
                extra_search_budget=0,
                cutoff=CUTOFF,
            ),
        )
        self.assertGreaterEqual(result.stats.publications_after_cutoff, 1)
        self.assertEqual(result.items[0].sources, ())


# ----------------------------------------------------------------------
# 8. Производственная точка входа
# ----------------------------------------------------------------------


def _stub_run(
    *,
    issue: AnalyticalIssue | None,
    errors: dict | None = None,
    rss_ok: int = 7,
    rss_failed: int = 0,
    search_failed: int = 0,
) -> ep.ExperimentRun:
    """Прогон с готовыми результатами этапов."""
    from src.candidate_pool import CandidatePool, PoolStats

    publication = pipe_base.make_publication("pub-1", "Материал пула")
    run = ep.ExperimentRun(
        issue_date=ISSUE_DATE,
        cutoff=CUTOFF,
        started_at=CUTOFF,
        finished_at=CUTOFF,
        rss=RssSnapshot(
            enabled_sources=rss_ok + rss_failed,
            sources_ok=rss_ok,
            sources_failed=rss_failed,
        ),
        search=pipe_base.make_search_result([]),
        pool=CandidatePool(
            publications=[publication],
            hints={},
            stats=PoolStats(total=1),
        ),
        enrichment=None,
        issue=issue,
        errors=dict(errors or {}),
    )
    return run


class DailyPublicationTest(unittest.TestCase):
    """Атомарная публикация, статусы и сохранение предыдущего выпуска."""

    def _archives(self) -> tuple[tempfile.TemporaryDirectory, Path, Path]:
        directory = tempfile.TemporaryDirectory()
        root = Path(directory.name)
        return directory, root / "archive", root / "state"

    def test_publish_is_atomic_and_idempotent(self) -> None:
        directory, archive, _state = self._archives()
        with directory:
            path = daily_module.publish_digest(
                "# Выпуск\n\nТекст.\n", archive, ISSUE_DATE
            )
            self.assertTrue(path.is_file())
            self.assertFalse(
                any(item.name.endswith(".tmp") for item in path.parent.iterdir())
            )
            path2 = daily_module.publish_digest(
                "# Выпуск\n\nНовый текст.\n", archive, ISSUE_DATE
            )
            self.assertEqual(path, path2)
            self.assertIn(
                "Новый текст", path.read_text(encoding="utf-8")
            )

    def test_not_ready_does_not_replace_previous_issue(self) -> None:
        directory, archive, state = self._archives()
        with directory:
            target = archive / ISSUE_DATE / "digest.md"
            target.parent.mkdir(parents=True)
            target.write_text("# Старый выпуск\n", encoding="utf-8")

            with patch.object(
                daily_module,
                "run_experiment",
                return_value=_stub_run(
                    issue=None,
                    errors={"analytical": "все пакеты с ошибкой"},
                ),
            ):
                result = daily_module.run_new_pipeline(
                    issue_date=ISSUE_DATE,
                    cutoff=CUTOFF,
                    archive_dir=archive,
                    state_dir=state,
                )
            self.assertEqual(result.status, STATUS_NOT_READY)
            self.assertFalse(result.created)
            self.assertEqual(
                target.read_text(encoding="utf-8"), "# Старый выпуск\n"
            )

    def test_no_admitted_materials_keeps_previous_issue(self) -> None:
        directory, archive, state = self._archives()
        with directory:
            target = archive / ISSUE_DATE / "digest.md"
            target.parent.mkdir(parents=True)
            target.write_text("# Старый выпуск\n", encoding="utf-8")
            empty_issue = _issue(materials=0)
            run = _stub_run(issue=empty_issue)
            run.enrichment = pipe_base.make_enrichment(
                pipe_base.make_selection(
                    pipe_base.make_publication("pub-1", "Материал")
                )
            )
            with patch.object(
                daily_module, "run_experiment", return_value=run
            ):
                result = daily_module.run_new_pipeline(
                    issue_date=ISSUE_DATE,
                    cutoff=CUTOFF,
                    archive_dir=archive,
                    state_dir=state,
                )
            self.assertFalse(result.created)
            self.assertEqual(result.status, STATUS_NOT_READY)
            self.assertIn("допущенных материалов", " ".join(result.blocking))
            self.assertEqual(
                target.read_text(encoding="utf-8"), "# Старый выпуск\n"
            )

    def test_ready_issue_is_published(self) -> None:
        directory, archive, state = self._archives()
        with directory:
            issue = _issue()
            run = _stub_run(issue=issue)
            run.enrichment = pipe_base.make_enrichment(
                pipe_base.make_selection(
                    pipe_base.make_publication("pub-1", "Материал")
                )
            )
            with patch.object(
                daily_module, "run_experiment", return_value=run
            ):
                result = daily_module.run_new_pipeline(
                    issue_date=ISSUE_DATE,
                    cutoff=CUTOFF,
                    archive_dir=archive,
                    state_dir=state,
                )
            self.assertTrue(result.created)
            self.assertEqual(result.status, STATUS_READY)
            text = (archive / ISSUE_DATE / "digest.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("# NewsDigest", text)
            self.assertIn("<!-- event: ev-01 -->", text)
            self.assertNotIn("Служебный раздел", text)

    def test_reduced_issue_marks_limits(self) -> None:
        directory, archive, state = self._archives()
        with directory:
            issue = _issue(status=ISSUE_REDUCED)
            run = _stub_run(issue=issue, rss_failed=2)
            run.enrichment = pipe_base.make_enrichment(
                pipe_base.make_selection(
                    pipe_base.make_publication("pub-1", "Материал")
                )
            )
            with patch.object(
                daily_module, "run_experiment", return_value=run
            ):
                result = daily_module.run_new_pipeline(
                    issue_date=ISSUE_DATE,
                    cutoff=CUTOFF,
                    archive_dir=archive,
                    state_dir=state,
                )
            self.assertTrue(result.created)
            self.assertEqual(result.status, STATUS_REDUCED)
            text = (archive / ISSUE_DATE / "digest.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("Статус выпуска: сокращённый", text)
            self.assertIn("## Ограничения выпуска", text)

    def test_render_integrity_violation_is_not_published(self) -> None:
        directory, archive, state = self._archives()
        with directory:
            issue = _issue()
            run = _stub_run(issue=issue)
            run.enrichment = pipe_base.make_enrichment(
                pipe_base.make_selection(
                    pipe_base.make_publication("pub-1", "Материал")
                )
            )
            with patch.object(
                daily_module, "run_experiment", return_value=run
            ), patch.object(
                daily_module,
                "validate_issue_rendering",
                return_value=["Не отрендерены материалы композиции: ev-01"],
            ):
                result = daily_module.run_new_pipeline(
                    issue_date=ISSUE_DATE,
                    cutoff=CUTOFF,
                    archive_dir=archive,
                    state_dir=state,
                )
            self.assertFalse(result.created)
            self.assertEqual(result.status, STATUS_NOT_READY)
            self.assertFalse((archive / ISSUE_DATE / "digest.md").exists())

    def test_rerun_reuses_saved_pool(self) -> None:
        directory, archive, state = self._archives()
        with directory:
            state.mkdir(parents=True)
            (state / ISSUE_DATE).mkdir(parents=True)
            (state / ISSUE_DATE / "candidates.json").write_text(
                "{}", encoding="utf-8"
            )
            captured: dict = {}

            def fake_run(**kwargs):
                captured.update(kwargs)
                return _stub_run(issue=None, errors={"analytical": "нет"})

            with patch.object(
                daily_module, "run_experiment", side_effect=fake_run
            ):
                daily_module.run_new_pipeline(
                    issue_date=ISSUE_DATE,
                    cutoff=CUTOFF,
                    archive_dir=archive,
                    state_dir=state,
                )
            self.assertIsNotNone(captured["resume_from"])
            self.assertEqual(
                Path(captured["checkpoint_path"]),
                state / ISSUE_DATE / "selection_checkpoint.json",
            )
            self.assertEqual(
                Path(captured["analytical_checkpoint_path"]),
                state / ISSUE_DATE / "analytical_checkpoint.json",
            )
            self.assertEqual(Path(captured["history_dir"]), archive)


class RerunWindowTest(unittest.TestCase):
    """Повторный запуск за дату использует зафиксированное окно."""

    def _state(self, cutoff_text: str) -> tuple[tempfile.TemporaryDirectory, Path, Path]:
        directory = tempfile.TemporaryDirectory()
        root = Path(directory.name)
        state = root / "state" / ISSUE_DATE
        state.mkdir(parents=True)
        (state / "candidates.json").write_text(
            json.dumps({"cutoff": cutoff_text, "publications": []}),
            encoding="utf-8",
        )
        return directory, root / "archive", root / "state"

    def test_saved_cutoff_is_reused(self) -> None:
        directory, archive, state = self._state("2026-12-06T08:30:00Z")
        captured: dict = {}

        def fake_run(**kwargs):
            captured.update(kwargs)
            return _stub_run(issue=None, errors={"analytical": "нет"})

        with directory, patch.object(
            daily_module, "run_experiment", side_effect=fake_run
        ):
            daily_module.run_new_pipeline(
                issue_date=ISSUE_DATE,
                cutoff=None,
                archive_dir=archive,
                state_dir=state,
            )
        self.assertEqual(
            captured["cutoff"],
            datetime(2026, 12, 6, 8, 30, tzinfo=timezone.utc),
        )

    def test_conflicting_cutoff_is_rejected(self) -> None:
        directory, archive, state = self._state("2026-12-06T08:30:00Z")
        with directory, self.assertRaises(ValueError):
            daily_module.run_new_pipeline(
                issue_date=ISSUE_DATE,
                cutoff=CUTOFF,
                archive_dir=archive,
                state_dir=state,
            )


class HistoryAdaptationTest(unittest.TestCase):
    """История читает материалы нового конвейера с несколькими фактами."""

    def test_multiple_facts_are_read_from_new_material(self) -> None:
        markdown = (
            "### Компания увеличила добычу\n\n"
            "**Факты.**\n"
            "- Добыча выросла на 5%.\n"
            "- Выручка выросла до 10 млрд.\n\n"
            "**Цифры.**\n"
            "- 10 млрд рублей.\n"
        )
        events = editorial.parse_digest_events(markdown, "2026-12-05")
        self.assertEqual(len(events), 1)
        self.assertIn("5", events[0].numbers)
        self.assertIn("10", events[0].numbers)
        self.assertIn("Добыча", events[0].fact)

    def test_load_issue_history_from_archive(self) -> None:
        directory = tempfile.TemporaryDirectory()
        with directory:
            root = Path(directory.name)
            (root / "2026-12-05").mkdir()
            (root / "2026-12-05" / "digest.md").write_text(
                "### Событие\n\n**Факт.** Факт события. "
                "[Источник](https://example.org/a)\n",
                encoding="utf-8",
            )
            history = editorial.load_issue_history(root, ISSUE_DATE)
            self.assertEqual(len(history.events), 1)
            self.assertIn(url_key("https://example.org/a"), history.link_keys)


class FullProductionScenarioTest(unittest.TestCase):
    """Штатный сценарий и частичный отказ сбора через производственную точку."""

    def _patches(self, *, rss_error: bool = False):
        from contextlib import ExitStack

        rss_publication = pipe_base.make_publication("pub-1", "RSS-материал")
        search_publication = pipe_base.make_publication(
            "pub-2", "Поисковый материал", origin="search"
        )
        search_result = pipe_base.make_search_result([search_publication])
        selection = pipe_base.make_selection(rss_publication)
        enrichment = pipe_base.make_enrichment(selection)
        issue = pipe_base.make_issue(pipe_base.make_material())

        stack = ExitStack()
        rss_patch = (
            {"side_effect": RuntimeError("лента недоступна")}
            if rss_error
            else {"return_value": (pipe_base.PipelineResult(results={}), [rss_publication])}
        )
        stack.enter_context(patch.object(ep, "_collect_rss", **rss_patch))
        stack.enter_context(
            patch.object(ep, "_collect_search", return_value=search_result)
        )
        stack.enter_context(patch.object(ep, "select_events", return_value=selection))
        stack.enter_context(
            patch.object(ep, "enrich_events", return_value=enrichment)
        )
        stack.enter_context(
            patch.object(ep, "run_analytical_edition", return_value=issue)
        )
        return stack, issue

    def test_successful_issue_is_published_ready(self) -> None:
        directory = tempfile.TemporaryDirectory()
        with directory:
            root = Path(directory.name)
            archive = root / "archive"
            state = root / "state"
            stack, _issue_obj = self._patches()
            with stack:
                result = daily_module.run_new_pipeline(
                    issue_date=ISSUE_DATE,
                    cutoff=CUTOFF,
                    archive_dir=archive,
                    state_dir=state,
                    resume=False,
                )
            self.assertTrue(result.created)
            self.assertEqual(result.status, STATUS_READY)
            self.assertFalse(result.failed)
            digest = (archive / ISSUE_DATE / "digest.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("Материал экспериментального выпуска", digest)
            self.assertNotIn("Статус выпуска:", digest)
            # Служебные файлы остаются вне публичного архива.
            self.assertEqual(
                sorted(item.name for item in (archive / ISSUE_DATE).iterdir()),
                ["digest.md"],
            )
            self.assertTrue((state / ISSUE_DATE / "candidates.json").is_file())
            self.assertTrue((state / ISSUE_DATE / "status.json").is_file())

    def test_partial_collection_failure_is_reduced_but_published(self) -> None:
        directory = tempfile.TemporaryDirectory()
        with directory:
            root = Path(directory.name)
            archive = root / "archive"
            state = root / "state"
            stack, _issue_obj = self._patches(rss_error=True)
            with stack:
                result = daily_module.run_new_pipeline(
                    issue_date=ISSUE_DATE,
                    cutoff=CUTOFF,
                    archive_dir=archive,
                    state_dir=state,
                    resume=False,
                )
            self.assertTrue(result.created)
            self.assertEqual(result.status, STATUS_REDUCED)
            digest = (archive / ISSUE_DATE / "digest.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("Статус выпуска: сокращённый", digest)
            self.assertIn("## Ограничения выпуска", digest)
            self.assertIn("RSS", digest)

    def test_analytics_error_is_not_ready_and_not_published(self) -> None:
        directory = tempfile.TemporaryDirectory()
        with directory:
            root = Path(directory.name)
            archive = root / "archive"
            state = root / "state"
            rss_publication = pipe_base.make_publication("pub-1", "RSS-материал")
            search_result = pipe_base.make_search_result([])
            selection = pipe_base.make_selection(rss_publication)
            enrichment = pipe_base.make_enrichment(selection)
            from src.analytical_edition import AnalyticalEditionError

            with patch.object(
                ep,
                "_collect_rss",
                return_value=(pipe_base.PipelineResult(results={}), [rss_publication]),
            ), patch.object(
                ep, "_collect_search", return_value=search_result
            ), patch.object(
                ep, "select_events", return_value=selection
            ), patch.object(
                ep, "enrich_events", return_value=enrichment
            ), patch.object(
                ep,
                "run_analytical_edition",
                side_effect=AnalyticalEditionError("все пакеты с ошибкой"),
            ):
                result = daily_module.run_new_pipeline(
                    issue_date=ISSUE_DATE,
                    cutoff=CUTOFF,
                    archive_dir=archive,
                    state_dir=state,
                    resume=False,
                )
            self.assertFalse(result.created)
            self.assertEqual(result.status, STATUS_NOT_READY)
            self.assertTrue(result.failed)
            self.assertFalse((archive / ISSUE_DATE / "digest.md").exists())


class PipelineChoiceTest(unittest.TestCase):
    """Выбор конвейера и откат."""

    def test_default_is_new(self) -> None:
        with patch.dict("os.environ", {}, clear=False):
            import os

            os.environ.pop(daily_module.PIPELINE_ENV, None)
            self.assertEqual(daily_module.resolve_pipeline(), "new")

    def test_legacy_from_environment(self) -> None:
        with patch.dict(
            "os.environ", {daily_module.PIPELINE_ENV: "legacy"}
        ):
            self.assertEqual(daily_module.resolve_pipeline(), "legacy")

    def test_unknown_value_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            daily_module.resolve_pipeline("experimental")

    def test_dispatch_uses_legacy_runner(self) -> None:
        with patch.object(
            daily_module,
            "run_legacy_pipeline",
            return_value=daily_module.DailyResult(
                issue_date=ISSUE_DATE,
                pipeline="legacy",
                status=STATUS_READY,
                created=True,
            ),
        ) as legacy:
            result = daily_module.run_daily(
                issue_date=ISSUE_DATE, pipeline="legacy"
            )
        legacy.assert_called_once()
        self.assertTrue(result.created)

    def test_legacy_runner_reports_empty_day(self) -> None:
        directory, archive, _state = self._archives_for_legacy()
        with directory, patch(
            "src.main.run_collection",
            return_value=type("Stats", (), {"path": "x"})(),
        ), patch(
            "src.storage.publications_path",
            return_value=Path(directory.name) / "missing.json",
        ):
            result = daily_module.run_legacy_pipeline(
                issue_date=ISSUE_DATE, archive_dir=archive
            )
        self.assertFalse(result.created)
        self.assertFalse(result.failed)

    def test_legacy_reduced_marks_limits(self) -> None:
        directory, archive, _state = self._archives_for_legacy()
        with directory:
            target = archive / ISSUE_DATE / "digest.md"
            target.parent.mkdir(parents=True)
            target.write_text(
                "---\nlayout: digest\ntitle: NewsDigest\n---\n"
                f"# NewsDigest — {ISSUE_DATE}\n\nСтарый текст выпуска.\n",
                encoding="utf-8",
            )
            publications_file = Path(directory.name) / "publications.json"
            publications_file.write_text("{}", encoding="utf-8")
            stats = type(
                "Stats", (), {"sources_ok": 6, "sources_failed": 1}
            )()
            digest = type("Digest", (), {"path": str(target)})()
            with patch(
                "src.main.run_collection", return_value=stats
            ), patch(
                "src.storage.publications_path",
                return_value=publications_file,
            ), patch(
                "src.storage.load_publications", return_value=[object()]
            ), patch(
                "src.analytics.run_analytics", return_value=digest
            ):
                result = daily_module.run_legacy_pipeline(
                    issue_date=ISSUE_DATE, archive_dir=archive
                )
            self.assertTrue(result.created)
            self.assertEqual(result.status, STATUS_REDUCED)
            text = target.read_text(encoding="utf-8")
            self.assertIn("Статус выпуска: сокращённый", text)
            self.assertIn("## Ограничения выпуска", text)

    def _archives_for_legacy(self):
        directory = tempfile.TemporaryDirectory()
        root = Path(directory.name)
        return directory, root / "archive", root / "state"


# ----------------------------------------------------------------------
# 9. Workflow: расписание, конкуренция и публикация
# ----------------------------------------------------------------------


class WorkflowTest(unittest.TestCase):
    """Синтаксис и ключевые правила GitHub Actions workflow."""

    @classmethod
    def setUpClass(cls) -> None:
        import yaml

        path = PROJECT_ROOT / ".github" / "workflows" / "daily-digest.yml"
        cls.path = path
        cls.data = yaml.safe_load(path.read_text(encoding="utf-8"))

    def test_schedule_is_0515_msk(self) -> None:
        triggers = self.data[True] if True in self.data else self.data["on"]
        self.assertEqual(triggers["schedule"], [{"cron": "15 2 * * *"}])

    def test_concurrency_prevents_parallel_runs(self) -> None:
        self.assertEqual(self.data["concurrency"]["group"], "daily-digest")
        self.assertFalse(self.data["concurrency"]["cancel-in-progress"])

    def test_pipeline_choice_and_model_are_explicit(self) -> None:
        env = self.data["jobs"]["digest"]["env"]
        self.assertIn("NEWSDIGEST_PIPELINE", env)
        self.assertEqual(env["DEEPSEEK_MODEL"], "deepseek-flash")

    def test_only_digest_is_committed(self) -> None:
        text = self.path.read_text(encoding="utf-8")
        self.assertIn('git add "archive/${DATE}/digest.md"', text)
        self.assertNotIn("git add .state", text)
        self.assertNotIn("git add -A", text)
        self.assertNotIn("git add .", text)

    def test_entry_point_is_production_module(self) -> None:
        text = self.path.read_text(encoding="utf-8")
        self.assertIn("python -m src.daily", text)

    def test_state_is_cached_for_safe_rerun(self) -> None:
        text = self.path.read_text(encoding="utf-8")
        self.assertIn("actions/cache/restore@v4", text)
        self.assertIn("actions/cache/save@v4", text)
        self.assertIn("path: .state", text)
        steps = self.data["jobs"]["digest"]["steps"]
        names = [step.get("name") for step in steps]
        self.assertLess(
            names.index("Restore pipeline state"),
            names.index("Build and verify digest"),
        )
        self.assertGreater(
            names.index("Save pipeline state"),
            names.index("Build and verify digest"),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
