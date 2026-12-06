"""Офлайн-тест аналитической редакции (пакет 3.3).

Проверяются оценки C и R, редакционный допуск, ссылки на источники и события,
различение факта и прогноза, неполная доказательная база, финальная
дедупликация, отсутствие искусственного добора, композиция выпуска, бюджет и
обработка ошибок. Сети нет: ответы модели подменяются заготовками, поэтому
платные запросы не выполняются.

Запуск из корня проекта::

    python tests/manual_test_analytical_edition.py
"""

from __future__ import annotations

import json as _json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytical_edition import (  # noqa: E402
    FORMAT_A,
    FORMAT_B,
    FORMAT_C,
    ISSUE_NOT_READY,
    ISSUE_READY,
    ISSUE_REDUCED,
    MAX_OUTPUT_BUDGET_TOKENS,
    AnalyticalConfig,
    AnalyticalEditionError,
    build_publication_payload,
    build_source_registry,
    render_issue_markdown,
    run_analytical_edition,
    to_legacy_events,
    validate_issue_rendering,
)
from src.deepseek_client import MissingAPIKeyError  # noqa: E402
from src.editorial_selection import (  # noqa: E402
    SFactors,
    SelectedEvent,
    SelectionConfig,
    SelectionResult,
    SelectionStats,
    significance_from_factors,
)
from src.enrichment import (  # noqa: E402
    ACCESS_DESCRIPTION,
    ACCESS_READ,
    EnrichmentConfig,
    EnrichmentResult,
    EnrichmentStats,
    EventEnrichmentStats,
    EventEvidence,
    EvidenceSource,
)
from src.publication import ORIGIN_RSS, Publication  # noqa: E402

#: Текст прочитанной страницы по умолчанию.
DEFAULT_TEXT = (
    "Прочитанный текст страницы с проверяемыми подробностями события. " * 6
)


# ----------------------------------------------------------------------
# Заготовки данных
# ----------------------------------------------------------------------


class FakeResponse:
    """Минимальная замена httpx.Response."""

    def __init__(self, text: str, status_code: int = 200) -> None:
        self.text = text
        self.status_code = status_code

    def json(self):
        return _json.loads(self.text)


class FakeClient:
    """Отдаёт заготовленные ответы по очереди и запоминает запросы.

    ``failures`` — номера запросов (с нуля), на которые вернётся HTTP 500.
    ``usage`` — сообщать ли в ответе расход токенов.
    """

    def __init__(
        self,
        contents: list[str] | None = None,
        *,
        failures: set[int] | None = None,
        usage: bool = True,
        finish_reason: str = "stop",
    ) -> None:
        self.contents = list(contents or [])
        self.failures = set(failures or ())
        self.usage = usage
        self.finish_reason = finish_reason
        self.requests: list[dict] = []

    def post(self, url, *, headers=None, json=None, timeout=None):
        index = len(self.requests)
        self.requests.append({"url": url, "json": json})
        if index in self.failures:
            return FakeResponse(
                _json.dumps({"error": "server error"}), status_code=500
            )
        content = (
            self.contents.pop(0) if self.contents else materials_json([])
        )
        body = {
            "model": "deepseek-flash",
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": self.finish_reason,
                }
            ],
        }
        if self.usage:
            body["usage"] = {
                "prompt_tokens": 1000,
                "completion_tokens": 200,
                "total_tokens": 1200,
            }
        return FakeResponse(_json.dumps(body, ensure_ascii=False))

    def user_prompt(self, index: int) -> str:
        """Пользовательское сообщение из запроса ``index``."""
        return self.requests[index]["json"]["messages"][-1]["content"]

    def payloads(self, index: int) -> list[dict]:
        """JSON доказательной базы из пользовательского сообщения."""
        prompt = self.user_prompt(index)
        marker = "Доказательная база (JSON"
        rest = prompt.split("\n", 1)[1] if marker in prompt else prompt
        start = rest.index("[")
        end = rest.index("\n\n", start)
        return _json.loads(rest[start:end])


def materials_json(
    materials: list[dict],
    *,
    day_picture: str = "",
) -> str:
    """Сериализовать ответ модели."""
    return _json.dumps(
        {"day_picture": day_picture, "materials": materials},
        ensure_ascii=False,
    )


def make_event(
    index: int,
    *,
    significance: float = 60.0,
    title: str | None = None,
    topic: str = "tech",
    publication_ids: tuple[str, ...] | None = None,
) -> SelectedEvent:
    """Событие отбора с заданной значимостью."""
    return SelectedEvent(
        event_id=f"ev-{index:02d}",
        title=title or f"Событие номер {index}",
        kind="event",
        change="Существенное изменение",
        publication_ids=publication_ids or (f"pub-{index:02d}",),
        primary_topic=topic,
        secondary_topics=(),
        factors=SFactors(3, 3, 3, 3, 3),
        significance=significance,
        significance_rationale="Обоснование значимости",
        evidence_limits="Ограничения доказательной базы",
        verification=("Проверить первоисточник",),
        batches=(0,),
    )


def make_source(
    source_id: str,
    *,
    access: str = ACCESS_READ,
    text: str | None = DEFAULT_TEXT,
    description: str = "Поисковое описание источника",
    domain: str | None = None,
    limits: tuple[str, ...] = (),
    truncated: bool = False,
    title: str | None = None,
    authority: int | None = None,
    tier: int | None = 2,
) -> EvidenceSource:
    """Источник доказательной базы."""
    resolved_domain = domain or f"{source_id}.example"
    url = f"https://{resolved_domain}/{source_id}"
    is_read = access == ACCESS_READ
    return EvidenceSource(
        source_id=source_id,
        url=url,
        normalized_url=url,
        domain=resolved_domain,
        origin="rss",
        discovery="event_publication",
        title=title or f"Источник {source_id}",
        date="2026-12-06T10:00:00Z",
        date_precision="exact",
        independence_group=None,
        access=access,
        fetch_status="ok" if is_read else "not_attempted",
        failure_kind=None,
        text=(text if text is not None else DEFAULT_TEXT) if is_read else "",
        description=description,
        truncated=truncated,
        limits=limits,
        error=None,
        reused=False,
        authority=authority,
        tier=tier,
        reliability="high",
    )


def make_evidence(
    event: SelectedEvent,
    sources: tuple[EvidenceSource, ...],
    *,
    status: str = "enriched",
    constraints: tuple[str, ...] = (),
) -> EventEvidence:
    """Доказательная база события."""
    return EventEvidence(
        event=event,
        sources=sources,
        status=status,
        constraints=constraints,
        search_queries=(),
        stats=EventEnrichmentStats(sources_total=len(sources)),
    )


def make_enrichment(*items: EventEvidence) -> EnrichmentResult:
    """Результат обогащения для прогона."""
    return EnrichmentResult(
        items=list(items),
        config=EnrichmentConfig(fetch_budget=0, extra_search_budget=0),
        stats=EnrichmentStats(),
    )


def simple_evidence(
    index: int,
    *,
    significance: float = 60.0,
    title: str | None = None,
    read_sources: int = 2,
    source_id_prefix: str = "src",
    description_only: bool = False,
    status: str = "enriched",
    constraints: tuple[str, ...] = (),
) -> EventEvidence:
    """Событие с несколькими прочитанными или описанными источниками."""
    event = make_event(
        index, significance=significance, title=title, publication_ids=()
    )
    sources = tuple(
        make_source(
            f"{source_id_prefix}-{index:02d}-{position}",
            access=ACCESS_DESCRIPTION if description_only else ACCESS_READ,
        )
        for position in range(read_sources)
    )
    return make_evidence(event, sources, status=status, constraints=constraints)


def material_payload(
    event_id: str,
    source_ids: list[str],
    *,
    title: str = "Содержательный заголовок материала",
    info_type: str = "confirmed_fact",
    facts: list[dict] | None = None,
    statements: list[dict] | None = None,
    analysis: list[str] | None = None,
    context: str = "Контекст и механизм влияния",
    figures: list[str] | None = None,
    consequences: str = "Последствия и значимость события",
    personal: str = "",
    checkpoints: list[str] | None = None,
    uncertainty: str = "Полнота данных ограничена",
    confidence: int = 4,
    readiness: int = 2,
    confidence_rationale: str = "Официальный документ подтверждает факт",
    readiness_rationale: str = "Статус информации определён",
    material_format: str = FORMAT_A,
    factors: dict | None = None,
    event_date: str = "",
    period: str = "",
) -> dict:
    """Материал ответа модели."""
    if facts is None:
        facts = [
            {
                "text": f"Подтверждённый факт события {event_id}",
                "source_ids": list(source_ids),
            }
        ]
    body = {
        "event_id": event_id,
        "title": title,
        "info_type": info_type,
        "facts": facts,
        "statements": statements or [],
        "analysis": analysis or [],
        "context": context,
        "figures": figures or [],
        "consequences": consequences,
        "personal_relevance": personal,
        "checkpoints": checkpoints or [],
        "uncertainty": uncertainty,
        "confidence": confidence,
        "confidence_rationale": confidence_rationale,
        "readiness": readiness,
        "readiness_rationale": readiness_rationale,
        "format": material_format,
        "event_date": event_date,
        "period": period,
    }
    if factors is not None:
        body["factors"] = dict(factors)
    return body


def run_one(
    evidence: EnrichmentResult,
    materials: list[dict],
    *,
    config: AnalyticalConfig | None = None,
    day_picture: str = "",
):
    """Прогон с одним успешным ответом модели."""
    client = FakeClient(
        [materials_json(materials, day_picture=day_picture)]
    )
    issue = run_analytical_edition(
        evidence, config=config, api_key="test-key", client=client
    )
    return issue, client


# ----------------------------------------------------------------------
# Бюджет, режим thinking, usage
# ----------------------------------------------------------------------


class BudgetTest(unittest.TestCase):
    """Бюджет входа и выхода, thinking и данные usage."""

    def test_too_small_input_budget_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AnalyticalConfig(input_budget_tokens=100)

    def test_too_small_output_budget_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AnalyticalConfig(output_budget_tokens=100)

    def test_output_budget_above_model_limit_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AnalyticalConfig(
                output_budget_tokens=MAX_OUTPUT_BUDGET_TOKENS + 1
            )

    def test_default_output_budget_is_sixteen_thousand(self) -> None:
        self.assertEqual(AnalyticalConfig().output_budget_tokens, 16_384)

    def test_truncated_answer_is_not_accepted(self) -> None:
        """finish_reason=length — не материал выпуска и не повод повторять."""
        client = FakeClient(
            ['{"day_picture": "", "materials": [{"title": "обрыв'],
            finish_reason="length",
        )
        with self.assertRaises(AnalyticalEditionError) as caught:
            run_analytical_edition(
                make_enrichment(simple_evidence(1)),
                api_key="test-key",
                client=client,
            )
        self.assertEqual(len(client.requests), 1)
        error = caught.exception
        self.assertIsNotNone(error.stats)
        self.assertEqual(error.stats.finish_reasons, {"length": 1})
        self.assertEqual(error.stats.requests, 1)
        self.assertEqual(error.usage["prompt_tokens"], 1000)
        self.assertIn("обрезан", "; ".join(error.failures))

    def test_stage_error_keeps_stats_and_usage(self) -> None:
        client = FakeClient(["не JSON", "тоже не JSON"])
        with self.assertRaises(AnalyticalEditionError) as caught:
            run_analytical_edition(
                make_enrichment(simple_evidence(1), simple_evidence(2)),
                config=AnalyticalConfig(
                    input_budget_tokens=1024,
                    source_text_chars=4000,
                    min_source_text_chars=200,
                ),
                api_key="test-key",
                client=client,
            )
        error = caught.exception
        self.assertIsNotNone(error.stats)
        self.assertEqual(error.stats.requests, 2)
        self.assertEqual(error.usage["completion_tokens"], 400)
        self.assertEqual(len(error.failures), 2)

    def test_thinking_is_sent_and_recorded(self) -> None:
        evidence = make_enrichment(simple_evidence(1))
        issue, client = run_one(
            evidence,
            [material_payload("ev-01", ["src-01-0", "src-01-1"])],
            config=AnalyticalConfig(thinking=True),
        )
        request = client.requests[0]["json"]
        self.assertEqual(request["thinking"], {"type": "enabled"})
        self.assertTrue(issue.stats.thinking)
        self.assertEqual(client.requests[0]["json"]["max_tokens"], 16384)

    def test_thinking_is_off_by_default(self) -> None:
        evidence = make_enrichment(simple_evidence(1))
        _, client = run_one(
            evidence, [material_payload("ev-01", ["src-01-0", "src-01-1"])]
        )
        request = client.requests[0]["json"]
        self.assertEqual(request["thinking"], {"type": "disabled"})
        self.assertFalse(client.requests[0]["json"]["thinking"]["type"] == "enabled")

    def test_single_request_when_evidence_fits(self) -> None:
        evidence = make_enrichment(
            simple_evidence(1), simple_evidence(2)
        )
        issue, client = run_one(
            evidence,
            [
                material_payload(
                    "ev-01",
                    ["src-01-0", "src-01-1"],
                    title="Компания выпустила новый продукт",
                ),
                material_payload(
                    "ev-02",
                    ["src-02-0", "src-02-1"],
                    title="Регулятор изменил правила рынка",
                ),
            ],
        )
        self.assertEqual(len(client.requests), 1)
        self.assertEqual(issue.stats.batches, 1)
        self.assertEqual(issue.stats.events_sent, 2)
        self.assertEqual(issue.stats.materials_kept, 2)

    def test_batching_when_budget_is_tight(self) -> None:
        events = [
            make_evidence(
                make_event(index, significance=60.0, publication_ids=()),
                tuple(
                    make_source(f"big-{index}-{pos}", text="Текст " * 2_000)
                    for pos in range(5)
                ),
            )
            for index in range(1, 4)
        ]
        evidence = make_enrichment(*events)
        contents = [
            materials_json(
                [
                    material_payload(
                        f"ev-0{index}",
                        [f"big-{index}-0"],
                        confidence=2,
                        material_format=FORMAT_B,
                    )
                ]
            )
            for index in range(1, 4)
        ]
        client = FakeClient(contents)
        issue = run_analytical_edition(
            evidence,
            config=AnalyticalConfig(
                input_budget_tokens=1024,
                source_text_chars=4000,
                min_source_text_chars=200,
            ),
            api_key="test-key",
            client=client,
        )
        self.assertGreaterEqual(issue.stats.batches, 2)
        self.assertEqual(issue.stats.events_sent, 3)
        self.assertEqual(issue.stats.events_unsent, 0)
        self.assertTrue(issue.stats.transfer_limits)
        self.assertEqual(issue.status, ISSUE_REDUCED)

    def test_events_beyond_max_batches_are_counted(self) -> None:
        events = [
            make_evidence(
                make_event(index, significance=60.0, publication_ids=()),
                tuple(
                    make_source(f"big-{index}-{pos}", text="Текст " * 2_000)
                    for pos in range(5)
                ),
            )
            for index in range(1, 4)
        ]
        client = FakeClient([materials_json([])])
        issue = run_analytical_edition(
            make_enrichment(*events),
            config=AnalyticalConfig(
                input_budget_tokens=1024,
                max_batches=1,
                source_text_chars=4000,
                min_source_text_chars=200,
            ),
            api_key="test-key",
            client=client,
        )
        self.assertEqual(len(client.requests), 1)
        self.assertEqual(issue.stats.events_sent, 1)
        self.assertEqual(issue.stats.events_unsent, 2)
        self.assertEqual(issue.status, ISSUE_NOT_READY)
        self.assertTrue(
            any("предела запросов" in item for item in issue.coverage_limits)
        )

    def test_usage_is_recorded_from_server(self) -> None:
        evidence = make_enrichment(simple_evidence(1))
        issue, _ = run_one(
            evidence, [material_payload("ev-01", ["src-01-0"])]
        )
        self.assertTrue(issue.stats.usage_available)
        self.assertEqual(issue.stats.prompt_tokens, 1000)
        self.assertEqual(issue.stats.completion_tokens, 200)
        self.assertEqual(issue.stats.total_tokens, 1200)

    def test_missing_usage_is_reported_honestly(self) -> None:
        evidence = make_enrichment(simple_evidence(1))
        client = FakeClient(
            [materials_json([material_payload("ev-01", ["src-01-0"])])],
            usage=False,
        )
        issue = run_analytical_edition(
            evidence, api_key="test-key", client=client
        )
        self.assertFalse(issue.stats.usage_available)
        self.assertEqual(issue.stats.prompt_tokens, 0)
        self.assertEqual(issue.stats.requests, 1)


# ----------------------------------------------------------------------
# C, R и редакционный допуск
# ----------------------------------------------------------------------


class AdmissionTest(unittest.TestCase):
    """Оценки C и R и правила допуска материалов."""

    def test_ready_material_enters_main_block(self) -> None:
        issue, _ = run_one(
            make_enrichment(simple_evidence(1, significance=60.0)),
            [
                material_payload(
                    "ev-01",
                    ["src-01-0", "src-01-1"],
                    confidence=3,
                    material_format=FORMAT_B,
                )
            ],
        )
        self.assertEqual(issue.status, ISSUE_READY)
        self.assertEqual(len(issue.main), 1)
        self.assertEqual(issue.main[0].c, "C-3")
        self.assertEqual(issue.main[0].r, "R-2")

    def test_r1_is_not_published(self) -> None:
        issue, _ = run_one(
            make_enrichment(simple_evidence(1)),
            [
                material_payload(
                    "ev-01", ["src-01-0"], readiness=1
                )
            ],
        )
        self.assertEqual(issue.status, ISSUE_NOT_READY)
        self.assertEqual(issue.materials, ())
        self.assertEqual(
            issue.stats.materials_excluded.get("readiness_below_minimum"), 1
        )

    def test_c0_is_not_published(self) -> None:
        issue, _ = run_one(
            make_enrichment(simple_evidence(1)),
            [material_payload("ev-01", ["src-01-0"], confidence=0)],
        )
        self.assertEqual(issue.status, ISSUE_NOT_READY)
        self.assertEqual(issue.stats.materials_excluded.get("confidence_c0"), 1)

    def test_c1_becomes_short_additional_material(self) -> None:
        issue, _ = run_one(
            make_enrichment(simple_evidence(1, significance=80.0)),
            [
                material_payload(
                    "ev-01",
                    ["src-01-0", "src-01-1"],
                    confidence=1,
                    material_format=FORMAT_A,
                )
            ],
        )
        self.assertIsNone(issue.lead)
        self.assertEqual(issue.main, ())
        self.assertEqual(len(issue.additional), 1)
        self.assertEqual(issue.additional[0].format, FORMAT_C)
        self.assertEqual(issue.status, ISSUE_REDUCED)

    def test_below_significance_threshold_is_excluded(self) -> None:
        issue, _ = run_one(
            make_enrichment(simple_evidence(1, significance=30.0)),
            [material_payload("ev-01", ["src-01-0"], confidence=4)],
        )
        self.assertEqual(issue.status, ISSUE_NOT_READY)
        self.assertEqual(
            issue.stats.materials_excluded.get("below_significance_threshold"),
            1,
        )

    def test_description_only_caps_confidence_and_format(self) -> None:
        evidence = make_enrichment(
            simple_evidence(1, significance=80.0, description_only=True)
        )
        issue, _ = run_one(
            evidence,
            [
                material_payload(
                    "ev-01",
                    ["src-01-0", "src-01-1"],
                    confidence=4,
                    material_format=FORMAT_A,
                )
            ],
        )
        self.assertEqual(len(issue.additional), 1)
        material = issue.additional[0]
        self.assertEqual(material.confidence, 1)
        self.assertEqual(material.format, FORMAT_C)
        self.assertIn("только описание", " ".join(material.warnings))
        self.assertEqual(issue.main, ())

    def test_confidence_rationale_is_required(self) -> None:
        payload = material_payload("ev-01", ["src-01-0"])
        payload["confidence_rationale"] = ""
        issue, _ = run_one(make_enrichment(simple_evidence(1)), [payload])
        self.assertEqual(issue.status, ISSUE_NOT_READY)
        self.assertEqual(
            issue.stats.materials_excluded.get(
                "missing_confidence_rationale"
            ),
            1,
        )

    def test_readiness_rationale_is_required(self) -> None:
        payload = material_payload("ev-01", ["src-01-0"])
        payload["readiness_rationale"] = ""
        issue, _ = run_one(make_enrichment(simple_evidence(1)), [payload])
        self.assertEqual(
            issue.stats.materials_excluded.get("missing_readiness_rationale"),
            1,
        )


# ----------------------------------------------------------------------
# Ссылки на источники и события
# ----------------------------------------------------------------------


class SourceReferenceTest(unittest.TestCase):
    """Проверка идентификаторов событий и источников."""

    def test_fabricated_event_id_drops_material(self) -> None:
        issue, _ = run_one(
            make_enrichment(simple_evidence(1)),
            [material_payload("ev-99", ["src-01-0"])],
        )
        self.assertEqual(issue.status, ISSUE_NOT_READY)
        self.assertEqual(
            issue.stats.materials_excluded.get("unknown_event_id"), 1
        )

    def test_fabricated_source_id_drops_material(self) -> None:
        issue, _ = run_one(
            make_enrichment(simple_evidence(1)),
            [material_payload("ev-01", ["src-01-0", "fake-source"])],
        )
        self.assertEqual(issue.status, ISSUE_NOT_READY)
        self.assertEqual(
            issue.stats.materials_excluded.get("fabricated_source_id"), 1
        )

    def test_fact_without_source_is_rejected(self) -> None:
        payload = material_payload("ev-01", ["src-01-0"])
        payload["facts"] = [{"text": "Факт без источника", "source_ids": []}]
        issue, _ = run_one(make_enrichment(simple_evidence(1)), [payload])
        self.assertEqual(
            issue.stats.materials_excluded.get("fact_without_source"), 1
        )

    def test_material_keeps_only_used_source_ids(self) -> None:
        evidence = simple_evidence(1)
        material = material_payload(
            "ev-01",
            ["src-01-0"],
            facts=[
                {
                    "text": "Первый факт",
                    "source_ids": ["src-01-0"],
                }
            ],
            statements=[
                {
                    "text": "Прогноз аналитиков",
                    "kind": "forecast",
                    "source_ids": ["src-01-1"],
                }
            ],
        )
        issue, _ = run_one(make_enrichment(evidence), [material])
        self.assertEqual(len(issue.main), 1)
        self.assertEqual(
            issue.main[0].source_ids, ("src-01-0", "src-01-1")
        )
        data = issue.main[0].as_dict()
        self.assertEqual(data["source_ids"], ["src-01-0", "src-01-1"])

    def test_sources_from_another_event_are_rejected(self) -> None:
        evidence = make_enrichment(
            simple_evidence(1, source_id_prefix="a"),
            simple_evidence(2, source_id_prefix="b"),
        )
        issue, _ = run_one(
            evidence,
            [
                material_payload("ev-01", ["a-01-0"]),
                # Источник второго события в материале первого.
                material_payload("ev-02", ["a-01-1"]),
            ],
        )
        self.assertEqual(
            issue.stats.materials_excluded.get("fabricated_source_id"), 1
        )
        self.assertEqual(issue.stats.materials_kept, 1)


# ----------------------------------------------------------------------
# Факты, заявления, прогнозы и выводы
# ----------------------------------------------------------------------


class InformationTypeTest(unittest.TestCase):
    """Различение факта, прогноза, слуха и аналитического вывода."""

    def test_forecast_stays_out_of_facts(self) -> None:
        material = material_payload(
            "ev-01",
            ["src-01-0"],
            info_type="forecast",
            facts=[
                {
                    "text": "ОЭСР опубликовала прогноз роста",
                    "source_ids": ["src-01-0"],
                }
            ],
            statements=[
                {
                    "text": "ОЭСР ожидает роста ВВП на 2% в 2027 году",
                    "kind": "forecast",
                    "source_ids": ["src-01-0"],
                }
            ],
            analysis=["Прогноз не означает реализацию"],
            confidence=3,
            material_format=FORMAT_B,
        )
        issue, _ = run_one(make_enrichment(simple_evidence(1)), [material])
        item = issue.main[0]
        self.assertEqual(item.info_type, "forecast")
        self.assertEqual(len(item.facts), 1)
        self.assertEqual(len(item.statements), 1)
        self.assertEqual(item.statements[0].kind, "forecast")
        data = item.as_dict()
        self.assertEqual(len(data["facts"]), 1)
        self.assertEqual(data["statements"][0]["kind"], "forecast")
        self.assertEqual(data["analysis"], ["Прогноз не означает реализацию"])

    def test_rumor_is_marked_as_statement(self) -> None:
        material = material_payload(
            "ev-01",
            ["src-01-0"],
            info_type="leak",
            statements=[
                {
                    "text": "Неофициальные характеристики устройства",
                    "kind": "rumor",
                    "source_ids": ["src-01-0"],
                }
            ],
            facts=[],
            confidence=1,
            material_format=FORMAT_C,
        )
        issue, _ = run_one(
            make_enrichment(simple_evidence(1, significance=80.0)),
            [material],
        )
        self.assertEqual(len(issue.additional), 1)
        self.assertIsNone(issue.lead)
        self.assertEqual(
            issue.additional[0].statements[0].kind, "rumor"
        )

    def test_invalid_statement_kind_drops_material(self) -> None:
        payload = material_payload("ev-01", ["src-01-0"])
        payload["statements"] = [
            {
                "text": "Утверждение",
                "kind": "opinion",
                "source_ids": ["src-01-0"],
            }
        ]
        issue, _ = run_one(make_enrichment(simple_evidence(1)), [payload])
        self.assertEqual(
            issue.stats.materials_excluded.get("invalid_statement_kind"), 1
        )

    def test_invalid_info_type_drops_material(self) -> None:
        payload = material_payload("ev-01", ["src-01-0"])
        payload["info_type"] = "rumor"
        issue, _ = run_one(make_enrichment(simple_evidence(1)), [payload])
        self.assertEqual(
            issue.stats.materials_excluded.get("invalid_info_type"), 1
        )

    def test_consequences_and_uncertainty_are_required(self) -> None:
        payload = material_payload("ev-01", ["src-01-0"])
        payload["uncertainty"] = ""
        issue, _ = run_one(make_enrichment(simple_evidence(1)), [payload])
        self.assertEqual(
            issue.stats.materials_excluded.get("missing_uncertainty"), 1
        )


# ----------------------------------------------------------------------
# Неполная доказательная база
# ----------------------------------------------------------------------


class InsufficientEvidenceTest(unittest.TestCase):
    """Неполные доказательства: краткий формат вместо выдумывания."""

    def test_claims_without_sources_are_dropped(self) -> None:
        event = make_evidence(
            make_event(
                1, significance=80.0, publication_ids=()
            ),
            (),
            status="insufficient_data",
            constraints=("Полный текст не получен",),
        )
        issue, _ = run_one(
            make_enrichment(event),
            [material_payload("ev-01", [], facts=[], confidence=4)],
        )
        self.assertEqual(issue.status, ISSUE_NOT_READY)
        self.assertEqual(
            issue.stats.materials_excluded.get("no_supported_claims"), 1
        )

    def test_insufficient_evidence_keeps_brief_marked_material(self) -> None:
        event = make_evidence(
            make_event(
                1, significance=80.0, publication_ids=()
            ),
            (make_source("search-1", access=ACCESS_DESCRIPTION),),
            status="insufficient_data",
            constraints=("Первоисточник недоступен",),
        )
        issue, _ = run_one(
            make_enrichment(event),
            [
                material_payload(
                    "ev-01",
                    ["search-1"],
                    confidence=2,
                    material_format=FORMAT_A,
                )
            ],
        )
        self.assertEqual(issue.main, ())
        self.assertEqual(len(issue.additional), 1)
        self.assertEqual(issue.additional[0].format, FORMAT_C)
        self.assertEqual(issue.additional[0].confidence, 1)
        self.assertIn("Первоисточник недоступен", issue.coverage_limits)
        self.assertEqual(issue.status, ISSUE_REDUCED)

    def test_insufficient_evidence_with_r1_is_excluded(self) -> None:
        event = make_evidence(
            make_event(1, significance=80.0, publication_ids=()),
            (make_source("search-1", access=ACCESS_DESCRIPTION),),
            status="insufficient_data",
        )
        issue, _ = run_one(
            make_enrichment(event),
            [
                material_payload(
                    "ev-01", ["search-1"], confidence=2, readiness=1
                )
            ],
        )
        self.assertEqual(issue.status, ISSUE_NOT_READY)
        self.assertEqual(
            issue.stats.materials_excluded.get("readiness_below_minimum"), 1
        )

    def test_format_a_requires_enough_read_evidence(self) -> None:
        issue, _ = run_one(
            make_enrichment(simple_evidence(1, read_sources=1)),
            [
                material_payload(
                    "ev-01", ["src-01-0"], confidence=4
                )
            ],
        )
        self.assertEqual(issue.main[0].format, FORMAT_B)
        self.assertIn("Формат A понижен", " ".join(issue.main[0].warnings))


# ----------------------------------------------------------------------
# Финальная смысловая дедупликация
# ----------------------------------------------------------------------


class DedupeTest(unittest.TestCase):
    """Объединение одинаковых событий и сохранение самостоятельных."""

    def test_same_event_from_two_events_is_merged(self) -> None:
        first = make_evidence(
            make_event(
                1,
                significance=60.0,
                title="Компания X снизила добычу нефти на 5 процентов",
                publication_ids=(),
            ),
            (make_source("shared", text=DEFAULT_TEXT),),
        )
        second = make_evidence(
            make_event(
                2,
                significance=60.0,
                title="Компания X снизила добычу нефти на 5 процентов за год",
                publication_ids=(),
            ),
            (make_source("shared", text=DEFAULT_TEXT),),
        )
        issue, _ = run_one(
            make_enrichment(first, second),
            [
                material_payload(
                    "ev-01",
                    ["shared"],
                    title="Компания X снизила добычу нефти на 5 процентов",
                    facts=[
                        {
                            "text": "Добыча снизилась на 5 процентов",
                            "source_ids": ["shared"],
                        }
                    ],
                ),
                material_payload(
                    "ev-02",
                    ["shared"],
                    title="Компания X снизила добычу нефти на 5 процентов за год",
                    facts=[
                        {
                            "text": "Снижение затронуло годовой план",
                            "source_ids": ["shared"],
                        }
                    ],
                ),
            ],
        )
        self.assertEqual(issue.stats.materials_merged, 1)
        self.assertEqual(issue.stats.materials_kept, 1)
        material = issue.main[0]
        self.assertEqual(material.merged_from, ("ev-01", "ev-02"))
        self.assertEqual(len(material.facts), 2)

    def test_independent_events_of_one_company_stay_separate(self) -> None:
        first = make_evidence(
            make_event(
                1,
                title="Газпром снизил добычу газа",
                publication_ids=(),
            ),
            (make_source("shared"),),
        )
        second = make_evidence(
            make_event(
                2,
                title="Газпром построил новый завод",
                publication_ids=(),
            ),
            (make_source("shared"),),
        )
        issue, _ = run_one(
            make_enrichment(first, second),
            [
                material_payload(
                    "ev-01",
                    ["shared"],
                    title="Газпром снизил добычу газа",
                    confidence=3,
                    material_format=FORMAT_B,
                ),
                material_payload(
                    "ev-02",
                    ["shared"],
                    title="Газпром построил новый завод",
                    confidence=3,
                    material_format=FORMAT_B,
                ),
            ],
        )
        self.assertEqual(issue.stats.materials_merged, 0)
        self.assertEqual(issue.stats.materials_kept, 2)
        event_ids = {item.event_id for item in issue.materials}
        self.assertEqual(event_ids, {"ev-01", "ev-02"})

    def test_same_event_returned_twice_is_merged(self) -> None:
        issue, _ = run_one(
            make_enrichment(simple_evidence(1)),
            [
                material_payload("ev-01", ["src-01-0"]),
                material_payload("ev-01", ["src-01-1"]),
            ],
        )
        self.assertEqual(issue.stats.materials_merged, 1)
        self.assertEqual(issue.stats.materials_kept, 1)


# ----------------------------------------------------------------------
# Композиция выпуска
# ----------------------------------------------------------------------


class CompositionTest(unittest.TestCase):
    """Картина дня, ведущее событие и блоки выпуска."""

    def test_lead_requires_significance_confidence_and_format(self) -> None:
        issue, _ = run_one(
            make_enrichment(simple_evidence(1, significance=80.0)),
            [material_payload("ev-01", ["src-01-0", "src-01-1"])],
            day_picture="Картина дня по проверенным материалам",
        )
        self.assertIsNotNone(issue.lead)
        self.assertEqual(issue.lead.event_id, "ev-01")
        self.assertEqual(issue.main[0].event_id, "ev-01")
        self.assertEqual(
            issue.day_picture, "Картина дня по проверенным материалам"
        )

    def test_no_lead_without_sufficient_confidence(self) -> None:
        issue, _ = run_one(
            make_enrichment(simple_evidence(1, significance=80.0)),
            [
                material_payload(
                    "ev-01",
                    ["src-01-0", "src-01-1"],
                    confidence=2,
                    material_format=FORMAT_A,
                )
            ],
        )
        self.assertIsNone(issue.lead)
        self.assertEqual(len(issue.main), 1)
        self.assertEqual(issue.main[0].format, FORMAT_B)
        self.assertEqual(issue.status, ISSUE_READY)

    def test_main_block_is_limited_to_five(self) -> None:
        events = [simple_evidence(index) for index in range(1, 7)]
        materials = [
            material_payload(
                f"ev-{index:02d}",
                [f"src-{index:02d}-0", f"src-{index:02d}-1"],
                title=f"Событие номер {index}",
                confidence=3,
                material_format=FORMAT_B,
            )
            for index in range(1, 7)
        ]
        issue, _ = run_one(
            make_enrichment(*events),
            materials,
            # Проверяется композиция, а не пакетирование: разрешаем один
            # запрос на шесть событий (по умолчанию предел — пять).
            config=AnalyticalConfig(max_events_per_batch=6),
        )
        self.assertEqual(len(issue.main), 5)
        self.assertEqual(len(issue.additional), 1)
        self.assertEqual(len(issue.materials), 6)

    def test_no_artificial_top_up(self) -> None:
        events = [
            simple_evidence(1, significance=60.0),
            simple_evidence(2, significance=45.0),
        ]
        materials = [
            material_payload(
                "ev-01",
                ["src-01-0", "src-01-1"],
                title="Компания выпустила новый продукт",
                confidence=3,
                material_format=FORMAT_B,
            ),
            material_payload(
                "ev-02",
                ["src-02-0", "src-02-1"],
                title="Регулятор изменил правила рынка",
                confidence=3,
                material_format=FORMAT_B,
            ),
        ]
        issue, _ = run_one(make_enrichment(*events), materials)
        self.assertEqual(len(issue.main), 1)
        self.assertEqual(len(issue.additional), 1)
        self.assertEqual(len(issue.materials), 2)
        self.assertEqual(issue.main[0].event_id, "ev-01")
        self.assertEqual(issue.additional[0].event_id, "ev-02")

    def test_threshold_boundaries(self) -> None:
        events = [
            simple_evidence(1, significance=55.0),
            simple_evidence(2, significance=40.0),
        ]
        materials = [
            material_payload(
                "ev-01",
                ["src-01-0", "src-01-1"],
                title="Компания выпустила новый продукт",
                confidence=3,
                material_format=FORMAT_B,
            ),
            material_payload(
                "ev-02",
                ["src-02-0", "src-02-1"],
                title="Регулятор изменил правила рынка",
                confidence=3,
                material_format=FORMAT_B,
            ),
        ]
        issue, _ = run_one(make_enrichment(*events), materials)
        self.assertEqual([item.event_id for item in issue.main], ["ev-01"])
        self.assertEqual(
            [item.event_id for item in issue.additional], ["ev-02"]
        )

    def test_additional_only_issue_is_reduced(self) -> None:
        issue, _ = run_one(
            make_enrichment(simple_evidence(1, significance=45.0)),
            [
                material_payload(
                    "ev-01",
                    ["src-01-0", "src-01-1"],
                    confidence=3,
                    material_format=FORMAT_B,
                )
            ],
        )
        self.assertEqual(issue.status, ISSUE_REDUCED)
        self.assertEqual(issue.main, ())
        self.assertEqual(len(issue.additional), 1)

    def test_empty_response_gives_not_ready_status(self) -> None:
        issue, _ = run_one(make_enrichment(simple_evidence(1)), [])
        self.assertEqual(issue.status, ISSUE_NOT_READY)
        self.assertIsNone(issue.lead)
        self.assertEqual(issue.materials, ())
        self.assertTrue(issue.stats.usage_available)

    def test_checkpoints_are_aggregated(self) -> None:
        events = [simple_evidence(1), simple_evidence(2)]
        materials = [
            material_payload(
                "ev-01",
                ["src-01-0", "src-01-1"],
                confidence=3,
                material_format=FORMAT_B,
                checkpoints=["Отчёт компании за квартал"],
            ),
            material_payload(
                "ev-02",
                ["src-02-0", "src-02-1"],
                confidence=3,
                material_format=FORMAT_B,
                checkpoints=["Решение регулятора"],
            ),
        ]
        issue, _ = run_one(make_enrichment(*events), materials)
        self.assertEqual(
            issue.checkpoints,
            ("Отчёт компании за квартал", "Решение регулятора"),
        )

    def test_empty_evidence_makes_no_request(self) -> None:
        client = FakeClient([])
        issue = run_analytical_edition(
            make_enrichment(), api_key="test-key", client=client
        )
        self.assertEqual(issue.status, ISSUE_NOT_READY)
        self.assertEqual(client.requests, [])
        self.assertEqual(issue.stats.events_input, 0)

    def test_below_threshold_events_are_not_in_issue(self) -> None:
        events = [
            simple_evidence(1, significance=60.0),
            simple_evidence(2, significance=20.0),
        ]
        materials = [
            material_payload(
                "ev-01",
                ["src-01-0", "src-01-1"],
                confidence=3,
                material_format=FORMAT_B,
            ),
            material_payload(
                "ev-02",
                ["src-02-0", "src-02-1"],
                confidence=3,
                material_format=FORMAT_B,
            ),
        ]
        issue, _ = run_one(make_enrichment(*events), materials)
        self.assertEqual(
            [item.event_id for item in issue.materials], ["ev-01"]
        )


# ----------------------------------------------------------------------
# Бюджет передачи доказательств
# ----------------------------------------------------------------------


class EvidenceTransferTest(unittest.TestCase):
    """Передача доказательств: сокращение, происхождение, без повторов."""

    def test_source_text_is_limited_and_marked(self) -> None:
        event = make_evidence(
            make_event(1, publication_ids=()),
            (make_source("src-01-0", text="Т" * 2_000),),
        )
        client = FakeClient(
            [materials_json([material_payload("ev-01", ["src-01-0"])])]
        )
        run_analytical_edition(
            make_enrichment(event),
            config=AnalyticalConfig(
                source_text_chars=500, min_source_text_chars=200
            ),
            api_key="test-key",
            client=client,
        )
        source = client.payloads(0)[0]["sources"][0]
        self.assertEqual(len(source["text"]), 500)
        self.assertTrue(source["text_truncated"])
        self.assertEqual(source["text_chars_available"], 2_000)

    def test_description_only_is_not_sent_as_text(self) -> None:
        event = make_evidence(
            make_event(1, publication_ids=()),
            (make_source("search-1", access=ACCESS_DESCRIPTION),),
        )
        client = FakeClient(
            [materials_json([material_payload("ev-01", ["search-1"])])]
        )
        run_analytical_edition(
            make_enrichment(event), api_key="test-key", client=client
        )
        source = client.payloads(0)[0]["sources"][0]
        self.assertEqual(source["access"], "description_only")
        self.assertEqual(source["text"], "")
        self.assertTrue(source["description"])

    def test_identical_source_text_is_not_sent_twice_in_one_request(
        self,
    ) -> None:
        shared_text = "Одинаковый текст источника. " * 40
        first = make_evidence(
            make_event(1, significance=60.0, publication_ids=()),
            (make_source("shared", text=shared_text),),
        )
        second = make_evidence(
            make_event(2, significance=50.0, publication_ids=()),
            (make_source("shared", text=shared_text),),
        )
        client = FakeClient(
            [
                materials_json(
                    [
                        material_payload("ev-01", ["shared"]),
                        material_payload(
                            "ev-02",
                            ["shared"],
                            confidence=3,
                            material_format=FORMAT_B,
                        ),
                    ]
                )
            ]
        )
        issue = run_analytical_edition(
            make_enrichment(first, second),
            api_key="test-key",
            client=client,
        )
        payloads = client.payloads(0)
        second_source = payloads[1]["sources"][0]
        self.assertEqual(second_source["text"], "")
        self.assertEqual(second_source["text_reused_from_event"], "ev-01")
        self.assertGreater(issue.stats.repeated_text_omitted_chars, 0)

    def test_significance_is_passed_and_not_recomputed(self) -> None:
        event = simple_evidence(1, significance=73.5)
        client = FakeClient(
            [
                materials_json(
                    [
                        material_payload(
                            "ev-01",
                            ["src-01-0", "src-01-1"],
                            confidence=3,
                            material_format=FORMAT_B,
                        )
                    ]
                )
            ]
        )
        issue = run_analytical_edition(
            make_enrichment(event), api_key="test-key", client=client
        )
        self.assertEqual(client.payloads(0)[0]["significance"], 73.5)
        self.assertEqual(issue.main[0].significance, 73.5)


# ----------------------------------------------------------------------
# Обработка ошибок
# ----------------------------------------------------------------------


class ErrorHandlingTest(unittest.TestCase):
    """Ошибки конфигурации, транспорта и разбора ответа."""

    def test_missing_api_key_is_not_swallowed(self) -> None:
        client = FakeClient([])
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}):
            with self.assertRaises(MissingAPIKeyError):
                run_analytical_edition(
                    make_enrichment(simple_evidence(1)),
                    api_key="",
                    client=client,
                )
        self.assertEqual(client.requests, [])

    def test_failed_batch_does_not_cancel_the_other(self) -> None:
        events = [
            make_evidence(
                make_event(index, significance=60.0, publication_ids=()),
                tuple(
                    make_source(f"big-{index}-{pos}", text="Текст " * 2_000)
                    for pos in range(5)
                ),
            )
            for index in range(1, 3)
        ]
        client = FakeClient(
            [
                materials_json(
                    [
                        material_payload(
                            "ev-02",
                            ["big-2-0"],
                            confidence=3,
                            material_format=FORMAT_B,
                        )
                    ]
                )
            ],
            failures={0},
        )
        issue = run_analytical_edition(
            make_enrichment(*events),
            config=AnalyticalConfig(
                input_budget_tokens=1024,
                source_text_chars=4000,
                min_source_text_chars=200,
            ),
            api_key="test-key",
            client=client,
        )
        self.assertEqual(len(client.requests), 2)
        self.assertEqual(len(issue.stats.failed_batches), 1)
        self.assertEqual(issue.stats.materials_kept, 1)
        self.assertEqual(issue.status, ISSUE_REDUCED)

    def test_all_failed_batches_raise_stage_error(self) -> None:
        client = FakeClient([], failures={0})
        with self.assertRaises(AnalyticalEditionError):
            run_analytical_edition(
                make_enrichment(simple_evidence(1)),
                api_key="test-key",
                client=client,
            )

    def test_invalid_json_in_one_batch_is_recorded(self) -> None:
        events = [
            make_evidence(
                make_event(index, significance=60.0, publication_ids=()),
                tuple(
                    make_source(f"big-{index}-{pos}", text="Текст " * 2_000)
                    for pos in range(5)
                ),
            )
            for index in range(1, 3)
        ]
        client = FakeClient(
            [
                "это не JSON",
                materials_json(
                    [
                        material_payload(
                            "ev-02",
                            ["big-2-0"],
                            confidence=3,
                            material_format=FORMAT_B,
                        )
                    ]
                ),
            ]
        )
        issue = run_analytical_edition(
            make_enrichment(*events),
            config=AnalyticalConfig(
                input_budget_tokens=1024,
                source_text_chars=4000,
                min_source_text_chars=200,
            ),
            api_key="test-key",
            client=client,
        )
        self.assertEqual(len(issue.stats.failed_batches), 1)
        self.assertEqual(issue.stats.materials_kept, 1)
        self.assertEqual(issue.status, ISSUE_REDUCED)

    def test_invalid_confidence_type_is_rejected(self) -> None:
        payload = material_payload("ev-01", ["src-01-0"])
        payload["confidence"] = "высокая"
        issue, _ = run_one(make_enrichment(simple_evidence(1)), [payload])
        self.assertEqual(
            issue.stats.materials_excluded.get("invalid_confidence"), 1
        )

    def test_invalid_readiness_is_rejected(self) -> None:
        payload = material_payload("ev-01", ["src-01-0"])
        payload["readiness"] = 3
        issue, _ = run_one(make_enrichment(simple_evidence(1)), [payload])
        self.assertEqual(
            issue.stats.materials_excluded.get("invalid_readiness"), 1
        )

    def test_missing_materials_key_raises(self) -> None:
        client = FakeClient([_json.dumps({"day_picture": "x"})])
        with self.assertRaises(AnalyticalEditionError):
            run_analytical_edition(
                make_enrichment(simple_evidence(1)),
                api_key="test-key",
                client=client,
            )


# ----------------------------------------------------------------------
# Структура результата
# ----------------------------------------------------------------------


class ResultStructureTest(unittest.TestCase):
    """Структурированный результат содержит обязательные поля."""

    def test_material_dict_has_required_fields(self) -> None:
        issue, _ = run_one(
            make_enrichment(simple_evidence(1)),
            [
                material_payload(
                    "ev-01",
                    ["src-01-0", "src-01-1"],
                    analysis=["Вывод NewsDigest"],
                    figures=["5 процентов за год"],
                    personal="Влияет на стоимость энергии",
                    checkpoints=["Отчёт за квартал"],
                )
            ],
        )
        data = issue.materials[0].as_dict()
        required = {
            "event_id",
            "title",
            "info_type",
            "format",
            "facts",
            "statements",
            "analysis",
            "context",
            "figures",
            "consequences",
            "personal_relevance",
            "checkpoints",
            "uncertainty",
            "confidence",
            "readiness",
            "significance",
            "source_ids",
        }
        self.assertTrue(required <= set(data))
        self.assertEqual(
            set(data["confidence"]), {"level", "label", "rationale"}
        )
        self.assertEqual(
            set(data["readiness"]), {"state", "label", "rationale"}
        )

    def test_issue_dict_contains_composition(self) -> None:
        issue, _ = run_one(
            make_enrichment(simple_evidence(1)),
            [material_payload("ev-01", ["src-01-0", "src-01-1"])],
            day_picture="Картина дня",
        )
        data = issue.as_dict()
        self.assertEqual(
            set(data),
            {
                "status",
                "status_label",
                "day_picture",
                "lead_event_id",
                "main_event_ids",
                "additional_event_ids",
                "checkpoints",
                "coverage_limits",
                "stats",
                "notes",
                "lead",
                "main",
                "additional",
            },
        )
        compact = issue.as_dict(include_materials=False)
        self.assertNotIn("main", compact)
        self.assertEqual(compact["main_event_ids"], ["ev-01"])


# ----------------------------------------------------------------------
# Адаптер к механизму публикации
# ----------------------------------------------------------------------


def make_publication(publication_id: str) -> Publication:
    """Публикация отбора для адаптера публикации."""
    return Publication(
        publication_id=publication_id,
        source_id=f"source-{publication_id}",
        source_name="Проверенное издание",
        feed_url="https://feed.example/rss",
        independence_group=None,
        dedupe_group=None,
        topics=["tech"],
        tier=2,
        reliability="high",
        title=f"Публикация {publication_id}",
        link=f"https://example.com/{publication_id}",
        normalized_link=f"https://example.com/{publication_id}",
        summary="Описание публикации",
        published="2026-12-06T10:00:00Z",
        collected_at="2026-12-06T11:00:00Z",
        origin=ORIGIN_RSS,
        description_source="feed",
        source_domain="example.com",
    )


class PublicationAdapterTest(unittest.TestCase):
    """Совместимость с существующим рендерером выпуска."""

    def _selection(self, publication_ids: list[str]) -> SelectionResult:
        publications = {
            publication_id: make_publication(publication_id)
            for publication_id in publication_ids
        }
        return SelectionResult(
            events=[],
            publications=publications,
            stats=SelectionStats(),
            config=SelectionConfig(),
        )

    def test_legacy_events_and_markdown(self) -> None:
        event = make_evidence(
            make_event(1, publication_ids=("pub-01",)),
            (make_source("pub-01"),),
        )
        issue, _ = run_one(
            make_enrichment(event),
            [
                material_payload(
                    "ev-01",
                    ["pub-01"],
                    title="Заголовок для рендерера",
                    confidence=3,
                    material_format=FORMAT_B,
                )
            ],
        )
        selection = self._selection(["pub-01"])
        events = to_legacy_events(issue, selection)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["publication_ids"], ["pub-01"])
        self.assertEqual(
            set(events[0]),
            {
                "title",
                "fact",
                "context",
                "significance",
                "confidence",
                "topic",
                "publication_ids",
            },
        )
        markdown = render_issue_markdown(issue, selection, "2026-12-06")
        self.assertIn("# NewsDigest — 2026-12-06", markdown)
        self.assertIn("Заголовок для рендерера", markdown)
        self.assertIn("https://example.com/pub-01", markdown)

    def test_payload_contains_composition(self) -> None:
        event = make_evidence(
            make_event(1, significance=80.0, publication_ids=("pub-01",)),
            (make_source("pub-01"), make_source("pub-02")),
        )
        issue, _ = run_one(
            make_enrichment(event),
            [
                material_payload(
                    "ev-01", ["pub-01", "pub-02"], title="Ведущее событие"
                )
            ],
            day_picture="Картина дня",
        )
        payload = build_publication_payload(
            issue,
            self._selection(["pub-01", "pub-02"]),
            issue_date="2026-12-06",
        )
        self.assertEqual(payload["issue_date"], "2026-12-06")
        self.assertEqual(payload["lead_event_id"], "ev-01")
        self.assertEqual(payload["main_event_ids"], ["ev-01"])
        self.assertEqual(payload["day_picture"], "Картина дня")
        self.assertTrue(payload["checkpoints"] == [])
        self.assertIn("coverage_limits", payload)
        self.assertEqual(len(payload["events"]), 1)
        self.assertEqual(payload["materials_not_rendered"], [])

    def test_material_without_facts_is_not_rendered(self) -> None:
        event = make_evidence(
            make_event(1, publication_ids=("pub-01",)),
            (make_source("pub-01"),),
        )
        issue, _ = run_one(
            make_enrichment(event),
            [
                material_payload(
                    "ev-01",
                    ["pub-01"],
                    info_type="forecast",
                    facts=[],
                    statements=[
                        {
                            "text": "Ожидается рост рынка",
                            "kind": "forecast",
                            "source_ids": ["pub-01"],
                        }
                    ],
                    confidence=3,
                    material_format=FORMAT_B,
                )
            ],
        )
        selection = self._selection(["pub-01"])
        self.assertEqual(to_legacy_events(issue, selection), [])
        payload = build_publication_payload(issue, selection)
        self.assertEqual(payload["materials_not_rendered"], ["ev-01"])

    def test_material_without_known_publication_is_skipped(self) -> None:
        event = make_evidence(
            make_event(1, publication_ids=()),
            (make_source("search-1"),),
        )
        issue, _ = run_one(
            make_enrichment(event),
            [material_payload("ev-01", ["search-1"])],
        )
        self.assertEqual(to_legacy_events(issue, self._selection([])), [])


# ----------------------------------------------------------------------
# Пакет 3.4.2: прямой рендер, композиция, модальность, S и происхождение
# ----------------------------------------------------------------------


class DirectRenderTest(unittest.TestCase):
    """Прямой Markdown-рендер не зависит от пула публикаций."""

    def test_all_admitted_materials_and_sources_are_rendered(self) -> None:
        evidence = make_enrichment(
            simple_evidence(1, significance=80.0),
            simple_evidence(2, significance=60.0),
        )
        issue, _ = run_one(
            evidence,
            [
                material_payload(
                    "ev-01",
                    ["src-01-0", "src-01-1"],
                    title="Материал с фактами и источниками",
                    statements=[
                        {
                            "text": "Ожидается повышение ставки",
                            "kind": "forecast",
                            "source_ids": ["src-01-0"],
                        }
                    ],
                    checkpoints=["Решение регулятора"],
                ),
                material_payload(
                    "ev-02",
                    ["src-02-0"],
                    title="Материал только с прогнозом",
                    info_type="forecast",
                    facts=[],
                    statements=[
                        {
                            "text": "Ожидается рост рынка",
                            "kind": "forecast",
                            "source_ids": ["src-02-0"],
                        }
                    ],
                    confidence=3,
                    material_format=FORMAT_B,
                ),
            ],
        )
        markdown = render_issue_markdown(issue, evidence, "2026-12-06")

        self.assertIn("<!-- event: ev-01 -->", markdown)
        self.assertIn("<!-- event: ev-02 -->", markdown)
        self.assertIn("Материал с фактами и источниками", markdown)
        self.assertIn("Материал только с прогнозом", markdown)
        self.assertIn("https://src-01-0.example/src-01-0", markdown)
        self.assertIn("**Прогноз.**", markdown)
        self.assertIn("**Контрольные точки.**", markdown)
        self.assertIn("layout: digest", markdown)
        self.assertIn("lead:", markdown)
        self.assertEqual(validate_issue_rendering(issue, markdown), [])
        self.assertEqual(build_source_registry(evidence)["src-01-0"].domain,
                         "src-01-0.example")

    def test_registry_resolves_search_only_source(self) -> None:
        event = make_evidence(
            make_event(1, significance=70.0, publication_ids=()),
            (make_source("search-source", domain="agency.example"),),
        )
        issue, _ = run_one(
            make_enrichment(event),
            [
                material_payload(
                    "ev-01",
                    ["search-source"],
                    confidence=3,
                    material_format=FORMAT_B,
                )
            ],
        )
        markdown = render_issue_markdown(issue, make_enrichment(event), "2026-12-06")
        self.assertIn("https://agency.example/search-source", markdown)
        self.assertNotIn("источник не найден", markdown)


class CompositionConsistencyTest(unittest.TestCase):
    """Расхождение lead/main/additional снимает статус ready."""

    def test_lead_outside_main_downgrades_issue(self) -> None:
        evidence = make_enrichment(
            simple_evidence(1, significance=80.0),
            simple_evidence(2, significance=60.0),
        )
        issue, _ = run_one(
            evidence,
            [
                material_payload(
                    "ev-01",
                    ["src-01-0", "src-01-1"],
                    title="Первое событие выпуска",
                ),
                material_payload(
                    "ev-02",
                    ["src-02-0", "src-02-1"],
                    title="Второе событие выпуска",
                ),
            ],
        )
        self.assertIsNotNone(issue.lead)
        issue.lead = issue.main[-1]
        markdown = render_issue_markdown(issue, evidence, "2026-12-06")

        self.assertEqual(issue.status, ISSUE_NOT_READY)
        self.assertTrue(validate_issue_rendering(issue, markdown))
        self.assertIn("Ведущее событие", markdown)

    def test_rendered_marker_count_matches_composition(self) -> None:
        evidence = make_enrichment(simple_evidence(1, significance=80.0))
        issue, _ = run_one(
            evidence,
            [material_payload("ev-01", ["src-01-0", "src-01-1"])],
        )
        markdown = render_issue_markdown(issue, evidence, "2026-12-06")
        self.assertEqual(
            markdown.count("<!-- event: ev-01 -->"), 1
        )


class DayPictureAdmissionTest(unittest.TestCase):
    """Картина дня и контрольные точки — только из допущенных материалов."""

    def test_day_picture_with_rejected_material_is_dropped(self) -> None:
        evidence = make_enrichment(
            simple_evidence(1, significance=80.0),
            simple_evidence(2, significance=70.0),
        )
        issue, _ = run_one(
            evidence,
            [
                material_payload("ev-01", ["src-01-0", "src-01-1"]),
                material_payload(
                    "ev-02",
                    ["src-02-0", "src-02-1"],
                    title="Отклонённый материал",
                    readiness=0,
                    checkpoints=["Отклонённая контрольная точка"],
                ),
            ],
            day_picture="Синтез включает отклонённое событие",
        )
        self.assertIsNone(issue.day_picture)
        self.assertFalse(issue.stats.day_picture_used)
        self.assertNotIn(
            "Отклонённая контрольная точка", issue.checkpoints
        )
        self.assertTrue(
            any(
                "не прошедшие редакционный допуск" in text
                for text in issue.coverage_limits
            )
        )


class ModalityTest(unittest.TestCase):
    """Прогноз остаётся прогнозом в заголовке и разметке."""

    def test_forecast_title_is_not_a_completed_decision(self) -> None:
        evidence = make_enrichment(simple_evidence(1, significance=80.0))
        issue, _ = run_one(
            evidence,
            [
                material_payload(
                    "ev-01",
                    ["src-01-0", "src-01-1"],
                    title="ФРС и Банк Канады открывают серию повышений ставок",
                    info_type="forecast",
                    confidence=3,
                    material_format=FORMAT_B,
                )
            ],
        )
        material = issue.materials[0]
        self.assertTrue(material.title.startswith("Ожидается"))
        self.assertIn("откроют", material.title)
        self.assertTrue(
            any("прогноз" in warning.lower() for warning in material.warnings)
        )
        markdown = render_issue_markdown(
            issue, evidence, "2026-12-06"
        )
        self.assertIn("Ожидается, что ФРС и Банк Канады откроют", markdown)

    def test_forecast_without_facts_is_rendered_with_label(self) -> None:
        evidence = make_enrichment(simple_evidence(1, significance=70.0))
        issue, _ = run_one(
            evidence,
            [
                material_payload(
                    "ev-01",
                    ["src-01-0"],
                    title="ФРС повышает ставку",
                    info_type="forecast",
                    facts=[],
                    statements=[
                        {
                            "text": "Ожидается повышение на 0,25 п. п.",
                            "kind": "forecast",
                            "source_ids": ["src-01-0"],
                        }
                    ],
                    confidence=3,
                    material_format=FORMAT_B,
                )
            ],
        )
        markdown = render_issue_markdown(issue, evidence, "2026-12-06")
        self.assertIn("<!-- event: ev-01 -->", markdown)
        self.assertIn("**Прогноз.**", markdown)
        self.assertIn("Ожидается, что ФРС повысит ставку", markdown)


class IndependenceAdmissionTest(unittest.TestCase):
    """Копии и языковые версии не дают C-3; первоисточник достаточен."""

    def _copies(self) -> tuple[EvidenceSource, EvidenceSource]:
        kwargs = {
            "text": DEFAULT_TEXT,
            "title": "Chevron announces 2027 capex budget",
            "description": (
                "Chevron announces 2027 capex budget of $18.5-19.5 billion."
            ),
        }
        return (
            make_source("copy-a", domain="mirror-a.example", **kwargs),
            make_source("copy-b", domain="mirror-b.example", **kwargs),
        )

    def test_copies_do_not_give_c3_or_format_a(self) -> None:
        sources = self._copies()
        event = make_evidence(
            make_event(1, significance=80.0, publication_ids=()),
            sources,
        )
        issue, _ = run_one(
            make_enrichment(event),
            [material_payload("ev-01", ["copy-a", "copy-b"])],
        )
        material = issue.materials[0]
        self.assertEqual(material.c, "C-2")
        self.assertEqual(material.format, FORMAT_B)
        self.assertTrue(
            any("копии" in warning.lower() for warning in material.warnings)
        )

    def test_primary_source_confirms_its_own_statement(self) -> None:
        source = make_source(
            "primary",
            domain="regulator.example",
            title="Regulator decision",
            text=DEFAULT_TEXT,
            authority=4,
            tier=1,
        )
        event = make_evidence(
            make_event(1, significance=80.0, publication_ids=()),
            (source,),
        )
        issue, _ = run_one(
            make_enrichment(event),
            [
                material_payload(
                    "ev-01",
                    ["primary"],
                    confidence=4,
                    material_format=FORMAT_A,
                )
            ],
        )
        material = issue.materials[0]
        self.assertEqual(material.c, "C-4")
        self.assertEqual(material.format, FORMAT_A)

    def test_different_materials_keep_c3(self) -> None:
        sources = (
            make_source(
                "a",
                domain="first.example",
                title="Regulator raises key rate",
                text="Регулятор повысил ставку. " * 20,
            ),
            make_source(
                "b",
                domain="second.example",
                title="Analysts assess rate decision",
                text="Аналитики оценили решение. " * 20,
            ),
        )
        event = make_evidence(
            make_event(1, significance=80.0, publication_ids=()),
            sources,
        )
        issue, _ = run_one(
            make_enrichment(event),
            [material_payload("ev-01", ["a", "b"])],
        )
        self.assertEqual(issue.materials[0].c, "C-3")
        self.assertEqual(issue.materials[0].format, FORMAT_A)

    def test_c4_without_primary_is_capped(self) -> None:
        sources = (
            make_source(
                "a",
                domain="first.example",
                authority=2,
                text="Первый независимый материал о решении. " * 20,
            ),
            make_source(
                "b",
                domain="second.example",
                authority=2,
                text="Второй независимый материал о решении. " * 20,
            ),
        )
        event = make_evidence(
            make_event(1, significance=80.0, publication_ids=()),
            sources,
        )
        issue, _ = run_one(
            make_enrichment(event),
            [
                material_payload(
                    "ev-01",
                    ["a", "b"],
                    confidence=4,
                )
            ],
        )
        self.assertEqual(issue.materials[0].c, "C-3")


class SignificanceRecalculationTest(unittest.TestCase):
    """Финальная S считается кодом по пересчитанным факторам."""

    def test_factors_from_evidence_recompute_significance(self) -> None:
        evidence = make_enrichment(
            simple_evidence(1, significance=92.0)
        )
        issue, _ = run_one(
            evidence,
            [
                material_payload(
                    "ev-01",
                    ["src-01-0", "src-01-1"],
                    factors={
                        "scale": 3,
                        "relevance": 3,
                        "economics": 3,
                        "novelty": 3,
                        "long_term": 3,
                    },
                )
            ],
        )
        material = issue.materials[0]
        expected = significance_from_factors(SFactors(3, 3, 3, 3, 3))
        self.assertEqual(material.significance, expected)
        self.assertEqual(material.significance_basis, "recalculated")
        self.assertEqual(issue.stats.significance_recalculated, 1)
        self.assertTrue(
            any("пересчитана" in warning for warning in material.warnings)
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
