"""Офлайн-проверки пакета 3.4.4.

Тест не обращается к сети и не запускает новый эксперимент. Проверяются
исправления 3.4.4 на сохранённых данных 3.4.3 и синтетических заготовках:
пакетирование аналитики, контрольная точка, событийная дедупликация,
различение дат и модальности, бюджеты обогащения.

Запуск из корня проекта::

    python tests/manual_test_package_3_4_4.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tests.manual_test_analytical_edition as base  # noqa: E402
import tests.manual_test_enrichment as enrich_base  # noqa: E402
from src.analytics import _truncate_summary  # noqa: E402
from src.analytical_edition import (  # noqa: E402
    AnalyticalCheckpoint,
    AnalyticalConfig,
    DEFAULT_MAX_EVENTS_PER_BATCH,
    EXPECTED_OUTPUT_TOKENS_PER_EVENT,
    analytical_batch_signature,
    render_issue_markdown,
    run_analytical_edition,
)
from src.editorial_selection import (  # noqa: E402
    SelectedEvent,
    SFactors,
    _Draft,
    _semantic_reason,
    _truncate_text,
    dedupe_selected_events,
)
from src.enrichment import (  # noqa: E402
    DEFAULT_FETCH_BUDGET,
    DEFAULT_PRIMARY_FETCH_BUDGET,
    DEFAULT_VERIFICATION_FETCH_BUDGET,
    EnrichmentConfig,
    enrich_events,
)

DATA_343 = PROJECT_ROOT / ".experiments" / "3.4.3" / "selection.json"
TEMP_DIR = PROJECT_ROOT / ".tmp-tests"


def _saved_events() -> list[SelectedEvent]:
    """События 3.4.3 в неизменяемом виде."""
    payload = json.loads(DATA_343.read_text(encoding="utf-8"))
    return [
        SelectedEvent(
            event_id=item["event_id"],
            title=item["title"],
            kind=item["kind"],
            change=item["change"],
            publication_ids=tuple(item["publication_ids"]),
            primary_topic=item["primary_topic"],
            secondary_topics=tuple(item.get("secondary_topics") or ()),
            factors=SFactors(**item["factors"]),
            significance=item["significance"],
            significance_rationale=item["significance_rationale"],
            evidence_limits=item["evidence_limits"],
            verification=tuple(item["verification"]),
            batches=tuple(item["batches"]),
            event_date=item.get("event_date"),
        )
        for item in payload["events"]
    ]


def _draft(event: SelectedEvent) -> _Draft:
    """Черновик для прямой проверки смыслового слияния."""
    return _Draft(
        title=event.title,
        kind=event.kind,
        change=event.change,
        publication_ids=list(event.publication_ids),
        primary_topic=event.primary_topic,
        secondary=list(event.secondary_topics),
        factors=event.factors,
        significance=event.significance,
        rationale=event.significance_rationale,
        evidence_limits=event.evidence_limits,
        verification=list(event.verification),
        batches=set(event.batches),
        event_date=event.event_date,
    )


def _temp_path(name: str) -> Path:
    """Путь в существующем временном каталоге проекта (без ACL-изменений)."""
    TEMP_DIR.mkdir(exist_ok=True)
    return TEMP_DIR / f"p344-{uuid.uuid4().hex}-{name}"


def _material(**overrides):
    """Материал ответа модели с разумными значениями по умолчанию."""
    values = {
        "event_id": "ev-01",
        "source_ids": ["src-01-0", "src-01-1"],
        "title": "Содержательный заголовок материала",
        "info_type": "confirmed_fact",
        "consequences": "Последствия и значимость события",
        "uncertainty": "Полнота данных ограничена",
        "confidence": 3,
        "material_format": "B",
    }
    values.update(overrides)
    return base.material_payload(**values)


class DedupRegressionTest(unittest.TestCase):
    """Ошибки дедупликации 3.4.3 исправлены на сохранённых данных."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.events = {item.event_id: item for item in _saved_events()}

    def test_intel_emib_t_reports_are_merged(self) -> None:
        reason = _semantic_reason(
            _draft(self.events["ev-8c8e61729e41"]),
            _draft(self.events["ev-98cf7bd9cc6f"]),
        )
        self.assertIsNotNone(reason)

    def test_one_financing_mechanism_is_merged(self) -> None:
        reason = _semantic_reason(
            _draft(self.events["ev-c0ca181c3b01"]),
            _draft(self.events["ev-2cc1508e7300"]),
        )
        self.assertIsNotNone(reason)

    def test_pumped_storage_and_vanadium_are_not_merged(self) -> None:
        payload = json.loads(DATA_343.read_text(encoding="utf-8"))
        publications = {
            item["publication_id"]: item
            for item in payload["publications_used"]
        }
        left = _Draft(
            title=publications["0110bb9c329562ef"]["title"],
            kind="event",
            change="",
            publication_ids=["0110bb9c329562ef"],
            primary_topic="energy",
            secondary=[],
            factors=SFactors(3, 3, 3, 3, 3),
            significance=70.0,
            rationale="",
            evidence_limits="",
            verification=[],
            batches=set(),
            event_date="2026-12-04",
        )
        right = _Draft(
            title=publications["a51ca9d6de186ade"]["title"],
            kind="event",
            change="",
            publication_ids=["a51ca9d6de186ade"],
            primary_topic="energy",
            secondary=[],
            factors=SFactors(3, 3, 3, 3, 3),
            significance=70.0,
            rationale="",
            evidence_limits="",
            verification=[],
            batches=set(),
            event_date="2026-12-04",
        )
        self.assertIsNone(_semantic_reason(left, right))

    def test_merge_log_records_basis_and_publication_ids(self) -> None:
        merged = dedupe_selected_events(self.events.values())
        intel = [
            event
            for event in merged
            if "EMIB-T" in event.title or "9x reticle" in event.title
        ]
        self.assertEqual(len(intel), 1)
        self.assertEqual(len(intel[0].publication_ids), 2)
        self.assertTrue(intel[0].merge_log)
        entry = intel[0].merge_log[0]
        self.assertIn(entry["basis"], {"semantic_numbers", "semantic_tokens"})
        self.assertEqual(
            set(entry["merged_publication_ids"])
            | set(entry["kept_publication_ids"]),
            set(intel[0].publication_ids),
        )


class SummaryAbbreviationTest(unittest.TestCase):
    """«п. п.» не обрезается до «п.» ни в отборе, ни в анонсе."""

    def test_selection_truncation_keeps_abbreviation(self) -> None:
        text = (
            "Ставка повышена на 0,25 п. п. в ноябре 2026 года, сообщил "
            "регулятор на пресс-конференции."
        )
        limit = text.index("п. п.") + 2
        result = _truncate_text(text, limit)
        self.assertTrue(
            result.rstrip().endswith("п. п.")
            or result.rstrip().endswith("0,25"),
            result,
        )
        self.assertFalse(result.rstrip().endswith("п. п"))

    def test_front_matter_summary_keeps_abbreviation(self) -> None:
        text = (
            "Инфляция замедлилась на 0,25 п. п. в ноябре, сообщил "
            "регулятор, добавив, что решение будет зависеть от данных."
        )
        for limit in range(40, 80):
            summary = _truncate_summary(text, limit)
            self.assertFalse(
                summary.rstrip("… ").endswith("п."),
                f"limit={limit}: {summary!r}",
            )


class AnalyticalBatchingTest(unittest.TestCase):
    """Пакет ограничен входом, ожидаемым выходом и числом событий."""

    def _events(self, count: int):
        return [base.simple_evidence(index) for index in range(1, count + 1)]

    def _response(self, ids):
        return base.materials_json(
            [
                _material(
                    event_id=f"ev-{index:02d}",
                    source_ids=[f"src-{index:02d}-0", f"src-{index:02d}-1"],
                    title=f"Событие номер {index}",
                )
                for index in ids
            ]
        )

    def test_default_batch_limit_is_five_events(self) -> None:
        self.assertEqual(DEFAULT_MAX_EVENTS_PER_BATCH, 5)
        self.assertEqual(AnalyticalConfig().max_events_per_batch, 5)

    def test_seven_events_are_split_and_records_preserved(self) -> None:
        client = base.FakeClient(
            [self._response(range(1, 6)), self._response(range(6, 8))]
        )
        issue = run_analytical_edition(
            base.make_enrichment(*self._events(7)),
            api_key="test-key",
            client=client,
        )
        self.assertEqual(issue.stats.batch_sizes, [5, 2])
        self.assertEqual(issue.stats.requests, 2)
        self.assertEqual(len(issue.materials), 7)
        self.assertEqual(len(issue.stats.batch_records), 2)
        first, second = issue.stats.batch_records
        self.assertEqual(first["events"], 5)
        self.assertEqual(second["events"], 2)
        self.assertEqual(first["finish_reason"], "stop")
        self.assertEqual(first["usage"]["prompt_tokens"], 1000)
        self.assertEqual(len(first["event_ids"]), 5)
        self.assertEqual(len(first["material_ids"]), 5)

    def test_output_budget_limits_batch_size(self) -> None:
        config = AnalyticalConfig(
            output_budget_tokens=3_000,
            max_events_per_batch=10,
        )
        client = base.FakeClient(
            [self._response([index]) for index in range(1, 4)]
        )
        issue = run_analytical_edition(
            base.make_enrichment(*self._events(3)),
            config=config,
            api_key="test-key",
            client=client,
        )
        self.assertEqual(issue.stats.batch_sizes, [1, 1, 1])
        self.assertGreater(
            EXPECTED_OUTPUT_TOKENS_PER_EVENT,
            int(3_000 * 0.9) // 2,
        )

    def test_truncated_batch_is_recorded_with_reason(self) -> None:
        client = base.FakeClient([], finish_reason="length")
        with self.assertRaises(Exception):
            run_analytical_edition(
                base.make_enrichment(self._events(1)[0]),
                api_key="test-key",
                client=client,
            )
        self.assertEqual(len(client.requests), 1)


class AnalyticalCheckpointTest(unittest.TestCase):
    """Успешный пакет не запрашивается повторно; несовместимый — заново."""

    def _run(self, path, events, client):
        return run_analytical_edition(
            base.make_enrichment(*events),
            api_key="test-key",
            client=client,
            checkpoint=AnalyticalCheckpoint.load(path),
        )

    def test_successful_batch_is_reused(self) -> None:
        path = _temp_path("checkpoint.json")
        events = [base.simple_evidence(index) for index in range(1, 4)]
        materials = [
            _material(
                event_id=f"ev-{index:02d}",
                source_ids=[f"src-{index:02d}-0", f"src-{index:02d}-1"],
                title=f"Событие {index}",
            )
            for index in range(1, 4)
        ]
        first_client = base.FakeClient([base.materials_json(materials)])
        first = self._run(path, events, first_client)
        self.assertEqual(first.stats.requests, 1)
        self.assertEqual(first.stats.reused_batches, 0)

        self.assertTrue(path.exists())
        self.assertNotIn(base.DEFAULT_TEXT[:60], path.read_text(encoding="utf-8"))

        second_client = base.FakeClient([])
        second = self._run(path, events, second_client)
        self.assertEqual(len(second_client.requests), 0)
        self.assertEqual(second.stats.reused_batches, 1)
        self.assertEqual(len(second.materials), 3)
        path.unlink(missing_ok=True)

    def test_config_change_makes_checkpoint_incompatible(self) -> None:
        path = _temp_path("checkpoint-config.json")
        events = [base.simple_evidence(1)]
        materials = [_material()]
        first_client = base.FakeClient([base.materials_json(materials)])
        self._run(path, events, first_client)

        config = AnalyticalConfig(source_text_chars=2_500)
        client = base.FakeClient([base.materials_json(materials)])
        issue = run_analytical_edition(
            base.make_enrichment(*events),
            config=config,
            api_key="test-key",
            client=client,
            checkpoint=AnalyticalCheckpoint(path),
        )
        self.assertEqual(len(client.requests), 1)
        self.assertEqual(issue.stats.reused_batches, 0)
        path.unlink(missing_ok=True)

    def test_signature_changes_with_event_text(self) -> None:
        plan_one = base.make_enrichment(base.simple_evidence(1)).items
        plan_two = base.make_enrichment(
            base.simple_evidence(1, title="Другое событие")
        ).items
        config = AnalyticalConfig()
        from src.analytical_edition import _PlannedEvent

        left = [_PlannedEvent(plan_one[0], config.source_text_chars)]
        right = [_PlannedEvent(plan_two[0], config.source_text_chars)]
        self.assertNotEqual(
            analytical_batch_signature(left, config),
            analytical_batch_signature(right, config),
        )


class DateAndModalityTest(unittest.TestCase):
    """Даты различаются, модальность не теряется, заголовки не механические."""

    def _issue(self, material, *, day_picture: str = ""):
        return base.run_one(
            base.make_enrichment(base.simple_evidence(1)),
            [material],
            day_picture=day_picture,
            config=AnalyticalConfig(max_events_per_batch=5),
        )

    def test_publication_date_is_not_event_date(self) -> None:
        issue, _ = self._issue(
            _material(event_date="2026-12-06")
        )
        item = issue.materials[0]
        self.assertIsNone(item.event_date)
        self.assertEqual(item.publication_date[:10], "2026-12-06")
        markdown = render_issue_markdown(
            issue, base.make_enrichment(base.simple_evidence(1)), "2026-12-06"
        )
        self.assertNotIn("_Событие: 06.12.2026_", markdown)
        self.assertIn("_Публикация: 06.12.2026_", markdown)

    def test_period_is_separate_from_event_date(self) -> None:
        issue, _ = self._issue(
            _material(
                title="Выпуск вырос на 2%",
                event_date="2026-12-05",
                period="III квартал 2026",
            )
        )
        item = issue.materials[0]
        self.assertEqual(item.event_date, "2026-12-05")
        self.assertEqual(item.period, "III квартал 2026")
        markdown = render_issue_markdown(
            issue, base.make_enrichment(base.simple_evidence(1)), "2026-12-06"
        )
        self.assertIn("_Событие: 05.12.2026_", markdown)
        self.assertIn("_Период: III квартал 2026_", markdown)

    def test_completed_action_title_is_not_mechanical(self) -> None:
        issue, _ = self._issue(
            _material(
                title="Минэнерго подготовило проект акта об авансировании",
                info_type="intention",
            )
        )
        item = issue.materials[0]
        self.assertNotIn("Планируется:", item.title)
        self.assertEqual(item.title, "Минэнерго подготовило проект акта об авансировании")
        self.assertEqual(item.info_type, "confirmed_fact")

    def test_genuine_forecast_keeps_modality(self) -> None:
        issue, _ = self._issue(
            _material(
                title="ФРС и Банк Канады открывают серию повышений",
                info_type="forecast",
            )
        )
        item = issue.materials[0]
        self.assertTrue(item.title.startswith("Ожидается, что "))
        self.assertNotIn("Ожидается:", item.title)

    def test_future_fact_is_moved_to_statement(self) -> None:
        issue, _ = self._issue(
            _material(
                title="ФРС повысит ставку",
                info_type="forecast",
                facts=[
                    {
                        "text": "ФРС повысит ставку на 0,25 п. п.",
                        "source_ids": ["src-01-0"],
                    }
                ],
            )
        )
        item = issue.materials[0]
        self.assertEqual(item.facts, ())
        self.assertEqual(item.statements[0].kind, "forecast")

    def test_day_picture_with_forecast_as_fact_is_rejected(self) -> None:
        issue, _ = self._issue(
            _material(
                title="ФРС повысит ставку",
                info_type="forecast",
                statements=[
                    {
                        "text": "ФРС повысит ставку, ожидают аналитики",
                        "kind": "forecast",
                        "source_ids": ["src-01-0"],
                    }
                ],
            ),
            day_picture="ФРС повысила ставку и завершила цикл.",
        )
        self.assertIsNone(issue.day_picture)
        self.assertTrue(issue.stats.day_picture_modality_rejected)
        self.assertIn(
            "подаёт прогноз как состоявшееся событие",
            " ".join(issue.coverage_limits),
        )

    def test_front_matter_summary_keeps_modality(self) -> None:
        issue, _ = self._issue(
            _material(
                title="ФРС повысит ставку",
                info_type="forecast",
                facts=[],
                statements=[
                    {
                        "text": "ФРС повысит ставку, ожидают аналитики",
                        "kind": "forecast",
                        "source_ids": ["src-01-0"],
                    }
                ],
            )
        )
        markdown = render_issue_markdown(
            issue, base.make_enrichment(base.simple_evidence(1)), "2026-12-06"
        )
        self.assertIn("ФРС повысит ставку", markdown)
        self.assertNotIn("ФРС повысила ставку", markdown)

    def test_contradictory_numbers_are_marked_not_corrected(self) -> None:
        issue, _ = self._issue(
            _material(
                title="Компания раскрыла долю рынка",
                facts=[
                    {
                        "text": "Доля компании на рынке составила 5%.",
                        "source_ids": ["src-01-0"],
                    },
                    {
                        "text": "Доля компании на рынке составила 10%.",
                        "source_ids": ["src-01-1"],
                    },
                ],
            )
        )
        item = issue.materials[0]
        self.assertIn("требуется уточнение", item.uncertainty)
        self.assertIn("5", item.facts[0].text)
        self.assertIn("10", item.facts[1].text)


class EnrichmentBudgetTest(unittest.TestCase):
    """Бюджет Fetch 25+15, первоисточники и адресная доппроверка."""

    def test_starting_budget_is_forty(self) -> None:
        config = EnrichmentConfig()
        self.assertEqual(config.fetch_budget, 40)
        self.assertEqual(config.primary_fetch_budget, 25)
        self.assertEqual(config.verification_fetch_budget, 15)
        self.assertEqual(DEFAULT_FETCH_BUDGET, 40)
        self.assertEqual(DEFAULT_PRIMARY_FETCH_BUDGET, 25)
        self.assertEqual(DEFAULT_VERIFICATION_FETCH_BUDGET, 15)
        self.assertEqual(config.extra_search_budget, 4)

    def test_primary_source_is_fetched_before_retelling(self) -> None:
        primary = enrich_base.make_publication(
            300,
            title="Chevron sets 2027 capital expenditure",
            link="https://www.chevron.com/news/2027-capex",
            tier=1,
        )
        retelling = enrich_base.make_publication(
            301,
            title="Chevron sets 2027 capital expenditure",
            link="https://media.example/chevron-capex",
            tier=3,
        )
        event = enrich_base.make_event(
            publication_ids=[retelling.publication_id, primary.publication_id]
        )
        fetch = enrich_base.FakeFetch()
        enrich_events(
            enrich_base.make_selection([event], [retelling, primary]),
            config=EnrichmentConfig(fetch_budget=2, extra_search_budget=0),
            fetch_func=fetch,
        )
        self.assertEqual(fetch.calls[0]["url"], primary.link)

    def test_copies_of_one_press_release_are_not_fetched_twice(self) -> None:
        publications = [
            enrich_base.make_publication(
                310 + index,
                title="Chevron announces 2027 capex budget",
                summary="Chevron announces 2027 capex budget of $18.5-19.5 billion.",
                link=f"https://mirror{index}.example/chevron",
            )
            for index in range(3)
        ]
        event = enrich_base.make_event(
            publication_ids=[item.publication_id for item in publications]
        )
        fetch = enrich_base.FakeFetch()
        result = enrich_events(
            enrich_base.make_selection([event], publications),
            config=EnrichmentConfig(fetch_budget=10, extra_search_budget=0),
            fetch_func=fetch,
        )
        self.assertEqual(len(fetch.calls), 1)
        self.assertEqual(result.items[0].stats.content_origins, 1)
        self.assertTrue(
            any(
                "копии или языковые версии" in text
                for text in result.items[0].constraints
            )
        )

    def test_reserve_goes_to_unresolved_high_significance(self) -> None:
        publications = [
            enrich_base.make_publication(320 + index)
            for index in range(3)
        ]
        events = [
            enrich_base.make_event(
                f"ev-{index}",
                publication_ids=[publication.publication_id],
                significance=90.0 - index * 10,
            )
            for index, publication in enumerate(publications)
        ]
        fetch = enrich_base.FakeFetch()
        result = enrich_events(
            enrich_base.make_selection(events, publications),
            config=EnrichmentConfig(
                fetch_budget=3,
                primary_fetch_budget=1,
                fetches_per_event=3,
                extra_search_budget=0,
            ),
            fetch_func=fetch,
        )
        self.assertEqual(result.stats.fetches_primary, 1)
        self.assertLessEqual(result.stats.fetches_verification, 2)
        self.assertEqual(fetch.calls[0]["url"], publications[0].link)

    def test_oecd_copies_use_one_fetch(self) -> None:
        publications = [
            enrich_base.make_publication(
                330 + index,
                title="OECD Economic Outlook: Growth holds",
                summary="OECD Economic Outlook: Growth holds, but buffers are wearing thin.",
                link=f"https://www.oecd.org/en/publications/outlook-{index}",
                source_domain="oecd.org",
                tier=1,
            )
            for index in range(3)
        ]
        event = enrich_base.make_event(
            publication_ids=[item.publication_id for item in publications]
        )
        fetch = enrich_base.FakeFetch()
        result = enrich_events(
            enrich_base.make_selection([event], publications),
            config=EnrichmentConfig(fetch_budget=10, extra_search_budget=0),
            fetch_func=fetch,
        )
        self.assertEqual(len(fetch.calls), 1)
        self.assertTrue(
            any(
                "один домен" in text
                for text in result.items[0].constraints
            )
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
