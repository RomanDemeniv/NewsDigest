"""Офлайн-проверки исправлений пакета 5.1: диагностика выпусков.

Проверяется то, что было найдено аудитом выпусков 07.12.2026 и 08.12.2026:

1. межвыпускная дедупликация по ID события, а не по «новым числам»;
2. свежесть ведущего события;
3. поимённая диагностика исключённых материалов;
4. ложные количественные противоречия;
5. непереведённые иероглифы в материале;
6. картина дня, упоминающая отклонённые события;
7. минимум по одному событию на направление при обрезке отбора;
8. сводка воронки в журнале прогона.

Сети и платных запросов нет: ответы модели подменяются заготовками.
Запуск из корня проекта::

    python tests/manual_test_package_5_1.py
"""

from __future__ import annotations

import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tests.manual_test_analytical_edition as ana  # noqa: E402
from src import daily as daily_module  # noqa: E402
from src import editorial  # noqa: E402
from src.analytical_edition import (  # noqa: E402
    FORMAT_A,
    MaterialFact,
    _contradictory_quantities,
    run_analytical_edition,
)
from src.editorial_selection import (  # noqa: E402
    SFactors,
    _Draft,
    _limit_with_topic_minimum,
)


def _history_with_event(
    event_id: str, date: str = "2026-12-07"
) -> editorial.IssueHistory:
    """История одного выпуска с маркером события."""
    return editorial.IssueHistory(
        events=[
            editorial.PublishedEvent(
                date=date,
                title="Поставки электромобилей BYD выросли",
                fact="BYD поставила 8,431 млн автомобилей",
                tokens=editorial.title_tokens(
                    "Поставки электромобилей BYD выросли"
                ),
                numbers=editorial._numbers(
                    "BYD поставила 8,431 млн автомобилей"
                ),
                event_id=event_id,
            )
        ],
        event_ids={event_id: date},
    )


class EventIdDedupTest(unittest.TestCase):
    """Повтор распознаётся по ID события, а не по пересчёту чисел."""

    def test_digest_marker_is_read(self) -> None:
        markdown = (
            "<!-- event: ev-abc123 -->\n"
            "### Заголовок события\n\n"
            "**Факт.** Подтверждённый факт события.\n"
        )
        events = editorial.parse_digest_events(markdown, "2026-12-07")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].event_id, "ev-abc123")

    def test_history_collects_event_ids(self) -> None:
        import shutil
        import uuid

        root = PROJECT_ROOT / ".tmp-tests" / f"history-{uuid.uuid4().hex}"
        self.addCleanup(shutil.rmtree, root, True)
        digest = root / "2026-12-07" / "digest.md"
        digest.parent.mkdir(parents=True)
        digest.write_text(
            "<!-- event: ev-abc123 -->\n### Событие\n\n**Факт.** Факт.\n",
            encoding="utf-8",
        )
        history = editorial.load_issue_history(root, "2026-12-08")
        self.assertEqual(history.event_ids, {"ev-abc123": "2026-12-07"})

    def test_same_event_id_is_repeat_even_with_new_numbers(self) -> None:
        reason = editorial.repeat_reason(
            title="Поставки электромобилей BYD выросли",
            fact="BYD поставила 6,338 млн автомобилей",
            links=["https://example.org/by/d"],
            event_id="ev-abc123",
            history=_history_with_event("ev-abc123"),
            extra_text=("В 2026 году продажи составили 9,999 млн.",),
        )
        self.assertIsNotNone(reason)
        self.assertIn("2026-12-07", reason or "")

    def test_new_event_id_with_new_numbers_is_development(self) -> None:
        reason = editorial.repeat_reason(
            title="Поставки электромобилей BYD выросли",
            fact="BYD поставила 6,338 млн автомобилей",
            links=["https://example.org/by/d"],
            event_id="ev-new",
            history=_history_with_event("ev-abc123"),
            extra_text=("В 2026 году продажи составили 9,999 млн.",),
        )
        self.assertIsNone(reason)


class LeadFreshnessTest(unittest.TestCase):
    """Ведующим не становится событие старше окна свежести."""

    def _issue(self, *, stale_date: str, fresh_date: str):
        evidence = ana.make_enrichment(
            ana.simple_evidence(0, significance=88.0, title="Старое событие чипов"),
            ana.simple_evidence(1, significance=84.0, title="Свежее событие чипов"),
        )
        materials = [
            ana.material_payload(
                "ev-00",
                ["src-00-0", "src-00-1"],
                title="Старое событие чипов",
                event_date=stale_date,
            ),
            ana.material_payload(
                "ev-01",
                ["src-01-0", "src-01-1"],
                title="Свежее событие чипов",
                event_date=fresh_date,
            ),
        ]
        issue, _client = ana.run_one(
            evidence,
            materials,
            config=ana.AnalyticalConfig(
                cutoff=datetime(2026, 12, 8, 3, 17, tzinfo=timezone.utc)
            ),
        )
        return issue

    def test_stale_leader_is_skipped(self) -> None:
        issue = self._issue(stale_date="2026-12-04", fresh_date="2026-12-07")
        self.assertIsNotNone(issue.lead)
        self.assertEqual(issue.lead.event_id, "ev-01")

    def test_fresh_leader_is_kept(self) -> None:
        issue = self._issue(stale_date="2026-12-07", fresh_date="2026-12-08")
        self.assertEqual(issue.lead.event_id, "ev-00")


class ExclusionDiagnosticsTest(unittest.TestCase):
    """Исключения материалов видны поимённо, с причиной."""

    def test_untranslated_material_is_excluded_with_details(self) -> None:
        evidence = ana.make_enrichment(ana.simple_evidence(0, significance=70.0))
        materials = [
            ana.material_payload(
                "ev-00",
                ["src-00-0", "src-00-1"],
                title="Начало初期 производства корпуса",
            )
        ]
        issue, _client = ana.run_one(evidence, materials)
        self.assertEqual(issue.stats.materials_kept, 0)
        self.assertIn("untranslated_text", issue.stats.materials_excluded)
        self.assertEqual(issue.stats.exclusion_details[0]["event_id"], "ev-00")
        self.assertEqual(
            issue.stats.exclusion_details[0]["reason"], "untranslated_text"
        )

    def test_critical_warning_records_marker(self) -> None:
        evidence = ana.make_enrichment(ana.simple_evidence(0, significance=70.0))
        materials = [
            ana.material_payload(
                "ev-00",
                ["src-00-0", "src-00-1"],
                title="Рынок чипов памяти растёт",
                statements=[
                    {
                        "text": "Рынок памяти вырастет вдвое.",
                        "kind": "statement",
                        "source_ids": ["src-00-0"],
                    }
                ],
            )
        ]
        issue, _client = ana.run_one(evidence, materials)
        self.assertEqual(issue.stats.critical_warnings_blocked, 1)
        detail = issue.stats.exclusion_details[0]
        self.assertEqual(detail["stage"], "admission")
        self.assertEqual(detail["reason"], "critical_editorial_warning")
        self.assertTrue(detail["critical"])
        self.assertIn("атрибуции", detail["critical"][0])


class QuantityConflictTest(unittest.TestCase):
    """Числа сравниваются только как один показатель одной базы."""

    @staticmethod
    def _fact(text: str) -> MaterialFact:
        return MaterialFact(text=text, source_ids=("src",))

    def test_several_values_of_one_unit_are_not_a_conflict(self) -> None:
        conflicts = _contradictory_quantities(
            (
                self._fact(
                    "BYD поставила 8,431 млн автомобилей и 2,093 млн "
                    "электромобилей"
                ),
            ),
            ("BYD поставила 6,338 млн автомобилей и 2,5 млн электромобилей",),
            (),
        )
        self.assertEqual(conflicts, [])

    def test_rounding_is_not_a_conflict(self) -> None:
        conflicts = _contradictory_quantities(
            (self._fact("Продажи BYD составили 1,073 млн машин"),),
            ("Продажи BYD составили 1,07 млн машин",),
            (),
        )
        self.assertEqual(conflicts, [])

    def test_real_discrepancy_is_reported(self) -> None:
        conflicts = _contradictory_quantities(
            (self._fact("Доля электромобилей составила 33,6% продаж"),),
            ("Доля электромобилей составила 37,7% продаж",),
            (),
        )
        self.assertEqual(conflicts, ["33,6 и 37,7 %"])

    def test_conflicts_are_capped(self) -> None:
        facts = tuple(
            self._fact(f"Доля электромобилей составила {value}% продаж")
            for value in (10, 20, 30, 40)
        )
        conflicts = _contradictory_quantities(facts, (), ())
        self.assertLessEqual(len(conflicts), 2)


class DayPictureTest(unittest.TestCase):
    """Картина дня не отменяется из-за соседнего отклонённого события."""

    def _evidence(self):
        return ana.make_enrichment(
            ana.simple_evidence(0, significance=78.0, title="Добыча нефти в Ираке"),
            ana.simple_evidence(1, significance=60.0, title="Рынок памяти растёт"),
        )

    def _materials(self):
        return [
            ana.material_payload(
                "ev-00",
                ["src-00-0", "src-00-1"],
                title="Добыча нефти в Ираке выросла",
                event_date="2026-12-07",
            ),
            # Заявление без атрибуции: материал не проходит допуск.
            ana.material_payload(
                "ev-01",
                ["src-01-0", "src-01-1"],
                title="Рынок памяти растёт",
                statements=[
                    {
                        "text": "Рынок памяти вырастет вдвое.",
                        "kind": "statement",
                        "source_ids": ["src-01-0"],
                    }
                ],
            ),
        ]

    def test_picture_about_admitted_event_is_used(self) -> None:
        issue, _client = ana.run_one(
            self._evidence(),
            self._materials(),
            day_picture=(
                "Добыча нефти в Ираке выросла: экспорт восстановился после "
                "ремонта терминала."
            ),
        )
        self.assertIsNotNone(issue.day_picture)
        self.assertIn("Ираке", issue.day_picture or "")

    def test_picture_about_rejected_event_is_dropped(self) -> None:
        issue, _client = ana.run_one(
            self._evidence(),
            self._materials(),
            day_picture=(
                "Рынок памяти растёт: поставщики увеличивают выпуск чипов."
            ),
        )
        self.assertIsNone(issue.day_picture)
        self.assertTrue(
            any(
                "картина дня не использована" in item.lower()
                and "ev-01" in item.lower()
                for item in issue.coverage_limits
            ),
            issue.coverage_limits,
        )


class CrossIssueMaterialTest(unittest.TestCase):
    """Материал с уже вышедшим ID события не повторяется."""

    def test_same_event_id_is_excluded(self) -> None:
        evidence = ana.make_enrichment(
            ana.simple_evidence(0, significance=80.0, title="Добыча нефти в Ираке")
        )
        materials = [
            ana.material_payload(
                "ev-00",
                ["src-00-0", "src-00-1"],
                title="Добыча нефти в Ираке выросла",
                figures=["Добыча составила 4,2 млн баррелей в сутки"],
            )
        ]
        issue = run_analytical_edition(
            evidence,
            config=ana.AnalyticalConfig(),
            api_key="test-key",
            client=ana.FakeClient(
                [ana.materials_json(materials, day_picture="")]
            ),
            history=_history_with_event("ev-00"),
        )
        self.assertEqual(issue.stats.materials_kept, 0)
        self.assertEqual(issue.stats.cross_issue_repeats, 1)
        self.assertEqual(
            issue.stats.repeat_details[0]["event_id"], "ev-00"
        )


class TopicMinimumTest(unittest.TestCase):
    """Обрезка отбора сохраняет по одному событию каждого направления."""

    @staticmethod
    def _draft(index: int, topic: str, significance: float) -> _Draft:
        return _Draft(
            title=f"Событие {index}",
            kind="event",
            change="Изменение",
            publication_ids=[f"pub-{index}"],
            primary_topic=topic,
            secondary=[],
            factors=SFactors(3, 3, 3, 3, 3),
            significance=significance,
            rationale="Обоснование",
            evidence_limits="Ограничения",
            verification=["Проверить"],
            batches={0},
        )

    def test_low_ranked_topic_survives_truncation(self) -> None:
        drafts = [
            self._draft(index, "tech", 90.0 - index) for index in range(24)
        ]
        drafts.append(self._draft(24, "oil_gas", 50.0))
        limited = _limit_with_topic_minimum(drafts, 24)
        self.assertEqual(len(limited), 24)
        self.assertIn("oil_gas", {draft.primary_topic for draft in limited})
        self.assertTrue(limited[0].significance >= limited[-1].significance)

    def test_too_few_slots_take_strongest_topics(self) -> None:
        drafts = [
            self._draft(0, "tech", 95.0),
            self._draft(1, "oil_gas", 80.0),
            self._draft(2, "auto", 70.0),
        ]
        limited = _limit_with_topic_minimum(drafts, 2)
        self.assertEqual(
            [draft.primary_topic for draft in limited], ["tech", "oil_gas"]
        )


class FunnelLogTest(unittest.TestCase):
    """Воронка выпуска доступна в журнале прогона."""

    def test_funnel_reports_selection_and_analytics(self) -> None:
        evidence = ana.make_enrichment(
            ana.simple_evidence(0, significance=70.0)
        )
        materials = [
            ana.material_payload("ev-00", ["src-00-0", "src-00-1"])
        ]
        issue, _client = ana.run_one(evidence, materials)

        run = daily_module.ExperimentRun(
            issue_date="2026-12-08",
            cutoff=datetime(2026, 12, 8, 3, 0, tzinfo=timezone.utc),
            started_at=datetime(2026, 12, 8, 3, 0, tzinfo=timezone.utc),
        )
        run.issue = issue
        run.analytical_stats = issue.stats
        lines = daily_module._funnel_lines(run)
        text = "\n".join(lines)
        self.assertIn("Аналитика:", text)
        self.assertIn("материалов 1", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
