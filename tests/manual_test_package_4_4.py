"""Офлайн-проверка инфографики и визуальной полировки (пакет 4.4).

Тест не обращается к сети и не требует Jekyll. Проверяются четыре слоя:

1. краткий анонс главной: сокращение только целыми предложениями и только
   без потери оговорок, иначе — исходный текст;
2. компоненты визуализации: геометрия, границы применимости и отказ от
   графика, если данные не сопоставимы;
3. издательские метаданные: названия изданий, число дополнительных
   источников, чистка технических меток, иллюстрации направлений;
4. шаблоны и локальные иллюстрации: наличие компонентов, отсутствие
   внешних источников изображений, совместимость со старым архивом.

Если сохранённые артефакты эксперимента 3.4.5 доступны локально, те же
проверки выполняются на реальном аналитическом результате.

Запуск из корня проекта::

    python tests/manual_test_package_4_4.py
"""

from __future__ import annotations

import sys
import unittest
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from types import SimpleNamespace

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import visuals  # noqa: E402
from src.analytics import build_front_matter  # noqa: E402
from src.enrichment import (  # noqa: E402
    ACCESS_DESCRIPTION,
    ACCESS_READ,
    EvidenceSource,
)
from src.publishing_metadata import (  # noqa: E402
    BRIEF_SUMMARY_LIMIT,
    ILLUSTRATION_CAPTION,
    PUBLISHING_SCHEMA,
    brief_summary,
    build_issue_metadata,
    illustration_metadata,
    material_metadata,
    source_metadata,
)
from src.themes import TOPIC_CODES  # noqa: E402

EXPERIMENT = PROJECT_ROOT / ".experiments" / "3.4.5"
INCLUDES = PROJECT_ROOT / "_includes"
LAYOUTS = PROJECT_ROOT / "_layouts"
ILLUSTRATIONS = PROJECT_ROOT / "assets" / "img" / "directions"


# ----------------------------------------------------------------------
# Помощники
# ----------------------------------------------------------------------


def make_source(
    source_id: str,
    *,
    domain: str = "example.org",
    access: str = ACCESS_READ,
    text: str = "полный текст",
    date: str = "2026-12-04",
    title: str = "Заголовок материала",
    fetch_status: str = "ok",
    url: str | None = None,
) -> EvidenceSource:
    """Источник доказательной базы для тестов."""
    return EvidenceSource(
        source_id=source_id,
        url=url if url is not None else f"https://{domain}/{source_id}",
        normalized_url=url if url is not None else f"https://{domain}/{source_id}",
        domain=domain,
        origin="rss",
        discovery="event_publication",
        title=title,
        date=date,
        date_precision="day",
        independence_group=None,
        access=access,
        fetch_status=fetch_status,
        failure_kind=None,
        text=text if access == ACCESS_READ else "",
        description="описание",
        truncated=False,
        limits=(),
        error=None,
        reused=False,
        authority=2,
        tier=3,
        reliability="medium",
    )


def make_material(**overrides: object) -> SimpleNamespace:
    """Материал с полями, которые читает издательский слой."""
    values: dict[str, object] = {
        "event_id": "ev-1",
        "title": "Заголовок материала",
        "info_type": "confirmed_fact",
        "facts": (SimpleNamespace(text="Первый факт.", source_ids=("s1",)),),
        "statements": (),
        "analysis": (),
        "context": "",
        "figures": ("120 млрд — объём",),
        "consequences": "Последствия события.",
        "personal_relevance": None,
        "checkpoints": (),
        "uncertainty": "",
        "confidence": 3,
        "readiness": 2,
        "confidence_rationale": "C-3: факт подтверждён.",
        "readiness_rationale": "R-2: источники прочитаны.",
        "format": "A",
        "significance": 88,
        "significance_basis": "recalculated",
        "primary_topic": "tech",
        "source_ids": ("s1", "s2"),
        "warnings": (),
        "event_date": "2026-12-04",
        "period": None,
        "publication_date": "2026-12-05",
        "factors": None,
        "stages": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def make_issue(**overrides: object) -> SimpleNamespace:
    """Композиция выпуска для тестов."""
    material = make_material()
    values: dict[str, object] = {
        "lead": material,
        "main": (material,),
        "additional": (),
        "day_picture": "Картина дня.",
        "checkpoints": (),
        "coverage_limits": (),
        "status": "ready",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def registry(*sources: EvidenceSource) -> dict[str, EvidenceSource]:
    """Реестр источников по ID."""
    return {source.source_id: source for source in sources}


# ----------------------------------------------------------------------
# 1. Краткий анонс главной страницы
# ----------------------------------------------------------------------


class BriefSummaryTest(unittest.TestCase):
    """Сокращение анонса не обрывает предложение и не теряет оговорки."""

    def test_short_text_is_not_shortened(self) -> None:
        text = "Короткий анонс выпуска."
        self.assertEqual(brief_summary(text), "")

    def test_multi_sentence_text_is_shortened_by_whole_sentences(self) -> None:
        first = "Компания объявила о запуске завода в Аризоне. "
        second = "На церемонии присутствовали представители властей штата и журналисты отраслевых изданий. "
        third = "Вторая очередь предприятия должна выйти на массовое производство уже в третьем квартале 2027 года, сообщили в пресс-службе."
        text = first + second + third
        shortened = brief_summary(text)
        self.assertTrue(shortened, "анонс должен сократиться: в отброшенной части нет оговорок")
        self.assertTrue(text.startswith(shortened))
        for sentence in shortened.split(" "):
            self.assertTrue(sentence)
        self.assertTrue(shortened.endswith((".", "!", "?", "…")))
        self.assertLess(len(shortened), len(text))
        self.assertGreater(len(shortened), 0)
        self.assertLessEqual(len(shortened), BRIEF_SUMMARY_LIMIT)

    def test_estimate_is_never_dropped(self) -> None:
        text = (
            "Агентство сообщило о росте добычи в третьем квартале. "
            "По оценке ведомства, показатель достиг 12 млн баррелей в сутки. "
            "Министерство подтвердило данные."
        )
        self.assertEqual(brief_summary(text), "")

    def test_negation_is_never_dropped(self) -> None:
        text = (
            "Компания начала поставки заказчику в ноябре. "
            "Официального подтверждения нет, независимые источники не ответили. "
            "Сроки остаются предварительными."
        )
        self.assertEqual(brief_summary(text), "")

    def test_single_long_sentence_is_not_cut(self) -> None:
        text = " ".join(["Компания объявила о расширении производства"] * 12) + "."
        self.assertEqual(brief_summary(text), "")

    def test_abbreviation_does_not_split_sentence(self) -> None:
        text = (
            "В 2027 г. компания планирует запустить вторую очередь завода в Аризоне "
            "и расширить производство передовой упаковки. "
            "На церемонии присутствовали представители властей и журналисты отраслевых изданий."
        )
        shortened = brief_summary(text)
        if shortened:
            self.assertIn("2027 г.", shortened)
            self.assertTrue(shortened.endswith((".", "!", "?", "…")))

    def test_null_text_is_safe(self) -> None:
        self.assertEqual(brief_summary(None), "")
        self.assertEqual(brief_summary("   "), "")


# ----------------------------------------------------------------------
# 2. Источники и метки
# ----------------------------------------------------------------------


class SourceLabelTest(unittest.TestCase):
    """Название издания появляется только из метаданных, иначе — домен."""

    def test_known_outlet_replaces_domain(self) -> None:
        entry = source_metadata(
            make_source("s1", domain="ixbt.com"),
            "s1",
            outlet="iXBT — новости",
        )
        self.assertEqual(entry["name"], "iXBT — новости")
        self.assertEqual(entry["outlet"], "iXBT — новости")
        self.assertEqual(entry["domain"], "ixbt.com")

    def test_unknown_outlet_falls_back_to_domain(self) -> None:
        entry = source_metadata(make_source("s1", domain="example.org"), "s1")
        self.assertEqual(entry["name"], "example.org")
        self.assertNotIn("outlet", entry)
        self.assertEqual(entry["domain"], "example.org")

    def test_page_title_is_not_presented_as_outlet(self) -> None:
        entry = source_metadata(
            make_source("s1", domain="example.org", title="Заголовок статьи"),
            "s1",
        )
        self.assertNotIn("outlet", entry)
        self.assertEqual(entry["name"], "example.org")
        self.assertEqual(entry["title"], "Заголовок статьи")

    def test_additional_sources_have_plural_label(self) -> None:
        sources = [make_source("s1"), make_source("s2"), make_source("s3")]
        material = make_material(source_ids=("s1", "s2", "s3"))
        entry = material_metadata(material, registry(*sources))
        self.assertEqual(entry["additional_count"], 2)
        self.assertEqual(entry["additional_label"], "ещё 2 источника")

    def test_access_state_is_not_hidden(self) -> None:
        entry = source_metadata(
            make_source("s1", access=ACCESS_DESCRIPTION, text=""),
            "s1",
        )
        self.assertEqual(entry["access_label"], "доступно только описание")


class LabelCleanupTest(unittest.TestCase):
    """Технические повторы в метках убираются без изменения оценок."""

    def test_assessment_prefix_is_not_repeated(self) -> None:
        entry = material_metadata(make_material(), registry(make_source("s1")))
        self.assertEqual(entry["confidence"]["label"], "C-3")
        self.assertFalse(entry["confidence"]["rationale"].startswith("C-3:"))

    def test_significance_has_no_false_precision(self) -> None:
        entry = material_metadata(
            make_material(significance=88.0),
            registry(make_source("s1")),
        )
        self.assertEqual(entry["significance"], 88)
        self.assertIsInstance(entry["significance"], int)


# ----------------------------------------------------------------------
# 3. Компоненты визуализации
# ----------------------------------------------------------------------


class IndicatorsTest(unittest.TestCase):
    """Крупные числовые показатели."""

    def test_values_stay_numbers(self) -> None:
        block = visuals.indicators(
            [
                {"label": "Материалы", "value": 23},
                {"label": "Доля", "value": 4.5},
            ]
        )
        self.assertEqual(block["kind"], "indicators")
        self.assertEqual(block["items"][0]["value"], 23)
        self.assertIsInstance(block["items"][0]["value"], int)
        self.assertEqual(block["items"][1]["display"], "4,5")

    def test_entries_without_label_or_number_are_skipped(self) -> None:
        block = visuals.indicators(
            [
                {"label": "Материалы", "value": 23},
                {"label": "", "value": 4},
                {"label": "Без числа", "value": "много"},
                {"label": "Логическое", "value": True},
            ]
        )
        self.assertEqual(len(block["items"]), 1)

    def test_empty_block_is_an_error_not_an_empty_box(self) -> None:
        with self.assertRaises(ValueError):
            visuals.indicators([])


class ComparisonTest(unittest.TestCase):
    """Сравнение величин: одна шкала, честные границы."""

    def test_single_row_is_not_a_comparison(self) -> None:
        self.assertIsNone(
            visuals.comparison("Профиль", [{"label": "Масштаб", "value": 4}])
        )

    def test_rows_are_scaled_to_max(self) -> None:
        chart = visuals.comparison(
            "Профиль",
            [
                {"label": "Масштаб", "value": 4},
                {"label": "Релевантность", "value": 5},
                {"label": "Экономика", "value": 2},
            ],
            max_value=5,
        )
        self.assertIsNotNone(chart)
        self.assertEqual(chart["max_value"], 5)
        self.assertEqual([row["percent"] for row in chart["rows"]], [80.0, 100.0, 40.0])
        self.assertEqual(chart["basis_label"], "оценка")

    def test_value_above_scale_refuses_chart(self) -> None:
        self.assertIsNone(
            visuals.comparison(
                "Профиль",
                [
                    {"label": "A", "value": 4},
                    {"label": "B", "value": 7},
                ],
                max_value=5,
            )
        )

    def test_negative_values_refuse_chart(self) -> None:
        self.assertIsNone(
            visuals.comparison(
                "Сравнение",
                [
                    {"label": "A", "value": 4},
                    {"label": "B", "value": -1},
                ],
            )
        )


class ShareTest(unittest.TestCase):
    """Структура и доли одного целого."""

    def test_single_segment_is_not_structure(self) -> None:
        self.assertIsNone(
            visuals.share("Доли", [{"label": "A", "value": 5}])
        )

    def test_percentages_describe_the_whole(self) -> None:
        chart = visuals.share(
            "Доли",
            [
                {"id": "a", "label": "A", "value": 6},
                {"id": "b", "label": "B", "value": 3},
                {"id": "c", "label": "C", "value": 1},
            ],
        )
        self.assertIsNotNone(chart)
        self.assertEqual(chart["total"], 10)
        total = sum(segment["percent"] for segment in chart["segments"])
        self.assertAlmostEqual(total, 100.0, delta=0.2)
        self.assertEqual(chart["segments"][0]["percent_display"], "60")

    def test_zero_segments_are_skipped(self) -> None:
        chart = visuals.share(
            "Доли",
            [
                {"label": "A", "value": 4},
                {"label": "B", "value": 0},
                {"label": "C", "value": 4},
            ],
        )
        self.assertEqual([segment["label"] for segment in chart["segments"]], ["A", "C"])


class SeriesTest(unittest.TestCase):
    """Временной ряд: только при достаточном числе точек."""

    def test_two_points_are_not_a_series(self) -> None:
        self.assertIsNone(
            visuals.series(
                "Ряд",
                [{"label": "01.12", "value": 1}, {"label": "02.12", "value": 2}],
            )
        )

    def test_geometry_stays_inside_viewbox(self) -> None:
        chart = visuals.series(
            "Ряд",
            [
                {"label": "01.12", "value": 4},
                {"label": "02.12", "value": 10},
                {"label": "03.12", "value": 0},
                {"label": "04.12", "value": 7},
            ],
        )
        self.assertIsNotNone(chart)
        self.assertEqual(len(chart["points"]), 4)
        self.assertEqual(chart["points"][0]["x"], 0.0)
        self.assertEqual(chart["points"][-1]["x"], 100.0)
        for point in chart["points"]:
            self.assertGreaterEqual(point["y"], visuals._SERIES_TOP)
            self.assertLessEqual(point["y"], chart["baseline"])
        self.assertTrue(chart["area"].startswith("0,"))
        self.assertTrue(chart["area"].endswith(",36.0"))

    def test_all_zero_values_refuse_chart(self) -> None:
        self.assertIsNone(
            visuals.series(
                "Ряд",
                [
                    {"label": "01.12", "value": 0},
                    {"label": "02.12", "value": 0},
                    {"label": "03.12", "value": 0},
                ],
            )
        )


class StepsTest(unittest.TestCase):
    """Этапы реализации проекта не выдумывают состояние."""

    def test_single_step_is_not_a_sequence(self) -> None:
        self.assertIsNone(visuals.steps("Этапы", [{"label": "Проектирование", "state": "done"}]))

    def test_unknown_state_is_not_invented(self) -> None:
        chart = visuals.steps(
            "Этапы",
            [
                {"label": "Проектирование", "state": "done"},
                {"label": "Строительство", "state": "в процессе"},
            ],
        )
        self.assertIsNotNone(chart)
        self.assertEqual(chart["steps"][0]["state_label"], "выполнено")
        self.assertEqual(chart["steps"][1]["state"], "unknown")
        self.assertEqual(chart["steps"][1]["state_label"], "")

    def test_order_is_preserved(self) -> None:
        chart = visuals.steps(
            "Этапы",
            [
                {"label": "Третий", "state": "planned"},
                {"label": "Первый", "state": "done"},
            ],
        )
        self.assertEqual([step["label"] for step in chart["steps"]], ["Третий", "Первый"])


class MaterialVisualsTest(unittest.TestCase):
    """Профиль значимости строится из факторов, а не из текста цифр."""

    def test_factors_become_comparison(self) -> None:
        charts = visuals.material_visuals(
            make_material(factors={"scale": 4, "relevance": 3, "economics": 5, "novelty": 2, "long_term": 4})
        )
        kinds = [chart["kind"] for chart in charts]
        self.assertEqual(kinds, ["comparison"])
        self.assertEqual(charts[0]["title"], "Профиль значимости")
        self.assertEqual(charts[0]["basis"], visuals.BASIS_ESTIMATE)
        self.assertEqual(len(charts[0]["rows"]), 5)

    def test_stages_become_steps(self) -> None:
        charts = visuals.material_visuals(
            make_material(
                stages=(
                    {"label": "Проектирование", "state": "done"},
                    {"label": "Строительство", "state": "current"},
                )
            )
        )
        self.assertEqual([chart["kind"] for chart in charts], ["steps"])

    def test_invalid_factor_value_drops_the_row_not_the_card(self) -> None:
        charts = visuals.material_visuals(
            make_material(factors={"scale": 7, "relevance": 3, "economics": 5, "novelty": 2, "long_term": 4})
        )
        self.assertEqual(len(charts), 1)
        self.assertEqual(len(charts[0]["rows"]), 4)

    def test_material_without_structured_data_has_no_chart(self) -> None:
        self.assertEqual(visuals.material_visuals(make_material()), [])

    def test_figures_are_never_parsed_into_a_chart(self) -> None:
        charts = visuals.material_visuals(
            make_material(figures=("1 — один", "2 — два", "3 — три"))
        )
        self.assertEqual(charts, [])


class IssueVisualsTest(unittest.TestCase):
    """Графики выпуска описывают только структуру самого выпуска."""

    def test_no_data_means_no_visuals(self) -> None:
        self.assertIsNone(
            visuals.build_issue_visuals(
                directions=[],
                stats={},
                materials=[],
                registry={},
            )
        )

    def test_single_direction_has_no_share_chart(self) -> None:
        result = visuals.build_issue_visuals(
            directions=[{"id": "tech", "count": 2}],
            stats={"materials": 2, "sources": 2},
            materials=[make_material()],
            registry=registry(make_source("s1")),
        )
        self.assertIsNotNone(result)
        self.assertNotIn("charts", result)
        self.assertEqual(result["indicators"][0]["value"], 2)

    def test_short_window_has_no_series(self) -> None:
        result = visuals.build_issue_visuals(
            directions=[
                {"id": "tech", "count": 2},
                {"id": "auto", "count": 1},
            ],
            stats={"materials": 3, "sources": 3},
            materials=[make_material()],
            registry=registry(
                make_source("s1", date="2026-12-05"),
                make_source("s2", date="2026-12-05"),
                make_source("s3", date="2026-12-05"),
            ),
        )
        self.assertIsNotNone(result)
        kinds = [chart["kind"] for chart in result.get("charts", [])]
        self.assertNotIn("series", kinds)
        self.assertIn("share", kinds)

    def test_gap_days_are_zero_filled(self) -> None:
        result = visuals.build_issue_visuals(
            directions=[{"id": "tech", "count": 2}, {"id": "auto", "count": 1}],
            stats={"materials": 3, "sources": 3},
            materials=[make_material(source_ids=("s1", "s2", "s3"))],
            registry=registry(
                make_source("s1", date="2026-12-01"),
                make_source("s2", date="2026-12-04"),
                make_source("s3", date="2026-12-04"),
            ),
        )
        series_chart = next(chart for chart in result["charts"] if chart["kind"] == "series")
        self.assertEqual([point["value"] for point in series_chart["points"]], [1, 0, 0, 2])
        self.assertEqual(series_chart["basis"], visuals.BASIS_FACT)


# ----------------------------------------------------------------------
# 4. Иллюстрации направлений
# ----------------------------------------------------------------------


class IllustrationTest(unittest.TestCase):
    """Иллюстрация тематическая, локальная и подписана."""

    def test_every_direction_has_illustration(self) -> None:
        for code in TOPIC_CODES:
            illustration = illustration_metadata(code)
            self.assertIsNotNone(illustration, code)
            self.assertEqual(illustration["src"], f"/assets/img/directions/{code}.svg")

    def test_other_topic_has_no_illustration(self) -> None:
        self.assertIsNone(illustration_metadata("other"))
        self.assertIsNone(illustration_metadata(""))

    def test_caption_denies_photo_status(self) -> None:
        self.assertIn("Не фотография события", ILLUSTRATION_CAPTION)
        illustration = illustration_metadata("tech")
        self.assertEqual(illustration["caption"], ILLUSTRATION_CAPTION)
        self.assertIn("Тематическая иллюстрация", illustration["alt"])

    def test_files_exist_and_are_vector_only(self) -> None:
        for code in TOPIC_CODES:
            path = ILLUSTRATIONS / f"{code}.svg"
            self.assertTrue(path.exists(), f"нет иллюстрации {code}")
            text = path.read_text(encoding="utf-8")
            root = ElementTree.fromstring(text)
            self.assertEqual(root.get("viewBox"), "0 0 640 360")
            self.assertIsNotNone(root.find("{http://www.w3.org/2000/svg}title"))
            # Никаких растровых вставок и внешних загрузок: источник картинки
            # только собственный файл сайта.
            self.assertNotIn("<image", text)
            self.assertNotIn("<script", text)
            self.assertNotIn("href", text)
            self.assertEqual(text.count("http://"), 1)
            self.assertIn('xmlns="http://www.w3.org/2000/svg"', text)


# ----------------------------------------------------------------------
# 5. Издательские метаданные и совместимость шаблонов
# ----------------------------------------------------------------------


class IssueMetadataTest(unittest.TestCase):
    """Метаданные расширяются, не ломая прежний контракт."""

    def test_schema_version_is_bumped(self) -> None:
        self.assertEqual(PUBLISHING_SCHEMA, 3)
        metadata = build_issue_metadata(
            make_issue(),
            registry(make_source("s1"), make_source("s2")),
        )
        self.assertEqual(metadata["publishing_schema"], 3)

    def test_illustrations_are_selective(self) -> None:
        lead = make_material(event_id="ev-lead", primary_topic="tech", significance=90)
        main_a = make_material(event_id="ev-a", primary_topic="auto", significance=80)
        main_b = make_material(event_id="ev-b", primary_topic="energy", significance=70)
        main_c = make_material(event_id="ev-c", primary_topic="gaming", significance=60)
        extra = make_material(event_id="ev-d", primary_topic="oil_gas", significance=95)
        issue = make_issue(lead=lead, main=(lead, main_a, main_b, main_c), additional=(extra,))
        metadata = build_issue_metadata(issue, registry(make_source("s1")))
        illustrated = [event["id"] for event in metadata["events"] if "illustration" in event]
        self.assertEqual(illustrated, ["ev-lead", "ev-a", "ev-b"])
        self.assertNotIn("ev-d", illustrated)

    def test_old_front_matter_keys_are_preserved(self) -> None:
        metadata = build_issue_metadata(
            make_issue(),
            registry(make_source("s1"), make_source("s2")),
        )
        front = build_front_matter(
            "2026-12-06",
            [{"title": "Событие", "topic": "tech", "fact": "Факт.", "significance": "S"}],
            extra=metadata,
        )
        data = yaml.safe_load(front.split("---")[1])
        self.assertEqual(data["layout"], "digest")
        self.assertEqual(data["date"], "2026-12-06")
        self.assertIn("lead", data)
        self.assertIn("highlights", data)
        self.assertIn("topics", data)
        self.assertIn("visuals", data)

    def test_no_empty_visuals_block(self) -> None:
        metadata = build_issue_metadata(
            make_issue(lead=make_material(primary_topic="other")),
            registry(make_source("s1")),
        )
        visuals_block = metadata.get("visuals")
        if visuals_block is not None:
            self.assertTrue(visuals_block.get("charts") or visuals_block.get("indicators"))

    def test_placeholders_and_templates_are_wired(self) -> None:
        index = (PROJECT_ROOT / "index.html").read_text(encoding="utf-8")
        card = (INCLUDES / "story-card.html").read_text(encoding="utf-8")
        viz = (INCLUDES / "viz.html").read_text(encoding="utf-8")
        digest = (LAYOUTS / "digest.html").read_text(encoding="utf-8")
        self.assertIn('class="stories stories--main"', index)
        self.assertIn('data-count="{{ main_stories.size }}"', index)
        self.assertIn('brief="true"', index)
        self.assertIn("summary_brief", card)
        self.assertIn("consequences_brief", card)
        self.assertIn("story-source-more", card)
        self.assertIn("story.visuals", card)
        self.assertIn('when "share"', viz)
        self.assertIn('when "series"', viz)
        self.assertIn('when "steps"', viz)
        self.assertIn('when "comparison"', viz)
        self.assertIn("viz-basis", viz)
        self.assertIn("viz-indicators", digest)
        self.assertIn("page.visuals.charts", digest)

    def test_css_defines_grid_and_components(self) -> None:
        css = (PROJECT_ROOT / "assets" / "css" / "main.css").read_text(encoding="utf-8")
        self.assertIn(".stories--main", css)
        self.assertIn('.stories--main[data-count="3"]', css)
        self.assertIn(".viz-indicators", css)
        self.assertIn(".viz-share", css)
        self.assertIn(".viz-series-svg", css)
        self.assertIn(".viz-steps", css)
        self.assertIn(".media--illustration", css)
        self.assertIn("@media (max-width: 640px)", css)
        self.assertIn("--viz-1", css)


# ----------------------------------------------------------------------
# 6. Реальный результат эксперимента 3.4.5 (если доступен локально)
# ----------------------------------------------------------------------


@unittest.skipUnless(
    (EXPERIMENT / "edition.json").exists()
    and (EXPERIMENT / "evidence.json").exists(),
    "артефакты эксперимента 3.4.5 недоступны",
)
class Experiment44Test(unittest.TestCase):
    """Визуализации и подписи на реальном выпуске 3.4.5."""

    @classmethod
    def setUpClass(cls) -> None:
        import json

        cls.edition = json.loads(
            (EXPERIMENT / "edition.json").read_text(encoding="utf-8")
        )
        cls.evidence = json.loads(
            (EXPERIMENT / "evidence.json").read_text(encoding="utf-8")
        )
        sys.path.insert(0, str(PROJECT_ROOT / "tools" / "preview"))
        import make_issues  # noqa: PLC0415 — локальный инструмент проверки

        cls.make_issues = make_issues
        cls.registry = make_issues._registry(cls.evidence)
        cls.issue = make_issues._issue(cls.edition)
        cls.outlets = make_issues._outlet_names()
        cls.metadata = build_issue_metadata(
            cls.issue,
            cls.registry,
            outlets=cls.outlets,
        )

    def test_visuals_are_present_and_typed(self) -> None:
        block = self.metadata["visuals"]
        self.assertEqual(block["schema"], visuals.VISUALS_SCHEMA)
        kinds = [chart["kind"] for chart in block["charts"]]
        self.assertIn("share", kinds)
        self.assertIn("series", kinds)
        for chart in block["charts"]:
            self.assertIn(chart["basis"], visuals.BASIS_LABELS)
            self.assertTrue(chart["note"])

    def test_share_describes_issue_not_world(self) -> None:
        share = next(chart for chart in self.metadata["visuals"]["charts"] if chart["kind"] == "share")
        self.assertIn("материалы", share["note"].lower())
        self.assertEqual(sum(segment["value"] for segment in share["segments"]), self.metadata["stats"]["materials"])

    def test_every_material_has_profile_and_no_parsed_figures(self) -> None:
        for event in self.metadata["events"]:
            charts = event.get("visuals", [])
            self.assertTrue(charts, event["id"])
            for chart in charts:
                self.assertIn(chart["kind"], {"comparison", "steps"})
        self.assertFalse(
            [
                event["id"]
                for event in self.metadata["events"]
                if any("series" in chart["kind"] for chart in event.get("visuals", []))
            ]
        )

    def test_outlet_names_come_from_registry(self) -> None:
        named = [
            event["primary_source"]["outlet"]
            for event in self.metadata["events"]
            if event["primary_source"].get("outlet")
        ]
        self.assertIn("iXBT — новости", named)
        for event in self.metadata["events"]:
            source = event["primary_source"]
            self.assertEqual("domain" in source, True)

    def test_brief_summaries_are_never_truncated(self) -> None:
        import re

        for event in self.metadata["events"]:
            brief = event.get("summary_brief")
            if not brief:
                continue
            self.assertTrue(event["summary"].startswith(brief))
            self.assertRegex(brief, r"[.!?…]$")
            self.assertIsNone(re.search(r"[,;:\-—]\s*$", brief))

    def test_rendered_front_matter_is_valid_yaml(self) -> None:
        from src.analytical_edition import render_issue_markdown

        markdown = render_issue_markdown(
            self.issue,
            self.registry,
            "2026-12-06",
            include_service_section=False,
            outlet_names=self.outlets,
        )
        self.assertTrue(markdown.startswith("---\n"))
        end = markdown.index("\n---\n", 4)
        data = yaml.safe_load(markdown[4:end])
        self.assertEqual(data["publishing_schema"], 3)
        self.assertEqual(len(data["events"]), 23)
        self.assertIn("visuals", data)
        self.assertIn("charts", data["visuals"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
