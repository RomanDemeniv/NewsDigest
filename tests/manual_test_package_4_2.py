"""Офлайн-проверка издательского интерфейса пакетов 4.2–4.3.

Тест не обращается к сети и не требует Jekyll. Он проверяет три слоя:

1. публичные издательские метаданные: карточки событий, приоритет
   источника, доступность, отсутствие повторов и пустых полей;
2. расширение front matter без изменения прежнего контракта;
3. шаблоны и оформление: два уровня чтения, темы, совместимость со старыми
   Markdown-выпусками.

Если сохранённые артефакты эксперимента 3.4.5 доступны локально, тот же
набор проверок выполняется на реальном аналитическом результате.

Запуск из корня проекта::

    python tests/manual_test_package_4_2.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import build_front_matter  # noqa: E402
from src.analytical_edition import (  # noqa: E402
    AnalyticalIssue,
    AnalyticalMaterial,
    MaterialFact,
    MaterialStatement,
    STATEMENT_FORECAST,
    STATEMENT_STATEMENT,
    render_issue_markdown,
)
from src.digest_status import (  # noqa: E402
    IssueStatus,
    apply_status_markdown,
)
from src.enrichment import (  # noqa: E402
    ACCESS_DESCRIPTION,
    ACCESS_READ,
    EvidenceSource,
)
from src.publishing_metadata import (  # noqa: E402
    ACCESS_FULL_TEXT,
    ACCESS_UNAVAILABLE,
    PUBLISHING_SCHEMA,
    build_issue_metadata,
    material_metadata,
    source_metadata,
)
from src.themes import TOPIC_CODES  # noqa: E402

TEMPLATES = PROJECT_ROOT
EXPERIMENT = PROJECT_ROOT / ".experiments" / "3.4.5"


# ----------------------------------------------------------------------
# Помощники
# ----------------------------------------------------------------------


def make_source(
    source_id: str,
    *,
    access: str = ACCESS_READ,
    text: str = "полный текст",
    domain: str | None = None,
    date: str = "2026-12-04",
    tier: int | None = None,
    authority: int | None = None,
    fetch_status: str = "ok",
    url: str | None = None,
) -> EvidenceSource:
    """Источник доказательной базы для проверок метаданных."""
    resolved_domain = domain or f"{source_id}.example"
    return EvidenceSource(
        source_id=source_id,
        url=url or f"https://{resolved_domain}/{source_id}",
        normalized_url=url or f"https://{resolved_domain}/{source_id}",
        domain=resolved_domain,
        origin="search",
        discovery="event_publication",
        title=f"Заголовок {source_id}",
        date=date,
        date_precision="exact" if "T" in date else "day",
        independence_group=None,
        access=access,
        fetch_status=fetch_status,
        failure_kind=None,
        text=text if access == ACCESS_READ else "",
        description="Описание источника",
        truncated=False,
        limits=(),
        error=None,
        reused=False,
        authority=authority,
        tier=tier,
        reliability=None,
    )


def make_material(
    event_id: str,
    source_ids: tuple[str, ...],
    *,
    title: str = "Заголовок события",
    info_type: str = "confirmed_fact",
    facts: tuple[str, ...] = ("Подтверждённый факт.",),
    statements: tuple[tuple[str, str], ...] = (),
    analysis: tuple[str, ...] = ("Аналитический вывод.",),
    figures: tuple[str, ...] = (),
    consequences: str = "Значимость события.",
    context: str = "Контекст события.",
    checkpoints: tuple[str, ...] = (),
    uncertainty: str = "",
    warnings: tuple[str, ...] = (),
    personal: str | None = None,
    material_format: str = "B",
    confidence: int = 3,
    readiness: int = 2,
    significance: float = 62.0,
    topic: str = "tech",
) -> AnalyticalMaterial:
    """Материал выпуска для проверок метаданных и рендеринга."""
    return AnalyticalMaterial(
        event_id=event_id,
        title=title,
        info_type=info_type,
        facts=tuple(
            MaterialFact(text=text, source_ids=source_ids) for text in facts
        ),
        statements=tuple(
            MaterialStatement(text=text, kind=kind, source_ids=source_ids)
            for kind, text in statements
        ),
        analysis=analysis,
        context=context,
        figures=figures,
        consequences=consequences,
        personal_relevance=personal,
        checkpoints=checkpoints,
        uncertainty=uncertainty,
        confidence=confidence,
        readiness=readiness,
        confidence_rationale="Основание C.",
        readiness_rationale="Основание R.",
        format=material_format,
        significance=significance,
        primary_topic=topic,
        source_ids=source_ids,
        warnings=warnings,
        event_date="2026-12-04",
        publication_date="2026-12-05",
    )


def make_issue(
    *,
    lead: AnalyticalMaterial | None,
    main: tuple[AnalyticalMaterial, ...],
    additional: tuple[AnalyticalMaterial, ...] = (),
    day_picture: str | None = "Картина дня.",
) -> AnalyticalIssue:
    """Композиция выпуска для проверок."""
    return AnalyticalIssue(
        day_picture=day_picture,
        lead=lead,
        main=main,
        additional=additional,
        coverage_limits=("Часть источников доступна только описанием.",),
        checkpoints=("Проверить продолжение.",),
        status="ready",
    )


def front_matter(markdown: str) -> dict:
    """Разобрать YAML front matter отрендеренного выпуска."""
    if not markdown.startswith("---\n"):
        raise AssertionError("front matter отсутствует")
    end = markdown.index("\n---\n", 4)
    return yaml.safe_load(markdown[4:end])


# ----------------------------------------------------------------------
# 1. Метаданные источника
# ----------------------------------------------------------------------


class SourceMetadataTest(unittest.TestCase):
    """Основная ссылка ведёт на самый полный проверенный источник."""

    def test_read_source_beats_description_only(self) -> None:
        registry = {
            "read": make_source("read", tier=None),
            "snippet": make_source(
                "snippet", access=ACCESS_DESCRIPTION, tier=1
            ),
        }
        material = make_material("ev-1", ("snippet", "read"))
        entry = material_metadata(material, registry)

        self.assertEqual(entry["primary_source"]["url"], registry["read"].url)
        self.assertEqual(entry["primary_source"]["access"], ACCESS_FULL_TEXT)
        self.assertEqual(
            [item["url"] for item in entry["additional_sources"]],
            [registry["snippet"].url],
        )

    def test_known_tier_breaks_tie_between_read_sources(self) -> None:
        registry = {
            "official": make_source("official", tier=1),
            "media": make_source("media", tier=2),
        }
        entry = material_metadata(
            make_material("ev-1", ("media", "official")), registry
        )
        self.assertEqual(
            entry["primary_source"]["name"], "official.example"
        )

    def test_failed_fetch_is_marked_unavailable(self) -> None:
        source = make_source(
            "broken",
            access=ACCESS_DESCRIPTION,
            fetch_status="failed",
        )
        entry = source_metadata(source, "broken", role="additional")
        self.assertEqual(entry["access"], ACCESS_UNAVAILABLE)
        self.assertEqual(entry["access_label"], "текст не получен")

    def test_unsafe_link_is_not_published(self) -> None:
        source = make_source("evil", url="javascript:alert(1)")
        entry = source_metadata(source, "evil")
        self.assertNotIn("url", entry)

    def test_same_url_is_not_a_second_confirmation(self) -> None:
        first = make_source("one", domain="same.example")
        second = make_source("two", domain="same.example",
                             url=first.url)
        entry = material_metadata(
            make_material("ev-1", ("one", "two")),
            {"one": first, "two": second},
        )
        self.assertNotIn("additional_sources", entry)


# ----------------------------------------------------------------------
# 2. Карточка события
# ----------------------------------------------------------------------


class MaterialCardTest(unittest.TestCase):
    """Карточка не повторяет текст и не теряет данные материала."""

    def setUp(self) -> None:
        self.registry = {"src": make_source("src")}

    def test_summary_from_facts_does_not_repeat_facts(self) -> None:
        material = make_material(
            "ev-1", ("src",), facts=("Первый факт.", "Второй факт.")
        )
        entry = material_metadata(material, self.registry)
        self.assertEqual(entry["summary"], "Первый факт. Второй факт.")
        self.assertNotIn("facts", entry)

    def test_statement_summary_keeps_facts_in_details(self) -> None:
        material = make_material(
            "ev-1",
            ("src",),
            info_type="forecast",
            facts=("Первый факт.",),
            statements=((STATEMENT_FORECAST, "Ожидается рост."),),
        )
        entry = material_metadata(material, self.registry)
        self.assertIn("Ожидается рост.", entry["summary"])
        self.assertEqual(entry["facts"], ["Первый факт."])

    def test_statement_kinds_get_readable_labels(self) -> None:
        material = make_material(
            "ev-1",
            ("src",),
            statements=(
                (STATEMENT_STATEMENT, "Компания заявила."),
                (STATEMENT_FORECAST, "Ожидается рост."),
            ),
        )
        entry = material_metadata(material, self.registry)
        labels = [item["label"] for item in entry["statements"]]
        self.assertEqual(labels, ["Заявление", "Прогноз"])

    def test_statement_shown_in_summary_is_not_repeated(self) -> None:
        material = make_material(
            "ev-1",
            ("src",),
            info_type="forecast",
            facts=(),
            statements=(
                (STATEMENT_FORECAST, "Ожидается рост."),
                (STATEMENT_STATEMENT, "Компания заявила."),
            ),
        )
        entry = material_metadata(material, self.registry)
        self.assertIn("Ожидается рост.", entry["summary"])
        texts = [item["text"] for item in entry["statements"]]
        self.assertEqual(texts, ["Компания заявила."])

    def test_uncertainty_is_not_repeated_as_material_limit(self) -> None:
        material = make_material(
            "ev-1",
            ("src",),
            uncertainty="Цифры расходятся: 800 и 1200 млрд.",
            warnings=("Цифры расходятся: 800 и 1200 млрд.", "Текст сокращён."),
        )
        entry = material_metadata(material, self.registry)
        self.assertEqual(entry["limits"], ["Текст сокращён."])

    def test_critical_warning_is_not_shown_as_material_note(self) -> None:
        material = make_material(
            "ev-1",
            ("src",),
            warnings=("Заявление без явной атрибуции.", "Текст сокращён."),
        )
        entry = material_metadata(material, self.registry)
        self.assertEqual(entry["limits"], ["Текст сокращён."])

    def test_empty_fields_are_omitted(self) -> None:
        material = make_material(
            "ev-1",
            ("src",),
            figures=(),
            checkpoints=(),
            uncertainty="",
            personal=None,
            context="",
        )
        entry = material_metadata(material, self.registry)
        for key in ("figures", "checkpoints", "uncertainty",
                    "personal_relevance", "context"):
            self.assertNotIn(key, entry)

    def test_card_carries_editorial_metadata(self) -> None:
        material = make_material("ev-1", ("src",), significance=81.5)
        entry = material_metadata(material, self.registry)
        self.assertEqual(entry["confidence"]["label"], "C-3")
        self.assertEqual(entry["readiness"]["label"], "R-2")
        self.assertEqual(entry["significance"], 81.5)
        self.assertEqual(entry["format"], "B")
        self.assertEqual(entry["topic"], "tech")


# ----------------------------------------------------------------------
# 3. Выпуск целиком
# ----------------------------------------------------------------------


class IssueMetadataTest(unittest.TestCase):
    """Композиция выпуска и направления описываются без домыслов."""

    def setUp(self) -> None:
        self.registry = {
            "a": make_source("a"),
            "b": make_source("b"),
            "c": make_source("c"),
        }
        self.lead = make_material("ev-lead", ("a",), topic="tech")
        self.main = make_material("ev-main", ("b",), topic="energy")
        self.extra = make_material("ev-extra", ("c",), topic="auto")
        self.issue = make_issue(
            lead=self.lead,
            main=(self.lead, self.main),
            additional=(self.extra,),
        )

    def test_roles_follow_issue_composition(self) -> None:
        metadata = build_issue_metadata(self.issue, self.registry)
        roles = {event["id"]: event["role"] for event in metadata["events"]}
        self.assertEqual(roles["ev-lead"], "lead")
        self.assertEqual(roles["ev-main"], "main")
        self.assertEqual(roles["ev-extra"], "additional")

    def test_directions_cover_all_eight_and_match_counts(self) -> None:
        metadata = build_issue_metadata(self.issue, self.registry)
        directions = {item["id"]: item for item in metadata["directions"]}
        self.assertEqual(tuple(directions), TOPIC_CODES)
        self.assertEqual(directions["tech"]["count"], 1)
        self.assertEqual(directions["tech"]["ids"], ["ev-lead"])
        self.assertEqual(directions["gaming"]["count"], 0)
        self.assertEqual(directions["gaming"]["ids"], [])

    def test_issue_without_lead_has_no_lead_role(self) -> None:
        issue = make_issue(lead=None, main=(self.main,))
        metadata = build_issue_metadata(issue, self.registry)
        self.assertIsNone(metadata["lead_event_id"])
        self.assertTrue(
            all(event["role"] != "lead" for event in metadata["events"])
        )

    def test_issue_level_fields_are_kept(self) -> None:
        metadata = build_issue_metadata(self.issue, self.registry)
        self.assertEqual(metadata["publishing_schema"], PUBLISHING_SCHEMA)
        self.assertEqual(metadata["day_picture"], "Картина дня.")
        self.assertEqual(metadata["stats"], {"sources": 3, "materials": 3})
        self.assertEqual(
            metadata["coverage_limits"],
            ["Часть источников доступна только описанием."],
        )
        self.assertIn("04.12.2026", metadata["window"])


# ----------------------------------------------------------------------
# 4. Front matter
# ----------------------------------------------------------------------


class FrontMatterExtensionTest(unittest.TestCase):
    """Обычный выпуск остаётся прежним, расширенный добавляет поля."""

    def test_extra_keys_are_added_and_mandatory_keys_kept(self) -> None:
        events = [{"title": "Событие", "fact": "Факт.", "topic": "tech"}]
        text = build_front_matter(
            "2026-12-06",
            events,
            extra={"layout": "взлом", "publishing_schema": 1},
        )
        data = yaml.safe_load(text[4:text.index("\n---\n", 4)])
        self.assertEqual(data["layout"], "digest")
        self.assertEqual(data["publishing_schema"], 1)
        self.assertIn("lead", data)
        self.assertIn("topics", data)

    def test_without_extra_the_contract_is_unchanged(self) -> None:
        events = [{"title": "Событие", "fact": "Факт.", "topic": "tech"}]
        text = build_front_matter("2026-12-06", events)
        data = yaml.safe_load(text[4:text.index("\n---\n", 4)])
        self.assertEqual(
            list(data),
            ["layout", "title", "date", "lead", "highlights", "topics"],
        )

    def test_rendered_issue_gets_publishing_metadata(self) -> None:
        registry = {"a": make_source("a")}
        lead = make_material("ev-1", ("a",))
        issue = make_issue(lead=lead, main=(lead,))
        markdown = render_issue_markdown(issue, registry, "2026-12-06")
        data = front_matter(markdown)

        self.assertEqual(data["publishing_schema"], PUBLISHING_SCHEMA)
        self.assertEqual(data["lead_event_id"], "ev-1")
        self.assertEqual(data["events"][0]["id"], "ev-1")
        self.assertEqual(data["events"][0]["role"], "lead")
        self.assertIn("primary_source", data["events"][0])
        # Старый контракт главной страницы сохраняется.
        self.assertIn("lead", data)
        self.assertIn("highlights", data)
        self.assertIn("topics", data)
        # Ссылка на источник видна и в тексте выпуска, и в метаданных.
        self.assertIn(registry["a"].url, markdown)


# ----------------------------------------------------------------------
# 5. Статус выпуска
# ----------------------------------------------------------------------


class StatusFrontMatterTest(unittest.TestCase):
    """Статус попадает в метаданные, не меняя прежнее поведение текста."""

    def _issue_markdown(self) -> str:
        registry = {"a": make_source("a")}
        lead = make_material("ev-1", ("a",))
        issue = make_issue(lead=lead, main=(lead,))
        return render_issue_markdown(
            issue,
            registry,
            "2026-12-06",
            include_service_section=False,
        )

    def test_ready_status_is_written_to_front_matter(self) -> None:
        markdown = apply_status_markdown(
            self._issue_markdown(), IssueStatus(status="ready")
        )
        data = front_matter(markdown)
        self.assertEqual(data["status"], "ready")
        self.assertEqual(data["status_label"], "полноценный")
        self.assertEqual(data["limits"], [])
        self.assertNotIn("Статус выпуска", markdown)

    def test_reduced_status_shows_limits_in_both_layers(self) -> None:
        markdown = apply_status_markdown(
            self._issue_markdown(),
            IssueStatus(status="reduced", limits=("Часть CSV недоступна.",)),
        )
        data = front_matter(markdown)
        self.assertEqual(data["status"], "reduced")
        self.assertEqual(data["limits"], ["Часть CSV недоступна."])
        self.assertIn("Статус выпуска: сокращённый", markdown)
        self.assertIn("## Ограничения выпуска", markdown)

    def test_markdown_without_front_matter_is_untouched(self) -> None:
        status = IssueStatus(status="reduced", limits=("Ограничение.",))
        text = apply_status_markdown("# Заголовок\n\nТекст.\n", status)
        self.assertIn("Статус выпуска: сокращённый", text)
        self.assertTrue(text.endswith("\n"))

    def test_not_ready_is_not_decorated(self) -> None:
        text = "# Заголовок\n\nТекст.\n"
        self.assertEqual(
            apply_status_markdown(text, IssueStatus(status="not_ready")), text
        )

    def test_broken_front_matter_does_not_break_publication(self) -> None:
        broken = "---\nключ: [не закрыт\n---\n\n# Заголовок\n"
        result = apply_status_markdown(
            broken, IssueStatus(status="ready")
        )
        self.assertTrue(result.startswith("---\n"))
        self.assertIn("# Заголовок", result)


# ----------------------------------------------------------------------
# 6. Шаблоны и оформление
# ----------------------------------------------------------------------


class TemplatesTest(unittest.TestCase):
    """Шаблоны реализуют два уровня чтения и обе темы."""

    def _text(self, relative: str) -> str:
        return (TEMPLATES / relative).read_text(encoding="utf-8")

    def test_card_has_both_reading_levels(self) -> None:
        card = self._text("_includes/story-card.html")
        for marker in (
            "story-summary",
            "story-figures",
            "story-consequence",
            "primary_source",
            "story-more",
            "Аналитический вывод NewsDigest",
            "Контекст и механизм",
            "Заявления и прогнозы",
            "Неопределённость",
            "Контрольные точки",
            "additional_sources",
            "Подтверждённые факты",
        ):
            self.assertIn(marker, card)

    def test_card_has_media_slot(self) -> None:
        self.assertIn("media.html", self._text("_includes/story-card.html"))
        media = self._text("_includes/media.html")
        # Слот условный: без данных изображения он не выводит ни рамки,
        # ни картинки, ни внешнего адреса.
        self.assertIn("{%- if include.image -%}", media)
        self.assertIn("include.image", media)
        self.assertIn("figcaption", media)
        self.assertNotIn("http", media.split("endcomment")[-1])

    def test_digest_layout_keeps_legacy_fallback(self) -> None:
        layout = self._text("_layouts/digest.html")
        self.assertIn("page.events", layout)
        self.assertIn("{{ content }}", layout)
        self.assertIn("Ведущее событие не назначено", layout)

    def test_homepage_composition(self) -> None:
        index = self._text("index.html")
        for marker in (
            'where: "layout", "digest"',
            "day_picture",
            "where: \"role\", \"lead\"",
            "Дополнительные материалы",
            "directions",
            "Архив выпусков",
            "status.html",
        ):
            self.assertIn(marker, index)

    def test_theme_switch_is_persistent(self) -> None:
        head = self._text("_includes/head.html")
        script = self._text("assets/js/site.js")
        self.assertIn("newsdigest-theme", head)
        self.assertIn("newsdigest-theme", script)
        self.assertIn("localStorage", script)
        self.assertIn("data-theme-toggle", self._text("_includes/header.html"))

    def test_design_tokens_and_light_theme(self) -> None:
        css = self._text("assets/css/main.css")
        for value in ("#101318", "#1a202a", "#303742", "#63a9ff"):
            self.assertIn(value, css.lower())
        self.assertIn('[data-theme="light"]', css)
        self.assertIn("prefers-reduced-motion", css)
        self.assertIn("@media (max-width: 640px)", css)

    def test_old_release_has_no_structured_metadata(self) -> None:
        digest = (PROJECT_ROOT / "archive" / "2026-12-06" / "digest.md")
        data = front_matter(digest.read_text(encoding="utf-8"))
        self.assertNotIn("publishing_schema", data)
        self.assertIn("layout", data)


# ----------------------------------------------------------------------
# 7. Реальный результат эксперимента 3.4.5 (если доступен локально)
# ----------------------------------------------------------------------


@unittest.skipUnless(
    (EXPERIMENT / "edition.json").exists()
    and (EXPERIMENT / "evidence.json").exists(),
    "артефакты эксперимента 3.4.5 недоступны",
)
class ExperimentArtifactsTest(unittest.TestCase):
    """Публикационный слой работает на реальной аналитике эксперимента."""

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

        cls.registry = make_issues._registry(cls.evidence)
        cls.issue = make_issues._issue(cls.edition)

    def test_every_material_has_source_and_card(self) -> None:
        metadata = build_issue_metadata(self.issue, self.registry)
        self.assertEqual(len(metadata["events"]), 23)
        missing = [
            event["id"]
            for event in metadata["events"]
            if "primary_source" not in event
        ]
        self.assertEqual(missing, [])

    def test_lead_and_main_roles_match_experiment(self) -> None:
        metadata = build_issue_metadata(self.issue, self.registry)
        roles = [event["role"] for event in metadata["events"]]
        self.assertEqual(roles.count("lead"), 1)
        self.assertEqual(roles.count("main"), 4)
        self.assertEqual(roles.count("additional"), 18)

    def test_day_picture_and_limits_are_published(self) -> None:
        metadata = build_issue_metadata(self.issue, self.registry)
        self.assertTrue(metadata["day_picture"].startswith("День прошёл"))
        self.assertGreaterEqual(len(metadata["coverage_limits"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
