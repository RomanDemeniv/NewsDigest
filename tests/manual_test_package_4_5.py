"""Офлайн-проверка тематической навигации, архива и финальной полировки.

Тест не обращается к сети и не вызывает платные API. Проверяются:

1. тематические метки события: дополнительное направление не создаёт второй
   материал, счётчики направлений не дублируют событие, доли выпуска считают
   каждый материал один раз;
2. front matter: прежние обязательные ключи сохранены, версия структуры
   обновлена, метки и направления читаются как YAML;
3. шаблоны: фильтр выпуска, прямые ссылки на материалы по `event_id`,
   раскрываемый блок статистики, страница архива, исключение предпросмотров;
4. старая совместимость: архивные выпуски без `publishing_schema` остаются в
   списке и не получают выдуманных статусов и чисел;
5. локальная сборка: production-вид не содержит предпросмотров, архив не
   пускает их в выдачу, `baseurl` подставляется в ссылки.

Реальная сборка Jekyll в окружении недоступна; используется совместимый
рендерер `tools/preview/render.mjs`. Окончательная проверка — GitHub Pages.

Запуск из корня проекта::

    python tests/manual_test_package_4_5.py
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import visuals  # noqa: E402
from src.analytics import build_front_matter  # noqa: E402
from src.enrichment import ACCESS_READ, EvidenceSource  # noqa: E402
from src.publishing_metadata import (  # noqa: E402
    PUBLISHING_SCHEMA,
    build_issue_metadata,
    material_metadata,
    secondary_topics_from_evidence,
)
from src.themes import TOPIC_CODES  # noqa: E402

EXPERIMENT = PROJECT_ROOT / ".experiments" / "3.4.5"
PREVIEW_SRC = PROJECT_ROOT / "preview-src"
INCLUDES = PROJECT_ROOT / "_includes"
LAYOUTS = PROJECT_ROOT / "_layouts"
ARCHIVE_DIR = PROJECT_ROOT / "archive"


# ----------------------------------------------------------------------
# Помощники
# ----------------------------------------------------------------------


def make_source(source_id: str = "s1") -> EvidenceSource:
    """Минимальный источник доказательной базы."""
    return EvidenceSource(
        source_id=source_id,
        url=f"https://example.org/{source_id}",
        normalized_url=f"https://example.org/{source_id}",
        domain="example.org",
        origin="rss",
        discovery="event_publication",
        title="Заголовок материала",
        date="2026-12-04",
        date_precision="day",
        independence_group=None,
        access=ACCESS_READ,
        fetch_status="ok",
        failure_kind=None,
        text="полный текст",
        description="описание",
        truncated=False,
        limits=(),
        error=None,
        reused=False,
        authority=2,
        tier=3,
        reliability="medium",
    )


def make_material(
    event_id: str = "ev-1",
    topic: str = "tech",
    *,
    secondary_topics: tuple[str, ...] = (),
    significance: float = 80,
    title: str = "Заголовок материала",
    factors: object = None,
) -> SimpleNamespace:
    """Материал с полями, которые читает издательский слой."""
    return SimpleNamespace(
        event_id=event_id,
        title=title,
        info_type="confirmed_fact",
        facts=(SimpleNamespace(text="Первый факт.", source_ids=("s1",)),),
        statements=(),
        analysis=(),
        context="",
        figures=(),
        consequences="Последствия события.",
        personal_relevance=None,
        checkpoints=(),
        uncertainty="",
        confidence=3,
        readiness=2,
        confidence_rationale="C-3: факт подтверждён.",
        readiness_rationale="R-2: источники прочитаны.",
        format="A",
        significance=significance,
        significance_basis="recalculated",
        primary_topic=topic,
        secondary_topics=secondary_topics,
        source_ids=("s1",),
        warnings=(),
        event_date="2026-12-04",
        period=None,
        publication_date="2026-12-05",
        factors=factors,
    )


def make_issue(lead: SimpleNamespace, main: tuple = (), additional: tuple = ()) -> SimpleNamespace:
    """Композиция выпуска для тестов."""
    return SimpleNamespace(
        lead=lead,
        main=(lead, *main),
        additional=additional,
        day_picture="Картина дня.",
        checkpoints=(),
        coverage_limits=(),
        status="ready",
    )


def registry(*sources: EvidenceSource) -> dict[str, EvidenceSource]:
    return {source.source_id: source for source in sources}


def directions_by_id(metadata: dict) -> dict[str, dict]:
    return {item["id"]: item for item in metadata["directions"]}


def template(name: str) -> str:
    return (INCLUDES / name).read_text(encoding="utf-8")


# ----------------------------------------------------------------------
# 1. Тематические метки и фильтрация
# ----------------------------------------------------------------------


class DirectionMetadataTest(unittest.TestCase):
    """Дополнительная метка не дублирует материал и не раздувает доли."""

    def setUp(self) -> None:
        self.lead = make_material("ev-lead", "tech", secondary_topics=("auto",))
        self.auto = make_material("ev-auto", "auto")
        self.issue = make_issue(self.lead, main=(self.auto,))
        self.metadata = build_issue_metadata(
            self.issue,
            registry(make_source("s1")),
            secondary_topics={"ev-lead": ("auto",)},
        )

    def test_additional_label_places_event_in_two_directions(self) -> None:
        dirs = directions_by_id(self.metadata)
        self.assertEqual(dirs["tech"]["count"], 1)
        self.assertEqual(dirs["tech"]["ids"], ["ev-lead"])
        self.assertEqual(dirs["auto"]["count"], 2)
        self.assertEqual(dirs["auto"]["ids"], ["ev-lead", "ev-auto"])

    def test_event_is_rendered_once(self) -> None:
        ids = [event["id"] for event in self.metadata["events"]]
        self.assertEqual(ids, ["ev-lead", "ev-auto"])
        self.assertEqual(len(ids), len(set(ids)))
        for direction in self.metadata["directions"]:
            self.assertEqual(
                len(direction["ids"]),
                len(set(direction["ids"])),
                direction["id"],
            )

    def test_primary_count_keeps_share_sum_equal_to_materials(self) -> None:
        dirs = directions_by_id(self.metadata)
        self.assertEqual(dirs["tech"].get("primary_count", dirs["tech"]["count"]), 1)
        self.assertEqual(dirs["auto"].get("primary_count"), 1)
        block = visuals.build_issue_visuals(
            directions=self.metadata["directions"],
            stats=self.metadata["stats"],
            materials=[self.lead, self.auto],
            registry=registry(make_source("s1")),
        )
        self.assertIsNotNone(block)
        share = next(chart for chart in block["charts"] if chart["kind"] == "share")
        self.assertEqual(sum(segment["value"] for segment in share["segments"]), 2)
        self.assertEqual(self.metadata["stats"]["materials"], 2)

    def test_only_additional_topics_create_topics_key(self) -> None:
        plain = material_metadata(
            make_material("ev-plain", "tech"),
            registry(make_source("s1")),
        )
        self.assertNotIn("topics", plain)
        self.assertEqual(plain["topic"], "tech")
        with_extra = material_metadata(
            make_material("ev-extra", "tech", secondary_topics=("auto",)),
            registry(make_source("s1")),
        )
        self.assertEqual(with_extra["topics"], ["tech", "auto"])

    def test_duplicate_unknown_and_other_labels_are_ignored(self) -> None:
        entry = material_metadata(
            make_material(
                "ev-noise",
                "tech",
                secondary_topics=("tech", "other", "unknown", "auto", "auto"),
            ),
            registry(make_source("s1")),
        )
        self.assertEqual(entry["topics"], ["tech", "auto"])

    def test_directions_keep_eight_codes_in_order(self) -> None:
        self.assertEqual(
            tuple(item["id"] for item in self.metadata["directions"]),
            TOPIC_CODES,
        )

    def test_material_chart_ids_are_unique_on_page(self) -> None:
        first = visuals.material_visuals(
            make_material(
                "ev-a",
                factors={"scale": 4, "relevance": 3, "economics": 5, "novelty": 2, "long_term": 4},
            )
        )
        second = visuals.material_visuals(
            make_material(
                "ev-b",
                factors={"scale": 4, "relevance": 3, "economics": 5, "novelty": 2, "long_term": 4},
            )
        )
        self.assertEqual(first[0]["id"], "ev-a-factors")
        self.assertEqual(second[0]["id"], "ev-b-factors")
        self.assertNotEqual(first[0]["id"], second[0]["id"])


class SecondaryTopicsFromEvidenceTest(unittest.TestCase):
    """Метки переносятся из готового результата отбора, а не додумываются."""

    def test_enrichment_items_are_read(self) -> None:
        items = [
            SimpleNamespace(
                event=SimpleNamespace(
                    event_id="ev-1",
                    secondary_topics=("auto", "energy"),
                )
            ),
            SimpleNamespace(
                event=SimpleNamespace(event_id="ev-2", secondary_topics=()),
            ),
        ]
        self.assertEqual(
            secondary_topics_from_evidence(SimpleNamespace(items=items)),
            {"ev-1": ("auto", "energy"), "ev-2": ()},
        )

    def test_saved_experiment_dictionary_is_read(self) -> None:
        source = {
            "events": [
                {
                    "event": {
                        "event_id": "ev-1",
                        "secondary_topics": ["auto", "not_a_direction"],
                    }
                }
            ]
        }
        self.assertEqual(
            secondary_topics_from_evidence(source),
            {"ev-1": ("auto",)},
        )

    def test_source_registry_has_no_event_topics(self) -> None:
        self.assertEqual(secondary_topics_from_evidence(registry(make_source())), {})


# ----------------------------------------------------------------------
# 2. Front matter
# ----------------------------------------------------------------------


class FrontMatterNavigationTest(unittest.TestCase):
    """Расширение не ломает обязательные ключи и читается как YAML."""

    def test_required_keys_survive_and_schema_is_current(self) -> None:
        lead = make_material("ev-lead", "tech", secondary_topics=("auto",))
        metadata = build_issue_metadata(
            make_issue(lead),
            registry(make_source("s1")),
            secondary_topics={"ev-lead": ("auto",)},
        )
        front = build_front_matter(
            "2026-12-06",
            [
                {
                    "title": "Событие",
                    "topic": "tech",
                    "fact": "Факт.",
                    "significance": "S",
                }
            ],
            extra=metadata,
        )
        data = yaml.safe_load(front.split("---")[1])
        self.assertEqual(data["layout"], "digest")
        self.assertEqual(data["date"], "2026-12-06")
        for key in ("lead", "highlights", "topics", "publishing_schema", "events", "directions"):
            self.assertIn(key, data)
        self.assertEqual(data["publishing_schema"], PUBLISHING_SCHEMA)
        self.assertEqual(data["publishing_schema"], 3)
        self.assertEqual(len(data["events"]), 1)
        self.assertEqual(data["events"][0]["topics"], ["tech", "auto"])
        self.assertEqual(len(data["directions"]), 8)

    def test_old_archive_is_not_rewritten(self) -> None:
        for path in sorted(ARCHIVE_DIR.glob("*/digest.md")):
            text = path.read_text(encoding="utf-8")
            data = yaml.safe_load(text.split("---")[1])
            self.assertNotIn("publishing_schema", data, path.name)
            self.assertEqual(data["layout"], "digest")
            self.assertIn("date", data)


# ----------------------------------------------------------------------
# 3. Шаблоны и стили
# ----------------------------------------------------------------------


class NavigationTemplateTest(unittest.TestCase):
    """Фильтр выпуска и прямые ссылки собраны из стабильных идентификаторов."""

    def test_digest_layout_wires_filter_and_moves_visuals(self) -> None:
        layout = (LAYOUTS / "digest.html").read_text(encoding="utf-8")
        self.assertIn("topic-filter.html", layout)
        self.assertIn("directions=page.directions", layout)
        self.assertIn("total=events.size", layout)
        self.assertNotIn("topic-index", layout)
        self.assertNotIn("directions-nav.html", layout)
        self.assertLess(layout.index('id="main-block"'), layout.index('id="issue-visuals"'))
        self.assertLess(layout.index('id="additional"'), layout.index('id="issue-visuals"'))
        self.assertLess(layout.index('id="issue-visuals"'), layout.index('id="checkpoints"'))
        self.assertIn("<details", layout)
        self.assertIn("issue-visuals-body", layout)

    def test_story_card_has_stable_anchor_and_topic_tokens(self) -> None:
        card = template("story-card.html")
        self.assertIn('id="{{ story.id }}"', card)
        self.assertIn('data-event-id="{{ story.id }}"', card)
        self.assertIn('data-topics="', card)
        self.assertIn("story.topics | join: ' '", card)
        self.assertIn("story-topic--extra", card)
        self.assertIn("forloop.index0 > 0", card)

    def test_filter_has_counts_and_honest_empty_state(self) -> None:
        filter_html = template("topic-filter.html")
        self.assertIn('id="topic-all"', filter_html)
        self.assertIn('id="topic-{{ direction.id }}"', filter_html)
        self.assertIn('data-topic-filter="{{ direction.id }}"', filter_html)
        self.assertIn("direction.count", filter_html)
        self.assertIn("data-topic-status", filter_html)
        self.assertIn("data-topic-empty", filter_html)
        self.assertIn("нет материалов", filter_html)
        self.assertIn("<noscript>", filter_html)
        self.assertIn("aria-pressed", filter_html)
        self.assertIn("disabled", filter_html)

    def test_home_links_to_filter_sections_and_archive_page(self) -> None:
        index = (PROJECT_ROOT / "index.html").read_text(encoding="utf-8")
        self.assertIn('where_exp: "d", "d.preview != true"', index)
        self.assertIn("archive-item.html", index)
        self.assertIn("'/archive/' | relative_url", index)
        self.assertIn("directions-nav.html", index)

    def test_javascript_filters_without_duplicating_cards(self) -> None:
        script = (PROJECT_ROOT / "assets" / "js" / "site.js").read_text(encoding="utf-8")
        self.assertIn("data-topic-filter-group", script)
        self.assertIn(".story[data-event-id]", script)
        self.assertIn("data-topics", script)
        self.assertIn("card.hidden", script)
        self.assertIn("history.replaceState", script)
        self.assertIn("hashchange", script)
        self.assertIn("data-archive-select", script)


class ArchiveTemplateTest(unittest.TestCase):
    """Страница архива: хронология, дата, статус, число материалов, соседи."""

    def test_archive_page_exists_and_filters_previews(self) -> None:
        page = (ARCHIVE_DIR / "index.html").read_text(encoding="utf-8")
        self.assertIn("permalink: /archive/", page)
        self.assertIn("layout: default", page)
        self.assertIn('where_exp: "d", "d.preview != true"', page)
        self.assertIn("sort: \"path\" | reverse", page)
        self.assertIn("data-archive-select", page)
        self.assertIn("archive-item.html", page)
        self.assertIn("show_neighbors=true", page)
        self.assertIn("older=", page)
        self.assertIn("newer=", page)
        self.assertIn("<noscript>", page)

    def test_archive_item_uses_lead_title_status_and_optional_count(self) -> None:
        item = template("archive-item.html")
        self.assertIn('where: "role", "lead"', item)
        self.assertIn("issue.lead", item)
        self.assertIn("status.html", item)
        self.assertIn("issue.stats.materials", item)
        self.assertIn("plural.html", item)
        self.assertIn("archive-neighbor", item)
        self.assertIn("Более ранних выпусков нет", item)
        self.assertIn("Более новых выпусков нет", item)
        self.assertIn("Архивный выпуск", item)

    def test_production_config_excludes_tools_but_not_archive(self) -> None:
        config = yaml.safe_load((PROJECT_ROOT / "_config.yml").read_text(encoding="utf-8"))
        self.assertEqual(config["baseurl"], "/NewsDigest")
        for excluded in ("tools", "preview-src", "screenshots", "docs", "tests", "src", "config", "data"):
            self.assertIn(excluded, config["exclude"])
        self.assertNotIn("archive", config["exclude"])


class VisualPolishTest(unittest.TestCase):
    """Иллюстрации меньше, статистика ниже, палитра и сетки сохранены."""

    def test_illustration_is_smaller_than_content(self) -> None:
        css = (PROJECT_ROOT / "assets" / "css" / "main.css").read_text(encoding="utf-8")
        match = re.search(r"\.media--illustration img\s*\{([^}]*)\}", css)
        self.assertIsNotNone(match)
        self.assertIn("max-width: 18rem", match.group(1))
        self.assertIn("max-width: 14rem", css)

    def test_issue_visuals_are_collapsible(self) -> None:
        css = (PROJECT_ROOT / "assets" / "css" / "main.css").read_text(encoding="utf-8")
        self.assertIn(".issue-visuals", css)
        self.assertIn(".issue-visuals-summary", css)
        self.assertIn(".issue-visuals-body", css)

    def test_filter_styles_and_hidden_attribute(self) -> None:
        css = (PROJECT_ROOT / "assets" / "css" / "main.css").read_text(encoding="utf-8")
        self.assertIn("[hidden]", css)
        self.assertIn("display: none !important", css)
        self.assertIn(".topic-filter", css)
        self.assertIn(".story-topic--extra", css)
        self.assertIn(".archive-neighbor", css)

    def test_grid_themes_and_palette_are_unchanged(self) -> None:
        css = (PROJECT_ROOT / "assets" / "css" / "main.css").read_text(encoding="utf-8")
        self.assertIn(".stories--main", css)
        self.assertIn('.stories--main[data-count="3"]', css)
        self.assertIn('[data-theme="light"]', css)
        for token in ("--bg: #101318", "--surface: #1a202a", "--line: #303742", "--accent: #63a9ff"):
            self.assertIn(token, css)
        self.assertIn("--viz-1", css)


# ----------------------------------------------------------------------
# 4. Реальный эксперимент 3.4.5
# ----------------------------------------------------------------------


@unittest.skipUnless(
    (EXPERIMENT / "edition.json").exists() and (EXPERIMENT / "evidence.json").exists(),
    "артефакты эксперимента 3.4.5 недоступны",
)
class Experiment45Test(unittest.TestCase):
    """Дополнительные метки реального выпуска доходят до навигации."""

    @classmethod
    def setUpClass(cls) -> None:
        sys.path.insert(0, str(PROJECT_ROOT / "tools" / "preview"))
        import make_issues  # noqa: PLC0415 — локальный инструмент проверки

        cls.make_issues = make_issues
        cls.edition = json.loads((EXPERIMENT / "edition.json").read_text(encoding="utf-8"))
        cls.evidence = json.loads((EXPERIMENT / "evidence.json").read_text(encoding="utf-8"))
        cls.issue = make_issues._issue(cls.edition)
        cls.registry = make_issues._registry(cls.evidence)
        cls.topics = secondary_topics_from_evidence(cls.evidence)
        cls.metadata = build_issue_metadata(
            cls.issue,
            cls.registry,
            outlets=make_issues._outlet_names(),
            secondary_topics=cls.topics,
        )

    def test_real_secondary_topics_are_present(self) -> None:
        self.assertEqual(len(self.topics), 23)
        self.assertGreaterEqual(
            sum(1 for values in self.topics.values() if values),
            20,
        )

    def test_counts_do_not_duplicate_events(self) -> None:
        dirs = directions_by_id(self.metadata)
        self.assertEqual(len(self.metadata["events"]), 23)
        for direction in self.metadata["directions"]:
            self.assertEqual(len(direction["ids"]), len(set(direction["ids"])))
        self.assertEqual(dirs["tech"]["count"], 12)
        self.assertEqual(dirs["tech"]["primary_count"], 7)
        self.assertEqual(sum(item.get("primary_count", item["count"]) for item in self.metadata["directions"]), 23)
        self.assertEqual(self.metadata["stats"]["materials"], 23)

    def test_share_is_one_material_per_event(self) -> None:
        block = self.metadata["visuals"]
        share = next(chart for chart in block["charts"] if chart["kind"] == "share")
        self.assertEqual(sum(segment["value"] for segment in share["segments"]), 23)

    def test_rendered_front_matter_has_topics(self) -> None:
        from src.analytical_edition import render_issue_markdown

        markdown = render_issue_markdown(
            self.issue,
            self.registry,
            "2026-12-06",
            include_service_section=False,
            outlet_names=self.make_issues._outlet_names(),
            secondary_topics=self.topics,
        )
        end = markdown.index("\n---\n", 4)
        data = yaml.safe_load(markdown[4:end])
        self.assertEqual(data["publishing_schema"], 3)
        self.assertEqual(len(data["events"]), 23)
        self.assertEqual(sum(1 for event in data["events"] if event.get("topics")), 20)


# ----------------------------------------------------------------------
# 5. Локальная сборка (production и предпросмотр)
# ----------------------------------------------------------------------


@unittest.skipUnless(
    shutil.which("node")
    and (PROJECT_ROOT / "tools" / "preview" / "render.mjs").exists()
    and (PROJECT_ROOT / "tools" / "preview" / "node_modules" / "liquidjs").exists(),
    "локальный рендерер недоступен",
)
class RenderedSiteTest(unittest.TestCase):
    """Собранный сайт: предпросмотры не в архиве, ссылки и якоря на месте."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.root = PROJECT_ROOT / ".tmp-tests"
        cls.root.mkdir(parents=True, exist_ok=True)
        cls.temp = cls.root / "45-unittest"
        shutil.rmtree(cls.temp, ignore_errors=True)
        cls.temp.mkdir(parents=True, exist_ok=True)
        cls.prod = cls.temp / "prod"
        cls.preview = cls.temp / "preview"
        cls.baseurl = cls.temp / "baseurl"
        cls.baseurl_preview = cls.temp / "baseurl-preview"
        cls._render(cls.prod, [])
        cls._render(cls.baseurl, ["--baseurl", "/NewsDigest"])
        if PREVIEW_SRC.exists():
            cls._render(cls.preview, ["--include-preview"])
            cls._render(
                cls.baseurl_preview,
                ["--include-preview", "--baseurl", "/NewsDigest"],
            )

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.temp, ignore_errors=True)

    @classmethod
    def _render(cls, out: Path, extra: list[str]) -> None:
        result = subprocess.run(
            [
                "node",
                "tools/preview/render.mjs",
                "--out",
                str(out),
                *extra,
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(result.stderr or result.stdout)

    def _page(self, out: Path, relative: str) -> str:
        return (out / relative).read_text(encoding="utf-8")

    def test_production_has_no_preview_pages(self) -> None:
        files = [path.relative_to(self.prod).as_posix() for path in self.prod.rglob("*.html")]
        self.assertFalse([name for name in files if "preview-src" in name])
        self.assertTrue((self.prod / "archive" / "index.html").exists())

    def test_archive_page_is_reverse_chronological_and_legacy_safe(self) -> None:
        page = self._page(self.prod, "archive/index.html")
        dates = re.findall(
            r'<a class="archive-link" href="/archive/(2026-\d\d-\d\d)/digest.html">',
            page,
        )
        self.assertEqual(dates, ["2026-12-06", "2026-12-05", "2026-12-04", "2026-12-03"])
        self.assertEqual(page.count('<li class="archive-item">'), 4)
        self.assertNotIn("предпросмотр", page)
        self.assertIn("Radiant получила разрешение", page)
        self.assertIn("Архивный выпуск", page)
        self.assertIn("статус не указан", page)
        self.assertIn("Более ранних выпусков нет", page)
        self.assertIn("Более новых выпусков нет", page)
        self.assertEqual(page.count('data-archive-select'), 1)
        self.assertEqual(len(re.findall(r'<option value="/archive/2026-', page)), 4)

    def test_home_archive_excludes_previews(self) -> None:
        home = self._page(self.prod, "index.html")
        self.assertEqual(home.count('<li class="archive-item">'), 4)
        self.assertIn('href="/archive/"', home)
        self.assertNotIn("предпросмотр", home)

    def test_preview_issue_has_filter_and_stable_event_ids(self) -> None:
        if not PREVIEW_SRC.exists():
            self.skipTest("preview-src недоступен")
        page = self._page(self.preview, "preview-src/3.4.5-c-full/digest.html")
        self.assertEqual(page.count('class="topic-filter-button'), 9)
        self.assertIn('id="topic-all"', page)
        self.assertIn('id="topic-tech"', page)
        self.assertIn("Показаны все материалы: 23.", page)
        event_ids = re.findall(r'class="story[^"]*" id="(ev-[^"]+)"', page)
        self.assertEqual(len(event_ids), 23)
        self.assertEqual(len(event_ids), len(set(event_ids)))
        self.assertIn('data-topics="tech economy_global"', page)
        self.assertIn("story-topic--extra", page)
        self.assertNotIn("topic-index", page)
        self.assertLess(page.index('id="main-block"'), page.index('id="issue-visuals"'))
        self.assertLess(page.index('id="additional"'), page.index('id="issue-visuals"'))
        self.assertIn("Цифры выпуска", page)
        self.assertIn("details class=\"section issue-visuals\"", page)

    def test_legacy_issue_keeps_text_and_has_no_filter(self) -> None:
        page = self._page(self.prod, "archive/2026-12-04/digest.html")
        self.assertNotIn("data-topic-filter-group", page)
        self.assertIn('class="wrap digest"', page)
        self.assertIn("статус не указан", page)
        self.assertIn("NewsDigest", page)

    def test_baseurl_is_applied_to_navigation_and_assets(self) -> None:
        home = self._page(self.baseurl, "index.html")
        self.assertIn('href="/NewsDigest/assets/css/main.css"', home)
        self.assertIn('href="/NewsDigest/archive/"', home)
        if PREVIEW_SRC.exists():
            home_preview = self._page(self.baseurl_preview, "index.html")
            self.assertIn(
                'href="/NewsDigest/preview-src/3.4.5-c-full/digest.html#topic-tech"',
                home_preview,
            )
        archive = self._page(self.baseurl, "archive/index.html")
        self.assertIn('href="/NewsDigest/archive/2026-12-06/digest.html"', archive)


if __name__ == "__main__":
    unittest.main(verbosity=2)
