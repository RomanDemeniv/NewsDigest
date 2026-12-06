"""Офлайн-проверка пакета 3.4.2 по сохранённым артефактам 3.4.1.

Тест не обращается к сети и не пересобирает пул. Он восстанавливает семь
уже допущенных материалов из ``.experiments/3.4.1/`` и повторно рендерит
выпуск прямым рендером 3.4.2. Это проверка полноты рендеринга и разрешения
ссылок EvidenceSource, а не повторное подтверждение достоверности.

Запуск из корня проекта::

    python tests/manual_test_package_3_4_2.py
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytical_edition import (  # noqa: E402
    build_source_registry,
    render_issue_markdown,
    validate_issue_rendering,
)

SCRIPT = PROJECT_ROOT / ".experiments" / "build_3_4_2.py"


def _load_builder():
    """Загрузить офлайн-сборщик 3.4.2 как модуль."""
    spec = importlib.util.spec_from_file_location(
        "build_3_4_2", SCRIPT
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Не удалось загрузить build_3_4_2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SavedArtifactsRenderTest(unittest.TestCase):
    """Семь допущенных материалов и их источники отображаются полностью."""

    @classmethod
    def setUpClass(cls) -> None:
        builder = _load_builder()
        cls.issue, cls.evidence = builder.load_issue()
        cls.registry = build_source_registry(cls.evidence)
        cls.markdown = render_issue_markdown(
            cls.issue, cls.evidence, "2026-12-06"
        )

    def test_all_seven_materials_are_rendered(self) -> None:
        self.assertEqual(len(self.issue.materials), 7)
        for material in self.issue.materials:
            self.assertIn(
                f"<!-- event: {material.event_id} -->", self.markdown
            )
        self.assertEqual(validate_issue_rendering(self.issue, self.markdown), [])

    def test_every_source_id_resolves_to_registry(self) -> None:
        source_ids = {
            source_id
            for material in self.issue.materials
            for source_id in material.source_ids
        }
        self.assertEqual(len(source_ids), 18)
        self.assertFalse(source_ids - set(self.registry))
        for source_id in source_ids:
            self.assertIn(self.registry[source_id].url, self.markdown)
        self.assertNotIn("источник не найден", self.markdown)

    def test_front_matter_is_jekyll_compatible(self) -> None:
        self.assertTrue(self.markdown.startswith("---\n"))
        self.assertIn("layout: digest", self.markdown)
        self.assertIn("title: NewsDigest — 2026-12-06", self.markdown)
        self.assertIn("lead:", self.markdown)
        self.assertIn("highlights:", self.markdown)
        self.assertIn("topics:", self.markdown)

    def test_forecast_keeps_modality(self) -> None:
        self.assertIn(
            "Ожидается, что ФРС и Банк Канады откроют серию повышений ставок",
            self.markdown,
        )
        self.assertNotIn(
            "### ФРС и Банк Канады открывают серию повышений ставок",
            self.markdown,
        )

    def test_day_picture_with_rejected_events_is_not_used(self) -> None:
        self.assertIsNone(self.issue.day_picture)
        self.assertIn("Картина дня не использована", self.markdown)

    def test_event_date_is_distinguished_from_publication_date(self) -> None:
        self.assertIn("_Событие: 29.11.2026_", self.markdown)
        self.assertIn("_Событие: 02.12.2026_", self.markdown)
        self.assertIn("04.12.2026 (дата без времени)", self.markdown)


if __name__ == "__main__":
    unittest.main(verbosity=2)
