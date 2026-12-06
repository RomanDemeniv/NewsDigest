"""Офлайн-тест тематической матрицы ``src/themes.py``.

Проверяются восемь направлений политики, чтение старых кодов и отображение.
Сети и файлов нет.

Запуск из корня проекта::

    python tests/manual_test_themes.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.themes import (  # noqa: E402
    LEGACY_TOPICS,
    NEW_TO_LEGACY,
    OTHER_TOPIC,
    TOPIC_CODES,
    TOPIC_LABELS,
    directions,
    ensure_directions,
    is_known_topic,
    is_legacy_topic,
    is_new_topic,
    label_for,
    primary_direction,
)


class TopicCodesTest(unittest.TestCase):
    """Новая схема и её порядок."""

    def test_eight_codes_in_policy_order(self) -> None:
        """Восемь направлений идут в порядке EDITORIAL_POLICY.md (5.1)."""
        self.assertEqual(
            TOPIC_CODES,
            (
                "oil_gas",
                "economy_ru",
                "economy_global",
                "energy",
                "tech",
                "gadgets",
                "auto",
                "gaming",
            ),
        )
        self.assertEqual(len(TOPIC_CODES), 8)

    def test_every_code_has_a_label(self) -> None:
        """У каждого направления и ``other`` есть название."""
        for code in TOPIC_CODES + (OTHER_TOPIC,):
            with self.subTest(code=code):
                self.assertTrue(TOPIC_LABELS[code])

    def test_old_economy_and_tech_are_not_new_codes(self) -> None:
        """Старые коды не входят в новую схему."""
        self.assertNotIn("economy", TOPIC_CODES)
        self.assertIn("economy", LEGACY_TOPICS)
        self.assertTrue(is_legacy_topic("tech") is False)
        self.assertTrue(is_new_topic("tech"))


class LegacyReadingTest(unittest.TestCase):
    """Старые архивы читаются без догадок о содержании."""

    def test_ambiguous_economy_expands_to_both(self) -> None:
        """``economy`` покрывает и российскую, и мировую экономику."""
        self.assertEqual(directions("economy"), ("economy_ru", "economy_global"))

    def test_old_tech_is_read_as_new_tech(self) -> None:
        """``tech`` общий для схем: он читается как технологии, не как три темы."""
        self.assertEqual(directions("tech"), ("tech",))
        # Широкое старое значение остаётся описанным явно — для архивов.
        from src.themes import LEGACY_ALIASES

        self.assertEqual(
            LEGACY_ALIASES["tech"], ("tech", "gadgets", "gaming")
        )

    def test_unambiguous_codes_expand_to_themselves(self) -> None:
        """Нефть, энергетика и авто не меняют смысла."""
        for code in ("oil_gas", "energy", "auto"):
            with self.subTest(code=code):
                self.assertEqual(directions(code), (code,))

    def test_new_code_expands_to_itself(self) -> None:
        """Новый код читается однозначно."""
        self.assertEqual(directions("gadgets"), ("gadgets",))
        self.assertEqual(directions("GADGETS"), ("gadgets",))

    def test_other_and_unknown_have_no_directions(self) -> None:
        """``other`` и мусор не занимают направлений."""
        for value in ("other", "", None, 5, "weather"):
            with self.subTest(value=value):
                self.assertEqual(directions(value), ())
                self.assertIsNone(primary_direction(value))

    def test_primary_direction_is_first(self) -> None:
        """Основное направление — первое по порядку политики."""
        self.assertEqual(primary_direction("economy"), "economy_ru")
        self.assertEqual(primary_direction("tech"), "tech")

    def test_ensure_directions_orders_and_deduplicates(self) -> None:
        """Набор кодов даёт упорядоченные уникальные направления."""
        resolved = ensure_directions(["tech", "economy", "tech", "unknown"])

        self.assertEqual(
            resolved, ("economy_ru", "economy_global", "tech")
        )

    def test_known_and_unknown(self) -> None:
        """Известность кода различает старую схему, новую и мусор."""
        self.assertTrue(is_known_topic("economy"))
        self.assertTrue(is_known_topic("gaming"))
        self.assertTrue(is_known_topic(OTHER_TOPIC))
        self.assertFalse(is_known_topic("weather"))

    def test_new_to_legacy_is_many_to_one(self) -> None:
        """Обратное отображение сохраняет старую схему."""
        self.assertEqual(NEW_TO_LEGACY["economy_ru"], "economy")
        self.assertEqual(NEW_TO_LEGACY["economy_global"], "economy")
        self.assertEqual(NEW_TO_LEGACY["gadgets"], "tech")
        self.assertEqual(NEW_TO_LEGACY["gaming"], "tech")
        self.assertEqual(NEW_TO_LEGACY["oil_gas"], "oil_gas")

    def test_labels_for_old_and_new(self) -> None:
        """Старый код отображается своим названием, новый — своим."""
        self.assertEqual(label_for("economy"), "Экономика")
        self.assertEqual(label_for("economy_ru"), "Экономика России")
        self.assertEqual(label_for("unknown"), "Прочее")


if __name__ == "__main__":
    unittest.main(verbosity=2)
