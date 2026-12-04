"""Автономный офлайн-тест классификатора тем ``src/topic_classifier.py``.

Сеть не используется: проверяются правила на реальных и синтетических
заголовках, а также независимость от тем источника.

Запуск из корня проекта::

    python tests/manual_test_topic_classifier.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

# При прямом запуске файла корень проекта не попадает в sys.path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.publication import Publication  # noqa: E402
from src.topic_classifier import (  # noqa: E402
    CONFIDENT_MARGIN,
    CONFIDENT_SCORE,
    TopicHint,
    classify_publication,
    classify_text,
)


def make_publication(
    title: str,
    summary: str | None = None,
    topics: tuple[str, ...] = ("tech",),
    source_id: str = "test_source",
) -> Publication:
    """Публикация для проверки классификатора."""
    return Publication(
        publication_id="test-publication-id",
        source_id=source_id,
        source_name="Тестовый источник",
        feed_url="https://example.org/feed",
        independence_group=source_id,
        dedupe_group=source_id,
        topics=list(topics),
        tier=3,
        reliability="medium",
        title=title,
        link="https://example.org/news/1",
        normalized_link="https://example.org/news/1",
        summary=summary,
        published="2026-12-04T00:00:00Z",
        collected_at="2026-12-04T00:00:00Z",
    )


class TopicClassificationTest(unittest.TestCase):
    """Проверки правил и уровней уверенности."""

    def test_ev_from_energy_today_is_auto(self) -> None:
        """Электромобили от Energy Today — auto, а не oil_gas."""
        publication = make_publication(
            title=(
                "Электромобили впервые обогнали гибриды в продажах новых машин "
                "во Франции"
            ),
            topics=("oil_gas", "energy"),
            source_id="energy_today",
        )

        hint = classify_publication(publication)

        self.assertEqual(hint.topic, "auto")
        self.assertEqual(hint.confidence, "confident")

    def test_source_topics_do_not_influence(self) -> None:
        """Темы источника не участвуют в классификации."""
        with_topics = make_publication(
            title="Honda начнёт производство электромобиля в Индии",
            topics=("oil_gas", "energy"),
        )
        without_topics = make_publication(
            title="Honda начнёт производство электромобиля в Индии",
            topics=("tech",),
        )

        self.assertEqual(
            classify_publication(with_topics).topic,
            classify_publication(without_topics).topic,
        )
        self.assertEqual(classify_publication(with_topics).topic, "auto")

    def test_gas_production_is_oil_gas(self) -> None:
        """Добыча газа относится к нефтегазу."""
        hint = classify_text("Газпром увеличил добычу газа на 5%")

        self.assertEqual(hint.topic, "oil_gas")
        self.assertEqual(hint.confidence, "confident")

    def test_gas_generation_is_energy(self) -> None:
        """Газовая генерация — энергетика, а не нефтегаз."""
        hint = classify_text(
            "Natural gas generation set summer record as renewables gained "
            "market share"
        )

        self.assertEqual(hint.topic, "energy")
        self.assertEqual(hint.confidence, "confident")

    def test_smartphone_battery_is_tech(self) -> None:
        """Батарея в контексте телефона — технологии."""
        hint = classify_text(
            "BIS battery listing hints at upcoming Nothing Phone (5) models"
        )

        self.assertEqual(hint.topic, "tech")
        self.assertEqual(hint.confidence, "confident")

    def test_ev_battery_is_auto(self) -> None:
        """Батарея электромобиля — автопром."""
        hint = classify_text(
            "Новая батарея для электромобиля повысила запас хода"
        )

        self.assertEqual(hint.topic, "auto")
        self.assertEqual(hint.confidence, "confident")

    def test_industrial_storage_is_energy(self) -> None:
        """Промышленное накопление энергии — энергетика."""
        hint = classify_text(
            "Промышленная система накопления энергии на батареях"
        )

        self.assertEqual(hint.topic, "energy")
        self.assertEqual(hint.confidence, "confident")

    def test_unknown_news_is_other(self) -> None:
        """Новость без содержательных маркеров — other/unknown."""
        hint = classify_text(
            "Fatal gold mine flood exposes why Indonesia's crackdown is failing"
        )

        self.assertEqual(hint.topic, "other")
        self.assertEqual(hint.confidence, "unknown")
        self.assertFalse(hint.low_confidence)

    def test_weak_signal_is_uncertain(self) -> None:
        """Слабый сигнал даёт best guess с пометкой low_confidence."""
        hint = classify_text("Суд обязал Apple выплатить штраф")

        self.assertEqual(hint.topic, "tech")
        self.assertEqual(hint.confidence, "uncertain")
        self.assertTrue(hint.low_confidence)

    def test_scmp_politics_is_not_classified(self) -> None:
        """Политические и криминальные новости SCMP остаются other."""
        titles = (
            "Malaysia's king orders Anthony Loke to resume transport minister duties",
            "Thai mall shooting: gunman kills pregnant woman, injures boy",
            "Sara Duterte testifies on unexplained wealth in 'politicised' trial",
        )

        for title in titles:
            with self.subTest(title=title):
                hint = classify_text(title)
                self.assertEqual(hint.topic, "other")
                self.assertEqual(hint.confidence, "unknown")

    def test_energy_policy_is_energy(self) -> None:
        """Энергетическая политика и тарифы — энергетика."""
        hint = classify_text(
            "ЕС обсуждает энергетическую политику и тарифы на газ"
        )

        self.assertEqual(hint.topic, "energy")
        self.assertEqual(hint.confidence, "confident")

    def test_body_company_mention_does_not_classify(self) -> None:
        """Упоминание Google/Apple в summary не делает политику технологией."""
        hint = classify_text(
            "How Modi paired women's quotas with a map redraw in India to box in rivals",
            "Публикация упоминает Google, Apple и Microsoft в контексте выборов.",
        )

        self.assertEqual(hint.topic, "other")
        self.assertEqual(hint.confidence, "unknown")

    def test_generic_vehicle_word_does_not_classify(self) -> None:
        """Слово vehicle в криминальной сводке — не автопром."""
        hint = classify_text(
            "6 killed in Indonesia's Papua after arson attacks, clashes in Jayapura",
            "Police vehicles were seen near the scene, witnesses said.",
        )

        self.assertEqual(hint.topic, "other")
        self.assertEqual(hint.confidence, "unknown")

    def test_generic_english_space_does_not_classify(self) -> None:
        """Английское «space» в summary — не признак космической темы."""
        hint = classify_text(
            "How India's dream of great power taints relations with China",
            "Analysts say there is little space for compromise between the two sides.",
        )

        self.assertEqual(hint.topic, "other")
        self.assertEqual(hint.confidence, "unknown")

    def test_ai_in_title_is_tech(self) -> None:
        """«ИИ» в заголовке — достаточный сигнал технологий."""
        hint = classify_text(
            "Tencent представила ИИ для создания 3D-моделей с геометрией до 2 млн полигонов"
        )

        self.assertEqual(hint.topic, "tech")
        self.assertEqual(hint.confidence, "confident")

    def test_summary_is_used(self) -> None:
        """Сигнал в описании тоже учитывается."""
        hint = classify_text(
            "Новость дня",
            "Компания представила электромобиль с запасом хода 700 км",
        )

        self.assertEqual(hint.topic, "auto")
        self.assertTrue(hint.low_confidence)

    def test_single_strong_signal_is_confident(self) -> None:
        """Один сильный маркер (Tesla) достаточен для уверенной темы."""
        hint = classify_text("Tesla")

        self.assertEqual(hint.topic, "auto")
        self.assertEqual(hint.confidence, "confident")

    def test_confidence_constants(self) -> None:
        """Пороги уверенности зафиксированы и согласованы."""
        self.assertEqual(CONFIDENT_SCORE, 4)
        self.assertEqual(CONFIDENT_MARGIN, 2)

        hint = classify_text("Tesla")
        self.assertIsInstance(hint, TopicHint)
        self.assertGreaterEqual(hint.score, CONFIDENT_SCORE)
        self.assertGreaterEqual(hint.score - hint.second_score, CONFIDENT_MARGIN)


if __name__ == "__main__":
    unittest.main(verbosity=2)
