"""Автономный офлайн-тест детектора дубликатов ``src/duplicate_detector.py``.

Сеть не используется, объекты ``Publication`` создаются напрямую.
Ничего не сохраняется на диск.

Запуск из корня проекта::

    python tests/manual_test_duplicate_detector.py
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import asdict
from pathlib import Path

# При прямом запуске файла корень проекта не попадает в sys.path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.duplicate_detector import (  # noqa: E402
    KIND_EXACT,
    KIND_PROBABLE_COPY,
    KIND_SIMILAR,
    detect_duplicates,
)
from src.publication import Publication, make_publication_id  # noqa: E402


def make_publication(
    title: str,
    summary: str | None = None,
    link: str = "https://example.org/news/1",
    source_id: str = "src_a",
    independence_group: str | None = None,
    dedupe_group: str | None = None,
) -> Publication:
    """Публикация с полным набором полей для сравнения."""
    return Publication(
        publication_id=make_publication_id(source_id, link),
        source_id=source_id,
        source_name=f"Источник {source_id}",
        feed_url=f"https://example.org/{source_id}.xml",
        independence_group=independence_group or f"group_{source_id}",
        dedupe_group=dedupe_group or f"dedupe_{source_id}",
        topics=["tech"],
        tier=3,
        reliability="medium",
        title=title,
        link=link,
        normalized_link=link,
        summary=summary,
        published="2026-12-02T10:00:00Z",
        collected_at="2026-12-02T12:00:00Z",
    )


class DuplicateDetectorTest(unittest.TestCase):
    """Проверки обнаружения пар и осторожности выводов."""

    def test_exact_duplicate_by_link(self) -> None:
        """Одинаковая ссылка даёт точный дубликат."""
        left = make_publication("Запуск месторождения", source_id="src_a")
        right = make_publication("Совсем другой заголовок", source_id="src_b")

        pairs = detect_duplicates([left, right])

        self.assertEqual(len(pairs), 1)
        pair = pairs[0]
        self.assertEqual(pair.kind, KIND_EXACT)
        self.assertEqual(pair.score, 1.0)
        self.assertIn("same_normalized_link", pair.signals)
        self.assertEqual({pair.left_id, pair.right_id}, {left.publication_id, right.publication_id})
        self.assertIn("ссылка", pair.explanation)

    def test_exact_duplicate_ignores_language(self) -> None:
        """Точный дубликат находится даже при разных языках заголовков."""
        left = make_publication("Запуск месторождения", source_id="src_a")
        right = make_publication("Field launch", source_id="src_b")

        pairs = detect_duplicates([left, right])

        self.assertEqual([pair.kind for pair in pairs], [KIND_EXACT])

    def test_same_title_different_urls_is_probable_copy(self) -> None:
        """Одинаковый заголовок и разные URL — вероятная перепечатка."""
        title = "«Газпром» запустил новое месторождение в Якутии"
        left = make_publication(
            title,
            summary="Компания ввела объект в эксплуатацию.",
            link="https://example.org/a/1",
            source_id="src_a",
        )
        right = make_publication(
            title,
            summary="Введён в строй новый объект.",
            link="https://example.org/b/1",
            source_id="src_b",
        )

        pairs = detect_duplicates([left, right])

        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].kind, KIND_PROBABLE_COPY)
        self.assertGreaterEqual(pairs[0].score, 0.7)
        self.assertIn("перепечатка", pairs[0].explanation)

    def test_nearly_identical_texts_is_probable_copy(self) -> None:
        """Почти совпадающие заголовки и общий summary — перепечатка."""
        summary = "Компания сообщила о вводе объекта в эксплуатацию."
        left = make_publication(
            "Запущено месторождение в Якутии",
            summary=summary,
            link="https://example.org/a/2",
            source_id="src_a",
        )
        right = make_publication(
            "Запущено новое месторождение в Якутии",
            summary=summary,
            link="https://example.org/b/2",
            source_id="src_b",
        )

        pairs = detect_duplicates([left, right])

        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].kind, KIND_PROBABLE_COPY)

    def test_similar_titles_about_different_events(self) -> None:
        """Похожие заголовки с разными именами — не перепечатка."""
        left = make_publication(
            "На Ямале запущено крупное месторождение",
            link="https://example.org/a/3",
            source_id="src_a",
        )
        right = make_publication(
            "В Иране запущено крупное месторождение",
            link="https://example.org/b/3",
            source_id="src_b",
        )

        pairs = detect_duplicates([left, right])

        self.assertEqual(len(pairs), 1, "Пара должна быть найдена как похожая")
        self.assertNotEqual(
            pairs[0].kind,
            KIND_PROBABLE_COPY,
            "Разные названия не позволяют объявлять перепечатку",
        )
        self.assertEqual(pairs[0].kind, KIND_SIMILAR)
        self.assertIn("entities_conflict", pairs[0].signals)

    def test_numbers_conflict_demotes_pair(self) -> None:
        """Разные числа при похожей формулировке — не перепечатка."""
        left = make_publication(
            "Добыча выросла на 5% в 2026 году",
            link="https://example.org/a/4",
            source_id="src_a",
        )
        right = make_publication(
            "Добыча выросла на 12% в 2026 году",
            link="https://example.org/b/4",
            source_id="src_b",
        )

        pairs = detect_duplicates([left, right])

        self.assertEqual(len(pairs), 1)
        self.assertNotEqual(pairs[0].kind, KIND_PROBABLE_COPY)
        self.assertIn("numbers_conflict", pairs[0].signals)

    def test_only_common_words_is_not_enough(self) -> None:
        """Одно общее слово не делает публикации парой."""
        left = make_publication(
            "Рынок нефти вырос за неделю",
            link="https://example.org/a/5",
            source_id="src_a",
        )
        right = make_publication(
            "Рынок акций упал за день",
            link="https://example.org/b/5",
            source_id="src_b",
        )

        self.assertEqual(detect_duplicates([left, right]), [])

    def test_different_languages_are_not_compared(self) -> None:
        """Публикации на разных языках без общей ссылки не сравниваются."""
        left = make_publication(
            "СПГ 2026: новый завод",
            link="https://example.org/a/6",
            source_id="src_a",
        )
        right = make_publication(
            "LNG 2026 new plant",
            link="https://example.org/b/6",
            source_id="src_b",
        )

        self.assertEqual(detect_duplicates([left, right]), [])

    def test_empty_summaries_do_not_break_comparison(self) -> None:
        """Пустые summary не мешают сравнению заголовков."""
        title = "Запущено месторождение в Якутии"
        left = make_publication(
            title, summary=None, link="https://example.org/a/7", source_id="src_a"
        )
        right = make_publication(
            title, summary=None, link="https://example.org/b/7", source_id="src_b"
        )

        pairs = detect_duplicates([left, right])

        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].kind, KIND_PROBABLE_COPY)

    def test_unrelated_publications_produce_no_pairs(self) -> None:
        """Несвязанные публикации не дают ложных пар."""
        left = make_publication(
            "Курс рубля укрепился", link="https://example.org/a/8", source_id="src_a"
        )
        right = make_publication(
            "Представлен новый смартфон", link="https://example.org/b/8", source_id="src_b"
        )

        self.assertEqual(detect_duplicates([left, right]), [])

    # ------------------------------------------------------------------
    # Метаданные источников
    # ------------------------------------------------------------------

    def test_same_independence_group_is_only_a_signal(self) -> None:
        """Одна группа источников помечается, но не объединяет публикации."""
        title = "Запущено месторождение в Якутии"
        publications = [
            make_publication(
                title,
                link="https://example.org/a/9",
                source_id="eia_today",
                independence_group="eia",
                dedupe_group="eia_us_energy",
            ),
            make_publication(
                title,
                link="https://example.org/b/9",
                source_id="eia_press",
                independence_group="eia",
                dedupe_group="eia_us_energy",
            ),
        ]

        pairs = detect_duplicates(publications)

        self.assertEqual(len(pairs), 1)
        self.assertTrue(pairs[0].same_independence_group)
        self.assertTrue(pairs[0].same_dedupe_group)
        self.assertIn("same_independence_group", pairs[0].signals)
        self.assertEqual(
            len(publications), 2, "Публикации не должны объединяться или удаляться"
        )

    def test_same_group_alone_does_not_create_pair(self) -> None:
        """Общая группа при разных текстах не создаёт пару."""
        publications = [
            make_publication(
                "Курс рубля укрепился",
                link="https://example.org/a/10",
                source_id="eia_today",
                independence_group="eia",
            ),
            make_publication(
                "Представлен новый смартфон",
                link="https://example.org/b/10",
                source_id="eia_press",
                independence_group="eia",
            ),
        ]

        self.assertEqual(detect_duplicates(publications), [])

    def test_different_groups_are_marked(self) -> None:
        """Разные группы источников отражаются в признаках пары."""
        title = "Запущено месторождение в Якутии"
        publications = [
            make_publication(
                title,
                link="https://example.org/a/11",
                source_id="src_a",
                independence_group="group_a",
            ),
            make_publication(
                title,
                link="https://example.org/b/11",
                source_id="src_b",
                independence_group="group_b",
            ),
        ]

        pairs = detect_duplicates(publications)

        self.assertEqual(len(pairs), 1)
        self.assertFalse(pairs[0].same_independence_group)
        self.assertIn("different_independence_group", pairs[0].signals)

    # ------------------------------------------------------------------
    # Устойчивость
    # ------------------------------------------------------------------

    def test_detection_is_deterministic(self) -> None:
        """Повторный запуск на тех же данных даёт тот же результат."""
        publications = [
            make_publication(
                "Запущено месторождение в Якутии",
                link="https://example.org/a/12",
                source_id="src_a",
            ),
            make_publication(
                "Запущено месторождение в Якутии",
                link="https://example.org/b/12",
                source_id="src_b",
            ),
            make_publication(
                "Курс рубля укрепился",
                link="https://example.org/c/12",
                source_id="src_c",
            ),
        ]

        first = detect_duplicates(publications)
        second = detect_duplicates(publications)

        self.assertEqual(first, second)
        self.assertEqual(
            [(pair.left_id, pair.right_id) for pair in first],
            [(pair.left_id, pair.right_id) for pair in second],
        )

    def test_publications_are_not_modified(self) -> None:
        """Исходные публикации остаются неизменными."""
        left = make_publication(
            "Запущено месторождение в Якутии",
            summary="Описание",
            link="https://example.org/a/13",
            source_id="src_a",
        )
        right = make_publication(
            "Запущено месторождение в Якутии",
            link="https://example.org/b/13",
            source_id="src_b",
        )
        before = [asdict(left), asdict(right)]

        detect_duplicates([left, right])

        self.assertEqual([asdict(left), asdict(right)], before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
