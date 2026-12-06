"""Офлайн-тест узких исключений неновостных страниц ``src/search_filter.py``.

Проверяется, что правила срабатывают по адресу и не исключают значимые
новости из-за одного слова. Сети нет.

Запуск из корня проекта::

    python tests/manual_test_search_filter.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.search_filter import (  # noqa: E402
    NON_NEWS_RULES,
    RULE_LABELS,
    exclusion_reason,
    exclusion_rule,
)


class RulePositiveTest(unittest.TestCase):
    """Каждая причина срабатывает на своём примере."""

    def test_vacancy_boards(self) -> None:
        """Вакансия определяется площадкой или адресом и текстом."""
        cases = (
            (
                "https://applytop.com/job/sales-manager-germany",
                "Sales Manager Germany at Volkswagen AG | ApplyTOP",
                "",
            ),
            (
                "https://ev.careers/jobs/851245606-program-manager-semi-charging",
                "Program Manager, Semi Charging",
                "",
            ),
            (
                "https://example.org/vacancies/123",
                "Инженер-нефтяник",
                "Вакансия, зарплата от 200 000 ₽",
            ),
        )
        for url, title, text in cases:
            with self.subTest(url=url):
                self.assertEqual(exclusion_reason(url, title, text), "vacancy")

    def test_company_profiles(self) -> None:
        """Профиль компании — страница ``/profile`` или ``/company/`` с текстом."""
        self.assertEqual(
            exclusion_reason(
                "https://finance.yahoo.com/quote/BEEM/profile/",
                "Beam Global (BEEM) Company Profile & Facts",
                "",
            ),
            "company_profile",
        )
        self.assertEqual(
            exclusion_reason(
                "https://example.org/company/beam-global",
                "Beam Global",
                "Профиль компании: штаб-квартира и рыночная капитализация",
            ),
            "company_profile",
        )

    def test_home_pages(self) -> None:
        """Корень сайта, корневой index-файл и корень локали — не новость."""
        for url in (
            "https://example.org/",
            "https://example.org",
            "https://example.org/index.html",
            "https://example.org/en",
            "https://example.org/en/index.html",
        ):
            with self.subTest(url=url):
                self.assertEqual(exclusion_reason(url, "Example", ""), "homepage")

    def test_index_html_inside_article_path_is_not_homepage(self) -> None:
        """``index.html`` в конце длинного пути — страница статьи."""
        self.assertIsNone(
            exclusion_reason(
                "https://www.tweaktown.com/news/115123/"
                "graphics-card-shipments-fall/index.html",
                "Graphics card shipments fall 9.9% in Q3 2026",
                "AMD gains market share from NVIDIA.",
            )
        )

    def test_product_catalogs(self) -> None:
        """Товарный каталог — сегмент каталога и товарный признак."""
        cases = (
            "https://shop.example.org/catalog/smartfony",
            "https://example.org/products/smartphone-x",
        )
        for url in cases:
            with self.subTest(url=url):
                self.assertEqual(
                    exclusion_reason(url, "Каталог товаров", "Цены и скидки"),
                    "catalog",
                )

    def test_comment_pages(self) -> None:
        """Страница комментариев — только когда путь ею заканчивается."""
        self.assertEqual(
            exclusion_reason(
                "https://161.ru/text/auto/2026/12/04/76809118/comments/",
                "Презентация Lada Azimut - обсуждение новости",
                "",
            ),
            "comments",
        )

    def test_advertising_roundups(self) -> None:
        """Рекламная подборка — рекламный адрес или заголовок с ценой."""
        self.assertEqual(
            exclusion_reason(
                "https://example.org/promo/best-deals",
                "Лучшие смартфоны",
                "Скидки и промокоды недели",
            ),
            "advertising",
        )
        self.assertEqual(
            exclusion_reason(
                "https://example.org/news/2026/12/best-gadgets",
                "Лучшие смартфоны зимы",
                "Купить со скидкой и промокодом",
            ),
            "advertising",
        )

    def test_reference_hubs(self) -> None:
        """Справочный хаб и тег-страница — навигация, а не новость."""
        self.assertEqual(
            exclusion_reason(
                "https://economictimes.indiatimes.com/topic/jsw-car-launch",
                "jsw car launch: Latest News & Videos",
                "",
            ),
            "reference_hub",
        )

    def test_rule_labels_cover_all_rules(self) -> None:
        """У каждого правила есть название для отчёта."""
        self.assertEqual({rule.code for rule in NON_NEWS_RULES}, set(RULE_LABELS))
        for rule in NON_NEWS_RULES:
            with self.subTest(code=rule.code):
                self.assertTrue(rule.label)

    def test_rule_object_exposes_label(self) -> None:
        """Функция возвращает правило, а не только код."""
        rule = exclusion_rule("https://example.org/")

        self.assertIsNotNone(rule)
        assert rule is not None
        self.assertEqual(rule.code, "homepage")
        self.assertEqual(rule.label, "главная страница")


class RuleNegativeTest(unittest.TestCase):
    """Значимые новости не исключаются по одному слову."""

    def test_keyword_in_article_is_not_excluded(self) -> None:
        """Слова вакансии, каталога и рекламы в статье не решают дело."""
        cases = (
            (
                "https://example.org/news/oil-company-cuts-jobs",
                "Нефтяная компания сокращает вакансии на фоне сделки",
                "Сокращение вакансий и рабочих мест в отрасли.",
            ),
            (
                "https://example.org/news/2026/12/apple-products-launch",
                "Apple представила новые продукты",
                "Цены и характеристики новинок.",
            ),
            (
                "https://example.org/news/2026/12/oil-market-review",
                "Обзор нефтяного рынка",
                "Аналитики обсуждают скидки на российскую нефть.",
            ),
        )
        for url, title, text in cases:
            with self.subTest(url=url):
                self.assertIsNone(exclusion_reason(url, title, text))

    def test_comment_section_in_middle_is_not_a_comment_page(self) -> None:
        """Рубрика ``comments`` в середине пути — аналитика."""
        self.assertIsNone(
            exclusion_reason(
                "https://www.rzd-partner.ru/other/comments/"
                "promyshlennost-na-poroge-2027-goda/",
                "Промышленность на пороге 2027 года",
                "",
            )
        )

    def test_comment_anchor_is_ignored(self) -> None:
        """Якорь ``#comments`` не входит в путь страницы."""
        self.assertIsNone(
            exclusion_reason(
                "https://gamemag.ru/news/202418/gran-turismo-7#comments",
                "Gran Turismo 7 стала самой продаваемой частью серии",
                "",
            )
        )

    def test_company_segment_without_profile_markers_is_news(self) -> None:
        """``/company/`` без признаков профиля может быть новостью."""
        self.assertIsNone(
            exclusion_reason(
                "https://example.org/company/gazprom/results",
                "Газпром отчитался о прибыли",
                "Выручка выросла на 5%.",
            )
        )

    def test_ordinary_article_urls(self) -> None:
        """Обычные статьи любых изданий остаются в пуле."""
        urls = (
            "https://www.reuters.com/business/energy/oil-prices-2026-12-04/",
            "https://belta.by/amp/economics/view/istoricheskij-rubezh-814117-2026/",
            "https://www.finmarket.ru/currency/news/6764497",
        )
        for url in urls:
            with self.subTest(url=url):
                self.assertIsNone(exclusion_reason(url, "Новость", "Описание"))

    def test_empty_url_is_not_excluded(self) -> None:
        """Пустой адрес не даёт правила: фильтр не угадывает."""
        self.assertIsNone(exclusion_reason(""))


if __name__ == "__main__":
    unittest.main(verbosity=2)
