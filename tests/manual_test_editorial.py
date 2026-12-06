"""Офлайн-тест редакционного допуска ``src/editorial.py``.

Проверяются три требования пакета 1: фильтрация информационного шума,
межвыпускная дедупликация и допуск событий к публикации. Сеть и API не
используются: история берётся из сохранённого архива выпусков.

Запуск из корня проекта::

    python tests/manual_test_editorial.py
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import (  # noqa: E402
    _truncate_summary,
    build_front_matter,
    parse_response,
)
from src.editorial import (  # noqa: E402
    admit_events,
    choose_lead,
    clean_context,
    filter_noise,
    is_repeat,
    load_issue_history,
    noise_reason,
    url_key,
)
from src.publication import Publication, make_publication_id  # noqa: E402
from src.rss_collector import _normalize_link  # noqa: E402

ARCHIVE = PROJECT_ROOT / "archive"


def make_publication(
    title: str = "Заголовок",
    summary: str | None = "Краткое описание",
    link: str | None = None,
    source_id: str = "energy_today",
    tier: int = 3,
    reliability: str = "medium",
) -> Publication:
    """Публикация с заданными полями для проверок допуска."""
    resolved_link = link or f"https://example.org/{source_id}/{title}"
    return Publication(
        publication_id=make_publication_id(
            source_id, _normalize_link(resolved_link)
        ),
        source_id=source_id,
        source_name="Источник",
        feed_url="https://example.org/feed",
        independence_group=source_id,
        dedupe_group=source_id,
        topics=["energy"],
        tier=tier,
        reliability=reliability,
        title=title,
        link=resolved_link,
        normalized_link=_normalize_link(resolved_link),
        summary=summary,
        published="2026-12-06T00:00:00Z",
        collected_at="2026-12-06T00:00:00Z",
    )


def make_event(
    publication_ids: list[str],
    *,
    title: str = "Заголовок события",
    fact: str = "Факт события.",
    context: str = "Контекст события.",
    significance: str = "Значимость события.",
    confidence: str = "medium",
    topic: str = "energy",
) -> dict:
    """Событие в формате ответа модели."""
    return {
        "title": title,
        "publication_ids": publication_ids,
        "fact": fact,
        "context": context,
        "significance": significance,
        "topic": topic,
        "confidence": confidence,
    }


class NoiseTest(unittest.TestCase):
    """Информационный шум отбрасывается независимо от источника."""

    def test_commemorative_coin_is_noise(self) -> None:
        """Памятная монета Банка России — шум."""
        coin = make_publication(
            title="Банк России выпускает памятную серебряную монету «Фигурное катание»",
            summary="Монета номиналом 3 рубля серии «Российский спорт».",
            source_id="cbr_press",
            tier=1,
            reliability="high",
        )
        self.assertEqual(noise_reason(coin), "памятная монета")

    def test_single_user_story_is_noise(self) -> None:
        """Единичная история пользователя Reddit — шум."""
        anecdote = make_publication(
            title="ИИ Claude диагностировал неисправность автомобиля по аудиозаписи",
            summary="Пользователь Reddit под ником poetry_in_shm записал двухминутное аудио.",
        )
        self.assertEqual(
            noise_reason(anecdote), "единичный пользовательский случай"
        )

    def test_advertising_is_noise(self) -> None:
        """Рекламный материал с промокодом — шум."""
        advert = make_publication(
            title="Рекламный пост: скидка на подписку",
            summary="Промокод NEWS20 действует до конца недели.",
        )
        self.assertEqual(noise_reason(advert), "реклама")

    def test_significant_publication_is_kept(self) -> None:
        """Значимая публикация шумом не считается."""
        significant = make_publication(
            title="Макрон анонсировал строительство восьми реакторов EPR2",
            summary="Президент Франции объявит о новых блоках через несколько дней.",
        )
        self.assertIsNone(noise_reason(significant))

    def test_financial_selloff_is_not_retail_promo(self) -> None:
        """«Распродажа активов» на рынке — значимое событие, а не шум."""
        selloff = make_publication(
            title="Распродажа активов на развивающихся рынках усилилась",
            summary="Инвесторы вывели средства из фондов третью неделю подряд.",
        )
        self.assertIsNone(noise_reason(selloff))

    def test_reddit_company_news_is_not_user_story(self) -> None:
        """Новость о самой платформе Reddit не считается историей пользователя."""
        company = make_publication(
            title="Reddit подал иск против разработчика скраперов",
            summary="Платформа требует прекратить массовую выгрузку данных.",
            source_id="tech_news",
        )
        self.assertIsNone(noise_reason(company))

    def test_filter_noise_counts_reasons(self) -> None:
        """Счётчик отброшенных публикаций группируется по причинам."""
        publications = [
            make_publication(title="Нормальная новость"),
            make_publication(title="Памятная монета «Спорт»"),
        ]
        kept, dropped = filter_noise(publications)

        self.assertEqual(len(kept), 1)
        self.assertEqual(dropped, {"памятная монета": 1})


class RepeatTest(unittest.TestCase):
    """Межвыпускные повторы определяются без обращения к модели."""

    def setUp(self) -> None:
        self.assertEqual(
            ARCHIVE.is_dir(),
            True,
            "для теста нужен каталог archive с выпусками",
        )

    def test_germany_renewables_repeat_05_to_06(self) -> None:
        """Проверочный пример: доля ВИЭ Германии в выпусках 05.12 и 06.12.

        Выпуски 05.12 и 06.12 есть в origin, но не в локальной рабочей
        копии, поэтому выпуск 05.12 воспроизводится фикстурой с реальным
        текстом события и ссылкой.
        """
        digest_05 = (
            "# NewsDigest — 2026-12-05\n\n"
            "## Энергетика\n\n"
            "### В Германии доля ВИЭ в производстве электроэнергии "
            "достигла рекордных 65,4%\n\n"
            "**Факт.** В третьем квартале доля возобновляемой энергии "
            "в производстве электроэнергии в Германии достигла рекордного "
            "уровня — 65,4%.\n\n"
            "Источники:\n"
            "- [Energy Today](https://energytoday.pro/novosti-rynka/"
            "v-germanii-2-3-elektroenergii-iz-vie-i-rekordnye-czeny-na-"
            "elektroenergiyu) — 04.12.2026 10:28 UTC\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            issue = Path(directory) / "2026-12-05"
            issue.mkdir()
            (issue / "digest.md").write_text(digest_05, encoding="utf-8")
            history = load_issue_history(directory, "2026-12-06")

        self.assertTrue(history)

        event = make_event(
            ["p1"],
            title=(
                "Доля ВИЭ в производстве электроэнергии Германии достигла "
                "рекордных 65,4% в третьем квартале"
            ),
            fact="Доля возобновляемой энергии достигла 65,4%.",
        )
        publications = {
            "p1": make_publication(
                title="В Германии 2/3 электроэнергии из ВИЭ",
                link=(
                    "https://energytoday.pro/novosti-rynka/"
                    "v-germanii-2-3-elektroenergii-iz-vie-i-rekordnye-"
                    "czeny-na-elektroenergiyu"
                ),
            )
        }

        self.assertIsNotNone(is_repeat(event, publications, history))

    def test_new_numbers_are_development_not_repeat(self) -> None:
        """Новые числа означают развитие сюжета, а не повтор."""
        history = load_issue_history(ARCHIVE, "2026-12-06")
        event = make_event(
            ["p1"],
            title="Доля ВИЭ в производстве электроэнергии Германии достигла 72,1%",
            fact="В четвёртом квартале доля достигла 72,1%.",
        )
        publications = {
            "p1": make_publication(
                title="Новый отчёт о доле ВИЭ",
                link="https://energytoday.pro/novosti-rynka/new-report-2026",
            )
        }

        self.assertIsNone(is_repeat(event, publications, history))

    def test_same_company_is_not_automatic_repeat(self) -> None:
        """Совпадение компании и темы не исключает новое событие."""
        history = load_issue_history(ARCHIVE, "2026-12-06")
        event = make_event(
            ["p1"],
            title="Hyundai Engineering подписала контракт на зарядные станции в США",
            fact="Компания выиграла контракт на 500 станций.",
            topic="auto",
        )
        publications = {
            "p1": make_publication(
                title="Hyundai Engineering expands to the US",
                link="https://example.org/hyundai-us-contract",
            )
        }

        self.assertIsNone(is_repeat(event, publications, history))

    def test_cbr_press_release_repeat_03_to_04(self) -> None:
        """Повтор пресс-релиза Банка России между 03.12 и 04.12."""
        history = load_issue_history(ARCHIVE, "2026-12-04")
        event = make_event(
            ["p1"],
            title="Банк России возобновляет месячные аукционы репо",
            fact="Аукционы пройдут 7 декабря и 11 января.",
            topic="economy",
        )
        publications = {
            "p1": make_publication(
                title="Аукционы репо",
                link="https://www.cbr.ru/press/PR?file=639318226199861438DKP.htm",
                source_id="cbr_press",
                tier=1,
                reliability="high",
            )
        }

        self.assertIsNotNone(is_repeat(event, publications, history))

    def test_url_key_ignores_tracking(self) -> None:
        """Трекинговые параметры не мешают сравнению ссылок."""
        self.assertEqual(
            url_key("https://Example.org/news/?utm_source=rss&id=7#top"),
            url_key("https://example.org/news?id=7"),
        )


class AdmissionTest(unittest.TestCase):
    """Допуск событий: значимость, контекст, выбор ведущего."""

    def setUp(self) -> None:
        self.publication = make_publication(title="Значимое событие")
        self.by_id = {self.publication.publication_id: self.publication}

    def test_undefined_significance_is_dropped(self) -> None:
        """Событие с неустановленной значимостью не публикуется."""
        event = make_event(
            [self.publication.publication_id],
            significance="Значимость не определена.",
        )
        kept, dropped = admit_events([event], self.by_id)

        self.assertEqual(kept, [])
        self.assertEqual(dropped[0][1], "значимость не определена")

    def test_coin_event_is_dropped_as_noise(self) -> None:
        """Проверочный пример: памятная монета Банка России из выпуска 06.12."""
        event = make_event(
            [],
            title=(
                "Банк России выпускает памятную серебряную монету "
                "«Фигурное катание»"
            ),
            fact=(
                "Банк России 7 декабря 2026 года выпускает памятную "
                "серебряную монету номиналом 3 рубля."
            ),
            significance="Значимость не определена.",
            topic="other",
        )
        kept, dropped = admit_events([event], {})

        self.assertEqual(kept, [])
        self.assertIn("информационный шум", dropped[0][1])

    def test_user_story_event_is_dropped_as_noise(self) -> None:
        """Проверочный пример: единичный случай с ИИ-диагностикой из 06.12."""
        event = make_event(
            [],
            title=(
                "ИИ Claude диагностировал неисправность автомобиля "
                "по двухминутной аудиозаписи"
            ),
            fact=(
                "Пользователь Reddit под ником poetry_in_shm записал "
                "аудио и выяснил причину гула с помощью ИИ."
            ),
            significance="Случай демонстрирует применение ИИ.",
            topic="auto",
        )
        kept, dropped = admit_events([event], {})

        self.assertEqual(kept, [])
        self.assertIn("информационный шум", dropped[0][1])

    def test_context_template_is_stripped(self) -> None:
        """Шаблонный контекст убирается, событие остаётся."""
        event = make_event(
            [self.publication.publication_id],
            context="Контекст не установлен: данных о рынке нет.",
        )
        kept, dropped = admit_events([event], self.by_id)

        self.assertEqual(dropped, [])
        self.assertEqual(kept[0]["context"], "данных о рынке нет." )

    def test_clean_context_returns_empty_for_template_only(self) -> None:
        """Один шаблон без продолжения даёт пустой контекст."""
        self.assertEqual(clean_context("Контекст не установлен."), "")
        self.assertEqual(clean_context(None), "")

    def test_lead_skips_low_confidence_event(self) -> None:
        """Ведущим не становится событие с низкой уверенностью."""
        events = [
            make_event(["p1"], confidence="low"),
            make_event(["p2"], confidence="medium"),
        ]

        self.assertEqual(choose_lead(events), 1)

    def test_no_lead_when_nothing_qualifies(self) -> None:
        """Если подходящих событий нет, ведущий не назначается."""
        events = [make_event(["p1"], confidence="low")]
        self.assertIsNone(choose_lead(events))

    def test_front_matter_without_lead(self) -> None:
        """Выпуск без ведущего события остаётся валидным."""
        events = [
            make_event(["p1"], title="Первое", confidence="low"),
            make_event(["p2"], title="Второе", confidence="low"),
        ]
        block = build_front_matter("2026-12-06", events, lead_index=None)

        self.assertIn("lead: null", block)
        self.assertIn("- title: Второе", block)

    def test_empty_events_are_admissible(self) -> None:
        """Пустой ответ модели — штатный случай, а не ошибка разбора."""
        self.assertEqual(parse_response('{"events": []}', set()), [])

    def test_empty_context_is_accepted(self) -> None:
        """Пустой контекст допустим: краткая новость выходит без него."""
        raw = (
            '{"events": [{"title": "T", "publication_ids": ["p1"], '
            '"fact": "F", "context": "", "significance": "S"}]}'
        )
        events = parse_response(raw, {"p1"})

        self.assertEqual(events[0]["context"], "")


class AnnotationTest(unittest.TestCase):
    """Аннотации главной страницы не обрывают предложения."""

    def test_first_sentence_within_limit(self) -> None:
        """Анонс берёт первое законченное предложение."""
        fact = (
            "В третьем квартале доля ВИЭ в производстве электроэнергии "
            "достигла рекордного уровня — 65,4%. "
            "Публикация также упоминает рекордные цены на электроэнергию, "
            "но не приводит причин роста и не оценивает влияние на "
            "потребителей и промышленность."
        )
        summary = _truncate_summary(fact)

        self.assertGreater(len(fact), 180)
        self.assertEqual(
            summary,
            "В третьем квартале доля ВИЭ в производстве электроэнергии "
            "достигла рекордного уровня — 65,4%.",
        )

    def test_long_sentence_is_cut_with_ellipsis(self) -> None:
        """Слишком длинное предложение режется по слову и завершается многоточием."""
        fact = "слово " * 60
        summary = _truncate_summary(fact)

        self.assertLessEqual(len(summary), 180)
        self.assertTrue(summary.endswith("…"))
        self.assertFalse(summary[:-1].rstrip().endswith("слов"))

    def test_short_text_is_not_changed(self) -> None:
        """Короткий текст возвращается полностью."""
        self.assertEqual(_truncate_summary("Коротко."), "Коротко.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
