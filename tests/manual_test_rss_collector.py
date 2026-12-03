"""Автономный офлайн-тест модуля ``src/rss_collector.py``.

Тест не обращается к интернету: внутренняя функция ``_fetch`` подменяется
заглушкой, которая возвращает заранее подготовленную RSS 2.0-ленту с тремя
записями. После завершения теста исходная ``_fetch`` восстанавливается,
поэтому модуль ``rss_collector.py`` остаётся неизменным.

Запуск из корня проекта::

    python tests/manual_test_rss_collector.py
"""

from __future__ import annotations

import re
import sys
import unittest
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path

# При прямом запуске файла (python tests/manual_test_rss_collector.py) корень
# проекта не попадает в sys.path автоматически — добавляем его вручную,
# иначе импорт пакета src завершится ошибкой ModuleNotFoundError.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import rss_collector  # noqa: E402  (импорт после правки sys.path)

# Адрес, который получит заглушка вместо реальной сети.
TEST_FEED_URL = "https://example.org/rss"

# Название ленты из <channel><title> — именно оно должно попасть в source,
# потому что у записей нет собственного элемента <source>.
EXPECTED_SOURCE = "Тестовая лента NewsDigest"

# Ожидаемый summary после удаления HTML-разметки.
EXPECTED_SUMMARY = "Краткое описание новости."

# Ожидаемая дата: 02.12.2026 10:30 по Москве (+03:00) = 07:30 UTC.
EXPECTED_PUBLISHED = "2026-12-02T07:30:00Z"

# Тестовая лента из трёх записей:
#   1) полноценная новость с HTML в описании и датой;
#   2) её дубль с той же ссылкой (должен быть отброшен);
#   3) запись без ссылки (должна быть отброшена).
SAMPLE_RSS = """<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0">
  <channel>
    <title>Тестовая лента NewsDigest</title>
    <link>https://example.org/</link>
    <description>Лента для офлайн-проверки RSS-сборщика</description>
    <item>
      <title>Пробная новость о нефти</title>
      <link>https://example.org/news/1</link>
      <pubDate>Wed, 02 Dec 2026 10:30:00 +0300</pubDate>
      <description><![CDATA[<p>Краткое <b>описание</b> новости.</p>]]></description>
    </item>
    <item>
      <title>Дубль первой новости</title>
      <link>https://example.org/news/1</link>
      <pubDate>Wed, 02 Dec 2026 10:31:00 +0300</pubDate>
      <description>Это дубль и он не должен попасть в результат.</description>
    </item>
    <item>
      <title>Запись без ссылки</title>
      <pubDate>Wed, 02 Dec 2026 10:32:00 +0300</pubDate>
      <description>У этой записи нет ссылки, поэтому она не нужна.</description>
    </item>
  </channel>
</rss>
""".encode("utf-8")

# Шаблон корректного значения collected_at: секунды UTC с суффиксом Z.
COLLECTED_AT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


class RssCollectorOfflineTest(unittest.TestCase):
    """Проверки сборщика без сети и без изменения кода модуля."""

    def setUp(self) -> None:
        """Запомнить настоящую ``_fetch`` и подменить её заглушкой."""
        self._original_fetch = rss_collector._fetch
        self.fetch_calls: list[str] = []

        def fake_fetch(url: str, timeout: float, client: object) -> bytes:
            """Вместо сети — всегда одна и та же встроенная лента."""
            self.fetch_calls.append(url)
            return SAMPLE_RSS

        rss_collector._fetch = fake_fetch  # type: ignore[assignment]

    def tearDown(self) -> None:
        """Обязательно вернуть исходную ``_fetch``, даже если тест упал."""
        rss_collector._fetch = self._original_fetch  # type: ignore[assignment]

    def _collect(self) -> list[rss_collector.NewsItem]:
        """Собрать ленту через подменённую сеть."""
        return rss_collector.collect_feed(TEST_FEED_URL)

    def _single_item(self) -> rss_collector.NewsItem:
        """Вернуть единственную ожидаемую новость, иначе — понятная ошибка."""
        items = self._collect()
        self.assertEqual(
            len(items),
            1,
            "Ожидалась ровно 1 новость, получено "
            f"{len(items)}. Разбор ленты содержит 3 записи: одна настоящая, "
            "один дубль по ссылке и одна запись без ссылки. Если записей "
            "больше одной, не работает дедупликация или фильтр обязательных "
            "полей в collect_feed().",
        )
        return items[0]

    # ------------------------------------------------------------------
    # Проверки из задания
    # ------------------------------------------------------------------

    def test_returns_exactly_one_news(self) -> None:
        """Дубль и запись без ссылки должны быть отброшены."""
        items = self._collect()
        self.assertEqual(
            len(items),
            1,
            f"Ожидалась 1 новость, получено {len(items)}. "
            "Проверьте: дубль с той же ссылкой не удаляется или запись "
            "без <link> проходит фильтр обязательных полей.",
        )
        self.assertEqual(
            self.fetch_calls,
            [TEST_FEED_URL],
            "Заглушка _fetch должна вызываться ровно один раз с адресом ленты. "
            f"Фактические вызовы: {self.fetch_calls}. Если вызовов нет — тест "
            "не подменил сетевую функцию и мог обратиться в интернет.",
        )

    def test_title_is_extracted(self) -> None:
        """Заголовок должен быть очищен от разметки и совпадать с лентой."""
        item = self._single_item()
        self.assertEqual(
            item.title,
            "Пробная новость о нефти",
            f"Заголовок извлечён неверно: {item.title!r}. Ожидалось "
            "'Пробная новость о нефти'.",
        )

    def test_link_is_preserved(self) -> None:
        """Ссылка должна остаться без изменений."""
        item = self._single_item()
        self.assertEqual(
            item.link,
            "https://example.org/news/1",
            f"Ссылка изменилась: {item.link!r}. Ожидалось "
            "'https://example.org/news/1'. Проверьте _extract_link() "
            "и _normalize_link().",
        )

    def test_html_removed_from_summary(self) -> None:
        """В summary не должно остаться HTML-тегов."""
        item = self._single_item()
        self.assertIsNotNone(
            item.summary,
            "Поле summary пустое. Разбор <description> или очистка HTML "
            "работают неверно.",
        )
        summary = item.summary or ""
        self.assertNotIn(
            "<",
            summary,
            f"В summary остался HTML-тег: {summary!r}. Очистка в _clean_text() "
            "не сработала.",
        )
        self.assertNotIn(
            ">",
            summary,
            f"В summary остался HTML-тег: {summary!r}. Очистка в _clean_text() "
            "не сработала.",
        )
        self.assertEqual(
            summary,
            EXPECTED_SUMMARY,
            f"Текст summary отличается: {summary!r}. Ожидалось "
            f"{EXPECTED_SUMMARY!r}.",
        )

    def test_published_converted_to_utc(self) -> None:
        """10:30 +03:00 должно стать 07:30 UTC в формате ISO 8601."""
        item = self._single_item()
        self.assertIsNotNone(
            item.published,
            "Дата публикации не извлеклась: published = None, хотя в ленте "
            "есть <pubDate>. Проверьте _to_iso_utc() и ключ published_parsed.",
        )
        self.assertEqual(
            item.published,
            EXPECTED_PUBLISHED,
            f"Дата приведена неверно: {item.published!r}. Ожидалось "
            f"{EXPECTED_PUBLISHED!r} (10:30 +03:00 = 07:30 UTC).",
        )

    def test_source_contains_feed_title(self) -> None:
        """Источник берётся из названия ленты, если у записи его нет."""
        item = self._single_item()
        self.assertIsNotNone(
            item.source,
            "Поле source пустое. Ожидалось название ленты из <channel><title>.",
        )
        self.assertEqual(
            item.source,
            EXPECTED_SOURCE,
            f"Источник определён неверно: {item.source!r}. Ожидалось "
            f"{EXPECTED_SOURCE!r} — название тестовой RSS-ленты.",
        )

    def test_collected_at_is_filled(self) -> None:
        """Время сбора должно быть заполнено и иметь вид ISO 8601 UTC."""
        item = self._single_item()
        self.assertTrue(
            item.collected_at,
            "Поле collected_at пустое — время сбора не проставилось.",
        )
        self.assertRegex(
            item.collected_at,
            COLLECTED_AT_RE,
            f"collected_at имеет неожиданный формат: {item.collected_at!r}. "
            "Ожидался ISO 8601 UTC, например 2026-12-02T19:30:00Z.",
        )

    # ------------------------------------------------------------------
    # Дополнительно: тип данных и защита от выхода в интернет
    # ------------------------------------------------------------------

    def test_sample_is_bytes(self) -> None:
        """Заглушка должна возвращать bytes — так же, как настоящая ``_fetch``."""
        self.assertIsInstance(
            SAMPLE_RSS,
            bytes,
            "SAMPLE_RSS должен быть bytes, ведь _fetch возвращает именно bytes. "
            f"Получен тип {type(SAMPLE_RSS).__name__}. Проверьте, что после "
            'закрывающих кавычек стоит .encode("utf-8").',
        )

    def test_network_is_replaced_by_stub(self) -> None:
        """Во время теста ``_fetch`` должна быть заглушкой, а не сетью."""
        self.assertIsNot(
            rss_collector._fetch,
            self._original_fetch,
            "Подмена _fetch не сработала: тест мог обратиться в интернет. "
            "Проверьте setUp().",
        )


# ----------------------------------------------------------------------
# Расширенные проверки: лимит, окно публикации, сортировка, ссылки, пакетный режим
# ----------------------------------------------------------------------

#: Фиксированное «сейчас» для всех проверок времени.
#: Без фиксированного now тесты зависели бы от даты запуска.
FIXED_NOW = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)

FEED_A = "https://example.org/rss"
FEED_B = "https://example.org/second-feed"


def _hours_ago(hours: float) -> datetime:
    """Момент времени за ``hours`` часов до FIXED_NOW."""
    return FIXED_NOW - timedelta(hours=hours)


def _rss_item(title: str, link: str | None, published: datetime | None) -> str:
    """Собрать одну запись ``<item>`` для тестовой ленты."""
    link_xml = f"<link>{link}</link>" if link else ""
    if published is None:
        date_xml = ""
    else:
        date_xml = f"<pubDate>{format_datetime(published)}</pubDate>"
    return f"<item><title>{title}</title>{link_xml}{date_xml}</item>"


def _build_rss(items: list[str], title: str = "Тестовая лента") -> bytes:
    """Собрать целиком RSS 2.0-ленту из готовых записей."""
    body = "".join(items)
    xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<rss version="2.0"><channel>'
        f"<title>{title}</title>"
        "<link>https://example.org/</link>"
        "<description>Лента для офлайн-проверок</description>"
        f"{body}"
        "</channel></rss>"
    )
    return xml.encode("utf-8")


class CollectorBehaviourTest(unittest.TestCase):
    """Проверки лимита, окна публикации, сортировки, ссылок и пакетного режима."""

    def setUp(self) -> None:
        """Подменить сеть маршрутизатором: адрес → заранее заданная лента."""
        self._original_fetch = rss_collector._fetch
        self.routes: dict[str, bytes | Exception] = {}
        self.calls: list[tuple[str, object]] = []

        def router(url: str, timeout: float, client: object) -> bytes:
            self.calls.append((url, client))
            if url not in self.routes:
                raise AssertionError(f"Тест не ожидал запрос к {url!r}")
            value = self.routes[url]
            if isinstance(value, Exception):
                raise value
            return value

        rss_collector._fetch = router  # type: ignore[assignment]

    def tearDown(self) -> None:
        """Вернуть исходную сетевую функцию."""
        rss_collector._fetch = self._original_fetch  # type: ignore[assignment]

    def serve(self, url: str, items: list[str], title: str = "Тестовая лента") -> str:
        """Положить готовую ленту по адресу и вернуть адрес."""
        self.routes[url] = _build_rss(items, title=title)
        return url

    def collect(self, url: str, **kwargs):
        """Собрать ленту с подменённой сетью."""
        return rss_collector.collect_feed(url, **kwargs)

    # ------------------------------------------------------------------
    # 1. Ограничение количества новостей
    # ------------------------------------------------------------------

    def test_max_entries_limits_result(self) -> None:
        """Лимит оставляет только самые свежие новости."""
        items = [
            _rss_item(f"Новость {i}", f"https://example.org/news/{i}", _hours_ago(i))
            for i in range(1, 6)
        ]
        self.serve(FEED_A, items)

        result = self.collect(FEED_A, max_entries=2, now=FIXED_NOW)

        self.assertEqual(
            len(result), 2, f"Лимит max_entries=2 должен оставить 2 новости, а не {len(result)}"
        )
        self.assertEqual(
            [item.title for item in result],
            ["Новость 1", "Новость 2"],
            "Лимит должен применяться после сортировки, то есть отрезать самые старые",
        )

    def test_default_limit_is_100(self) -> None:
        """По умолчанию из ленты берётся не больше 100 новостей."""
        items = [
            _rss_item(f"Новость {i}", f"https://example.org/p/{i}", _hours_ago(i))
            for i in range(1, 151)
        ]
        self.serve(FEED_A, items)

        result = self.collect(FEED_A, now=FIXED_NOW)

        self.assertEqual(
            len(result), 100, f"Без явного лимита ожидалось 100 новостей, получено {len(result)}"
        )

    def test_invalid_max_entries_rejected(self) -> None:
        """Ноль, отрицательные и нецелые значения должны давать ValueError."""
        self.serve(
            FEED_A,
            [_rss_item("Новость", "https://example.org/news/1", _hours_ago(1))],
        )
        for bad in (0, -1, -100, 1.5, "5", True, [1]):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    self.collect(FEED_A, max_entries=bad, now=FIXED_NOW)

    def test_invalid_max_entries_does_not_touch_network(self) -> None:
        """Некорректный параметр должен отклоняться до сетевого запроса."""
        with self.assertRaises(ValueError):
            self.collect(FEED_A, max_entries=0)
        self.assertEqual(
            self.calls, [], "При некорректном max_entries сеть вызываться не должна"
        )

    # ------------------------------------------------------------------
    # 2. Отбор по времени
    # ------------------------------------------------------------------

    def test_invalid_window_hours_rejected(self) -> None:
        """Неположительное окно и нечисловые значения дают ValueError."""
        self.serve(
            FEED_A,
            [_rss_item("Новость", "https://example.org/news/1", _hours_ago(1))],
        )
        for bad in (0, -1, -1.5, "24", True, [1]):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    self.collect(FEED_A, window_hours=bad, now=FIXED_NOW)

    def test_sorted_newest_first(self) -> None:
        """Результат отсортирован по дате: новые новости сверху."""
        items = [
            _rss_item("Старая", "https://example.org/old", _hours_ago(50)),
            _rss_item("Свежая", "https://example.org/new", _hours_ago(1)),
            _rss_item("Средняя", "https://example.org/mid", _hours_ago(10)),
        ]
        self.serve(FEED_A, items)

        result = self.collect(FEED_A, now=FIXED_NOW)

        self.assertEqual(
            [item.title for item in result],
            ["Свежая", "Средняя", "Старая"],
            "Порядок должен быть от новых к старым независимо от порядка в ленте",
        )

    def _serve_window_fixture(self) -> None:
        """Лента с новостями на разном удалении от FIXED_NOW."""
        items = [
            _rss_item("1 час", "https://example.org/n1", _hours_ago(1)),
            _rss_item("23 часа", "https://example.org/n2", _hours_ago(23)),
            _rss_item("25 часов", "https://example.org/n3", _hours_ago(25)),
            _rss_item("47 часов", "https://example.org/n4", _hours_ago(47)),
            _rss_item("49 часов", "https://example.org/n5", _hours_ago(49)),
        ]
        self.serve(FEED_A, items)

    def test_window_24_hours(self) -> None:
        """Окно 24 часа отбрасывает всё старше суток."""
        self._serve_window_fixture()

        result = self.collect(FEED_A, window_hours=24, now=FIXED_NOW)

        self.assertEqual(
            [item.title for item in result],
            ["1 час", "23 часа"],
            "В окно 24 часа должны попасть только записи не старше суток",
        )

    def test_window_48_hours(self) -> None:
        """Окно 48 часов отбрасывает всё старше двух суток."""
        self._serve_window_fixture()

        result = self.collect(FEED_A, window_hours=48, now=FIXED_NOW)

        self.assertEqual(
            [item.title for item in result],
            ["1 час", "23 часа", "25 часов", "47 часов"],
            "В окно 48 часов должны попасть записи не старше двух суток",
        )

    def test_window_boundary_included(self) -> None:
        """Запись ровно на границе окна включается."""
        items = [
            _rss_item("Ровно 24 часа", "https://example.org/b1", _hours_ago(24)),
            _rss_item("24 часа 1 минута", "https://example.org/b2", _hours_ago(24 + 1 / 60)),
        ]
        self.serve(FEED_A, items)

        result = self.collect(FEED_A, window_hours=24, now=FIXED_NOW)

        self.assertEqual(
            [item.title for item in result],
            ["Ровно 24 часа"],
            "Граница окна включается: запись ровно на now - window_hours остаётся",
        )

    def test_window_none_keeps_old_items(self) -> None:
        """Без окна временная фильтрация не применяется вовсе."""
        items = [
            _rss_item("Десятидневная", "https://example.org/old", _hours_ago(24 * 10)),
        ]
        self.serve(FEED_A, items)

        result = self.collect(FEED_A, now=FIXED_NOW)

        self.assertEqual(
            len(result), 1, "При window_hours=None старые записи должны сохраняться"
        )

    def test_undated_item_kept_and_last(self) -> None:
        """Запись без даты сохраняется и оказывается в конце списка."""
        items = [
            _rss_item("Без даты", "https://example.org/u1", None),
            _rss_item("С датой", "https://example.org/u2", _hours_ago(1)),
        ]
        self.serve(FEED_A, items)

        result = self.collect(FEED_A, window_hours=48, now=FIXED_NOW)

        self.assertEqual(len(result), 2, "Запись без даты не должна отбрасываться окном")
        self.assertEqual(
            result[-1].title,
            "Без даты",
            "Записи без даты должны располагаться после записей с известной датой",
        )
        self.assertIsNone(
            result[-1].published,
            "Время сбора не должно подменять отсутствующую дату публикации",
        )

    def test_future_date_rejected(self) -> None:
        """Дата больше чем на 6 часов в будущем отбрасывается."""
        items = [
            _rss_item("Через 5 часов", "https://example.org/f1", FIXED_NOW + timedelta(hours=5)),
            _rss_item("Через 7 часов", "https://example.org/f2", FIXED_NOW + timedelta(hours=7)),
        ]
        self.serve(FEED_A, items)

        result = self.collect(FEED_A, window_hours=48, now=FIXED_NOW)

        self.assertEqual(
            [item.title for item in result],
            ["Через 5 часов"],
            "Отбрасываться должна только дата более чем на 6 часов в будущем",
        )

    def test_timezones_equal_instant(self) -> None:
        """Один и тот же момент в разных поясах даёт одинаковую дату UTC."""
        moscow = timezone(timedelta(hours=3))
        new_york = timezone(timedelta(hours=-5))
        instant = datetime(2026, 12, 2, 9, 0, tzinfo=timezone.utc)

        items = [
            _rss_item("МСК", "https://example.org/t1", instant.astimezone(moscow)),
            _rss_item("Нью-Йорк", "https://example.org/t2", instant.astimezone(new_york)),
            _rss_item("UTC", "https://example.org/t3", instant),
        ]
        self.serve(FEED_A, items)

        result = self.collect(FEED_A, now=FIXED_NOW)

        self.assertEqual(len(result), 3, "Все три записи должны сохраниться")
        self.assertEqual(
            {item.published for item in result},
            {"2026-12-02T09:00:00Z"},
            "Разные часовые пояса должны приводиться к одному моменту UTC",
        )
        self.assertEqual(
            len(self.collect(FEED_A, window_hours=3, now=FIXED_NOW)),
            3,
            "Момент ровно за 3 часа до now должен попадать в окно 3 часа",
        )
        self.assertEqual(
            len(self.collect(FEED_A, window_hours=2, now=FIXED_NOW)),
            0,
            "Тот же момент не должен попадать в окно 2 часа",
        )

    # ------------------------------------------------------------------
    # 3. Дедупликация и нормализация ссылок
    # ------------------------------------------------------------------

    def test_utm_deduplication(self) -> None:
        """Ссылки, отличающиеся только трекинговыми параметрами, — одна новость."""
        items = [
            _rss_item(
                "Первая",
                "https://example.org/news/1?utm_source=tg&utm_medium=social",
                _hours_ago(3),
            ),
            _rss_item("Дубль UTM", "https://example.org/news/1?utm_source=vk", _hours_ago(2)),
            _rss_item("Дубль fbclid", "https://example.org/news/1?fbclid=abc", _hours_ago(1)),
            _rss_item("Дубль yclid", "https://example.org/news/1?yclid=xyz", _hours_ago(1)),
            _rss_item("Чистая", "https://example.org/news/1", _hours_ago(1)),
        ]
        self.serve(FEED_A, items)

        result = self.collect(FEED_A, now=FIXED_NOW)

        self.assertEqual(
            len(result), 1, f"Ожидалась 1 новость после дедупликации, получено {len(result)}"
        )
        self.assertEqual(
            result[0].link,
            "https://example.org/news/1",
            "Трекинговые параметры должны удаляться из ссылки",
        )

    def test_other_query_params_preserved(self) -> None:
        """Параметры, не являющиеся трекинговыми, сохраняются."""
        self.serve(
            FEED_A,
            [
                _rss_item(
                    "С параметром",
                    "https://example.org/news/2?id=42&page=2",
                    _hours_ago(1),
                )
            ],
        )

        result = self.collect(FEED_A, now=FIXED_NOW)

        self.assertEqual(
            result[0].link,
            "https://example.org/news/2?id=42&page=2",
            "Параметры id и page влияют на страницу и должны сохраняться",
        )

    def test_relative_links_resolved(self) -> None:
        """Относительные ссылки достраиваются от адреса ленты."""
        items = [
            _rss_item("Абсолютная", "https://other.example/news/1", _hours_ago(1)),
            _rss_item("От корня", "/news/2", _hours_ago(1)),
            _rss_item("Относительная", "news/3", _hours_ago(1)),
        ]
        self.serve(FEED_A, items)

        links = {item.link for item in self.collect(FEED_A, now=FIXED_NOW)}

        self.assertIn(
            "https://other.example/news/1",
            links,
            "Абсолютная ссылка на чужой домен не должна переписываться",
        )
        self.assertIn(
            "https://example.org/news/2",
            links,
            "Ссылка от корня должна получить домен ленты",
        )
        self.assertIn(
            "https://example.org/news/3",
            links,
            "Относительная ссылка должна склеиться с адресом ленты",
        )

    def test_link_normalization_rules(self) -> None:
        """Регистр схемы и домена нормализуется, конечный слеш убирается."""
        self.serve(
            FEED_A,
            [_rss_item("Слеш", "HTTPS://Example.ORG/News/1/", _hours_ago(1))],
        )

        result = self.collect(FEED_A, now=FIXED_NOW)

        self.assertEqual(
            result[0].link,
            "https://example.org/News/1",
            "Схема и домен в нижнем регистре, конечный слеш убран, путь сохранён",
        )

    def test_root_slash_preserved(self) -> None:
        """Слеш в корне сайта не удаляется."""
        self.serve(FEED_A, [_rss_item("Корень", "https://example.org/", _hours_ago(1))])

        result = self.collect(FEED_A, now=FIXED_NOW)

        self.assertEqual(
            result[0].link, "https://example.org/", "Корень сайта должен остаться со слешем"
        )

    # ------------------------------------------------------------------
    # 4. Пакетный режим
    # ------------------------------------------------------------------

    def _serve_two_feeds(self) -> None:
        """Две небольшие ленты с одной свежей новостью каждая."""
        self.serve(
            FEED_A,
            [
                _rss_item("Новость А", "https://example.org/a", _hours_ago(1)),
                _rss_item("Старая А", "https://example.org/a-old", _hours_ago(60)),
            ],
        )
        self.serve(
            FEED_B,
            [_rss_item("Новость Б", "https://example.org/b", _hours_ago(2))],
        )

    def test_batch_downloads_each_feed_once(self) -> None:
        """Повтор адреса в списке не приводит к повторному скачиванию."""
        self._serve_two_feeds()

        items, errors = rss_collector.collect_feeds(
            [FEED_A, FEED_B, FEED_A], now=FIXED_NOW
        )

        self.assertEqual(len(items), 3, "Ожидались новости из двух лент")
        self.assertEqual(len(errors), 0, "Ошибок быть не должно")
        urls = [url for url, _client in self.calls]
        self.assertEqual(
            urls,
            [FEED_A, FEED_B],
            f"Каждая лента должна скачиваться ровно один раз, фактические вызовы: {urls}",
        )

    def test_batch_reuses_one_http_client(self) -> None:
        """Все ленты одного прохода идут через один httpx.Client."""
        self._serve_two_feeds()

        rss_collector.collect_feeds([FEED_A, FEED_B], now=FIXED_NOW)

        clients = [client for _url, client in self.calls]
        self.assertEqual(len(clients), 2, "Ожидалось два сетевых вызова")
        self.assertIsNotNone(
            clients[0], "collect_feeds должен передавать общий клиент в collect_feed"
        )
        self.assertIs(
            clients[0],
            clients[1],
            "Оба запроса должны использовать один и тот же клиент",
        )

    def test_batch_isolates_feed_errors(self) -> None:
        """Ошибка одной ленты не прерывает обработку остальных."""
        self._serve_two_feeds()
        self.routes[FEED_B] = rss_collector.FeedFetchError("Сеть недоступна")
        third = "https://example.org/third-feed"
        self.serve(third, [_rss_item("Новость В", "https://example.org/c", _hours_ago(1))])

        items, errors = rss_collector.collect_feeds(
            [FEED_A, FEED_B, third], now=FIXED_NOW
        )

        self.assertEqual(
            len(items), 3, f"Рабочие ленты должны дать 3 новости, получено {len(items)}"
        )
        self.assertEqual(len(errors), 1, "Ожидалась ровно одна ошибка")
        self.assertEqual(errors[0][0], FEED_B, "Ошибка должна относиться к сломанной ленте")

    def test_batch_strict_raises(self) -> None:
        """В строгом режиме ошибка ленты пробрасывается наружу."""
        self.routes[FEED_A] = rss_collector.FeedFetchError("Сеть недоступна")

        with self.assertRaises(rss_collector.FeedError):
            rss_collector.collect_feeds([FEED_A], strict=True, now=FIXED_NOW)

    def test_batch_passes_max_entries(self) -> None:
        """Лимит применяется к каждой ленте пакетного прохода."""
        for url, prefix in ((FEED_A, "a"), (FEED_B, "b")):
            self.serve(
                url,
                [
                    _rss_item(
                        f"Новость {prefix}{i}",
                        f"https://example.org/{prefix}/{i}",
                        _hours_ago(i),
                    )
                    for i in range(1, 6)
                ],
            )

        items, errors = rss_collector.collect_feeds(
            [FEED_A, FEED_B], max_entries=2, now=FIXED_NOW
        )

        self.assertEqual(len(errors), 0, "Ошибок быть не должно")
        self.assertEqual(
            len(items), 4, f"По 2 новости с ленты — всего 4, получено {len(items)}"
        )

    def test_batch_passes_window_hours(self) -> None:
        """Окно публикации применяется к каждой ленте пакетного прохода."""
        self._serve_two_feeds()

        items, _errors = rss_collector.collect_feeds(
            [FEED_A, FEED_B], window_hours=24, now=FIXED_NOW
        )

        self.assertEqual(
            {item.title for item in items},
            {"Новость А", "Новость Б"},
            "Старая новость с ленты А не должна попасть в окно 24 часа",
        )


# Запоминаем исходную функцию ещё при импорте модуля теста: после прогона
# нужно убедиться, что модуль вернулся в исходное состояние.
_ORIGINAL_FETCH = rss_collector._fetch


if __name__ == "__main__":
    # exit=False нужен, чтобы после прогона проверить восстановление _fetch
    # и только потом выставить код возврата.
    program = unittest.main(exit=False, verbosity=2)
    restored = rss_collector._fetch is _ORIGINAL_FETCH

    if restored:
        print("\n[ok] Исходная _fetch восстановлена — модуль не изменён.")
    else:
        print(
            "\n[ОШИБКА] Исходная _fetch не восстановлена: модуль остался "
            "с подменённой сетевой функцией."
        )

    sys.exit(0 if (program.result.wasSuccessful() and restored) else 1)
