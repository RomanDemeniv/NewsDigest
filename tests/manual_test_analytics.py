"""Автономный офлайн-тест аналитического модуля ``src/analytics.py``.

Сеть не используется: HTTP-клиент подменяется заглушкой, поэтому тесты
проверяют отбор, разбор ответа и сборку Markdown без обращения к DeepSeek.

Запуск из корня проекта::

    python tests/manual_test_analytics.py
"""

from __future__ import annotations

import json
import json as _json
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

# При прямом запуске файла корень проекта не попадает в sys.path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import (  # noqa: E402
    AnalyticsError,
    DEFAULT_MAX_PER_SOURCE,
    DEFAULT_QUOTAS,
    DigestResult,
    NoAdmissibleEvents,
    TOPIC_ORDER,
    TOPIC_TITLES,
    build_front_matter,
    build_prompt,
    parse_response,
    render_markdown,
    run_analytics,
    select_publications,
    _escape_html,
    _event_topic,
    _format_datetime,
    _priority_key,
    _RELIABILITY_RANK,
    _safe_link,
    _timestamp,
    _topic_of,
)
from src.publication import Publication, make_publication_id  # noqa: E402
from src.topic_classifier import TopicHint, classify_publication  # noqa: E402


def make_publication(
    title: str = "Заголовок",
    summary: str | None = "Краткое описание",
    source_id: str = "src_a",
    topics: tuple[str, ...] = ("tech",),
    tier: int = 3,
    reliability: str = "medium",
    published: str | None = "2026-12-03T10:00:00Z",
    link: str | None = None,
    authority: int | None = None,
    rerank_score: float | None = None,
) -> Publication:
    """Публикация с заданными параметрами отбора."""
    resolved_link = link or f"https://example.org/{source_id}/{title}"
    return Publication(
        publication_id=make_publication_id(source_id, resolved_link),
        source_id=source_id,
        source_name=f"Источник {source_id}",
        feed_url=f"https://example.org/{source_id}.xml",
        independence_group=f"group_{source_id}",
        dedupe_group=f"dedupe_{source_id}",
        topics=list(topics),
        tier=tier,
        reliability=reliability,
        title=title,
        link=resolved_link,
        normalized_link=resolved_link,
        summary=summary,
        published=published,
        collected_at="2026-12-03T12:00:00Z",
        authority=authority,
        rerank_score=rerank_score,
    )


def make_hints(publications: list[Publication]) -> dict[str, TopicHint]:
    """Темы публикаций по содержанию — для тестов отбора."""
    return {
        publication.publication_id: classify_publication(publication)
        for publication in publications
    }


class FakeResponse:
    """Минимальная замена httpx.Response."""

    def __init__(self, text: str, status_code: int = 200) -> None:
        self.text = text
        self.status_code = status_code

    def json(self):
        return json.loads(self.text)


class FakeClient:
    """Возвращает заготовленный ответ и запоминает запрос."""

    def __init__(self, content: str) -> None:
        self.content = content
        self.request: dict = {}

    def post(self, url, *, headers=None, json=None, timeout=None):
        self.request = {"url": url, "headers": headers, "json": json}
        body = {
            "model": "deepseek-flash",
            "choices": [
                {
                    "message": {"role": "assistant", "content": self.content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 200,
                "total_tokens": 1200,
            },
        }
        return FakeResponse(_json.dumps(body, ensure_ascii=False))


def events_json(events: list[dict]) -> str:
    """Сериализовать ответ модели."""
    return json.dumps({"events": events}, ensure_ascii=False)


def make_event(
    publication_ids: list[str],
    title: str = "Событие",
    fact: str = "Факт.",
    context: str = "Контекст.",
    significance: str = "Значимость.",
    topic: str = "other",
    confidence: str = "medium",
) -> dict:
    """Одно событие в формате ответа модели."""
    return {
        "title": title,
        "publication_ids": publication_ids,
        "fact": fact,
        "context": context,
        "significance": significance,
        "topic": topic,
        "confidence": confidence,
    }


class SelectionTest(unittest.TestCase):
    """Проверки отбора публикаций."""

    def test_quotas_are_respected(self) -> None:
        """Квота по теме не превышается."""
        publications = [
            make_publication(title=f"Новость {i}", topics=("tech",)) for i in range(30)
        ]

        selected = select_publications(
            publications,
            quotas={"tech": 6},
            limit=18,
            max_per_source=100,
        )

        self.assertEqual(len(selected), 6)
        self.assertTrue(all("tech" in item.topics for item in selected))

    def test_overlapping_topics_counted_once(self) -> None:
        """Публикация с двумя темами занимает только одну квоту."""
        publications = [
            make_publication(
                title="Нефть и газ",
                summary="Обзор рынка",
                topics=("oil_gas", "energy"),
                source_id="src_a",
            ),
            make_publication(
                title="Газ и энергетика",
                summary="Обзор рынка",
                topics=("oil_gas", "energy"),
                source_id="src_b",
            ),
        ]

        selected = select_publications(
            publications,
            quotas={"oil_gas": 1, "energy": 1},
            limit=18,
            max_per_source=10,
        )

        self.assertEqual(
            len(selected),
            2,
            "Две публикации должны занять две разные квоты, а не одну дважды",
        )
        self.assertEqual(len({item.publication_id for item in selected}), 2)

    def test_no_duplicate_publications(self) -> None:
        """В отборе нет повторов."""
        publications = [make_publication(title=f"Новость {i}") for i in range(10)]

        selected = select_publications(publications, max_per_source=10)

        ids = [item.publication_id for item in selected]
        self.assertEqual(len(ids), len(set(ids)))

    def test_tier_one_has_priority(self) -> None:
        """Первичный источник важнее свежести."""
        primary = make_publication(
            title="Официальные данные",
            source_id="eia_today",
            topics=("oil_gas",),
            tier=1,
            published="2026-12-01T10:00:00Z",
        )
        secondary = make_publication(
            title="Свежая заметка",
            source_id="ixbt_news",
            topics=("oil_gas",),
            tier=3,
            published="2026-12-03T10:00:00Z",
        )

        selected = select_publications(
            [secondary, primary], quotas={"oil_gas": 1}, max_per_source=10
        )

        self.assertEqual([item.publication_id for item in selected], [primary.publication_id])

    def test_source_diversity_limit(self) -> None:
        """Из одного источника берётся не больше заданного числа публикаций."""
        publications = [
            make_publication(title=f"Новость {i}", source_id="ixbt_news")
            for i in range(10)
        ]

        selected = select_publications(
            publications, quotas={"tech": 10}, max_per_source=2
        )

        self.assertEqual(len(selected), 2)

    def test_default_max_per_source_is_six(self) -> None:
        """По умолчанию с одного источника берётся не больше шести публикаций."""
        self.assertEqual(DEFAULT_MAX_PER_SOURCE, 6)

        publications = [
            make_publication(title=f"Новость {i}", source_id="ixbt_news")
            for i in range(10)
        ]

        selected = select_publications(publications, quotas={"tech": 10})

        self.assertEqual(
            len(selected),
            6,
            f"Ожидалось 6 публикаций с одного источника, получено {len(selected)}",
        )

    def test_explicit_max_per_source_overrides_default(self) -> None:
        """Явно переданный лимит по-прежнему важнее значения по умолчанию."""
        publications = [
            make_publication(title=f"Новость {i}", source_id="ixbt_news")
            for i in range(10)
        ]

        selected = select_publications(
            publications, quotas={"tech": 10}, max_per_source=3
        )

        self.assertEqual(len(selected), 3)

    def test_empty_input(self) -> None:
        """Пустой список даёт пустой отбор."""
        self.assertEqual(select_publications([]), [])

    def test_unknown_topic_skipped(self) -> None:
        """Публикация с неизвестной темой не попадает в отбор."""
        publication = make_publication(topics=("weather",))

        self.assertEqual(select_publications([publication]), [])

    def test_quotas_not_filled_by_weak_items(self) -> None:
        """Если достойных публикаций меньше квоты, лишние места остаются пустыми."""
        publications = [make_publication(topics=("oil_gas",)) for _ in range(2)]

        selected = select_publications(
            publications, quotas={"oil_gas": 6}, max_per_source=10
        )

        self.assertEqual(len(selected), 2)


class ParseResponseTest(unittest.TestCase):
    """Проверки разбора ответа модели."""

    def setUp(self) -> None:
        self.publications = [
            make_publication(title="Первая", link="https://example.org/1"),
            make_publication(title="Вторая", link="https://example.org/2"),
        ]
        self.ids = {item.publication_id for item in self.publications}

    def test_valid_response(self) -> None:
        """Корректный JSON разбирается."""
        raw = events_json(
            [
                make_event([self.publications[0].publication_id]),
                make_event([self.publications[1].publication_id]),
            ]
        )

        events = parse_response(raw, self.ids)

        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["title"], "Событие")

    def test_topic_is_normalized(self) -> None:
        """Тема приводится к допустимой, неизвестная становится other."""
        cases = (
            ("TECH", "tech"),
            (" energy ", "energy"),
            ("weather", "other"),
            (None, "other"),
            (5, "other"),
        )
        for raw, expected in cases:
            with self.subTest(topic=raw):
                event = make_event(
                    [self.publications[0].publication_id], topic=raw  # type: ignore[arg-type]
                )
                parsed = parse_response(events_json([event]), self.ids)
                self.assertEqual(parsed[0]["topic"], expected)

    def test_topic_missing_defaults_to_other(self) -> None:
        """Без поля topic событие уходит в other, а не в тему источника."""
        event = make_event([self.publications[0].publication_id])
        del event["topic"]

        parsed = parse_response(events_json([event]), self.ids)

        self.assertEqual(parsed[0]["topic"], "other")

    def test_code_fence_is_stripped(self) -> None:
        """Markdown-обёртка вокруг JSON не мешает разбору."""
        raw = "```json\n" + events_json([make_event([self.publications[0].publication_id])]) + "\n```"

        events = parse_response(raw, self.ids)

        self.assertEqual(len(events), 1)

    def test_unknown_publication_id(self) -> None:
        """Неизвестный ID — ошибка, а не тихое игнорирование."""
        raw = events_json([make_event(["неизвестный-id"])])

        with self.assertRaises(AnalyticsError) as ctx:
            parse_response(raw, self.ids)

        self.assertIn("неизвестные publication_id", str(ctx.exception))

    def test_reused_publication(self) -> None:
        """Повторное использование публикации в двух событиях запрещено."""
        publication_id = self.publications[0].publication_id
        raw = events_json([make_event([publication_id]), make_event([publication_id])])

        with self.assertRaises(AnalyticsError) as ctx:
            parse_response(raw, self.ids)

        self.assertIn("уже использованы", str(ctx.exception))

    def test_missing_field(self) -> None:
        """Отсутствие обязательного поля — ошибка."""
        event = make_event([self.publications[0].publication_id])
        del event["context"]

        with self.assertRaises(AnalyticsError) as ctx:
            parse_response(events_json([event]), self.ids)

        self.assertIn("context", str(ctx.exception))

    def test_not_json(self) -> None:
        """Не-JSON ответ — ошибка."""
        with self.assertRaises(AnalyticsError) as ctx:
            parse_response("это не json", self.ids)

        self.assertIn("не JSON", str(ctx.exception))

    def test_empty_events(self) -> None:
        """Пустой список событий допустим: значимых материалов нет."""
        self.assertEqual(parse_response('{"events": []}', self.ids), [])


class RenderTest(unittest.TestCase):
    """Проверки сборки Markdown."""

    def setUp(self) -> None:
        self.tech = make_publication(
            title="Новый смартфон",
            source_id="ixbt_news",
            topics=("tech",),
            link="https://example.org/tech",
            published="2026-12-03T10:00:00Z",
        )
        self.oil = make_publication(
            title="Запуск месторождения",
            source_id="energy_today",
            topics=("oil_gas",),
            link="https://example.org/oil",
            published="2026-12-02T15:30:00Z",
        )
        self.publications = [self.tech, self.oil]
        self.events = [
            make_event([self.tech.publication_id], title="Смартфон представлен", topic="tech"),
            make_event([self.oil.publication_id], title="Месторождение запущено", topic="oil_gas"),
        ]

    def test_markdown_structure(self) -> None:
        """В выпуске есть заголовок, разделы и схема «факт/контекст/значимость»."""
        markdown = render_markdown(self.events, self.publications, "2026-12-03")

        self.assertTrue(markdown.startswith("# NewsDigest — 2026-12-03"))
        self.assertIn("## Главное за сутки", markdown)
        self.assertIn("## Технологии и ИИ", markdown)
        self.assertIn("## Нефть и газ", markdown)
        self.assertIn("**Факт.**", markdown)
        self.assertIn("**Контекст.**", markdown)
        self.assertIn("**Значимость.**", markdown)

    def test_links_come_from_publications(self) -> None:
        """Ссылки и даты берутся из публикаций, а не из ответа модели."""
        markdown = render_markdown(self.events, self.publications, "2026-12-03")

        self.assertIn("](https://example.org/tech)", markdown)
        self.assertIn("](https://example.org/oil)", markdown)
        self.assertIn("03.12.2026 10:00 UTC", markdown)
        self.assertIn("02.12.2026 15:30 UTC", markdown)
        self.assertIn("Источник ixbt_news", markdown)

    def test_sections_follow_event_content_topic(self) -> None:
        """Раздел определяется содержанием события, а не темами источника."""
        cases = (
            ("Китай ограничит экспорт роботов", "tech", "## Технологии и ИИ"),
            ("Макрон анонсировал восемь реакторов EPR2", "energy", "## Энергетика"),
            ("Греция выделит €55 млн на субсидии за газ", "energy", "## Энергетика"),
            ("Добыча нефти выросла на 5%", "oil_gas", "## Нефть и газ"),
            ("Samsung представила Galaxy S26", "gadgets", "## Потребительская электроника"),
            ("Продажи Xbox выросли", "gaming", "## Игровая индустрия и устройства"),
            ("Банк России снизил ставку", "economy_ru", "## Экономика России"),
            ("ФРС сохранила ставку", "economy_global", "## Мировая экономика"),
            ("Событие вне рубрик", "weather", "## Прочее"),
        )
        for title, topic, section in cases:
            with self.subTest(topic=topic, title=title):
                publication = make_publication(
                    title=title,
                    source_id="energy_today",
                    topics=("oil_gas", "energy"),
                    link=f"https://example.org/{topic}",
                )
                event = make_event(
                    [publication.publication_id], title=title, topic=topic
                )

                markdown = render_markdown([event], [publication], "2026-12-03")

                self.assertIn(section, markdown, "событие должно попасть в свой раздел")
                if section != "## Нефть и газ":
                    self.assertNotIn(
                        "## Нефть и газ",
                        markdown,
                        "тема источника не должна влиять на раздел",
                    )

    def test_empty_sections_are_skipped(self) -> None:
        """Разделы без событий не выводятся."""
        markdown = render_markdown(self.events, self.publications, "2026-12-03")

        for absent in ("## Автомобили", "## Экономика", "## Прочее"):
            self.assertNotIn(absent, markdown)


class RunAnalyticsTest(unittest.TestCase):
    """Сквозные проверки с заглушкой API."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name)
        self.publications = [
            make_publication(
                title="Представлен новый смартфон",
                source_id="ixbt_news",
                link="https://example.org/1",
            ),
            make_publication(
                title="Запуск нефтяного месторождения",
                source_id="energy_today",
                topics=("oil_gas",),
                link="https://example.org/2",
            ),
        ]

    def test_lead_is_not_blindly_first_event(self) -> None:
        """Ведущим становится пригодное событие, а не первое в ответе."""
        events = [
            make_event(
                [self.publications[0].publication_id],
                title="Слабое событие",
                topic="tech",
                confidence="low",
            ),
            make_event(
                [self.publications[1].publication_id],
                title="Сильное событие",
                topic="oil_gas",
                confidence="high",
            ),
        ]
        client = FakeClient(events_json(events))

        result = run_analytics(
            self.publications,
            "2026-12-03",
            output_dir=self.directory,
            api_key="test-key",
            client=client,
        )

        self.assertEqual(result.lead_index, 0)
        text = Path(result.path).read_text(encoding="utf-8")
        self.assertLess(
            text.index("### Сильное событие"),
            text.index("### Слабое событие"),
        )
        self.assertIn("1. Сильное событие", text)

    def test_empty_model_response_means_no_issue(self) -> None:
        """Пустой ответ модели не создаёт выпуск и не считается сбоем."""
        client = FakeClient('{"events": []}')

        with self.assertRaises(NoAdmissibleEvents):
            run_analytics(
                self.publications,
                "2026-12-03",
                output_dir=self.directory,
                api_key="test-key",
                client=client,
            )

        self.assertEqual(list(self.directory.iterdir()), [])

    def test_repeat_from_previous_issue_is_dropped(self) -> None:
        """Событие, уже вышедшее вчера, не попадает в новый выпуск."""
        previous = self.directory / "2026-12-02"
        previous.mkdir()
        (previous / "digest.md").write_text(
            "# NewsDigest — 2026-12-02\n\n"
            "### Представлен новый смартфон\n\n"
            "**Факт.** Компания представила смартфон.\n\n"
            "Источники:\n"
            "- [Источник](https://example.org/1) — 02.12.2026 10:00 UTC\n",
            encoding="utf-8",
        )
        events = [
            make_event(
                [self.publications[0].publication_id],
                title="Представлен новый смартфон",
                topic="tech",
            ),
            make_event(
                [self.publications[1].publication_id],
                title="Запуск нефтяного месторождения",
                topic="oil_gas",
            ),
        ]
        client = FakeClient(events_json(events))

        result = run_analytics(
            self.publications,
            "2026-12-03",
            output_dir=self.directory,
            api_key="test-key",
            client=client,
        )

        self.assertEqual(result.events, 1)
        self.assertEqual(result.events_dropped, 1)
        text = Path(result.path).read_text(encoding="utf-8")
        self.assertIn("Запуск нефтяного месторождения", text)
        self.assertNotIn("Представлен новый смартфон", text)

    def test_writes_markdown(self) -> None:
        """Успешный проход создаёт файл выпуска и возвращает статистику."""
        events = [
            make_event([self.publications[0].publication_id], title="Событие 1", topic="tech"),
            make_event([self.publications[1].publication_id], title="Событие 2", topic="oil_gas"),
        ]
        client = FakeClient(events_json(events))

        result = run_analytics(
            self.publications,
            "2026-12-03",
            output_dir=self.directory,
            api_key="test-key",
            client=client,
        )

        self.assertIsInstance(result, DigestResult)
        self.assertEqual(result.selected, 2)
        self.assertEqual(result.events, 2)
        self.assertEqual(result.total_tokens, 1200)

        target = Path(result.path)
        self.assertTrue(target.exists())
        text = target.read_text(encoding="utf-8")
        self.assertIn("Событие 1", text)
        self.assertIn("](https://example.org/1)", text)

        self.assertEqual(client.request["json"]["temperature"], 0.2)
        self.assertEqual(
            client.request["json"]["thinking"], {"type": "disabled"}
        )

    def test_invalid_response_creates_no_file(self) -> None:
        """Некорректный ответ модели не создаёт файл."""
        client = FakeClient("это не json")

        with self.assertRaises(AnalyticsError):
            run_analytics(
                self.publications,
                "2026-12-03",
                output_dir=self.directory,
                api_key="test-key",
                client=client,
            )

        # Ошибка именно разбора ответа: запрос к API уже был выполнен.
        self.assertNotEqual(client.request, {})
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_empty_publications(self) -> None:
        """Без публикаций запуск невозможен."""
        with self.assertRaises(AnalyticsError):
            run_analytics([], "2026-12-03", output_dir=self.directory)

    def test_all_unknown_raises_without_api_call(self) -> None:
        """Если тема не определена ни у кого, отбор по источнику не включается."""
        publications = [
            make_publication(
                title="Политическая новость без маркеров",
                source_id="scmp_news",
                topics=("oil_gas",),
                link="https://example.org/unknown",
            )
        ]
        client = FakeClient(events_json([]))

        with self.assertRaises(AnalyticsError) as ctx:
            run_analytics(
                publications,
                "2026-12-03",
                output_dir=self.directory,
                api_key="test-key",
                client=client,
            )

        self.assertIn("unknown", str(ctx.exception))
        self.assertEqual(client.request, {})
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_prompt_contains_candidates(self) -> None:
        """В промпт попадают ID и заголовки кандидатов."""
        system, user = build_prompt(self.publications, "2026-12-03")

        self.assertIn("JSON", system)
        self.assertIn(self.publications[0].publication_id, user)
        self.assertIn("Представлен новый смартфон", user)
        self.assertIn(("Не добивай количество"), user)
        self.assertNotIn("от 5 до 10", user)

    def test_prompt_requires_content_based_topic(self) -> None:
        """Промпт требует тему по содержанию и перечисляет допустимые значения."""
        system, user = build_prompt(self.publications, "2026-12-03")

        self.assertIn('"topic"', user)
        self.assertIn("по содержанию события", user)
        for topic in (
            "oil_gas",
            "economy_ru",
            "economy_global",
            "energy",
            "tech",
            "gadgets",
            "auto",
            "gaming",
            "other",
        ):
            self.assertIn(topic, system)

    def test_default_quotas_cover_eight_topics(self) -> None:
        """Справочник квот содержит все восемь направлений."""
        self.assertEqual(set(DEFAULT_QUOTAS), set(TOPIC_ORDER))


    def test_confident_priority_over_uncertain(self) -> None:
        """При равных tier/reliability confident опережает uncertain."""
        confident = make_publication(
            title="NVIDIA представила новую видеокарту",
            source_id="s1",
            published="2026-12-03T09:00:00Z",
        )
        uncertain = make_publication(
            title="Суд обязал Apple выплатить штраф",
            summary="Разбирательство продолжается",
            source_id="s2",
            published="2026-12-03T12:00:00Z",
        )
        hints = make_hints([confident, uncertain])

        self.assertEqual(hints[uncertain.publication_id].confidence, "uncertain")
        self.assertEqual(hints[uncertain.publication_id].score, 2)

        selected = select_publications(
            [uncertain, confident], quotas={"tech": 1}, hints=hints
        )

        self.assertEqual(
            [item.publication_id for item in selected], [confident.publication_id]
        )

    def test_uncertain_allowed_when_no_confident(self) -> None:
        """Неуверенная тема не теряется, если уверенных кандидатов нет."""
        uncertain = make_publication(title="Суд обязал Apple выплатить штраф")
        hints = make_hints([uncertain])

        selected = select_publications(
            [uncertain], quotas={"tech": 1}, hints=hints
        )

        self.assertEqual(len(selected), 1)

    def test_mixed_unknown_does_not_use_source_topics(self) -> None:
        """Unknown не получает тему из publication.topics."""
        known = make_publication(
            title="NVIDIA представила новую видеокарту", source_id="a"
        )
        unknown = make_publication(
            title="Политическая новость без маркеров",
            source_id="b",
            topics=("tech",),
        )
        hints = make_hints([known, unknown])

        selected = select_publications(
            [known, unknown], quotas={"tech": 5}, hints=hints
        )

        self.assertEqual(
            [item.publication_id for item in selected], [known.publication_id]
        )

    def test_priority_key_without_hints_unchanged(self) -> None:
        """Без hints ключ сортировки прежний плюс вспомогательные признаки."""
        publication = make_publication(
            title="Заголовок",
            source_id="s",
            tier=2,
            reliability="high",
            published="2026-12-03T10:00:00Z",
        )
        expected = (
            2,
            _RELIABILITY_RANK["high"],
            -_timestamp(publication.published),
            1,  # -authority: неизвестная авторитетность (-1) не помогает
            -0.0,  # -rerank_score по умолчанию
            publication.publication_id,
        )

        self.assertEqual(_priority_key(publication), expected)
        self.assertEqual(_priority_key(publication, None), expected)

    def test_authority_is_only_a_tiebreaker(self) -> None:
        """Authority не важнее свежести: это вспомогательный признак."""
        fresh = make_publication(
            title="Свежая новость",
            source_id="fresh",
            published="2026-12-03T12:00:00Z",
            authority=0,
        )
        authoritative_old = make_publication(
            title="Старая новость",
            source_id="old",
            published="2026-12-03T09:00:00Z",
            authority=4,
        )

        self.assertLess(
            _priority_key(fresh), _priority_key(authoritative_old)
        )

    def test_priority_key_orders_confidence(self) -> None:
        """Порядок уверенности: confident, uncertain score ≥ 2, затем score 1."""
        publication = make_publication(title="Представлен новый смартфон")
        confident = classify_publication(publication)
        medium = TopicHint("tech", "uncertain", 2, 0, ("tech",))
        weak = TopicHint("tech", "uncertain", 1, 0, ("tech",))

        self.assertLess(
            _priority_key(publication, confident),
            _priority_key(publication, medium),
        )
        self.assertLess(
            _priority_key(publication, medium),
            _priority_key(publication, weak),
        )


class ArchiveIntegrationTest(unittest.TestCase):
    """Проверки связки выпусков с сайтом GitHub Pages."""

    def test_front_matter_is_valid_yaml(self) -> None:
        """Front matter — корректный YAML с layout, датой и заголовком."""
        block = build_front_matter("2026-12-03")
        self.assertTrue(block.startswith("---\n"))
        self.assertTrue(block.endswith("---\n\n"))

        _, body, _ = block.split("---\n", 2)
        meta = yaml.safe_load(body)

        self.assertIsInstance(meta, dict)
        self.assertEqual(meta["layout"], "digest")
        self.assertEqual(meta["date"], "2026-12-03")
        self.assertIn("2026-12-03", meta["title"])

    def test_layout_template_exists(self) -> None:
        """Шаблон выпуска существует и выводит содержимое страницы."""
        layout = PROJECT_ROOT / "_layouts" / "digest.html"
        self.assertTrue(layout.is_file(), "Нет шаблона _layouts/digest.html")

        text = layout.read_text(encoding="utf-8")
        self.assertIn("{{ content }}", text)
        self.assertIn("digest-back", text)

    def test_index_uses_liquid_rules(self) -> None:
        """Главная страница отбирает выпуски и сортирует их по пути.

        После пакета 4.2 выпуски выбираются по шаблону ``digest``, а не по
        пути: страница архивного выпуска остаётся одной и той же, но
        локальный предпросмотр интерфейса получает собственные страницы
        выпусков без копирования архивных правил.
        """
        text = (PROJECT_ROOT / "index.html").read_text(encoding="utf-8")

        self.assertTrue(text.startswith("---\n"), "Нет front matter в index.html")
        self.assertIn('where: "layout", "digest"', text)
        self.assertIn('sort: "path"', text)
        self.assertIn("reverse", text)

    def test_archive_filter_and_order(self) -> None:
        """Правило Liquid выбирает только digest.md и ставит новые первыми."""
        paths = [
            "archive/2026-12-03/digest.md",
            "archive/2026-12-02/digest.md",
            "archive/2026-12-02/notes.md",
            "README.md",
        ]

        selected = [
            item
            for item in paths
            if "archive/" in item and item.rsplit("/", 1)[-1] == "digest.md"
        ]
        ordered = sorted(selected, reverse=True)

        self.assertEqual(
            ordered,
            ["archive/2026-12-03/digest.md", "archive/2026-12-02/digest.md"],
        )

    def test_existing_digest_has_front_matter(self) -> None:
        """У существующего выпуска есть front matter и прежний текст."""
        digest = PROJECT_ROOT / "archive" / "2026-12-03" / "digest.md"
        text = digest.read_text(encoding="utf-8")

        self.assertTrue(text.startswith("---\nlayout: digest\n"))
        self.assertIn("# NewsDigest — 2026-12-03", text)
        self.assertIn("## Главное за сутки", text)

    def test_written_digest_gets_front_matter(self) -> None:
        """Новый выпуск записывается вместе с front matter."""
        publications = [
            make_publication(
                title="Представлен новый смартфон",
                source_id="ixbt_news",
                link="https://example.org/1",
            )
        ]
        events = [make_event([publications[0].publication_id], title="Событие")]
        client = FakeClient(events_json(events))

        with tempfile.TemporaryDirectory() as tmp:
            result = run_analytics(
                publications,
                "2026-12-03",
                output_dir=tmp,
                api_key="test-key",
                client=client,
            )
            text = Path(result.path).read_text(encoding="utf-8")

        self.assertTrue(text.startswith("---\nlayout: digest\n"))
        meta = yaml.safe_load(text.split("---\n", 2)[1])
        self.assertEqual(meta["date"], "2026-12-03")
        self.assertEqual(meta["layout"], "digest")
        self.assertIn("# NewsDigest — 2026-12-03", text)

    def test_model_text_is_escaped(self) -> None:
        """HTML и Markdown-ссылки из ответа модели не попадают в разметку."""
        publication = make_publication(title="Новость", link="https://example.org/1")
        event = make_event(
            [publication.publication_id],
            fact="<script>alert(1)</script> [x](javascript:alert(1))",
        )

        markdown = render_markdown([event], [publication], "2026-12-03")

        self.assertIn("&lt;script&gt;", markdown)
        self.assertNotIn("<script>", markdown)
        self.assertNotIn("](javascript:", markdown)

    def test_unsafe_link_is_not_a_link(self) -> None:
        """Ссылка с недопустимой схемой остаётся обычным текстом."""
        publication = make_publication(
            title="Новость",
            link="javascript:alert(1)",
        )
        event = make_event([publication.publication_id])

        markdown = render_markdown([event], [publication], "2026-12-03")

        self.assertNotIn("](javascript:", markdown)


class SecurityTest(unittest.TestCase):
    """Проверки защиты от Liquid-вставок и небезопасных ссылок."""

    def test_liquid_constructs_are_escaped(self) -> None:
        """Конструкции Liquid из ответа модели не исполняются Jekyll."""
        publication = make_publication(title="Новость", link="https://example.org/1")
        event = make_event(
            [publication.publication_id],
            fact="{{ site.pages }} {% include something %}",
        )

        markdown = render_markdown([event], [publication], "2026-12-03")

        self.assertNotIn("{{", markdown)
        self.assertNotIn("{%", markdown)
        self.assertIn("&#123;&#123; site.pages &#125;&#125;", markdown)
        self.assertIn("&#123;% include something %&#125;", markdown)

    def test_plain_braces_become_entities(self) -> None:
        """Обычные фигурные скобки остаются скобками при отображении."""
        self.assertEqual(_escape_html("Функция {x}"), "Функция &#123;x&#125;")
        self.assertEqual(_escape_html("{ }"), "&#123; &#125;")

        publication = make_publication(title="Новость", link="https://example.org/1")
        event = make_event([publication.publication_id], fact="Множество {a, b}")
        markdown = render_markdown([event], [publication], "2026-12-03")
        self.assertIn("Множество &#123;a, b&#125;", markdown)

    def test_url_with_spaces_or_controls_rejected(self) -> None:
        """Пробелы и управляющие символы недопустимы в ссылке."""
        for url in (
            "https://example.org/a b",
            "https://example.org/a\tb",
            "https://example.org/a\nb",
            "https://example.org/a\x00b",
            "https://example.org/a\x7fb",
        ):
            with self.subTest(url=url):
                self.assertIsNone(_safe_link(url))

    def test_url_with_dangerous_chars_rejected(self) -> None:
        """Кавычки, угловые скобки и непарные скобки отклоняются."""
        for url in (
            "https://example.org/<script>",
            "https://example.org/a>b",
            'https://example.org/a"b',
            "https://example.org/a'b",
            "https://example.org/a{b}c",
            "https://example.org/a)b",
            "https://example.org/a(b",
        ):
            with self.subTest(url=url):
                self.assertIsNone(_safe_link(url))

    def test_valid_https_with_params_allowed(self) -> None:
        """Параметры, амперсанды и кириллица не мешают ссылке."""
        url = "https://example.org/news?id=1&lang=ru&q=тест"
        self.assertEqual(_safe_link(url), url)

        wiki = "https://ru.wikipedia.org/wiki/Пример_(значения)"
        self.assertEqual(_safe_link(wiki), wiki)

    def test_scheme_check_ignores_case_and_blocks_others(self) -> None:
        """Схема проверяется без учёта регистра, опасные схемы запрещены."""
        self.assertEqual(_safe_link("HTTPS://EXAMPLE.ORG/x"), "HTTPS://EXAMPLE.ORG/x")

        for url in (
            "javascript:alert(1)",
            "JavaScript:alert(1)",
            "data:text/html,<b>x</b>",
            "//example.org/x",
            "ftp://example.org/x",
            "mailto:a@example.org",
        ):
            with self.subTest(url=url):
                self.assertIsNone(_safe_link(url))


class SelectionWithHintsTest(unittest.TestCase):
    """Проверки отбора с темами, определёнными классификатором."""

    def test_topic_comes_from_classifier_not_source(self) -> None:
        """Тема берётся из содержания, а не из тем источника."""
        publication = make_publication(
            title="Электромобили впервые обогнали гибриды в продажах",
            topics=("oil_gas", "energy"),
        )
        hints = make_hints([publication])

        by_auto = select_publications(
            [publication], quotas={"auto": 1}, hints=hints
        )
        by_source = select_publications(
            [publication], quotas={"oil_gas": 1}, hints=hints
        )

        self.assertEqual([item.publication_id for item in by_auto], [publication.publication_id])
        self.assertEqual(by_source, [])

    def test_uncertain_can_occupy_quota(self) -> None:
        """Неуверенная тема всё равно занимает свою квоту."""
        publication = make_publication(title="Суд обязал Apple выплатить штраф")
        hints = make_hints([publication])

        selected = select_publications(
            [publication], quotas={"tech": 1}, hints=hints
        )

        self.assertEqual(len(selected), 1)
        self.assertTrue(hints[publication.publication_id].low_confidence)

    def test_unknown_does_not_occupy_quota(self) -> None:
        """Без тематического сигнала публикация квоту не занимает."""
        publication = make_publication(title="Политическая новость без маркеров")
        hints = make_hints([publication])

        selected = select_publications(
            [publication], quotas={"tech": 1}, hints=hints
        )

        self.assertEqual(selected, [])
        self.assertEqual(hints[publication.publication_id].confidence, "unknown")

    def test_default_quotas_cover_eight_directions(self) -> None:
        """Квоты покрывают все восемь направлений, а не пять старых тем."""
        self.assertEqual(set(DEFAULT_QUOTAS), set(TOPIC_ORDER))
        self.assertEqual(DEFAULT_QUOTAS["oil_gas"], 4)
        self.assertEqual(DEFAULT_QUOTAS["gaming"], 2)

    def test_source_cap_preserved_with_hints(self) -> None:
        """Лимит на источник продолжает действовать."""
        publications = [
            make_publication(title=f"Электромобиль {index}", source_id="one")
            for index in range(6)
        ]
        hints = make_hints(publications)

        selected = select_publications(
            publications, quotas={"auto": 10}, max_per_source=2, hints=hints
        )

        self.assertEqual(len(selected), 2)

    def test_limit_preserved_with_hints(self) -> None:
        """Общий лимит отбора продолжает действовать."""
        publications = [
            make_publication(title=f"Электромобиль {index}", source_id=f"s{index}")
            for index in range(5)
        ]
        hints = make_hints(publications)

        selected = select_publications(
            publications, quotas={"auto": 10}, limit=3, hints=hints
        )

        self.assertEqual(len(selected), 3)

    def test_selection_is_deterministic(self) -> None:
        """Одинаковый вход даёт одинаковый результат."""
        publications = [
            make_publication(
                title=f"Электромобиль {index}",
                source_id=f"s{index}",
                published=f"2026-12-03T1{index}:00:00Z",
            )
            for index in range(5)
        ]
        hints = make_hints(publications)

        first = [
            item.publication_id
            for item in select_publications(publications, quotas={"auto": 10}, hints=hints)
        ]
        second = [
            item.publication_id
            for item in select_publications(publications, quotas={"auto": 10}, hints=hints)
        ]

        self.assertEqual(first, second)

    def test_auto_and_energy_topics_are_not_lost(self) -> None:
        """Новые темы auto и energy получают свои квоты."""
        electric = make_publication(
            title="Honda начнёт производство электромобиля в Индии",
            source_id="auto_source",
        )
        nuclear = make_publication(
            title="Армения рассматривает строительство новой АЭС",
            source_id="energy_source",
        )
        hints = make_hints([electric, nuclear])

        selected = select_publications(
            [electric, nuclear],
            quotas={"auto": 1, "energy": 1},
            hints=hints,
        )

        self.assertEqual(
            {item.publication_id for item in selected},
            {electric.publication_id, nuclear.publication_id},
        )


class FrontMatterStructureTest(unittest.TestCase):
    """Проверки структурированного front matter выпуска."""

    @staticmethod
    def _events() -> list[dict]:
        return [
            make_event(["p1"], title="Первое событие", fact="Факт первого события.", topic="energy"),
            make_event(["p2"], title="Второе событие", fact="Факт второго события.", topic="tech"),
            make_event(["p3"], title="Третье событие", fact="Факт третьего события.", topic="energy"),
            make_event(["p4"], title="Четвёртое событие", fact="Факт четвёртого события.", topic="economy_ru"),
        ]

    def _meta(self, events, date="2026-12-03") -> tuple[dict, str]:
        text = build_front_matter(date, events)
        return yaml.safe_load(text.split("---\n", 2)[1]), text

    def test_front_matter_contains_new_sections(self) -> None:
        """Front matter содержит lead, highlights и topics."""
        meta, _ = self._meta(self._events())

        self.assertIn("lead", meta)
        self.assertIn("highlights", meta)
        self.assertIn("topics", meta)
        self.assertEqual(meta["layout"], "digest")
        self.assertEqual(meta["date"], "2026-12-03")

    def test_lead_matches_first_event(self) -> None:
        """Lead — первое событие с фактом, контекстом и значимостью."""
        events = self._events()
        meta, _ = self._meta(events)

        self.assertEqual(meta["lead"]["title"], events[0]["title"])
        self.assertEqual(meta["lead"]["topic"], "energy")
        self.assertEqual(meta["lead"]["context"], events[0]["context"])
        self.assertEqual(meta["lead"]["significance"], events[0]["significance"])
        self.assertTrue(meta["lead"]["summary"].startswith("Факт первого"))

    def test_highlights_follow_lead_without_duplicate(self) -> None:
        """Highlights — события 2–4, lead в них не повторяется."""
        events = self._events()
        meta, _ = self._meta(events)

        titles = [item["title"] for item in meta["highlights"]]
        self.assertEqual(titles, [events[1]["title"], events[2]["title"], events[3]["title"]])
        self.assertNotIn(meta["lead"]["title"], titles)

    def test_single_event_has_empty_highlights(self) -> None:
        """Одно событие: lead есть, highlights пуст."""
        events = [make_event(["p1"], title="Единственное", topic="tech")]
        meta, _ = self._meta(events)

        self.assertEqual(meta["lead"]["title"], "Единственное")
        self.assertEqual(meta["highlights"], [])

    def test_two_events_have_one_highlight(self) -> None:
        """Два события: в highlights попадает только второе."""
        events = [
            make_event(["p1"], title="Первое", topic="tech"),
            make_event(["p2"], title="Второе", topic="tech"),
        ]
        meta, _ = self._meta(events)

        self.assertEqual(len(meta["highlights"]), 1)
        self.assertEqual(meta["highlights"][0]["title"], "Второе")

    def test_topics_only_present_themes(self) -> None:
        """В topics только реально присутствующие темы."""
        meta, _ = self._meta(self._events())
        ids = [item["id"] for item in meta["topics"]]

        self.assertEqual(ids, ["economy_ru", "energy", "tech"])

    def test_other_topic_excluded(self) -> None:
        """Тема other не попадает в topics."""
        events = self._events() + [
            make_event(["p5"], title="Прочее событие", topic="other")
        ]
        meta, _ = self._meta(events)

        ids = [item["id"] for item in meta["topics"]]
        self.assertNotIn("other", ids)

    def test_topic_counts_match_events(self) -> None:
        """Счётчики тем совпадают с числом событий."""
        meta, _ = self._meta(self._events())
        counts = {item["id"]: item["count"] for item in meta["topics"]}

        self.assertEqual(counts["energy"], 2)
        self.assertEqual(counts["tech"], 1)
        self.assertEqual(counts["economy_ru"], 1)

    def test_topic_order_matches_topic_order(self) -> None:
        """Порядок topics соответствует TOPIC_ORDER."""
        events = [
            make_event(["p1"], title="Авто", topic="auto"),
            make_event(["p2"], title="Нефть", topic="oil_gas"),
            make_event(["p3"], title="Экономика", topic="economy_ru"),
            make_event(["p4"], title="Энергетика", topic="energy"),
            make_event(["p5"], title="Тех", topic="tech"),
        ]
        meta, _ = self._meta(events)

        self.assertEqual(
            [item["id"] for item in meta["topics"]],
            ["oil_gas", "economy_ru", "energy", "tech", "auto"],
        )

    def test_special_characters_do_not_break_yaml(self) -> None:
        """Кавычки, двоеточия, решётки, переносы и script не ломают YAML."""
        title = 'Заголовок: "кавычки", # решётка, ---, <script>alert(1)</script>, {{ liquid }}'
        fact = "Первая строка\nВторая строка: с двоеточием & амперсандом"

        meta, _ = self._meta(
            [make_event(["p1"], title=title, fact=fact, topic="tech")]
        )

        self.assertEqual(meta["lead"]["title"], title)
        self.assertTrue(meta["lead"]["summary"].startswith("Первая строка"))
        self.assertIn("<script>", meta["lead"]["title"])
        self.assertIn("{{ liquid }}", meta["lead"]["title"])

    def test_yaml_keeps_raw_text_not_html_escaped(self) -> None:
        """В YAML хранится исходный текст, без HTML-экранирования."""
        title = "AT&T <b>тест</b> [ссылка] {liquid}"
        meta, _ = self._meta(
            [make_event(["p1"], title=title, fact=title, topic="tech")]
        )

        self.assertEqual(meta["lead"]["title"], title)
        self.assertNotIn("&lt;", meta["lead"]["title"])
        self.assertNotIn("&amp;", meta["lead"]["title"])

    def test_front_matter_is_deterministic(self) -> None:
        """Одинаковые события дают одинаковый front matter."""
        events = self._events()
        first = build_front_matter("2026-12-03", events)
        second = build_front_matter("2026-12-03", events)

        self.assertEqual(first, second)

    def test_summary_limit_and_word_boundary(self) -> None:
        """Summary не длиннее лимита и не обрывает слово.

        У текста без точек нет границы предложения, поэтому анонс режется
        по границе слова и завершается многоточием.
        """
        fact = "слово " * 60
        meta, _ = self._meta([make_event(["p1"], title="Тест", fact=fact, topic="tech")])
        summary = meta["lead"]["summary"]

        self.assertLessEqual(len(summary), 180)
        self.assertTrue(summary.endswith("…"))
        body = summary[:-1].rstrip()
        self.assertTrue(fact.startswith(body))
        self.assertEqual(fact[len(body)], " ")
        self.assertFalse(body.endswith("слов"))

    def test_summary_does_not_break_html_entity(self) -> None:
        """Обрезка не оставляет оборванную HTML-сущность."""
        fact = "а" * 178 + "&#91;"
        meta, _ = self._meta([make_event(["p1"], title="Тест", fact=fact, topic="tech")])
        summary = meta["lead"]["summary"]

        self.assertNotIn("&", summary)
        self.assertFalse(summary.endswith("#"))

    def test_missing_fields_do_not_raise(self) -> None:
        """Отсутствующие поля события не роняют front matter."""
        base = {"publication_ids": ["p1"], "topic": "tech"}
        fields = ("title", "fact", "context", "significance")

        for missing in fields:
            event = dict(base)
            for field in fields:
                if field != missing:
                    event[field] = f"значение {field}"
            with self.subTest(missing=missing):
                meta, _ = self._meta([event])
                key = "summary" if missing == "fact" else missing
                self.assertEqual(meta["lead"][key], "")
                self.assertEqual(meta["lead"]["topic"], "tech")

    def test_unknown_topic_goes_to_other(self) -> None:
        """Неизвестная тема — other, в topics не попадает."""
        meta, _ = self._meta([make_event(["p1"], title="X", topic="weather")])

        self.assertEqual(meta["lead"]["topic"], "other")
        self.assertEqual(meta["topics"], [])

    def test_topic_names_are_unified(self) -> None:
        """Названия тем одинаковы в TOPIC_TITLES, include и topics."""
        expected = {
            "oil_gas": "Нефть и газ",
            "economy_ru": "Экономика России",
            "economy_global": "Мировая экономика",
            "energy": "Энергетика",
            "tech": "Технологии и ИИ",
            "gadgets": "Потребительская электроника",
            "auto": "Автомобили и автотехнологии",
            "gaming": "Игровая индустрия и устройства",
        }
        for topic, name in expected.items():
            with self.subTest(topic=topic):
                self.assertEqual(TOPIC_TITLES[topic], name)

        include = (PROJECT_ROOT / "_includes" / "topic-name.html").read_text(
            encoding="utf-8"
        )
        for name in expected.values():
            self.assertIn(name, include)
        # Старый код остаётся в шаблоне: архивные выпуски должны читаться.
        self.assertIn('when "economy"', include)

        meta, _ = self._meta(self._events())
        for topic in meta["topics"]:
            self.assertEqual(topic["name"], TOPIC_TITLES[topic["id"]])

    def test_empty_events(self) -> None:
        """Пустой список: lead null, highlights и topics пустые."""
        meta, _ = self._meta([])

        self.assertIsNone(meta["lead"])
        self.assertEqual(meta["highlights"], [])
        self.assertEqual(meta["topics"], [])


class LegacyReadingTest(unittest.TestCase):
    """Старые коды читаются, но новые данные их не порождают."""

    def test_legacy_economy_is_resolved_by_content(self) -> None:
        """Старый ``economy`` различается по центру влияния, а не угадывается."""
        russian = {
            "topic": "economy",
            "title": "Банк России сохранил ключевую ставку",
            "fact": "Регулятор оставил ставку без изменений.",
        }
        global_event = {
            "topic": "economy",
            "title": "ФРС сохранила ставку",
            "fact": "Федеральный резерв не изменил диапазон.",
        }

        self.assertEqual(_event_topic(russian), "economy_ru")
        self.assertEqual(_event_topic(global_event), "economy_global")

    def test_shared_legacy_tech_stays_tech(self) -> None:
        """``tech`` общий для схем: старое значение не переписывается по тексту."""
        smartphone = {
            "topic": "tech",
            "title": "Samsung представила Galaxy S26",
            "fact": "Анонс смартфона с новым экраном.",
        }
        chips = {
            "topic": "tech",
            "title": "TSMC начала выпуск 2-нм чипов",
            "fact": "Производство полупроводников выросло.",
        }

        self.assertEqual(_event_topic(smartphone), "tech")
        self.assertEqual(_event_topic(chips), "tech")

    def test_legacy_topic_without_signal_goes_to_other(self) -> None:
        """Если содержание не различает старый код, тема не выдумывается."""
        event = {
            "topic": "economy",
            "title": "Событие без тематических маркеров",
            "fact": "Подробности не приводятся.",
        }

        self.assertEqual(_event_topic(event), "other")

    def test_old_pool_topics_still_occupy_new_quota(self) -> None:
        """Старый пул ``economy`` занимает квоту нового направления."""
        publication = make_publication(topics=("economy",))

        self.assertEqual(_topic_of(publication, {"economy_global": 1}), "economy_global")
        self.assertEqual(_topic_of(publication, {"economy_ru": 1}), "economy_ru")
        self.assertIsNone(_topic_of(publication, {"energy": 1}))

    def test_day_precision_is_not_rendered_as_midnight(self) -> None:
        """Дата без времени не показывается как 00:00 UTC."""
        self.assertEqual(_format_datetime("2026-12-04"), "04.12.2026 (дата без времени)")
        self.assertEqual(_format_datetime("2026-12-04T10:00:00Z"), "04.12.2026 10:00 UTC")
        self.assertEqual(_format_datetime(None), "дата не указана")


if __name__ == "__main__":
    unittest.main(verbosity=2)
