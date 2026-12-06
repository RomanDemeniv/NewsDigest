"""Офлайн-тест клиента Search/Fetch API ``src/search_client.py``.

Сеть не используется: HTTP-клиент подменяется фейком, который возвращает
заранее заданные ответы. Проверяются разбор ответа, ограничения запроса,
повторы и то, что ключ не попадает в тексты ошибок.

Запуск из корня проекта::

    python tests/manual_test_search_client.py
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx  # noqa: E402

from src.deepseek_client import (  # noqa: E402
    DeepSeekError,
    DeepSeekHTTPError,
    DeepSeekResponseError,
    MissingAPIKeyError,
)
from src.search_client import (  # noqa: E402
    DEFAULT_FETCH_URL,
    DEFAULT_SEARCH_URL,
    MAX_FETCH_URL,
    MAX_QUERY_CHARS,
    FetchedPage,
    SearchHit,
    fetch_page,
    parse_fetch_payload,
    parse_search_payload,
    search,
)

SECRET = "sk-test-secret-key"


class FakeResponse:
    """Ответ HTTP-клиента с заданным статусом и телом."""

    def __init__(
        self,
        status_code: int = 200,
        payload: object | None = None,
        text: str | None = None,
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text if text is not None else "{}"

    def json(self) -> object:
        """Вернуть тело ответа или имитировать не-JSON."""
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


class FakeClient:
    """HTTP-клиент, отдающий заранее подготовленные ответы по порядку."""

    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def post(self, url, headers=None, json=None, timeout=None):  # noqa: A002
        """Записать вызов и вернуть следующий ответ."""
        self.calls.append(
            {"url": url, "headers": headers, "json": json, "timeout": timeout}
        )
        if not self.responses:
            raise AssertionError("лишний HTTP-запрос")
        return self.responses.pop(0)


def hit_payload(**overrides: object) -> dict:
    """Элемент ответа Search API с разумными значениями по умолчанию."""
    item = {
        "rerank_score": 2.2,
        "title": "Заголовок статьи",
        "url": "https://example.org/news/1",
        "snippet": "Короткая выдержка",
        "summary": "Расширенное описание события.",
        "content": "",
        "site_name": "Example News",
        "site_icon": None,
        "date": "2026-12-03T10:00:00+00:00",
        "authority": 3,
    }
    item.update(overrides)
    return item


class ParseSearchPayloadTest(unittest.TestCase):
    """Разбор ответа Search API."""

    def test_maps_all_fields(self) -> None:
        """Все поля результата переносятся в SearchHit."""
        hits = parse_search_payload({"results": [hit_payload()]})

        self.assertEqual(len(hits), 1)
        hit = hits[0]
        self.assertIsInstance(hit, SearchHit)
        self.assertEqual(hit.title, "Заголовок статьи")
        self.assertEqual(hit.url, "https://example.org/news/1")
        self.assertEqual(hit.summary, "Расширенное описание события.")
        self.assertEqual(hit.site_name, "Example News")
        self.assertEqual(hit.date, "2026-12-03T10:00:00+00:00")
        self.assertEqual(hit.authority, 3)
        self.assertAlmostEqual(hit.rerank_score or 0.0, 2.2)

    def test_empty_results_is_normal(self) -> None:
        """Пустая выдача — нормальный ответ, а не ошибка."""
        self.assertEqual(parse_search_payload({"results": []}), [])

    def test_broken_items_are_skipped(self) -> None:
        """Непригодные элементы пропускаются, остальные сохраняются."""
        payload = {
            "results": [
                "не объект",
                {"title": "Без ссылки"},
                {"url": "https://example.org/no-title"},
                {"title": "FTP-ссылка", "url": "ftp://example.org/x"},
                hit_payload(),
            ]
        }

        hits = parse_search_payload(payload)

        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].url, "https://example.org/news/1")

    def test_null_fields_become_none_or_empty(self) -> None:
        """null в дате и авторе остаётся отсутствием значения."""
        payload = {
            "results": [
                hit_payload(date=None, site_name=None, authority=-1, summary=None)
            ]
        }
        hit = parse_search_payload(payload)[0]

        self.assertIsNone(hit.date)
        self.assertIsNone(hit.site_name)
        self.assertEqual(hit.authority, -1)
        self.assertEqual(hit.summary, "")

    def test_missing_results_raises(self) -> None:
        """Ответ без списка results — ошибка структуры."""
        with self.assertRaises(DeepSeekResponseError):
            parse_search_payload({"items": []})


class SearchRequestTest(unittest.TestCase):
    """Проверка запроса к Search API."""

    def test_sends_authorization_and_payload(self) -> None:
        """Ключ уходит в заголовке, count — в теле запроса."""
        client = FakeClient([FakeResponse(payload={"results": [hit_payload()]})])

        hits = search(
            "ключевая ставка lang:ru after:2026-12-04",
            count=5,
            api_key=SECRET,
            client=client,
        )

        self.assertEqual(len(hits), 1)
        call = client.calls[0]
        self.assertEqual(call["url"], DEFAULT_SEARCH_URL)
        self.assertEqual(call["headers"]["Authorization"], f"Bearer {SECRET}")
        self.assertEqual(call["json"], {
            "query": "ключевая ставка lang:ru after:2026-12-04",
            "count": 5,
        })

    def test_need_content_is_optional(self) -> None:
        """Текст страниц запрашивается только по явной просьбе."""
        client = FakeClient([FakeResponse(payload={"results": []})])
        search("q", api_key=SECRET, client=client, need_content=True)

        self.assertTrue(client.calls[0]["json"]["need_content"])

    def test_empty_query_rejected(self) -> None:
        """Пустой запрос не отправляется."""
        with self.assertRaises(ValueError):
            search("   ", api_key=SECRET, client=FakeClient([]))

    def test_too_long_query_rejected(self) -> None:
        """Запрос длиннее 128 символов отклоняется до отправки."""
        with self.assertRaises(ValueError):
            search("a" * (MAX_QUERY_CHARS + 1), api_key=SECRET, client=FakeClient([]))

    def test_bad_count_rejected(self) -> None:
        """count вне диапазона 1..50 отклоняется."""
        for count in (0, 51, True):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    search("q", count=count, api_key=SECRET, client=FakeClient([]))

    def test_missing_key_raises(self) -> None:
        """Без ключа запрос не выполняется."""
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}):
            with self.assertRaises(MissingAPIKeyError):
                search("q", client=FakeClient([]))

    def test_http_error_does_not_leak_key(self) -> None:
        """Ключ вырезается из текста ошибки."""
        client = FakeClient(
            [FakeResponse(status_code=401, text=f"invalid key {SECRET}")]
        )

        with self.assertRaises(DeepSeekHTTPError) as ctx:
            search("q", api_key=SECRET, client=client, max_retries=0)

        self.assertEqual(ctx.exception.status_code, 401)
        self.assertNotIn(SECRET, str(ctx.exception))
        self.assertIn("***", str(ctx.exception))

    def test_retry_on_429_then_success(self) -> None:
        """429 повторяется, результат второй попытки возвращается."""
        client = FakeClient(
            [
                FakeResponse(status_code=429, text="rate limited"),
                FakeResponse(payload={"results": [hit_payload()]}),
            ]
        )

        with patch("src.search_client.time.sleep"):
            hits = search("q", api_key=SECRET, client=client, max_retries=1)

        self.assertEqual(len(hits), 1)
        self.assertEqual(len(client.calls), 2)

    def test_no_retry_when_disabled(self) -> None:
        """При max_retries=0 повтор не выполняется."""
        client = FakeClient([FakeResponse(status_code=500, text="boom")])

        with self.assertRaises(DeepSeekHTTPError):
            search("q", api_key=SECRET, client=client, max_retries=0)

        self.assertEqual(len(client.calls), 1)

    def test_client_error_is_not_retried(self) -> None:
        """400 не повторяется: запрос нужно менять."""
        client = FakeClient([FakeResponse(status_code=400, text="bad request")])

        with self.assertRaises(DeepSeekHTTPError):
            search("q", api_key=SECRET, client=client, max_retries=2)

        self.assertEqual(len(client.calls), 1)

    def test_non_json_response_raises(self) -> None:
        """Ответ не-JSON даёт ошибку структуры."""
        client = FakeClient([FakeResponse(payload=None)])

        with self.assertRaises(DeepSeekResponseError):
            search("q", api_key=SECRET, client=client)

    def test_timeout_raises(self) -> None:
        """Таймаут превращается в ошибку DeepSeek без секрета."""

        class TimeoutClient:
            def post(self, *args, **kwargs):
                raise httpx.TimeoutException("timeout")

        with self.assertRaises(DeepSeekError) as ctx:
            search("q", api_key=SECRET, client=TimeoutClient(), max_retries=0)

        self.assertNotIn(SECRET, str(ctx.exception))

    def test_network_error_raises(self) -> None:
        """Сетевая ошибка описывается типом, без тела запроса."""

        class BrokenClient:
            def post(self, *args, **kwargs):
                raise httpx.ConnectError("no route")

        with self.assertRaises(DeepSeekError):
            search("q", api_key=SECRET, client=BrokenClient(), max_retries=0)


class ParseFetchPayloadTest(unittest.TestCase):
    """Разбор ответа Fetch API."""

    def test_returns_title_and_content(self) -> None:
        """Заголовок и текст страницы сохраняются."""
        page = parse_fetch_payload(
            {"title": "Статья", "content": "# Статья\n\nТекст."},
            "https://example.org/a",
        )

        self.assertIsInstance(page, FetchedPage)
        self.assertEqual(page.title, "Статья")
        self.assertIn("Текст.", page.content)
        self.assertFalse(page.truncated)

    def test_content_is_truncated(self) -> None:
        """Объём текста ограничивается max_chars."""
        page = parse_fetch_payload(
            {"title": "Длинная", "content": "x" * 100},
            "https://example.org/a",
            max_chars=10,
        )

        self.assertEqual(len(page.content), 10)
        self.assertTrue(page.truncated)

    def test_missing_content_raises(self) -> None:
        """Ответ без текста — ошибка."""
        with self.assertRaises(DeepSeekResponseError):
            parse_fetch_payload({"title": "Пусто", "content": ""}, "https://e.org")


class FetchRequestTest(unittest.TestCase):
    """Проверка запроса к Fetch API."""

    def test_sends_url(self) -> None:
        """Адрес страницы уходит отдельным запросом."""
        client = FakeClient(
            [FakeResponse(payload={"title": "T", "content": "Текст страницы"})]
        )

        page = fetch_page("https://example.org/article", api_key=SECRET, client=client)

        self.assertEqual(page.title, "T")
        self.assertEqual(client.calls[0]["url"], DEFAULT_FETCH_URL)
        self.assertEqual(
            client.calls[0]["json"], {"url": "https://example.org/article"}
        )

    def test_rejects_bad_urls(self) -> None:
        """Не-http, без хоста, с логином и слишком длинный URL отклоняются."""
        bad = [
            "ftp://example.org/x",
            "example.org/news",
            "https://user:pass@example.org/x",
            "https://example.org/" + "a" * MAX_FETCH_URL,
            "",
        ]
        for url in bad:
            with self.subTest(url=url[:40]):
                with self.assertRaises(ValueError):
                    fetch_page(url, api_key=SECRET, client=FakeClient([]))

    def test_not_found_raises_with_status(self) -> None:
        """404 означает недоступную страницу."""
        client = FakeClient([FakeResponse(status_code=404, text="not found")])

        with self.assertRaises(DeepSeekHTTPError) as ctx:
            fetch_page("https://example.org/x", api_key=SECRET, client=client, max_retries=0)

        self.assertEqual(ctx.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
