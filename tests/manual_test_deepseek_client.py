"""Автономный офлайн-тест клиента DeepSeek ``src/deepseek_client.py``.

Сеть не используется: HTTP-клиент подменяется заглушкой, поэтому тесты
проверяют формирование запроса, разбор ответа и обработку ошибок.
Настоящий ключ не требуется и нигде не хранится.

Запуск из корня проекта::

    python tests/manual_test_deepseek_client.py
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import httpx

# При прямом запуске файла корень проекта не попадает в sys.path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deepseek_client import (  # noqa: E402
    API_KEY_ENV,
    DEFAULT_API_URL,
    DEFAULT_MODEL,
    MODEL_ENV,
    ChatResult,
    DeepSeekError,
    DeepSeekHTTPError,
    DeepSeekResponseError,
    MissingAPIKeyError,
    THINKING_DISABLED,
    THINKING_ENABLED,
    chat_completion,
    load_environment,
    run_self_check,
)

#: Тестовый «ключ», который не должен попадать в сообщения об ошибках.
SECRET = "sk-test-SECRET-1234567890"


class FakeResponse:
    """Минимальная замена httpx.Response."""

    def __init__(self, status_code: int = 200, text: str = "") -> None:
        self.status_code = status_code
        self.text = text

    def json(self):
        return json.loads(self.text)


class FakeClient:
    """Запоминает запрос и возвращает заготовленный ответ или ошибку."""

    def __init__(self, response=None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.request: dict = {}

    def post(self, url, *, headers=None, json=None, timeout=None):
        self.request = {
            "url": url,
            "headers": headers,
            "json": json,
            "timeout": timeout,
        }
        if self.error is not None:
            raise self.error
        return self.response


def success_body(
    text: str = "Ежедневная сводка новостей.",
    model: str = DEFAULT_MODEL,
    usage: dict | None = None,
) -> str:
    """Собрать тело успешного ответа Chat Completions."""
    payload = {
        "model": model,
        "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
    }
    if usage is not None:
        payload["usage"] = usage
    return json.dumps(payload, ensure_ascii=False)


class ChatCompletionTest(unittest.TestCase):
    """Проверки формирования запроса и разбора ответа."""

    def test_successful_response(self) -> None:
        """Успешный ответ разбирается: текст, модель, токены."""
        client = FakeClient(
            FakeResponse(
                200,
                success_body(
                    "Краткая сводка событий.",
                    usage={
                        "prompt_tokens": 12,
                        "completion_tokens": 5,
                        "total_tokens": 17,
                    },
                ),
            )
        )

        result = chat_completion("Привет", api_key=SECRET, client=client)

        self.assertIsInstance(result, ChatResult)
        self.assertEqual(result.text, "Краткая сводка событий.")
        self.assertEqual(result.model, DEFAULT_MODEL)
        self.assertEqual(result.prompt_tokens, 12)
        self.assertEqual(result.completion_tokens, 5)
        self.assertEqual(result.total_tokens, 17)
        self.assertEqual(result.finish_reason, "stop")

    def test_request_payload(self) -> None:
        """Запрос уходит на нужный адрес с нужным телом и заголовком."""
        client = FakeClient(FakeResponse(200, success_body()))

        chat_completion(
            "Привет",
            system="Ты аналитик.",
            api_key=SECRET,
            max_tokens=50,
            temperature=0.2,
            client=client,
            timeout=30.0,
        )

        request = client.request
        self.assertEqual(request["url"], DEFAULT_API_URL)
        self.assertEqual(request["headers"]["Authorization"], f"Bearer {SECRET}")
        self.assertEqual(request["headers"]["Content-Type"], "application/json")
        self.assertEqual(request["timeout"], 30.0)

        payload = request["json"]
        self.assertEqual(payload["model"], DEFAULT_MODEL)
        self.assertFalse(payload["stream"])
        self.assertEqual(
            payload["thinking"],
            {"type": THINKING_DISABLED},
            "Thinking Mode должен быть явно отключён по умолчанию",
        )
        self.assertEqual(payload["max_tokens"], 50)
        self.assertEqual(payload["temperature"], 0.2)
        self.assertEqual(
            [message["role"] for message in payload["messages"]],
            ["system", "user"],
        )

    def test_thinking_can_be_enabled(self) -> None:
        """Thinking Mode можно включить явным параметром."""
        client = FakeClient(FakeResponse(200, success_body()))

        chat_completion("Привет", api_key=SECRET, client=client, thinking=True)

        self.assertEqual(
            client.request["json"]["thinking"], {"type": THINKING_ENABLED}
        )

    def test_model_from_environment(self) -> None:
        """Модель берётся из DEEPSEEK_MODEL, если не задана явно."""
        client = FakeClient(FakeResponse(200, success_body()))

        with patch.dict(os.environ, {MODEL_ENV: "deepseek-reasoner"}):
            chat_completion("Привет", api_key=SECRET, client=client)

        self.assertEqual(client.request["json"]["model"], "deepseek-reasoner")

    def test_usage_may_be_absent(self) -> None:
        """Без блока usage токены остаются None."""
        client = FakeClient(FakeResponse(200, success_body()))

        result = chat_completion("Привет", api_key=SECRET, client=client)

        self.assertIsNone(result.prompt_tokens)
        self.assertIsNone(result.completion_tokens)
        self.assertIsNone(result.total_tokens)

    # ------------------------------------------------------------------
    # Ошибки
    # ------------------------------------------------------------------

    def test_missing_api_key(self) -> None:
        """Без ключа запрос не выполняется."""
        client = FakeClient(FakeResponse(200, success_body()))

        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(MissingAPIKeyError) as ctx:
                chat_completion("Привет", client=client)

        self.assertIn(API_KEY_ENV, str(ctx.exception))
        self.assertEqual(client.request, {}, "Сеть не должна вызываться без ключа")

    def test_http_error(self) -> None:
        """HTTP-ошибка превращается в DeepSeekHTTPError со статусом."""
        client = FakeClient(
            FakeResponse(401, '{"error": {"message": "invalid credentials"}}')
        )

        with self.assertRaises(DeepSeekHTTPError) as ctx:
            chat_completion("Привет", api_key=SECRET, client=client)

        self.assertEqual(ctx.exception.status_code, 401)
        self.assertIn("401", str(ctx.exception))

    def test_network_error(self) -> None:
        """Сетевая ошибка превращается в DeepSeekError."""
        client = FakeClient(error=httpx.ConnectError("connection refused"))

        with self.assertRaises(DeepSeekError) as ctx:
            chat_completion("Привет", api_key=SECRET, client=client)

        self.assertIn("Сетевая ошибка", str(ctx.exception))

    def test_timeout_error(self) -> None:
        """Таймаут отмечается отдельным сообщением."""
        client = FakeClient(error=httpx.TimeoutException("too slow"))

        with self.assertRaises(DeepSeekError) as ctx:
            chat_completion("Привет", api_key=SECRET, client=client)

        self.assertIn("Таймаут", str(ctx.exception))

    def test_invalid_json(self) -> None:
        """Не-JSON ответ отклоняется."""
        client = FakeClient(FakeResponse(200, "это не json"))

        with self.assertRaises(DeepSeekResponseError):
            chat_completion("Привет", api_key=SECRET, client=client)

    def test_invalid_structure(self) -> None:
        """Некорректная структура ответа отклоняется."""
        bodies = (
            "{}",
            '{"choices": []}',
            '{"choices": [{"message": {}}]}',
            '{"choices": [{"message": {"content": 42}}]}',
        )
        for body in bodies:
            with self.subTest(body=body):
                client = FakeClient(FakeResponse(200, body))
                with self.assertRaises(DeepSeekResponseError):
                    chat_completion("Привет", api_key=SECRET, client=client)

    def test_key_is_not_leaked(self) -> None:
        """Ключ не попадает в сообщения об ошибках, даже если сервер его вернул."""
        client = FakeClient(
            FakeResponse(500, f'{{"error": "bad key {SECRET}"}}')
        )

        with self.assertRaises(DeepSeekError) as ctx:
            chat_completion("Привет", api_key=SECRET, client=client)

        message = str(ctx.exception)
        self.assertNotIn(SECRET, message, "Ключ не должен утекать в исключение")
        self.assertIn("***", message)

    def test_key_is_not_in_result(self) -> None:
        """В успешном результате нет ключа."""
        client = FakeClient(FakeResponse(200, success_body()))

        result = chat_completion("Привет", api_key=SECRET, client=client)

        self.assertNotIn(SECRET, repr(result))


class EnvironmentTest(unittest.TestCase):
    """Проверки загрузки .env и ручной проверки."""

    def test_load_environment_reads_file(self) -> None:
        """.env читается, значения попадают в окружение."""
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "NEWSDIGEST_TEST_VALUE=hello\n# комментарий\n", encoding="utf-8"
            )
            self.addCleanup(os.environ.pop, "NEWSDIGEST_TEST_VALUE", None)

            loaded = load_environment(env_path)

            self.assertTrue(loaded)
            self.assertEqual(os.environ.get("NEWSDIGEST_TEST_VALUE"), "hello")

    def test_load_environment_missing_file(self) -> None:
        """Отсутствующий .env — не ошибка."""
        self.assertFalse(load_environment(PROJECT_ROOT / "нет-такого-файла.env"))

    def test_self_check_without_key(self) -> None:
        """Без ключа ручная проверка возвращает 2 и не ходит в сеть."""
        out, err = io.StringIO(), io.StringIO()

        with patch.dict(os.environ, {}, clear=True), patch(
            "src.deepseek_client.load_environment", return_value=False
        ), redirect_stdout(out), redirect_stderr(err):
            code = run_self_check()

        self.assertEqual(code, 2)
        self.assertIn("Ключ не настроен", err.getvalue())

    def test_self_check_success(self) -> None:
        """Успешная проверка печатает ответ и возвращает 0."""
        result = ChatResult("Тестовый ответ.", "deepseek-flash", 10, 5, 15, "stop")
        out, err = io.StringIO(), io.StringIO()

        with patch(
            "src.deepseek_client.load_environment", return_value=True
        ), patch(
            "src.deepseek_client.chat_completion", return_value=result
        ), redirect_stdout(out), redirect_stderr(err):
            code = run_self_check()

        self.assertEqual(code, 0)
        self.assertIn("Тестовый ответ.", out.getvalue())
        self.assertIn("total=15", out.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
