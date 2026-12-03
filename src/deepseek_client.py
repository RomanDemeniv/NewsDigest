"""Минимальный клиент DeepSeek Chat Completions API.

Только транспорт: отправка сообщений и разбор ответа. Никакой новостной
аналитики, промптов выпуска и интеграции с pipeline здесь нет.

Ключ берётся **только** из переменной окружения ``DEEPSEEK_API_KEY``.
Модель — из ``DEEPSEEK_MODEL``, по умолчанию ``deepseek-flash``.
Ключ никогда не попадает в сообщения об ошибках: он вырезается из любого
текста ответа и не включается в исключения.

Проверка вручную (после того как вы создадите ``.env``)::

    python -m src.deepseek_client

Скрипт делает один короткий запрос и печатает ответ и расход токенов.
Без ключа он завершается с кодом 2 и в сеть не ходит.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

__all__ = [
    "API_KEY_ENV",
    "DEFAULT_API_URL",
    "DEFAULT_MODEL",
    "ChatResult",
    "DeepSeekError",
    "DeepSeekHTTPError",
    "DeepSeekResponseError",
    "MissingAPIKeyError",
    "chat_completion",
    "load_environment",
    "run_self_check",
]

#: Адрес Chat Completions API.
DEFAULT_API_URL = "https://api.deepseek.com/chat/completions"

#: Модель по умолчанию.
DEFAULT_MODEL = "deepseek-flash"

#: Таймаут запроса в секундах.
DEFAULT_TIMEOUT = 60.0

#: Имена переменных окружения.
API_KEY_ENV = "DEEPSEEK_API_KEY"
MODEL_ENV = "DEEPSEEK_MODEL"

#: Сколько символов тела ошибки показывать в сообщении.
ERROR_BODY_LIMIT = 300

#: Значения параметра ``thinking`` в Chat Completions API.
THINKING_DISABLED = "disabled"
THINKING_ENABLED = "enabled"


class DeepSeekError(Exception):
    """Базовая ошибка клиента DeepSeek."""


class MissingAPIKeyError(DeepSeekError):
    """Не задан ключ API."""


class DeepSeekHTTPError(DeepSeekError):
    """Сервер вернул HTTP-ошибку."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class DeepSeekResponseError(DeepSeekError):
    """Ответ получен, но его нельзя разобрать."""


@dataclass(slots=True)
class ChatResult:
    """Результат одного запроса.

    Атрибуты:
        text: Текст ответа модели.
        model: Модель, которой ответил сервер.
        prompt_tokens: Токенов во входе (если сервер сообщил).
        completion_tokens: Токенов в ответе (если сервер сообщил).
        total_tokens: Всего токенов (если сервер сообщил).
        finish_reason: Причина завершения (``stop``, ``length`` и т.п.).
    """

    text: str
    model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    finish_reason: str | None = None


def load_environment(path: str | Path = ".env") -> bool:
    """Подгрузить ``.env``, если он существует.

    Существующие переменные окружения не перезаписываются. Отсутствие файла
    ошибкой не считается.

    Возвращает:
        ``True``, если файл найден и прочитан.
    """
    env_path = Path(path)
    if not env_path.is_file():
        return False
    load_dotenv(env_path, override=False)
    return True


def _redact(text: str, secret: str | None) -> str:
    """Убрать секрет из текста перед выводом в ошибку."""
    if secret and secret in text:
        return text.replace(secret, "***")
    return text


def _usage_int(usage: Any, name: str) -> int | None:
    """Аккуратно достать целое из блока usage."""
    if not isinstance(usage, dict):
        return None
    value = usage.get(name)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def chat_completion(
    prompt: str,
    *,
    system: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    api_url: str = DEFAULT_API_URL,
    timeout: float = DEFAULT_TIMEOUT,
    max_tokens: int | None = None,
    temperature: float | None = None,
    thinking: bool = False,
    client: httpx.Client | None = None,
) -> ChatResult:
    """Отправить запрос в DeepSeek и вернуть ответ.

    Аргументы:
        prompt: Текст пользовательского сообщения.
        system: Необязательное системное сообщение.
        model: Модель. По умолчанию ``DEEPSEEK_MODEL`` или ``deepseek-flash``.
        api_key: Ключ. По умолчанию ``DEEPSEEK_API_KEY``.
        api_url: Адрес API.
        timeout: Таймаут запроса в секундах.
        max_tokens: Ограничение длины ответа.
        temperature: Температура генерации.
        thinking: Включать ли режим размышлений. По умолчанию ``False``:
            в запрос уходит ``thinking: {"type": "disabled"}``, потому что
            DeepSeek включает Thinking Mode по умолчанию, а для нашей задачи
            он не нужен и расходует токены.
        client: Готовый ``httpx.Client`` (используется в тестах и повторных
            вызовах).

    Возвращает:
        :class:`ChatResult` с текстом и расходом токенов.

    Исключения:
        MissingAPIKeyError: ключ не задан.
        DeepSeekHTTPError: сервер вернул статус ≥ 400.
        DeepSeekResponseError: ответ не является ожидаемым JSON.
        DeepSeekError: сеть, таймаут.

    Ключ не попадает в тексты исключений: он вырезается из тела ошибки.
    """
    resolved_key = (api_key or os.environ.get(API_KEY_ENV) or "").strip()
    if not resolved_key:
        raise MissingAPIKeyError(
            f"Не задан ключ DeepSeek API. Установите переменную окружения {API_KEY_ENV}."
        )

    resolved_model = model or os.environ.get(MODEL_ENV) or DEFAULT_MODEL

    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload: dict[str, Any] = {
        "model": resolved_model,
        "messages": messages,
        "stream": False,
        # Thinking Mode у DeepSeek включён по умолчанию, поэтому состояние
        # задаётся явно в каждом запросе.
        "thinking": {"type": THINKING_ENABLED if thinking else THINKING_DISABLED},
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    headers = {
        "Authorization": f"Bearer {resolved_key}",
        "Content-Type": "application/json",
    }

    try:
        if client is None:
            with httpx.Client(timeout=timeout) as own_client:
                response = own_client.post(api_url, headers=headers, json=payload)
        else:
            response = client.post(
                api_url, headers=headers, json=payload, timeout=timeout
            )
    except httpx.TimeoutException:
        # from None — чтобы в трейсбек не попал контекст с заголовками.
        raise DeepSeekError(
            f"Таймаут запроса к {api_url} ({timeout:g} с)"
        ) from None
    except httpx.HTTPError as exc:
        raise DeepSeekError(
            f"Сетевая ошибка при запросе к {api_url}: {type(exc).__name__}"
        ) from None

    if response.status_code >= 400:
        body = _redact((response.text or "")[:ERROR_BODY_LIMIT], resolved_key)
        raise DeepSeekHTTPError(
            f"DeepSeek API вернул HTTP {response.status_code}: {body}".strip(),
            status_code=response.status_code,
        )

    try:
        data = response.json()
    except (json.JSONDecodeError, ValueError):
        raise DeepSeekResponseError(
            "Ответ DeepSeek API не является корректным JSON"
        ) from None

    if not isinstance(data, dict):
        raise DeepSeekResponseError(
            "Ответ DeepSeek API имеет неожидаемую структуру: ожидался объект"
        )

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise DeepSeekResponseError(
            "В ответе DeepSeek API отсутствует непустой список choices"
        )

    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        raise DeepSeekResponseError("Элемент choices имеет неожидаемый формат")

    message = first_choice.get("message")
    if not isinstance(message, dict):
        raise DeepSeekResponseError("В ответе DeepSeek API отсутствует message")

    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise DeepSeekResponseError("В ответе DeepSeek API нет текста")

    usage = data.get("usage")
    answer_model = data.get("model")
    finish_reason = first_choice.get("finish_reason")

    return ChatResult(
        text=content.strip(),
        model=answer_model if isinstance(answer_model, str) else resolved_model,
        prompt_tokens=_usage_int(usage, "prompt_tokens"),
        completion_tokens=_usage_int(usage, "completion_tokens"),
        total_tokens=_usage_int(usage, "total_tokens"),
        finish_reason=finish_reason if isinstance(finish_reason, str) else None,
    )


#: Короткий запрос для ручной проверки подключения.
SELF_CHECK_PROMPT = (
    "Ответь на русском одним коротким предложением: "
    "что такое ежедневная новостная сводка?"
)


def run_self_check() -> int:
    """Ручная проверка API: один короткий запрос и печать результата.

    Коды возврата:
        ``0`` — ответ получен;
        ``2`` — не настроен ключ;
        ``1`` — ошибка запроса.
    """
    load_environment()

    try:
        result = chat_completion(
            SELF_CHECK_PROMPT,
            max_tokens=80,
            temperature=0.0,
        )
    except MissingAPIKeyError as exc:
        print(f"Ключ не настроен: {exc}", file=sys.stderr)
        print("Создайте .env на основе .env.example и добавьте свой ключ.", file=sys.stderr)
        return 2
    except DeepSeekError as exc:
        print(f"Ошибка запроса: {exc}", file=sys.stderr)
        return 1

    print("Ответ модели:")
    print(result.text)
    print(f"Модель: {result.model}")
    print(
        "Токены: "
        f"prompt={result.prompt_tokens} "
        f"completion={result.completion_tokens} "
        f"total={result.total_tokens}"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

    raise SystemExit(run_self_check())
