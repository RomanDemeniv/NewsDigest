"""Клиент DeepSeek Search API и Fetch API.

Транспортный модуль: он умеет ровно две вещи — искать страницы по запросу и
загружать одну страницу. Новостной логики, отбора событий и промптов здесь
нет.

Документация:

* Search — ``POST https://api.deepseek.com/v1/tools/search``;
* Fetch — ``POST https://api.deepseek.com/v1/tools/fetch``.

Тарификация: оба API стоят $0,75 за 1000 **успешных** запросов. Успешный
запрос — это HTTP 200 с непустым результатом; ошибки, пустая выдача и
таймауты не тарифицируются. ``count`` влияет только на число результатов.

Ограничения, которые соблюдает модуль:

* запрос — от 1 до 128 символов, не только пробелы;
* ``count`` — от 1 до 50;
* URL для Fetch — http/https, с хостом, без логина и пароля, до 8192 символов;
* ответ Fetch обрезается до ``max_chars`` символов: полные тексты статей
  целиком не сохраняются;
* при 408/429/5xx выполняется ограниченный повтор, остальные 4xx не
  повторяются;
* ключ никогда не попадает в тексты ошибок и не пишется в файлы.

Пример::

    from src.search_client import search, fetch_page

    hits = search("нефть добыча lang:ru after:2026-12-04", count=5)
    for hit in hits:
        print(hit.title, hit.url, hit.date)

    page = fetch_page(hits[0].url, max_chars=20000)
    print(page.title, len(page.content))
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

from .deepseek_client import (
    API_KEY_ENV,
    DeepSeekError,
    DeepSeekHTTPError,
    DeepSeekResponseError,
    MissingAPIKeyError,
    _redact,
)

__all__ = [
    "DEFAULT_FETCH_URL",
    "DEFAULT_SEARCH_URL",
    "MAX_FETCH_CONTENT",
    "MAX_FETCH_URL",
    "MAX_QUERY_CHARS",
    "MAX_RESULTS",
    "RETRY_STATUS",
    "FetchedPage",
    "SearchHit",
    "fetch_page",
    "parse_fetch_payload",
    "parse_search_payload",
    "search",
]

#: Адрес Search API.
DEFAULT_SEARCH_URL = "https://api.deepseek.com/v1/tools/search"

#: Адрес Fetch API.
DEFAULT_FETCH_URL = "https://api.deepseek.com/v1/tools/fetch"

#: Предел длины поискового запроса (документация Search API).
MAX_QUERY_CHARS = 128

#: Предел числа результатов на один запрос.
MAX_RESULTS = 50

#: Предел длины URL для Fetch API.
MAX_FETCH_URL = 8192

#: Сколько символов текста страницы возвращать по умолчанию.
MAX_FETCH_CONTENT = 200_000

#: Таймаут по умолчанию, секунды.
DEFAULT_TIMEOUT = 30.0

#: Статусы, при которых имеет смысл повторить запрос.
RETRY_STATUS = frozenset({408, 429, 500, 502, 503, 504})

#: Базовая пауза перед повтором, секунды.
RETRY_DELAY = 0.5

#: Сколько символов тела ошибки показывать в сообщении.
ERROR_BODY_LIMIT = 300


@dataclass(frozen=True, slots=True)
class SearchHit:
    """Один результат Search API.

    Атрибуты:
        title: Заголовок страницы.
        url: Адрес страницы.
        snippet: Короткая выдержка для интерфейса (100–200 символов).
        summary: Расширенное описание, пригодное для модели (600–800
            символов). Это **не** полный текст статьи.
        content: Текст страницы; пустой, если ``need_content`` не запрашивали.
        site_name: Название сайта или ``None``.
        date: Дата публикации по данным поиска (RFC 3339) или ``None``.
            ``None`` означает «дата неизвестна», а не «опубликовано сейчас».
        authority: Уровень авторитетности 0–4; ``-1`` — неизвестен.
        rerank_score: Оценка релевантности 0–3.
    """

    title: str
    url: str
    snippet: str = ""
    summary: str = ""
    content: str = ""
    site_name: str | None = None
    date: str | None = None
    authority: int | None = None
    rerank_score: float | None = None


@dataclass(frozen=True, slots=True)
class FetchedPage:
    """Результат Fetch API.

    Атрибуты:
        url: Запрошенный адрес.
        title: Заголовок страницы (может быть пустым).
        content: Markdown-текст страницы, уже обрезанный по ``max_chars``.
        truncated: ``True``, если текст пришлось обрезать.
    """

    url: str
    title: str
    content: str
    truncated: bool


def _resolve_key(api_key: str | None) -> str:
    """Взять ключ из аргумента или окружения; без ключа — ошибка."""
    resolved = (api_key or os.environ.get(API_KEY_ENV) or "").strip()
    if not resolved:
        raise MissingAPIKeyError(
            "Не задан ключ DeepSeek API. Установите переменную окружения "
            f"{API_KEY_ENV}."
        )
    return resolved


def _post(
    endpoint: str,
    payload: dict[str, object],
    *,
    api_key: str,
    timeout: float,
    max_retries: int,
    client: httpx.Client | None,
) -> dict[str, object]:
    """Отправить POST и вернуть разобранный JSON.

    Повтор выполняется только для 408/429/5xx и только ``max_retries`` раз:
    остальные ошибки означают, что запрос надо менять, а не повторять.
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    attempts = max(0, max_retries) + 1
    last_error: DeepSeekHTTPError | None = None

    for attempt in range(attempts):
        try:
            if client is None:
                with httpx.Client(timeout=timeout) as own_client:
                    response = own_client.post(endpoint, headers=headers, json=payload)
            else:
                response = client.post(
                    endpoint, headers=headers, json=payload, timeout=timeout
                )
        except httpx.TimeoutException:
            raise DeepSeekError(
                f"Таймаут запроса к {endpoint} ({timeout:g} с)"
            ) from None
        except httpx.HTTPError as exc:
            raise DeepSeekError(
                f"Сетевая ошибка при запросе к {endpoint}: {type(exc).__name__}"
            ) from None

        if response.status_code < 400:
            try:
                data = response.json()
            except (json.JSONDecodeError, ValueError):
                raise DeepSeekResponseError(
                    f"Ответ {endpoint} не является корректным JSON"
                ) from None
            if not isinstance(data, dict):
                raise DeepSeekResponseError(
                    f"Ответ {endpoint} имеет неожидаемую структуру: ожидался объект"
                )
            return data

        body = _redact((response.text or "")[:ERROR_BODY_LIMIT], api_key)
        error = DeepSeekHTTPError(
            f"DeepSeek API вернул HTTP {response.status_code}: {body}".strip(),
            status_code=response.status_code,
        )
        last_error = error
        if response.status_code not in RETRY_STATUS or attempt == attempts - 1:
            raise error
        time.sleep(RETRY_DELAY * (attempt + 1))

    # Сюда можно попасть только при attempts == 0.
    raise last_error or DeepSeekError(f"Запрос к {endpoint} не выполнен")


def _as_optional_text(value: object) -> str | None:
    """Строка или ``None``: пустые строки считаются отсутствием значения."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _as_int(value: object) -> int | None:
    """Целое число или ``None`` (``bool`` числом не считается)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _as_score(value: object) -> float | None:
    """Оценка релевантности или ``None``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def parse_search_payload(payload: object) -> list[SearchHit]:
    """Разобрать ответ Search API в список :class:`SearchHit`.

    Некорректные элементы пропускаются, а не роняют весь ответ: поиск может
    вернуть страницу без заголовка или со странной датой, и одна такая
    запись не должна отменять остальные.

    Исключения:
        DeepSeekResponseError: ответ не содержит списка ``results``.
    """
    if not isinstance(payload, dict):
        raise DeepSeekResponseError(
            "Ответ Search API должен быть объектом с полем 'results'"
        )
    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        raise DeepSeekResponseError(
            "В ответе Search API отсутствует список 'results'"
        )

    hits: list[SearchHit] = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        url = _as_optional_text(item.get("url"))
        title = _as_optional_text(item.get("title"))
        if not url or not title:
            # Без адреса результат бесполезен, без заголовка — не публикуется.
            continue
        if urlsplit(url).scheme not in {"http", "https"}:
            continue
        hits.append(
            SearchHit(
                title=title,
                url=url,
                snippet=_as_optional_text(item.get("snippet")) or "",
                summary=_as_optional_text(item.get("summary")) or "",
                content=_as_optional_text(item.get("content")) or "",
                site_name=_as_optional_text(item.get("site_name")),
                date=_as_optional_text(item.get("date")),
                authority=_as_int(item.get("authority")),
                rerank_score=_as_score(item.get("rerank_score")),
            )
        )
    return hits


def parse_fetch_payload(
    payload: object, url: str, *, max_chars: int = MAX_FETCH_CONTENT
) -> FetchedPage:
    """Разобрать ответ Fetch API и ограничить объём текста.

    Исключения:
        DeepSeekResponseError: в ответе нет поля ``content``.
    """
    if not isinstance(payload, dict):
        raise DeepSeekResponseError(
            "Ответ Fetch API должен быть объектом с полем 'content'"
        )
    content = payload.get("content")
    if not isinstance(content, str) or not content.strip():
        raise DeepSeekResponseError(
            "В ответе Fetch API нет текста страницы"
        )
    title = payload.get("title")
    resolved_title = title if isinstance(title, str) else ""

    limit = max(1, max_chars)
    truncated = len(content) > limit
    return FetchedPage(
        url=url,
        title=resolved_title.strip(),
        content=content[:limit] if truncated else content,
        truncated=truncated,
    )


def search(
    query: str,
    *,
    count: int = 10,
    need_content: bool = False,
    api_key: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    max_retries: int = 1,
    client: httpx.Client | None = None,
    endpoint: str = DEFAULT_SEARCH_URL,
) -> list[SearchHit]:
    """Выполнить один поисковый запрос.

    Аргументы:
        query: Запрос с операторами (``site:``, ``lang:``, ``after:``,
            ``before:`` и т. д.).
        count: Сколько результатов запросить (1–50).
        need_content: Запрашивать ли текст страниц. По умолчанию ``False``:
            описание результата не является полным текстом статьи.
        api_key: Ключ; по умолчанию ``DEEPSEEK_API_KEY``.
        timeout: Таймаут запроса в секундах.
        max_retries: Повторы при 408/429/5xx.
        client: Готовый ``httpx.Client`` (для тестов).
        endpoint: Адрес Search API.

    Возвращает:
        Список :class:`SearchHit`; пустой список — нормальный ответ «ничего
        не найдено».

    Исключения:
        MissingAPIKeyError: ключ не задан.
        DeepSeekHTTPError: сервер вернул статус ≥ 400.
        DeepSeekResponseError: ответ не разбирается.
        DeepSeekError: сеть или таймаут.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Поисковый запрос не может быть пустым")
    cleaned = query.strip()
    if len(cleaned) > MAX_QUERY_CHARS:
        raise ValueError(
            f"Поисковый запрос длиннее {MAX_QUERY_CHARS} символов: "
            f"{len(cleaned)}"
        )
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_RESULTS:
        raise ValueError(f"count должен быть целым числом от 1 до {MAX_RESULTS}")

    resolved_key = _resolve_key(api_key)
    payload: dict[str, object] = {"query": cleaned, "count": count}
    if need_content:
        payload["need_content"] = True

    data = _post(
        endpoint,
        payload,
        api_key=resolved_key,
        timeout=timeout,
        max_retries=max_retries,
        client=client,
    )
    return parse_search_payload(data)


def fetch_page(
    url: str,
    *,
    api_key: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    max_retries: int = 1,
    max_chars: int = MAX_FETCH_CONTENT,
    client: httpx.Client | None = None,
    endpoint: str = DEFAULT_FETCH_URL,
) -> FetchedPage:
    """Загрузить одну страницу через Fetch API.

    Вспомогательная функция: массовое чтение статей на этом этапе не
    выполняется. Текст обрезается до ``max_chars``, чтобы страница не
    раздувала память и будущий архив.

    Аргументы:
        url: Адрес страницы (http/https, до 8192 символов, без логина).
        api_key: Ключ; по умолчанию ``DEEPSEEK_API_KEY``.
        timeout: Таймаут запроса в секундах.
        max_retries: Повторы при 408/429/5xx.
        max_chars: Предел длины возвращаемого текста.
        client: Готовый ``httpx.Client`` (для тестов).
        endpoint: Адрес Fetch API.

    Исключения:
        ValueError: URL не подходит под требования API.
        MissingAPIKeyError: ключ не задан.
        DeepSeekHTTPError: сервер вернул статус ≥ 400 (403 — отказ политики,
            404 — страницу не удалось получить).
        DeepSeekResponseError: в ответе нет текста страницы.
        DeepSeekError: сеть или таймаут.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("URL для Fetch API не может быть пустым")
    cleaned = url.strip()
    if len(cleaned) > MAX_FETCH_URL:
        raise ValueError(f"URL длиннее {MAX_FETCH_URL} символов")
    parts = urlsplit(cleaned)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError(f"URL должен быть абсолютным http(s)-адресом: {cleaned!r}")
    if parts.username or parts.password:
        raise ValueError("URL не должен содержать логин или пароль")

    resolved_key = _resolve_key(api_key)
    data = _post(
        endpoint,
        {"url": cleaned},
        api_key=resolved_key,
        timeout=timeout,
        max_retries=max_retries,
        client=client,
    )
    return parse_fetch_payload(data, cleaned, max_chars=max_chars)
