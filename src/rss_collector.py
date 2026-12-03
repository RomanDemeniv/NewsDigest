"""Сбор новостей из RSS- и Atom-лент.

Первый рабочий модуль NewsDigest. Он делает только одну вещь: скачивает
ленту по указанному адресу и приводит новости к единому виду. Здесь нет
ни обращений к API, ни моделей, ни автоматического запуска по расписанию,
ни списка конкретных источников — адрес ленты передаётся снаружи.

Порядок обработки одной ленты:

    скачивание → разбор → дедупликация по ссылке → сортировка по дате
    (новые сверху, записи без даты — в конце) → отбор по окну публикации
    → ограничение количества

Лимит применяется последним, поэтому свежие новости не теряются, даже если
лента отдаёт тысячи записей (например, Energy Today возвращает около 1000).

Пример использования::

    from src.rss_collector import collect_feed

    items = collect_feed("https://example.com/rss.xml", window_hours=48)
    for item in items:
        print(item.to_dict())
"""

from __future__ import annotations

import calendar
import html
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urljoin, urlsplit, urlunsplit

import feedparser
import httpx

__all__ = [
    "NewsItem",
    "FeedError",
    "FeedFetchError",
    "FeedParseError",
    "collect_feed",
    "collect_feeds",
]

#: Таймаут одного сетевого запроса в секундах.
DEFAULT_TIMEOUT: float = 15.0

#: Сколько новостей забирать из одной ленты по умолчанию.
#: 100 — с запасом покрывает суточную выдачу любого из наших источников,
#: но защищает от лент на 1000 записей.
DEFAULT_MAX_ENTRIES: int = 100

#: Насколько дата публикации может «уходить в будущее», прежде чем запись
#: считается ошибочной (сбитые часы на сервере, опечатка в дате).
FUTURE_TOLERANCE_HOURS: float = 6.0

#: Честное имя клиента: серверы видят, кто к ним пришёл.
USER_AGENT: str = "NewsDigest/0.1 (personal RSS collector)"

# Заголовок Accept: подсказываем серверу, что нам нужны именно ленты.
ACCEPT_HEADER: str = (
    "application/rss+xml, application/atom+xml, application/xml, "
    "text/xml;q=0.9, */*;q=0.8"
)

# Регулярные выражения для очистки текста от HTML-разметки.
_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")

#: Параметры ссылок, которые не меняют содержимое страницы.
_TRACKING_PARAMS = frozenset({"fbclid", "yclid"})

#: Префикс трекинговых параметров (utm_source, utm_medium и т.п.).
_TRACKING_PREFIX = "utm_"


class FeedError(Exception):
    """Базовая ошибка при работе с лентой."""


class FeedFetchError(FeedError):
    """Ленту не удалось скачать: сеть, таймаут, HTTP-ошибка."""


class FeedParseError(FeedError):
    """Ответ получен, но это не похоже на корректный RSS/Atom."""


@dataclass(slots=True)
class NewsItem:
    """Одна новость из ленты, приведённая к единому виду.

    Атрибуты:
        title: Заголовок новости. Обязательное поле, никогда не пустое.
        link: Ссылка на новость. Обязательное поле, уникальный ключ.
        published: Дата публикации в формате ISO 8601 (UTC) или ``None``.
            ``None`` означает, что дата в ленте отсутствовала: время сбора
            в это поле не подставляется никогда.
        summary: Краткое описание без HTML-разметки или ``None``.
        source: Название источника или ``None``, если его нет в ленте.
        collected_at: Момент сбора в формате ISO 8601 (UTC).
    """

    title: str
    link: str
    published: str | None
    summary: str | None
    source: str | None
    collected_at: str

    def to_dict(self) -> dict[str, Any]:
        """Вернуть новость как обычный словарь.

        Удобно для записи в JSON и для будущего сохранения в ``data/raw``.
        """
        return asdict(self)


# ----------------------------------------------------------------------
# Проверка аргументов
# ----------------------------------------------------------------------


def _validate_max_entries(value: Any) -> int | None:
    """Проверить ограничение количества новостей.

    Допустимо ``None`` (без ограничения) или целое число больше нуля.
    ``bool`` отклоняется отдельно, хотя в Python он является подтипом ``int``.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"max_entries должен быть None или целым числом, получено {value!r}"
        )
    if value < 1:
        raise ValueError(f"max_entries должен быть больше нуля, получено {value!r}")
    return value


def _validate_window_hours(value: Any) -> float | None:
    """Проверить окно публикации в часах.

    Допустимо ``None`` (фильтрация по времени выключена) или число больше нуля.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"window_hours должен быть None или числом, получено {value!r}"
        )
    if value <= 0:
        raise ValueError(f"window_hours должен быть больше нуля, получено {value!r}")
    return float(value)


def _validate_now(value: Any) -> datetime:
    """Привести опорное время к UTC.

    ``None`` означает «взять текущий момент». Дата без часового пояса
    трактуется как UTC — так тесты остаются воспроизводимыми.
    """
    if value is None:
        return datetime.now(timezone.utc)
    if not isinstance(value, datetime):
        raise ValueError(f"now должен быть datetime или None, получено {value!r}")
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


# ----------------------------------------------------------------------
# Работа с датами и ссылками
# ----------------------------------------------------------------------


def _now_utc_iso() -> str:
    """Текущее время в UTC в формате ISO 8601, например ``2026-12-02T19:15:00Z``."""
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _to_iso_utc(value: Any) -> str | None:
    """Перевести ``time.struct_time`` из feedparser в ISO 8601 UTC.

    feedparser разбирает даты сам и кладёт результат в ``*_parsed``; такие
    структуры всегда описаны в UTC. Если даты нет или она битая, честно
    возвращаем ``None`` — выдумывать дату публикации нельзя.
    """
    if not value:
        return None
    try:
        timestamp = calendar.timegm(value)
        return (
            datetime.fromtimestamp(timestamp, tz=timezone.utc)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z")
        )
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _iso_to_datetime(value: str | None) -> datetime | None:
    """Разобрать значение ``published`` обратно в дату с часовым поясом UTC.

    Нужно для сортировки и отбора по окну. Если строка не разбирается,
    считаем дату неизвестной, а не подставляем текущее время.
    """
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _strip_tracking_params(query: str) -> str:
    """Убрать из строки запроса только трекинговые параметры.

    Удаляются ``utm_*``, ``fbclid`` и ``yclid``. Остальные параметры
    сохраняются как есть, вместе с исходным кодированием: они могут влиять
    на содержимое страницы.
    """
    if not query:
        return ""

    kept: list[str] = []
    for chunk in query.split("&"):
        if not chunk:
            continue
        name = chunk.split("=", 1)[0].lower()
        if name.startswith(_TRACKING_PREFIX) or name in _TRACKING_PARAMS:
            continue
        kept.append(chunk)
    return "&".join(kept)


def _normalize_link(link: str, base_url: str | None = None) -> str:
    """Привести ссылку к виду, удобному для сравнения и хранения.

    Что делается:

    * относительная ссылка склеивается с адресом ленты (``/news/1`` →
      ``https://example.org/news/1``);
    * отбрасывается якорь (``#top``);
    * удаляются трекинговые параметры (``utm_*``, ``fbclid``, ``yclid``);
    * схема и домен приводятся к нижнему регистру;
    * убирается конечный слеш, если это не корень сайта.

    Смысл остальных параметров не меняется: они сохраняются без перекодирования.
    """
    cleaned = link.strip()
    if base_url and not urlsplit(cleaned).scheme:
        # Ссылка относительная — достраиваем её от адреса ленты.
        cleaned = urljoin(base_url, cleaned)

    parts = urlsplit(cleaned)
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()

    path = parts.path
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    query = _strip_tracking_params(parts.query)

    # Фрагмент намеренно не передаём — urlunsplit его просто не добавит.
    return urlunsplit((scheme, netloc, path, query, ""))


# ----------------------------------------------------------------------
# Сортировка и отбор по времени
# ----------------------------------------------------------------------


def _sort_by_date(
    pairs: list[tuple[NewsItem, datetime | None]],
) -> list[tuple[NewsItem, datetime | None]]:
    """Отсортировать новости по дате публикации: новые сверху.

    Записи без даты всегда оказываются в конце, сохраняя порядок ленты.
    Сортировка устойчивая, поэтому новости с одинаковой датой не
    перемешиваются между собой.
    """
    dated = [pair for pair in pairs if pair[1] is not None]
    undated = [pair for pair in pairs if pair[1] is None]
    dated.sort(key=lambda pair: pair[1], reverse=True)
    return dated + undated


def _filter_by_window(
    pairs: list[tuple[NewsItem, datetime | None]],
    window_hours: float | None,
    reference_now: datetime,
) -> list[tuple[NewsItem, datetime | None]]:
    """Оставить новости, опубликованные не раньше начала окна.

    Правила:

    * ``window_hours=None`` — фильтрация по времени не применяется вовсе
      (это важно для совместимости существующих вызовов);
    * граница окна включается: новость ровно на ``now - window_hours``
      остаётся в списке;
    * записи без даты сохраняются — отбросить их значило бы потерять свежие
      новости из лент, которые не отдают дату;
    * записи с датой больше ``now + FUTURE_TOLERANCE_HOURS`` отбрасываются
      как ошибочные.
    """
    if window_hours is None:
        return pairs

    earliest = reference_now - timedelta(hours=window_hours)
    latest = reference_now + timedelta(hours=FUTURE_TOLERANCE_HOURS)

    kept: list[tuple[NewsItem, datetime | None]] = []
    for pair in pairs:
        published = pair[1]
        if published is None:
            kept.append(pair)
            continue
        if published < earliest:
            continue  # старше окна
        if published > latest:
            continue  # дата из будущего
        kept.append(pair)
    return kept


# ----------------------------------------------------------------------
# Разбор записи ленты
# ----------------------------------------------------------------------


def _clean_text(value: Any) -> str | None:
    """Убрать HTML-теги, раскрыть сущности и схлопнуть пробелы.

    В лентах summary часто приходит с разметкой (``<p>``, ``<a>`` и т.п.),
    а нам нужен чистый текст.
    """
    if not value:
        return None
    text = _TAG_RE.sub(" ", str(value))
    text = html.unescape(text)
    text = _SPACE_RE.sub(" ", text).strip()
    return text or None


def _extract_link(entry: Any) -> str | None:
    """Достать ссылку на новость: сначала основную, затем alternate-ссылку."""
    link = (entry.get("link") or "").strip()
    if link:
        return link

    for candidate in entry.get("links") or []:
        href = (candidate.get("href") or "").strip()
        if href and candidate.get("rel") == "alternate":
            return href

    return None


def _extract_source(entry: Any, parsed: Any) -> str | None:
    """Определить название источника.

    Порядок: собственное поле ``source`` у записи, затем название самой ленты.
    Если нет ни того, ни другого — ``None``.
    """
    entry_source = entry.get("source") or {}
    title = (entry_source.get("title") or "").strip()
    if title:
        return title

    feed_meta = parsed.get("feed") or {}
    feed_title = (feed_meta.get("title") or "").strip()
    return feed_title or None


def _fetch(url: str, timeout: float, client: httpx.Client | None) -> bytes:
    """Скачать содержимое ленты и вернуть сырые байты.

    Все сетевые проблемы превращаются в :class:`FeedFetchError`, чтобы
    вызывающий код не зависел от деталей библиотеки httpx.
    """
    headers = {"User-Agent": USER_AGENT, "Accept": ACCEPT_HEADER}

    try:
        if client is None:
            # Свой клиент на один запрос: соединение закрывается автоматически.
            with httpx.Client(
                timeout=timeout, follow_redirects=True, headers=headers
            ) as own_client:
                response = own_client.get(url)
        else:
            # Клиент передан снаружи — переиспользуем соединение и настройки.
            response = client.get(url, headers=headers, timeout=timeout)

        response.raise_for_status()

    except httpx.HTTPStatusError as exc:
        raise FeedFetchError(
            f"Сервер вернул статус {exc.response.status_code} для {url}"
        ) from exc
    except httpx.HTTPError as exc:
        raise FeedFetchError(
            f"Не удалось скачать ленту {url}: {type(exc).__name__}: {exc}"
        ) from exc

    if not response.content:
        raise FeedFetchError(f"Пустой ответ от {url}")

    return response.content


# ----------------------------------------------------------------------
# Публичный интерфейс
# ----------------------------------------------------------------------


def collect_feed(
    url: str,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    client: httpx.Client | None = None,
    max_entries: int | None = DEFAULT_MAX_ENTRIES,
    window_hours: float | None = None,
    now: datetime | None = None,
) -> list[NewsItem]:
    """Скачать одну RSS/Atom-ленту и вернуть список новостей.

    Аргументы:
        url: Адрес ленты (только http:// или https://).
        timeout: Таймаут запроса в секундах.
        client: Готовый ``httpx.Client`` для переиспользования соединения.
        max_entries: Сколько новостей вернуть максимум. ``None`` — без
            ограничения. Должно быть положительным целым, иначе ``ValueError``.
        window_hours: Окно публикации в часах. ``None`` — не фильтровать
            по времени. Должно быть больше нуля.
        now: Опорное время для отбора по окну. ``None`` — текущий момент.
            Нужно для воспроизводимых офлайн-тестов.

    Возвращает:
        Список :class:`NewsItem`, отсортированный по дате публикации
        (новые сверху), без повторов по ссылке. Записи без даты — в конце.

    Исключения:
        ValueError: некорректный адрес или параметры.
        FeedFetchError: сеть, таймаут или HTTP-ошибка.
        FeedParseError: ответ не является корректной лентой.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Адрес ленты не задан")
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError(f"Поддерживаются только http:// и https://, получено: {url!r}")

    # Проверяем параметры до сетевого запроса: незачем ходить в сеть,
    # если вызов всё равно завершится ошибкой.
    max_entries = _validate_max_entries(max_entries)
    window_hours = _validate_window_hours(window_hours)
    reference_now = _validate_now(now)

    content = _fetch(url, timeout, client)
    parsed = feedparser.parse(content)

    # feedparser почти никогда не падает: при мусоре он выставляет bozo.
    # Если при этом ещё и записей нет — это точно не лента (например, HTML-страница).
    if parsed.bozo and not parsed.entries:
        detail = str(parsed.get("bozo_exception") or "неизвестная причина")
        raise FeedParseError(
            f"{url} не является корректной RSS/Atom-лентой: {detail[:200]}"
        )

    collected_at = _now_utc_iso()
    pairs: list[tuple[NewsItem, datetime | None]] = []
    seen_links: set[str] = set()

    for entry in parsed.entries:
        title = _clean_text(entry.get("title"))
        raw_link = _extract_link(entry)

        # Правило модуля: без заголовка или без ссылки новость бесполезна.
        if not title or not raw_link:
            continue

        # Относительные ссылки достраиваем от адреса ленты.
        link = _normalize_link(raw_link, base_url=url)
        if link in seen_links:
            continue  # дубль внутри одной ленты
        seen_links.add(link)

        published = _to_iso_utc(entry.get("published_parsed"))
        item = NewsItem(
            title=title,
            link=link,
            published=published,
            summary=_clean_text(entry.get("summary") or entry.get("description")),
            source=_extract_source(entry, parsed),
            collected_at=collected_at,
        )
        pairs.append((item, _iso_to_datetime(published)))

    # Порядок важен: сначала сортировка, затем окно, и только потом лимит.
    # Иначе на ленте, отсортированной от старых к новым, лимит отрезал бы
    # именно свежие новости.
    pairs = _sort_by_date(pairs)
    pairs = _filter_by_window(pairs, window_hours, reference_now)
    if max_entries is not None:
        pairs = pairs[:max_entries]

    return [item for item, _published in pairs]


def collect_feeds(
    urls: list[str],
    *,
    timeout: float = DEFAULT_TIMEOUT,
    strict: bool = False,
    max_entries: int | None = DEFAULT_MAX_ENTRIES,
    window_hours: float | None = None,
    now: datetime | None = None,
) -> tuple[list[NewsItem], list[tuple[str, FeedError]]]:
    """Собрать несколько лент и объединить результат без повторов.

    Один ``httpx.Client`` создаётся на весь проход, поэтому соединения
    переиспользуются. Один и тот же адрес, указанный в списке дважды,
    скачивается только один раз.

    Аргументы:
        urls: Список адресов лент.
        timeout: Таймаут запроса для каждой ленты.
        strict: Если ``True``, первая же ошибка прерывает сбор исключением.
            Если ``False``, сломанная лента пропускается, а ошибка попадает
            во второй элемент результата.
        max_entries: Лимит новостей для каждой ленты (см. :func:`collect_feed`).
        window_hours: Окно публикации в часах (см. :func:`collect_feed`).
        now: Опорное время, общее для всех лент прохода.

    Возвращает:
        Кортеж ``(новости, ошибки)``. Дубли по ссылке удаляются и внутри
        одной ленты, и между разными лентами.
    """
    max_entries = _validate_max_entries(max_entries)
    window_hours = _validate_window_hours(window_hours)
    # Опорное время считается один раз: иначе разные ленты одного прохода
    # могли бы фильтроваться по слегка разным «сейчас».
    reference_now = _validate_now(now)

    merged: list[NewsItem] = []
    errors: list[tuple[str, FeedError]] = []
    seen_links: set[str] = set()
    seen_urls: set[str] = set()

    with httpx.Client(timeout=timeout, follow_redirects=True) as shared_client:
        for url in urls:
            key = url.strip() if isinstance(url, str) else str(url)
            if key in seen_urls:
                continue  # этот адрес уже обработан в текущем проходе
            seen_urls.add(key)

            try:
                batch = collect_feed(
                    url,
                    timeout=timeout,
                    client=shared_client,
                    max_entries=max_entries,
                    window_hours=window_hours,
                    now=reference_now,
                )
            except FeedError as exc:
                if strict:
                    raise
                errors.append((url, exc))
                continue

            for item in batch:
                if item.link in seen_links:
                    continue  # та же новость пришла из другой ленты
                seen_links.add(item.link)
                merged.append(item)

    return merged, errors


def _main(argv: list[str]) -> int:
    """Ручной запуск из командной строки — только для проверки модуля."""
    if not argv:
        print("Использование: python -m src.rss_collector <URL> [<URL> ...]")
        return 2

    items, errors = collect_feeds(argv)

    for url, exc in errors:
        print(f"[ошибка] {url}: {exc}")

    print(f"Собрано новостей: {len(items)}")
    for item in items[:10]:
        published = item.published or "дата не указана"
        source = item.source or "источник не указан"
        print(f"- [{source}] {item.title} ({published})")

    return 0 if items else 1


if __name__ == "__main__":
    # На Windows консоль может не уметь печатать кириллицу — переключаем на UTF-8.
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    raise SystemExit(_main(sys.argv[1:]))
