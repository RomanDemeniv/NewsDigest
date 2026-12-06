"""Активный информационный поиск NewsDigest.

Модуль связывает три вещи:

1. конфигурацию направлений (:mod:`src.search_config`);
2. транспорт Search API (:mod:`src.search_client`);
3. модель публикации (:mod:`src.publication`).

Результат — обычный список :class:`Publication`, который можно объединить с
пулом RSS. Поиск не заменяет ленты: он добавляет материалы, которых в них
нет, и не трогает остальной конвейер.

Правила, заложенные в конвертацию:

* поисковое описание (``summary``/``snippet``) — это **не** полный текст
  статьи; в публикации сохраняется ``description_source``, чтобы это было
  видно дальше по конвейеру;
* дата публикации берётся только из ответа поиска. Если её нет, поле
  ``published`` остаётся пустым: время сбора в него не подставляется;
* Search API отдаёт **календарную дату**, а не момент публикации: все
  метки приходят как полночь UTC+8 (``16:00:00+00:00``). Поэтому дата
  разбирается с точностью до дня, время не выдумывается, а окно дат
  сравнивается по календарю, а не по полуночи UTC. Материал с известным
  только днём на границе окна не считается подтверждённо свежим: он
  попадает в пул, но учитывается отдельно (``hits_window_edge``);
* очевидно неновостные страницы (вакансии, профили компаний, главные
  страницы, каталоги, комментарии, рекламные подборки) отбрасываются
  узкими правилами :mod:`src.search_filter`. Правила опираются на адрес,
  а не на ключевые слова;
* направление поиска хранится в ``search_topic`` и дублируется в
  ``topics`` уже кодом новой схемы (восемь направлений политики);
* ``site_name`` поиска не считается названием издания: домен берётся из
  URL, исходные метаданные поиска сохраняются отдельно, а ``authority`` и
  ``rerank_score`` остаются вспомогательными признаками, а не tier и
  надёжностью источника;
* объединение с RSS идёт по нормализованной ссылке: RSS-версия имеет
  приоритет, потому что у неё есть метаданные ленты;
* сбой одной темы не отменяет остальные, а полный отказ API оставляет
  конвейеру только RSS.

Пример::

    from src.active_search import collect_search_publications

    result = collect_search_publications("2026-12-06")
    print(len(result.publications), result.stats.queries_ok)
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from .deepseek_client import DeepSeekError
from .publication import (
    ORIGIN_SEARCH,
    Publication,
    domain_from_url,
    make_publication_id,
)
from .rss_collector import _normalize_link
from .search_client import SearchHit, search as default_search
from .search_config import (
    DEFAULT_CONFIG_PATH,
    SearchConfig,
    SearchConfigError,
    SearchPlan,
    load_search_config,
    plan_queries,
    time_window,
)
from .search_filter import exclusion_reason

__all__ = [
    "API_DATE_ZONE",
    "DATE_DAY",
    "DATE_EXACT",
    "DATE_INVALID",
    "DATE_UNKNOWN",
    "HitDate",
    "PoolMerge",
    "SearchRunResult",
    "SearchStats",
    "collect_search_publications",
    "is_older_than",
    "is_window_edge",
    "merge_publication_pools",
    "normalize_hit_date",
    "parse_hit_date",
    "publication_from_hit",
]

#: Календарь, в котором Search API выражает дату публикации.
#:
#: API отдаёт не момент, а день: все 226 результатов двух прогонов 2.2
#: пришли с меткой ``16:00:00+00:00``, то есть с полуночью UTC+8. Это
#: подтверждается независимо:
#:
#: * API вернул по запросам с ``after:2026-12-04 before:2026-12-07``
#:   только 04, 05 и 06.12 по календарю UTC+8; по UTC это 03, 04 и 05.12,
#:   и 03.12 нарушило бы собственный оператор ``after:``;
#: * 26 из 28 ссылок с датой в адресе и 5 из 5 описаний с датой совпадают
#:   с календарём UTC+8 (по UTC совпадают 2 и 1 соответственно).
#:
#: Поэтому зона используется только как календарь дня. Сдвиг времени на
#: восемь часов не выполняется: точные метки остаются точными.
API_DATE_ZONE = timezone(timedelta(hours=8))

#: Время публикации известно до секунды.
DATE_EXACT = "exact"

#: Известен только день публикации; времени в данных нет.
DATE_DAY = "day"

#: Даты нет вовсе: это не значит «опубликовано сейчас».
DATE_UNKNOWN = "unknown"

#: Дата есть, но не разбирается: тоже неизвестность, а не «сейчас».
DATE_INVALID = "invalid"

#: Дата без времени: ``2026-12-04``.
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

#: Четвёрка «час, минута, секунда, микросекунда» в начале суток.
_NO_TIME = (0, 0, 0, 0)

#: Тип функции поиска: подменяется в тестах.
SearchFunction = Callable[..., Sequence[SearchHit]]


@dataclass(frozen=True, slots=True)
class HitDate:
    """Разобранная дата публикации из результата поиска.

    Поле ``date`` есть всегда, когда день известен, и не зависит от точности.
    Поле ``instant`` заполняется **только** для точного времени: если API дал
    календарную дату, момента публикации у нас нет, и подставлять вместо него
    границу суток нельзя.

    Атрибуты:
        raw: Значение ``date`` из ответа API в исходном виде (``None``, если
            его не было).
        status: ``exact`` (время до секунды), ``day`` (только день),
            ``unknown`` (даты нет) или ``invalid`` (дата не разбирается).
        date: Календарная дата публикации или ``None``.
        instant: Момент публикации в UTC или ``None``, если он неизвестен.
        iso: Нормализованное представление для ``Publication.published``:
            ``2026-12-04T10:00:00Z`` для точного времени, ``2026-12-04`` для
            известного дня и ``None`` для неизвестной даты.
    """

    raw: str | None
    status: str
    date: date | None = None
    instant: datetime | None = None
    iso: str | None = None

    @property
    def precision(self) -> str | None:
        """Точность в терминах «second»/«day»/``None``."""
        if self.status == DATE_EXACT:
            return "second"
        if self.status == DATE_DAY:
            return "day"
        return None

    @property
    def is_known(self) -> bool:
        """Известен ли хотя бы день публикации."""
        return self.date is not None


def _is_midnight(moment: datetime) -> bool:
    """Начало суток в календаре самого момента."""
    return (moment.hour, moment.minute, moment.second, moment.microsecond) == _NO_TIME


def _date_boundary(instant: datetime) -> date | None:
    """День, если метка — ровно граница суток, иначе ``None``.

    Search API выражает календарную дату полуночью в своём календаре
    (``API_DATE_ZONE``; в UTC это ``16:00``). Такую метку надо читать как
    день: времени в ней нет. Полночь UTC обрабатывается так же — на случай,
    если API начнёт отдавать даты без времени в UTC.

    Возвращается дата того календаря, в котором метка оказалась полуночью.
    Восемь часов ни к чему не прибавляются: точные метки (любое время, кроме
    начала суток) сюда не попадают вовсе.
    """
    in_api_calendar = instant.astimezone(API_DATE_ZONE)
    if _is_midnight(in_api_calendar):
        return in_api_calendar.date()
    if _is_midnight(instant):
        return instant.date()
    return None


def parse_hit_date(value: str | None) -> HitDate:
    """Разобрать дату публикации из ответа поиска, сохранив точность.

    Различаются три случая:

    * точное время (``2026-12-04T10:10:00+00:00``) — момент сохраняется как
      есть, без сдвигов и без пересчёта в чужой календарь;
    * календарная дата без времени (``2026-12-04``) и её эквивалент —
      полночь в календаре API (``2026-12-03T16:00:00+00:00``): день
      восстанавливается, время не выдумывается;
    * даты нет или она не разбирается: ``status`` говорит, что именно, а
      ``iso`` остаётся ``None`` — неизвестность не превращается в «сейчас».

    Аргументы:
        value: Значение поля ``date`` из результата Search API.

    Возвращает:
        :class:`HitDate`.
    """
    if not isinstance(value, str) or not value.strip():
        return HitDate(raw=None, status=DATE_UNKNOWN)
    text = value.strip()

    if _DATE_ONLY_RE.match(text):
        try:
            day = date.fromisoformat(text)
        except ValueError:
            return HitDate(raw=text, status=DATE_INVALID)
        return HitDate(raw=text, status=DATE_DAY, date=day, iso=day.isoformat())

    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return HitDate(raw=text, status=DATE_INVALID)
    if parsed.tzinfo is None:
        # Дата без зоны — это UTC, а не локальное время машины.
        parsed = parsed.replace(tzinfo=timezone.utc)

    instant = parsed.astimezone(timezone.utc)
    boundary = _date_boundary(instant)
    if boundary is not None:
        return HitDate(
            raw=text, status=DATE_DAY, date=boundary, iso=boundary.isoformat()
        )

    return HitDate(
        raw=text,
        status=DATE_EXACT,
        date=parsed.date(),
        instant=instant,
        iso=instant.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def normalize_hit_date(value: str | None) -> str | None:
    """Привести дату публикации из поиска к ISO 8601.

    Точное время даёт ``2026-12-04T10:00:00Z``, известный только день —
    ``2026-12-04`` (без выдуманного времени), неизвестная или неразбираемая
    дата — ``None``: подменять её временем сбора нельзя.
    """
    return parse_hit_date(value).iso


def _host_group(url: str) -> str:
    """Домен для группировки независимости: без схемы, порта и ``www.``.

    Ссылка ``https://www.example.org/a`` и ``https://example.org/a`` — одна
    редакционная группа. Идентификатор публикации при этом остаётся привязан
    к конкретному адресу: нормализация ссылок не меняет их форму.
    """
    return domain_from_url(url)


def _description(hit: SearchHit, limit: int) -> tuple[str | None, str | None]:
    """Выбрать описание и отметить его происхождение.

    Расширенное описание поиска предпочтительнее короткой выдержки, но оба
    варианта — не полный текст статьи.
    """
    if hit.summary.strip():
        return hit.summary.strip()[:limit], "search_summary"
    if hit.snippet.strip():
        return hit.snippet.strip()[:limit], "search_snippet"
    return None, None


def publication_from_hit(
    hit: SearchHit,
    plan: SearchPlan,
    *,
    collected_at: str,
    description_limit: int = 1200,
    hit_date: HitDate | None = None,
) -> Publication | None:
    """Построить публикацию из результата поиска.

    Возвращает ``None``, если ссылка не нормализуется или заголовок пуст:
    такая запись не должна попадать в пул.

    ``hit_date`` позволяет передать уже разобранную дату, чтобы не разбирать
    её дважды: по ней же строится фильтр окна в
    :func:`collect_search_publications`.

    Источник описывается доменом из URL, а не полем ``site_name``:
    поисковое название издания не проверено. Исходные метаданные поиска
    (``site_name``, ``authority``, ``rerank_score``, запрос и сырая дата)
    сохраняются в ``source_metadata``; ``tier`` и ``reliability`` остаются
    пустыми, потому что авторитетность поиска не равна проверенной
    надёжности источника.
    """
    if not hit.title.strip() or not hit.url.strip():
        return None
    resolved_date = hit_date if hit_date is not None else parse_hit_date(hit.date)
    normalized_link = _normalize_link(hit.url)
    domain = domain_from_url(normalized_link)
    if not domain:
        return None

    summary, description_source = _description(hit, description_limit)
    authority = hit.authority
    if authority is not None and not 0 <= authority <= 4:
        authority = None
    rerank_score = hit.rerank_score

    metadata: dict[str, Any] = {
        "site_name": hit.site_name,
        "authority": authority,
        "rerank_score": rerank_score,
        "topic": plan.topic,
        "query": plan.text,
        "language": plan.language,
        "date_raw": hit.date,
        "has_summary": bool(hit.summary.strip()),
        "has_snippet": bool(hit.snippet.strip()),
    }

    return Publication(
        publication_id=make_publication_id(f"search:{domain}", normalized_link),
        source_id=f"search:{domain}",
        source_name=domain,
        feed_url=f"search:{plan.topic}",
        independence_group=domain,
        dedupe_group=domain,
        topics=[plan.topic],
        tier=None,
        reliability=None,
        title=hit.title.strip(),
        link=hit.url.strip(),
        normalized_link=normalized_link,
        summary=summary,
        published=resolved_date.iso,
        collected_at=collected_at,
        origin=ORIGIN_SEARCH,
        search_topic=plan.topic,
        authority=authority,
        rerank_score=rerank_score,
        description_source=description_source,
        source_domain=domain,
        source_metadata=metadata,
    )


@dataclass(slots=True)
class SearchStats:
    """Статистика одного прогона активного поиска.

    Атрибуты:
        enabled: Был ли поиск включён.
        queries_planned: Сколько запросов построено.
        queries_run: Сколько запросов фактически отправлено.
        queries_ok: Сколько запросов завершилось без ошибки.
        queries_failed: Сколько запросов завершилось ошибкой.
        hits_total: Сколько результатов вернул поиск всего.
        hits_kept: Сколько результатов стало публикациями.
        hits_dated_exact: Сколько результатов пришло с точным временем.
        hits_dated_day: Сколько результатов пришло с календарной датой без
            времени (типичный случай Search API).
        hits_undated: Сколько результатов пришло без даты.
        hits_date_invalid: Сколько результатов пришло с неразбираемой датой.
        hits_window_edge: Сколько результатов с известным только днём
            приходится ровно на начало окна. Такие материалы попадают в пул,
            но подтверждённо свежими не считаются: времени публикации нет.
        dropped_old: Сколько отброшено как слишком старое.
        dropped_duplicate: Сколько отброшено как повтор по ссылке.
        dropped_invalid: Сколько отброшено как непригодное (нет заголовка
            или адреса).
        dropped_non_news: Сколько отброшено как очевидно неновостная
            страница.
        non_news_reasons: Счётчик отброшенных по коду правила (``vacancy`` и
            т. д.).
        errors: Тексты ошибок (без ключа API).
    """

    enabled: bool = False
    queries_planned: int = 0
    queries_run: int = 0
    queries_ok: int = 0
    queries_failed: int = 0
    hits_total: int = 0
    hits_kept: int = 0
    hits_dated_exact: int = 0
    hits_dated_day: int = 0
    hits_undated: int = 0
    hits_date_invalid: int = 0
    hits_window_edge: int = 0
    dropped_old: int = 0
    dropped_duplicate: int = 0
    dropped_invalid: int = 0
    dropped_non_news: int = 0
    non_news_reasons: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Статистика обычным словарём (для логов и отчётов)."""
        return {
            "enabled": self.enabled,
            "queries_planned": self.queries_planned,
            "queries_run": self.queries_run,
            "queries_ok": self.queries_ok,
            "queries_failed": self.queries_failed,
            "hits_total": self.hits_total,
            "hits_kept": self.hits_kept,
            "hits_dated_exact": self.hits_dated_exact,
            "hits_dated_day": self.hits_dated_day,
            "hits_undated": self.hits_undated,
            "hits_date_invalid": self.hits_date_invalid,
            "hits_window_edge": self.hits_window_edge,
            "dropped_old": self.dropped_old,
            "dropped_duplicate": self.dropped_duplicate,
            "dropped_invalid": self.dropped_invalid,
            "dropped_non_news": self.dropped_non_news,
            "non_news_reasons": dict(self.non_news_reasons),
            "errors": list(self.errors),
        }


@dataclass(slots=True)
class SearchRunResult:
    """Итог активного поиска: публикации и статистика."""

    publications: list[Publication] = field(default_factory=list)
    stats: SearchStats = field(default_factory=SearchStats)


def _utc_timestamp(moment: datetime | None) -> str:
    """Момент сбора в ISO 8601 UTC."""
    resolved = moment or datetime.now(timezone.utc)
    if resolved.tzinfo is None:
        resolved = resolved.replace(tzinfo=timezone.utc)
    return resolved.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_older_than(value: str | None, cutoff: date) -> bool:
    """Опубликовано ли раньше начала окна.

    Сравниваются календарные даты, а не моменты: у Search API день и есть
    вся доступная точность. Поэтому материал, помеченный в API «4 декабря»
    (``16:00`` предыдущих суток по UTC), старой не считается — раньше это
    сравнение с полуночью UTC отбрасывало его как материал от 3 декабря.

    Неизвестная дата старой не считается: отсутствие данных — не повод
    отбрасывать материал.
    """
    parsed = parse_hit_date(value)
    if parsed.date is None:
        return False
    return parsed.date < cutoff


#: Прежнее имя приватной функции: использовалось в разовых прогонах.
_is_older_than = is_older_than


def is_window_edge(value: str | None, cutoff: date) -> bool:
    """Материал с известным только днём стоит ровно на начале окна.

    Такой результат попадает в пул — день входит в окно, — но его время
    публикации не подтверждено: это может быть и начало, и конец дня.
    Поэтому он считается отдельно и не получает приоритет свежести.
    """
    parsed = parse_hit_date(value)
    return parsed.status == DATE_DAY and parsed.date == cutoff


def collect_search_publications(
    issue_date: str,
    *,
    config: SearchConfig | None = None,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    enabled: bool | None = None,
    client: Any = None,
    search_func: SearchFunction | None = None,
    now: datetime | None = None,
    query_limit: int | None = None,
) -> SearchRunResult:
    """Выполнить активный поиск за выпуск и вернуть публикации.

    Функция не бросает исключений API: ошибки собираются в статистике.
    Пустой результат — нормальный исход (режим выключен, ничего не найдено
    или API недоступен); решение о выпуске принимает вызывающий код.

    Аргументы:
        issue_date: Дата выпуска ``YYYY-MM-DD``.
        config: Готовая конфигурация (иначе читается ``config_path``).
        config_path: Путь к ``search.yaml``.
        enabled: Принудительное включение/выключение (по умолчанию берётся
            из конфигурации).
        client: Готовый ``httpx.Client`` для тестов.
        search_func: Функция поиска для подмены в тестах.
        now: Момент сбора для детерминированных тестов.
        query_limit: Ограничить число запросов (не больше лимита конфигурации).

    Исключения:
        SearchConfigError: конфигурация не читается или не проходит проверку.
        ValueError: некорректная дата или предел запросов.
    """
    resolved = config if config is not None else load_search_config(config_path)
    is_enabled = resolved.enabled if enabled is None else enabled

    stats = SearchStats(enabled=is_enabled)
    if not is_enabled:
        # Выключенный режим не должен даже строить запросы: это гарантия
        # того, что RSS-конвейер работает без изменений.
        return SearchRunResult([], stats)

    plans = plan_queries(resolved, issue_date, limit=query_limit)
    stats.queries_planned = len(plans)
    if not plans:
        return SearchRunResult([], stats)

    collected_at = _utc_timestamp(now)
    cutoff, _ = time_window(
        issue_date,
        lookback_days=resolved.lookback_days,
        lookahead_days=resolved.lookahead_days,
    )
    search_fn = search_func or default_search
    seen: set[str] = set()
    publications: list[Publication] = []

    for plan in plans:
        stats.queries_run += 1
        try:
            hits = list(
                search_fn(
                    plan.query,
                    count=plan.results,
                    client=client,
                    timeout=resolved.timeout_seconds,
                    max_retries=resolved.max_retries,
                )
            )
        except DeepSeekError as exc:
            stats.queries_failed += 1
            stats.errors.append(f"{plan.topic}: {exc}")
            continue

        stats.queries_ok += 1
        stats.hits_total += len(hits)
        for hit in hits:
            hit_date = parse_hit_date(hit.date)
            if hit_date.status == DATE_EXACT:
                stats.hits_dated_exact += 1
            elif hit_date.status == DATE_DAY:
                stats.hits_dated_day += 1
            elif hit_date.status == DATE_INVALID:
                stats.hits_date_invalid += 1
            else:
                stats.hits_undated += 1

            # Неновостные страницы отбрасываются по адресу и метаданным до
            # построения публикации: это не событие, и в пуле ему не место.
            non_news = exclusion_reason(
                hit.url,
                hit.title,
                f"{hit.summary} {hit.snippet}",
            )
            if non_news is not None:
                stats.dropped_non_news += 1
                stats.non_news_reasons[non_news] = (
                    stats.non_news_reasons.get(non_news, 0) + 1
                )
                continue

            publication = publication_from_hit(
                hit,
                plan,
                collected_at=collected_at,
                description_limit=resolved.max_description_chars,
                hit_date=hit_date,
            )
            if publication is None:
                stats.dropped_invalid += 1
                continue
            if is_older_than(publication.published, cutoff):
                stats.dropped_old += 1
                continue
            if is_window_edge(publication.published, cutoff):
                # День на границе окна: в пул попадает, но «свежим» не
                # считается и учитывается отдельно.
                stats.hits_window_edge += 1
            if publication.normalized_link in seen:
                stats.dropped_duplicate += 1
                continue
            seen.add(publication.normalized_link)
            publications.append(publication)
            stats.hits_kept += 1

    return SearchRunResult(publications, stats)


@dataclass(slots=True)
class PoolMerge:
    """Результат объединения пулов RSS и активного поиска.

    Атрибуты:
        publications: Объединённый пул.
        rss_count: Сколько RSS-публикаций пришло.
        search_count: Сколько поисковых публикаций пришло.
        search_added: Сколько поисковых публикаций добавлено.
        search_dropped: Сколько поисковых публикаций совпало с RSS или
            друг с другом по ссылке.
    """

    publications: list[Publication]
    rss_count: int
    search_count: int
    search_added: int
    search_dropped: int

    @property
    def total(self) -> int:
        """Размер объединённого пула."""
        return len(self.publications)


def merge_publication_pools(
    rss: Iterable[Publication],
    search: Iterable[Publication],
) -> PoolMerge:
    """Объединить публикации RSS и активного поиска без дублей.

    Ключ — нормализованная ссылка. Правила:

    * RSS-публикации сохраняются все: две ленты с одной ссылкой — это
      разные способы доставки, но их различие описывает ``source_id``, а
      не наша склейка;
    * поисковая публикация с уже известной ссылкой отбрасывается: у RSS
      версии есть метаданные ленты, и именно она остаётся в пуле;
    * две поисковые публикации с одной ссылкой схлопываются в первую.

    Аргументы:
        rss: Публикации из RSS.
        search: Публикации активного поиска.

    Возвращает:
        :class:`PoolMerge` с объединённым пулом и счётчиками.
    """
    merged: list[Publication] = []
    seen: set[str] = set()
    rss_count = 0
    for publication in rss:
        rss_count += 1
        key = publication.normalized_link
        if key and key in seen:
            # RSS-дубликаты не удаляем: принцип «разные источники — разные
            # публикации» важнее, поэтому проверка касается только поиска.
            merged.append(publication)
            continue
        if key:
            seen.add(key)
        merged.append(publication)

    search_count = 0
    search_added = 0
    search_dropped = 0
    for publication in search:
        search_count += 1
        key = publication.normalized_link
        if key and key in seen:
            search_dropped += 1
            continue
        if key:
            seen.add(key)
        merged.append(publication)
        search_added += 1

    return PoolMerge(
        publications=merged,
        rss_count=rss_count,
        search_count=search_count,
        search_added=search_added,
        search_dropped=search_dropped,
    )


def describe_plan(plans: Sequence[SearchPlan]) -> str:
    """Короткое человекочитаемое описание плана запросов."""
    if not plans:
        return "Запросов нет."
    by_topic: dict[str, int] = {}
    for plan in plans:
        by_topic[plan.topic] = by_topic.get(plan.topic, 0) + 1
    topics = ", ".join(f"{code}={count}" for code, count in by_topic.items())
    window = f"{plans[0].after.isoformat()}..{plans[0].before.isoformat()}"
    return f"Запросов: {len(plans)} ({topics}); окно {window}"


def main(argv: list[str] | None = None) -> int:
    """Проверка конфигурации и плана без сетевых запросов.

    Коды возврата:
        ``0`` — конфигурация корректна;
        ``1`` — ошибка конфигурации.
    """
    parser = argparse.ArgumentParser(
        description="Проверка конфигурации активного поиска (без сети)."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="путь к search.yaml",
    )
    parser.add_argument(
        "--plan",
        metavar="YYYY-MM-DD",
        help="напечатать план запросов на указанную дату выпуска",
    )
    args = parser.parse_args(argv)

    try:
        config = load_search_config(args.config)
    except SearchConfigError as exc:
        print(f"Ошибка конфигурации: {exc}", file=sys.stderr)
        return 1

    print(f"Режим активного поиска: {'включён' if config.enabled else 'выключен'}")
    print(
        f"Запросов в конфигурации: {config.total_queries}; "
        f"за прогон: {config.max_queries_per_run}; "
        f"жёсткий предел: {config.hard_query_limit}"
    )

    if args.plan:
        try:
            plans = plan_queries(config, args.plan)
        except (SearchConfigError, ValueError) as exc:
            print(f"Ошибка плана: {exc}", file=sys.stderr)
            return 1
        print(describe_plan(plans))
        for plan in plans:
            print(f"  [{plan.topic}/{plan.language}] {plan.query}")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    raise SystemExit(main())
