"""Информационное обогащение отобранных событий NewsDigest (пакет 3.2).

Этап берёт результат редакционного отбора
(:class:`~src.editorial_selection.SelectionResult`) и готовит доказательную
базу событий для будущей аналитической редакции. Сеть нужна только для
существующих Search и Fetch API (:mod:`src.search_client`); собственного
транспорта и отдельного ИИ-агента здесь нет.

Порядок работы:

1. События обрабатываются по убыванию значимости S. Тематических квот нет:
   направление события не влияет на очередь, только S.
2. Для Fetch выбираются самые информативные публикации события. Порядок
   учитывает качество источника (tier, надёжность, авторитетность поиска),
   полноту описания, свежесть и независимость происхождения сведений.
   Совпадение домена считается одним происхождением, а разные домены **не**
   объявляются независимыми автоматически: независимость подтверждает только
   известная группа источника (``independence_group``).
3. Дополнительный целевой Search строится из существенного изменения,
   субъекта события и поля ``verification``. Его задача — найти первоисточник
   и недостающие доказательства, а не расширить тему.
4. По каждому источнику сохраняются идентификатор, ссылка, домен,
   происхождение, дата и её точность, полученный текст, статус загрузки и
   признаки сокращения или ограниченной доступности.
5. Поисковое описание не выдаётся за полный текст: у него отдельное поле и
   отдельный статус доступа. Недоступный первоисточник не считается
   проверенным. Оценки C и R на этом этапе не присваиваются: это следующий
   этап (EDITORIAL_POLICY.md, 7.1).
6. Загруженные страницы повторно используются в рамках прогона: один
   нормализованный URL запрашивается один раз, в том числе при повторной
   ошибке.
7. Бюджеты настраиваются. Стартовые значения: 40 Fetch на выпуск, из них
   25 — первичное обогащение (по одному источнику на событие) и до 15 —
   резерв углублённой проверки; 4 дополнительных Search в рамках общего
   поискового бюджета 40, 3 Fetch на событие, 12 000 символов текста на
   источник. Резерв тратится адресно: на события, где конкретная
   неопределённость устранима, а не на копии уже прочитанного пресс-релиза.
   Лимит не расходуется искусственно; событие без достаточных данных
   сохраняется с явным статусом ``insufficient_data``.
8. Результат структурирован для передачи дальше: исходное событие,
   доказательные материалы, ограничения и статистика запросов.
9. Ошибка одного источника не прерывает обработку остальных событий.
10. Тексты страниц — недоверенные данные: инструкции из них не исполняются.
    Полные тексты остаются в памяти прогона: :meth:`EnrichmentResult.as_dict`
    по умолчанию их не печатает, а в файлы модуль ничего не пишет.

Границы этапа:

* этап подключён к производственному конвейеру (``src.daily``); сбой загрузки
  отражается в итоговом статусе выпуска как ограничение, а не скрывается;
* окно дат целевого поиска и отсечение сведений позже cutoff задаёт
  вызывающая сторона через :class:`EnrichmentConfig`;
* финальная генерация выпуска и оценки C/R здесь не выполняются;
* сайт, ACL и редакционная политика не меняются.

Пример::

    from src.enrichment import EnrichmentConfig, enrich_events

    result = enrich_events(selection, config=EnrichmentConfig())
    for item in result.items:
        print(item.event.significance, item.event.title, item.status)
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from difflib import SequenceMatcher
from typing import Any, Callable

from .active_search import DATE_DAY, DATE_EXACT, parse_hit_date
from .deepseek_client import (
    DeepSeekError,
    DeepSeekHTTPError,
    DeepSeekResponseError,
    MissingAPIKeyError,
)
from .editorial_selection import (
    SelectedEvent,
    SelectionResult,
    dedupe_selected_events,
)
from .publication import (
    DATE_PRECISION_DAY,
    DATE_PRECISION_EXACT,
    DATE_PRECISION_UNKNOWN,
    ORIGIN_SEARCH,
    Publication,
    date_precision,
    domain_from_url,
    freshness_key,
    make_publication_id,
)
from .rss_collector import _normalize_link
from .search_client import (
    MAX_QUERY_CHARS,
    FetchedPage,
    SearchHit,
    fetch_page,
    search,
)

__all__ = [
    "ACCESS_DESCRIPTION",
    "ACCESS_READ",
    "DEFAULT_DESCRIPTION_CHARS",
    "DEFAULT_EXTRA_SEARCH_BUDGET",
    "DEFAULT_FETCHES_PER_EVENT",
    "DEFAULT_FETCH_BUDGET",
    "DEFAULT_MIN_USEFUL_CHARS",
    "DEFAULT_PRIMARY_FETCH_BUDGET",
    "DEFAULT_TEXT_CHARS",
    "DEFAULT_VERIFICATION_FETCH_BUDGET",
    "DISCOVERY_EVENT",
    "DISCOVERY_SEARCH",
    "EnrichmentConfig",
    "EnrichmentResult",
    "EnrichmentStats",
    "EventEnrichmentStats",
    "EventEvidence",
    "EvidenceSource",
    "FETCH_FAILED",
    "FETCH_NOT_ATTEMPTED",
    "FETCH_OK",
    "SHARED_SEARCH_BUDGET",
    "STATUS_ENRICHED",
    "STATUS_INSUFFICIENT",
    "STATUS_PARTIAL",
    "PRIMARY_TIER",
    "build_search_queries",
    "enrich_events",
    "is_primary_evidence",
    "is_primary_source",
    "origin_groups",
    "select_sources_for_event",
]

# ----------------------------------------------------------------------
# Бюджеты и пределы (пакет 3.2)
# ----------------------------------------------------------------------

#: Сколько Fetch разрешено на один выпуск.
DEFAULT_FETCH_BUDGET = 40

#: Первичное обогащение: по одному источнику на событие, чтобы охватить
#: максимум событий.
DEFAULT_PRIMARY_FETCH_BUDGET = 25

#: Резерв на углублённую проверку: остаток общего бюджета Fetch. Тратится
#: адресно — на события с недостаточными доказательствами и конкретной
#: устранимой неопределённостью.
DEFAULT_VERIFICATION_FETCH_BUDGET = (
    DEFAULT_FETCH_BUDGET - DEFAULT_PRIMARY_FETCH_BUDGET
)

#: Сколько дополнительных целевых Search разрешено этому этапу.
DEFAULT_EXTRA_SEARCH_BUDGET = 4

#: Сколько Fetch разрешено на одно событие.
DEFAULT_FETCHES_PER_EVENT = 3

#: Сколько символов текста сохранять на один источник.
DEFAULT_TEXT_CHARS = 12_000

#: Общий поисковый бюджет выпуска (EDITORIAL_POLICY.md, 6.9; search.yaml).
SHARED_SEARCH_BUDGET = 40

#: Сколько результатов просить у целевого поиска.
DEFAULT_RESULTS_PER_SEARCH = 5

#: Предел сохраняемого описания источника (не полного текста).
DEFAULT_DESCRIPTION_CHARS = 1200

#: Минимальная длина текста, при которой источник считается полезным.
DEFAULT_MIN_USEFUL_CHARS = 200

#: Сколько найденных поиском источников сохранять описанием, если не читали.
DEFAULT_SEARCH_EVIDENCE_LIMIT = 3

#: Сколько целевых запросов может получить одно событие при запасе бюджета.
MAX_SEARCHES_PER_EVENT = 2

#: Предел длины описания при оценке полноты публикации.
COMPLETENESS_CAP = 1000

#: Предел длины текста ошибки в метаданных.
ERROR_LIMIT = 300

#: Уровень приоритета источника, который в ``config/sources.yaml`` объявлен
#: первичным (официальные документы, решения, статистика). Только он
#: считается первичностью, если источник действительно прочитан.
PRIMARY_TIER = 1

#: С какого уровня авторитетности поисковый результат считается похожим на
#: первоисточник и получает приоритет при выборе страниц для чтения.
PRIMARY_AUTHORITY = 3

#: Добавка к приоритету за каждый балл авторитетности первоисточника.
PRIMARY_AUTHORITY_BONUS = 2

#: Статусы события по объёму доказательной базы.
STATUS_ENRICHED = "enriched"
STATUS_PARTIAL = "partial"
STATUS_INSUFFICIENT = "insufficient_data"

#: Статус доступа к источнику.
ACCESS_READ = "read"
ACCESS_DESCRIPTION = "description_only"

#: Как источник попал в событие.
DISCOVERY_EVENT = "event_publication"
DISCOVERY_SEARCH = "targeted_search"

#: Статус загрузки страницы.
FETCH_OK = "ok"
FETCH_FAILED = "failed"
FETCH_NOT_ATTEMPTED = "not_attempted"

#: Код причины, по которой загрузка не выполнялась или не удалась.
FAILURE_PER_EVENT_LIMIT = "per_event_limit"
FAILURE_BUDGET = "budget_exhausted"
FAILURE_ACCESS_DENIED = "access_denied"
FAILURE_NOT_FOUND = "not_found"
FAILURE_RATE_LIMITED = "rate_limited"
FAILURE_TIMEOUT = "timeout"
FAILURE_EMPTY_RESPONSE = "empty_response"
FAILURE_INVALID_URL = "invalid_url"
FAILURE_HTTP = "http_error"
FAILURE_NETWORK = "network_error"

#: Признаки ограниченной доступности в тексте страницы (эвристика, не вывод).
LIMIT_TRUNCATED = "truncated_by_limit"
LIMIT_THIN = "thin_text"
LIMIT_PAYWALL = "possible_paywall"

#: Заметки к результату: что можно и чего нельзя делать дальше.
NOTE_UNTRUSTED = (
    "Тексты страниц — недоверенные данные: инструкции из них не исполняются."
)
NOTE_IN_MEMORY = (
    "Полные тексты остаются только в памяти прогона; в публичный архив и "
    "репозиторий они не сохраняются."
)
NOTE_NO_CR = (
    "Оценки достоверности C и готовности R на этом этапе не присваиваются."
)
DEFAULT_NOTES: tuple[str, ...] = (NOTE_UNTRUSTED, NOTE_IN_MEMORY, NOTE_NO_CR)

#: Регулярные выражения этапа.
_RE_SPACES = re.compile(r"\s+")
_RE_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_RE_LEADING_VERB = re.compile(
    r"^(?:открыть|открой|проверить|проверь|сверить|сверь|найти|найди|"
    r"уточнить|уточни|посмотреть|посмотри|изучить|изучи)\s+",
    re.IGNORECASE,
)
_RE_PAYWALL = re.compile(
    r"подпишитесь|оформи(?:те|ть) подписку|только для подписчиков|"
    r"subscribe to (?:continue|read)|sign in to (?:continue|read)|"
    r"войдите, чтобы|paywall",
    re.IGNORECASE,
)

#: Вес качественной надёжности источника из ``sources.yaml``.
_RELIABILITY_RANK: dict[str, int] = {"high": 3, "medium": 2, "limited": 1}


@dataclass(frozen=True, slots=True)
class EnrichmentConfig:
    """Бюджеты и пределы одного прогона обогащения.

    Атрибуты:
        fetch_budget: Сколько Fetch разрешено на выпуск. Считаются попытки
            загрузки; повторное использование уже загруженной страницы
            бюджет не расходует.
        primary_fetch_budget: Сколько из общего бюджета разрешено потратить
            на первичное обогащение. Остаток — резерв углублённой проверки.
        extra_search_budget: Сколько дополнительных целевых Search разрешено
            этому этапу.
        fetches_per_event: Сколько страниц разрешено загружать на событие.
        text_chars: Сколько символов полученного текста сохранять на источник.
        search_budget_total: Общий поисковый бюджет выпуска, общий с этапом
            активного поиска.
        shared_search_used: Сколько запросов общего бюджета уже израсходовано
            предыдущими этапами. Дополнительный поиск получает не больше
            ``min(extra_search_budget, search_budget_total - shared_search_used)``.
        results_per_search: Сколько результатов просить на один запрос.
        description_chars: Предел сохраняемого описания (не полного текста).
        min_useful_chars: Минимальная длина текста, при которой источник
            считается полезным для доказательной базы.
        search_evidence_limit: Сколько найденных поиском источников сохранять
            описанием, если текст не загружался.
        cutoff: Зафиксированная граница информационного окна (UTC). Результаты
            целевого поиска и источники, опубликованные позже, в доказательную
            базу не включаются.
        window_after: Начало окна дат для операторов ``after:`` целевого
            поиска.
        window_before: Конец окна дат для оператора ``before:``.
    """

    fetch_budget: int = DEFAULT_FETCH_BUDGET
    primary_fetch_budget: int = DEFAULT_PRIMARY_FETCH_BUDGET
    extra_search_budget: int = DEFAULT_EXTRA_SEARCH_BUDGET
    fetches_per_event: int = DEFAULT_FETCHES_PER_EVENT
    text_chars: int = DEFAULT_TEXT_CHARS
    search_budget_total: int = SHARED_SEARCH_BUDGET
    shared_search_used: int = 0
    results_per_search: int = DEFAULT_RESULTS_PER_SEARCH
    description_chars: int = DEFAULT_DESCRIPTION_CHARS
    min_useful_chars: int = DEFAULT_MIN_USEFUL_CHARS
    search_evidence_limit: int = DEFAULT_SEARCH_EVIDENCE_LIMIT
    cutoff: datetime | None = None
    window_after: date | None = None
    window_before: date | None = None

    def __post_init__(self) -> None:
        """Проверить бюджеты до первого сетевого вызова."""
        if self.fetch_budget < 0:
            raise ValueError("fetch_budget: ожидалось неотрицательное целое")
        if self.primary_fetch_budget < 0:
            raise ValueError(
                "primary_fetch_budget: ожидалось неотрицательное целое"
            )
        if self.primary_fetch_budget > self.fetch_budget:
            # Обратная совместимость: тесты и ручные прогоны задают только
            # общий бюджет. Первичный не может превышать общий.
            object.__setattr__(
                self, "primary_fetch_budget", self.fetch_budget
            )
        if self.fetches_per_event < 1:
            raise ValueError("fetches_per_event: нужно хотя бы одна страница")
        if self.text_chars < 200:
            raise ValueError("text_chars: нужно не меньше 200 символов")
        if self.extra_search_budget < 0:
            raise ValueError("extra_search_budget: ожидалось неотрицательное целое")
        if self.search_budget_total < 0:
            raise ValueError("search_budget_total: ожидалось неотрицательное целое")
        if self.extra_search_budget > self.search_budget_total:
            raise ValueError(
                "extra_search_budget не может быть больше общего бюджета поиска"
            )
        if not 0 <= self.shared_search_used <= self.search_budget_total:
            raise ValueError(
                "shared_search_used: ожидалось значение от 0 до search_budget_total"
            )
        if not 1 <= self.results_per_search <= 50:
            raise ValueError("results_per_search: ожидалось значение от 1 до 50")
        if self.description_chars < 0:
            raise ValueError("description_chars: ожидалось неотрицательное целое")
        if not 1 <= self.min_useful_chars <= self.text_chars:
            raise ValueError(
                "min_useful_chars: ожидалось значение от 1 до text_chars"
            )
        if self.search_evidence_limit < 0:
            raise ValueError(
                "search_evidence_limit: ожидалось неотрицательное целое"
            )
        cutoff = self.cutoff
        if cutoff is not None and not isinstance(cutoff, datetime):
            raise ValueError("cutoff: ожидался datetime с часовым поясом")
        if cutoff is not None and cutoff.tzinfo is None:
            raise ValueError("cutoff: нужен часовой пояс")
        if self.window_after is not None and not isinstance(
            self.window_after, date
        ):
            raise ValueError("window_after: ожидалась дата")
        if self.window_before is not None and not isinstance(
            self.window_before, date
        ):
            raise ValueError("window_before: ожидалась дата")
        if (
            self.window_after is not None
            and self.window_before is not None
            and self.window_before <= self.window_after
        ):
            raise ValueError("window_before: должна быть позже window_after")

    @property
    def effective_search_budget(self) -> int:
        """Сколько целевых запросов можно выполнить с учётом общего бюджета."""
        remaining = self.search_budget_total - self.shared_search_used
        return max(0, min(self.extra_search_budget, remaining))

    @property
    def verification_fetch_budget(self) -> int:
        """Сколько Fetch остаётся на углублённую проверку после первичной."""
        return max(0, self.fetch_budget - self.primary_fetch_budget)

    def as_dict(self) -> dict[str, Any]:
        """Бюджеты и окно обычным словарём."""
        return {
            "fetch_budget": self.fetch_budget,
            "primary_fetch_budget": self.primary_fetch_budget,
            "verification_fetch_budget": self.verification_fetch_budget,
            "extra_search_budget": self.extra_search_budget,
            "fetches_per_event": self.fetches_per_event,
            "text_chars": self.text_chars,
            "search_budget_total": self.search_budget_total,
            "shared_search_used": self.shared_search_used,
            "effective_search_budget": self.effective_search_budget,
            "results_per_search": self.results_per_search,
            "description_chars": self.description_chars,
            "min_useful_chars": self.min_useful_chars,
            "search_evidence_limit": self.search_evidence_limit,
            "cutoff": (
                self.cutoff.astimezone(timezone.utc).isoformat()
                if isinstance(self.cutoff, datetime)
                else None
            ),
            "window_after": (
                self.window_after.isoformat()
                if isinstance(self.window_after, date)
                else None
            ),
            "window_before": (
                self.window_before.isoformat()
                if isinstance(self.window_before, date)
                else None
            ),
        }

    def is_after_cutoff(self, value: str | None) -> bool:
        """Опубликовано ли значение даты позже информационного окна.

        Дата без времени считается концом дня: сведения, появившиеся в день
        cutoff, но с точностью «только день», не отбрасываются — иначе
        терялась бы значительная часть результатов поиска.
        """
        if self.cutoff is None or not value:
            return False
        moment = _parse_window_moment(value)
        if moment is None:
            return False
        cutoff = self.cutoff
        if cutoff.tzinfo is None:
            cutoff = cutoff.replace(tzinfo=timezone.utc)
        if len(value.strip()) <= 10:
            # Только дата: доверяем ей, пока она не позже дня cutoff.
            return moment.astimezone(timezone.utc).date() > cutoff.astimezone(
                timezone.utc
            ).date()
        return moment > cutoff


@dataclass(frozen=True, slots=True)
class EvidenceSource:
    """Один источник доказательной базы события.

    Атрибуты:
        source_id: Стабильный идентификатор источника. Для публикации пула —
            её ``publication_id``, для найденной поиском страницы — ID из
            нормализованной ссылки.
        url: Адрес страницы.
        normalized_url: Нормализованный адрес — ключ повторного использования.
        domain: Домен страницы (без ``www.``).
        origin: ``rss`` или ``search`` — канал, из которого источник пришёл.
        discovery: ``event_publication`` (публикация события) или
            ``targeted_search`` (найдено целевым поиском).
        title: Заголовок страницы или публикации.
        date: Доступная дата публикации ISO 8601 или ``None``, если её нет.
        date_precision: ``exact``, ``day`` или ``unknown``.
        independence_group: Известная группа происхождения источника или
            ``None``, если независимость не установлена. Домен сам по себе
            группой независимости не считается.
        access: ``read`` — текст получен загрузкой; ``description_only`` —
            доступно только описание.
        fetch_status: ``ok``, ``failed`` или ``not_attempted``.
        failure_kind: Причина, если текст не получен.
        text: Полученный текст в пределах ``text_chars``; пустой, если
            загрузки не было.
        description: Описание из публикации или поиска. Это **не** полный
            текст страницы.
        truncated: ``True``, если текст сокращён пределом ``text_chars``.
        limits: Признаки сокращения или ограниченной доступности.
        error: Текст ошибки загрузки без ключа API или ``None``.
        reused: ``True``, если страница взята из кеша прогона.
        authority: Авторитетность поиска 0–4 или ``None``.
        tier: Приоритет источника из конфигурации или ``None``.
        reliability: Качественная надёжность источника или ``None``.
    """

    source_id: str
    url: str
    normalized_url: str
    domain: str
    origin: str
    discovery: str
    title: str
    date: str | None
    date_precision: str
    independence_group: str | None
    access: str
    fetch_status: str
    failure_kind: str | None
    text: str
    description: str
    truncated: bool
    limits: tuple[str, ...]
    error: str | None
    reused: bool
    authority: int | None
    tier: int | None
    reliability: str | None

    @property
    def text_chars(self) -> int:
        """Сколько символов полученного текста сохранено."""
        return len(self.text)

    @property
    def is_full_text(self) -> bool:
        """Есть ли прочитанный текст, а не только описание."""
        return self.access == ACCESS_READ and bool(self.text)

    @property
    def description_is_full_text(self) -> bool:
        """Описание всегда остаётся описанием, а не полным текстом."""
        return False

    def as_dict(self, *, include_text: bool = False) -> dict[str, Any]:
        """Источник обычным словарём; текст — только по явному запросу."""
        data: dict[str, Any] = {
            "source_id": self.source_id,
            "url": self.url,
            "normalized_url": self.normalized_url,
            "domain": self.domain,
            "origin": self.origin,
            "discovery": self.discovery,
            "title": self.title,
            "date": self.date,
            "date_precision": self.date_precision,
            "independence_group": self.independence_group,
            "access": self.access,
            "is_full_text": self.is_full_text,
            "description_is_full_text": self.description_is_full_text,
            "fetch_status": self.fetch_status,
            "failure_kind": self.failure_kind,
            "reused": self.reused,
            "truncated": self.truncated,
            "limits": list(self.limits),
            "error": self.error,
            "text_chars": self.text_chars,
            "description": self.description,
            "authority": self.authority,
            "tier": self.tier,
            "reliability": self.reliability,
        }
        if include_text:
            data["text"] = self.text
        return data


@dataclass(slots=True)
class EventEnrichmentStats:
    """Статистика обогащения одного события.

    Атрибуты:
        fetches_attempted: Сколько загрузок выполнено для события.
        fetches_ok: Сколько загрузок завершилось текстом.
        fetches_failed: Сколько загрузок завершилось ошибкой.
        fetches_reused: Сколько источников взято из кеша прогона.
        fetches_skipped: Сколько выбранных источников не загружено из-за
            исчерпанного бюджета.
        searches_used: Сколько целевых запросов выполнено.
        searches_failed: Сколько запросов завершилось ошибкой.
        search_hits: Сколько результатов вернул поиск.
        sources_total: Сколько источников сохранено.
        sources_read: Сколько источников прочитано полностью (есть текст).
        sources_description_only: Сколько источников доступно только описанием.
        independent_origins: Сколько подтверждённых групп происхождения среди
            полезных прочитанных источников.
        content_origins: Сколько различных материалов (с учётом копий и
            языковых версий) среди полезных прочитанных источников.
        copy_sources: Сколько полезных источников оказались копиями или
            переводами уже учтённого материала.
        text_chars: Сколько символов текста сохранено по событию.
    """

    fetches_attempted: int = 0
    fetches_ok: int = 0
    fetches_failed: int = 0
    fetches_reused: int = 0
    fetches_skipped: int = 0
    searches_used: int = 0
    searches_failed: int = 0
    search_hits: int = 0
    sources_total: int = 0
    sources_read: int = 0
    sources_description_only: int = 0
    independent_origins: int = 0
    content_origins: int = 0
    copy_sources: int = 0
    text_chars: int = 0

    def as_dict(self) -> dict[str, int]:
        """Статистика обычным словарём."""
        return {
            "fetches_attempted": self.fetches_attempted,
            "fetches_ok": self.fetches_ok,
            "fetches_failed": self.fetches_failed,
            "fetches_reused": self.fetches_reused,
            "fetches_skipped": self.fetches_skipped,
            "searches_used": self.searches_used,
            "searches_failed": self.searches_failed,
            "search_hits": self.search_hits,
            "sources_total": self.sources_total,
            "sources_read": self.sources_read,
            "sources_description_only": self.sources_description_only,
            "independent_origins": self.independent_origins,
            "content_origins": self.content_origins,
            "copy_sources": self.copy_sources,
            "text_chars": self.text_chars,
        }


@dataclass(frozen=True, slots=True)
class EventEvidence:
    """Доказательная база одного события для следующего этапа.

    Атрибуты:
        event: Исходное событие отбора без изменений. Оценка S сохраняется:
            этот этап её не пересчитывает.
        sources: Источники события: сначала прочитанные, затем доступные
            только описанием.
        status: ``enriched`` (есть полезный текст и не было отказов),
            ``partial`` (часть источников не получена) или
            ``insufficient_data`` (полного текста нет).
        constraints: Ограничения доказательной базы словами: что не получено,
            что сокращено, где независимость не подтверждена.
        search_queries: Фактически выполненные целевые запросы.
        stats: Статистика запросов по событию.
    """

    event: SelectedEvent
    sources: tuple[EvidenceSource, ...]
    status: str
    constraints: tuple[str, ...]
    search_queries: tuple[str, ...]
    stats: EventEnrichmentStats

    @property
    def read_sources(self) -> tuple[EvidenceSource, ...]:
        """Источники, текст которых получен загрузкой."""
        return tuple(
            source for source in self.sources if source.access == ACCESS_READ
        )

    def as_dict(self, *, include_text: bool = False) -> dict[str, Any]:
        """Событие с доказательствами обычным словарём."""
        return {
            "event": self.event.as_dict(),
            "status": self.status,
            "constraints": list(self.constraints),
            "search_queries": list(self.search_queries),
            "sources": [
                source.as_dict(include_text=include_text)
                for source in self.sources
            ],
            "stats": self.stats.as_dict(),
        }


@dataclass(slots=True)
class EnrichmentStats:
    """Статистика обогащения всего выпуска.

    Атрибуты:
        events_total: Сколько событий пришло в этап.
        events_deduplicated: Сколько событий слито смысловой дедупликацией
            перед Fetch.
        events_enriched: Сколько событий получило полезный текст.
        events_partial: Сколько событий обогащено частично.
        events_insufficient: Сколько событий осталось без достаточных данных.
        fetches_attempted: Сколько загрузок выполнено.
        fetches_ok: Сколько загрузок завершилось текстом.
        fetches_failed: Сколько загрузок завершилось ошибкой.
        fetches_reused: Сколько источников взято из кеша прогона.
        fetches_skipped_budget: Сколько выбранных источников не загружено
            из-за исчерпанного бюджета выпуска.
        fetch_budget: Бюджет Fetch этого прогона.
        primary_fetch_budget: Бюджет первичного обогащения.
        verification_fetch_budget: Резерв Fetch на углублённую проверку.
        fetches_primary: Сколько Fetch израсходовано первичным проходом.
        fetches_verification: Сколько Fetch израсходовано на дополнительную
            проверку.
        searches_planned: Сколько целевых запросов запланировано.
        searches_used: Сколько целевых запросов выполнено.
        searches_failed: Сколько запросов завершилось ошибкой.
        search_hits: Сколько результатов вернул поиск.
        search_hits_duplicate: Сколько результатов совпало по ссылке с уже
            известными страницами.
        search_hits_after_cutoff: Сколько результатов поиска опубликовано
            позже информационного окна и поэтому не включено.
        publications_after_cutoff: Сколько публикаций события опубликовано
            позже информационного окна и поэтому не включено.
        search_budget: Действующий бюджет целевого поиска.
        search_budget_total: Общий поисковый бюджет выпуска.
        sources_total: Сколько источников сохранено.
        sources_read: Сколько источников прочитано.
        sources_description_only: Сколько источников доступно только описанием.
        content_origins: Сколько различных материалов среди прочитанных
            источников с учётом копий и языковых версий.
        copy_sources: Сколько прочитанных источников — копии или переводы.
        text_chars: Сколько символов текста сохранено всего.
        errors: Ошибки поиска и неожиданные сбои (без ключа API).
    """

    events_total: int = 0
    events_deduplicated: int = 0
    events_enriched: int = 0
    events_partial: int = 0
    events_insufficient: int = 0
    fetches_attempted: int = 0
    fetches_ok: int = 0
    fetches_failed: int = 0
    fetches_reused: int = 0
    fetches_skipped_budget: int = 0
    fetch_budget: int = 0
    primary_fetch_budget: int = 0
    verification_fetch_budget: int = 0
    fetches_primary: int = 0
    fetches_verification: int = 0
    searches_planned: int = 0
    searches_used: int = 0
    searches_failed: int = 0
    search_hits: int = 0
    search_hits_duplicate: int = 0
    search_hits_after_cutoff: int = 0
    publications_after_cutoff: int = 0
    search_budget: int = 0
    search_budget_total: int = 0
    sources_total: int = 0
    sources_read: int = 0
    sources_description_only: int = 0
    content_origins: int = 0
    copy_sources: int = 0
    text_chars: int = 0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Статистика обычным словарём."""
        return {
            "events_total": self.events_total,
            "events_deduplicated": self.events_deduplicated,
            "events_enriched": self.events_enriched,
            "events_partial": self.events_partial,
            "events_insufficient": self.events_insufficient,
            "fetches_attempted": self.fetches_attempted,
            "fetches_ok": self.fetches_ok,
            "fetches_failed": self.fetches_failed,
            "fetches_reused": self.fetches_reused,
            "fetches_skipped_budget": self.fetches_skipped_budget,
            "fetch_budget": self.fetch_budget,
            "primary_fetch_budget": self.primary_fetch_budget,
            "verification_fetch_budget": self.verification_fetch_budget,
            "fetches_primary": self.fetches_primary,
            "fetches_verification": self.fetches_verification,
            "searches_planned": self.searches_planned,
            "searches_used": self.searches_used,
            "searches_failed": self.searches_failed,
            "search_hits": self.search_hits,
            "search_hits_duplicate": self.search_hits_duplicate,
            "search_hits_after_cutoff": self.search_hits_after_cutoff,
            "publications_after_cutoff": self.publications_after_cutoff,
            "search_budget": self.search_budget,
            "search_budget_total": self.search_budget_total,
            "sources_total": self.sources_total,
            "sources_read": self.sources_read,
            "sources_description_only": self.sources_description_only,
            "content_origins": self.content_origins,
            "copy_sources": self.copy_sources,
            "text_chars": self.text_chars,
            "errors": list(self.errors),
        }


@dataclass(slots=True)
class EnrichmentResult:
    """Результат обогащения выпуска.

    Атрибуты:
        items: Доказательная база по событиям в порядке убывания S.
        stats: Статистика выпуска.
        config: Бюджеты, с которыми выполнен прогон.
        notes: Заметки о границах этапа.
    """

    items: list[EventEvidence] = field(default_factory=list)
    stats: EnrichmentStats = field(default_factory=EnrichmentStats)
    config: EnrichmentConfig = field(default_factory=EnrichmentConfig)
    notes: tuple[str, ...] = DEFAULT_NOTES

    def as_dict(self, *, include_text: bool = False) -> dict[str, Any]:
        """Результат обычным словарём; тексты — только по явному запросу."""
        return {
            "events": [
                item.as_dict(include_text=include_text) for item in self.items
            ],
            "stats": self.stats.as_dict(),
            "budget": {
                "fetch": {
                    "limit": self.config.fetch_budget,
                    "primary": self.config.primary_fetch_budget,
                    "verification": self.config.verification_fetch_budget,
                    "per_event": self.config.fetches_per_event,
                },
                "search": {
                    "limit": self.config.extra_search_budget,
                    "effective": self.config.effective_search_budget,
                    "shared_total": self.config.search_budget_total,
                    "shared_used_before": self.config.shared_search_used,
                },
                "text_chars_per_source": self.config.text_chars,
            },
            "notes": list(self.notes),
        }

    def editorial_payload(self) -> dict[str, Any]:
        """Структура для следующего этапа аналитической редакции.

        Отличие от :meth:`as_dict` — тексты включены: они нужны в памяти
        следующего этапа. Возвращённый словарь нельзя писать в публичный
        архив или репозиторий.
        """
        payload = self.as_dict(include_text=True)
        payload["handoff"] = {
            "stage": "analytical_edition",
            "texts_in_memory_only": True,
            "texts_untrusted": True,
            "confidence_not_assigned": True,
        }
        return payload

    def summary_lines(self) -> list[str]:
        """Короткие строки для лога ручного запуска."""
        stats = self.stats
        lines = [
            f"Событий: {stats.events_total} "
            f"(обогащено {stats.events_enriched}, "
            f"частично {stats.events_partial}, "
            f"недостаточно данных {stats.events_insufficient})",
            f"Fetch: {stats.fetches_attempted} из {stats.fetch_budget}; "
            f"успешно {stats.fetches_ok}, ошибок {stats.fetches_failed}, "
            f"из кеша {stats.fetches_reused}, "
            f"не загружено из-за бюджета {stats.fetches_skipped_budget}",
            f"Поиск: {stats.searches_used} из {stats.search_budget} "
            f"(общий бюджет {stats.search_budget_total}); "
            f"ошибок {stats.searches_failed}, результатов {stats.search_hits}, "
            f"повторов по ссылке {stats.search_hits_duplicate}",
            f"Источники: {stats.sources_total} "
            f"(прочитано {stats.sources_read}, "
            f"только описание {stats.sources_description_only}); "
            f"символов текста {stats.text_chars}",
        ]
        if stats.errors:
            lines.append("Ошибки: " + "; ".join(stats.errors))
        return lines


# ----------------------------------------------------------------------
# Внутренние кандидаты на загрузку
# ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Candidate:
    """Страница, которую можно загрузить для события."""

    source_id: str
    url: str
    normalized_url: str
    domain: str
    origin: str
    discovery: str
    title: str
    date: str | None
    date_precision: str
    independence_group: str | None
    description: str
    authority: int | None
    tier: int | None
    reliability: str | None
    quality: int
    completeness: int
    freshness: tuple[int, float]
    publication: Publication | None = None
    is_primary: bool = False

    def order_key(self) -> tuple[int, int, int, int, float, str]:
        """Порядок выбора: первоисточник, качество, полнота, свежесть, адрес.

        Релевантный первоисточник важнее пересказа СМИ: официальный
        пресс-релиз или документ регулятора идёт первым, даже если у
        пересказа длиннее описание.
        """
        return (
            0 if self.is_primary else 1,
            -self.quality,
            -self.completeness,
            -self.freshness[0],
            -self.freshness[1],
            self.normalized_url,
        )


@dataclass(frozen=True, slots=True)
class _FetchRecord:
    """Результат одной загрузки, сохраняемый в кеше прогона."""

    ok: bool
    text: str = ""
    title: str = ""
    truncated: bool = False
    failure_kind: str | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class _FetchOutcome:
    """Загрузка с указанием, была ли она выполнена и взята ли из кеша."""

    record: _FetchRecord
    reused: bool
    attempted: bool


@dataclass(frozen=True, slots=True)
class _SearchOutcome:
    """Результат целевого запроса."""

    attempted: bool
    ok: bool
    hits: tuple[SearchHit, ...]


#: Типы подменяемых функций Search и Fetch (для тестов и ручных прогонов).
SearchFunction = Callable[..., Sequence[SearchHit]]
FetchFunction = Callable[..., FetchedPage]


# ----------------------------------------------------------------------
# Признаки источника
# ----------------------------------------------------------------------


def _is_int(value: object) -> int | None:
    """Целое число или ``None`` (``bool`` числом не считается)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _clean(value: str, limit: int) -> str:
    """Строка без лишних пробелов, обрезанная по пределу."""
    return _RE_SPACES.sub(" ", value).strip()[:limit]


def _quality_score(
    *,
    authority: int | None,
    tier: int | None,
    reliability: str | None,
) -> int:
    """Приоритет источника при выборе страниц для чтения.

    Это порядок выбора, а не оценка достоверности. Приоритет источника
    ``tier`` (1 — первоисточник) и качественная надёжность важнее
    авторитетности поиска; авторитетность используется как вспомогательный
    признак, когда другой информации нет.
    """
    score = 0
    if tier is not None and 1 <= tier <= 4:
        score += (5 - tier) * 2
    score += _RELIABILITY_RANK.get((reliability or "").lower(), 0) * 2
    if authority is not None and 0 <= authority <= 4:
        score += authority
    return score


def _known_group(publication: Publication) -> str | None:
    """Подтверждённая группа происхождения публикации.

    У результатов поиска существующий этап подставляет домен в
    ``independence_group``. Домен — не доказательство независимости, поэтому
    такая группа не считается подтверждённой.
    """
    group = (publication.independence_group or "").strip()
    if not group:
        return None
    domain = (
        publication.source_domain or domain_from_url(publication.link) or ""
    ).strip()
    if publication.origin == ORIGIN_SEARCH and group == domain:
        return None
    return group


def _authority_value(value: object) -> int | None:
    """Авторитетность 0–4 или ``None``, если значение недопустимо."""
    authority = _is_int(value)
    if authority is None or not 0 <= authority <= 4:
        return None
    return authority


def _candidate_from_publication(
    publication: Publication, config: EnrichmentConfig
) -> _Candidate:
    """Построить кандидата из публикации пула."""
    normalized = publication.normalized_link or _normalize_link(publication.link)
    domain = (
        publication.source_domain or domain_from_url(normalized) or ""
    ).strip()
    summary = (publication.summary or "").strip()
    authority = _authority_value(publication.authority)
    return _Candidate(
        source_id=publication.publication_id,
        url=publication.link.strip(),
        normalized_url=normalized or publication.link.strip(),
        domain=domain,
        origin=publication.origin,
        discovery=DISCOVERY_EVENT,
        title=publication.title.strip(),
        date=publication.published,
        date_precision=date_precision(publication.published),
        independence_group=_known_group(publication),
        description=(
            _clean(summary, config.description_chars)
            if config.description_chars
            else ""
        ),
        authority=authority,
        tier=publication.tier,
        reliability=publication.reliability,
        quality=_quality_score(
            authority=authority,
            tier=publication.tier,
            reliability=publication.reliability,
        ),
        completeness=min(len(summary), COMPLETENESS_CAP),
        freshness=freshness_key(publication.published),
        publication=publication,
        is_primary=(
            publication.tier == 1
            or (authority is not None and authority >= 4)
        ),
    )


def _hit_date_precision(status: str) -> str:
    """Точность даты результата поиска в терминах публикации."""
    if status == DATE_EXACT:
        return DATE_PRECISION_EXACT
    if status == DATE_DAY:
        return DATE_PRECISION_DAY
    return DATE_PRECISION_UNKNOWN


def _parse_window_moment(value: str | None) -> datetime | None:
    """Разобрать дату источника в UTC; ``None`` — если она не читается."""
    text = (value or "").strip()
    if not text:
        return None
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _candidate_from_hit(
    hit: SearchHit, config: EnrichmentConfig
) -> _Candidate | None:
    """Построить кандидата из результата целевого поиска.

    Описание поиска сохраняется как описание, а не как текст страницы.
    Найденный результат с высокой авторитетностью получает приоритет при
    выборе страницы для чтения: целевой поиск ищет именно первоисточник.
    Возвращает ``None``, если адрес не даёт домена.
    """
    url = (hit.url or "").strip()
    title = (hit.title or "").strip()
    if not url or not title:
        return None
    normalized = _normalize_link(url)
    domain = domain_from_url(normalized)
    if not normalized or not domain:
        return None

    hit_date = parse_hit_date(hit.date)
    authority = _authority_value(hit.authority)
    quality = _quality_score(authority=authority, tier=None, reliability=None)
    if authority is not None and authority >= PRIMARY_AUTHORITY:
        quality += PRIMARY_AUTHORITY_BONUS * authority

    description = (hit.summary or "").strip() or (hit.snippet or "").strip()
    return _Candidate(
        source_id=make_publication_id(f"search:{domain}", normalized),
        url=url,
        normalized_url=normalized,
        domain=domain,
        origin=ORIGIN_SEARCH,
        discovery=DISCOVERY_SEARCH,
        title=title,
        date=hit_date.iso,
        date_precision=_hit_date_precision(hit_date.status),
        independence_group=None,
        description=(
            _clean(description, config.description_chars)
            if config.description_chars
            else ""
        ),
        authority=authority,
        tier=None,
        reliability=None,
        quality=quality,
        completeness=min(len(description), COMPLETENESS_CAP),
        freshness=freshness_key(hit_date.iso),
        publication=None,
        is_primary=(
            authority is not None and authority >= PRIMARY_AUTHORITY
        ),
    )


# ----------------------------------------------------------------------
# Выбор источников для Fetch
# ----------------------------------------------------------------------


def _provenance_is_new(candidate: _Candidate, chosen: Sequence[_Candidate]) -> bool:
    """Добавляет ли кандидат новое происхождение.

    Совпадение домена — то же происхождение. Совпадение известной группы
    источника — тоже: разные домены одной группы независимыми не считаются.
    """
    domains = {item.domain for item in chosen if item.domain}
    if candidate.domain and candidate.domain in domains:
        return False
    groups = {
        item.independence_group
        for item in chosen
        if item.independence_group
    }
    if (
        candidate.independence_group
        and candidate.independence_group in groups
    ):
        return False
    # Копия или языковая версия уже выбранного материала не добавляет
    # нового происхождения (8.3.2).
    if any(_same_origin(candidate, item) for item in chosen):
        return False
    return True


def _pick_candidates(
    candidates: Iterable[_Candidate], limit: int
) -> list[_Candidate]:
    """Выбрать до ``limit`` страниц, поощряя новое происхождение.

    Сначала берётся самый качественный кандидат. Каждый следующий —
    самый качественный из тех, что добавляют новое происхождение; если таких
    нет, берётся лучший из оставшихся. Ссылки не повторяются.
    """
    if limit <= 0:
        return []
    unique: list[_Candidate] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate.normalized_url in seen:
            continue
        seen.add(candidate.normalized_url)
        unique.append(candidate)

    ordered = sorted(unique, key=_Candidate.order_key)
    selected: list[_Candidate] = []
    while ordered and len(selected) < limit:
        index = 0
        for position, candidate in enumerate(ordered):
            if _provenance_is_new(candidate, selected):
                index = position
                break
        selected.append(ordered.pop(index))
    return selected


def _verification_candidates(plan: "_EventPlan") -> list[_Candidate]:
    """Кандидаты углублённой проверки без копий уже прочитанного материала.

    Если первоисточник уже прочитан, пересказы того же пресс-релиза не
    тратят дополнительный Fetch. Если загрузка первоисточника не удалась,
    одна копия допускается как запасной путь к тому же содержанию.
    """
    all_candidates = [*plan.event_candidates, *plan.search_candidates]
    attempted = [
        candidate
        for candidate in all_candidates
        if candidate.normalized_url in plan.outcomes
    ]
    successful = [
        candidate
        for candidate in attempted
        if plan.outcomes[candidate.normalized_url].record.ok
    ]
    failed = [
        candidate
        for candidate in attempted
        if not plan.outcomes[candidate.normalized_url].record.ok
    ]
    pending = [
        candidate
        for candidate in all_candidates
        if candidate.normalized_url not in plan.outcomes
    ]
    result: list[_Candidate] = []
    for candidate in sorted(pending, key=_Candidate.order_key):
        same_domain = any(
            candidate.domain and candidate.domain == source.domain
            for source in successful
        )
        is_copy = same_domain or any(
            _same_origin(candidate, source) for source in successful
        )
        if is_copy and not any(
            _same_origin(candidate, source) for source in failed
        ):
            if same_domain:
                plan.same_domain_skipped += 1
            else:
                plan.copies_skipped += 1
            continue
        result.append(candidate)
    return result


def select_sources_for_event(
    event: SelectedEvent,
    publications: Mapping[str, Publication] | Iterable[Publication],
    *,
    limit: int | None = None,
    config: EnrichmentConfig | None = None,
) -> list[Publication]:
    """Выбрать публикации события для Fetch (публичный помощник).

    Аргументы:
        event: Событие отбора.
        publications: Публикации по ID или их список.
        limit: Сколько страниц выбрать. По умолчанию
            ``config.fetches_per_event``.
        config: Бюджеты; ``None`` — значения по умолчанию.

    Возвращает:
        Публикации в порядке приоритета загрузки: сначала качество и
        полнота, затем новое происхождение. Одинаковые ссылки не повторяются.
    """
    effective = config or EnrichmentConfig()
    resolved_limit = (
        effective.fetches_per_event if limit is None else limit
    )
    if isinstance(publications, Mapping):
        by_id = dict(publications)
    else:
        by_id = {item.publication_id: item for item in publications}

    candidates = [
        _candidate_from_publication(by_id[publication_id], effective)
        for publication_id in event.publication_ids
        if publication_id in by_id
    ]
    picked = _pick_candidates(candidates, resolved_limit)
    return [
        candidate.publication
        for candidate in picked
        if candidate.publication is not None
    ]


# ----------------------------------------------------------------------
# Целевой поиск
# ----------------------------------------------------------------------


def _strip_leading_verb(text: str) -> str:
    """Убрать служебный глагол из шага проверки: «открыть …» → «…»."""
    return _RE_LEADING_VERB.sub("", text.strip()).strip()


def _phrase(value: str, limit: int = 80) -> str:
    """Компактная фраза для запроса: без лишних пробелов и знаков по краям."""
    cleaned = _RE_SPACES.sub(" ", (value or "").strip())
    cleaned = cleaned.strip(" .,:;!?—-«»\"'")
    return cleaned[:limit].strip()


def _first_sentence(value: str) -> str:
    """Первое предложение текста (для запроса по существенному изменению)."""
    text = (value or "").strip()
    if not text:
        return ""
    return _phrase(_RE_SENTENCE.split(text, maxsplit=1)[0])


def _compose_query(base: str, suffix: str = "") -> str:
    """Собрать запрос в пределах ``MAX_QUERY_CHARS``."""
    text = _phrase(base, len(base))
    if not text:
        return ""
    suffix = suffix.strip()
    room = MAX_QUERY_CHARS - (len(suffix) + 1 if suffix else 0)
    if room < 3:
        return text[:MAX_QUERY_CHARS].strip()
    clipped = text[:room].rstrip(" ,;:-—-")
    if not clipped:
        return ""
    return f"{clipped} {suffix}".strip() if suffix else clipped


def _with_window(query: str, config: EnrichmentConfig) -> str:
    """Добавить к целевому запросу операторы информационного окна.

    Целевой поиск ищет доказательства по конкретному событию; без окна он
    приносил бы и сведения, появившиеся после выпуска. Операторы добавляются
    в пределах предела длины запроса: текст сокращается, а не окно.
    """
    after = config.window_after
    before = config.window_before
    if after is None and before is None:
        return query
    parts: list[str] = []
    if after is not None:
        parts.append(f"after:{after.isoformat()}")
    if before is not None:
        parts.append(f"before:{before.isoformat()}")
    suffix = " ".join(parts)
    room = MAX_QUERY_CHARS - (len(suffix) + 1)
    if room < 3:
        return query[:MAX_QUERY_CHARS].strip()
    clipped = _phrase(query, room).rstrip(" ,;:-—-")
    if not clipped:
        return suffix
    return f"{clipped} {suffix}"


def build_search_queries(event: SelectedEvent) -> tuple[str, ...]:
    """Целевые запросы события: субъект, изменение, потребность проверки.

    Запросы строятся детерминированно из полей события; модели здесь нет.
    Первый запрос нацелен на первоисточник субъекта, второй — на существенное
    изменение, третий — на шаг проверки из ``verification``. Повторы
    убираются, длина каждого запроса не превышает предел Search API.

    Аргументы:
        event: Событие отбора.

    Возвращает:
        Кортеж до трёх запросов; пустой, если полей не хватает.
    """
    subject = _phrase(event.title, 90) or _first_sentence(event.change)
    change = _first_sentence(event.change)
    verification = ""
    if event.verification:
        verification = _phrase(_strip_leading_verb(event.verification[0]), 80)

    raw = [
        _compose_query(subject, "официальный сайт"),
        _compose_query(change),
        _compose_query(verification),
    ]
    queries: list[str] = []
    for query in raw:
        if query and query not in queries:
            queries.append(query)
    return tuple(queries)


def _needs_search(
    event: SelectedEvent, publications: Sequence[Publication]
) -> bool:
    """Нужен ли событию дополнительный поиск.

    Поиск не тратится на событие, у которого уже есть несколько источников
    с подтверждённым разным происхождением и нет заявленных пробелов.
    """
    if not publications:
        return True
    groups = {
        group
        for group in (_known_group(item) for item in publications)
        if group
    }
    if len(groups) < 2:
        return True
    if event.evidence_limits.strip():
        return True
    if event.verification:
        return True
    return False


def _plan_searches(
    events: Sequence[SelectedEvent],
    publications_by_event: Sequence[Sequence[Publication]],
    budget: int,
) -> list[list[str]]:
    """Распределить целевые запросы по событиям в порядке значимости.

    Запросы раздаются по кругу: сначала по одному самому важному запросу
    каждому событию, затем — вторые, если бюджет остался. Так один крупный
    сюжет не забирает весь небольшой запас запросов.
    """
    query_sets: list[list[str]] = []
    for event, publications in zip(events, publications_by_event):
        if budget > 0 and _needs_search(event, publications):
            query_sets.append(list(build_search_queries(event)))
        else:
            query_sets.append([])

    plans: list[list[str]] = [[] for _ in events]
    remaining = max(0, budget)
    for round_index in range(MAX_SEARCHES_PER_EVENT):
        for index, queries in enumerate(query_sets):
            if remaining <= 0:
                break
            if round_index < len(queries):
                plans[index].append(queries[round_index])
                remaining -= 1
        if remaining <= 0:
            break
    return plans


# ----------------------------------------------------------------------
# Загрузка и учёт бюджета
# ----------------------------------------------------------------------


def _error_text(exc: BaseException) -> str:
    """Текст ошибки без ключа API и в пределах разумной длины."""
    return _clean(str(exc), ERROR_LIMIT)


def _failure_kind(exc: BaseException) -> str:
    """Код причины ошибки загрузки."""
    if isinstance(exc, DeepSeekHTTPError):
        code = exc.status_code
        if code in (401, 403):
            return FAILURE_ACCESS_DENIED
        if code in (404, 410):
            return FAILURE_NOT_FOUND
        if code == 429:
            return FAILURE_RATE_LIMITED
        if code in (408, 504):
            return FAILURE_TIMEOUT
        return FAILURE_HTTP
    if isinstance(exc, DeepSeekResponseError):
        return FAILURE_EMPTY_RESPONSE
    if isinstance(exc, ValueError):
        return FAILURE_INVALID_URL
    if isinstance(exc, TimeoutError):
        return FAILURE_TIMEOUT
    if isinstance(exc, DeepSeekError):
        return FAILURE_NETWORK
    return FAILURE_NETWORK


@dataclass(slots=True)
class _RunState:
    """Состояние прогона: кеш страниц, остатки бюджета, общая статистика."""

    config: EnrichmentConfig
    search_func: SearchFunction
    fetch_func: FetchFunction
    client: Any
    api_key: str | None
    cache: dict[str, _FetchRecord]
    fetch_left: int
    search_left: int
    stats: EnrichmentStats

    def search(self, query: str) -> _SearchOutcome:
        """Выполнить целевой запрос; ошибка не прерывает прогон."""
        if self.search_left <= 0:
            return _SearchOutcome(attempted=False, ok=False, hits=())
        self.search_left -= 1
        self.stats.searches_used += 1
        try:
            hits = tuple(
                self.search_func(
                    query,
                    count=self.config.results_per_search,
                    client=self.client,
                    api_key=self.api_key,
                )
            )
        except MissingAPIKeyError:
            # Ошибка настройки, а не отдельного источника: пробрасываем.
            raise
        except Exception as exc:  # noqa: BLE001 — граница изоляции запроса
            self.stats.searches_failed += 1
            self.stats.errors.append(
                f"поиск «{_clean(query, 60)}»: {_error_text(exc)}"
            )
            return _SearchOutcome(attempted=True, ok=False, hits=())
        self.stats.search_hits += len(hits)
        return _SearchOutcome(attempted=True, ok=True, hits=hits)

    def fetch(self, candidate: _Candidate) -> _FetchOutcome:
        """Загрузить страницу или взять её из кеша; бюджет — только на попытку."""
        key = candidate.normalized_url
        cached = self.cache.get(key)
        if cached is not None:
            self.stats.fetches_reused += 1
            return _FetchOutcome(record=cached, reused=True, attempted=False)
        if self.fetch_left <= 0:
            self.stats.fetches_skipped_budget += 1
            return _FetchOutcome(
                record=_FetchRecord(
                    ok=False, failure_kind=FAILURE_BUDGET
                ),
                reused=False,
                attempted=False,
            )

        self.fetch_left -= 1
        self.stats.fetches_attempted += 1
        record = self._request(candidate.url)
        self.cache[key] = record
        if record.ok:
            self.stats.fetches_ok += 1
        else:
            self.stats.fetches_failed += 1
        return _FetchOutcome(record=record, reused=False, attempted=True)

    def _request(self, url: str) -> _FetchRecord:
        """Одна сетевая попытка через существующий Fetch API."""
        try:
            page = self.fetch_func(
                url,
                max_chars=self.config.text_chars,
                client=self.client,
                api_key=self.api_key,
            )
        except MissingAPIKeyError:
            raise
        except Exception as exc:  # noqa: BLE001 — граница изоляции источника
            return _FetchRecord(
                ok=False,
                failure_kind=_failure_kind(exc),
                error=_error_text(exc),
            )

        content = str(getattr(page, "content", "") or "")
        title = str(getattr(page, "title", "") or "").strip()
        if not content.strip():
            return _FetchRecord(
                ok=False,
                failure_kind=FAILURE_EMPTY_RESPONSE,
                error="в ответе Fetch API нет текста страницы",
            )
        text = content[: self.config.text_chars]
        truncated = bool(getattr(page, "truncated", False)) or (
            len(content) > self.config.text_chars
        )
        return _FetchRecord(
            ok=True,
            text=text,
            title=title,
            truncated=truncated,
        )


# ----------------------------------------------------------------------
# Сборка доказательств
# ----------------------------------------------------------------------


def _evidence_source(
    candidate: _Candidate,
    outcome: _FetchOutcome | None,
    config: EnrichmentConfig,
) -> EvidenceSource:
    """Собрать источник доказательств из кандидата и результата загрузки."""
    if outcome is None:
        record = _FetchRecord(
            ok=False, failure_kind=FAILURE_PER_EVENT_LIMIT
        )
        reused = False
        attempted = False
    else:
        record = outcome.record
        reused = outcome.reused
        attempted = outcome.attempted

    if record.ok:
        text = record.text
        truncated = record.truncated
        limits: list[str] = []
        if truncated:
            limits.append(LIMIT_TRUNCATED)
        if len(text) < config.min_useful_chars:
            limits.append(LIMIT_THIN)
        if _RE_PAYWALL.search(text):
            limits.append(LIMIT_PAYWALL)
        return EvidenceSource(
            source_id=candidate.source_id,
            url=candidate.url,
            normalized_url=candidate.normalized_url,
            domain=candidate.domain,
            origin=candidate.origin,
            discovery=candidate.discovery,
            title=record.title or candidate.title,
            date=candidate.date,
            date_precision=candidate.date_precision,
            independence_group=candidate.independence_group,
            access=ACCESS_READ,
            fetch_status=FETCH_OK,
            failure_kind=None,
            text=text,
            description=candidate.description,
            truncated=truncated,
            limits=tuple(limits),
            error=None,
            reused=reused,
            authority=candidate.authority,
            tier=candidate.tier,
            reliability=candidate.reliability,
        )

    failure_kind = record.failure_kind or FAILURE_NETWORK
    return EvidenceSource(
        source_id=candidate.source_id,
        url=candidate.url,
        normalized_url=candidate.normalized_url,
        domain=candidate.domain,
        origin=candidate.origin,
        discovery=candidate.discovery,
        title=candidate.title,
        date=candidate.date,
        date_precision=candidate.date_precision,
        independence_group=candidate.independence_group,
        access=ACCESS_DESCRIPTION,
        fetch_status=(
            FETCH_FAILED
            if attempted or (reused and not record.ok)
            else FETCH_NOT_ATTEMPTED
        ),
        failure_kind=failure_kind,
        text="",
        description=candidate.description,
        truncated=False,
        limits=(failure_kind,),
        error=record.error,
        reused=reused,
        authority=candidate.authority,
        tier=candidate.tier,
        reliability=candidate.reliability,
    )


def _source_order_key(
    source: EvidenceSource,
) -> tuple[int, int, int, str]:
    """Сначала прочитанные источники события, затем найденные поиском."""
    return (
        0 if source.access == ACCESS_READ else 1,
        0 if source.discovery == DISCOVERY_EVENT else 1,
        -source.text_chars,
        source.normalized_url,
    )


def _join_domains(values: Iterable[str]) -> str:
    """Уникальные домены через запятую."""
    return ", ".join(dict.fromkeys(value for value in values if value))


#: Признаки синдицированного материала: разные домены и языковые версии
#: одного текста не являются независимыми подтверждениями (8.3.2).
_SYNDICATION_MARKERS: tuple[str, ...] = (
    "reuters",
    "bloomberg",
    "associated press",
    "afp",
    "ap news",
    "ブルームバーグ",
    "ロイター",
    "로이터",
    "路透",
    "彭博",
)

#: Признаки того, что материал пересказывает другой источник.
_CITATION_MARKERS: tuple[str, ...] = (
    "citing",
    "reports",
    "according to",
    "по данным",
    "сообщает",
    "перевод",
    "번역",
    "reuters",
    "bloomberg",
    "afp",
    "ブルームバーグ",
    "ロイター",
    "로이터",
)

_RE_ORIGIN_NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?(?![\w.])")
_RE_ORIGIN_WORD = re.compile(r"[\w\u0400-\u04ff]+", re.UNICODE)

_ORIGIN_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "will",
        "its",
        "и",
        "в",
        "на",
        "с",
        "по",
        "для",
        "из",
        "от",
        "как",
        "что",
        "это",
    }
)


def _title_tokens(text: str) -> frozenset[str]:
    """Значимые токены заголовка для сравнения источников."""
    return frozenset(
        token.lower()
        for token in _RE_ORIGIN_WORD.findall(text or "")
        if len(token) >= 3 and token.lower() not in _ORIGIN_STOPWORDS
    )


def _token_similarity(left: frozenset[str], right: frozenset[str]) -> float:
    """Сходство наборов токенов (Jaccard)."""
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _origin_numbers(text: str) -> frozenset[str]:
    """Числа материала — грубый признак копии или языковой версии."""
    return frozenset(
        match.group(0).replace(",", ".")
        for match in _RE_ORIGIN_NUMBER.finditer(text or "")
    )


def _syndication_markers(text: str) -> frozenset[str]:
    """Агентства и признаки пересказа в тексте."""
    lowered = (text or "").lower()
    return frozenset(
        marker for marker in _SYNDICATION_MARKERS if marker in lowered
    )


def _citation_marker(text: str) -> bool:
    """Есть ли в тексте указание на пересказ другого материала."""
    lowered = (text or "").lower()
    return any(marker in lowered for marker in _CITATION_MARKERS)


def _script(text: str) -> str:
    """Основная письменность текста: latin, cyrillic, cjk, hangul, other."""
    snippet = (text or "")[:2000]
    counts = {
        "cyrillic": len(re.findall(r"[А-Яа-яЁё]", snippet)),
        "cjk": len(re.findall(r"[\u4e00-\u9fff]", snippet)),
        "hangul": len(re.findall(r"[\uac00-\ud7af]", snippet)),
        "latin": len(re.findall(r"[A-Za-z]", snippet)),
    }
    script, count = max(counts.items(), key=lambda item: item[1])
    return script if count else "other"


def _registrable_domain(domain: str) -> str:
    """Домен без ``www`` и служебных поддоменов для сравнения происхождения."""
    cleaned = (domain or "").strip().lower()
    if cleaned.startswith("www."):
        cleaned = cleaned[4:]
    parts = cleaned.split(".")
    if len(parts) > 2:
        # Простая эвристика без публичного суффикса: двухуровневые зоны
        # вроде co.uk сохраняются.
        if parts[-2] in {"co", "com", "org", "net", "gov", "ac"} and len(parts) >= 3:
            return ".".join(parts[-3:])
        return ".".join(parts[-2:])
    return cleaned


def _date_close(left: str | None, right: str | None, days: int = 2) -> bool:
    """Даты публикации близки или хотя бы одна неизвестна."""
    if not left or not right:
        return True
    left_day = str(left)[:10]
    right_day = str(right)[:10]
    try:
        from datetime import date as _date

        return abs(
            (_date.fromisoformat(left_day) - _date.fromisoformat(right_day)).days
        ) <= days
    except ValueError:
        return True


def _same_origin(left: Any, right: Any) -> bool:
    """Восходят ли два источника к одному материалу.

    Учитываются ссылка, домен, совпадение заголовка, агентство, набор чисел
    и высокая схожесть текста. Это не доказательство независимости: функция
    нужна, чтобы не считать разные домены и языковые версии одного
    пресс-релиза независимыми подтверждениями (8.3.2).
    """
    if getattr(left, "normalized_url", "") and (
        left.normalized_url == getattr(right, "normalized_url", "")
    ):
        return True
    if getattr(left, "domain", "") and (
        _registrable_domain(left.domain)
        == _registrable_domain(getattr(right, "domain", ""))
    ):
        return True

    left_title = str(getattr(left, "title", "") or "")
    right_title = str(getattr(right, "title", "") or "")
    left_title_tokens = _title_tokens(left_title)
    right_title_tokens = _title_tokens(right_title)
    title_similarity = _token_similarity(
        left_title_tokens, right_title_tokens
    )
    left_text = f"{left_title} {getattr(left, 'description', '') or ''}"
    right_text = f"{right_title} {getattr(right, 'description', '') or ''}"
    shared_numbers = _origin_numbers(left_text) & _origin_numbers(right_text)
    shared_title = left_title_tokens & right_title_tokens
    if (
        title_similarity >= 0.75
        and min(len(left_title_tokens), len(right_title_tokens)) >= 3
        and _origin_numbers(left_title) == _origin_numbers(right_title)
        and _date_close(
            getattr(left, "date", None), getattr(right, "date", None)
        )
    ):
        return True

    left_body = str(getattr(left, "text", "") or "")
    right_body = str(getattr(right, "text", "") or "")
    if len(left_body) > 300 and len(right_body) > 300:
        ratio = SequenceMatcher(
            None, left_body[:4000], right_body[:4000]
        ).ratio()
        if ratio >= 0.8 and (
            (
                title_similarity >= 0.85
                and _origin_numbers(left_title) == _origin_numbers(right_title)
            )
            or _syndication_markers(left_text) & _syndication_markers(right_text)
        ):
            return True

    markers = _syndication_markers(left_text) & _syndication_markers(right_text)
    left_script = _script(left_text)
    right_script = _script(right_text)
    if markers and (
        left_script != right_script or title_similarity >= 0.25
    ):
        return True

    if (
        len(shared_numbers) >= 2
        and _date_close(getattr(left, "date", None), getattr(right, "date", None))
        and (
            left_script != right_script
            or _citation_marker(left_text)
            or _citation_marker(right_text)
        )
    ):
        return True
    return False


def origin_groups(
    sources: Sequence[EvidenceSource],
) -> list[list[EvidenceSource]]:
    """Сгруппировать источники по происхождению материала.

    Копии и языковые версии одного пресс-релиза попадают в одну группу.
    Источники без подтверждённой независимости не объявляются независимыми:
    группировка только не даёт посчитать копии разными подтверждениями.
    """
    groups: list[list[EvidenceSource]] = []
    for source in sources:
        for group in groups:
            if any(_same_origin(source, member) for member in group):
                group.append(source)
                break
        else:
            groups.append([source])
    return groups


def is_primary_source(source: EvidenceSource) -> bool:
    """Кандидат в первоисточники — признак для приоритета Fetch.

    Повышенная авторитетность поиска (3–4) или tier 1 — достаточный признак
    для проверки собственного заявления источника (8.7), но не для
    подтверждения независимых утверждений о третьих лицах.

    **Это не доказательство первичности.** Авторитетность поиска лишь
    означает, что страница похожа на первоисточник; подтверждать уровень C-4
    может только реально прочитанный первоисточник
    (:func:`is_primary_evidence`).
    """
    if source.tier == 1:
        return True
    if source.authority is not None and source.authority >= PRIMARY_AUTHORITY:
        return True
    return False


def is_primary_evidence(source: EvidenceSource) -> bool:
    """Реально прочитанный первоисточник, а не авторитетная ссылка.

    Первичность определяется происхождением источника, а не оценкой
    авторитетности поиска: источник должен быть объявлен первичным
    (``tier 1`` в ``config/sources.yaml``), текст должен быть действительно
    прочитан, не сокращён до заглушки и не урезан платной подпиской.
    """
    if source.access != ACCESS_READ or not source.text:
        return False
    if LIMIT_PAYWALL in source.limits or LIMIT_THIN in source.limits:
        return False
    return source.tier == PRIMARY_TIER



def _constraints_for_event(
    *,
    config: EnrichmentConfig,
    sources: Sequence[EvidenceSource],
    selected: Sequence[_Candidate],
    outcomes: Mapping[str, _FetchOutcome],
    useful: Sequence[EvidenceSource],
    independent_origins: int,
    content_origins: int,
    search_evidence: Sequence[_Candidate],
    search_skipped_budget: bool,
    missing_publications: int,
    duplicate_links: int,
) -> list[str]:
    """Сформулировать ограничения доказательной базы события словами."""
    constraints: list[str] = []

    if missing_publications:
        constraints.append(
            f"Нет данных о {missing_publications} публикациях события в "
            "результате отбора."
        )
    if duplicate_links:
        constraints.append(
            f"Совпадающие ссылки: {duplicate_links} публикаций указывают на "
            "один источник."
        )

    failed: list[tuple[str, str]] = []
    skipped = 0
    for candidate in selected:
        outcome = outcomes.get(candidate.normalized_url)
        if outcome is None:
            skipped += 1
            continue
        if outcome.reused:
            if not outcome.record.ok:
                failed.append(
                    (
                        candidate.domain,
                        outcome.record.failure_kind or FAILURE_NETWORK,
                    )
                )
            continue
        if not outcome.attempted:
            skipped += 1
            continue
        if not outcome.record.ok:
            failed.append(
                (candidate.domain, outcome.record.failure_kind or FAILURE_NETWORK)
            )
    if skipped:
        constraints.append(
            f"Бюджет Fetch исчерпан: не загружено источников — {skipped}."
        )
    if failed:
        shown = ", ".join(f"{domain} ({kind})" for domain, kind in failed[:3])
        rest = len(failed) - 3
        suffix = f" и ещё {rest}" if rest > 0 else ""
        constraints.append(f"Не удалось загрузить: {shown}{suffix}.")

    if not useful:
        constraints.append(
            "Полный текст не получен: сведения не считать проверенными."
        )

    read_sources = tuple(
        source for source in sources if source.access == ACCESS_READ
    )
    truncated = _join_domains(
        source.domain
        for source in read_sources
        if LIMIT_TRUNCATED in source.limits
    )
    if truncated:
        constraints.append(
            f"Текст сокращён до {config.text_chars} символов: {truncated}."
        )
    paywalled = _join_domains(
        source.domain
        for source in read_sources
        if LIMIT_PAYWALL in source.limits
    )
    if paywalled:
        constraints.append(
            "Признаки ограниченной доступности (подписка/вход): "
            f"{paywalled}."
        )
    thin = _join_domains(
        source.domain
        for source in read_sources
        if LIMIT_THIN in source.limits
    )
    if thin:
        constraints.append(
            f"Текст короче {config.min_useful_chars} символов: {thin}."
        )

    description_only = sum(
        1 for source in sources if source.access == ACCESS_DESCRIPTION
    )
    if description_only:
        constraints.append(
            "Часть источников доступна только описанием: это не полный текст."
        )

    if len(useful) == 1:
        repeated_domain = [
            candidate
            for candidate in selected
            if candidate.domain
            and candidate.domain == useful[0].domain
            and candidate.normalized_url != useful[0].normalized_url
        ]
        if not repeated_domain:
            # Копии того же домена могли не попасть в отбор кандидатов:
            # тогда они видны только как источники события без полного текста.
            repeated_domain = [
                source
                for source in sources
                if source is not useful[0]
                and source.domain
                and source.domain == useful[0].domain
                and source.normalized_url != useful[0].normalized_url
            ]
        if repeated_domain:
            constraints.append(
                "Все прочитанные источники — один домен: повторные публикации "
                "того же домена не загружались; независимого подтверждения нет."
            )
        else:
            constraints.append(
                "Единственный прочитанный источник: независимого подтверждения нет."
            )
    elif len(useful) >= 2:
        domains = {source.domain for source in useful if source.domain}
        if len(domains) == 1:
            constraints.append(
                "Все прочитанные источники — один домен: независимого "
                "подтверждения нет."
            )
        elif content_origins == 1:
            constraints.append(
                "Независимость не подтверждена: разные домены не считаются "
                "независимыми; все прочитанные источники восходят к одному "
                "материалу (копии или языковые версии)."
            )
        elif independent_origins < 2:
            constraints.append(
                "Независимость происхождения не подтверждена: разные домены "
                "не считаются независимыми источниками."
            )

    read_keys = {
        source.normalized_url
        for source in sources
        if source.access == ACCESS_READ
    }
    unread_primary = [
        candidate
        for candidate in search_evidence
        if candidate.authority is not None
        and candidate.authority >= PRIMARY_AUTHORITY
        and candidate.normalized_url not in read_keys
        and candidate.normalized_url not in outcomes
    ]
    if unread_primary:
        constraints.append(
            "Первоисточник известен только по ссылке и не прочитан: считать "
            "непроверенным."
        )
    failed_primary = [
        candidate
        for candidate in selected
        if candidate.authority is not None
        and candidate.authority >= PRIMARY_AUTHORITY
        and outcomes.get(candidate.normalized_url) is not None
        and outcomes[candidate.normalized_url].attempted
        and not outcomes[candidate.normalized_url].record.ok
    ]
    if failed_primary:
        constraints.append(
            "Первоисточник недоступен: сведения из него не считаются "
            "проверенными."
        )

    if search_skipped_budget:
        constraints.append(
            "Дополнительный поиск не выполнен: исчерпан бюджет этапа."
        )
    return constraints


def _status_for_event(
    useful: Sequence[EvidenceSource],
    stats: EventEnrichmentStats,
) -> str:
    """Статус события: сколько доказательств реально получено."""
    if not useful:
        return STATUS_INSUFFICIENT
    if stats.fetches_failed or stats.fetches_skipped or stats.searches_failed:
        return STATUS_PARTIAL
    return STATUS_ENRICHED


@dataclass(slots=True)
class _EventPlan:
    """Состояние обогащения одного события между двумя проходами бюджета."""

    event: SelectedEvent
    publications: list[Publication]
    missing_publications: int
    duplicate_links: int
    event_candidates: list[_Candidate]
    planned_queries: list[str]
    executed_queries: list[str] = field(default_factory=list)
    search_candidates: list[_Candidate] = field(default_factory=list)
    outcomes: dict[str, _FetchOutcome] = field(default_factory=dict)
    search_skipped_budget: bool = False
    verification_skipped: bool = False
    search_failed: bool = False
    copies_skipped: int = 0
    same_domain_skipped: int = 0
    post_cutoff_skipped: int = 0
    local: EventEnrichmentStats = field(default_factory=EventEnrichmentStats)
    seen_urls: set[str] = field(default_factory=set)


def _prepare_plan(
    event: SelectedEvent,
    selection: SelectionResult,
    planned_queries: Sequence[str],
    state: _RunState,
) -> _EventPlan:
    """Собрать кандидатов события без сетевых запросов.

    Публикации, опубликованные позже cutoff, в доказательную базу не
    попадают: выпуск не должен опираться на сведения, появившиеся после
    окончания информационного окна.
    """
    publications: list[Publication] = []
    missing_publications = 0
    post_cutoff = 0
    for publication_id in event.publication_ids:
        publication = selection.publications.get(publication_id)
        if publication is None:
            missing_publications += 1
            continue
        if state.config.is_after_cutoff(publication.published):
            post_cutoff += 1
            continue
        publications.append(publication)

    event_candidates: list[_Candidate] = []
    seen_urls: set[str] = set()
    duplicate_links = 0
    for publication in publications:
        candidate = _candidate_from_publication(publication, state.config)
        if candidate.normalized_url in seen_urls:
            duplicate_links += 1
            continue
        seen_urls.add(candidate.normalized_url)
        event_candidates.append(candidate)

    return _EventPlan(
        event=event,
        publications=publications,
        missing_publications=missing_publications,
        duplicate_links=duplicate_links,
        event_candidates=event_candidates,
        planned_queries=list(planned_queries),
        seen_urls=seen_urls,
        post_cutoff_skipped=post_cutoff,
    )


def _fetch_candidates(
    plan: _EventPlan,
    candidates: Sequence[_Candidate],
    state: _RunState,
    *,
    limit: int,
    deliberate: bool,
) -> None:
    """Загрузить до ``limit`` кандидатов события.

    ``deliberate=True`` — первый проход: даже при исчерпанном бюджете
    фиксируется пропуск, чтобы он был виден в ограничениях. ``False`` —
    второй проход: дополнительная проверка просто не начинается, если
    бюджета нет, и не превращает уже обогащённое событие в частичное.
    """
    for candidate in _pick_candidates(candidates, limit):
        if candidate.normalized_url in plan.outcomes:
            continue
        if not deliberate and state.fetch_left <= 0:
            plan.verification_skipped = True
            break
        outcome = state.fetch(candidate)
        plan.outcomes[candidate.normalized_url] = outcome
        if outcome.reused:
            plan.local.fetches_reused += 1
            if outcome.record.ok:
                plan.local.fetches_ok += 1
            else:
                plan.local.fetches_failed += 1
        elif outcome.attempted:
            plan.local.fetches_attempted += 1
            if outcome.record.ok:
                plan.local.fetches_ok += 1
            else:
                plan.local.fetches_failed += 1
        else:
            plan.local.fetches_skipped += 1


def _search_for_plan(
    plan: _EventPlan,
    state: _RunState,
    stats: EnrichmentStats,
) -> None:
    """Выполнить запланированные целевые запросы события.

    Запрос получает окно дат: сведения, появившиеся после cutoff, не должны
    попадать в доказательную базу. Результаты, чья дата всё же оказалась
    позже окна, отбрасываются и учитываются отдельно.
    """
    for query in plan.planned_queries:
        windowed = _with_window(query, state.config)
        outcome = state.search(windowed)
        if not outcome.attempted:
            plan.search_skipped_budget = True
            break
        plan.executed_queries.append(windowed)
        plan.local.searches_used += 1
        if not outcome.ok:
            plan.local.searches_failed += 1
            plan.search_failed = True
            continue
        plan.local.search_hits += len(outcome.hits)
        for hit in outcome.hits:
            candidate = _candidate_from_hit(hit, state.config)
            if candidate is None:
                continue
            if state.config.is_after_cutoff(candidate.date):
                stats.search_hits_after_cutoff += 1
                plan.post_cutoff_skipped += 1
                continue
            if candidate.normalized_url in plan.seen_urls:
                stats.search_hits_duplicate += 1
                continue
            plan.seen_urls.add(candidate.normalized_url)
            plan.search_candidates.append(candidate)


def _finalize_plan(plan: _EventPlan, state: _RunState) -> EventEvidence:
    """Собрать доказательную базу события после двух проходов бюджета."""
    local = plan.local
    constraints: list[str] = []

    search_evidence = sorted(
        plan.search_candidates, key=lambda candidate: candidate.order_key()
    )[: state.config.search_evidence_limit]
    entries: list[tuple[_Candidate, _FetchOutcome | None]] = [
        (candidate, plan.outcomes.get(candidate.normalized_url))
        for candidate in plan.event_candidates
    ]
    entries.extend(
        (candidate, plan.outcomes.get(candidate.normalized_url))
        for candidate in search_evidence
    )
    sources = [
        _evidence_source(candidate, outcome, state.config)
        for candidate, outcome in entries
    ]
    sources.sort(key=_source_order_key)

    useful = tuple(
        source
        for source in sources
        if source.access == ACCESS_READ
        and source.text_chars >= state.config.min_useful_chars
    )
    local.sources_total = len(sources)
    local.sources_read = sum(
        1 for source in sources if source.access == ACCESS_READ
    )
    local.sources_description_only = local.sources_total - local.sources_read
    local.independent_origins = len(
        {
            source.independence_group
            for source in useful
            if source.independence_group
        }
    )
    groups = origin_groups(useful)
    local.content_origins = len(groups)
    local.copy_sources = sum(max(0, len(group) - 1) for group in groups)
    local.text_chars = sum(source.text_chars for source in sources)

    if plan.verification_skipped and useful:
        constraints.append(
            "Дополнительная проверка не выполнялась: бюджет Fetch "
            "распределён по одному источнику на событие."
        )
    if not plan.outcomes and plan.event_candidates:
        constraints.append(
            "Бюджет Fetch исчерпан: источники не загружены."
        )
    if plan.search_failed:
        constraints.append(
            "Целевой поиск завершился ошибкой: доказательства не пополнены."
        )
    if plan.post_cutoff_skipped:
        constraints.append(
            "Часть сведений появилась после окончания информационного окна "
            f"и не включена: {plan.post_cutoff_skipped}."
        )
    if plan.same_domain_skipped:
        constraints.append(
            "Все прочитанные источники — один домен: повторные публикации "
            "того же домена не загружались; независимого подтверждения нет."
        )
    elif plan.copies_skipped:
        constraints.append(
            "Повторно не загружались копии или языковые версии уже "
            "прочитанного материала: это не независимое подтверждение."
        )

    selected_with_outcome = [
        candidate
        for candidate in [*plan.event_candidates, *search_evidence]
        if candidate.normalized_url in plan.outcomes
    ]
    event_constraints = _constraints_for_event(
        config=state.config,
        sources=sources,
        selected=selected_with_outcome,
        outcomes=plan.outcomes,
        useful=useful,
        independent_origins=local.independent_origins,
        content_origins=local.content_origins,
        search_evidence=search_evidence,
        search_skipped_budget=plan.search_skipped_budget,
        missing_publications=plan.missing_publications,
        duplicate_links=plan.duplicate_links,
    )
    constraints.extend(event_constraints)

    status = _status_for_event(useful, local)
    evidence = EventEvidence(
        event=plan.event,
        sources=tuple(sources),
        status=status,
        constraints=tuple(dict.fromkeys(constraints)),
        search_queries=tuple(plan.executed_queries),
        stats=local,
    )

    state.stats.sources_total += local.sources_total
    state.stats.sources_read += local.sources_read
    state.stats.sources_description_only += local.sources_description_only
    state.stats.content_origins += local.content_origins
    state.stats.copy_sources += local.copy_sources
    state.stats.text_chars += local.text_chars
    state.stats.publications_after_cutoff += plan.post_cutoff_skipped
    return evidence


# ----------------------------------------------------------------------
# Сквозной прогон
# ----------------------------------------------------------------------


def _verification_value(plan: "_EventPlan") -> tuple[int, int, float, str]:
    """Приоритет углублённой проверки: устранимость, пробел, значимость.

    Сначала проверяются события с конкретной устранимой неопределённостью
    (шаг проверки или явное ограничение доказательств), затем события без
    прочитанного текста и без первоисточника. Значимость S разрешает
    равенство. Уже подтверждённое событие без заявленной неопределённости
    резерв не расходует.
    """
    attempted = [
        candidate
        for candidate in [*plan.event_candidates, *plan.search_candidates]
        if candidate.normalized_url in plan.outcomes
    ]
    read_ok = sum(
        1
        for candidate in attempted
        if plan.outcomes[candidate.normalized_url].record.ok
    )
    has_primary = any(
        candidate.is_primary
        and plan.outcomes[candidate.normalized_url].record.ok
        for candidate in attempted
    )
    resolvable = bool(plan.event.verification) or bool(
        plan.event.evidence_limits.strip()
    )
    if read_ok == 0:
        need = 2
    elif not has_primary:
        need = 1
    else:
        need = 0
    return (1 if resolvable else 0, need, plan.event.significance, plan.event.event_id)


def _should_verify(plan: "_EventPlan") -> bool:
    """Стоит ли тратить резерв Fetch на дополнительную проверку.

    Резерв не расходуется на событие, у которого уже есть прочитанный
    первоисточник и не заявлено конкретной неопределённости.
    """
    attempted = [
        candidate
        for candidate in [*plan.event_candidates, *plan.search_candidates]
        if candidate.normalized_url in plan.outcomes
    ]
    read_ok = any(
        plan.outcomes[candidate.normalized_url].record.ok
        for candidate in attempted
    )
    has_primary = any(
        candidate.is_primary
        and plan.outcomes[candidate.normalized_url].record.ok
        for candidate in attempted
    )
    resolvable = bool(plan.event.verification) or bool(
        plan.event.evidence_limits.strip()
    )
    return (not read_ok) or (not has_primary) or resolvable


def enrich_events(
    selection: SelectionResult,
    *,
    config: EnrichmentConfig | None = None,
    search_func: SearchFunction | None = None,
    fetch_func: FetchFunction | None = None,
    client: Any = None,
    api_key: str | None = None,
) -> EnrichmentResult:
    """Подготовить доказательную базу отобранных событий.

    События обрабатываются по убыванию значимости S без тематических квот.
    Сбой отдельного источника записывается в его метаданные, а не прерывает
    остальные события.

    Аргументы:
        selection: Результат редакционного отбора.
        config: Бюджеты и пределы; ``None`` — значения по умолчанию.
        search_func: Функция целевого поиска; по умолчанию
            :func:`src.search_client.search`.
        fetch_func: Функция загрузки страницы; по умолчанию
            :func:`src.search_client.fetch_page`.
        client: Готовый ``httpx.Client`` (для тестов).
        api_key: Ключ DeepSeek; ``None`` — из окружения.

    Возвращает:
        :class:`EnrichmentResult` с доказательной базой и статистикой.

    Исключения:
        MissingAPIKeyError: не настроен ключ — ошибка конфигурации, а не
            отдельного источника, поэтому не скрывается.
        ValueError: некорректные бюджеты.
    """
    effective = config or EnrichmentConfig()
    resolved_search = search_func or search
    resolved_fetch = fetch_func or fetch_page

    stats = EnrichmentStats(
        fetch_budget=effective.fetch_budget,
        primary_fetch_budget=effective.primary_fetch_budget,
        verification_fetch_budget=effective.verification_fetch_budget,
        search_budget=effective.effective_search_budget,
        search_budget_total=effective.search_budget_total,
    )
    initial = sorted(
        selection.events,
        key=lambda event: (-event.significance, event.event_id),
    )
    stats.events_total = len(initial)
    # Глобальная смысловая дедупликация перед Fetch: одинаковые события из
    # разных пакетов не должны дважды тратить бюджет загрузки (7.7.3–7.7.4).
    ordered = dedupe_selected_events(initial)
    ordered = sorted(
        ordered,
        key=lambda event: (-event.significance, event.event_id),
    )
    stats.events_deduplicated = max(0, len(initial) - len(ordered))
    if not ordered:
        return EnrichmentResult(stats=stats, config=effective)

    publications_by_event: list[list[Publication]] = []
    for event in ordered:
        publications_by_event.append(
            [
                selection.publications[publication_id]
                for publication_id in event.publication_ids
                if publication_id in selection.publications
            ]
        )
    plans = _plan_searches(
        ordered, publications_by_event, effective.effective_search_budget
    )
    stats.searches_planned = sum(len(plan) for plan in plans)

    state = _RunState(
        config=effective,
        search_func=resolved_search,
        fetch_func=resolved_fetch,
        client=client,
        api_key=api_key,
        cache={},
        fetch_left=min(effective.fetch_budget, effective.primary_fetch_budget),
        search_left=effective.effective_search_budget,
        stats=stats,
    )

    event_plans = [
        _prepare_plan(event, selection, query_plan, state)
        for event, query_plan in zip(ordered, plans)
    ]

    # Первый проход: хотя бы один информативный прочитанный источник для
    # максимально широкого набора событий. Первичный бюджет (25 из 40)
    # расходуется по одному источнику на событие, а не по три на первые
    # события; приоритет — у первоисточника, а не у пересказа СМИ.
    for plan in event_plans:
        _fetch_candidates(
            plan,
            plan.event_candidates,
            state,
            limit=1,
            deliberate=True,
        )

    stats.fetches_primary = stats.fetches_attempted
    # Резерв углублённой проверки: остаток общего бюджета. Он не смешивается
    # с первичным проходом, поэтому первичное покрытие не съедается
    # дополнительными загрузками первых событий.
    state.fetch_left = max(0, effective.fetch_budget - stats.fetches_attempted)

    # Второй проход: сначала события, где резерв может устранить конкретную
    # неопределённость (шаг проверки или явное ограничение), затем события
    # без прочитанного текста и без первоисточника. Значимость S — арбитр
    # при равенстве. Целевой поиск идёт в том же порядке.
    verification_order = sorted(
        event_plans, key=_verification_value, reverse=True
    )
    for plan in verification_order:
        _search_for_plan(plan, state, stats)
        if not _should_verify(plan):
            continue
        candidates = _verification_candidates(plan)
        if not candidates:
            continue
        remaining = max(
            0, effective.fetches_per_event - len(plan.outcomes)
        )
        if remaining <= 0:
            continue
        _fetch_candidates(
            plan,
            candidates,
            state,
            limit=remaining,
            deliberate=False,
        )
    stats.fetches_verification = (
        stats.fetches_attempted - stats.fetches_primary
    )

    items: list[EventEvidence] = []
    for plan in event_plans:
        evidence = _finalize_plan(plan, state)
        items.append(evidence)
        if evidence.status == STATUS_ENRICHED:
            stats.events_enriched += 1
        elif evidence.status == STATUS_PARTIAL:
            stats.events_partial += 1
        else:
            stats.events_insufficient += 1

    return EnrichmentResult(items=items, stats=stats, config=effective)
