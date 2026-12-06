"""Модель публикации NewsDigest.

Публикация — это сохранённая :class:`~src.rss_collector.NewsItem`, к которой
добавлены метаданные её источника из
:class:`~src.news_pipeline.SourceResult`. Модель нужна, чтобы дальше
объединять публикации в события, не теряя происхождение материалов.

Принципы:

* ``NewsItem`` не изменяется и не копируется в новый тип «новости»;
* ``source_id`` берётся **только** из ``SourceResult``, а не из свободного
  текста ``NewsItem.source`` (он ненадёжен);
* публикации разных источников не объединяются и не удаляются, даже если
  у них совпадает ссылка;
* публикации технических дубликатов лент (``duplicate_of``) не создаются:
  у таких источников нет собственных данных;
* ничего не сохраняется на диск — только объекты в памяти.

Идентификатор публикации стабилен: он зависит только от ``source_id`` и
нормализованной ссылки, поэтому повторная обработка тех же данных даёт те
же значения, а одинаковые ссылки из разных источников — разные
идентификаторы.

Пример::

    from src.news_pipeline import collect_news
    from src.publication import build_publications

    result = collect_news("config/sources.yaml")
    for publication in build_publications(result):
        print(publication.publication_id, publication.source_id, publication.title)
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from typing import Any
from urllib.parse import urlsplit

from .news_pipeline import PipelineResult, SourceResult
from .rss_collector import NewsItem, _normalize_link

__all__ = [
    "ORIGIN_RSS",
    "ORIGIN_SEARCH",
    "ALLOWED_ORIGINS",
    "DATE_PRECISION_DAY",
    "DATE_PRECISION_EXACT",
    "DATE_PRECISION_UNKNOWN",
    "Publication",
    "build_publication",
    "build_publications",
    "date_precision",
    "domain_from_url",
    "freshness_key",
    "make_publication_id",
]

#: Время публикации известно до секунды (``2026-12-04T10:00:00Z``).
DATE_PRECISION_EXACT = "exact"

#: Известен только день публикации (``2026-12-04``).
DATE_PRECISION_DAY = "day"

#: Дата отсутствует или не разбирается.
DATE_PRECISION_UNKNOWN = "unknown"

#: Публикация пришла из RSS-ленты.
ORIGIN_RSS = "rss"

#: Публикация найдена активным поиском.
ORIGIN_SEARCH = "search"

#: Допустимые значения поля ``origin``.
ALLOWED_ORIGINS = frozenset({ORIGIN_RSS, ORIGIN_SEARCH})

#: Сколько символов хэша оставлять в идентификаторе публикации.
ID_LENGTH = 16


def make_publication_id(source_id: str, normalized_link: str) -> str:
    """Собрать стабильный идентификатор публикации.

    Зависит только от источника и нормализованной ссылки, поэтому:

    * повторная обработка тех же данных даёт тот же id;
    * одна и та же ссылка из разных источников даёт разные id.

    ``published`` в хэш не входит: если издание поправит дату в ленте,
    идентификатор не «уедет» и связи не потеряются.
    """
    raw = f"{source_id}|{normalized_link}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:ID_LENGTH]


def domain_from_url(url: str) -> str:
    """Домен страницы: хост без ``www.`` и порта, в нижнем регистре.

    Домен — это то, что можно проверить по адресу. Поисковое поле
    ``site_name`` названием издания не считается: оно приходит от поиска и
    может быть доменом, брендом или произвольной строкой.

    Пустая строка означает, что адрес не дал домена.
    """
    host = urlsplit(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def date_precision(value: str | None) -> str:
    """Точность даты публикации по её записи в ISO 8601.

    * ``exact`` — есть время (``2026-12-04T10:00:00Z``);
    * ``day`` — только календарный день (``2026-12-04``);
    * ``unknown`` — даты нет или она не разбирается.

    Точность нужна, чтобы не выдавать день за момент публикации и не
    считать материал с неподтверждённым временем автоматически свежим.
    """
    if not isinstance(value, str) or not value.strip():
        return DATE_PRECISION_UNKNOWN
    text = value.strip()
    if "T" not in text and " " not in text:
        try:
            date.fromisoformat(text)
        except ValueError:
            return DATE_PRECISION_UNKNOWN
        return DATE_PRECISION_DAY
    try:
        datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return DATE_PRECISION_UNKNOWN
    return DATE_PRECISION_EXACT


def freshness_key(value: str | None) -> tuple[int, float]:
    """Ключ свежести публикации: точное время важнее дня, день — отсутствия.

    Записи упорядочиваются по этому ключу по убыванию:

    * ``(2, момент)`` — время публикации известно;
    * ``(1, начало дня)`` — известен только день. Такой материал не
      обгоняет материал с подтверждённым временем того же дня и не
      считается автоматически свежим;
    * ``(0, 0)`` — дата неизвестна.

    День трактуется как начало суток UTC, чтобы порядок не зависел от
    часового пояса машины.
    """
    precision = date_precision(value)
    if precision == DATE_PRECISION_UNKNOWN:
        return (0, 0.0)
    text = (value or "").strip()
    if precision == DATE_PRECISION_DAY:
        moment = datetime.fromisoformat(f"{text}T00:00:00+00:00")
        return (1, moment.timestamp())
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return (0, 0.0)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return (2, moment.timestamp())


@dataclass(slots=True)
class Publication:
    """Публикация с полным сохранением происхождения.

    Атрибуты:
        publication_id: Стабильный идентификатор (источник + нормализованная
            ссылка).
        source_id: Идентификатор источника из ``sources.yaml``. У результатов
            поиска — ``search:<домен>``.
        source_name: Название источника из конфигурации у RSS. У результатов
            поиска это домен из URL, а не поисковое ``site_name``: последнее
            не проверено и сохраняется только в ``source_metadata``.
        feed_url: Адрес ленты, из которой пришла публикация. Связывает
            публикацию с конкретным ``SourceResult`` этого прохода.
        independence_group: Группа общего источника информации.
        dedupe_group: Группа для будущей склейки перепечаток.
        topics: Темы источника из конфигурации.
        tier: Приоритет источника.
        reliability: Качественная оценка надёжности.
        title: Заголовок публикации.
        link: Ссылка в том виде, в каком её отдал сборщик.
        normalized_link: Нормализованная ссылка (без якоря, трекинговых
            параметров, с приведённым регистром домена).
        summary: Краткое описание или ``None``, если его не было.
        published: Дата публикации ISO 8601 или ``None``, если даты не
            было. Время сбора сюда не подставляется. У публикаций из лент
            это момент в UTC (``2026-12-04T10:00:00Z``); у результатов
            активного поиска Search API отдаёт календарную дату, поэтому
            там может стоять только день (``2026-12-04``) — приблизительная
            дата не выдаётся за точное время.
        collected_at: Момент сбора ISO 8601 UTC.
        origin: Происхождение: ``rss`` или ``search``.
        search_topic: Направление активного поиска, которым найдена
            публикация (восемь направлений политики), или ``None``.
        authority: Авторитетность страницы по оценке поиска (0–4) или
            ``None``, если публикация пришла из RSS или оценка неизвестна.
        rerank_score: Релевантность результата поиска (0–3) или ``None``.
        description_source: Откуда взято описание: ``feed`` (лента),
            ``search_summary`` (расширенное описание поиска) или
            ``search_snippet`` (короткая выдержка). Поисковое описание —
            не подтверждённый полный текст статьи.
        source_domain: Домен страницы по адресу (без ``www.``) или ``None``,
            если адрес его не дал. Для поиска это основной признак источника:
            поле ``source_name`` у результатов поиска — не проверенное
            название издания.
        source_metadata: Исходные метаданные поиска (``site_name``,
            ``authority``, ``rerank_score``, запрос, исходная дата) или
            ``None``. Сохраняются как есть и не выдаются за подтверждённые
            сведения об издании.
    """

    publication_id: str
    source_id: str
    source_name: str | None
    feed_url: str
    independence_group: str | None
    dedupe_group: str | None
    topics: list[str]
    tier: int | None
    reliability: str | None
    title: str
    link: str
    normalized_link: str
    summary: str | None
    published: str | None
    collected_at: str
    origin: str = ORIGIN_RSS
    search_topic: str | None = None
    authority: int | None = None
    rerank_score: float | None = None
    description_source: str | None = None
    source_domain: str | None = None
    source_metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Вернуть публикацию обычным словарём (для сериализации)."""
        return asdict(self)


def build_publication(source: SourceResult, item: NewsItem) -> Publication:
    """Построить публикацию из пары «результат источника + новость».

    Аргументы:
        source: Результат сбора ленты с метаданными источника.
        item: Новость из этой ленты.

    Возвращает:
        :class:`Publication` с сохранённым происхождением.

    Примечание:
        Ссылка нормализуется той же функцией, что использует сборщик
        (``rss_collector._normalize_link``), чтобы идентификаторы не
        расходились с дедупликацией внутри ленты.
    """
    normalized_link = _normalize_link(item.link)

    return Publication(
        publication_id=make_publication_id(source.source_id, normalized_link),
        source_id=source.source_id,
        source_name=source.source_name,
        feed_url=source.feed_url,
        independence_group=source.independence_group,
        dedupe_group=source.dedupe_group,
        topics=list(source.topics),
        tier=source.tier,
        reliability=source.reliability,
        title=item.title,
        link=item.link,
        normalized_link=normalized_link,
        summary=item.summary,
        published=item.published,
        collected_at=item.collected_at,
        origin=ORIGIN_RSS,
        description_source="feed",
        source_domain=domain_from_url(normalized_link) or None,
    )


def build_publications(result: PipelineResult) -> list[Publication]:
    """Преобразовать результат сбора в список публикаций.

    Порядок: источники в порядке конфигурации, внутри источника — порядок
    публикаций от сборщика (новые сверху). Технические дубликаты лент
    пропускаются: у них нет собственных публикаций, а их данные уже
    находятся у первого источника с тем же ``feed_url``.

    Аргументы:
        result: Результат :func:`~src.news_pipeline.collect_news`.

    Возвращает:
        Список :class:`Publication`; пустой, если публикаций нет.
    """
    publications: list[Publication] = []

    for source in result.results.values():
        if source.is_technical_duplicate:
            # Защита от двойного учёта: данные такой ленты принадлежат
            # первому источнику с тем же адресом.
            continue
        for item in source.items:
            publications.append(build_publication(source, item))

    return publications
