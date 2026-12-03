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
from typing import Any

from .news_pipeline import PipelineResult, SourceResult
from .rss_collector import NewsItem, _normalize_link

__all__ = [
    "Publication",
    "build_publication",
    "build_publications",
    "make_publication_id",
]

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


@dataclass(slots=True)
class Publication:
    """Публикация с полным сохранением происхождения.

    Атрибуты:
        publication_id: Стабильный идентификатор (источник + нормализованная
            ссылка).
        source_id: Идентификатор источника из ``sources.yaml``.
        source_name: Название источника из конфигурации.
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
        published: Дата публикации ISO 8601 UTC или ``None``, если даты
            в ленте не было. Время сбора сюда не подставляется.
        collected_at: Момент сбора ISO 8601 UTC.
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

    def to_dict(self) -> dict[str, Any]:
        """Вернуть публикацию обычным словарём (для будущей сериализации)."""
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
