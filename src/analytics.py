"""Первый аналитический модуль NewsDigest.

Делает три вещи:

1. отбирает из сохранённых публикаций ограниченный набор кандидатов
   (квоты по темам, приоритет первичных источников, свежесть);
2. отправляет их одним запросом в DeepSeek и просит JSON с событиями
   в формате «факт → контекст → значимость»;
3. проверяет ответ и собирает Markdown-выпуск со ссылками на первоисточники.

Ссылки, даты и названия источников берутся только из публикаций —
модель их не генерирует.

Запуск из корня проекта::

    python -m src.analytics
    python -m src.analytics data/processed/publications_2026-12-03.json --date 2026-12-03
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

from .deepseek_client import ChatResult, DeepSeekError, chat_completion, load_environment
from .editorial import admit_events, choose_lead, filter_noise, load_issue_history
from .publication import Publication
from .storage import StorageError, load_publications
from .topic_classifier import TopicHint, classify_publication

__all__ = [
    "AnalyticsError",
    "DEFAULT_QUOTAS",
    "DigestResult",
    "NoAdmissibleEvents",
    "build_prompt",
    "main",
    "parse_response",
    "render_markdown",
    "run_analytics",
    "select_publications",
]

#: Файл публикаций по умолчанию.
DEFAULT_SOURCE = Path("data/processed/publications_2026-12-03.json")

#: Каталог архива выпусков.
DEFAULT_ARCHIVE_DIR = Path("archive")

#: Сколько публикаций максимум отправлять модели.
DEFAULT_LIMIT = 18

#: Сколько публикаций максимум брать из одного источника.
DEFAULT_MAX_PER_SOURCE = 6

#: Сколько символов summary показывать модели (экономия токенов).
SUMMARY_CHARS_IN_PROMPT = 300

#: Порядок тем при распределении квот и в разделах выпуска.
TOPIC_ORDER = ("oil_gas", "energy", "economy", "auto", "tech")

#: Допустимые темы события из ответа модели.
ALLOWED_TOPICS = frozenset(
    {"oil_gas", "energy", "economy", "auto", "tech", "other"}
)

#: Квоты по темам на один выпуск.
DEFAULT_QUOTAS: dict[str, int] = {
    "oil_gas": 6,
    "energy": 5,
    "economy": 3,
    "auto": 3,
    "tech": 6,
}

#: Человеческие названия разделов.
TOPIC_TITLES = {
    "oil_gas": "Нефть и газ",
    "energy": "Энергетика",
    "economy": "Экономика",
    "auto": "Автомобили",
    "tech": "Технологии",
    "other": "Прочее",
}

_RELIABILITY_RANK = {"high": 0, "medium": 1, "limited": 2}


def _normalize_topic(value: object) -> str:
    """Привести тему события к допустимому значению.

    Тема приходит от модели и относится к содержанию события, а не к
    профилю источника. Неизвестное или некорректное значение становится
    ``other``: угадывать тему по источнику запрещено.
    """
    if not isinstance(value, str):
        return "other"
    topic = value.strip().lower()
    return topic if topic in ALLOWED_TOPICS else "other"


class AnalyticsError(Exception):
    """Ошибка отбора, ответа модели или сборки выпуска."""


class NoAdmissibleEvents(AnalyticsError):
    """После редакционного допуска не осталось событий для выпуска.

    Это не сбой конвейера: пустой выпуск не публикуется намеренно.
    """


@dataclass(slots=True)
class DigestResult:
    """Итог одного запуска аналитики.

    Атрибуты:
        path: Путь к созданному Markdown-выпуску.
        selected: Сколько публикаций отправлено модели.
        events: Сколько событий в выпуске.
        prompt_tokens: Токенов во входе (если сообщил API).
        completion_tokens: Токенов в ответе (если сообщил API).
        total_tokens: Всего токенов (если сообщил API).
    """

    path: str
    selected: int
    events: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    #: Сколько публикаций отброшено как информационный шум.
    noise_dropped: int = 0
    #: Сколько событий модели не прошло редакционный допуск.
    events_dropped: int = 0
    #: Индекс ведущего события в выпуске (``None`` — лидера нет).
    lead_index: int | None = None


# ----------------------------------------------------------------------
# Отбор публикаций
# ----------------------------------------------------------------------


def _timestamp(published: str | None) -> float:
    """Время публикации в секундах; отсутствующая дата — в самый конец."""
    if not published:
        return 0.0
    try:
        return datetime.fromisoformat(published.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def _priority_key(publication: Publication, hint: TopicHint | None = None) -> tuple:
    """Ключ сортировки: первичность, надёжность, уверенность, свежесть, id.

    Если ``hint`` не передан, поведение прежнее: уверенность не учитывается.
    С ``hint`` внутри одного tier и reliability сначала идут уверенные
    публикации, затем ``uncertain`` со score ≥ 2, затем самые слабые
    (``uncertain`` со score 1). ``unknown`` в тематическом отборе не
    участвует, поэтому для полноты ключа получает последний ранг.
    """
    tier = publication.tier if isinstance(publication.tier, int) else 9
    reliability = _RELIABILITY_RANK.get(publication.reliability or "", 9)
    if hint is None:
        # Обратная совместимость: без классификатора ключ прежний.
        return (
            tier,
            reliability,
            -_timestamp(publication.published),
            publication.publication_id,
        )
    if hint.confidence == "confident":
        confidence_rank = 0
    elif hint.confidence == "uncertain":
        confidence_rank = 1 if hint.score >= 2 else 2
    else:
        confidence_rank = 3
    return (
        tier,
        reliability,
        confidence_rank,
        -_timestamp(publication.published),
        publication.publication_id,
    )


def _topic_of(publication: Publication, quotas: dict[str, int]) -> str | None:
    """Тема, за которую «платит» публикация при отборе (прежняя логика).

    Учитываются только темы с ненулевой квотой. Порядок фиксирован, поэтому
    публикация с двумя темами занимает ровно одну квоту и не увеличивает
    число отобранных материалов.

    Используется только когда классификатор не передан явно: в рабочем
    запуске тему определяет :func:`~src.topic_classifier.classify_publication`.
    """
    for topic in TOPIC_ORDER:
        if topic in publication.topics and quotas.get(topic, 0) > 0:
            return topic
    return None


def _hinted_topic(hint: TopicHint, quotas: dict[str, int]) -> str | None:
    """Тема по содержанию публикации.

    ``unknown`` означает, что содержательного сигнала нет: такая публикация
    не занимает тематическую квоту. ``confident`` и ``uncertain`` используют
    тему классификатора; если квота темы исчерпана, публикация пропускается,
    а не переходит в другую тему по источнику.
    """
    if hint.confidence == "unknown":
        return None
    if quotas.get(hint.topic, 0) > 0:
        return hint.topic
    return None


def select_publications(
    publications: Iterable[Publication],
    *,
    quotas: dict[str, int] | None = None,
    limit: int = DEFAULT_LIMIT,
    max_per_source: int = DEFAULT_MAX_PER_SOURCE,
    hints: Mapping[str, TopicHint] | None = None,
) -> list[Publication]:
    """Отобрать публикации для анализа с учётом квот и разнообразия.

    Алгоритм: сортировка по приоритету (tier → reliability → свежесть),
    затем жадный проход. Каждая публикация занимает ровно одну тему —
    первую по порядку :data:`TOPIC_ORDER`, у которой осталась квота.
    Если ни одна подходящая тема не имеет места, публикация пропускается:
    квоты не заполняются второстепенными материалами.

    Аргументы:
        publications: Публикации за день.
        quotas: Квоты по темам; ``None`` — :data:`DEFAULT_QUOTAS`.
        limit: Общий предел отобранных публикаций.
        max_per_source: Не больше этого числа публикаций из одного источника.
        hints: Темы публикаций по содержанию (``publication_id`` → hint).
            Если передан, тема берётся из классификатора, а темы источника
            не учитываются. Без ``hints`` работает прежняя логика по
            ``publication.topics`` — она нужна старым вызовам и тестам.

    Возвращает:
        Список публикаций в порядке приоритета.
    """
    effective_quotas = dict(DEFAULT_QUOTAS if quotas is None else quotas)
    for topic, value in list(effective_quotas.items()):
        effective_quotas[topic] = max(0, int(value))

    remaining = dict(effective_quotas)
    per_source: dict[str, int] = {}
    selected: list[Publication] = []

    if hints is None:
        ordered = sorted(publications, key=_priority_key)
    else:
        ordered = sorted(
            publications,
            key=lambda item: _priority_key(
                item,
                hints.get(item.publication_id) or classify_publication(item),
            ),
        )

    for publication in ordered:
        if len(selected) >= limit:
            break
        if per_source.get(publication.source_id, 0) >= max_per_source:
            continue

        if hints is None:
            topic = _topic_of(publication, remaining)
        else:
            hint = hints.get(publication.publication_id)
            if hint is None:
                hint = classify_publication(publication)
            topic = _hinted_topic(hint, remaining)
        if topic is None:
            continue

        selected.append(publication)
        remaining[topic] -= 1
        per_source[publication.source_id] = per_source.get(publication.source_id, 0) + 1

    return selected


# ----------------------------------------------------------------------
# Промпт
# ----------------------------------------------------------------------

SYSTEM_PROMPT = """Ты — редактор ежедневной аналитической сводки NewsDigest.
Твоя задача — из списка публикаций выделить действительно значимые события
и описать каждое по схеме «факт → контекст → значимость».

Жёсткие правила:
1. Используй только сведения из переданных публикаций. Не придумывай факты,
   цифры, даты, цитаты, названия компаний и обстоятельства.
2. Не придумывай контекст. Если в публикации нет данных для контекста,
   оставь поле context пустой строкой. Шаблонные фразы «Контекст не
   установлен» писать не нужно.
3. Событие включается только при обоснованной значимости. Если определить
   значимость нельзя, не включай событие в ответ вообще.
4. Объединяй несколько публикаций в одно событие только тогда, когда они
   явно описывают одно и то же событие. Совпадение темы или отдельных слов
   основанием не является.
5. Отделяй факты от оценок и прогнозов: оценки и прогнозы помечай словами
   «по оценке», «прогнозируется», «ожидается».
6. Не превращай каждую публикацию в отдельную новость: мелкие, рекламные и
   дублирующие материалы пропускай.
7. Исключай рутину и шум: памятные монеты, рекламу, распродажи, гороскопы
   и единичные пользовательские истории из соцсетей.
8. В каждом событии обязательно перечисли ID всех использованных публикаций.
9. Для каждого события укажи поле topic — одну тему из списка:
   oil_gas — нефть и газ; energy — электроэнергетика, атомная энергетика,
   ВИЭ и энергетическая инфраструктура; economy — экономика, финансы,
   денежно-кредитная политика; auto — автомобили и автомобильные технологии;
   tech — IT, электроника, телекоммуникации, ИИ и прочие технологии;
   other — остальное.
   Классифицируй событие по его содержанию, а не по профилю или тематике
   источника. Например, новость Energy Today о роботах — это tech,
   о реакторах — energy, о газовых субсидиях — energy.
10. Не добивай количество событий: допустимо одно событие. Если значимых
    событий нет, верни пустой список events.
11. Ответ — только JSON, без markdown-обёртки и без пояснений."""


def build_prompt(
    publications: list[Publication], issue_date: str
) -> tuple[str, str]:
    """Собрать системный и пользовательский промпты.

    В промпт попадают только заголовок, источник, дата и первые
    :data:`SUMMARY_CHARS_IN_PROMPT` символов описания — это экономит токены.

    Возвращает:
        Кортеж ``(system, user)``.
    """
    candidates = [
        {
            "id": publication.publication_id,
            "source": publication.source_name,
            "published": publication.published,
            "title": publication.title,
            "summary": (publication.summary or "")[:SUMMARY_CHARS_IN_PROMPT],
        }
        for publication in publications
    ]

    user = (
        f"Дата выпуска: {issue_date}.\n"
        f"Кандидатов: {len(candidates)}.\n\n"
        "Кандидаты (JSON):\n"
        f"{json.dumps(candidates, ensure_ascii=False)}\n\n"
        "Выбери только те события, которые действительно значимы.\n"
        "Не добивай количество: допустимо одно событие, пустой список тоже\n"
        "допустим, если значимых событий нет.\n"
        "Верни объект строго такого вида:\n"
        '{"events": [{"title": "...", "publication_ids": ["..."], '
        '"fact": "...", "context": "...", "significance": "...", '
        '"topic": "oil_gas|energy|economy|auto|tech|other", '
        '"confidence": "high|medium|low"}]}\n'
        "Поля fact, context, significance — по 1–3 предложения на русском.\n"
        "Если контекста нет, оставь context пустой строкой.\n"
        "topic определяй по содержанию события, а не по профилю источника: "
        "новость о роботах — tech, о реакторах или газовых субсидиях — energy, "
        "о добыче нефти — oil_gas."
    )
    return SYSTEM_PROMPT, user


# ----------------------------------------------------------------------
# Разбор ответа
# ----------------------------------------------------------------------

_REQUIRED_EVENT_FIELDS = ("title", "publication_ids", "fact", "context", "significance")


def _strip_code_fence(text: str) -> str:
    """Убрать markdown-обёртку ```json … ```, если модель её добавила."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def parse_response(raw_text: str, known_ids: set[str]) -> list[dict[str, Any]]:
    """Разобрать и проверить JSON-ответ модели.

    Аргументы:
        raw_text: Текст ответа.
        known_ids: ID публикаций, которые были отправлены модели.

    Возвращает:
        Список событий с проверенными полями.

    Исключения:
        AnalyticsError: не JSON, нет событий, пропущены поля, неизвестный
            publication_id или повторное использование публикации.
    """
    text = _strip_code_fence(raw_text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AnalyticsError(
            f"Модель вернула не JSON: {exc.msg} (строка {exc.lineno})"
        ) from None

    if not isinstance(data, dict):
        raise AnalyticsError("Ответ модели должен быть объектом с полем 'events'")

    events = data.get("events")
    if not isinstance(events, list):
        raise AnalyticsError("В ответе модели поле 'events' должно быть списком")
    if not events:
        # Пустой список — допустимый ответ: значимых событий не нашлось.
        return []

    used_ids: set[str] = set()
    checked: list[dict[str, Any]] = []

    for index, event in enumerate(events):
        if not isinstance(event, dict):
            raise AnalyticsError(f"events[{index}]: ожидался объект")
        for field in _REQUIRED_EVENT_FIELDS:
            if field not in event:
                raise AnalyticsError(f"events[{index}]: отсутствует поле {field!r}")

        # Контекст может быть пустым: краткая новость выходит без него.
        if not isinstance(event.get("context", ""), str):
            raise AnalyticsError(
                f"events[{index}], поле 'context': ожидалась строка"
            )

        for field in ("title", "fact", "significance"):
            if not isinstance(event[field], str) or not event[field].strip():
                raise AnalyticsError(
                    f"events[{index}], поле {field!r}: ожидалась непустая строка"
                )

        publication_ids = event["publication_ids"]
        if (
            not isinstance(publication_ids, list)
            or not publication_ids
            or any(not isinstance(item, str) for item in publication_ids)
        ):
            raise AnalyticsError(
                f"events[{index}], поле 'publication_ids': ожидался непустой "
                "список строк"
            )

        unknown = [item for item in publication_ids if item not in known_ids]
        if unknown:
            raise AnalyticsError(
                f"events[{index}]: неизвестные publication_id {unknown}"
            )

        repeated = [item for item in publication_ids if item in used_ids]
        if repeated:
            raise AnalyticsError(
                f"events[{index}]: публикации уже использованы в других событиях: "
                f"{repeated}"
            )
        if len(set(publication_ids)) != len(publication_ids):
            raise AnalyticsError(
                f"events[{index}], поле 'publication_ids': повторяющиеся ID"
            )

        used_ids.update(publication_ids)
        checked_event = dict(event)
        checked_event["topic"] = _normalize_topic(event.get("topic"))
        checked.append(checked_event)

    return checked


# ----------------------------------------------------------------------
# Markdown
# ----------------------------------------------------------------------


def _format_datetime(value: str | None) -> str:
    """Человеческая дата публикации или пометка об отсутствии."""
    if not value:
        return "дата не указана"
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    return moment.strftime("%d.%m.%Y %H:%M UTC")


#: Символы, которые нельзя пропускать из текста модели в разметку.
_ESCAPE_TABLE = str.maketrans(
    {
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        # Скобки ломают синтаксис Markdown-ссылок: без этого модель могла бы
        # вставить [текст](javascript:...), и он стал бы ссылкой.
        "[": "&#91;",
        "]": "&#93;",
        # Jekyll прогоняет содержимое страницы через Liquid до Markdown,
        # поэтому {{ ... }} и {% ... %} из ответа модели исполнять нельзя.
        "{": "&#123;",
        "}": "&#125;",
    }
)

#: Символы, недопустимые в ссылке на источник.
_FORBIDDEN_URL_CHARS = frozenset('<>"\'{}')


def _escape_html(text: str) -> str:
    """Экранировать разметку в тексте, пришедшем от модели.

    Выпуск публикуется через Jekyll как HTML, а Markdown пропускает «сырые»
    теги, ссылки и Liquid-вставки без изменений. Поэтому текст модели не
    должен попадать в разметку как есть.
    """
    return text.strip().translate(_ESCAPE_TABLE)


def _safe_link(url: str) -> str | None:
    """Вернуть ссылку только с разрешённой схемой и допустимыми символами.

    Разрешены только ``http`` и ``https`` (регистр схемы не важен).
    Отклоняются пробелы, управляющие символы, ``<>``, кавычки, фигурные
    скобки и несбалансированные круглые скобки: такая ссылка сломает
    Markdown-разметку или Liquid-шаблон. URL не кодируется — если адрес
    выглядит подозрительно, ссылка не создаётся вовсе.
    """
    candidate = url.strip()
    if not candidate.lower().startswith(("http://", "https://")):
        return None
    for char in candidate:
        if char.isspace() or ord(char) < 32 or ord(char) == 127:
            return None
    if _FORBIDDEN_URL_CHARS.intersection(candidate):
        return None
    if candidate.count("(") != candidate.count(")"):
        return None
    return candidate


#: Имя Jekyll-шаблона для страниц выпусков.
DIGEST_LAYOUT = "digest"

#: Максимальная длина анонса во front matter (в символах).
FRONT_MATTER_SUMMARY_LIMIT = 180


#: Признак конца предложения для анонсов.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+")


def _safe_truncate_end(text: str) -> str:
    """Аккуратно завершить фрагмент: без оборванной сущности и знака."""
    cut = text.rstrip()
    amp = cut.rfind("&")
    if amp != -1 and ";" not in cut[amp:]:
        cut = cut[:amp]
    return cut.rstrip(" \t\n,;:.—-")


def _truncate_summary(
    text: str | None, limit: int = FRONT_MATTER_SUMMARY_LIMIT
) -> str:
    """Сократить анонс до законченного фрагмента.

    Анонс не должен обрываться на полуслове или посреди предложения,
    поэтому порядок такой:

    1. текст короче лимита возвращается как есть;
    2. иначе берётся первое предложение, если оно помещается;
    3. иначе — столько первых предложений, сколько помещается целиком;
    4. если и одно предложение длиннее лимита, текст режется по границе
       придаточной части и завершается многоточием.

    HTML-сущности не разрываются: усечённый текст остаётся безопасным
    для Jekyll.
    """
    cleaned = (text or "").strip()
    if len(cleaned) <= limit:
        return cleaned

    sentences = [item.strip() for item in _SENTENCE_SPLIT.split(cleaned) if item.strip()]
    if not sentences:
        return cleaned[:limit]

    if len(sentences[0]) <= limit:
        return sentences[0]

    accumulated = ""
    for sentence in sentences:
        candidate = f"{accumulated} {sentence}".strip()
        if len(candidate) > limit:
            break
        accumulated = candidate
    if accumulated:
        return accumulated

    # Даже первое предложение длиннее лимита: режем по границе части
    # предложения, чтобы не оставить обрыв.
    budget = max(1, limit - 1)
    head = cleaned[:budget]
    for separator in (", ", "; ", ": ", " — "):
        cut = head.rfind(separator)
        if cut >= budget // 2:
            head = head[:cut]
            break
    else:
        space = head.rfind(" ")
        if space > 0:
            head = head[:space]
    return _safe_truncate_end(head) + "…"


def _event_to_lead(event: dict[str, Any]) -> dict[str, str]:
    """Главное событие для front matter.

    Неполные события не должны ронять сборку: отсутствующие поля
    превращаются в пустые строки. Обязательная валидация остаётся
    в :func:`parse_response`.
    """
    return {
        "title": event.get("title", "") or "",
        "topic": _event_topic(event),
        "summary": _truncate_summary(event.get("fact")),
        "context": event.get("context", "") or "",
        "significance": event.get("significance", "") or "",
    }


def _event_to_highlight(event: dict[str, Any]) -> dict[str, str]:
    """Короткое событие для блока highlights."""
    return {
        "title": event.get("title", "") or "",
        "topic": _event_topic(event),
        "summary": _truncate_summary(event.get("fact")),
    }


def build_front_matter(
    issue_date: str,
    events: list[dict[str, Any]] | None = None,
    *,
    lead_index: int | None = 0,
) -> str:
    """Собрать YAML front matter для Jekyll.

    Без front matter Jekyll не обрабатывает Markdown и отдаёт его как
    обычный текстовый файл. Блок добавляет шаблон, дату, главное событие,
    короткие события и тематические группы.

    Аргументы:
        issue_date: Дата выпуска ``YYYY-MM-DD``.
        events: Проверенные события из ответа модели. ``None`` и пустой
            список дают ``lead: null``, пустые ``highlights`` и ``topics``.
        lead_index: Индекс события, назначенного ведущим. ``None`` —
            ведущее событие не назначается (выпуск выходит без лидера).
            По умолчанию ведущим становится первое допущенное событие.

    Возвращает:
        Блок front matter, завершённый пустой строкой перед текстом выпуска.
    """
    events = list(events or [])

    lead: dict[str, str] | None = None
    if events and lead_index is not None and 0 <= lead_index < len(events):
        lead = _event_to_lead(events[lead_index])
        rest = [event for index, event in enumerate(events) if index != lead_index]
    else:
        rest = events[:]
    highlights = [_event_to_highlight(event) for event in rest[:3]]

    topics: list[dict[str, Any]] = []
    for topic in TOPIC_ORDER:
        group = [event for event in events if _event_topic(event) == topic]
        if not group:
            continue
        topics.append(
            {
                "id": topic,
                "name": TOPIC_TITLES[topic],
                "count": len(group),
                "title": group[0].get("title", "") or "",
                "summary": _truncate_summary(group[0].get("fact")),
            }
        )

    data = {
        "layout": DIGEST_LAYOUT,
        "title": f"NewsDigest — {issue_date}",
        "date": issue_date,
        "lead": lead,
        "highlights": highlights,
        "topics": topics,
    }
    body = yaml.safe_dump(
        data,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
        width=1000,
    )
    return f"---\n{body}---\n\n"


def _event_topic(event: dict[str, Any]) -> str:
    """Тема события из ответа модели.

    Тематика источника здесь намеренно не используется: она описывает
    издание, а не конкретную новость. Неизвестное значение уже сведено
    к ``other`` на этапе проверки ответа.
    """
    return _normalize_topic(event.get("topic"))


def render_markdown(
    events: list[dict[str, Any]],
    publications: list[Publication],
    issue_date: str,
) -> str:
    """Собрать Markdown-выпуск.

    Ссылки, названия источников и даты берутся из исходных публикаций.
    Пустые разделы не выводятся.

    Аргументы:
        events: Проверенные события из ответа модели.
        publications: Публикации, отправленные модели.
        issue_date: Дата выпуска ``YYYY-MM-DD``.

    Возвращает:
        Готовый текст выпуска.
    """
    by_id = {publication.publication_id: publication for publication in publications}

    used_publications = [
        by_id[publication_id]
        for event in events
        for publication_id in event["publication_ids"]
    ]
    dates = [item.published for item in used_publications if item.published]
    sources = {
        item.source_name or item.source_id for item in used_publications
    }

    lines: list[str] = [f"# NewsDigest — {issue_date}", ""]

    if dates:
        lines.append(
            f"Окно публикаций: {_format_datetime(min(dates))} — "
            f"{_format_datetime(max(dates))}"
        )
    lines.append(
        f"Источников: {len(sources)} · Публикаций: {len(used_publications)} · "
        f"Событий: {len(events)}"
    )
    lines.append("")

    highlights = [_escape_html(event["title"]) for event in events[:5]]
    if highlights:
        lines.append("## Главное за сутки")
        lines.extend(f"{index}. {title}" for index, title in enumerate(highlights, 1))
        lines.append("")

    by_topic: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        by_topic.setdefault(_event_topic(event), []).append(event)

    ordered_topics = [topic for topic in TOPIC_ORDER if topic in by_topic]
    if "other" in by_topic:
        ordered_topics.append("other")

    for topic in ordered_topics:
        lines.append(f"## {TOPIC_TITLES[topic]}")
        lines.append("")
        for event in by_topic[topic]:
            lines.append(f"### {_escape_html(event['title'])}")
            lines.append("")
            lines.append(f"**Факт.** {_escape_html(event['fact'])}")
            lines.append("")
            context = event.get("context")
            if isinstance(context, str) and context.strip():
                # Пустой контекст не выводится: краткая новость остаётся
                # без шаблонного блока.
                lines.append(f"**Контекст.** {_escape_html(context)}")
                lines.append("")
            lines.append(f"**Значимость.** {_escape_html(event['significance'])}")
            lines.append("")

            confidence = event.get("confidence")
            if isinstance(confidence, str) and confidence.strip():
                lines.append(f"_Уверенность: {_escape_html(confidence)}_")
                lines.append("")

            lines.append("Источники:")
            for publication_id in event["publication_ids"]:
                publication = by_id[publication_id]
                name = _escape_html(publication.source_name or publication.source_id)
                link = _safe_link(publication.link)
                published = _format_datetime(publication.published)
                if link:
                    lines.append(f"- [{name}]({link}) — {published}")
                else:
                    # Ссылка с недопустимой схемой остаётся обычным текстом.
                    lines.append(f"- {name} — {published}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ----------------------------------------------------------------------
# Сквозной запуск
# ----------------------------------------------------------------------


def run_analytics(
    publications: list[Publication],
    issue_date: str,
    *,
    output_dir: str | Path = DEFAULT_ARCHIVE_DIR,
    quotas: dict[str, int] | None = None,
    limit: int = DEFAULT_LIMIT,
    model: str | None = None,
    api_key: str | None = None,
    client: Any = None,
    use_history: bool = True,
) -> DigestResult:
    """Отобрать публикации, получить анализ и сохранить выпуск.

    Аргументы:
        publications: Публикации за день.
        issue_date: Дата выпуска ``YYYY-MM-DD``.
        output_dir: Каталог архива.
        quotas: Квоты по темам.
        limit: Предел отобранных публикаций.
        model: Модель для запроса.
        api_key: Ключ (по умолчанию из окружения).
        client: Готовый HTTP-клиент (для тестов).
        use_history: Проверять повторы по предыдущим выпускам из
            ``output_dir``. Отключается в тестах с временным каталогом.

    Возвращает:
        :class:`DigestResult` с путём к файлу и статистикой.

    Исключения:
        NoAdmissibleEvents: пригодных событий нет, выпуск не публикуется.
        AnalyticsError: нечего анализировать или ответ модели некорректен.
        DeepSeekError: сетевая ошибка или ошибка API.
    """
    try:
        date.fromisoformat(issue_date)
    except ValueError as exc:
        raise AnalyticsError(f"Некорректная дата выпуска {issue_date!r}: {exc}") from exc

    history = load_issue_history(output_dir, issue_date) if use_history else None

    # Шум отбрасывается до отбора: он не должен занимать места в квотах
    # и не должен попадать в промпт.
    publications, noise_dropped = filter_noise(publications)

    hints = {
        item.publication_id: classify_publication(item) for item in publications
    }
    selected = select_publications(
        publications, quotas=quotas, limit=limit, hints=hints
    )
    if not selected:
        if not publications:
            raise NoAdmissibleEvents(
                "Нет пригодных публикаций: все материалы отфильтрованы "
                "как информационный шум"
            )

        unknown = sum(
            1
            for item in publications
            if hints[item.publication_id].confidence == "unknown"
        )
        if unknown == len(publications):
            raise AnalyticsError(
                "Классификатор не определил тему ни у одной публикации "
                f"({unknown} из {len(publications)} — unknown); "
                "отбор по темам источника не выполняется"
            )
        raise AnalyticsError(
            "После отбора не осталось публикаций: "
            f"из {len(publications)} кандидатов ни один не попал в квоты"
        )

    system, user = build_prompt(selected, issue_date)

    result: ChatResult = chat_completion(
        user,
        system=system,
        model=model,
        api_key=api_key,
        max_tokens=4000,
        temperature=0.2,
        thinking=False,
        client=client,
    )

    known_ids = {publication.publication_id for publication in selected}
    by_id = {publication.publication_id: publication for publication in selected}
    events = parse_response(result.text, known_ids)

    # Редакционный допуск: шум, значимость, повторы предыдущих выпусков.
    events, dropped = admit_events(events, by_id, history)
    if not events:
        reasons = sorted({reason for _, reason in dropped}) or [
            "модель не предложила значимых событий"
        ]
        raise NoAdmissibleEvents(
            "Нет пригодных событий: " + "; ".join(reasons)
        )

    lead_index = choose_lead(events)
    if lead_index is not None and lead_index != 0:
        # Ведущее событие ставится первым: шапка сайта и список «Главное
        # за сутки» должны совпадать. Если пригодного ведущего нет, порядок
        # модели не меняется.
        events.insert(0, events.pop(lead_index))
        lead_index = 0
    markdown = render_markdown(events, selected, issue_date)
    # Front matter нужен Jekyll: без него Markdown не станет страницей сайта.
    document = build_front_matter(issue_date, events, lead_index=lead_index) + markdown

    target = Path(output_dir) / issue_date / "digest.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(document, encoding="utf-8")

    return DigestResult(
        path=str(target),
        selected=len(selected),
        events=len(events),
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        total_tokens=result.total_tokens,
        noise_dropped=sum(noise_dropped.values()),
        events_dropped=len(dropped),
        lead_index=lead_index,
    )


def _default_issue_date(publications: list[Publication]) -> str:
    """Дата выпуска по самой свежей публикации (или сегодняшняя)."""
    dated = [item.published for item in publications if item.published]
    if dated:
        try:
            return max(dated)[:10]
        except (TypeError, ValueError):
            pass
    return datetime.now(timezone.utc).date().isoformat()


def main(argv: list[str] | None = None) -> int:
    """Точка входа: сформировать выпуск из файла публикаций."""
    parser = argparse.ArgumentParser(
        description="Сформировать аналитический выпуск NewsDigest"
    )
    parser.add_argument(
        "source",
        nargs="?",
        default=str(DEFAULT_SOURCE),
        help="Файл публикаций (по умолчанию %(default)s)",
    )
    parser.add_argument(
        "--date", dest="issue_date", default=None, help="Дата выпуска YYYY-MM-DD"
    )
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    args = parser.parse_args(argv)

    load_environment()

    try:
        publications = load_publications(args.source)
    except StorageError as exc:
        print(f"Ошибка чтения публикаций: {exc}", file=sys.stderr)
        return 1

    issue_date = args.issue_date or _default_issue_date(publications)

    try:
        result = run_analytics(
            publications, issue_date, limit=args.limit
        )
    except NoAdmissibleEvents as exc:
        # Пустой выпуск не публикуется: это штатное завершение, а не сбой.
        print(f"Выпуск не сформирован: {exc}", file=sys.stderr)
        return 0
    except (AnalyticsError, DeepSeekError) as exc:
        print(f"Не удалось сформировать выпуск: {exc}", file=sys.stderr)
        return 1

    print(f"Выпуск сохранён: {result.path}")
    print(f"Отобрано публикаций: {result.selected}")
    print(f"Шум отфильтрован: {result.noise_dropped}")
    print(f"Событий: {result.events} (отклонено при допуске: {result.events_dropped})")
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

    raise SystemExit(main())
