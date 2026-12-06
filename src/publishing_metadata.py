"""Публичные издательские метаданные выпуска (пакеты 4.2–4.3).

Модуль описывает *готовый* выпуск так, чтобы Jekyll мог собрать издательский
интерфейс без разбора Markdown: главную страницу, карточку события с двумя
уровнями чтения и перечень источников.

Модуль не решает, что публиковать. Состав выпуска, редакционный допуск,
S/C/R, формат материала, промпты, модель и бюджеты приходят готовыми из
:mod:`src.analytical_edition`; здесь эти данные только раскладываются по
полям front matter. Ни одного нового утверждения модуль не создаёт:
значения берутся из уже допущенных материалов и реестра доказательств.

Правила отбора источника:

* приоритет получает источник, чей текст действительно прочитан: полнота
  релевантного материала важнее формального статуса издания;
* при равной полноте сравниваются доступность, tier и авторитетность;
* ограничения доступа (прочитан текст, доступно только описание, текст не
  получен) сохраняются в метаданных, а не скрываются;
* ссылка без схемы ``http``/``https`` не становится ссылкой.

Модуль не обращается к сети, модели и файлам и не зависит от Liquid.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, Sequence

from . import visuals as data_visuals
from .analytics import _event_topic, _format_datetime, _safe_link
from .themes import TOPIC_CODES, TOPIC_LABELS

__all__ = [
    "ACCESS_DESCRIPTION",
    "ACCESS_FULL_TEXT",
    "ACCESS_LABELS",
    "ACCESS_UNAVAILABLE",
    "BRIEF_SUMMARY_LIMIT",
    "PUBLISHING_SCHEMA",
    "ROLE_ADDITIONAL",
    "ROLE_LEAD",
    "ROLE_MAIN",
    "ROLE_PRIMARY",
    "brief_summary",
    "build_issue_metadata",
    "illustration_metadata",
    "material_metadata",
    "secondary_topics_from_evidence",
    "source_metadata",
]

#: Версия структуры front matter. Нужна, чтобы шаблон мог отличить новую
#: разметку от старых Markdown-выпусков, где есть только lead/highlights.
#: Версия 2 добавила визуализации, иллюстрации направлений и краткий анонс.
#: Версия 3 добавила полный набор тематических меток события (``topics``):
#: основное направление и дополнительные связи из редакционного отбора.
PUBLISHING_SCHEMA = 3

#: Целевая длина краткого анонса главной страницы. Сокращение идёт только по
#: границам предложений и только когда оговорки не теряются.
BRIEF_SUMMARY_LIMIT = 240

#: Жёсткий предел: даже безопасное сокращение не должно быть длиннее.
BRIEF_SUMMARY_HARD_LIMIT = 340

#: Роли материала в выпуске (10.1.2, 10.1.3).
ROLE_LEAD = "lead"
ROLE_MAIN = "main"
ROLE_ADDITIONAL = "additional"

#: Основная ссылка карточки — самый полный и достоверный прочитанный источник.
ROLE_PRIMARY = "primary"

#: Текст страницы прочитан полностью.
ACCESS_FULL_TEXT = "full_text"

#: Доступно только описание из ленты или поиска — это не полный текст.
ACCESS_DESCRIPTION = "description_only"

#: Текст не получен: страница недоступна или загрузка не удалась.
ACCESS_UNAVAILABLE = "unavailable"

#: Человеческие подписи доступности для карточки источника.
ACCESS_LABELS: dict[str, str] = {
    ACCESS_FULL_TEXT: "полный текст прочитан",
    ACCESS_DESCRIPTION: "доступно только описание",
    ACCESS_UNAVAILABLE: "текст не получен",
}


def _attr(obj: Any, name: str, default: Any = None) -> Any:
    """Поле объекта или ключ словаря.

    Модуль принимает и dataclass-объекты конвейера, и их сериализованное
    представление: карточку собирает один и тот же код и в производстве, и
    в локальном предпросмотре эксперимента.
    """
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _text(value: Any) -> str:
    """Непустая строка без пробелов по краям."""
    return value.strip() if isinstance(value, str) else ""


def _texts(values: Iterable[Any]) -> list[str]:
    """Список непустых строк в исходном порядке, без повторов подряд."""
    result: list[str] = []
    for value in values or ():
        text = _text(value)
        if text and (not result or result[-1] != text):
            result.append(text)
    return result


def _normalized(value: Any) -> str:
    """Текст без лишних пробелов в нижнем регистре — для сравнения повторов."""
    return " ".join(_text(value).split()).lower()


def _repeats(text: Any, container: Any) -> bool:
    """Содержится ли текст в другом тексте (без учёта регистра и переносов)."""
    needle = _normalized(text)
    return bool(needle) and needle in _normalized(container)


def _secondary_codes(values: Any) -> tuple[str, ...]:
    """Допустимые дополнительные направления из ответа отбора.

    Редакционный отбор уже проверяет коды и ограничивает их число, поэтому
    издательский слой не придумывает направления: он только отбрасывает
    пустые, неизвестные и ``other``. Порядок сохраняется, повторы убираются.
    """
    if isinstance(values, str):
        values = (values,)
    result: list[str] = []
    for value in values or ():
        code = _normalized(value)
        if code in TOPIC_CODES and code not in result:
            result.append(code)
    return tuple(result)


def _material_topics(
    material: Any,
    secondary: Any = None,
) -> tuple[str, ...]:
    """Все тематические метки материала: основная и дополнительные.

    Основное направление остаётся первым: оно определяет карточку, доли
    выпуска и иллюстрацию. Дополнительные метки нужны только навигации и
    фильтру, поэтому не меняют основной код и не создают второй материал.
    """
    primary = _event_topic({"topic": _attr(material, "primary_topic")})
    if secondary is None:
        secondary = _attr(material, "secondary_topics")
    if secondary is None:
        secondary = _attr(material, "additional_topics")
    extras = [
        code
        for code in _secondary_codes(secondary)
        if code != primary
    ]
    return (primary, *extras)


def secondary_topics_from_evidence(source: Any) -> dict[str, tuple[str, ...]]:
    """Дополнительные тематические метки событий из доказательной базы.

    Функция читает уже готовый результат отбора/обогащения и ничего не
    пересчитывает. Принимает :class:`~src.enrichment.EnrichmentResult`,
    результат отбора, последовательность ``EventEvidence`` или сохранённый
    словарь эксперимента. Реестр источников (``source_id`` → источник)
    дополнительных меток не содержит и даёт пустой результат.
    """
    result: dict[str, tuple[str, ...]] = {}
    if source is None:
        return result

    if isinstance(source, Mapping):
        events = source.get("events")
        if not isinstance(events, (list, tuple)):
            return result
        for item in events:
            event = item.get("event") if isinstance(item, Mapping) else item
            if not isinstance(event, Mapping):
                event = _attr(event, "event", event)
            event_id = _text(_attr(event, "event_id"))
            if not event_id:
                continue
            topics = _attr(event, "secondary_topics") or ()
            result[event_id] = _secondary_codes(topics)
        return result

    items: Iterable[Any]
    if isinstance(source, (list, tuple)):
        items = source
    elif hasattr(source, "items"):
        items = getattr(source, "items") or ()
    elif hasattr(source, "events"):
        items = getattr(source, "events") or ()
    else:
        return result

    for item in items:
        event = getattr(item, "event", item)
        event_id = _text(getattr(event, "event_id", ""))
        if not event_id:
            continue
        topics = getattr(event, "secondary_topics", ()) or ()
        result[event_id] = _secondary_codes(topics)
    return result


#: Подпись тематической иллюстрации. Изображение не выдаётся за фотографию
#: конкретного события, поэтому подпись видима всегда, а не только в alt.
ILLUSTRATION_CAPTION = (
    "Тематическая иллюстрация направления. Не фотография события."
)

#: Каталог локальных иллюстраций: по одной на направление мониторинга.
ILLUSTRATION_BASE = "/assets/img/directions"

#: Слова-оговорки. Если предложение содержит такое слово, его нельзя потерять
#: в сокращённом анонсе: модальность и оговорки важнее компактности.
_CAVEAT_MARKERS: tuple[str, ...] = (
    "по данным",
    "по оценке",
    "по прогнозу",
    "прогноз",
    "ожида",
    "предполож",
    "оценк",
    "целев",
    "планиру",
    "намерен",
    "не ",
    "нет ",
    "без ",
    "кроме",
    "однако",
    "если",
    "при условии",
    "по сообщению",
    "по словам",
    "утвержда",
    "заявлен",
    "потенциальн",
    "риск",
    "частично",
    "требует",
    "спорн",
    "неизвестн",
    "неопредел",
)

#: Сокращения, после которых точка не завершает предложение.
_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "г",
        "гг",
        "млн",
        "млрд",
        "трлн",
        "тыс",
        "руб",
        "долл",
        "дол",
        "п",
        "пп",
        "др",
        "т",
        "д",
        "см",
        "рис",
        "проч",
        "напр",
    }
)

#: Технические префиксы оценок: «C-3:» и «R-2:» уже напечатаны рядом, их
#: повтор в основании оценки — шум, а не информация.
_ASSESSMENT_PREFIX = re.compile(r"^\s*[cCrR]\s*-\s*\d\s*[:.\-—]\s*")


def _sentences(text: str) -> list[str]:
    """Разбить текст на предложения, не разрывая сокращения."""
    parts = re.split(r"(?<=[.!?…])\s+", text)
    merged: list[str] = []
    for part in parts:
        chunk = part.strip()
        if not chunk:
            continue
        if merged:
            tail = merged[-1].rstrip(".!?…").split()
            last_word = tail[-1].lower() if tail else ""
            if last_word in _ABBREVIATIONS:
                merged[-1] = f"{merged[-1]} {chunk}"
                continue
        merged.append(chunk)
    return merged


def brief_summary(summary: Any) -> str:
    """Краткий анонс главной страницы — только безопасное сокращение.

    Правила:

    * предложение никогда не обрывается: сокращается целыми предложениями;
    * предложения с оговорками, отрицанием, прогнозом или оценкой не
      отбрасываются — иначе модальность была бы потеряна;
    * если безопасно сократить нельзя, возвращается пустая строка, и шаблон
      показывает исходный анонс целиком.

    Пустая строка здесь означает «сокращения нет», а не «текста нет»:
    интерфейс не должен показывать пустой краткий уровень.
    """
    text = " ".join(_text(summary).split())
    if not text or len(text) <= BRIEF_SUMMARY_LIMIT:
        return ""
    sentences = _sentences(text)
    if len(sentences) < 2:
        # Одно длинное предложение не режется: обрыв предложения запрещён.
        return ""

    kept: list[str] = []
    length = 0
    for sentence in sentences:
        candidate = length + len(sentence) + (1 if kept else 0)
        if kept and candidate > BRIEF_SUMMARY_LIMIT:
            break
        kept.append(sentence)
        length = candidate
    if not kept or len(kept) >= len(sentences):
        return ""

    dropped = " ".join(sentences[len(kept):]).lower()
    if any(marker in dropped for marker in _CAVEAT_MARKERS):
        return ""

    shortened = " ".join(kept)
    if len(shortened) > BRIEF_SUMMARY_HARD_LIMIT:
        return ""
    return shortened


def _sources_label(count: int) -> str:
    """Подпись числа дополнительных источников: «ещё 2 источника»."""
    if count <= 0:
        return ""
    last_two = count % 100
    last = count % 10
    if last == 1 and last_two != 11:
        word = "источник"
    elif 2 <= last <= 4 and not 12 <= last_two <= 14:
        word = "источника"
    else:
        word = "источников"
    return f"ещё {count} {word}"


def illustration_metadata(topic: Any) -> dict[str, str] | None:
    """Тематическая иллюстрация направления или ``None`` для «прочего».

    Иллюстрация локальная и тематическая: она не описывает конкретное
    событие, поэтому получает подпись, а не выдаётся за фотографию.
    """
    code = _text(topic)
    if code not in TOPIC_CODES:
        return None
    label = TOPIC_LABELS.get(code, code)
    return {
        "topic": code,
        "src": f"{ILLUSTRATION_BASE}/{code}.svg",
        "alt": f"Тематическая иллюстрация направления «{label}»",
        "caption": ILLUSTRATION_CAPTION,
    }


def _without_assessment_prefix(text: str) -> str:
    """Убрать повтор технической метки оценки из основания."""
    return _ASSESSMENT_PREFIX.sub("", _text(text)).strip()



def _access_kind(source: Any) -> str:
    """Доступность источника по фактическим полям доказательной базы."""
    if bool(_attr(source, "is_full_text")):
        return ACCESS_FULL_TEXT
    if _text(_attr(source, "fetch_status")) == "failed":
        return ACCESS_UNAVAILABLE
    return ACCESS_DESCRIPTION


def _primary_rank(source: Any) -> tuple[int, int, int, int, int]:
    """Ключ приоритета источника для основной ссылки карточки.

    Полный прочитанный текст важнее всего: карточка должна вести на
    материал, содержание которого действительно проверено. Дальше идут
    доступность, известность tier (меньше — важнее), сам tier и
    авторитетность поиска. Неизвестный tier не обгоняет известный.
    """
    tier = _attr(source, "tier")
    known_tier = 1 if isinstance(tier, int) else 0
    authority = _attr(source, "authority")
    return (
        1 if _access_kind(source) == ACCESS_FULL_TEXT else 0,
        1 if _text(_attr(source, "fetch_status")) == "ok" else 0,
        known_tier,
        -tier if isinstance(tier, int) else 0,
        authority if isinstance(authority, int) else 0,
    )


def source_metadata(
    source: Any,
    source_id: str,
    *,
    role: str = ROLE_ADDITIONAL,
    outlet: str = "",
) -> dict[str, Any]:
    """Компактное описание одного источника для front matter.

    Название издания берётся из метаданных, если конвейер его знает
    (реестр RSS-лент передаёт ``outlet``), иначе показывается домен страницы.
    ``title`` страницы — заголовок материала, а не название издания, и в
    качестве издания не используется: он сохраняется отдельным полем.
    """
    access = _access_kind(source)
    domain = _text(_attr(source, "domain"))
    known_outlet = (
        _text(outlet)
        or _text(_attr(source, "outlet"))
        or _text(_attr(source, "publisher"))
    )
    entry: dict[str, Any] = {
        "name": known_outlet or domain or _text(_attr(source, "title")) or source_id,
        "access": access,
        "access_label": ACCESS_LABELS[access],
        "role": role,
    }
    if known_outlet:
        # Название издания и домен показываются вместе: читатель видит, кому
        # принадлежит страница, и может проверить адрес.
        entry["outlet"] = known_outlet
        if domain:
            entry["domain"] = domain
    elif domain:
        entry["domain"] = domain

    link = _safe_link(_text(_attr(source, "url")))
    if link:
        entry["url"] = link

    date = _text(_attr(source, "date"))
    if date:
        entry["date"] = date

    title = _text(_attr(source, "title"))
    if title:
        entry["title"] = title

    if bool(_attr(source, "truncated")):
        # Текст был сокращён пределом загрузки: честно, а не «полный текст».
        entry["truncated"] = True

    return entry


def _ordered_sources(
    material: Any,
    registry: Mapping[str, Any],
    outlets: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Основной источник и дополнительные: без повторов адреса."""
    names = outlets or {}
    source_ids = _texts(_attr(material, "source_ids") or ())
    resolved: list[tuple[str, Any]] = []
    for source_id in source_ids:
        if source_id in registry:
            resolved.append((source_id, registry[source_id]))
    if not resolved:
        return None, []

    primary_id, primary_source = resolved[0]
    best_rank = _primary_rank(primary_source)
    for source_id, source in resolved[1:]:
        rank = _primary_rank(source)
        if rank > best_rank:
            primary_id, primary_source, best_rank = source_id, source, rank

    primary = source_metadata(
        primary_source,
        primary_id,
        role=ROLE_PRIMARY,
        outlet=names.get(primary_id, ""),
    )

    additional: list[dict[str, Any]] = []
    seen = {primary.get("url")}
    for source_id, source in resolved:
        if source_id == primary_id:
            continue
        entry = source_metadata(
            source,
            source_id,
            outlet=names.get(source_id, ""),
        )
        url = entry.get("url")
        if url and url in seen:
            # Тот же адрес уже показан: не выдавать перепечатку за
            # дополнительное подтверждение (8.3).
            continue
        if url:
            seen.add(url)
        additional.append(entry)

    return primary, additional


def material_metadata(
    material: Any,
    registry: Mapping[str, Any],
    *,
    role: str = ROLE_MAIN,
    outlets: Mapping[str, str] | None = None,
    secondary_topics: Any = None,
) -> dict[str, Any]:
    """Описать материал для карточки новости.

    Возвращает только непустые поля: шаблон проверяет их наличие.
    Представление не дублирует текст — суть события собирается той же
    функцией, что и анонс главной страницы, а подробности выносятся в
    раскрываемый уровень. Краткий анонс (``summary_brief``) появляется
    только при безопасном сокращении: иначе шаблон берёт полный ``summary``.

    ``secondary_topics`` — дополнительные тематические метки из отбора.
    Они не меняют основное направление и не создают второй материал: поле
    ``topics`` появляется только тогда, когда у события действительно есть
    дополнительные связи.
    """
    # Импорт внутри функции: analytical_edition импортирует этот модуль,
    # а обратный импорт на уровне модуля создал бы цикл.
    from .analytical_edition import (  # noqa: PLC0415 — разрыв цикла импорта
        STATEMENT_FORECAST,
        STATEMENT_RUMOR,
        STATEMENT_STATEMENT,
        _apply_title_modality,
        _front_summary,
        is_critical_warning,
    )

    info_type = _text(_attr(material, "info_type")) or "confirmed_fact"
    title = _text(_attr(material, "title"))
    shown_title, _, _ = _apply_title_modality(title, info_type)
    topics = _material_topics(material, secondary_topics)

    entry: dict[str, Any] = {
        "id": _text(_attr(material, "event_id")),
        "role": role,
        "topic": topics[0],
        "info_type": info_type,
        "info_type_label": _INFO_TYPE_LABELS.get(info_type, info_type),
        "title": shown_title or title,
    }
    if len(topics) > 1:
        entry["topics"] = list(topics)

    summary = _text(_front_summary(material))
    if summary:
        entry["summary"] = summary
        shortened = brief_summary(summary)
        if shortened:
            entry["summary_brief"] = shortened

    facts = _texts(item.text for item in _attr(material, "facts") or ())
    facts_text = " ".join(facts)
    # Суть уже собрана из фактов — не повторять их в раскрываемом уровне.
    # Если суть построена на заявлении или прогнозе, факты показываются
    # отдельно: иначе они были бы потеряны при представлении.
    if facts and (not summary or facts_text not in summary):
        entry["facts"] = facts

    figures = _texts(_attr(material, "figures") or ())
    if figures:
        entry["figures"] = figures

    statement_labels = {
        STATEMENT_STATEMENT: "Заявление",
        STATEMENT_FORECAST: "Прогноз",
        STATEMENT_RUMOR: "Слух",
    }
    statements: list[dict[str, str]] = []
    for statement in _attr(material, "statements") or ():
        text = _text(_attr(statement, "text"))
        if not text or _repeats(text, summary):
            # Утверждение уже видно в кратком уровне: не дублировать его в
            # раскрываемом, сохраняя остальные утверждения материала.
            continue
        kind = _text(_attr(statement, "kind")) or STATEMENT_STATEMENT
        statements.append(
            {
                "kind": kind,
                "label": statement_labels.get(kind, "Утверждение"),
                "text": text,
            }
        )
    if statements:
        entry["statements"] = statements

    analysis = _texts(_attr(material, "analysis") or ())
    if analysis:
        entry["analysis"] = analysis

    context = _text(_attr(material, "context"))
    if context:
        entry["context"] = context

    consequences = _text(_attr(material, "consequences"))
    if consequences:
        entry["consequences"] = consequences
        shortened = brief_summary(consequences)
        if shortened:
            entry["consequences_brief"] = shortened

    personal = _text(_attr(material, "personal_relevance"))
    if personal:
        entry["personal_relevance"] = personal

    checkpoints = _texts(_attr(material, "checkpoints") or ())
    if checkpoints:
        entry["checkpoints"] = checkpoints

    uncertainty = _text(_attr(material, "uncertainty"))
    if uncertainty:
        entry["uncertainty"] = uncertainty

    warnings = [
        text
        for text in _texts(_attr(material, "warnings") or ())
        if not is_critical_warning(text) and not _repeats(text, uncertainty)
    ]
    if warnings:
        entry["limits"] = warnings

    event_date = _text(_attr(material, "event_date"))
    if event_date:
        entry["event_date"] = event_date

    period = _text(_attr(material, "period"))
    if period:
        entry["period"] = period

    publication_date = _text(_attr(material, "publication_date"))
    if publication_date:
        entry["publication_date"] = publication_date

    significance = _attr(material, "significance")
    if isinstance(significance, (int, float)) and significance > 0:
        # Оценка выводится числом без хвоста «.0»: это S, а не измерение с
        # десятыми, и лишний ноль создаёт ложную точность.
        rounded = round(float(significance), 1)
        entry["significance"] = int(rounded) if rounded == int(rounded) else rounded
        basis = _text(_attr(material, "significance_basis"))
        if basis:
            entry["significance_basis"] = basis

    confidence_level = _attr(material, "confidence")
    confidence_label = _text(_attr(material, "c"))
    if isinstance(confidence_level, int):
        confidence: dict[str, Any] = {
            "level": confidence_level,
            "label": confidence_label or f"C-{confidence_level}",
        }
        rationale = _without_assessment_prefix(
            _text(_attr(material, "confidence_rationale"))
        )
        if rationale:
            confidence["rationale"] = rationale
        entry["confidence"] = confidence

    readiness_state = _attr(material, "readiness")
    readiness_label = _text(_attr(material, "r"))
    if isinstance(readiness_state, int):
        readiness: dict[str, Any] = {
            "state": readiness_state,
            "label": readiness_label or f"R-{readiness_state}",
        }
        rationale = _without_assessment_prefix(
            _text(_attr(material, "readiness_rationale"))
        )
        if rationale:
            readiness["rationale"] = rationale
        entry["readiness"] = readiness

    material_format = _text(_attr(material, "format"))
    if material_format:
        entry["format"] = material_format

    primary, additional = _ordered_sources(material, registry, outlets)
    if primary:
        entry["primary_source"] = primary
    if additional:
        entry["additional_sources"] = additional
        entry["additional_count"] = len(additional)
        entry["additional_label"] = _sources_label(len(additional))

    charts = data_visuals.material_visuals(material)
    if charts:
        entry["visuals"] = charts

    return entry


#: Подписи типов информации (7.6.1). Совпадают с подписями в промпте и в
#: Markdown-выпуске: читатель должен видеть один и тот же термин.
_INFO_TYPE_LABELS: dict[str, str] = {
    "confirmed_fact": "подтверждённый факт",
    "official_statement": "официальное заявление",
    "intention": "намерение",
    "agreement": "соглашение",
    "forecast": "прогноз",
    "media_report": "сообщение СМИ",
    "leak": "утечка",
    "analytical_inference": "аналитический вывод",
}


def _issue_materials(issue: Any) -> list[tuple[Any, str]]:
    """Материалы выпуска с ролью: ведущее, главное, дополнительное."""
    lead = _attr(issue, "lead")
    lead_id = _text(_attr(lead, "event_id")) if lead is not None else ""
    ordered: list[tuple[Any, str]] = []
    for material in _attr(issue, "main") or ():
        event_id = _text(_attr(material, "event_id"))
        role = ROLE_LEAD if lead_id and event_id == lead_id else ROLE_MAIN
        ordered.append((material, role))
    for material in _attr(issue, "additional") or ():
        ordered.append((material, ROLE_ADDITIONAL))
    return ordered


def _window(
    materials: Sequence[Any],
    registry: Mapping[str, Any],
) -> str:
    """Окно публикаций: от самой ранней до самой поздней даты источников."""
    dates = [
        _text(_attr(registry[source_id], "date"))
        for material in materials
        for source_id in _texts(_attr(material, "source_ids") or ())
        if source_id in registry and _text(_attr(registry[source_id], "date"))
    ]
    if not dates:
        return ""
    return f"{_format_datetime(min(dates))} — {_format_datetime(max(dates))}"


def _assign_illustrations(
    events: list[dict[str, Any]],
    *,
    max_main: int = 2,
) -> None:
    """Выбрать тематические иллюстрации: ведущее событие и значимые материалы.

    Иллюстрации избирательны: ведущее событие и не больше ``max_main``
    главных материалов — те, у кого выше значимость S. Дополнительные
    материалы остаются без картинки: иначе тематические изображения
    заполнили бы весь выпуск и перестали что-либо выделять.
    """
    main_illustrated = 0
    ranked = sorted(
        (
            event
            for event in events
            if event.get("role") == ROLE_MAIN
            and isinstance(event.get("significance"), (int, float))
        ),
        key=lambda event: float(event["significance"]),
        reverse=True,
    )
    for event in events:
        if event.get("role") != ROLE_LEAD:
            continue
        illustration = illustration_metadata(event.get("topic"))
        if illustration:
            event["illustration"] = illustration
    for event in ranked:
        if main_illustrated >= max_main:
            break
        illustration = illustration_metadata(event.get("topic"))
        if illustration:
            event["illustration"] = illustration
            main_illustrated += 1


def build_issue_metadata(
    issue: Any,
    registry: Mapping[str, Any],
    *,
    outlets: Mapping[str, str] | None = None,
    secondary_topics: Mapping[str, Sequence[str]] | None = None,
    evidence: Any = None,
) -> dict[str, Any]:
    """Собрать расширенные издательские метаданные выпуска.

    Возвращает словарь для ``build_front_matter(extra=...)``. Обязательные
    ключи прежнего front matter (``layout``, ``title``, ``date``, ``lead``,
    ``highlights``, ``topics``) не переопределяются: старые архивы и новые
    выпуски читаются одним шаблоном.

    Аргументы:
        outlets: Известные названия изданий по ID источника. Значение
            появляется в карточке вместо домена; неизвестный источник
            показывается доменом, а не выдуманным названием.
        secondary_topics: Дополнительные тематические метки по ID события.
            Обычно не передаются явно: они выводятся из ``evidence``.
        evidence: Результат отбора или обогащения. Нужен только для того,
            чтобы перенести дополнительные метки события в навигацию; ни
            состав выпуска, ни оценки не пересчитываются.
    """
    materials = _issue_materials(issue)
    topic_overrides = secondary_topics
    if topic_overrides is None:
        topic_overrides = secondary_topics_from_evidence(evidence)

    direction_counts: dict[str, int] = {code: 0 for code in TOPIC_CODES}
    direction_events: dict[str, list[str]] = {code: [] for code in TOPIC_CODES}
    primary_counts: dict[str, int] = {code: 0 for code in TOPIC_CODES}
    for material, _role in materials:
        event_id = _text(_attr(material, "event_id"))
        topics = _material_topics(material, topic_overrides.get(event_id))
        primary = topics[0]
        if primary in primary_counts:
            primary_counts[primary] += 1
        for topic in topics:
            if topic in direction_events and event_id:
                if event_id not in direction_events[topic]:
                    direction_events[topic].append(event_id)
    for code, event_ids in direction_events.items():
        direction_counts[code] = len(event_ids)

    sources: set[str] = set()
    events: list[dict[str, Any]] = []
    for material, role in materials:
        event_id = _text(_attr(material, "event_id"))
        events.append(
            material_metadata(
                material,
                registry,
                role=role,
                outlets=outlets,
                secondary_topics=topic_overrides.get(event_id),
            )
        )
        sources.update(_texts(_attr(material, "source_ids") or ()))

    lead = _attr(issue, "lead")
    lead_event_id: str | None = None
    if lead is not None:
        lead_event_id = _text(_attr(lead, "event_id")) or None
    stats = {"sources": len(sources), "materials": len(materials)}
    directions: list[dict[str, Any]] = []
    for code, count in direction_counts.items():
        entry: dict[str, Any] = {
            "id": code,
            "count": count,
            "ids": direction_events[code],
        }
        if primary_counts[code] != count:
            # Дополнительные метки дают материалу место в нескольких
            # направлениях. Для долей выпуска он всё равно считается один
            # раз — по основному направлению.
            entry["primary_count"] = primary_counts[code]
        directions.append(entry)
    _assign_illustrations(events)

    metadata: dict[str, Any] = {
        "publishing_schema": PUBLISHING_SCHEMA,
        "directions": directions,
        "stats": stats,
        "events": events,
        "lead_event_id": lead_event_id,
    }

    visuals = data_visuals.build_issue_visuals(
        directions=directions,
        stats=stats,
        materials=[material for material, _role in materials],
        registry=registry,
    )
    if visuals:
        metadata["visuals"] = visuals

    day_picture = _text(_attr(issue, "day_picture"))
    if day_picture:
        metadata["day_picture"] = day_picture

    coverage_limits = _texts(_attr(issue, "coverage_limits") or ())
    if coverage_limits:
        metadata["coverage_limits"] = coverage_limits

    checkpoints = _texts(_attr(issue, "checkpoints") or ())
    if checkpoints:
        metadata["checkpoints"] = checkpoints

    window = _window([material for material, _ in materials], registry)
    if window:
        metadata["window"] = window

    return metadata
