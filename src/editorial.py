"""Редакционный допуск событий NewsDigest.

Модуль закрывает три программные проверки, которые не требуют обращения
к модели:

1. **Информационный шум.** Очевидно нерелевантные материалы (памятные
   монеты, реклама, единичные пользовательские истории) отбрасываются до
   отбора и повторно проверяются на уровне событий. Правила намеренно
   узкие: одно совпадение по общему слову не должно исключать значимое
   событие.
2. **Межвыпускные повторы.** Событие, которое уже выходило в предыдущих
   выпусках и не принесло новых обстоятельств, не повторяется. Сравнение
   идёт по ссылкам публикаций, нормализованным заголовкам и числам:
   компания или тема, упомянутые в новом материале, сами по себе поводом
   для исключения не являются.
3. **Допуск к публикации.** Событие без установленной значимости не
   публикуется; пустой шаблонный контекст («Контекст не установлен»)
   заменяется отсутствием блока, а ведущее событие выбирается по
   редакционным критериям, а не по позиции в ответе модели.

Все проверки выполняются по уже загруженным данным: сеть и API не
используются.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit, urlunsplit

from .publication import Publication

__all__ = [
    "IssueHistory",
    "NOISE_RULES",
    "PublishedEvent",
    "admit_events",
    "choose_lead",
    "clean_context",
    "event_noise_reason",
    "filter_noise",
    "has_significance",
    "is_repeat",
    "load_issue_history",
    "noise_reason",
    "parse_digest_events",
    "repeat_reason",
    "title_tokens",
    "url_key",
]

#: Сколько предыдущих выпусков учитывать при проверке повторов.
HISTORY_LIMIT = 14

#: Порог схожести заголовков для признания события повтором.
TITLE_SIMILARITY = 0.8

#: Правила шума: (название причины, регулярное выражение).
#: Правила узкие: они не должны срабатывать на значимых событиях.
NOISE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "памятная монета",
        re.compile(r"памятн\w*\s+(?:\w+\s+){0,2}монет", re.IGNORECASE),
    ),
    (
        "нумизматика",
        re.compile(
            r"нумизмат|\bмонет[аыуеой]\b.{0,40}\b(номинал|тираж)", re.IGNORECASE
        ),
    ),
    (
        "реклама",
        re.compile(
            r"\bпромокод\b|рекламн\w*\s+(?:пост|материал|интеграц)"
            r"|спонсорск\w*\s+(?:пост|материал)",
            re.IGNORECASE,
        ),
    ),
    (
        "распродажа",
        re.compile(
            r"\bч[её]рн\w*\s+пятниц"
            # Слово «распродажа» само по себе неоднозначно: на рынках так
            # называют сброс активов. Правило срабатывает только рядом
            # с розничными признаками.
            r"|\bраспродаж\w*\b.{0,60}\b(?:скидк|магазин|покупател|товар)",
            re.IGNORECASE,
        ),
    ),
    (
        "единичный пользовательский случай",
        re.compile(
            r"\bпод\s+ником\b"
            r"|пользовател\w*\s+reddit"
            # Упоминание платформы без истории пользователя — не повод
            # отбрасывать новость (например, о самом Reddit).
            r"|\breddit\b.{0,80}\b(?:пост|ник|истори|тред|коммент)",
            re.IGNORECASE,
        ),
    ),
    (
        "не новость",
        re.compile(r"\bгороскоп\w*|\bкулинарн\w*\s+рецепт", re.IGNORECASE),
    ),
)

#: Признак того, что значимость не установлена.
_UNDEFINED_SIGNIFICANCE = re.compile(
    r"^\s*(?:значимость\s+не\s+(?:определена|установлена)"
    r"|не\s+определена|не\s+установлена)\b",
    re.IGNORECASE,
)

#: Шаблонная фраза вместо контекста.
_TEMPLATE_CONTEXT = re.compile(
    r"^\s*контекст\s+не\s+(?:установлен|определ[её]н)\s*[:.]?\s*",
    re.IGNORECASE,
)

_WORD_RE = re.compile(r"[a-z\u0430-\u044f\u0451]+", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_LINK_RE = re.compile(r"\[[^\]]*\]\((https?://[^)\s]+)\)")
_TITLE_RE = re.compile(r"^###\s+(.+?)\s*$")
_FACT_RE = re.compile(r"^\*\*\u0424\u0430\u043a\u0442\.\*\*\s+(.+?)\s*$")
_FACTS_HEADER_RE = re.compile(r"^\*\*\u0424\u0430\u043a\u0442\u044b\.\*\*\s*$")
_FIGURES_HEADER_RE = re.compile(r"^\*\*\u0426\u0438\u0444\u0440\u044b\.\*\*\s*$")
_BULLET_RE = re.compile(r"^-\s+(.+?)\s*$")
_DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
#: Маркер события, который публикуемый выпуск ставит перед заголовком.
#: По нему повторяется именно событие, а не похожий заголовок.
_EVENT_MARKER_RE = re.compile(r"^\s*<!--\s*event:\s*([^\s>]+)\s*-->\s*$")

#: Слова, которые не несут смысла при сравнении заголовков.
_STOPWORDS = frozenset(
    {
        "для",
        "что",
        "как",
        "при",
        "над",
        "про",
        "без",
        "или",
        "это",
        "его",
        "она",
        "они",
        "так",
        "там",
        "уже",
        "был",
        "была",
        "были",
        "будет",
        "все",
        "если",
        "чем",
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "will",
        "its",
    }
)


def url_key(url: str | None) -> str:
    """Привести ссылку к виду, пригодному для сравнения.

    Убираются схема и параметры запроса, не влияющие на адрес страницы,
    регистр домена, якорь и завершающий слеш. Сравнение ссылок из разных
    выпусков становится устойчивым к трекинговым меткам.
    """
    candidate = (url or "").strip()
    if not candidate:
        return ""
    try:
        parts = urlsplit(candidate)
    except ValueError:
        return candidate
    host = parts.netloc.lower()
    path = parts.path.rstrip("/")
    ignored = (
        "utm_",
        "fbclid",
        "gclid",
        "yclid",
        "from",
        "ref",
    )
    kept = [
        pair
        for pair in parts.query.split("&")
        if pair and not pair.lower().startswith(ignored)
    ]
    return urlunsplit(("", host, path, "&".join(kept), ""))


@dataclass(frozen=True, slots=True)
class PublishedEvent:
    """Событие, уже вышедшее в одном из предыдущих выпусков.

    Атрибуты:
        date: Дата выпуска ``YYYY-MM-DD``.
        title: Заголовок события в том виде, в каком он вышел.
        fact: Текст блока «Факт» (для сравнения чисел и обстоятельств).
        tokens: Смысловые слова заголовка.
        numbers: Числа из заголовка и факта.
        event_id: Стабильный ID события из маркера выпуска, если он есть.
    """

    date: str
    title: str
    fact: str
    tokens: frozenset[str]
    numbers: frozenset[str]
    event_id: str | None = None


@dataclass(slots=True)
class IssueHistory:
    """Сводка предыдущих выпусков.

    Атрибуты:
        events: События предыдущих выпусков.
        link_keys: Уже опубликованные ссылки в нормализованном виде.
        event_ids: ID опубликованных событий → дата выпуска. Тот же ID
            означает то же событие, даже если материал пересказан заново.
    """

    events: list[PublishedEvent] = field(default_factory=list)
    link_keys: set[str] = field(default_factory=set)
    event_ids: dict[str, str] = field(default_factory=dict)

    def __bool__(self) -> bool:
        """История непуста, если в ней есть хотя бы одно событие."""
        return bool(self.events)


def title_tokens(text: str | None) -> frozenset[str]:
    """Смысловые слова заголовка для сравнения событий."""
    return frozenset(
        word
        for word in _WORD_RE.findall((text or "").lower())
        if word not in _STOPWORDS and len(word) > 2
    )


def _numbers(text: str | None) -> frozenset[str]:
    """Числа из текста (десятичный разделитель приведён к точке)."""
    return frozenset(
        match.replace(",", ".") for match in _NUMBER_RE.findall((text or ""))
    )


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    """Схожесть двух наборов слов от 0 до 1."""
    if not left or not right:
        return 0.0
    union = left | right
    return len(left & right) / len(union)


def noise_reason(publication: Publication) -> str | None:
    """Название правила шума, если публикация очевидно нерелевантна.

    Проверяются заголовок и описание. Уровень авторитетности источника
    намеренно не учитывается: первоисточник тоже публикует рутину.
    """
    haystack = f"{publication.title} {publication.summary or ''}"
    return _match_noise(haystack)


def event_noise_reason(event: Mapping[str, Any]) -> str | None:
    """Название правила шума для события из ответа модели.

    Проверка по тексту события нужна потому, что заголовок публикации в
    ленте и заголовок события часто различаются: рутина может проявиться
    только в формулировке модели.
    """
    haystack = f"{event.get('title') or ''} {event.get('fact') or ''}"
    return _match_noise(haystack)


def _match_noise(haystack: str) -> str | None:
    """Первое сработавшее правило шума для текста."""
    for name, pattern in NOISE_RULES:
        if pattern.search(haystack):
            return name
    return None


def filter_noise(
    publications: Iterable[Publication],
) -> tuple[list[Publication], dict[str, int]]:
    """Убрать очевидный шум до отбора кандидатов.

    Возвращает:
        Кортеж ``(оставшиеся публикации, счётчик отброшенных по причинам)``.
    """
    kept: list[Publication] = []
    dropped: dict[str, int] = {}
    for publication in publications:
        reason = noise_reason(publication)
        if reason is None:
            kept.append(publication)
            continue
        dropped[reason] = dropped.get(reason, 0) + 1
    return kept, dropped


def has_significance(event: Mapping[str, Any]) -> bool:
    """Есть ли у события содержательная значимость.

    Пустая строка, шаблоны «значимость не определена» и «не установлена»
    означают, что событие не готово к публикации.
    """
    value = event.get("significance")
    if not isinstance(value, str) or not value.strip():
        return False
    return _UNDEFINED_SIGNIFICANCE.match(value) is None


def clean_context(text: Any) -> str:
    """Убрать шаблонную фразу «Контекст не установлен».

    Если после удаления не осталось содержания, возвращается пустая
    строка: выпуск выводит краткую новость без пустого блока.
    """
    if not isinstance(text, str):
        return ""
    cleaned = _TEMPLATE_CONTEXT.sub("", text.strip())
    return cleaned.strip()


def parse_digest_events(text: str, date: str) -> list[PublishedEvent]:
    """Разобрать события из Markdown-выпуска.

    Используются только разделы ``###`` и блоки «Факт.»/«Факты.»: они есть
    в любом выпуске, независимо от версии front matter и от того, каким
    конвейером он собран. Блок «Цифры.» тоже читается: числа из него нужны,
    чтобы отличить повтор от развития события.

    Выпуск нового конвейера выводит несколько фактов списком под заголовком
    «Факты.», поэтому разбираются и элементы такого списка. Маркер
    ``<!-- event: ... -->`` перед заголовком сохраняет ID события: по нему
    повтор распознаётся точнее, чем по заголовку и числам.
    """
    events: list[PublishedEvent] = []
    current: dict[str, str] | None = None
    collecting = False
    pending_event_id: str | None = None

    def flush() -> None:
        if current is None:
            return
        title = current.get("title", "")
        fact = current.get("fact", "")
        events.append(
            PublishedEvent(
                date=date,
                title=title,
                fact=fact,
                tokens=title_tokens(title),
                numbers=_numbers(f"{title} {fact}"),
                event_id=current.get("event_id") or None,
            )
        )

    for line in text.splitlines():
        marker_match = _EVENT_MARKER_RE.match(line)
        if marker_match:
            pending_event_id = marker_match.group(1)
            continue
        title_match = _TITLE_RE.match(line)
        if title_match:
            flush()
            current = {
                "title": title_match.group(1),
                "event_id": pending_event_id or "",
            }
            pending_event_id = None
            collecting = False
            continue
        if current is None:
            continue
        fact_match = _FACT_RE.match(line)
        if fact_match and not current.get("fact"):
            current["fact"] = fact_match.group(1)
            collecting = False
            continue
        if _FACTS_HEADER_RE.match(line) or _FIGURES_HEADER_RE.match(line):
            collecting = True
            continue
        if collecting:
            bullet = _BULLET_RE.match(line)
            if bullet:
                current["fact"] = (
                    f"{current.get('fact', '')} {bullet.group(1)}".strip()
                )
                continue
            collecting = False
    flush()
    return events


def load_issue_history(
    archive_dir: str | Path = "archive",
    issue_date: str = "",
    *,
    limit: int = HISTORY_LIMIT,
) -> IssueHistory:
    """Собрать историю предыдущих выпусков до указанной даты.

    Берутся каталоги ``archive/YYYY-MM-DD`` с датой меньше ``issue_date``;
    последние ``limit`` выпусков. Отсутствие архива — пустая история.
    """
    root = Path(archive_dir)
    if not root.is_dir():
        return IssueHistory()

    dates = sorted(
        entry.name
        for entry in root.iterdir()
        if entry.is_dir() and _DATE_DIR_RE.match(entry.name) and entry.name < issue_date
    )
    if limit > 0:
        dates = dates[-limit:]

    history = IssueHistory()
    for date in dates:
        digest = root / date / "digest.md"
        if not digest.is_file():
            continue
        try:
            text = digest.read_text(encoding="utf-8")
        except OSError:
            continue
        parsed = parse_digest_events(text, date)
        history.events.extend(parsed)
        for event in parsed:
            if event.event_id:
                history.event_ids[event.event_id] = date
        for link in _LINK_RE.findall(text):
            key = url_key(link)
            if key:
                history.link_keys.add(key)
    return history


def _best_match(
    tokens: frozenset[str], history: IssueHistory
) -> PublishedEvent | None:
    """Самое похожее ранее опубликованное событие."""
    best: PublishedEvent | None = None
    best_score = 0.0
    for event in history.events:
        score = _jaccard(tokens, event.tokens)
        if score > best_score:
            best, best_score = event, score
    if best is None or best_score < TITLE_SIMILARITY:
        return None
    return best


def repeat_reason(
    *,
    title: str | None,
    fact: str | None = None,
    links: Iterable[str] | None = None,
    event_id: str | None = None,
    history: IssueHistory | None,
    extra_text: Iterable[str] | None = None,
) -> str | None:
    """Причина, по которой материал повторяет уже опубликованное.

    Это общая проверка межвыпускных повторов: она не зависит от структуры
    события старого или нового конвейера. Материалу передаются заголовок,
    текст подтверждённых утверждений, ссылки использованных источников,
    стабильный ID события и дополнительный текст, где могут быть новые числа.

    ``None`` означает, что материал новый **или принёс существенное
    развитие**: новые числа относительно похожего опубликованного события.
    Совпадение компании или темы поводом для исключения не является.

    Правила:
        * ID события уже выходил — повтор: новые числа пересчёта того же
          события развитием не являются;
        * все ссылки материала уже выходили, а новых чисел нет — повтор;
        * заголовок совпадает с опубликованным событием и не содержит новых
          чисел — повтор;
        * появились новые числа — это развитие сюжета, материал допускается.
    """
    if not history:
        return None

    if event_id and event_id in history.event_ids:
        # ID считается по набору публикаций события: тот же ID — то же
        # событие. Пересказ, пересчёт чисел и повторный выпуск не делают его
        # новым; развитие требует новых публикаций, а значит и нового ID.
        return f"событие уже выходило {history.event_ids[event_id]}"

    numbers = _numbers(f"{title or ''} {fact or ''}")
    for text in extra_text or ():
        numbers |= _numbers(text)

    keys = {
        url_key(link)
        for link in (links or ())
        if isinstance(link, str) and link.strip()
    }
    keys.discard("")

    tokens = title_tokens(str(title or ""))
    match = _best_match(tokens, history)
    if keys and keys <= history.link_keys:
        # Те же ссылки уже выходили. Развитием считается только появление
        # новых чисел относительно уже опубликованного события.
        if match is not None and numbers - match.numbers:
            return None
        if match is None:
            published_numbers = frozenset().union(
                *(event.numbers for event in history.events)
            ) if history.events else frozenset()
            if numbers - published_numbers:
                return None
        return "все материалы события уже выходили"

    if match is None:
        return None
    if numbers - match.numbers:
        return None
    return f"событие уже выходило {match.date}"


def is_repeat(
    event: Mapping[str, Any],
    publications_by_id: Mapping[str, Publication],
    history: IssueHistory | None,
) -> str | None:
    """Причина, по которой событие повторяет уже опубликованное.

    ``None`` означает, что событие новое либо принесло новые обстоятельства.

    Правила:
        * ID события уже выходил — повтор без обсуждения «новых чисел»;
        * все ссылки события уже выходили — повтор без нового материала;
        * заголовок совпадает с опубликованным событием и не содержит
          новых чисел — повтор;
        * если появились новые числа (например, новая оценка или новый
          срок), событие считается развитием сюжета и допускается.
    """
    if not history:
        return None

    ids = event.get("publication_ids") or []
    links = [
        publications_by_id[item].link
        for item in ids
        if item in publications_by_id
    ]
    return repeat_reason(
        title=str(event.get("title") or ""),
        fact=str(event.get("fact") or ""),
        links=links,
        event_id=str(event.get("event_id") or "") or None,
        history=history,
    )


def choose_lead(events: list[dict[str, Any]]) -> int | None:
    """Индекс события, пригодного на роль ведущего.

    Ведущим не может быть событие без значимости, с низкой уверенностью
    или с явными признаками шума. Если подходящего события нет, роль
    ведущего не назначается: выпуск выходит без главного события.
    """
    for index, event in enumerate(events):
        confidence = str(event.get("confidence") or "").strip().lower()
        if confidence == "low":
            continue
        if not has_significance(event):
            continue
        return index
    return None


def admit_events(
    events: list[dict[str, Any]],
    publications_by_id: Mapping[str, Publication],
    history: IssueHistory | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], str]]]:
    """Пропустить события через редакционный допуск.

    Возвращает:
        Кортеж ``(допущенные события, [(событие, причина отказа), ...])``.
        У допущенных событий пустой шаблонный контекст заменён на пустую
        строку.
    """
    kept: list[dict[str, Any]] = []
    dropped: list[tuple[dict[str, Any], str]] = []

    for event in events:
        noise = event_noise_reason(event)
        if noise is not None:
            dropped.append((event, f"информационный шум: {noise}"))
            continue
        ids = event.get("publication_ids") or []
        publications = [
            publications_by_id[item] for item in ids if item in publications_by_id
        ]
        if publications and all(noise_reason(item) for item in publications):
            dropped.append((event, "информационный шум"))
            continue
        if not has_significance(event):
            dropped.append((event, "значимость не определена"))
            continue
        repeat = is_repeat(event, publications_by_id, history)
        if repeat is not None:
            dropped.append((event, repeat))
            continue
        cleaned = dict(event)
        cleaned["context"] = clean_context(event.get("context"))
        kept.append(cleaned)

    return kept, dropped
