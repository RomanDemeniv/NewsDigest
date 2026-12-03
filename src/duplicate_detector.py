"""Обнаружение дубликатов и похожих публикаций NewsDigest.

Модуль только *находит* пары и объясняет сходство. Он ничего не объединяет,
не удаляет и не переписывает: публикации остаются как есть, а результат —
список наблюдений для последующего анализа.

Три типа результата:

``exact_duplicate``
    Совпадает ``normalized_link``. Это одна и та же страница, даже если
    пришла из разных лент.

``probable_copy``
    Очень похожие заголовки и/или summary: вероятная перепечатка.
    Выставляется только при высоком сходстве и отсутствии противоречий
    в числах и именах.

``similar_candidate``
    Признаки сходства есть, но оснований для вывода о перепечатке нет.
    Сюда же попадают пары с совпадающими общими словами и пары с
    противоречиями (разные числа, разные названия).

Метод — локальный и детерминированный: нормализация текста, символьные
3-граммы, значимые слова, числа и слова с заглавной буквы. Без эмбеддингов,
лемматизации, сетевых вызовов и LLM.

Метаданные источника (``independence_group``, ``dedupe_group``) попадают
в признаки пары, но **не** превращают похожесть в доказательство
независимости или дублирования.

Пример::

    from src.publication import build_publications
    from src.duplicate_detector import detect_duplicates

    pairs = detect_duplicates(build_publications(result))
    for pair in pairs:
        print(pair.kind, pair.score, pair.explanation)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations

from .publication import Publication

__all__ = [
    "DuplicatePair",
    "KIND_EXACT",
    "KIND_PROBABLE_COPY",
    "KIND_SIMILAR",
    "detect_duplicates",
]

KIND_EXACT = "exact_duplicate"
KIND_PROBABLE_COPY = "probable_copy"
KIND_SIMILAR = "similar_candidate"

#: Порог, начиная с которого пара считается вероятной перепечаткой.
PROBABLE_SCORE = 0.80
#: Минимальное сходство заголовков для вероятной перепечатки.
PROBABLE_TITLE = 0.72
#: Порог, начиная с которого пара вообще рассматривается как похожая.
SIMILAR_SCORE = 0.45
#: Сколько значимых слов должно совпасть, чтобы пара попала в кандидаты.
MIN_SHARED_WORDS = 2

#: Русские и английские служебные слова, не несущие смысла для сравнения.
_STOPWORDS = frozenset(
    {
        "для", "что", "как", "это", "при", "над", "под", "без", "или", "его",
        "она", "они", "оно", "так", "все", "всё", "уже", "ещё", "еще", "был",
        "была", "были", "быть", "будет", "чем", "кто", "где", "когда", "после",
        "перед", "через", "между", "также", "тоже", "только", "очень", "более",
        "менее", "может", "можно", "нужно", "если", "чтобы", "этого", "этому",
        "который", "которая", "которые", "новость", "новости", "сообщил",
        "сообщила", "сообщили", "сообщает", "заявил", "заявила", "заявили",
        "the", "and", "for", "with", "from", "that", "this", "have", "has",
        "was", "were", "will", "are", "its", "his", "her", "their", "about",
        "into", "over", "than", "then", "they", "them", "our", "you", "not",
        "news", "says", "said", "new", "after", "before", "more", "most",
    }
)

_WORD_RE = re.compile(r"[a-zа-я0-9]+")
_CAP_WORD_RE = re.compile(r"[А-ЯЁA-Z][а-яёa-z\-]{2,}")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_LETTER_RE = re.compile(r"[a-zа-я]")

#: Информационный вес типов сходства: используется только для сортировки.
_KIND_RANK = {KIND_EXACT: 0, KIND_PROBABLE_COPY: 1, KIND_SIMILAR: 2}


@dataclass(slots=True)
class DuplicatePair:
    """Наблюдение о паре публикаций.

    Атрибуты:
        left_id: ``publication_id`` первой публикации пары.
        right_id: ``publication_id`` второй публикации пары.
        kind: ``exact_duplicate``, ``probable_copy`` или ``similar_candidate``.
        score: Оценка сходства от 0 до 1 (для точного дубликата — 1.0).
        signals: Признаки, на основании которых пара найдена.
        explanation: Понятное человеку объяснение результата.
        same_independence_group: Источники входят в одну информационную группу.
        same_dedupe_group: Источники входят в одну группу дедупликации.
    """

    left_id: str
    right_id: str
    kind: str
    score: float
    signals: list[str]
    explanation: str
    same_independence_group: bool
    same_dedupe_group: bool


def _normalize(text: str) -> str:
    """Привести текст к нижнему регистру и заменить ё на е."""
    return text.lower().replace("ё", "е")


def _tokens(text: str) -> set[str]:
    """Значимые слова: без служебных и коротких."""
    lowered = _normalize(text)
    return {
        word
        for word in _WORD_RE.findall(lowered)
        if len(word) >= 3 and word not in _STOPWORDS
    }


def _char_ngrams(text: str, size: int = 3) -> set[str]:
    """Символьные n-граммы по «склеенному» тексту без пробелов."""
    letters = "".join(_WORD_RE.findall(_normalize(text)))
    if len(letters) < size:
        return {letters} if letters else set()
    return {letters[i : i + size] for i in range(len(letters) - size + 1)}


def _jaccard(left: set[str], right: set[str]) -> float:
    """Коэффициент Жаккара для двух множеств."""
    if not left or not right:
        return 0.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _script(text: str) -> str:
    """Определить письменность текста: ``cyr``, ``lat`` или ``other``."""
    letters = _LETTER_RE.findall(_normalize(text))
    if not letters:
        return "other"
    cyrillic = sum(1 for char in letters if "а" <= char <= "я")
    latin = len(letters) - cyrillic
    return "cyr" if cyrillic >= latin else "lat"


def _numbers(text: str) -> set[str]:
    """Числовые значения из текста без знаков и разделителей разрядов."""
    return {match.replace(",", ".") for match in _NUMBER_RE.findall(text)}


def _entities(text: str) -> set[str]:
    """Слова с заглавной буквы, кроме первого слова предложения.

    Грубое, но дешёвое извлечение имён: компаний, стран, людей. Именно
    несовпадение таких слов чаще всего означает *разные* события при
    похожих формулировках.
    """
    first_char = next((i for i, char in enumerate(text) if not char.isspace()), None)
    entities: set[str] = set()
    for match in _CAP_WORD_RE.finditer(text):
        if first_char is not None and match.start() == first_char:
            continue
        entities.add(_normalize(match.group()))
    return entities


def _compare(left: Publication, right: Publication) -> dict[str, object]:
    """Посчитать признаки сходства двух публикаций."""
    title_sim = _jaccard(_char_ngrams(left.title), _char_ngrams(right.title))

    summary_sim: float | None = None
    if left.summary and right.summary:
        if len(_tokens(left.summary)) >= 3 and len(_tokens(right.summary)) >= 3:
            summary_sim = _jaccard(
                _char_ngrams(left.summary), _char_ngrams(right.summary)
            )

    left_words = _tokens(left.title)
    right_words = _tokens(right.title)
    shared_words = left_words & right_words
    word_sim = _jaccard(left_words, right_words)

    left_numbers = _numbers(left.title) | _numbers(left.summary or "")
    right_numbers = _numbers(right.title) | _numbers(right.summary or "")
    # Конфликт — когда у каждой стороны есть числа, которых нет у другой.
    # Общее число (например, год) конфликтом не считается.
    numbers_conflict = bool(
        (left_numbers - right_numbers) and (right_numbers - left_numbers)
    )

    left_entities = _entities(left.title) | _entities(left.summary or "")
    right_entities = _entities(right.title) | _entities(right.summary or "")
    # Та же логика для имён: «Газпром в Якутии» и «Газпром в Иране» —
    # разные события, хотя общее имя есть у обеих сторон.
    entities_conflict = bool(
        (left_entities - right_entities) and (right_entities - left_entities)
    )

    return {
        "title_sim": title_sim,
        "summary_sim": summary_sim,
        "word_sim": word_sim,
        "shared_words": shared_words,
        "numbers_conflict": numbers_conflict,
        "entities_conflict": entities_conflict,
        "left_script": _script(f"{left.title} {left.summary or ''}"),
        "right_script": _script(f"{right.title} {right.summary or ''}"),
    }


def _score(features: dict[str, object]) -> float:
    """Итоговая оценка сходства по взвешенным признакам."""
    title_sim = float(features["title_sim"])  # type: ignore[arg-type]
    word_sim = float(features["word_sim"])  # type: ignore[arg-type]
    summary_sim = features["summary_sim"]

    if summary_sim is None:
        score = 0.75 * title_sim + 0.25 * word_sim
    else:
        score = 0.55 * title_sim + 0.30 * float(summary_sim) + 0.15 * word_sim
    return round(min(score, 1.0), 3)


def _signals(
    left: Publication,
    right: Publication,
    features: dict[str, object],
    score: float,
) -> list[str]:
    """Собрать человекочитаемые признаки пары."""
    signals = [f"score={score:.2f}"]
    signals.append(f"title_similarity={float(features['title_sim']):.2f}")  # type: ignore[arg-type]

    summary_sim = features["summary_sim"]
    if summary_sim is not None:
        signals.append(f"summary_similarity={float(summary_sim):.2f}")

    shared = features["shared_words"]
    assert isinstance(shared, set)
    signals.append(f"shared_words={len(shared)}")
    if shared:
        sample = ", ".join(sorted(shared)[:5])
        signals.append(f"common_words={sample}")

    if features["numbers_conflict"]:
        signals.append("numbers_conflict")
    if features["entities_conflict"]:
        signals.append("entities_conflict")

    if left.source_id == right.source_id:
        signals.append("same_source")
    elif left.independence_group and left.independence_group == right.independence_group:
        signals.append("same_independence_group")
    else:
        signals.append("different_independence_group")

    if left.dedupe_group and left.dedupe_group == right.dedupe_group:
        signals.append("same_dedupe_group")

    if features["left_script"] != features["right_script"]:
        signals.append("different_script")

    return signals


def _describe(
    left: Publication, right: Publication, features: dict[str, object], kind: str
) -> str:
    """Составить текстовое объяснение результата."""
    title_sim = float(features["title_sim"])  # type: ignore[arg-type]
    shared = features["shared_words"]
    assert isinstance(shared, set)

    parts = [
        f"Сходство заголовков {title_sim:.2f}, общих значимых слов {len(shared)}."
    ]

    if features["numbers_conflict"]:
        parts.append("Числа в публикациях различаются — вероятно, разные события.")
    if features["entities_conflict"]:
        parts.append(
            "Названия/имена в публикациях различаются — вероятно, разные события."
        )

    if kind == KIND_PROBABLE_COPY:
        parts.append("Тексты почти совпадают: возможна перепечатка одного сообщения.")
    else:
        parts.append(
            "Оснований считать перепечаткой нет: пара оставлена кандидатом на проверку."
        )

    if (
        left.independence_group
        and left.independence_group == right.independence_group
    ):
        parts.append("Источники входят в одну информационную группу.")
    else:
        parts.append("Общая информационная группа не подтверждена.")

    return " ".join(parts)


def _exact_pairs(publications: list[Publication]) -> dict[tuple[int, int], DuplicatePair]:
    """Найти пары с одинаковой нормализованной ссылкой."""
    by_link: dict[str, list[int]] = {}
    for index, publication in enumerate(publications):
        by_link.setdefault(publication.normalized_link, []).append(index)

    pairs: dict[tuple[int, int], DuplicatePair] = {}
    for indexes in by_link.values():
        for left_index, right_index in combinations(indexes, 2):
            left = publications[left_index]
            right = publications[right_index]
            pairs[(left_index, right_index)] = DuplicatePair(
                left_id=left.publication_id,
                right_id=right.publication_id,
                kind=KIND_EXACT,
                score=1.0,
                signals=["same_normalized_link", "score=1.00"],
                explanation=(
                    "Совпадает нормализованная ссылка: это одна и та же "
                    "страница, даже если пришла из разных источников."
                ),
                same_independence_group=bool(
                    left.independence_group
                    and left.independence_group == right.independence_group
                ),
                same_dedupe_group=bool(
                    left.dedupe_group
                    and left.dedupe_group == right.dedupe_group
                ),
            )
    return pairs


def _candidate_indexes(publications: list[Publication]) -> set[tuple[int, int]]:
    """Предварительный отбор пар по общим значимым словам заголовков.

    Полный перебор «каждый с каждым» не нужен: сравниваем только пары,
    у которых есть хотя бы одно общее значимое слово. Слова, встречающиеся
    более чем в половине публикаций, для блокировки бесполезны и
    пропускаются.
    """
    if len(publications) < 2:
        return set()

    limit = max(2, len(publications) // 2)
    index: dict[str, list[int]] = {}
    for position, publication in enumerate(publications):
        for token in _tokens(publication.title):
            index.setdefault(token, []).append(position)

    candidates: set[tuple[int, int]] = set()
    for positions in index.values():
        if len(positions) < 2 or len(positions) > limit:
            continue
        for left_index, right_index in combinations(positions, 2):
            candidates.add((left_index, right_index))
    return candidates


def detect_duplicates(publications: list[Publication]) -> list[DuplicatePair]:
    """Найти пары публикаций, которые могут относиться к одной новости.

    Ничего не объединяет и не изменяет: возвращает только наблюдения.

    Аргументы:
        publications: Публикации одного прохода.

    Возвращает:
        Список :class:`DuplicatePair`, отсортированный по типу сходства,
        затем по убыванию оценки и по идентификаторам. Сортировка
        детерминирована: одинаковые входные данные дают одинаковый результат.
    """
    found: dict[tuple[int, int], DuplicatePair] = _exact_pairs(publications)

    for left_index, right_index in sorted(
        _candidate_indexes(publications) - set(found)
    ):
        left = publications[left_index]
        right = publications[right_index]

        features = _compare(left, right)

        # Разные языки без совпадающей ссылки не сравниваем: символьное
        # сходство между ними смысла не имеет.
        if features["left_script"] != features["right_script"]:
            continue

        score = _score(features)
        shared = features["shared_words"]
        assert isinstance(shared, set)
        conflict = bool(features["numbers_conflict"] or features["entities_conflict"])

        title_sim = float(features["title_sim"])  # type: ignore[arg-type]
        word_sim = float(features["word_sim"])  # type: ignore[arg-type]
        summary_sim = float(features["summary_sim"] or 0.0)

        # Совпадающие заголовки — сильный признак сам по себе, даже если
        # summary отличается. Но только при отсутствии противоречий.
        strong_title = title_sim >= 0.95 and word_sim >= 0.80
        strong_score = score >= PROBABLE_SCORE and title_sim >= PROBABLE_TITLE
        # Почти одинаковый текст summary при переставленных словах заголовка
        # тоже достаточен: это по-прежнему одна и та же формулировка.
        strong_summary = summary_sim >= 0.85 and word_sim >= 0.60

        if (
            not conflict
            and len(shared) >= MIN_SHARED_WORDS
            and (strong_title or strong_score or strong_summary)
            and (word_sim >= 0.5 or summary_sim >= 0.6)
        ):
            kind = KIND_PROBABLE_COPY
        elif score >= SIMILAR_SCORE and len(shared) >= MIN_SHARED_WORDS:
            kind = KIND_SIMILAR
        else:
            continue

        found[(left_index, right_index)] = DuplicatePair(
            left_id=left.publication_id,
            right_id=right.publication_id,
            kind=kind,
            score=score,
            signals=_signals(left, right, features, score),
            explanation=_describe(left, right, features, kind),
            same_independence_group=bool(
                left.independence_group
                and left.independence_group == right.independence_group
            ),
            same_dedupe_group=bool(
                left.dedupe_group and left.dedupe_group == right.dedupe_group
            ),
        )

    return sorted(
        found.values(),
        key=lambda pair: (
            _KIND_RANK.get(pair.kind, 9),
            -pair.score,
            pair.left_id,
            pair.right_id,
        ),
    )
