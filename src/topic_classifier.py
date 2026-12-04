"""Классификация темы публикации по её содержанию.

Тема определяется по заголовку и описанию (:attr:`Publication.summary`),
а не по темам источника из ``config/sources.yaml``. Это принципиально:
новость Energy Today об электромобилях должна попасть в ``auto``, а не в
``oil_gas`` только потому, что так помечен источник.

Уровни уверенности:

* ``confident`` — тема набрала не меньше :data:`CONFIDENT_SCORE` баллов и
  оторвалась от второй категории не меньше чем на :data:`CONFIDENT_MARGIN`;
* ``uncertain`` — содержательный сигнал есть, но порог не пройден; тема
  сохраняется как лучшая догадка и помечается ``low_confidence``;
* ``unknown`` — содержательных совпадений нет, тема ``other``.

Модуль не меняет публикации и ничего не сохраняет на диск.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from .publication import Publication

__all__ = [
    "CONFIDENT_MARGIN",
    "CONFIDENT_SCORE",
    "TopicHint",
    "classify_publication",
    "classify_text",
]

#: Все допустимые темы. ``other`` — отсутствие содержательного сигнала.
TOPICS = ("oil_gas", "energy", "economy", "auto", "tech", "other")

#: Минимальный балл для уверенной классификации.
CONFIDENT_SCORE = 4

#: Минимальный отрыв от второй категории для уверенной классификации.
CONFIDENT_MARGIN = 2

#: Сколько символов описания учитывать (как и в промпте аналитики).
SUMMARY_CHARS = 600

#: Порядок разрешения ничьих: при равенстве баллов выигрывает тема выше.
_PRIORITY = ("auto", "energy", "oil_gas", "economy", "tech", "other")

#: Вес совпадения в заголовке умножается на этот коэффициент.
_TITLE_WEIGHT = 2

#: Пары (тема, регулярное выражение, вес совпадения).
_RULES: tuple[tuple[str, str, int], ...] = (
    # --- Автомобили и электромобили -------------------------------------
    ("auto", r"электромобил|электроавтомобил|электрокар|\belectric vehicle\b|\bev\b", 3),
    ("auto", r"гибрид|\bhybrid\b", 2),
    ("auto", r"зарядн\w*\s+станц|зарядн\w*\s+сет|charging station", 2),
    ("auto", r"кроссовер|седан|хэтчбек|внедорожник|пикап|\bsuv\b|\bsedan\b|\bpickup\b", 2),
    ("auto", r"автопилот|беспилотн\w*\s+автомобил|self-driving", 2),
    (
        "auto",
        r"автопроизводител|автоконцерн|автомобильн\w*\s+рын|car market|"
        r"vehicle market|automaker",
        1,
    ),
    ("auto", r"tesla|byd|vinfast|rivian|lucid|\bnio\b", 2),
    ("auto", r"\bдвс\b|двигател\w*\s+внутреннего|internal combustion", 2),
    # --- Электроэнергетика, генерация, энергополитика --------------------
    ("energy", r"аэс|атомн\w*\s+(электро)?станц|реактор|энергоблок|nuclear|reactor", 3),
    (
        "energy",
        r"электроэнерг|электросет|энергосистем|энергоснабж|power grid|electricity|grid operator",
        3,
    ),
    (
        "energy",
        r"виэ|солнечн\w*\s+генерац|ветров\w*\s+(генерац|электростанц)|"
        r"гидроэлектростанц|renewable|solar|wind power",
        2,
    ),
    ("energy", r"системн\w*\s+оператор|system operator", 2),
    ("energy", r"генерац|generation", 3),
    (
        "energy",
        r"энергопереход|декарбонизац|энергетическ\w*\s+политик|hydrogen|водород",
        2,
    ),
    ("energy", r"накоплен\w*\s+энерги|хранени\w*\s+энерги|energy storage", 2),
    ("energy", r"тариф", 1),
    # --- Нефть, газ, добыча и нефтесервис --------------------------------
    ("oil_gas", r"нефт|\boil\b|crude", 3),
    ("oil_gas", r"сжиженн\w*\s+газ|\bспг\b|\blng\b", 3),
    ("oil_gas", r"баррел|\bbrent\b|\bwti\b|\burals\b|barrel", 3),
    ("oil_gas", r"\bгаз(?!ет)|\bgas\b", 2),
    (
        "oil_gas",
        r"бурен|скважин|нефтесервис|нпз|трубопровод|\bазс\b|refinery|pipeline|drilling|upstream",
        2,
    ),
    ("oil_gas", r"опек|\bopec\b", 3),
    ("oil_gas", r"\bfuel\b|топлив|бензин|дизел", 2),
    # --- Экономика --------------------------------------------------------
    (
        "economy",
        r"инфляц|ключев\w*\s+ставк|\bввп\b|рецесс|дефляц|inflation|\bgdp\b|recession",
        3,
    ),
    (
        "economy",
        r"банк россии|центробанк|\bцб\b|\bфрс\b|\bецб\b|central bank|\bfed\b|\becb\b",
        2,
    ),
    ("economy", r"процентн\w*\s+ставк|вклад|репо|ликвидност|аукцион|\brates?\b", 2),
    ("economy", r"экспорт|импорт|пошлин|exports?|imports?|tariffs?", 1),
    ("economy", r"бюджет|налог|санкц|субсиди|дотаци|акци|budget|tax|sanctions|subsid", 1),
    ("economy", r"\bipo\b|капитализац|инвест|investment", 1),
    ("economy", r"рубл|юан|\bдоллар\b|\bевро\b|торговл|trade", 1),
    # --- Технологии -------------------------------------------------------
    ("tech", r"смартфон|планшет|ноутбук|гаджет|наушник|smartphone|tablet|laptop|gadget", 2),
    (
        "tech",
        r"процессор|чип\w*|видеокарт|полупроводник|\bchip\w*\b|processor|semiconductor|\bgpu\b",
        2,
    ),
    ("tech", r"телеком|\b5g\b|\b6g\b|оператор связи|telecom", 2),
    (
        "tech",
        r"ии-модел|\bии\b|нейросет|генеративн\w*\s+модел|\bllm\b|"
        r"искусственн\w*\s+интеллект|\bai\b|artificial intelligence",
        2,
    ),
    ("tech", r"робот|robot", 2),
    ("tech", r"квантов|криптограф|шифрован", 2),
    (
        "tech",
        r"спутник|satellite|космическ|spacecraft|rocket|ракет|марс|луна|spacex",
        1,
    ),
    (
        "tech",
        r"samsung|xiaomi|galaxy|pixel|oneplus|oppo|vivo|nubia|realme|honor|"
        r"huawei|motorola|tecno|infinix|iqoo|nothing phone",
        1,
    ),
    ("tech", r"specs|unveiled|pre-order|launch|display|screen|camera", 1),
)

#: Правила, которые учитываются только в заголовке.
#:
#: Платформы и компании (Apple, Google, Windows) слишком часто упоминаются
#: в описаниях нейтральных новостей: политический материал с упоминанием
#: Google в summary не должен становиться «технологией».
_TITLE_ONLY_RULES: tuple[tuple[str, str, int], ...] = (
    ("tech", r"android|\bios\b|windows|iphone|ipad|apple|google|microsoft", 1),
)

_COMPILED: tuple[tuple[str, re.Pattern[str], int], ...] = tuple(
    (topic, re.compile(pattern), weight) for topic, pattern, weight in _RULES
)

_TITLE_ONLY_COMPILED: tuple[tuple[str, re.Pattern[str], int], ...] = tuple(
    (topic, re.compile(pattern), weight)
    for topic, pattern, weight in _TITLE_ONLY_RULES
)

#: Признак «добычи» — усиливает нефтегаз, только если рядом есть нефть/газ.
_PRODUCTION_RE = re.compile(r"добыч|production")
_OIL_GAS_WORD_RE = re.compile(r"нефт|\boil\b|газ(?!ет)|\bgas\b")

#: Батареи: тема зависит от контекста (телефон, автомобиль, накопитель).
_BATTERY_RE = re.compile(r"батаре|аккумулятор|battery")
_PHONE_RE = re.compile(
    r"смартфон|телефон|ноутбук|планшет|phone|tablet|laptop|наушник"
)
_VEHICLE_RE = re.compile(r"электромобил|автомобил|\bcar\b|vehicle|\bev\b")
_STORAGE_RE = re.compile(
    r"накоплен|хранени\w*\s+энерги|электросет|промышленн|energy storage|grid storage"
)


@dataclass(frozen=True, slots=True)
class TopicHint:
    """Результат классификации одной публикации.

    Атрибуты:
        topic: Тема из :data:`TOPICS`; ``other`` для ``unknown``.
        confidence: ``confident``, ``uncertain`` или ``unknown``.
        score: Балл лучшей категории.
        second_score: Балл второй категории (для оценки отрыва).
        matched: Темы, у которых были содержательные совпадения.
    """

    topic: str
    confidence: str
    score: int
    second_score: int
    matched: tuple[str, ...] = ()

    @property
    def low_confidence(self) -> bool:
        """``True`` только для ``uncertain``: тема есть, но она не уверенная.

        Для ``unknown`` темы нет вовсе, поэтому флаг не выставляется.
        """
        return self.confidence == "uncertain"


def _normalize(text: str | None) -> str:
    """Привести текст к нижнему регистру и убрать ``ё``."""
    return (text or "").lower().replace("ё", "е")


def _score(title: str, summary: str) -> tuple[Counter[str], int]:
    """Посчитать баллы по категориям и число содержательных совпадений."""
    title_text = _normalize(title)
    body_text = _normalize(summary)[:SUMMARY_CHARS]
    text = f"{title_text} {body_text}"

    scores: Counter[str] = Counter()
    for topic, pattern, weight in _COMPILED:
        if pattern.search(title_text):
            scores[topic] += weight * _TITLE_WEIGHT
        if pattern.search(body_text):
            scores[topic] += weight

    for topic, pattern, weight in _TITLE_ONLY_COMPILED:
        if pattern.search(title_text):
            scores[topic] += weight * _TITLE_WEIGHT

    # «Добыча газа/нефти» — нефтегаз; «добыча» сама по себе ничего не значит.
    if _PRODUCTION_RE.search(text) and _OIL_GAS_WORD_RE.search(text):
        scores["oil_gas"] += 2

    # Батареи: по умолчанию это технология, автомобиль и накопитель
    # переопределяют тему по контексту.
    if _BATTERY_RE.search(text):
        scores["tech"] += 2
        scores["auto"] += 1
        if _PHONE_RE.search(text):
            scores["tech"] += 3
        if _VEHICLE_RE.search(text):
            scores["auto"] += 3
        if _STORAGE_RE.search(text):
            scores["energy"] += 3

    meaningful = sum(1 for topic in scores if scores[topic] > 0)
    return scores, meaningful


def _rank(scores: Counter[str]) -> list[tuple[str, int]]:
    """Отсортировать категории по баллу, затем по приоритету."""
    return sorted(
        ((topic, score) for topic, score in scores.items() if score > 0),
        key=lambda item: (item[1], -_PRIORITY.index(item[0])),
        reverse=True,
    )


def classify_text(title: str, summary: str | None = "") -> TopicHint:
    """Классифицировать текст без привязки к публикации.

    Аргументы:
        title: Заголовок.
        summary: Описание (учитываются первые :data:`SUMMARY_CHARS` символов).

    Возвращает:
        :class:`TopicHint` с темой и уровнем уверенности.
    """
    scores, _ = _score(title, summary or "")
    ranked = _rank(scores)
    if not ranked:
        return TopicHint("other", "unknown", 0, 0, ())

    best_topic, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0
    matched = tuple(topic for topic, _score_value in ranked)

    if best_score >= CONFIDENT_SCORE and best_score - second_score >= CONFIDENT_MARGIN:
        return TopicHint(best_topic, "confident", best_score, second_score, matched)
    return TopicHint(best_topic, "uncertain", best_score, second_score, matched)


def classify_publication(publication: Publication) -> TopicHint:
    """Классифицировать публикацию по заголовку и описанию.

    Темы источника (``publication.topics``) намеренно не учитываются:
    именно они приводили к тому, что автомобильные и энергетические новости
    попадали в нефтегазовую категорию.
    """
    return classify_text(publication.title, publication.summary)
