"""Классификация темы публикации по её содержанию.

Тема определяется по заголовку и описанию (:attr:`Publication.summary`),
а не по темам источника из ``config/sources.yaml``. Это принципиально:
новость Energy Today об электромобилях должна попасть в ``auto``, а не в
``oil_gas`` только потому, что так помечен источник.

Классификатор работает в схеме восьми направлений EDITORIAL_POLICY.md (5.1):
``oil_gas``, ``economy_ru``, ``economy_global``, ``energy``, ``tech``,
``gadgets``, ``auto``, ``gaming``. ``other`` означает отсутствие
содержательного сигнала.

Два различения, ради которых правила разделены:

* ``economy_ru`` и ``economy_global``. Общие макроэкономические слова
  (инфляция, ставка, ВВП) сами по себе дают ``economy_global``; российский
  контекст (Банк России, рубль, Мосбиржа, Минфин) переводит материал в
  ``economy_ru``. Это правило по контексту, а не по одному слову.
* ``tech`` и ``gadgets``. Чипы, ИИ, облака, платформы — технологии;
  смартфоны, планшеты, ноутбуки, наушники, часы и их анонсы —
  потребительская электроника. Упоминание компании само по себе не делает
  новость устройством: «Суд обязал Apple выплатить штраф» остаётся ``tech``.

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
from .themes import OTHER_TOPIC, TOPIC_CODES

__all__ = [
    "CONFIDENT_MARGIN",
    "CONFIDENT_SCORE",
    "TOPICS",
    "TopicHint",
    "classify_publication",
    "classify_text",
]

#: Все допустимые темы. ``other`` — отсутствие содержательного сигнала.
TOPICS: tuple[str, ...] = TOPIC_CODES + (OTHER_TOPIC,)

#: Минимальный балл для уверенной классификации.
CONFIDENT_SCORE = 4

#: Минимальный отрыв от второй категории для уверенной классификации.
CONFIDENT_MARGIN = 2

#: Сколько символов описания учитывать (как и в промпте аналитики).
SUMMARY_CHARS = 600

#: Порядок разрешения ничьих: при равенстве баллов выигрывает тема выше.
#:
#: Специфичные направления стоят раньше общих: устройство в руках читателя
#: важнее отрасли, из которой оно выросло.
_PRIORITY = (
    "auto",
    "gaming",
    "gadgets",
    "energy",
    "oil_gas",
    "economy_ru",
    "economy_global",
    "tech",
    "other",
)

#: Вес совпадения в заголовке умножается на этот коэффициент.
_TITLE_WEIGHT = 2

#: Пары (тема, регулярное выражение, вес совпадения).
_RULES: tuple[tuple[str, str, int], ...] = (
    # --- Автомобили и электромобили -------------------------------------
    ("auto", r"электромобил|электроавтомобил|электрокар|\belectric vehicle\b|\bev\b", 3),
    ("auto", r"гибрид|\bhybrid\b", 2),
    ("auto", r"зарядн\w*\s+станц|зарядн\w*\s+сет|charging station|charging network", 2),
    ("auto", r"кроссовер|седан|хэтчбек|внедорожник|пикап|\bsuv\b|\bsedan\b|\bpickup\b", 2),
    ("auto", r"автопилот|беспилотн\w*\s+автомобил|self-driving|\badas\b|автономн\w*\s+вождени", 2),
    (
        "auto",
        r"автопроизводител|автоконцерн|автомобильн\w*\s+рын|car market|"
        r"vehicle market|automaker",
        1,
    ),
    (
        "auto",
        r"tesla|\bbyd\b|vinfast|rivian|lucid|\bnio\b|toyota|volkswagen|"
        r"\bford\b|\bgm\b|honda|hyundai|\bkia\b|\bbmw\b|mercedes|stellantis|"
        r"renault|nissan",
        2,
    ),
    ("auto", r"\bдвс\b|двигател\w*\s+внутреннего|internal combustion", 2),
    # --- Электроэнергетика, генерация, энергополитика --------------------
    ("energy", r"аэс|атомн\w*\s+(?:электро)?станц|реактор|энергоблок|nuclear|reactor", 3),
    (
        "energy",
        r"электроэнерг|электросет|энергосистем|энергоснабж|power grid|electricity|grid operator",
        3,
    ),
    (
        "energy",
        r"виэ|солнечн\w*\s+генерац|ветров\w*\s+(?:генерац|электростанц)|"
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
    # --- Экономика России ------------------------------------------------
    (
        "economy_ru",
        r"банк россии|центробанк|\bцб\b|\bцб рф\b|брикс|минфин|росстат|мосбирж|"
        r"рубл|ввп россии|инфляц\w*\s+в\s+россии|"
        r"российск\w*\s+(?:экономик|рынок|акци|компани|бюджет|банк)",
        3,
    ),
    (
        "economy_ru",
        r"сбербанк|\bсбер\b|втб|газпромбанк|роснефт|лукойл|норникел|новатэк|"
        r"яндекс|\bozon\b|тинькофф|т-банк|северсталь",
        1,
    ),
    ("economy_ru", r"санкц\w*\s+(?:против\s+)?росси|антироссийск", 2),
    # --- Мировая экономика -----------------------------------------------
    (
        "economy_global",
        r"\bфрс\b|федеральн\w*\s+резервн|\bfed\b|\becb\b|\bецб\b|"
        r"bank of england|\bboj\b|\bpboc\b|народн\w*\s+банк\s+китая",
        3,
    ),
    (
        "economy_global",
        r"миров\w*\s+экономик|глобальн\w*\s+экономик|еврозон|global economy|"
        r"eurozone|world economy|\boecd\b|\bоэср\b|\bimf\b|\bмвф\b|"
        r"world bank|всемирн\w*\s+банк",
        3,
    ),
    (
        "economy_global",
        r"инфляц|ключев\w*\s+ставк|\bввп\b|рецесс|дефляц|inflation|\bgdp\b|"
        r"recession|монетарн\w*\s+политик|monetary policy",
        2,
    ),
    (
        "economy_global",
        r"\bдоллар\b|\bевро\b|юан|treasur|государственн\w*\s+долг|yield|"
        r"облигац|\bstocks?\b|\bbonds?\b|s&p|nasdaq|dow jones|фондов\w*\s+рын",
        1,
    ),
    # --- Технологии и ИИ --------------------------------------------------
    (
        "tech",
        r"искусственн\w*\s+интеллект|\bии\b|нейросет|\bllm\b|generative ai|"
        r"ии-модел|\bai\b|artificial intelligence",
        2,
    ),
    (
        "tech",
        r"процессор|чип\w*|видеокарт|полупроводник|\bchip\w*\b|processor|"
        r"semiconductor|\bgpu\b|\bcpu\b",
        2,
    ),
    (
        "tech",
        r"облак|cloud|платформ|platform|софт|software|кибербезопасн|"
        r"cybersecurity|уязвим|vulnerab",
        2,
    ),
    ("tech", r"телеком|\b5g\b|\b6g\b|оператор связи|telecom", 2),
    ("tech", r"робот|robot|квантов|quantum", 2),
    ("tech", r"дата-центр|data center|сервер|server|суперкомпьютер|supercomputer", 2),
    (
        "tech",
        r"спутник|satellite|космическ|spacecraft|rocket launch|"
        r"ракет\w*-?носител|spacex|марс|луна",
        1,
    ),
    # --- Потребительская электроника --------------------------------------
    (
        "gadgets",
        r"смартфон|планшет|ноутбук|наушник|умн\w*\s+час|смарт-час|"
        r"фитнес-браслет|wearable|smartwatch|smartphone|tablet|laptop|"
        r"earbud|headphone|gadget|гаджет",
        4,
    ),
    (
        "gadgets",
        r"iphone|ipad|galaxy|\bpixel\b|xiaomi|redmi|poco|oneplus|oppo|vivo|"
        r"realme|honor|huawei|motorola|tecno|infinix|iqoo|nothing phone|xperia",
        3,
    ),
    (
        "gadgets",
        r"vr-?гарнитур|очки дополненн|\bvr\b|\bar-очки|augmented reality|"
        r"virtual reality",
        2,
    ),
    ("gadgets", r"экран|дисплей|камер\w*|характеристик|specs|unboxing", 1),
    # --- Игровая индустрия -------------------------------------------------
    (
        "gaming",
        r"видеоигр|игров\w*\s+индустри|консол|playstation|xbox|nintendo|"
        r"steam deck|игров\w*\s+студи|геймплей|gameplay|киберспорт|esports|"
        r"game awards|игров\w*\s+движок|game engine",
        3,
    ),
    (
        "gaming",
        r"flying wild hog|cd projekt|rockstar|ubisoft|electronic arts|\bea\b|"
        r"activision|blizzard|bethesda|fromsoftware|capcom|square enix|"
        r"bandai namco|take-two|riot games|\bvalve\b|epic games|naughty dog|"
        r"insomniac|guerrilla games|playground games|tango gameworks|"
        r"tencent games|microsoft gaming|sony interactive",
        2,
    ),
    (
        "gaming",
        r"\bdlc\b|патч\w*\s+(?:игр|релиз)|релиз\w*\s+игр|"
        r"игров\w*\s+(?:мыш|клавиатур|гарнитур|монитор|ноутбук)|game pass|\bsteam\b",
        2,
    ),
)

#: Правила, которые учитываются только в заголовке.
#:
#: Платформы и компании (Apple, Google, Windows) слишком часто упоминаются
#: в описаниях нейтральных новостей: политический материал с упоминанием
#: Google в summary не должен становиться «технологией». Для
#: потребительской электроники здесь никого нет: её выдают продукты, а не
#: название компании.
_TITLE_ONLY_RULES: tuple[tuple[str, str, int], ...] = (
    (
        "tech",
        r"android|\bios\b|windows|linux|google|microsoft|apple|\bmeta\b|"
        r"amazon|openai|anthropic|nvidia|intel|\bamd\b|tsmc|asml",
        1,
    ),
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

#: Общие макрослова: сами по себе они не говорят, чья это экономика.
_GENERIC_MACRO_RE = re.compile(
    r"инфляц|ключев\w*\s+ставк|\bввп\b|рецесс|дефляц|inflation|\bgdp\b|"
    r"recession|монетарн\w*\s+политик|monetary policy"
)

#: Российский контекст, который переводит общее макрослово в ``economy_ru``.
_RUSSIA_CONTEXT_RE = re.compile(
    r"росси|\bрф\b|рубл|мосбирж|минфин|\bцб\b|банк россии|росстат"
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

    # Общее макрослово в российском контексте — экономика России, а не
    # мировая. Это правило по контексту: без российских маркеров материал
    # остаётся мировым.
    if _GENERIC_MACRO_RE.search(text) and _RUSSIA_CONTEXT_RE.search(text):
        scores["economy_ru"] += 6

    # Батареи: по умолчанию это технология, автомобиль, устройство и
    # накопитель переопределяют тему по контексту.
    if _BATTERY_RE.search(text):
        scores["tech"] += 2
        scores["auto"] += 1
        if _PHONE_RE.search(text):
            scores["gadgets"] += 4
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
        return TopicHint(OTHER_TOPIC, "unknown", 0, 0, ())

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
