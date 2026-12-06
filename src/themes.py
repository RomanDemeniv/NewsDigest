"""Тематическая матрица NewsDigest: восемь направлений и старые коды.

EDITORIAL_POLICY.md (5.1) задаёт восемь направлений мониторинга::

    oil_gas, economy_ru, economy_global, energy,
    tech, gadgets, auto, gaming

До перехода на эту схему выпуск жил с пятью кодами (``oil_gas``, ``economy``,
``energy``, ``tech``, ``auto``). Старые архивы, пулы публикаций и тесты
содержат именно их, поэтому модуль хранит обе схемы рядом:

* :data:`TOPIC_CODES` — новая схема, единственная, которую порождает
  классификатор и конфигурация;
* :data:`LEGACY_TOPICS` — старая схема, которая читается, но не пишется;
* :data:`LEGACY_ALIASES` — во что раскрывается старый код при чтении.

Раскрытие неоднозначных кодов намеренно не выдумывает ответ: ``economy``
покрывает и российскую, и мировую экономику, а ``tech`` — технологии,
потребительскую электронику и игровую индустрию. Поэтому :func:`directions`
возвращает *все* возможные новые направления, а выбор делает вызывающий код
по содержанию материала. Утилита :func:`primary_direction` нужна только для
отображения и совместимости: это первое направление старого кода, а не
доказанное соответствие.

Модуль не обращается к сети и не читает файлы.
"""

from __future__ import annotations

from typing import Iterable

__all__ = [
    "LEGACY_ALIASES",
    "LEGACY_LABELS",
    "LEGACY_TOPICS",
    "NEW_TO_LEGACY",
    "OTHER_TOPIC",
    "TOPIC_CODES",
    "TOPIC_LABELS",
    "directions",
    "ensure_directions",
    "is_known_topic",
    "is_legacy_topic",
    "is_new_topic",
    "label_for",
    "primary_direction",
]

#: Новая схема направлений в порядке EDITORIAL_POLICY.md (5.1).
TOPIC_CODES: tuple[str, ...] = (
    "oil_gas",
    "economy_ru",
    "economy_global",
    "energy",
    "tech",
    "gadgets",
    "auto",
    "gaming",
)

#: Код «вне матрицы»: содержательного тематического сигнала нет.
OTHER_TOPIC = "other"

#: Человеческие названия новых направлений (как в политике, 5.1).
TOPIC_LABELS: dict[str, str] = {
    "oil_gas": "Нефть и газ",
    "economy_ru": "Экономика России",
    "economy_global": "Мировая экономика",
    "energy": "Энергетика",
    "tech": "Технологии и ИИ",
    "gadgets": "Потребительская электроника",
    "auto": "Автомобили и автотехнологии",
    "gaming": "Игровая индустрия и устройства",
    OTHER_TOPIC: "Прочее",
}

#: Старые коды из архивов и пулов до перехода на восемь направлений.
LEGACY_TOPICS: tuple[str, ...] = (
    "oil_gas",
    "economy",
    "energy",
    "tech",
    "auto",
)

#: Названия старых кодов для отображения архивных выпусков.
LEGACY_LABELS: dict[str, str] = {
    "oil_gas": "Нефть и газ",
    "economy": "Экономика",
    "energy": "Энергетика",
    "tech": "Технологии",
    "auto": "Автомобили",
}

#: Во что раскрывается сохранённый код при чтении.
#:
#: Однозначные коды раскрываются в себя, неоднозначные — во все направления,
#: которые они покрывали. Порядок соответствует :data:`TOPIC_CODES`.
LEGACY_ALIASES: dict[str, tuple[str, ...]] = {
    "oil_gas": ("oil_gas",),
    "economy": ("economy_ru", "economy_global"),
    "energy": ("energy",),
    "tech": ("tech", "gadgets", "gaming"),
    "auto": ("auto",),
}

#: Обратное соответствие для совместимости со старой схемой.
#:
#: Новый код переводится в тот старый код, который его покрывал. Это
#: отображение «многие к одному»: ``economy_ru`` и ``economy_global`` дают
#: ``economy``, а ``gadgets`` и ``gaming`` — ``tech``.
NEW_TO_LEGACY: dict[str, str] = {
    "oil_gas": "oil_gas",
    "economy_ru": "economy",
    "economy_global": "economy",
    "energy": "energy",
    "tech": "tech",
    "gadgets": "tech",
    "auto": "auto",
    "gaming": "tech",
}

#: Индекс порядка направлений — используется при сортировке.
_ORDER: dict[str, int] = {code: index for index, code in enumerate(TOPIC_CODES)}


def _clean(value: object) -> str | None:
    """Привести код к нижнему регистру; ``None`` для не-строк."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower()
    return cleaned or None


def is_new_topic(value: object) -> bool:
    """Является ли значение кодом новой схемы."""
    return _clean(value) in _ORDER


def is_legacy_topic(value: object) -> bool:
    """Является ли значение старым кодом схемы до перехода."""
    cleaned = _clean(value)
    return cleaned in LEGACY_ALIASES and cleaned not in _ORDER


def is_known_topic(value: object) -> bool:
    """Код известен схеме: новый, старый или ``other``."""
    cleaned = _clean(value)
    return cleaned == OTHER_TOPIC or cleaned in _ORDER or cleaned in LEGACY_ALIASES


def directions(value: object) -> tuple[str, ...]:
    """Новые направления, которые покрывает сохранённый код.

    Для нового кода — он сам; для старого — все покрытые направления; для
    ``other``, пустого и неизвестного значения — пустой кортеж. Результат
    упорядочен по :data:`TOPIC_CODES` и не содержит повторов.

    Коды, общие для старой и новой схемы (``oil_gas``, ``energy``, ``auto``,
    ``tech``), читаются как новые: ``tech`` — это технологии, а не сразу
    технологии, электроника и игры. Иначе каждая новая публикация попала бы
    в три направления покрытия. Старое широкое значение ``tech``
    раскрывается только там, где код заведомо взят из архива, — через
    :data:`LEGACY_ALIASES` явно.
    """
    cleaned = _clean(value)
    if cleaned in _ORDER:
        return (cleaned,)
    aliases = LEGACY_ALIASES.get(cleaned or "")
    if not aliases:
        return ()
    return tuple(sorted(set(aliases), key=_ORDER.__getitem__))


def primary_direction(value: object) -> str | None:
    """Первое новое направление для сохранённого кода.

    Используется только для отображения и обратной совместимости. Для
    неоднозначного старого кода это не утверждение о содержании материала.
    """
    resolved = directions(value)
    return resolved[0] if resolved else None


def ensure_directions(values: Iterable[str]) -> tuple[str, ...]:
    """Собрать уникальные новые направления из набора сохранённых кодов.

    Неизвестные коды и ``other`` пропускаются: покрытие считается только по
    матрице. Порядок — как в :data:`TOPIC_CODES`.
    """
    collected: set[str] = set()
    for value in values:
        collected.update(directions(value))
    return tuple(code for code in TOPIC_CODES if code in collected)


def label_for(value: object) -> str:
    """Человеческое название нового или старого кода."""
    cleaned = _clean(value)
    if cleaned in TOPIC_LABELS:
        return TOPIC_LABELS[cleaned]
    if cleaned in LEGACY_LABELS:
        return LEGACY_LABELS[cleaned]
    return TOPIC_LABELS[OTHER_TOPIC]
