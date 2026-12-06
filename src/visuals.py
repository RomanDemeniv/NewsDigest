"""Компоненты визуализации данных выпуска (пакет 4.4).

Модуль превращает **уже существующие структурированные данные** выпуска в
описания графиков, которые шаблоны Jekyll рисуют на CSS и SVG. Он не читает
тексты материалов и не извлекает числа из прозы: источником значения может
быть только типизированное поле (счётчик, фактор S, дата публикации,
этап проекта, явно переданный ряд).

Почему это важно. Выпуск содержит «ключевые цифры» обычными строками вида
``3,2% — прогноз роста мировой экономики``. Такая строка не является рядом:
в ней смешаны значение, единица, период и модальность, а соседние строки
относятся к разным объектам. Построить по ним корректный график нельзя,
поэтому интерфейс показывает их обычным числовым блоком, а не диаграммой.
График появляется только там, где данные однозначно сопоставимы: одинаковые
единицы, одинаковая шкала, известный знаменатель.

Каждый график несёт признак основания (:data:`BASIS_LABELS`): факт, оценка,
прогноз или целевой показатель. Интерфейс обязан показывать его рядом с
графиком: диаграмма не должна превращать прогноз в измерение.

Модуль не обращается к сети, файлам и модели и не знает про HTML: геометрия
считается здесь, разметка собирается шаблонами.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any, Iterable, Mapping, Sequence

from .themes import TOPIC_LABELS

__all__ = [
    "BASIS_ESTIMATE",
    "BASIS_FACT",
    "BASIS_FORECAST",
    "BASIS_LABELS",
    "BASIS_TARGET",
    "FACTOR_LABELS",
    "KIND_COMPARISON",
    "KIND_INDICATORS",
    "KIND_SERIES",
    "KIND_SHARE",
    "KIND_STEPS",
    "STEP_STATE_LABELS",
    "VISUALS_SCHEMA",
    "build_issue_visuals",
    "comparison",
    "indicators",
    "material_visuals",
    "series",
    "share",
    "steps",
]

#: Версия структуры графиков во front matter.
VISUALS_SCHEMA = 1

KIND_INDICATORS = "indicators"
KIND_COMPARISON = "comparison"
KIND_SHARE = "share"
KIND_SERIES = "series"
KIND_STEPS = "steps"

#: Основание величины. Разделение обязательно: факт, оценка, прогноз и цель
#: отвечают на разные вопросы, и смешивать их на одной шкале нельзя.
BASIS_FACT = "fact"
BASIS_ESTIMATE = "estimate"
BASIS_FORECAST = "forecast"
BASIS_TARGET = "target"

BASIS_LABELS: dict[str, str] = {
    BASIS_FACT: "факт",
    BASIS_ESTIMATE: "оценка",
    BASIS_FORECAST: "прогноз",
    BASIS_TARGET: "целевой показатель",
}

#: Факторы значимости S (EDITORIAL_POLICY.md, 16.2.2). Подписи повторяют
#: политику: интерфейс не вводит собственных терминов.
FACTOR_LABELS: dict[str, str] = {
    "scale": "Масштаб последствий",
    "relevance": "Персональная релевантность",
    "economics": "Экономическая значимость",
    "novelty": "Новизна изменения",
    "long_term": "Долгосрочное влияние",
}

#: Порядок факторов — как в политике, а не как пришло из словаря.
_FACTOR_ORDER: tuple[str, ...] = (
    "scale",
    "relevance",
    "economics",
    "novelty",
    "long_term",
)

#: Состояние этапа проекта. Нейтральные подписи: «выполнено», «в работе»,
#: «запланировано». Отдельного «просрочено» нет — данных для него нет.
STEP_STATE_LABELS: dict[str, str] = {
    "done": "выполнено",
    "current": "в работе",
    "planned": "запланировано",
}

#: Шкала SVG для временного ряда: координаты считаются в единицах viewBox,
#: поэтому шаблон не выполняет арифметику.
_SERIES_WIDTH = 100.0
_SERIES_HEIGHT = 40.0
_SERIES_TOP = 4.0
_SERIES_BASELINE = 36.0

#: Минимумы, ниже которых график не строится: две точки — не ряд, одна
#: доля — не структура.
_MIN_SERIES_POINTS = 3
_MIN_SHARE_ITEMS = 2
_MIN_COMPARISON_ROWS = 2
_MIN_STEPS = 2

#: Длиннее этого временной ряд не строится: окно выпуска — сутки-двое, а
#: широкий разброс дат говорит об охвате сбора, а не о динамике.
_MAX_SERIES_DAYS = 45


def _number(value: Any) -> float | None:
    """Конечное число из значения; ``bool`` числом не считается."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


def _display(value: float) -> str:
    """Число для чтения: целое без дробной части, дробное — с запятой."""
    if value == int(value):
        return str(int(value))
    return f"{value:.1f}".replace(".", ",")


def _percent(value: float, total: float) -> float:
    """Доля в процентах с одним знаком; знаменатель должен быть положительным."""
    if total <= 0:
        raise ValueError("знаменатель доли должен быть положительным")
    return round(value / total * 100, 1)


def _basis(basis: Any) -> str:
    """Проверенное основание величины."""
    value = basis if isinstance(basis, str) else BASIS_FACT
    return value if value in BASIS_LABELS else BASIS_FACT


def _text(value: Any) -> str:
    """Непустая строка без пробелов по краям."""
    return value.strip() if isinstance(value, str) else ""


def indicators(items: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Крупные числовые показатели.

    Каждый показатель обязан иметь числовое значение и подпись: строка без
    пары «что / сколько» — это текст, а не индикатор.
    """
    result: list[dict[str, Any]] = []
    for item in items or ():
        if not isinstance(item, Mapping):
            continue
        value = _number(item.get("value"))
        label = _text(item.get("label"))
        if value is None or not label:
            continue
        entry: dict[str, Any] = {
            "label": label,
            "value": value if value != int(value) else int(value),
            "display": _display(value),
            "basis": _basis(item.get("basis")),
        }
        unit = _text(item.get("unit"))
        if unit:
            entry["unit"] = unit
        note = _text(item.get("note"))
        if note:
            entry["note"] = note
        result.append(entry)
    if not result:
        raise ValueError("для индикаторов нет ни одного значения с подписью")
    return {"kind": KIND_INDICATORS, "schema": VISUALS_SCHEMA, "items": result}


def comparison(
    title: str,
    rows: Iterable[Mapping[str, Any]],
    *,
    unit: str = "",
    basis: str = BASIS_ESTIMATE,
    note: str = "",
    max_value: float | None = None,
    chart_id: str = "",
) -> dict[str, Any] | None:
    """Сравнение величин по одной шкале.

    Требование к данным: одна и та же шкала и единица у всех строк. Если
    ``max_value`` не задан, шкалой считается наибольшее значение.

    Возвращает ``None``, если сопоставимых строк меньше двух: одиночное
    значение — числовой блок, а не сравнение.
    """
    prepared: list[tuple[str, float]] = []
    for row in rows or ():
        if not isinstance(row, Mapping):
            continue
        value = _number(row.get("value"))
        label = _text(row.get("label"))
        if value is None or not label:
            continue
        prepared.append((label, value))
    if len(prepared) < _MIN_COMPARISON_ROWS:
        return None

    scale = _number(max_value) if max_value is not None else max(
        value for _label, value in prepared
    )
    if scale is None or scale <= 0:
        return None
    if any(value < 0 for _label, value in prepared):
        # Отрицательные значения на одной шкале с положительными требуют
        # отдельной геометрии с нулём; такой график здесь не рисуется.
        return None

    if any(value > scale for _label, value in prepared):
        # Значение выше объявленной шкалы означает противоречивые данные:
        # обрезать его нельзя (график соврёт), расширять шкалу — тоже
        # (сломается сравнение с соседними карточками). Такой график не
        # строится.
        return None

    entries: list[dict[str, Any]] = []
    for label, value in prepared:
        percent = _percent(value, scale)
        entries.append(
            {
                "label": label,
                "value": value if value != int(value) else int(value),
                "display": _display(value),
                "percent": percent,
                "percent_display": _display(percent),
            }
        )

    chart: dict[str, Any] = {
        "kind": KIND_COMPARISON,
        "schema": VISUALS_SCHEMA,
        "title": _text(title),
        "basis": _basis(basis),
        "basis_label": BASIS_LABELS[_basis(basis)],
        "max_value": scale if scale != int(scale) else int(scale),
        "rows": entries,
    }
    if unit:
        chart["unit"] = unit
    if note:
        chart["note"] = note
    if chart_id:
        chart["id"] = chart_id
    return chart


def share(
    title: str,
    items: Iterable[Mapping[str, Any]],
    *,
    unit: str = "",
    basis: str = BASIS_FACT,
    note: str = "",
    chart_id: str = "",
) -> dict[str, Any] | None:
    """Структура и доли одного целого.

    Все элементы относятся к одному набору и в сумме дают целое, поэтому
    знаменатель — сумма значений. Нулевые элементы отбрасываются: сегмент
    нулевой ширины нечитаем, а в легенде он занимал бы место.
    """
    prepared: list[tuple[str, str, float]] = []
    for item in items or ():
        if not isinstance(item, Mapping):
            continue
        value = _number(item.get("value"))
        label = _text(item.get("label"))
        if value is None or value <= 0 or not label:
            continue
        prepared.append((_text(item.get("id")), label, value))
    if len(prepared) < _MIN_SHARE_ITEMS:
        return None

    total = sum(value for _id, _label, value in prepared)
    segments: list[dict[str, Any]] = []
    for item_id, label, value in prepared:
        percent = _percent(value, total)
        segment: dict[str, Any] = {
            "label": label,
            "value": value if value != int(value) else int(value),
            "display": _display(value),
            "percent": percent,
            "percent_display": _display(percent),
        }
        if item_id:
            segment["id"] = item_id
        segments.append(segment)

    chart: dict[str, Any] = {
        "kind": KIND_SHARE,
        "schema": VISUALS_SCHEMA,
        "title": _text(title),
        "basis": _basis(basis),
        "basis_label": BASIS_LABELS[_basis(basis)],
        "total": total if total != int(total) else int(total),
        "segments": segments,
    }
    if unit:
        chart["unit"] = unit
    if note:
        chart["note"] = note
    if chart_id:
        chart["id"] = chart_id
    return chart


def series(
    title: str,
    points: Iterable[Mapping[str, Any]],
    *,
    unit: str = "",
    basis: str = BASIS_FACT,
    note: str = "",
    chart_id: str = "",
) -> dict[str, Any] | None:
    """Временной ряд: значения в последовательные моменты времени.

    Требование к данным: одинаковый шаг смысла (день, квартал, год) и
    одинаковые единицы. Координаты считаются здесь, шаблон только рисует:
    так геометрия проверяется тестом, а не глазами.

    Возвращает ``None``, если точек меньше трёх: две точки — отрезок между
    двумя фактами, а не тенденция.
    """
    prepared: list[tuple[str, float]] = []
    for point in points or ():
        if not isinstance(point, Mapping):
            continue
        value = _number(point.get("value"))
        label = _text(point.get("label"))
        if value is None or value < 0 or not label:
            continue
        prepared.append((label, value))
    if len(prepared) < _MIN_SERIES_POINTS:
        return None

    top = max(value for _label, value in prepared)
    if top <= 0:
        # Все значения нулевые: ряд нечего показывать, масштаб не определён.
        return None

    step = _SERIES_WIDTH / (len(prepared) - 1)
    share_of_height = _SERIES_BASELINE - _SERIES_TOP
    coordinates: list[dict[str, Any]] = []
    for index, (label, value) in enumerate(prepared):
        x = round(index * step, 1)
        y = round(_SERIES_BASELINE - (value / top) * share_of_height, 1)
        coordinates.append(
            {
                "label": label,
                "value": value if value != int(value) else int(value),
                "display": _display(value),
                "x": x,
                "y": y,
            }
        )

    polyline = " ".join(f"{point['x']},{point['y']}" for point in coordinates)
    area = (
        f"0,{_SERIES_BASELINE} "
        f"{polyline} "
        f"{_SERIES_WIDTH},{_SERIES_BASELINE}"
    )

    chart: dict[str, Any] = {
        "kind": KIND_SERIES,
        "schema": VISUALS_SCHEMA,
        "title": _text(title),
        "basis": _basis(basis),
        "basis_label": BASIS_LABELS[_basis(basis)],
        "max_value": top if top != int(top) else int(top),
        "baseline": _SERIES_BASELINE,
        "polyline": polyline,
        "area": area,
        "points": coordinates,
    }
    if unit:
        chart["unit"] = unit
    if note:
        chart["note"] = note
    if chart_id:
        chart["id"] = chart_id
    return chart


def steps(
    title: str,
    items: Iterable[Mapping[str, Any]],
    *,
    basis: str = BASIS_FACT,
    note: str = "",
    chart_id: str = "",
) -> dict[str, Any] | None:
    """Этапы реализации проекта.

    Требование к данным: последовательность этапов с известным состоянием.
    Порядок задаёт вызывающий код (он знает проект), модуль его сохраняет.
    Неизвестное состояние не выдумывается: этап показывается без подписи
    состояния, а не как «запланированный».
    """
    prepared: list[dict[str, Any]] = []
    for item in items or ():
        if not isinstance(item, Mapping):
            continue
        label = _text(item.get("label"))
        if not label:
            continue
        state = _text(item.get("state"))
        entry: dict[str, Any] = {
            "label": label,
            "state": state if state in STEP_STATE_LABELS else "unknown",
            "state_label": STEP_STATE_LABELS.get(state, ""),
        }
        date = _text(item.get("date"))
        if date:
            entry["date"] = date
        date_display = _text(item.get("date_display"))
        if date_display:
            entry["date_display"] = date_display
        entry_note = _text(item.get("note"))
        if entry_note:
            entry["note"] = entry_note
        prepared.append(entry)
    if len(prepared) < _MIN_STEPS:
        return None

    chart: dict[str, Any] = {
        "kind": KIND_STEPS,
        "schema": VISUALS_SCHEMA,
        "title": _text(title),
        "basis": _basis(basis),
        "basis_label": BASIS_LABELS[_basis(basis)],
        "steps": prepared,
    }
    if note:
        chart["note"] = note
    if chart_id:
        chart["id"] = chart_id
    return chart


def _attr(obj: Any, name: str, default: Any = None) -> Any:
    """Поле объекта или ключ словаря — как в :mod:`src.publishing_metadata`."""
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _indicator(label: str, value: float, note: str) -> dict[str, Any]:
    """Показатель для крупного числового блока: число всегда числом."""
    entry: dict[str, Any] = {
        "label": label,
        "value": value if value != int(value) else int(value),
        "display": _display(value),
        "basis": BASIS_FACT,
    }
    if note:
        entry["note"] = note
    return entry


def _factor_rows(factors: Any) -> list[dict[str, Any]]:
    """Пять факторов S с известным значением 1–5."""
    rows: list[dict[str, Any]] = []
    if not isinstance(factors, (Mapping,)) and not hasattr(factors, "scale"):
        return rows
    for name in _FACTOR_ORDER:
        value = _number(_attr(factors, name))
        if value is None or not 1 <= value <= 5:
            continue
        rows.append({"label": FACTOR_LABELS[name], "value": int(value)})
    return rows


def material_visuals(material: Any) -> list[dict[str, Any]]:
    """Графики одного материала: этапы проекта и профиль значимости.

    Ключевые цифры материала сюда не попадают: это строки, а не ряд.
    Ошибка в данных не ломает карточку — график просто не строится.
    """
    charts: list[dict[str, Any]] = []
    event_id = _text(_attr(material, "event_id"))
    # Идентификаторы графиков уникальны в пределах страницы: одинаковый
    # `viz-factors` у каждой карточки ломал бы якоря и HTML.
    prefix = f"{event_id}-" if event_id else ""

    stages = _attr(material, "stages")
    if stages:
        try:
            chart = steps(
                "Этапы реализации",
                stages,
                basis=_attr(material, "stages_basis") or BASIS_FACT,
                note=(
                    "Последовательность этапов проекта по данным материала. "
                    "Состояние этапа указано источником, а не вычислено "
                    "интерфейсом."
                ),
                chart_id=f"{prefix}steps",
            )
        except (TypeError, ValueError):
            chart = None
        if chart:
            charts.append(chart)

    rows = _factor_rows(_attr(material, "factors"))
    if len(rows) >= _MIN_COMPARISON_ROWS:
        try:
            chart = comparison(
                "Профиль значимости",
                rows,
                basis=BASIS_ESTIMATE,
                note=(
                    "Оценка редакции по пяти факторам S "
                    "(EDITORIAL_POLICY.md, 16.2.2), шкала 1–5. Это суждение, "
                    "а не измерение."
                ),
                max_value=5,
                chart_id=f"{prefix}factors",
            )
        except (TypeError, ValueError):
            chart = None
        if chart:
            charts.append(chart)

    return charts


def _day(value: Any) -> str | None:
    """Дата публикации как ``YYYY-MM-DD`` из строки с датой или отметкой времени."""
    text = _text(value)
    if len(text) < 10:
        return None
    head = text[:10]
    if head[4] != "-" or head[7] != "-":
        return None
    if not (head[:4].isdigit() and head[5:7].isdigit() and head[8:10].isdigit()):
        return None
    return head


def _source_dates(
    materials: Sequence[Any],
    registry: Mapping[str, Any],
) -> list[tuple[str, int]]:
    """Сколько уникальных источников опубликовано в каждую дату окна.

    Возвращает непрерывный календарь от самой ранней до самой поздней даты
    публикации: пропущенный день — это ноль источников, а не отсутствие
    шкалы времени. Слишком длинное окно (больше :data:`_MAX_SERIES_DAYS`
    дней) не превращается в ряд: такая выборка говорит об охвате сбора, а не
    о динамике.
    """
    seen: dict[str, str] = {}
    for material in materials:
        for source_id in _attr(material, "source_ids") or ():
            if not isinstance(source_id, str) or source_id in seen:
                continue
            source = registry.get(source_id)
            if source is None:
                continue
            day = _day(_attr(source, "date"))
            if day:
                seen[source_id] = day
    if not seen:
        return []

    counts: dict[str, int] = {}
    for day in seen.values():
        counts[day] = counts.get(day, 0) + 1

    first = date.fromisoformat(min(counts))
    last = date.fromisoformat(max(counts))
    span = (last - first).days + 1
    if span > _MAX_SERIES_DAYS:
        return []
    result: list[tuple[str, int]] = []
    for offset in range(span):
        day = (first + timedelta(days=offset)).isoformat()
        result.append((day, counts.get(day, 0)))
    return result



def build_issue_visuals(
    *,
    directions: Sequence[Mapping[str, Any]] | None,
    stats: Mapping[str, Any] | None,
    materials: Sequence[Any],
    registry: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Графики выпуска из его собственных структурированных данных.

    Возвращает ``None``, если строить нечего: шаблон тогда не выводит ни
    одного блока визуализации и не оставляет пустых мест.
    """
    charts: list[dict[str, Any]] = []
    direction_rows: list[dict[str, Any]] = []
    primary_rows: list[dict[str, Any]] = []
    for item in directions or ():
        count = _number(_attr(item, "count"))
        if count is None or count < 0:
            continue
        code = _text(_attr(item, "id"))
        direction_rows.append(
            {
                "id": code,
                "label": TOPIC_LABELS.get(code, code),
                "value": count,
            }
        )
        primary = _number(_attr(item, "primary_count"))
        primary_rows.append(
            {
                "id": code,
                "label": TOPIC_LABELS.get(code, code),
                "value": count if primary is None else primary,
            }
        )
    nonzero = [row for row in direction_rows if row["value"] > 0]
    primary_nonzero = [row for row in primary_rows if row["value"] > 0]

    indicator_items: list[dict[str, Any]] = []
    materials_total = _number(_attr(stats, "materials")) or 0
    sources_total = _number(_attr(stats, "sources")) or 0
    if materials_total > 0:
        indicator_items.append(
            _indicator(
                "Материалы выпуска",
                materials_total,
                "допущены редакционным отбором",
            )
        )
    if sources_total > 0:
        indicator_items.append(
            _indicator(
                "Источники",
                sources_total,
                "уникальные страницы доказательной базы",
            )
        )
    if nonzero:
        indicator_items.append(
            _indicator(
                "Направления",
                len(nonzero),
                f"из {len(direction_rows) or 8}",
            )
        )
    if len(primary_nonzero) >= _MIN_SHARE_ITEMS:
        try:
            chart = share(
                "Материалы по основному направлению",
                [
                    {"id": row["id"], "label": row["label"], "value": row["value"]}
                    for row in primary_nonzero
                ],
                unit="материал",
                basis=BASIS_FACT,
                note=(
                    "Распределение материалов выпуска по основному направлению "
                    "мониторинга. Каждый материал учитывается один раз; "
                    "дополнительные тематические метки видны в навигации. "
                    "Материалы без направления в доли не входят."
                ),
                chart_id="materials-by-direction",
            )
        except (TypeError, ValueError):
            chart = None
        if chart:
            charts.append(chart)

    dates = _source_dates(materials, registry)
    if len(dates) >= _MIN_SERIES_POINTS:
        try:
            chart = series(
                "Источники по датам публикации",
                [
                    {
                        "label": f"{date[8:10]}.{date[5:7]}",
                        "value": count,
                    }
                    for date, count in dates
                ],
                unit="источник",
                basis=BASIS_FACT,
                note=(
                    "Сколько страниц доказательной базы выпуска опубликовано "
                    "в каждый день окна. Дни без источников показаны нулём; "
                    "это характеристика охвата сбора и публикаций, а не "
                    "динамика самого события."
                ),
                chart_id="sources-by-date",
            )
        except (TypeError, ValueError):
            chart = None
        if chart:
            charts.append(chart)

    if not charts and not indicator_items:
        return None

    result: dict[str, Any] = {"schema": VISUALS_SCHEMA}
    if indicator_items:
        result["indicators"] = indicator_items
    if charts:
        result["charts"] = charts
    return result
