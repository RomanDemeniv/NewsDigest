"""Демонстрационная страница компонентов визуализации (пакет 4.4).

Скрипт собирает локальную страницу, на которой видны все пять компонентов:
крупные числовые показатели, сравнение величин, структура и доли, временной
ряд и этапы реализации проекта. Он нужен только для проверки интерфейса:

* данные на странице **условные** и подписаны как демонстрационные;
* страница пишется в ``preview-src/`` — каталог, исключённый из сборки
  Jekyll и из git, поэтому на сайт она не попадает;
* настоящие выпуски собирает ``make_issues.py`` из артефактов 3.4.5.

Зачем отдельная страница: в сохранённом выпуске 3.4.5 нет структурированных
этапов проекта и нет длинного временного ряда, поэтому компоненты «этапы» и
«ряд» иначе остались бы непроверенными в браузере. Проверять их на
вымышленном выпуске, который выглядит как настоящий, нельзя — страница
явно помечена как демонстрация.

Запуск из корня проекта::

    python tools/preview/make_components.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import visuals  # noqa: E402
from src.enrichment import EvidenceSource  # noqa: E402
from src.publishing_metadata import material_metadata  # noqa: E402
from src.themes import TOPIC_CODES  # noqa: E402

OUTPUT = PROJECT_ROOT / "preview-src" / "3.4.5-0-components" / "digest.md"

DEMO_SOURCE_1 = EvidenceSource(
    source_id="demo-source-1",
    url="https://example.org/demo-source-1",
    normalized_url="https://example.org/demo-source-1",
    domain="example.org",
    origin="rss",
    discovery="event_publication",
    title="Демонстрационный источник",
    date="2026-12-04",
    date_precision="day",
    independence_group=None,
    access="read",
    fetch_status="ok",
    failure_kind=None,
    text="демонстрационный текст",
    description="",
    truncated=False,
    limits=(),
    error=None,
    reused=False,
    authority=None,
    tier=3,
    reliability="medium",
)

DEMO_SOURCE_2 = EvidenceSource(
    source_id="demo-source-2",
    url="https://example.net/demo-source-2",
    normalized_url="https://example.net/demo-source-2",
    domain="example.net",
    origin="search",
    discovery="targeted_search",
    title="Второй демонстрационный источник",
    date="2026-12-05",
    date_precision="day",
    independence_group=None,
    access="description_only",
    fetch_status="ok",
    failure_kind=None,
    text="",
    description="демонстрационное описание",
    truncated=False,
    limits=(),
    error=None,
    reused=False,
    authority=2,
    tier=None,
    reliability=None,
)


def _material() -> SimpleNamespace:
    """Материал с этапами проекта и факторами S (данные условные).

    Это объект с теми же полями, что у материала конвейера, плюс ``stages``:
    издательский слой принимает и объект, и словарь, но анонс собирается по
    атрибутам, поэтому демонстрация использует объект.
    """
    return SimpleNamespace(
        event_id="ev-demo-stages",
        title="Демонстрация компонентов: этапы проекта и профиль значимости",
        info_type="confirmed_fact",
        primary_topic="tech",
        facts=(
            SimpleNamespace(
                text="Демонстрационный выпуск: значения условные и не относятся к реальному событию.",
                source_ids=("demo-source-1",),
            ),
        ),
        statements=(),
        analysis=(),
        context="",
        figures=(
            "3 этапа — демонстрационный набор",
            "2 из 3 этапов — состояния «выполнено» и «в работе»",
            "1 этап — запланирован",
        ),
        consequences=(
            "Демонстрационный текст значимости. Он нужен, чтобы проверить "
            "вёрстку карточки, а не чтобы сообщить факт."
        ),
        stages=(
            {"label": "Проектирование", "date": "2026-09-01", "date_display": "01.09.2026", "state": "done"},
            {"label": "Строительство", "date": "2026-12-01", "date_display": "01.12.2026", "state": "current"},
            {"label": "Запуск", "date": "2027-06-01", "date_display": "01.06.2027", "state": "planned"},
        ),
        factors={
            "scale": 4,
            "relevance": 3,
            "economics": 2,
            "novelty": 3,
            "long_term": 4,
        },
        confidence=3,
        c="C-3",
        confidence_rationale="C-3: демонстрационное основание подтверждения.",
        readiness=2,
        r="R-2",
        readiness_rationale="R-2: демонстрационное основание готовности.",
        format="A",
        significance=72,
        significance_basis="recalculated",
        event_date="2026-12-04",
        period=None,
        publication_date="2026-12-05",
        source_ids=("demo-source-1", "demo-source-2"),
        warnings=(),
        personal_relevance="",
        checkpoints=(),
        uncertainty="",
    )


def build() -> str:
    """Собрать front matter демонстрационной страницы."""
    registry = {
        DEMO_SOURCE_1.source_id: DEMO_SOURCE_1,
        DEMO_SOURCE_2.source_id: DEMO_SOURCE_2,
    }
    event = material_metadata(_material(), registry, role="lead")

    indicators = visuals.indicators(
        [
            {"label": "Показатель A", "value": 128, "unit": "шт.", "note": "демонстрационное значение"},
            {"label": "Показатель B", "value": 4.5, "unit": "%", "note": "демонстрационное значение"},
            {"label": "Показатель C", "value": 2027, "note": "демонстрационный год"},
        ]
    )
    share = visuals.share(
        "Демонстрационная структура",
        [
            {"id": "a", "label": "Сегмент A", "value": 45},
            {"id": "b", "label": "Сегмент B", "value": 30},
            {"id": "c", "label": "Сегмент C", "value": 25},
        ],
        unit="доля",
        basis=visuals.BASIS_FACT,
        note="Демонстрационные данные: проверяется только отрисовка долей.",
        chart_id="demo-share",
    )
    series = visuals.series(
        "Демонстрационный временной ряд",
        [
            {"label": "01.09", "value": 4},
            {"label": "01.10", "value": 9},
            {"label": "01.11", "value": 6},
            {"label": "01.12", "value": 14},
            {"label": "01.01", "value": 11},
        ],
        unit="значение",
        basis=visuals.BASIS_FORECAST,
        note="Демонстрационные данные с основанием «прогноз»: проверяется метка основания.",
        chart_id="demo-series",
    )
    steps = visuals.steps(
        "Демонстрационные этапы вне карточки",
        [
            {"label": "Этап 1", "state": "done", "date_display": "01.09.2026"},
            {"label": "Этап 2", "state": "current", "date_display": "01.12.2026"},
            {"label": "Этап 3", "state": "planned", "date_display": "01.06.2027"},
        ],
        basis=visuals.BASIS_TARGET,
        note="Демонстрационные данные с основанием «целевой показатель».",
        chart_id="demo-steps",
    )

    charts = [chart for chart in (share, series, steps) if chart]
    directions = [
        {"id": code, "count": 1 if code == "tech" else 0, "ids": ["ev-demo-stages"] if code == "tech" else []}
        for code in TOPIC_CODES
    ]
    visual_meta: dict[str, object] = {"schema": visuals.VISUALS_SCHEMA}
    if indicators.get("items"):
        visual_meta["indicators"] = indicators["items"]
    if charts:
        visual_meta["charts"] = charts

    data: dict[str, object] = {
        "layout": "digest",
        "title": "NewsDigest — проверка компонентов визуализации",
        "date": "2026-12-06",
        "lead": None,
        "highlights": [],
        "topics": [],
        "publishing_schema": 3,
        "preview": True,
        "preview_label": (
            "Проверка интерфейса: демонстрация компонентов визуализации. "
            "Данные условные"
        ),
        "status": "ready",
        "status_label": "полноценный",
        "stats": {"materials": 1, "sources": 2},
        "directions": directions,
        "events": [event],
        "visuals": visual_meta,
        "day_picture": (
            "Демонстрационная страница для проверки компонентов. Ни одно "
            "значение здесь не является сообщением о событии."
        ),
        "window": "04.12.2026 — 05.12.2026",
        "checkpoints": ["Демонстрационная контрольная точка."],
        "coverage_limits": ["Демонстрационный набор данных, а не выпуск."],
    }
    block = yaml.safe_dump(
        data,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
        width=1000,
    )
    return f"---\n{block}---\n\nДемонстрационная страница компонентов визуализации.\n"


def main() -> int:
    """Записать демонстрационную страницу в каталог предпросмотра."""
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    text = build()
    OUTPUT.write_text(text, encoding="utf-8")
    print(f"{len(text):,} символов -> {OUTPUT.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
