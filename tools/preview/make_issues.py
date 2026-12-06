"""Собрать локальные страницы выпусков из результатов эксперимента 3.4.5.

Скрипт не обращается к сети и к модели и ничего не публикует: он читает
сохранённые артефакты ``.experiments/3.4.5/`` и записывает страницы в
``preview-src/`` — каталог локального предпросмотра, который исключён из
сборки Jekyll и из git.

Зачем это нужно
---------------
Издательский интерфейс (пакеты 4.2–4.3) показывает карточки событий,
картину дня, статус выпуска и источники из front matter. Проверять его
надо на реальном аналитическом результате, поэтому выпуск собирается тем
же кодом, что и производственный рендерер, но с тремя вариантами
композиции:

* ``3.4.5-c-full`` — полноценный выпуск как в эксперименте;
* ``3.4.5-b-reduced`` — сокращённый выпуск: те же материалы, но статус
  ``reduced`` и реальные ограничения охвата из артефакта; нужен, чтобы
  проверить отображение ограничений;
* ``3.4.5-a-no-lead`` — выпуск без ведущего события: лидер не назначен,
  главный блок начинается с остальных материалов; проверяет, что
  интерфейс не создаёт искусственного лидера.

Тексты статей в артефактах не сохраняются, поэтому источник получает
пустой текст при признаке ``is_full_text``: интерфейсу нужен только факт
«текст прочитан», сам текст не публикуется.

Запуск из корня проекта::

    python tools/preview/make_issues.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytical_edition import (  # noqa: E402
    ISSUE_READY,
    ISSUE_REDUCED,
    AnalyticalIssue,
    AnalyticalMaterial,
    MaterialFact,
    MaterialStatement,
    render_issue_markdown,
)
from src.digest_status import IssueStatus, apply_status_markdown  # noqa: E402
from src.editorial_selection import SFactors  # noqa: E402
from src.enrichment import EvidenceSource  # noqa: E402
from src.publishing_metadata import secondary_topics_from_evidence  # noqa: E402

EXPERIMENT = PROJECT_ROOT / ".experiments" / "3.4.5"
OUTPUT = PROJECT_ROOT / "preview-src"


def _factors(raw: Any) -> SFactors | None:
    """Пять факторов значимости из артефакта эксперимента.

    Без них профиль значимости в карточке не строится: интерфейс не
    восстанавливает факторы из итоговой S — это разные данные.
    """
    if not isinstance(raw, dict):
        return None
    values = [raw.get(name) for name in ("scale", "relevance", "economics", "novelty", "long_term")]
    if not all(isinstance(value, int) for value in values):
        return None
    return SFactors(*values)


def _material(raw: dict[str, Any]) -> AnalyticalMaterial:
    """Восстановить материал из сохранённого словаря эксперимента."""
    return AnalyticalMaterial(
        event_id=raw["event_id"],
        title=raw["title"],
        info_type=raw["info_type"],
        facts=tuple(
            MaterialFact(text=item["text"], source_ids=tuple(item["source_ids"]))
            for item in raw.get("facts") or ()
        ),
        statements=tuple(
            MaterialStatement(
                text=item["text"],
                kind=item["kind"],
                source_ids=tuple(item["source_ids"]),
            )
            for item in raw.get("statements") or ()
        ),
        analysis=tuple(raw.get("analysis") or ()),
        context=raw.get("context") or "",
        figures=tuple(raw.get("figures") or ()),
        consequences=raw.get("consequences") or "",
        personal_relevance=raw.get("personal_relevance"),
        checkpoints=tuple(raw.get("checkpoints") or ()),
        uncertainty=raw.get("uncertainty") or "",
        confidence=int((raw.get("confidence") or {}).get("level") or 0),
        readiness=int((raw.get("readiness") or {}).get("state") or 0),
        confidence_rationale=(raw.get("confidence") or {}).get("rationale") or "",
        readiness_rationale=(raw.get("readiness") or {}).get("rationale") or "",
        format=raw.get("format") or "B",
        significance=float(raw.get("significance") or 0.0),
        primary_topic=raw.get("primary_topic") or "other",
        source_ids=tuple(raw.get("source_ids") or ()),
        warnings=tuple(raw.get("warnings") or ()),
        significance_basis=raw.get("significance_basis") or "preliminary",
        event_date=raw.get("event_date"),
        period=raw.get("period"),
        publication_date=raw.get("publication_date"),
        factors=_factors(raw.get("factors")),
    )


def _issue(raw: dict[str, Any]) -> AnalyticalIssue:
    """Восстановить композицию выпуска из сохранённого артефакта."""
    main = tuple(_material(item) for item in raw.get("main") or ())
    additional = tuple(_material(item) for item in raw.get("additional") or ())
    lead_raw = raw.get("lead")
    lead = _material(lead_raw) if lead_raw else None
    return AnalyticalIssue(
        day_picture=raw.get("day_picture"),
        lead=lead,
        main=main,
        additional=additional,
        checkpoints=tuple(raw.get("checkpoints") or ()),
        coverage_limits=tuple(raw.get("coverage_limits") or ()),
        status=raw.get("status") or ISSUE_READY,
    )


def _registry(raw: dict[str, Any]) -> dict[str, EvidenceSource]:
    """Реестр источников по ID из сохранённой доказательной базы."""
    registry: dict[str, EvidenceSource] = {}
    for event in raw.get("events") or ():
        for item in event.get("sources") or ():
            source_id = item.get("source_id")
            if not source_id or source_id in registry:
                continue
            read = bool(item.get("is_full_text"))
            registry[source_id] = EvidenceSource(
                source_id=source_id,
                url=item.get("url") or "",
                normalized_url=item.get("normalized_url") or item.get("url") or "",
                domain=item.get("domain") or "",
                origin=item.get("origin") or "search",
                discovery=item.get("discovery") or "event_publication",
                title=item.get("title") or "",
                date=item.get("date"),
                date_precision=item.get("date_precision") or "unknown",
                independence_group=item.get("independence_group"),
                access=item.get("access") or "description_only",
                fetch_status=item.get("fetch_status") or "not_attempted",
                failure_kind=item.get("failure_kind"),
                # Текст статьи в артефактах не хранится: признак чтения
                # сохраняется отдельно, содержимое для интерфейса не нужно.
                text=" " if read else "",
                description=item.get("description") or "",
                truncated=bool(item.get("truncated")),
                limits=tuple(item.get("limits") or ()),
                error=item.get("error"),
                reused=bool(item.get("reused")),
                authority=item.get("authority"),
                tier=item.get("tier"),
                reliability=item.get("reliability"),
            )
    return registry


def _with_preview_flags(markdown: str, label: str) -> str:
    """Пометить страницу как локальный предпросмотр.

    Флаг ``preview`` не даёт шаблону выдать экспериментальный выпуск за
    опубликованный: страница получает видимую плашку, а архивная выдача
    может его отличать.
    """
    text = markdown
    if not text.startswith("---\n"):
        raise SystemExit("Ожидался front matter в начале выпуска")
    end = text.index("\n---\n", 4)
    data = yaml.safe_load(text[4:end]) or {}
    data["preview"] = True
    data["preview_label"] = label
    block = yaml.safe_dump(
        data,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
        width=1000,
    )
    return f"---\n{block}---\n" + text[end + len("\n---\n"):]


@dataclass(frozen=True)
class Variant:
    """Вариант композиции для проверки интерфейса."""

    slug: str
    label: str
    status: IssueStatus
    drop_lead: bool = False


VARIANTS: tuple[Variant, ...] = (
    Variant(
        slug="3.4.5-a-no-lead",
        label="Проверка интерфейса: выпуск без ведущего события",
        status=IssueStatus(status=ISSUE_READY),
        drop_lead=True,
    ),
    Variant(
        slug="3.4.5-b-reduced",
        label="Проверка интерфейса: сокращённый выпуск",
        status=IssueStatus(status=ISSUE_REDUCED, limits=()),
    ),
    Variant(
        slug="3.4.5-c-full",
        label="Проверка интерфейса: полноценный выпуск",
        status=IssueStatus(status=ISSUE_READY),
    ),
)


def _outlet_names() -> dict[str, str]:
    """Названия изданий из реестра собранных публикаций (пакет 4.4).

    Источники, пришедшие из RSS, имеют в реестре человеческое название ленты
    (``source_name``); найденные поиском страницы — только домен. Карточка
    показывает известное название, иначе домен: выдумывать издание нельзя.
    """
    names: dict[str, str] = {}
    for path in sorted((PROJECT_ROOT / "data" / "processed").glob("publications_*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for item in payload.get("publications") or ():
            publication_id = item.get("publication_id")
            name = (item.get("source_name") or "").strip()
            if publication_id and name:
                names.setdefault(publication_id, name)
    return names


def build(
    variant: Variant,
    issue: AnalyticalIssue,
    registry: dict[str, EvidenceSource],
    secondary_topics: dict[str, tuple[str, ...]] | None = None,
) -> str:
    """Собрать страницу варианта тем же рендерером, что и производство."""
    if variant.drop_lead:
        lead_id = issue.lead.event_id if issue.lead else None
        issue = AnalyticalIssue(
            day_picture=issue.day_picture,
            lead=None,
            main=tuple(item for item in issue.main if item.event_id != lead_id),
            additional=issue.additional,
            checkpoints=issue.checkpoints,
            coverage_limits=issue.coverage_limits,
            status=issue.status,
        )
    status = variant.status
    if status.status == ISSUE_REDUCED and not status.limits:
        # Ограничения берутся из артефакта: это реальные ограничения охвата
        # экспериментального выпуска, а не придуманный текст.
        status = IssueStatus(status=ISSUE_REDUCED, limits=issue.coverage_limits)
    markdown = render_issue_markdown(
        issue,
        registry,
        "2026-12-06",
        include_front_matter=True,
        include_service_section=False,
        outlet_names=_outlet_names(),
        secondary_topics=secondary_topics,
    )
    markdown = apply_status_markdown(markdown, status)
    return _with_preview_flags(markdown, variant.label)


def main() -> int:
    """Записать варианты выпусков в каталог локального предпросмотра."""
    edition = json.loads((EXPERIMENT / "edition.json").read_text(encoding="utf-8"))
    evidence = json.loads((EXPERIMENT / "evidence.json").read_text(encoding="utf-8"))
    issue = _issue(edition)
    registry = _registry(evidence)
    secondary = secondary_topics_from_evidence(evidence)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    for variant in VARIANTS:
        target = OUTPUT / variant.slug / "digest.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        text = build(variant, issue, registry, secondary)
        target.write_text(text, encoding="utf-8")
        print(f"{variant.slug}: {len(text):,} символов -> {target.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
