"""Итоговый статус выпуска по всему конвейеру NewsDigest.

Статус выпуска нельзя выводить только из аналитического этапа: выпуск
собирается из RSS, активного поиска, отбора, обогащения, аналитики и
рендера. Сбой любого этапа, потеря материалов или нарушение целостности
композиции и ссылок должны быть видны в статусе, иначе технический сбой
маскируется полноценным выпуском (EDITORIAL_POLICY.md, 13.7–13.9).

Модуль не выполняет запросов и не читает файлов: он принимает факты о
прогоне и возвращает статус, ограничения и причины.

Состояния (13.7):

* ``ready`` — все проверки пройдены, охват достаточен;
* ``reduced`` — часть материалов или направлений недоступна, ограничения
  обозначены явно;
* ``not_ready`` — достоверный выпуск сформировать невозможно.

Правило приоритета: нарушение целостности композиции или ссылок переводит
выпуск в ``not_ready`` независимо от предыдущего статуса.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import yaml

from .analytical_edition import (
    ISSUE_NOT_READY,
    ISSUE_REDUCED,
    ISSUE_STATUS_LABELS,
    AnalyticalIssue,
)

__all__ = [
    "IssueStatus",
    "PipelineFacts",
    "STATUS_LABELS",
    "STATUS_NOT_READY",
    "STATUS_READY",
    "STATUS_REDUCED",
    "apply_status_markdown",
    "evaluate_pipeline_status",
    "facts_from_run",
]

STATUS_READY = "ready"
STATUS_REDUCED = "reduced"
STATUS_NOT_READY = "not_ready"

#: Русские подписи состояний.
STATUS_LABELS: dict[str, str] = dict(ISSUE_STATUS_LABELS)

#: Заголовок видимого читателю раздела ограничений.
LIMITS_HEADER = "## Ограничения выпуска"

#: Метка статуса в тексте выпуска.
STATUS_NOTE = "> **Статус выпуска: {label}.**"

#: Front matter Jekyll: открывающий и закрывающий разделители.
_FRONT_MATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.DOTALL)

#: Коды этапов для машинной диагностики.
STAGE_RSS = "rss"
STAGE_SEARCH = "search"
STAGE_SELECTION = "selection"
STAGE_ENRICHMENT = "enrichment"
STAGE_ANALYTICAL = "analytical"
STAGE_RENDER = "render"

STAGE_NAMES: dict[str, str] = {
    STAGE_RSS: "Информационный сбор (RSS)",
    STAGE_SEARCH: "Активный поиск",
    STAGE_SELECTION: "Редакционный отбор",
    STAGE_ENRICHMENT: "Обогащение доказательств",
    STAGE_ANALYTICAL: "Аналитическая редакция",
    STAGE_RENDER: "Рендер выпуска",
}

#: Статусы этапов для диагностики.
STAGE_OK = "ok"
STAGE_DEGRADED = "degraded"
STAGE_FAILED = "failed"


@dataclass(frozen=True, slots=True)
class PipelineFacts:
    """Факты о прогоне, из которых считается статус выпуска.

    Атрибуты:
        rss_sources_ok: Сколько RSS-источников обработано без ошибок.
        rss_sources_failed: Сколько RSS-источников завершилось ошибкой.
        rss_error: Ошибка RSS-этапа целиком.
        search_enabled: Был ли активный поиск частью сбора.
        search_queries_ok: Успешных поисковых запросов.
        search_queries_failed: Поисковых запросов с ошибкой.
        search_error: Ошибка поиска целиком.
        pool_publications: Сколько публикаций попало в пул.
        selection_candidates: Сколько кандидатов после чистки.
        selection_sent: Сколько кандидатов передано модели.
        selection_unsent: Сколько кандидатов не передано из-за пределов.
        selection_failed_batches: Ошибки пакетов отбора.
        selection_error: Ошибка отбора целиком.
        enrichment_events_total: Сколько событий пришло на обогащение.
        enrichment_enriched: Сколько событий полностью обогащено.
        enrichment_partial: Сколько событий обогащено частично.
        enrichment_insufficient: Сколько событий без достаточных данных.
        enrichment_fetches_failed: Сколько загрузок завершилось ошибкой.
        enrichment_error: Ошибка обогащения целиком.
        issue: Аналитический выпуск или ``None``.
        render_problems: Расхождения композиции и рендера.
        unresolved_links: source_ids, не разрешённые в реестре источников.
        extra_errors: Прочие ошибки этапов (например, ``render``).
    """

    rss_sources_ok: int = 0
    rss_sources_failed: int = 0
    rss_error: str | None = None
    search_enabled: bool = True
    search_queries_ok: int = 0
    search_queries_failed: int = 0
    search_error: str | None = None
    pool_publications: int = 0
    selection_candidates: int = 0
    selection_sent: int = 0
    selection_unsent: int = 0
    selection_failed_batches: tuple[str, ...] = ()
    selection_error: str | None = None
    enrichment_events_total: int = 0
    enrichment_enriched: int = 0
    enrichment_partial: int = 0
    enrichment_insufficient: int = 0
    enrichment_fetches_failed: int = 0
    enrichment_error: str | None = None
    issue: AnalyticalIssue | None = None
    render_problems: tuple[str, ...] = ()
    unresolved_links: tuple[str, ...] = ()
    extra_errors: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class IssueStatus:
    """Итог проверки выпуска.

    Атрибуты:
        status: ``ready``, ``reduced`` или ``not_ready``.
        blocking: Причины, из-за которых выпуск не готов.
        limits: Ограничения, которые видны читателю.
        stages: Статус этапов конвейера для диагностики.
    """

    status: str
    blocking: tuple[str, ...] = ()
    limits: tuple[str, ...] = ()
    stages: Mapping[str, str] = field(default_factory=dict)

    @property
    def label(self) -> str:
        """Русская подпись состояния."""
        return STATUS_LABELS.get(self.status, self.status)

    @property
    def ready(self) -> bool:
        """Выпуск готов к публикации."""
        return self.status == STATUS_READY

    @property
    def publishable(self) -> bool:
        """Выпуск можно публиковать (полный или сокращённый)."""
        return self.status in (STATUS_READY, STATUS_REDUCED)

    def stage(self, name: str) -> str:
        """Статус этапа или ``ok``, если он не сообщал о проблемах."""
        return self.stages.get(name, STAGE_OK)

    def as_dict(self) -> dict[str, Any]:
        """Статус обычным словарём."""
        return {
            "status": self.status,
            "label": self.label,
            "blocking": list(self.blocking),
            "limits": list(self.limits),
            "stages": dict(self.stages),
        }


def _stage_state(*, failed: bool, degraded: bool) -> str:
    """Код состояния этапа."""
    if failed:
        return STAGE_FAILED
    if degraded:
        return STAGE_DEGRADED
    return STAGE_OK


def evaluate_pipeline_status(facts: PipelineFacts) -> IssueStatus:
    """Посчитать итоговый статус выпуска по фактам всего конвейера.

    Аргументы:
        facts: Собранные факты этапов.

    Возвращает:
        :class:`IssueStatus`. Нарушения целостности имеют приоритет над
        любым более оптимистичным состоянием.
    """
    blocking: list[str] = []
    limits: list[str] = []
    stages: dict[str, str] = {}

    # --- RSS -----------------------------------------------------------
    rss_degraded = facts.rss_sources_failed > 0 or bool(facts.rss_error)
    stages[STAGE_RSS] = _stage_state(
        failed=bool(facts.rss_error) and facts.rss_sources_ok == 0,
        degraded=rss_degraded,
    )
    if facts.rss_error:
        limits.append(f"Сбор RSS завершился ошибкой: {facts.rss_error}")
    if facts.rss_sources_failed:
        limits.append(
            "Часть RSS-источников недоступна: "
            f"{facts.rss_sources_failed} из "
            f"{facts.rss_sources_ok + facts.rss_sources_failed}."
        )

    # --- Активный поиск ------------------------------------------------
    search_degraded = bool(
        facts.search_enabled
        and (facts.search_queries_failed > 0 or facts.search_error)
    )
    stages[STAGE_SEARCH] = _stage_state(
        failed=bool(facts.search_error) and facts.search_queries_ok == 0,
        degraded=search_degraded,
    )
    if not facts.search_enabled:
        limits.append(
            "Активный поиск отключён конфигурацией: охват ограничен RSS."
        )
    elif facts.search_error:
        limits.append(f"Активный поиск завершился ошибкой: {facts.search_error}")
    elif facts.search_queries_failed:
        limits.append(
            "Часть поисковых запросов завершилась ошибкой: "
            f"{facts.search_queries_failed} из "
            f"{facts.search_queries_ok + facts.search_queries_failed}."
        )

    # --- Отбор ---------------------------------------------------------
    selection_degraded = bool(facts.selection_failed_batches) or (
        facts.selection_unsent > 0
    )
    stages[STAGE_SELECTION] = _stage_state(
        failed=bool(facts.selection_error),
        degraded=selection_degraded,
    )
    if facts.selection_error:
        blocking.append(f"Редакционный отбор не выполнен: {facts.selection_error}")
    if facts.selection_failed_batches:
        limits.append(
            "Часть пакетов редакционного отбора завершилась ошибкой: "
            f"{len(facts.selection_failed_batches)}."
        )
    if facts.selection_unsent:
        limits.append(
            "Не передано модели из-за пределов пакетирования: "
            f"{facts.selection_unsent} публикаций."
        )

    # --- Обогащение ----------------------------------------------------
    enrichment_failed = bool(facts.enrichment_error)
    enrichment_degraded = bool(
        enrichment_failed
        or facts.enrichment_fetches_failed
        or facts.enrichment_insufficient
        or facts.enrichment_partial
    )
    stages[STAGE_ENRICHMENT] = _stage_state(
        failed=enrichment_failed, degraded=enrichment_degraded
    )
    if facts.enrichment_error:
        limits.append(f"Обогащение доказательств завершилось ошибкой: {facts.enrichment_error}")
    if facts.enrichment_partial:
        limits.append(
            "Часть событий обогащена частично: "
            f"{facts.enrichment_partial} из {facts.enrichment_events_total}."
        )
    if facts.enrichment_insufficient:
        limits.append(
            "Часть событий осталась без достаточных доказательств: "
            f"{facts.enrichment_insufficient} из {facts.enrichment_events_total}."
        )
    if facts.enrichment_fetches_failed:
        limits.append(
            "Часть источников не загружена: "
            f"{facts.enrichment_fetches_failed}."
        )

    # --- Аналитика -----------------------------------------------------
    issue = facts.issue
    analytical_failed = issue is None
    analytical_degraded = bool(
        issue is not None
        and (
            issue.status == ISSUE_REDUCED
            or issue.stats.failed_batches
            or issue.stats.events_unsent
            or issue.stats.transfer_severe
            or issue.stats.critical_warnings_blocked
            or issue.stats.cross_issue_repeats
            or not issue.day_picture
        )
    )
    stages[STAGE_ANALYTICAL] = _stage_state(
        failed=analytical_failed, degraded=analytical_degraded
    )
    if issue is None:
        detail = facts.extra_errors.get("analytical") or "выпуск не сформирован"
        blocking.append(f"Аналитическая редакция не выполнена: {detail}")

    # --- Ошибки, о которых сообщили этапы ------------------------------
    for name, message in facts.extra_errors.items():
        if name in (STAGE_RSS, STAGE_SEARCH, STAGE_SELECTION, STAGE_ENRICHMENT):
            continue
        if name == "analytical":
            continue
        if name == "history":
            limits.append(f"История предыдущих выпусков недоступна: {message}")
            continue
        if name == "render":
            blocking.append(f"Рендер выпуска завершился ошибкой: {message}")
            continue
        blocking.append(f"Сбой этапа {name}: {message}")

    # --- Композиция и рендер -------------------------------------------
    if issue is not None:
        if not issue.materials:
            blocking.append(
                "Нет допущенных материалов: достоверный выпуск "
                "сформировать невозможно."
            )
        if issue.status == ISSUE_NOT_READY:
            blocking.append(
                "Аналитическая редакция вернула состояние not_ready."
            )
        if issue.stats.render_mismatches:
            blocking.append(
                "Композиция и рендер расходятся: "
                + "; ".join(issue.stats.render_mismatches)
            )
        if not issue.day_picture:
            limits.append(
                "Картина дня не сформирована: сводка выпуска не приводится."
            )
        if issue.stats.failed_batches:
            limits.append(
                "Часть аналитических запросов завершилась ошибкой: "
                "композиция неполная."
            )
        if issue.stats.events_unsent:
            limits.append(
                "Часть событий не передана аналитике из-за предела запросов: "
                f"{issue.stats.events_unsent}."
            )
        if issue.stats.transfer_severe:
            limits.append(
                "Доказательства переданы сокращённо до минимума: глубина "
                "разбора ограничена."
            )
        if issue.stats.critical_warnings_blocked:
            limits.append(
                "Материалы исключены из-за критических редакционных "
                f"предупреждений: {issue.stats.critical_warnings_blocked}."
            )
        if issue.stats.cross_issue_repeats:
            limits.append(
                "Часть событий не повторялась: уже выходили в предыдущих "
                f"выпусках без существенного развития — "
                f"{issue.stats.cross_issue_repeats}."
            )
        # Ограничения доказательной базы не делают выпуск сокращённым, но
        # читатель должен их видеть (14.3): неполнота данных не скрывается
        # даже в полноценном выпуске.
        limits.extend(issue.coverage_limits)

    if facts.render_problems:
        blocking.append(
            "Нарушена целостность композиции или ссылок: "
            + "; ".join(facts.render_problems)
        )
    if facts.unresolved_links:
        blocking.append(
            "Не разрешены ссылки на источники: "
            + ", ".join(dict.fromkeys(facts.unresolved_links))
        )
    if not facts.pool_publications and not blocking:
        blocking.append("Пул кандидатов пуст: выпуск не из чего собирать.")

    render_failed = bool(
        facts.render_problems or facts.unresolved_links
        or "render" in facts.extra_errors
    )
    stages[STAGE_RENDER] = _stage_state(
        failed=render_failed,
        degraded=False,
    )

    if blocking:
        return IssueStatus(
            status=STATUS_NOT_READY,
            blocking=tuple(dict.fromkeys(blocking)),
            limits=tuple(dict.fromkeys(limits)),
            stages=stages,
        )
    # Сокращённый статус даёт только деградация этапов или потеря части
    # материалов. Ограничения доказательной базы сами по себе выпуск не
    # сокращают, но остаются в списке и показываются читателю.
    degraded = bool(
        rss_degraded
        or search_degraded
        or selection_degraded
        or enrichment_degraded
        or analytical_degraded
    )
    return IssueStatus(
        status=STATUS_REDUCED if degraded else STATUS_READY,
        blocking=(),
        limits=tuple(dict.fromkeys(limits)),
        stages=stages,
    )


def _with_status_front_matter(markdown: str, status: IssueStatus) -> str:
    """Добавить статус и ограничения в front matter выпуска.

    Издательский интерфейс (пакеты 4.2–4.3) берёт дату и статус выпуска из
    front matter, поэтому готовый текст получает ``status``,
    ``status_label`` и ``limits``. Обязательные ключи (``layout``, ``title``,
    ``date``, ``lead``, ``topics``) сохраняются как были; старые выпуски без
    этого блока просто остаются без метаданных статуса.

    Если front matter нет или он не разбирается как YAML, текст не меняется:
    выпуск не должен терять публикацию из-за оформления статуса.
    """
    if status.status == STATUS_NOT_READY:
        return markdown
    match = _FRONT_MATTER.match(markdown)
    if not match:
        return markdown
    try:
        data = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return markdown
    if not isinstance(data, dict):
        return markdown

    data["status"] = status.status
    data["status_label"] = status.label
    data["limits"] = list(status.limits)

    block = yaml.safe_dump(
        data,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
        width=1000,
    )
    return f"---\n{block}---\n" + markdown[match.end():]


def apply_status_markdown(markdown: str, status: IssueStatus) -> str:
    """Показать статус и ограничения в готовом Markdown-выпуске.

    Полноценный выпуск не получает баннер статуса, но ограничения
    доказательной базы выводятся всегда: неполнота данных видна читателю
    (14.3). Сокращённый выпуск дополнительно обозначает себя баннером.
    ``not_ready`` в публикацию не идёт, поэтому его текст формируется
    вызывающей стороной.
    """
    if status.status == STATUS_NOT_READY:
        return markdown

    # Статус дублируется в front matter: главная страница и карточка
    # выпуска показывают его без разбора Markdown.
    markdown = _with_status_front_matter(markdown, status)

    if not status.limits:
        return markdown

    lines = markdown.splitlines()
    banner = STATUS_NOTE.format(label=status.label)
    # Баннер ставится сразу после заголовка выпуска: статус должен быть
    # виден до материалов, а не в конце.
    start = 0
    if lines and lines[0].strip() == "---":
        for index in range(1, len(lines)):
            if lines[index].strip() == "---":
                start = index + 1
                break
    insert_at = None
    for index in range(start, len(lines)):
        if lines[index].startswith("# "):
            insert_at = index + 1
            break
    if insert_at is None:
        insert_at = start
    if status.status == STATUS_REDUCED:
        lines[insert_at:insert_at] = ["", banner, ""]

    lines.extend(
        [
            "",
            LIMITS_HEADER,
            "",
            *[f"- {item}" for item in status.limits],
            "",
        ]
    )
    text = "\n".join(lines).rstrip() + "\n"
    return text


def facts_from_run(run: Any) -> PipelineFacts:
    """Собрать факты статуса из результата сквозного прогона.

    Аргументы:
        run: :class:`src.experimental_pipeline.ExperimentRun`.

    Возвращает:
        :class:`PipelineFacts` без обращения к сети и диску.
    """
    rss = getattr(run, "rss", None)
    search = getattr(run, "search", None)
    selection = getattr(run, "selection", None)
    selection_stats = (
        selection.stats if selection is not None else getattr(run, "selection_stats", None)
    )
    enrichment = getattr(run, "enrichment", None)
    issue = getattr(run, "issue", None)
    errors = dict(getattr(run, "errors", {}) or {})

    render_problems: list[str] = []
    unresolved: list[str] = []
    if issue is not None:
        render_problems.extend(issue.stats.render_mismatches)

    return PipelineFacts(
        rss_sources_ok=int(getattr(rss, "sources_ok", 0) or 0),
        rss_sources_failed=int(getattr(rss, "sources_failed", 0) or 0),
        rss_error=errors.get("rss"),
        search_enabled=bool(getattr(run, "search_enabled", True)),
        search_queries_ok=(
            int(getattr(search.stats, "queries_ok", 0)) if search else 0
        ),
        search_queries_failed=(
            int(getattr(search.stats, "queries_failed", 0)) if search else 0
        ),
        search_error=errors.get("search"),
        pool_publications=(
            len(run.pool.publications) if getattr(run, "pool", None) else 0
        ),
        selection_candidates=(
            int(selection_stats.candidates) if selection_stats else 0
        ),
        selection_sent=int(selection_stats.sent) if selection_stats else 0,
        selection_unsent=(
            int(selection_stats.unsent) if selection_stats else 0
        ),
        selection_failed_batches=tuple(
            getattr(selection_stats, "failed_batches", ()) or ()
        ),
        selection_error=errors.get("selection"),
        enrichment_events_total=(
            int(enrichment.stats.events_total) if enrichment else 0
        ),
        enrichment_enriched=(
            int(enrichment.stats.events_enriched) if enrichment else 0
        ),
        enrichment_partial=(
            int(enrichment.stats.events_partial) if enrichment else 0
        ),
        enrichment_insufficient=(
            int(enrichment.stats.events_insufficient) if enrichment else 0
        ),
        enrichment_fetches_failed=(
            int(enrichment.stats.fetches_failed) if enrichment else 0
        ),
        enrichment_error=errors.get("enrichment"),
        issue=issue,
        render_problems=tuple(render_problems),
        unresolved_links=tuple(unresolved),
        extra_errors=errors,
    )
