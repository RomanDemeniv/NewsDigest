"""Производственная точка входа NewsDigest: один выпуск за дату.

Ежедневный GitHub Actions workflow вызывает ровно этот модуль. Он выбирает
конвейер по конфигурации, собирает выпуск, проверяет его целостность,
подтверждает итоговый статус и публикует результат атомарно.

Два конвейера:

* ``new`` — новый конвейер пакета 3.4/3.5: RSS и активный поиск → пул
  кандидатов → редакционный отбор → обогащение → аналитическая редакция →
  рендер. Аналитические пакеты и пул кандидатов сохраняются в контрольную
  точку, чтобы повторный запуск за ту же дату не оплачивал их снова.
* ``legacy`` — прежний конвейер (``src.main`` + ``src.analytics``). Нужен
  для быстрого отката: переключается одной переменной окружения.

Правила публикации:

* публикуется только ``ready`` или ``reduced``; при ``not_ready``
  предыдущий выпуск остаётся нетронутым;
* сокращённый выпуск явно обозначает себя и перечисляет ограничения;
* файл выпуска пишется во временный файл и заменяет целевой атомарно;
* контрольные точки, диагностика, полные тексты статей и секреты в
  публичный архив не попадают — они живут в ``.state/``.

Запуск из корня проекта::

    python -m src.daily
    python -m src.daily --issue-date 2026-12-06 --pipeline legacy
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .analytical_edition import (
    AnalyticalIssue,
    build_source_registry,
    render_issue_markdown,
    validate_issue_rendering,
)
from .digest_status import (
    STATUS_NOT_READY,
    STATUS_READY,
    STATUS_REDUCED,
    IssueStatus,
    apply_status_markdown,
    evaluate_pipeline_status,
    facts_from_run,
)
from .experimental_pipeline import (
    DEFAULT_SEARCH_PATH,
    DEFAULT_SOURCES_PATH,
    ExperimentRun,
    build_candidates_payload,
    run_experiment,
)
from .deepseek_client import load_environment

__all__ = [
    "DEFAULT_ARCHIVE_DIR",
    "DEFAULT_STATE_DIR",
    "DailyResult",
    "PIPELINE_ENV",
    "PIPELINE_LEGACY",
    "PIPELINE_NEW",
    "main",
    "publish_digest",
    "resolve_pipeline",
    "run_daily",
    "run_legacy_pipeline",
    "run_new_pipeline",
]

#: Каталог публичного архива выпусков.
DEFAULT_ARCHIVE_DIR = Path("archive")

#: Каталог служебного состояния: контрольные точки и диагностика.
#: Не публикуется и исключён из git.
DEFAULT_STATE_DIR = Path(".state")

#: Имя переменной окружения, выбирающей конвейер.
PIPELINE_ENV = "NEWSDIGEST_PIPELINE"

#: Значения выбора конвейера.
PIPELINE_NEW = "new"
PIPELINE_LEGACY = "legacy"
PIPELINE_CHOICES = (PIPELINE_NEW, PIPELINE_LEGACY)

#: Имя переменной окружения для активного поиска.
SEARCH_ENV = "NEWSDIGEST_SEARCH"

#: Коды возврата.
EXIT_OK = 0
EXIT_STAGE_FAILED = 1
EXIT_CONFIG = 2


@dataclass(slots=True)
class DailyResult:
    """Итог одного запуска выпуска.

    Атрибуты:
        issue_date: Дата выпуска ``YYYY-MM-DD``.
        pipeline: Выбранный конвейер.
        status: ``ready``, ``reduced`` или ``not_ready``.
        created: Был ли опубликован (или подтверждён) выпуск.
        path: Путь к файлу выпуска, если он опубликован.
        blocking: Причины not_ready.
        limits: Ограничения опубликованного выпуска.
        stage_errors: Ошибки этапов.
    """

    issue_date: str
    pipeline: str
    status: str
    created: bool = False
    path: str | None = None
    blocking: tuple[str, ...] = ()
    limits: tuple[str, ...] = ()
    stage_errors: dict[str, str] = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        """Были ли технические сбои этапов."""
        return bool(self.stage_errors)

    def as_dict(self) -> dict[str, Any]:
        """Итог обычным словарём (для логов и workflow)."""
        return {
            "issue_date": self.issue_date,
            "pipeline": self.pipeline,
            "status": self.status,
            "created": self.created,
            "path": self.path,
            "blocking": list(self.blocking),
            "limits": list(self.limits),
            "stage_errors": dict(self.stage_errors),
        }


def resolve_pipeline(value: str | None = None) -> str:
    """Определить конвейер: аргумент, переменная окружения или ``new``.

    Исключения:
        ValueError: неизвестное значение — молчаливый откат запрещён.
    """
    candidate = (value or os.environ.get(PIPELINE_ENV) or "").strip().lower()
    if not candidate:
        return PIPELINE_NEW
    if candidate not in PIPELINE_CHOICES:
        raise ValueError(
            f"{PIPELINE_ENV}: ожидалось одно из {PIPELINE_CHOICES}, "
            f"получено {candidate!r}"
        )
    return candidate


def _search_enabled(value: str | None = None) -> bool:
    """Включён ли активный поиск в новом конвейере.

    По умолчанию включён: информационный сбор нового конвейера состоит из
    RSS и активного поиска. Значение можно выключить переменной окружения
    ``NEWSDIGEST_SEARCH=off`` без изменения конфигурации поиска.
    """
    candidate = (value if value is not None else os.environ.get(SEARCH_ENV, ""))
    candidate = candidate.strip().lower()
    if not candidate:
        return True
    return candidate not in ("off", "0", "false", "no")


def _utc_text(moment: datetime) -> str:
    """Момент в ISO 8601 UTC с ``Z``."""
    return (
        moment.astimezone(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _now_utc() -> datetime:
    """Текущий момент UTC без микросекунд."""
    return datetime.now(timezone.utc).replace(microsecond=0)


def _write_json(path: Path, payload: Any) -> None:
    """Записать JSON атомарной заменой файла."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def publish_digest(
    markdown: str,
    archive_dir: str | Path,
    issue_date: str,
) -> Path:
    """Опубликовать выпуск атомарной заменой файла.

    Временный файл создаётся рядом с целевым: замена в пределах одного
    каталога не оставляет частично записанного выпуска. Каталог даты
    удаляется при ошибке записи.

    Возвращает:
        Путь к опубликованному файлу.
    """
    root = Path(archive_dir)
    target = root / issue_date / "digest.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    try:
        temporary.write_text(markdown, encoding="utf-8")
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink(missing_ok=True)
    return target


def _outlet_names(publications: Any) -> dict[str, str]:
    """Названия изданий из реестра публикаций по ID источника (пакет 4.4).

    Источники, пришедшие из RSS, имеют в реестре человеческое название
    ленты; найденные поиском страницы — только домен. Карточка показывает
    название, когда оно известно, и домен во всех остальных случаях.
    """
    names: dict[str, str] = {}
    for publication in publications or ():
        publication_id = getattr(publication, "publication_id", None)
        name = (getattr(publication, "source_name", None) or "").strip()
        if isinstance(publication_id, str) and publication_id and name:
            names[publication_id] = name
    return names


def _digest_markdown(
    issue: AnalyticalIssue,
    evidence: Any,
    issue_date: str,
    publications: Any = None,
) -> str:
    """Отрендерить выпуск без служебного раздела эксперимента."""
    return render_issue_markdown(
        issue,
        evidence,
        issue_date,
        include_front_matter=True,
        include_service_section=False,
        outlet_names=_outlet_names(publications),
    )


def _unresolved_links(
    issue: AnalyticalIssue, evidence: Any
) -> list[str]:
    """Источники, на которые ссылается материал, но которых нет в реестре."""
    registry = build_source_registry(evidence)
    missing: list[str] = []
    for material in issue.materials:
        for source_id in material.source_ids:
            if source_id not in registry:
                missing.append(source_id)
    return missing


def _saved_cutoff(path: Path) -> datetime | None:
    """Cutoff сохранённого пула, если он уже фиксировался для этой даты.

    Информационное окно даты фиксируется первым запуском: повторный запуск
    за ту же дату использует то же окно, иначе восстановление пула было бы
    запрещено проверкой несовпадения cutoff.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    value = payload.get("cutoff")
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        moment = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        return None
    return moment.astimezone(timezone.utc).replace(microsecond=0)


def run_new_pipeline(
    *,
    issue_date: str,
    cutoff: datetime | None = None,
    archive_dir: str | Path = DEFAULT_ARCHIVE_DIR,
    state_dir: str | Path = DEFAULT_STATE_DIR,
    sources_path: str | Path = DEFAULT_SOURCES_PATH,
    search_path: str | Path = DEFAULT_SEARCH_PATH,
    resume: bool = True,
    search_enabled: bool | None = None,
) -> DailyResult:
    """Собрать, проверить и опубликовать выпуск нового конвейера.

    Аргументы:
        issue_date: Дата выпуска ``YYYY-MM-DD``.
        cutoff: Граница информационного окна; ``None`` — момент из
            сохранённого пула этой даты или текущий момент UTC.
        archive_dir: Каталог публичного архива.
        state_dir: Каталог контрольных точек и диагностики.
        sources_path: Путь к ``sources.yaml``.
        search_path: Путь к ``search.yaml``.
        resume: Переиспользовать сохранённый пул и контрольные точки этой
            даты (безопасный повторный запуск).
        search_enabled: Включать ли активный поиск; ``None`` — из окружения.

    Возвращает:
        :class:`DailyResult` с итоговым статусом.

    Исключения:
        ValueError: некорректная дата или cutoff без часового пояса,
            расходящийся с уже зафиксированным окном даты.
    """
    state = Path(state_dir) / issue_date
    state.mkdir(parents=True, exist_ok=True)
    candidates_path = state / "candidates.json"
    resume_from: Path | None = None
    if resume and candidates_path.is_file():
        resume_from = candidates_path

    saved_cutoff = _saved_cutoff(candidates_path) if resume_from else None
    if cutoff is None:
        moment = saved_cutoff or _now_utc()
    elif cutoff.tzinfo is None:
        raise ValueError("cutoff: нужен часовой пояс")
    elif saved_cutoff is not None and saved_cutoff != cutoff:
        raise ValueError(
            "cutoff: для этой даты уже зафиксировано окно "
            f"{saved_cutoff.isoformat()}, а запрошено {cutoff.isoformat()}"
        )
    else:
        moment = cutoff
    moment = moment.astimezone(timezone.utc).replace(microsecond=0)

    run: ExperimentRun = run_experiment(
        issue_date=issue_date,
        cutoff=moment,
        sources_path=sources_path,
        search_path=search_path,
        resume_from=resume_from,
        checkpoint_path=state / "selection_checkpoint.json",
        analytical_checkpoint_path=state / "analytical_checkpoint.json",
        history_dir=archive_dir,
        experiment_label="3.5",
        search_enabled=(
            _search_enabled() if search_enabled is None else search_enabled
        ),
    )

    # Пул сохраняется для повторного запуска и диагностики; в публичный
    # архив он не попадает.
    _write_json(candidates_path, build_candidates_payload(run))
    _write_json(state / "diagnostics.json", _diagnostics_payload(run, moment))
    for line in _funnel_lines(run):
        # Воронка печатается в журнал прогона: без доступа к артефактам и
        # кэшу видно, на каком этапе и сколько материалов потеряно.
        print(line, flush=True)

    result = DailyResult(
        issue_date=issue_date,
        pipeline=PIPELINE_NEW,
        status=STATUS_NOT_READY,
        stage_errors=dict(run.errors),
    )

    if run.issue is None:
        status = evaluate_pipeline_status(facts_from_run(run))
        result.status = STATUS_NOT_READY
        result.blocking = status.blocking or (
            "выпуск не сформирован: " + (run.errors.get("analytical") or "нет данных"),
        )
        result.limits = status.limits
        _write_json(state / "status.json", status.as_dict())
        return result

    issue = run.issue
    evidence = run.enrichment if run.enrichment is not None else run.selection
    render_error: str | None = None
    markdown = ""
    try:
        markdown = _digest_markdown(
            issue,
            evidence,
            issue_date,
            getattr(run, "publications", ()),
        )
    except Exception as exc:  # noqa: BLE001 — рендер не должен терять диагностику
        render_error = f"{type(exc).__name__}: {exc}"
        run.errors["render"] = render_error

    # Целостность проверяется по фактическому тексту выпуска, а не по
    # композиции: рендер мог потерять материал или ссылку.
    render_problems: list[str] = []
    unresolved: list[str] = []
    if markdown:
        render_problems.extend(validate_issue_rendering(issue, markdown))
        unresolved.extend(_unresolved_links(issue, evidence))

    facts = facts_from_run(run)
    facts = replace(
        facts,
        render_problems=tuple(
            dict.fromkeys([*facts.render_problems, *render_problems])
        ),
        unresolved_links=tuple(dict.fromkeys(unresolved)),
    )
    status = evaluate_pipeline_status(facts)
    _write_json(state / "status.json", status.as_dict())
    result.status = status.status
    result.blocking = status.blocking
    result.limits = status.limits

    if status.status == STATUS_NOT_READY:
        # Предыдущий выпуск не заменяется: у неготового выпуска нет права
        # публиковаться даже локально.
        print(
            "Выпуск не готов и не публикуется: " + "; ".join(status.blocking),
            file=sys.stderr,
        )
        return result

    text = apply_status_markdown(markdown, status)
    path = publish_digest(text, archive_dir, issue_date)
    result.created = True
    result.path = str(path)
    _write_json(
        state / "published.json",
        {
            "issue_date": issue_date,
            "status": status.status,
            "path": str(path),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "published_at": _utc_text(_now_utc()),
        },
    )
    return result


def _funnel_lines(run: ExperimentRun) -> list[str]:
    """Сводка воронки выпуска для журнала прогона.

    По логам запуска видно, сколько кандидатов собрано, отобрано, обогащено
    и допущено, и по каким причинам исключены материалы. Это не заменяет
    ``diagnostics.json``, а делает его доступным без скачивания артефакта.
    """
    lines: list[str] = []
    pool = run.pool
    if pool is not None and pool.stats is not None:
        stats = pool.stats
        lines.append(
            "Сбор: публикаций {total} (RSS {rss}, поиск {search}); "
            "запросов ok/failed/план {ok}/{failed}/{planned}; "
            "направлений {covered}/8".format(
                total=stats.total,
                rss=stats.rss_count,
                search=stats.search_count,
                ok=stats.queries_ok,
                failed=stats.queries_failed,
                planned=stats.queries_planned,
                covered=stats.themes_covered,
            )
        )
    selection = run.selection_stats or (
        run.selection.stats if run.selection is not None else None
    )
    if selection is not None:
        lines.append(
            "Отбор: кандидатов {candidates}, отправлено {sent}, "
            "событий {kept}, ниже порога {below}, отсечено лимитом {cut}".format(
                candidates=selection.candidates,
                sent=selection.sent,
                kept=selection.events_kept,
                below=selection.below_threshold,
                cut=selection.truncated,
            )
        )
    enrichment = run.enrichment.stats if run.enrichment is not None else None
    if enrichment is not None:
        lines.append(
            "Обогащение: событий {total}, полных {full}, частичных "
            "{partial}, без данных {insufficient}; источников {sources} "
            "(прочитано {read})".format(
                total=enrichment.events_total,
                full=enrichment.events_enriched,
                partial=enrichment.events_partial,
                insufficient=enrichment.events_insufficient,
                sources=enrichment.sources_total,
                read=enrichment.sources_read,
            )
        )
    issue = run.issue
    if issue is not None:
        stats = issue.stats
        lines.append(
            "Аналитика: материалов {kept} из {returned}, исключено {dropped}, "
            "ведущий {lead}, главных {main}, дополнительных {additional}, "
            "статус {status}".format(
                kept=stats.materials_kept,
                returned=stats.materials_returned,
                dropped=sum(stats.materials_excluded.values()),
                lead="есть" if issue.lead is not None else "нет",
                main=stats.main_count,
                additional=stats.additional_count,
                status=issue.status,
            )
        )
        for detail in stats.exclusion_details[:8]:
            lines.append(
                "  исключено: {event_id} «{title}» — {reason}".format(
                    event_id=detail.get("event_id") or "?",
                    title=(detail.get("title") or "")[:80],
                    reason=detail.get("reason") or "?",
                )
            )
    return lines


def _diagnostics_payload(run: ExperimentRun, cutoff: datetime) -> dict[str, Any]:
    """Диагностика прогона без полных текстов статей и секретов."""
    issue = run.issue
    return {
        "issue_date": run.issue_date,
        "cutoff": _utc_text(cutoff),
        "timings": dict(run.timings),
        "errors": dict(run.errors),
        "search_enabled": run.search_enabled,
        "resume": dict(run.resume),
        "selection": (
            run.selection.stats.as_dict()
            if run.selection is not None
            else (run.selection_stats.as_dict() if run.selection_stats else None)
        ),
        "enrichment": (
            run.enrichment.stats.as_dict() if run.enrichment else None
        ),
        "analytical": (
            issue.stats.as_dict() if issue is not None else None
        ),
        "analytical_checkpoint": run.analytical_checkpoint_path,
    }


def run_legacy_pipeline(
    *,
    issue_date: str,
    archive_dir: str | Path = DEFAULT_ARCHIVE_DIR,
) -> DailyResult:
    """Прежний конвейер: сбор публикаций и аналитика без нового этапа.

    Нужен для быстрого отката. Поведение прежнее: пустой день не является
    ошибкой, при отсутствии пригодных событий выпуск не формируется.
    """
    from .analytics import AnalyticsError, NoAdmissibleEvents, run_analytics
    from .deepseek_client import DeepSeekError
    from .main import run_collection
    from .storage import StorageError, load_publications, publications_path

    result = DailyResult(
        issue_date=issue_date,
        pipeline=PIPELINE_LEGACY,
        status=STATUS_NOT_READY,
    )
    try:
        stats = run_collection(day=issue_date)
    except Exception as exc:  # noqa: BLE001 — точка входа не падает трейсбеком
        result.stage_errors["rss"] = f"{type(exc).__name__}: {exc}"
        return result

    limits: list[str] = []
    sources_ok = int(getattr(stats, "sources_ok", 0) or 0)
    sources_failed = int(getattr(stats, "sources_failed", 0) or 0)
    if sources_ok == 0 and sources_failed > 0:
        result.stage_errors["rss"] = "все RSS-источники завершились ошибкой"
        return result
    if sources_failed:
        limits.append(
            "Часть RSS-источников недоступна: "
            f"{sources_failed} из {sources_ok + sources_failed}."
        )

    path = publications_path(issue_date)
    if not path.is_file():
        result.limits = tuple(
            [*limits, "Публикаций за дату нет: выпуск не формируется."]
        )
        return result
    try:
        publications = load_publications(str(path))
    except StorageError as exc:
        result.stage_errors["storage"] = f"{type(exc).__name__}: {exc}"
        return result
    if not publications:
        result.limits = tuple(
            [*limits, "Публикаций за дату нет: выпуск не формируется."]
        )
        return result

    try:
        digest = run_analytics(
            publications,
            issue_date,
            output_dir=archive_dir,
            use_history=True,
        )
    except NoAdmissibleEvents as exc:
        # Штатное завершение: пригодных событий нет, пустой выпуск не нужен.
        result.limits = tuple([*limits, str(exc)])
        return result
    except (AnalyticsError, DeepSeekError) as exc:
        result.stage_errors["analytical"] = f"{type(exc).__name__}: {exc}"
        return result

    result.status = STATUS_REDUCED if limits else STATUS_READY
    result.created = True
    result.path = digest.path
    result.limits = tuple(limits)
    if limits:
        # Сокращённый выпуск прежнего конвейера тоже обязан обозначить свои
        # ограничения: статус виден читателю, а не только в логе.
        try:
            existing = Path(digest.path).read_text(encoding="utf-8")
            text = apply_status_markdown(
                existing,
                IssueStatus(status=STATUS_REDUCED, limits=tuple(limits)),
            )
            result.path = str(publish_digest(text, archive_dir, issue_date))
        except OSError:
            # Текст уже записан аналитикой: сбой маркировки не отменяет
            # выпуск, но остаётся в статусе как ограничение.
            result.limits = tuple(
                [*limits, "Не удалось добавить пометку о сокращённом выпуске."]
            )
    return result


def run_daily(
    *,
    issue_date: str,
    pipeline: str | None = None,
    cutoff: datetime | None = None,
    archive_dir: str | Path = DEFAULT_ARCHIVE_DIR,
    state_dir: str | Path = DEFAULT_STATE_DIR,
    resume: bool = True,
) -> DailyResult:
    """Выполнить один выпуск выбранным конвейером."""
    chosen = resolve_pipeline(pipeline)
    if chosen == PIPELINE_LEGACY:
        return run_legacy_pipeline(
            issue_date=issue_date, archive_dir=archive_dir
        )
    return run_new_pipeline(
        issue_date=issue_date,
        cutoff=cutoff,
        archive_dir=archive_dir,
        state_dir=state_dir,
        resume=resume,
    )


def _emit_github_outputs(result: DailyResult) -> None:
    """Передать итог шагу workflow, если запуск идёт в GitHub Actions."""
    target = os.environ.get("GITHUB_OUTPUT")
    if not target:
        return
    lines = [
        f"date={result.issue_date}",
        f"status={result.status}",
        f"created={'true' if result.created else 'false'}",
        f"pipeline={result.pipeline}",
    ]
    with open(target, "a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def _parse_cutoff(value: str | None) -> datetime:
    """Разобрать cutoff из ISO 8601 или взять текущий момент UTC."""
    if value is None:
        return _now_utc()
    text = value.strip()
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(
            f"cutoff: ожидался ISO 8601, получено {value!r}"
        ) from exc
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).replace(microsecond=0)


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа производственного выпуска.

    Коды возврата:
        ``0`` — выпуск опубликован или штатно не сформирован (пустой день);
        ``1`` — технический сбой этапа: выпуск не опубликован;
        ``2`` — ошибка конфигурации или аргументов.
    """
    parser = argparse.ArgumentParser(
        description="Собрать один выпуск NewsDigest (production)"
    )
    parser.add_argument("--issue-date", default=None)
    parser.add_argument(
        "--pipeline",
        default=None,
        choices=PIPELINE_CHOICES,
        help=(
            "конвейер: new или legacy; по умолчанию значение "
            f"{PIPELINE_ENV} или new"
        ),
    )
    parser.add_argument("--cutoff", default=None)
    parser.add_argument("--archive-dir", default=str(DEFAULT_ARCHIVE_DIR))
    parser.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="не переиспользовать сохранённый пул и контрольные точки",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    load_environment()

    try:
        pipeline = resolve_pipeline(args.pipeline)
    except ValueError as exc:
        print(f"Ошибка конфигурации: {exc}", file=sys.stderr)
        return EXIT_CONFIG

    try:
        cutoff = _parse_cutoff(args.cutoff) if args.cutoff else None
    except ValueError as exc:
        print(f"Ошибка аргументов: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    issue_date = args.issue_date or (
        cutoff.date().isoformat() if cutoff is not None else _now_utc().date().isoformat()
    )

    print(
        f"Ежедневный выпуск: дата {issue_date}, конвейер {pipeline}, "
        f"cutoff {_utc_text(cutoff) if cutoff else 'из окна даты'}"
    )
    try:
        result = run_daily(
            issue_date=issue_date,
            pipeline=pipeline,
            cutoff=cutoff,
            archive_dir=args.archive_dir,
            state_dir=args.state_dir,
            resume=not args.no_resume,
        )
    except Exception as exc:  # noqa: BLE001 — сбой не должен терять отчёт
        print(f"Критическая ошибка: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_STAGE_FAILED

    print(
        f"Итог: статус {result.status}, опубликовано "
        f"{'да' if result.created else 'нет'}"
        + (f", файл {result.path}" if result.path else "")
    )
    for reason in result.blocking:
        print(f"Причина not_ready: {reason}", file=sys.stderr)
    for limit in result.limits:
        print(f"Ограничение: {limit}")
    for name, message in result.stage_errors.items():
        print(f"Ошибка этапа {name}: {message}", file=sys.stderr)

    _emit_github_outputs(result)
    if result.created:
        return EXIT_OK
    if result.stage_errors:
        return EXIT_STAGE_FAILED
    # Пустой день или отсутствие пригодных материалов — не сбой CI.
    return EXIT_OK


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    raise SystemExit(main())
