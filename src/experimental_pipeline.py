"""Сквозной конвейер NewsDigest: RSS и поиск → отбор → обогащение → аналитика.

Отдельная точка входа, которая соединяет уже готовые этапы:

1. RSS-сбор (:mod:`src.news_pipeline`, :mod:`src.publication`) и активный
   поиск (:mod:`src.active_search`);
2. единый пул кандидатов (:mod:`src.candidate_pool`);
3. редакционный отбор событий (:mod:`src.editorial_selection`);
4. информационное обогащение (:mod:`src.enrichment`);
5. аналитическая редакция (:mod:`src.analytical_edition`);
6. Markdown-рендер существующим рендерером.

Модуль не переписывает этапы и не дублирует их бизнес-логику: он только
вызывает их в одном прогоне, считает время и возвращает результат. С пакета
3.5 этот оркестратор используется производственной точкой входа
:mod:`src.daily`; параметры ``experiment_label`` и сохранение артефактов
эксперимента остались для офлайн-прогонов и отчётов.

Запуск ручного прогона из корня проекта::

    python -m src.experimental_pipeline --out .experiments/3.4 \
        --issue-date 2026-12-06 --cutoff 2026-12-06T10:00:00Z

Файлы эксперимента:

* ``digest.md`` — выпуск, отрендеренный существующим рендерером, плюс
  служебный раздел композиции;
* ``report.md`` — воронка, время этапов, расход API и токенов, ограничения;
* ``candidates.json`` — исходный пул с заголовками, описаниями, датами и
  ссылками;
* ``selection.json`` — отобранные события, оценки S и ID публикаций;
* ``evidence.json`` — метаданные доказательной базы без полных текстов;
* ``edition.json`` — структурированный итог аналитики с C/R и композицией.

Секреты, полные тексты сторонних статей и ключ API не сохраняются.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import httpx

from .active_search import SearchRunResult, SearchStats, collect_search_publications
from .analytical_edition import (
    AnalyticalCheckpoint,
    AnalyticalConfig,
    AnalyticalEditionError,
    AnalyticalIssue,
    AnalyticalStats,
    render_issue_markdown,
    run_analytical_edition,
)
from .candidate_pool import CandidatePool, PoolStats, build_candidate_pool
from .deepseek_client import load_environment
from .editorial import load_issue_history
from .editorial_selection import (
    S_ADDITIONAL_THRESHOLD,
    S_LEAD_THRESHOLD,
    S_MAIN_THRESHOLD,
    SelectionCheckpoint,
    SelectionConfig,
    SelectionError,
    SelectionResult,
    SelectionStats,
    plan_batches,
    prepare_candidates,
    select_events,
)
from .enrichment import EnrichmentConfig, EnrichmentResult, enrich_events
from .main import truncate_summary
from .news_pipeline import PipelineResult, collect_news
from .publication import Publication, build_publications, date_precision
from .rss_collector import _normalize_link
from .search_config import load_search_config, time_window
from .themes import TOPIC_LABELS
from .topic_classifier import TopicHint

__all__ = [
    "DEFAULT_ISSUE_DATE",
    "DEFAULT_OUTPUT_DIR",
    "ExperimentRun",
    "RecordingClient",
    "RssSnapshot",
    "build_report",
    "load_candidates_pool",
    "main",
    "run_experiment",
    "write_artifacts",
]

#: Каталог эксперимента по умолчанию (относительно корня проекта).
DEFAULT_OUTPUT_DIR = Path(".experiments/3.4")

#: Конфигурация источников и активного поиска.
DEFAULT_SOURCES_PATH = Path("config/sources.yaml")
DEFAULT_SEARCH_PATH = Path("config/search.yaml")

#: Предел описания в ``candidates.json``: это описание, а не полный текст.
DESCRIPTION_LIMIT = 500

#: Тариф Search и Fetch API, долларов за 1000 успешных запросов
#: (``config/search.yaml`` и ``src/search_client.py``).
REQUEST_COST_PER_1000 = 0.75

#: Тайм-аут общего HTTP-клиента прогона, секунды. Увеличен относительно
#: клиентского значения: ответ отбора на 8192 токена и аналитики на 16384
#: генерируется дольше, чем прежние 1200/4000.
CLIENT_TIMEOUT = 180.0


class RecordingClient:
    """Обёртка ``httpx.Client``, которая считает причины завершения ответов.

    Этапы принимают готовый клиент, поэтому обёртка не меняет их код. Для
    Chat Completions запоминаются HTTP-статусы и ``finish_reason`` — это
    позволяет отличить обрезанный ответ (``length``) от обычного (``stop``).
    Для Search и Fetch вызовы просто делегируются.
    """

    def __init__(self, inner: httpx.Client) -> None:
        self._inner = inner
        self.stage = "other"
        self.finish_reasons: Counter[str] = Counter()
        self.finish_by_stage: dict[str, Counter[str]] = {}
        self.chat_statuses: Counter[int] = Counter()
        self.chat_by_stage: Counter[str] = Counter()
        self.usage_by_stage: dict[str, dict[str, int]] = {}
        self.chat_requests = 0

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        """Выполнить запрос и запомнить метаданные ответа чата."""
        response = self._inner.post(url, **kwargs)
        if str(url).endswith("/chat/completions"):
            self.chat_requests += 1
            self.chat_by_stage[self.stage] += 1
            self.chat_statuses[response.status_code] += 1
            if response.status_code < 400:
                reason = "unparsed"
                try:
                    payload = response.json()
                    choice = (payload.get("choices") or [{}])[0]
                    value = choice.get("finish_reason")
                    if isinstance(value, str):
                        reason = value
                    elif value is None:
                        reason = "none"
                    usage = payload.get("usage")
                    if isinstance(usage, dict):
                        bucket = self.usage_by_stage.setdefault(
                            self.stage,
                            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                        )
                        for name in bucket:
                            amount = usage.get(name)
                            if isinstance(amount, int) and not isinstance(
                                amount, bool
                            ):
                                bucket[name] += amount
                except (ValueError, AttributeError, TypeError):
                    reason = "unparsed"
                self.finish_reasons[reason] += 1
                self.finish_by_stage.setdefault(self.stage, Counter())[
                    reason
                ] += 1
        return response

    def __getattr__(self, name: str) -> Any:
        """Делегировать остальные методы внутреннему клиенту."""
        return getattr(self._inner, name)


@dataclass(slots=True)
class RssSnapshot:
    """Сводка RSS-сбора, восстановленная из ``candidates.json``.

    При возобновлении эксперимента RSS повторно не запускается, но отчёт
    должен сохранить те же счётчики источников, что и первый прогон.
    """

    enabled_sources: int = 0
    sources_ok: int = 0
    sources_failed: int = 0
    technical_duplicates: list[Any] = field(default_factory=list)
    errors: list[Any] = field(default_factory=list)


@dataclass(slots=True)
class ExperimentRun:
    """Всё, что удалось получить за один сквозной прогон.

    Атрибуты:
        issue_date: Дата выпуска ``YYYY-MM-DD``.
        cutoff: Зафиксированная граница прогона в UTC.
        started_at: Момент старта прогона в UTC.
        experiment_label: Метка пакета эксперимента для отчёта (``3.4``,
            ``3.4.1``).
        finished_at: Момент завершения прогона в UTC.
        rss: Результат RSS-сбора.
        rss_publications: Публикации RSS, полученные из результата сбора.
        search: Результат активного поиска.
        pool: Единый пул кандидатов.
        selection: Результат редакционного отбора.
        enrichment: Результат обогащения.
        issue: Результат аналитической редакции.
        timings: Длительность этапов, секунды.
        errors: Ошибки этапов, которые не прервали весь прогон.
        finish_reasons: Причины завершения ответов модели.
        chat_requests: Сколько запросов чата отправлено.
        selection_config: Конфигурация отбора этого прогона.
        selection_stats: Статистика отбора. Сохраняется и при исключении
            этапа, чтобы диагностика не терялась.
        selection_failures: Причины отказов отбора по пакетам.
        selection_usage: Расход токенов отбора по данным API.
        selection_requests: Сколько запросов чата сделал отбор.
        analytical_stats: Статистика аналитики. Сохраняется и при исключении
            этапа.
        resume: Откуда восстановлен прогон (если возобновлялся).
        probe: Пробный запрос отбора, выполненный до возобновления.
        enrichment_config: Конфигурация обогащения этого прогона.
        analytical_config: Конфигурация аналитики этого прогона.
        history: Сводка предыдущих выпусков для межвыпускной дедупликации.
        analytical_checkpoint_path: Файл контрольной точки аналитики.
        search_enabled: Был ли активный поиск частью информационного сбора.
    """

    issue_date: str
    cutoff: datetime
    started_at: datetime
    experiment_label: str = "3.4"
    finished_at: datetime | None = None
    rss: PipelineResult | None = None
    rss_publications: list[Publication] = field(default_factory=list)
    search: SearchRunResult | None = None
    pool: CandidatePool | None = None
    selection: SelectionResult | None = None
    enrichment: EnrichmentResult | None = None
    issue: AnalyticalIssue | None = None
    timings: dict[str, float] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    finish_reasons: Counter[str] = field(default_factory=Counter)
    finish_by_stage: dict[str, Counter[str]] = field(default_factory=dict)
    chat_statuses: Counter[int] = field(default_factory=Counter)
    chat_by_stage: Counter[str] = field(default_factory=Counter)
    usage_by_stage: dict[str, dict[str, int]] = field(default_factory=dict)
    selection_plan: dict[str, Any] = field(default_factory=dict)
    chat_requests: int = 0
    selection_config: SelectionConfig = field(default_factory=SelectionConfig)
    selection_stats: SelectionStats | None = None
    selection_failures: list[str] = field(default_factory=list)
    selection_usage: dict[str, int] = field(default_factory=dict)
    selection_requests: int = 0
    analytical_stats: AnalyticalStats | None = None
    resume: dict[str, Any] = field(default_factory=dict)
    probe: dict[str, Any] = field(default_factory=dict)
    enrichment_config: EnrichmentConfig = field(default_factory=EnrichmentConfig)
    analytical_config: AnalyticalConfig = field(
        default_factory=AnalyticalConfig
    )
    history: Any = None
    analytical_checkpoint_path: str | None = None
    search_enabled: bool = True


@contextmanager
def _timer(run: ExperimentRun, name: str) -> Iterator[None]:
    """Измерить длительность этапа и записать её в ``run.timings``."""
    started = time.perf_counter()
    try:
        yield
    finally:
        run.timings[name] = round(time.perf_counter() - started, 3)


def _collect_rss(sources_path: Path) -> tuple[PipelineResult, list[Publication]]:
    """Собрать RSS и превратить результат в публикации.

    Отдельная функция нужна как точка подмены в офлайн-тестах.
    """
    result = collect_news(sources_path)
    return result, build_publications(result)


def _collect_search(
    issue_date: str,
    cutoff: datetime,
    search_path: Path,
    *,
    enabled: bool = True,
) -> SearchRunResult:
    """Выполнить активный поиск с явно включённым режимом.

    Конфигурация не меняется: ``enabled=True`` передаётся только этому
    экспериментальному прогону.
    """
    return collect_search_publications(
        issue_date,
        config_path=search_path,
        enabled=enabled,
        now=cutoff,
    )


def load_candidates_pool(
    path: str | Path,
) -> tuple[dict[str, Any], CandidatePool, SearchRunResult | None, RssSnapshot]:
    """Восстановить пул кандидатов из сохранённого ``candidates.json``.

    Это минимальное возобновление: RSS и активный поиск повторно не
    запускаются, а публикации, статистика пула, поиска и RSS берутся из
    сохранённого файла. Полных текстов статей в файле нет — только описания
    в пределах сохранённого лимита.

    Аргументы:
        path: Путь к ``candidates.json`` предыдущего прогона.

    Возвращает:
        Кортеж ``(сохранённый payload, пул, результат поиска или None,
        сводка RSS)``.

    Исключения:
        OSError: файл не читается.
        ValueError: файл не является сохранённым пулом.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("candidates.json: ожидался объект")
    records = payload.get("publications")
    if not isinstance(records, list):
        raise ValueError("candidates.json: нет списка publications")

    publications: list[Publication] = []
    hints: dict[str, TopicHint] = {}
    for item in records:
        if not isinstance(item, dict) or not item.get("publication_id"):
            continue
        link = str(item.get("link") or "")
        # Значимые метаданные источника восстанавливаются вместе с пулом:
        # без independence_group и dedupe_group копии одного материала
        # выглядели бы независимыми подтверждениями (8.3.2), а без
        # feed_url/topics терялась бы привязка источника к конфигурации.
        publication = Publication(
            publication_id=str(item["publication_id"]),
            source_id=str(item.get("source_id") or ""),
            source_name=item.get("source_name"),
            feed_url=str(item.get("feed_url") or ""),
            independence_group=item.get("independence_group"),
            dedupe_group=item.get("dedupe_group"),
            topics=list(item.get("topics") or ()),
            tier=item.get("tier"),
            reliability=item.get("reliability"),
            title=str(item.get("title") or ""),
            link=link,
            normalized_link=_normalize_link(link),
            summary=item.get("description"),
            published=item.get("published"),
            collected_at=str(item.get("collected_at") or ""),
            origin=str(item.get("origin") or "rss"),
            search_topic=item.get("search_topic"),
            authority=item.get("authority"),
            source_domain=item.get("source_domain"),
        )
        publications.append(publication)
        topic = item.get("topic")
        if isinstance(topic, str) and topic:
            hints[publication.publication_id] = TopicHint(
                topic=topic,
                confidence="confident",
                score=0,
                second_score=0,
            )

    saved_pool_stats = payload.get("stats")
    try:
        pool_stats = (
            PoolStats(**saved_pool_stats)
            if isinstance(saved_pool_stats, dict)
            else PoolStats(total=len(publications))
        )
    except TypeError:
        pool_stats = PoolStats(total=len(publications))
    pool = CandidatePool(publications=publications, hints=hints, stats=pool_stats)

    search: SearchRunResult | None = None
    search_payload = payload.get("search")
    search_publications = [
        publication
        for publication in publications
        if publication.origin == "search"
    ]
    if isinstance(search_payload, dict) and search_payload:
        try:
            search_stats = SearchStats(**search_payload)
        except TypeError:
            search_stats = SearchStats(
                queries_run=pool_stats.queries_planned,
                queries_ok=pool_stats.queries_ok,
                queries_failed=pool_stats.queries_failed,
            )
        search = SearchRunResult(
            publications=search_publications, stats=search_stats
        )
    elif search_publications:
        search = SearchRunResult(
            publications=search_publications, stats=SearchStats()
        )

    rss_payload = payload.get("rss")
    rss_info = rss_payload if isinstance(rss_payload, dict) else {}
    rss = RssSnapshot(
        enabled_sources=int(rss_info.get("sources_enabled") or 0),
        sources_ok=int(rss_info.get("sources_ok") or 0),
        sources_failed=int(rss_info.get("sources_failed") or 0),
        technical_duplicates=[],
        errors=list(rss_info.get("errors") or []),
    )
    return payload, pool, search, rss


def run_experiment(
    *,
    issue_date: str,
    cutoff: datetime,
    sources_path: str | Path = DEFAULT_SOURCES_PATH,
    search_path: str | Path = DEFAULT_SEARCH_PATH,
    resume_from: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    analytical_checkpoint_path: str | Path | None = None,
    history_dir: str | Path | None = None,
    selection_config: SelectionConfig | None = None,
    enrichment_config: EnrichmentConfig | None = None,
    analytical_config: AnalyticalConfig | None = None,
    experiment_label: str = "3.4",
    probe: dict[str, Any] | None = None,
    search_enabled: bool = True,
) -> ExperimentRun:
    """Выполнить один сквозной прогон нового конвейера.

    Аргументы:
        issue_date: Дата выпуска ``YYYY-MM-DD``.
        cutoff: Зафиксированная граница прогона; должна быть с часовым
            поясом. Приводится к UTC.
        sources_path: Путь к ``sources.yaml``.
        search_path: Путь к ``search.yaml``.
        resume_from: Сохранённый ``candidates.json``. Если задан, RSS и
            активный поиск не запускаются, а пул восстанавливается из файла.
        checkpoint_path: JSON контрольной точки успешных пакетов отбора.
            Пакеты из неё повторно не запрашиваются.
        analytical_checkpoint_path: JSON контрольной точки успешных пакетов
            аналитики. Без него повторный запуск за ту же дату заново
            оплачивает уже полученные пакеты.
        history_dir: Каталог архива выпусков. По нему собирается история для
            межвыпускной дедупликации. ``None`` — проверка не выполняется
            (например, в экспериментальном прогоне).
        selection_config: Конфигурация отбора; ``None`` — значения по
            умолчанию (бюджет ответа 8192 токена).
        enrichment_config: Конфигурация обогащения; ``None`` — остаток
            общего поискового бюджета считается по потраченным запросам.
        analytical_config: Конфигурация аналитики; ``None`` — по умолчанию
            (бюджет ответа 16384 токена).
        experiment_label: Метка пакета эксперимента для отчёта.
        probe: Сводка пробного запроса отбора (длительность, usage), если он
            выполнялся до возобновления.
        search_enabled: Включать ли активный поиск в информационный сбор.

    Возвращает:
        :class:`ExperimentRun` с результатами всех этапов, которые удалось
        выполнить. Ошибка отдельного этапа записывается в ``errors`` и не
        маскируется: последующие этапы, требующие его результата, не
        выполняются.

    Исключения:
        ValueError: некорректная дата выпуска, cutoff без часового пояса
            или cutoff, не совпадающий с сохранённым пулом при возобновлении.
    """
    try:
        datetime.strptime(issue_date, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(
            f"issue_date: ожидался формат YYYY-MM-DD, получено {issue_date!r}"
        ) from exc
    if cutoff.tzinfo is None:
        raise ValueError("cutoff: нужен часовой пояс (например, +00:00)")

    run = ExperimentRun(
        issue_date=issue_date,
        cutoff=cutoff.astimezone(timezone.utc).replace(microsecond=0),
        started_at=datetime.now(timezone.utc),
        experiment_label=experiment_label,
        selection_config=selection_config or SelectionConfig(),
        analytical_config=analytical_config or AnalyticalConfig(),
        probe=dict(probe or {}),
        search_enabled=search_enabled,
    )
    # Окно обогащения берётся из конфигурации поиска: тот же lookback и
    # запас, что и у активного поиска, плюс точный cutoff для отсечения
    # сведений, появившихся после окончания информационного окна.
    window_after: Any = None
    window_before: Any = None
    try:
        search_config = load_search_config(Path(search_path))
        window_after, window_before = time_window(
            issue_date,
            lookback_days=search_config.lookback_days,
            lookahead_days=search_config.lookahead_days,
        )
    except Exception:  # noqa: BLE001 — окно не критично для прогона
        window_after, window_before = None, None
    base_enrichment = enrichment_config or EnrichmentConfig()
    run.enrichment_config = replace(
        base_enrichment,
        cutoff=run.cutoff,
        window_after=window_after,
        window_before=window_before,
    )
    # Аналитика должна знать окно: источник, опубликованный после cutoff,
    # не подтверждает материал.
    run.analytical_config = replace(
        run.analytical_config, cutoff=run.cutoff
    )
    checkpoint = (
        SelectionCheckpoint.load(checkpoint_path)
        if checkpoint_path is not None
        else None
    )
    analytical_checkpoint = (
        AnalyticalCheckpoint.load(analytical_checkpoint_path)
        if analytical_checkpoint_path is not None
        else None
    )
    run.analytical_checkpoint_path = (
        str(analytical_checkpoint_path)
        if analytical_checkpoint_path is not None
        else None
    )

    with httpx.Client(
        timeout=CLIENT_TIMEOUT, follow_redirects=True
    ) as inner_client:
        client = RecordingClient(inner_client)

        if resume_from is not None:
            payload, pool, search, rss = load_candidates_pool(resume_from)
            saved_cutoff = payload.get("cutoff")
            used_cutoff = _utc_text(run.cutoff)
            if (
                isinstance(saved_cutoff, str)
                and saved_cutoff
                and saved_cutoff != used_cutoff
            ):
                raise ValueError(
                    "cutoff: сохранённый пул собран при "
                    f"{saved_cutoff}, а прогон просит {used_cutoff}"
                )
            run.pool = pool
            run.search = search
            run.rss = rss
            run.rss_publications = [
                publication
                for publication in pool.publications
                if publication.origin == "rss"
            ]
            run.resume = {
                "source": str(resume_from),
                "saved_cutoff": saved_cutoff,
                "cutoff": used_cutoff,
                "publications": len(pool.publications),
                "checkpoint": (
                    str(checkpoint_path) if checkpoint_path is not None else None
                ),
                "checkpoint_batches": len(checkpoint) if checkpoint else 0,
            }
        else:
            try:
                with _timer(run, "rss"):
                    run.rss, run.rss_publications = _collect_rss(
                        Path(sources_path)
                    )
            except Exception as exc:  # noqa: BLE001 — ошибка этапа, не прогона
                run.errors["rss"] = f"{type(exc).__name__}: {exc}"

            try:
                with _timer(run, "search"):
                    run.search = _collect_search(
                        issue_date,
                        run.cutoff,
                        Path(search_path),
                        enabled=search_enabled,
                    )
            except Exception as exc:  # noqa: BLE001
                run.errors["search"] = f"{type(exc).__name__}: {exc}"

            try:
                with _timer(run, "pool"):
                    run.pool = build_candidate_pool(
                        run.rss_publications,
                        run.search.publications if run.search else (),
                        search_stats=run.search.stats if run.search else None,
                    )
            except Exception as exc:  # noqa: BLE001
                run.errors["pool"] = f"{type(exc).__name__}: {exc}"

        if run.pool is not None:
            client.stage = "selection"
            try:
                with _timer(run, "selection"):
                    run.selection = select_events(
                        run.pool,
                        config=run.selection_config,
                        client=client,
                        checkpoint=checkpoint,
                    )
            except SelectionError as exc:
                # Исключение несёт статистику, usage и причины отказов:
                # сбой этапа не должен стирать диагностику прогона.
                run.errors["selection"] = f"{type(exc).__name__}: {exc}"
                run.selection_stats = exc.stats
                run.selection_failures = list(exc.failures)
                run.selection_usage = dict(exc.usage)
                run.selection_requests = (
                    exc.stats.requests if exc.stats is not None else 0
                )
            except Exception as exc:  # noqa: BLE001
                run.errors["selection"] = f"{type(exc).__name__}: {exc}"
                run.selection_failures = [str(exc)]
                run.selection_requests = client.chat_by_stage.get(
                    "selection", 0
                )

            if run.selection is not None:
                run.selection_stats = run.selection.stats
                run.selection_failures = list(
                    run.selection.stats.failed_batches
                )
                run.selection_usage = {
                    "prompt_tokens": run.selection.stats.prompt_tokens,
                    "completion_tokens": run.selection.stats.completion_tokens,
                    "total_tokens": run.selection.stats.total_tokens,
                }
                run.selection_requests = run.selection.stats.requests
            elif run.selection_stats is None:
                # Статистики нет вовсе (например, ошибка до первого ответа).
                # План считается теми же публичными функциями на том же пуле,
                # чтобы воронка не теряла очистку и число пакетов.
                try:
                    candidates, noise, duplicates = prepare_candidates(
                        run.pool.publications
                    )
                    batches, unsent = plan_batches(
                        candidates,
                        run.pool.hints,
                        run.selection_config,
                    )
                    run.selection_plan = {
                        "candidates": len(candidates),
                        "noise_dropped": dict(noise),
                        "duplicates_dropped": duplicates,
                        "batches": len(batches),
                        "batch_sizes": [len(batch) for batch in batches],
                        "planned_sent": sum(len(batch) for batch in batches),
                        "unsent": unsent,
                        "source": "recomputed_from_pool",
                    }
                except Exception as plan_exc:  # noqa: BLE001
                    run.errors["selection_plan"] = (
                        f"{type(plan_exc).__name__}: {plan_exc}"
                    )

        if run.selection is not None:
            if enrichment_config is None:
                # Целевой поиск обогащения получает ровно тот остаток общего
                # бюджета, который не израсходовал активный поиск.
                shared_used = (
                    run.search.stats.queries_run
                    if run.search is not None
                    else 0
                )
                run.enrichment_config = replace(
                    run.enrichment_config,
                    shared_search_used=min(
                        shared_used,
                        run.enrichment_config.search_budget_total,
                    ),
                )
            try:
                with _timer(run, "enrichment"):
                    run.enrichment = enrich_events(
                        run.selection,
                        config=run.enrichment_config,
                        client=client,
                    )
            except Exception as exc:  # noqa: BLE001
                run.errors["enrichment"] = f"{type(exc).__name__}: {exc}"

        if run.enrichment is not None:
            client.stage = "analytical"
            if history_dir is not None:
                try:
                    run.history = load_issue_history(
                        Path(history_dir), issue_date
                    )
                except Exception as exc:  # noqa: BLE001
                    run.errors["history"] = f"{type(exc).__name__}: {exc}"
            try:
                with _timer(run, "analytical"):
                    run.issue = run_analytical_edition(
                        run.enrichment,
                        config=run.analytical_config,
                        client=client,
                        checkpoint=analytical_checkpoint,
                        history=run.history,
                    )
            except AnalyticalEditionError as exc:
                run.errors["analytical"] = f"{type(exc).__name__}: {exc}"
                run.analytical_stats = exc.stats
            except Exception as exc:  # noqa: BLE001
                run.errors["analytical"] = f"{type(exc).__name__}: {exc}"

        if run.issue is not None:
            run.analytical_stats = run.issue.stats

        run.chat_requests = client.chat_requests
        run.finish_reasons = client.finish_reasons
        run.finish_by_stage = client.finish_by_stage
        run.chat_statuses = client.chat_statuses
        run.chat_by_stage = client.chat_by_stage
        run.usage_by_stage = client.usage_by_stage

    run.finished_at = datetime.now(timezone.utc)
    return run


# ----------------------------------------------------------------------
# Артефакты эксперимента
# ----------------------------------------------------------------------


def _utc_text(moment: datetime) -> str:
    """Момент в ISO 8601 UTC с ``Z``."""
    return moment.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def _write_json(path: Path, payload: Any) -> None:
    """Записать JSON без ASCII-экранирования."""
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _publication_record(
    publication: Publication,
    pool: CandidatePool | None,
) -> dict[str, Any]:
    """Компактная запись публикации для ``candidates.json``.

    Описание сокращается до :data:`DESCRIPTION_LIMIT`: в файл попадает
    описание, а не полный текст статьи.
    """
    hint = pool.hints.get(publication.publication_id) if pool else None
    summary = truncate_summary(publication.summary, DESCRIPTION_LIMIT)
    return {
        "publication_id": publication.publication_id,
        "title": publication.title,
        "description": summary,
        "description_truncated": (
            publication.summary is not None
            and summary is not None
            and len(summary) < len(publication.summary)
        ),
        "published": publication.published,
        "date_precision": date_precision(publication.published),
        "link": publication.link,
        "origin": publication.origin,
        "source_id": publication.source_id,
        "source_name": publication.source_name,
        # Значимые метаданные источника: без них восстановленный пул теряет
        # независимость происхождения и группу склейки, и дедупликация
        # считает копии одного материала разными подтверждениями.
        "feed_url": publication.feed_url,
        "independence_group": publication.independence_group,
        "dedupe_group": publication.dedupe_group,
        "topics": list(publication.topics),
        "collected_at": publication.collected_at,
        "source_domain": publication.source_domain,
        "search_topic": publication.search_topic,
        "topic": hint.topic if hint else None,
        "topic_label": (
            TOPIC_LABELS.get(hint.topic, hint.topic) if hint else None
        ),
        "tier": publication.tier,
        "reliability": publication.reliability,
        "authority": publication.authority,
    }


def _rss_error_record(item: Any) -> dict[str, Any]:
    """Запись ошибки RSS для JSON: объект или уже сохранённый словарь."""
    if isinstance(item, dict):
        return {
            "source_id": item.get("source_id"),
            "url": item.get("url"),
            "error_type": item.get("error_type"),
            "message": item.get("message"),
        }
    return {
        "source_id": getattr(item, "source_id", None),
        "url": getattr(item, "url", None),
        "error_type": getattr(item, "error_type", None),
        "message": getattr(item, "message", None),
    }


def build_candidates_payload(run: ExperimentRun) -> dict[str, Any]:
    """Содержимое ``candidates.json``."""
    pool = run.pool
    publications = list(pool.publications) if pool else list(
        run.rss_publications
    )
    return {
        "issue_date": run.issue_date,
        "cutoff": _utc_text(run.cutoff),
        "description_limit": DESCRIPTION_LIMIT,
        "stats": pool.stats.as_dict() if pool else {},
        "coverage": pool.coverage_lines() if pool else [],
        "rss": {
            "sources_enabled": run.rss.enabled_sources if run.rss else None,
            "sources_ok": run.rss.sources_ok if run.rss else None,
            "sources_failed": run.rss.sources_failed if run.rss else None,
            "technical_duplicates": (
                len(run.rss.technical_duplicates) if run.rss else None
            ),
            "errors": (
                [
                    _rss_error_record(item)
                    for item in run.rss.errors
                ]
                if run.rss
                else []
            ),
        },
        "search": run.search.stats.as_dict() if run.search else {},
        "publications": [
            _publication_record(publication, pool)
            for publication in publications
        ],
    }


def build_selection_payload(run: ExperimentRun) -> dict[str, Any]:
    """Содержимое ``selection.json``.

    Статистика, usage, количество запросов, ``finish_reason`` и причины
    отказов сохраняются и при исключении этапа.
    """
    selection = run.selection
    stats = selection.stats if selection else run.selection_stats
    payload: dict[str, Any] = {
        "issue_date": run.issue_date,
        "cutoff": _utc_text(run.cutoff),
        "config": {
            **{
                name: getattr(run.selection_config, name)
                for name in (
                    "input_budget_tokens",
                    "output_budget_tokens",
                    "max_events",
                    "summary_chars",
                    "max_batches",
                    "temperature",
                    "model",
                    "min_significance",
                )
            },
            "thresholds": {
                "lead": S_LEAD_THRESHOLD,
                "main": S_MAIN_THRESHOLD,
                "additional": S_ADDITIONAL_THRESHOLD,
            },
        },
        "status": "ok" if selection is not None else "failed",
        "error": run.errors.get("selection"),
        "stats": stats.as_dict() if stats else {},
        "requests": (
            stats.requests if stats else run.selection_requests
        ),
        "finish_reasons": (
            dict(stats.finish_reasons)
            if stats
            else dict(run.finish_by_stage.get("selection", {}))
        ),
        "usage": (
            {
                "prompt_tokens": stats.prompt_tokens,
                "completion_tokens": stats.completion_tokens,
                "total_tokens": stats.total_tokens,
            }
            if stats
            else dict(run.selection_usage)
        ),
        "failures": list(
            stats.failed_batches if stats else run.selection_failures
        ),
        "plan": run.selection_plan or None,
        "stats_note": (
            "Статистика этапа не вернулась из-за исключения; plan "
            "восстановлен по пулу теми же функциями."
            if stats is None and run.selection_plan
            else None
        ),
        "resume": dict(run.resume) if run.resume else None,
        "events": [event.as_dict() for event in selection.events]
        if selection
        else [],
        "publications_used": (
            [
                {
                    "publication_id": publication.publication_id,
                    "title": publication.title,
                    "link": publication.link,
                    "published": publication.published,
                    "source_name": publication.source_name,
                }
                for publication in selection.publications.values()
            ]
            if selection
            else []
        ),
    }
    return payload


def build_evidence_payload(run: ExperimentRun) -> dict[str, Any]:
    """Содержимое ``evidence.json`` без полных текстов источников."""
    if run.enrichment is None:
        note = (
            "Обогащение не выполнялось: отбор не дал событий."
            if run.selection is None
            else "Обогащение не выполнялось: нет данных."
        )
        return {
            "issue_date": run.issue_date,
            "cutoff": _utc_text(run.cutoff),
            "texts_included": False,
            "events": [],
            "stats": {},
            "notes": [note],
        }
    payload = run.enrichment.as_dict(include_text=False)
    payload.update(
        {
            "issue_date": run.issue_date,
            "cutoff": _utc_text(run.cutoff),
            "texts_included": False,
            "config": run.enrichment.config.as_dict(),
        }
    )
    return payload


def build_edition_payload(run: ExperimentRun) -> dict[str, Any]:
    """Содержимое ``edition.json`` с C/R и композицией."""
    issue = run.issue
    if issue is None:
        return {
            "issue_date": run.issue_date,
            "cutoff": _utc_text(run.cutoff),
            "status": "not_ready",
            "status_label": "не сформирован",
            "config": run.analytical_config.as_dict(),
            "materials_not_rendered": [],
            "error": run.errors.get("analytical")
            or run.errors.get("selection"),
            "error_stage": (
                "analytical"
                if "analytical" in run.errors
                else ("selection" if "selection" in run.errors else None)
            ),
            "note": "Аналитическая редакция не выполнялась: нет событий.",
        }
    payload = issue.as_dict()
    payload.update(
        {
            "issue_date": run.issue_date,
            "cutoff": _utc_text(run.cutoff),
            "config": issue.config.as_dict(),
            "materials_not_rendered": [],
            "rendered_event_ids": [
                material.event_id for material in issue.materials
            ],
        }
    )
    return payload


def _composition_appendix(
    run: ExperimentRun,
    materials_not_rendered: Iterable[str],
) -> str:
    """Служебный раздел с композицией и C/R, которого нет в рендерере."""
    issue = run.issue
    if issue is None:
        return ""
    lines = [
        "",
        "---",
        "",
        "## Служебный раздел эксперимента",
        "",
        f"Раздел добавлен точкой входа {run.experiment_label}; "
        "в публикацию он не входит.",
        "",
        f"Статус выпуска: **{issue.status}** ({issue.status_label}).",
        "",
    ]
    if issue.day_picture:
        lines.extend(["**Картина дня.** " + issue.day_picture, ""])

    def material_line(material: Any, label: str = "") -> str:
        prefix = f"{label}: " if label else ""
        return (
            f"- {prefix}`{material.event_id}` — {material.title} "
            f"(S={material.significance:g}, {material.c} / {material.r}, "
            f"формат {material.format})"
        )

    if issue.lead is not None:
        lines.append(material_line(issue.lead, "Ведущее"))
    if issue.main:
        lines.append("")
        lines.append("Главный блок:")
        lines.extend(material_line(material) for material in issue.main)
    if issue.additional:
        lines.append("")
        lines.append("Дополнительно:")
        lines.extend(
            material_line(material) for material in issue.additional
        )
    checkpoints = list(issue.checkpoints)
    if checkpoints:
        lines.extend(["", "Контрольные точки:"])
        lines.extend(f"- {item}" for item in checkpoints)
    limits = list(issue.coverage_limits)
    if limits:
        lines.extend(["", "Ограничения охвата:"])
        lines.extend(f"- {item}" for item in limits)
    not_rendered = list(materials_not_rendered)
    if not_rendered:
        lines.extend(
            [
                "",
                "Не показано основным рендерером (нет подтверждённых фактов "
                "или публикаций отбора): " + ", ".join(not_rendered) + ".",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def _with_experiment_notice(markdown: str, run: ExperimentRun) -> str:
    """Пометить выпуск как экспериментальный сразу после заголовка."""
    lines = markdown.splitlines()
    notice = (
        f"> **Экспериментальный выпуск {run.experiment_label}.** "
        "Не публикуется. "
        f"Cutoff: {_utc_text(run.cutoff)}."
    )
    start = 0
    if lines and lines[0].strip() == "---":
        for index in range(1, len(lines)):
            if lines[index].strip() == "---":
                start = index + 1
                break
    for index in range(start, len(lines)):
        if lines[index].startswith("# "):
            return (
                "\n".join(
                    [*lines[: index + 1], "", notice, *lines[index + 1 :]]
                ).rstrip()
                + "\n"
            )
    return notice + "\n\n" + markdown


def _build_digest(run: ExperimentRun) -> str:
    """Markdown выпуска: существующий рендерер плюс служебный раздел."""
    if run.issue is None or run.selection is None:
        detail = run.errors.get("analytical") or run.errors.get(
            "selection", "выпуск не сформирован"
        )
        return (
            f"# NewsDigest — {run.issue_date}\n\n"
            f"> **Экспериментальный выпуск {run.experiment_label}.** "
            f"Не публикуется. Cutoff: {_utc_text(run.cutoff)}.\n\n"
            "Экспериментальный выпуск не сформирован.\n\n"
            f"Причина: {detail}\n"
        )
    markdown = render_issue_markdown(
        run.issue,
        run.enrichment if run.enrichment is not None else run.selection,
        run.issue_date,
    )
    return _with_experiment_notice(markdown.rstrip() + "\n", run)


def write_artifacts(
    run: ExperimentRun,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Path]:
    """Сохранить все файлы эксперимента и вернуть их пути.

    Ничего вне ``output_dir`` не пишется; выпуск не публикуется.
    """
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "digest": directory / "digest.md",
        "report": directory / "report.md",
        "candidates": directory / "candidates.json",
        "selection": directory / "selection.json",
        "evidence": directory / "evidence.json",
        "edition": directory / "edition.json",
    }
    try:
        digest = _build_digest(run)
    except Exception as exc:  # noqa: BLE001 — отчёт важнее рендера
        run.errors["render"] = f"{type(exc).__name__}: {exc}"
        digest = (
            f"# NewsDigest — {run.issue_date}\n\n"
            "Экспериментальный выпуск не отрендерен.\n\n"
            f"Причина: {run.errors['render']}\n"
        )
    paths["digest"].write_text(digest, encoding="utf-8")
    _write_json(paths["candidates"], build_candidates_payload(run))
    _write_json(paths["selection"], build_selection_payload(run))
    _write_json(paths["evidence"], build_evidence_payload(run))
    _write_json(paths["edition"], build_edition_payload(run))
    paths["report"].write_text(build_report(run), encoding="utf-8")
    return paths


# ----------------------------------------------------------------------
# Отчёт
# ----------------------------------------------------------------------


def _counters(values: dict[str, int] | None) -> str:
    """Счётчики в виде ``код N · код M`` или «нет»."""
    if not values:
        return "нет"
    return " · ".join(f"{key} {value}" for key, value in values.items())


def _model_name(config: AnalyticalConfig) -> str:
    """Имя модели прогона."""
    return config.model or os.environ.get("DEEPSEEK_MODEL") or "deepseek-flash"


def build_report(run: ExperimentRun) -> str:
    """Собрать ``report.md``: воронка, время, расход, потери и ограничения."""
    rss_count = len(run.rss_publications)
    search_count = len(run.search.publications) if run.search else 0
    collected = rss_count + search_count
    pool_count = len(run.pool) if run.pool else 0
    selection = run.selection
    enrichment = run.enrichment
    issue = run.issue

    # Статистика этапа отбора берётся из результата, а при исключении —
    # из самого исключения: сбой не должен стирать диагностику.
    selection_stats = selection.stats if selection else run.selection_stats
    analytical_stats = issue.stats if issue else run.analytical_stats
    enriched = enrichment.stats.events_enriched if enrichment else 0
    partial = enrichment.stats.events_partial if enrichment else 0
    insufficient = (enrichment.stats.events_insufficient if enrichment else 0)
    admitted = issue.stats.materials_kept if issue else 0
    cleaned = (
        selection_stats.candidates
        if selection_stats
        else int(run.selection_plan.get("candidates", 0))
    )
    sent = (
        selection_stats.sent
        if selection_stats
        else int(run.selection_plan.get("planned_sent", 0))
    )
    selection_chat = run.chat_by_stage.get("selection", 0)
    events = len(selection.events) if selection else 0
    rendered = 0
    not_rendered: list[str] = []
    if issue is not None:
        rendered = len(issue.materials)
        not_rendered = list(issue.stats.render_mismatches)

    duration = (
        (run.finished_at - run.started_at).total_seconds()
        if run.finished_at
        else None
    )
    stage_sum = round(sum(run.timings.values()), 3)
    search_stats = run.search.stats if run.search else None
    enrichment_stats = enrichment.stats if enrichment else None
    issue_stats = issue.stats if issue else None

    selection_requests = (
        selection_stats.requests if selection_stats else selection_chat
    )
    analytical_requests = (
        issue_stats.batches
        if issue_stats
        else run.chat_by_stage.get("analytical", 0)
    )
    selection_success = (
        selection_stats.parsed_batches
        if selection_stats
        else sum(run.finish_by_stage.get("selection", Counter()).values())
    )
    analytical_success = (
        analytical_stats.requests
        if analytical_stats
        else sum(run.finish_by_stage.get("analytical", Counter()).values())
    )
    plan_available = bool(run.selection_plan)
    cleaned_note = (
        " (восстановлено по плану после сбоя)"
        if selection is None and plan_available
        else ""
    )
    reused = selection_stats.reused_batches if selection_stats else 0
    sent_note = (
        f" (из контрольной точки: {reused})" if reused else ""
    )
    search_ok = search_stats.queries_ok if search_stats else 0
    search_failed = search_stats.queries_failed if search_stats else 0
    targeted_attempts = (
        enrichment_stats.searches_used if enrichment_stats else 0
    )
    targeted_failed = (
        enrichment_stats.searches_failed if enrichment_stats else 0
    )
    targeted_ok = max(0, targeted_attempts - targeted_failed)
    search_attempts_total = (
        (search_stats.queries_run if search_stats else 0) + targeted_attempts
    )
    search_ok_total = search_ok + targeted_ok
    search_failed_total = search_failed + targeted_failed
    fetch_ok = enrichment_stats.fetches_ok if enrichment_stats else 0
    search_cost = search_ok_total * REQUEST_COST_PER_1000 / 1000
    fetch_cost = fetch_ok * REQUEST_COST_PER_1000 / 1000
    total_cost = search_cost + fetch_cost

    selection_usage = run.usage_by_stage.get("selection", {})
    analytical_usage = run.usage_by_stage.get("analytical", {})
    selection_prompt = (
        selection_stats.prompt_tokens
        if selection_stats
        else selection_usage.get("prompt_tokens", 0)
    )
    selection_completion = (
        selection_stats.completion_tokens
        if selection_stats
        else selection_usage.get("completion_tokens", 0)
    )
    analytical_prompt = (
        analytical_stats.prompt_tokens
        if analytical_stats
        else analytical_usage.get("prompt_tokens", 0)
    )
    analytical_completion = (
        analytical_stats.completion_tokens
        if analytical_stats
        else analytical_usage.get("completion_tokens", 0)
    )
    prompt_tokens = selection_prompt + analytical_prompt
    completion_tokens = selection_completion + analytical_completion
    selection_total = (
        selection_stats.total_tokens
        if selection_stats
        else selection_usage.get("total_tokens", 0)
    )
    analytical_total = (
        analytical_stats.total_tokens
        if analytical_stats
        else analytical_usage.get("total_tokens", 0)
    )
    total_tokens = selection_total + analytical_total

    # Причины завершения: у отбора есть собственный счётчик, включающий
    # пакеты, повторно использованные из контрольной точки. Счётчик клиента
    # видит только запросы текущего процесса.
    selection_finish = (
        dict(selection_stats.finish_reasons)
        if selection_stats
        else dict(run.finish_by_stage.get("selection", Counter()))
    )
    analytical_finish = (
        dict(analytical_stats.finish_reasons)
        if analytical_stats
        else dict(run.finish_by_stage.get("analytical", Counter()))
    )
    finish_by_stage: dict[str, dict[str, int]] = {}
    if selection_finish:
        finish_by_stage["selection"] = selection_finish
    if analytical_finish:
        finish_by_stage["analytical"] = analytical_finish
    finish_reasons: Counter[str] = Counter()
    for counters in finish_by_stage.values():
        finish_reasons.update(counters)

    lines: list[str] = [
        f"# NewsDigest — эксперимент {run.experiment_label}, "
        f"выпуск {run.issue_date}",
        "",
        "Один сквозной прогон нового конвейера. Выпуск не публиковался, "
        "производственный workflow не переключался.",
        "",
        "## Параметры прогона",
        "",
        "| Параметр | Значение |",
        "| --- | --- |",
        f"| Дата выпуска | {run.issue_date} |",
        f"| Зафиксированный cutoff (UTC) | {_utc_text(run.cutoff)} |",
        f"| Старт прогона (UTC) | {_utc_text(run.started_at)} |",
        (
            f"| Финиш прогона (UTC) | {_utc_text(run.finished_at)} |"
            if run.finished_at
            else "| Финиш прогона (UTC) | не завершён |"
        ),
        (
            f"| Длительность, с | {duration:.1f} |"
            if duration is not None
            else "| Длительность, с | — |"
        ),
        f"| Сумма измеренных этапов, с | {stage_sum:.1f} |",
        f"| Модель | {_model_name(run.analytical_config)} |",
        "| Thinking | выключен |",
        (
            "| Бюджет ответа отбора | "
            f"{run.selection_config.output_budget_tokens} токенов |"
        ),
        (
            "| Бюджет ответа аналитики | "
            f"{run.analytical_config.output_budget_tokens} токенов |"
        ),
        (
            "| Окно RSS | последние 48 ч от момента сбора; метки времени "
            "по UTC |"
        ),
        (
            "| Окно поиска | по `config/search.yaml`: after = дата выпуска − "
            "2 дня, before = дата выпуска + 1 день |"
        ),
        "",
    ]
    if run.resume:
        lines.extend(
            [
                f"Прогон возобновлён из `{run.resume.get('source')}`: "
                "RSS и активный поиск повторно не запускались, пул и "
                "статистика каналов взяты из сохранённого файла. "
                f"Пакетов отбора в контрольной точке: "
                f"{run.resume.get('checkpoint_batches', 0)}.",
                "",
            ]
        )
    if run.probe:
        probe = run.probe
        lines.extend(
            [
                "Пробный запрос отбора до возобновления: "
                f"{probe.get('duration_seconds', '—')} с, "
                f"finish_reason "
                f"{_counters(probe.get('finish_reasons') or {})}, "
                f"событий {probe.get('events_returned', '—')}, "
                f"токены prompt={probe.get('prompt_tokens', '—')} "
                f"completion={probe.get('completion_tokens', '—')} "
                f"total={probe.get('total_tokens', '—')}. "
                "Его пакет взят из контрольной точки и повторно не "
                "запрашивался.",
                "",
            ]
        )
        if duration is not None:
            lines.extend(
                [
                    "Полная длительность эксперимента с пробным запросом: "
                    f"**{duration + float(probe.get('duration_seconds') or 0):.1f}** с.",
                    "",
                ]
            )
    else:
        lines.extend(
            [
                "Расхождение cutoff и опорного времени RSS объясняется тем, "
                "что `collect_news` фиксирует «сейчас» внутри "
                "`collect_by_source`; поиск получает cutoff явно.",
                "",
            ]
        )
    lines.extend(
        [
            "## Воронка",
        "",
        "| Этап | Значение | Потери на переходе |",
        "| --- | --- | --- |",
        (
            f"| Собрано | {collected} публикаций "
            f"(RSS {rss_count} + поиск {search_count}) | — |"
        ),
        (
            f"| Пул после слияния | {pool_count} | "
            f"−{collected - pool_count} поисковых повторов по ссылке с RSS |"
        ),
        (
            f"| Очищено | {cleaned} кандидатов{cleaned_note} | "
            f"−{pool_count - cleaned} шум и точные дубли |"
        ),
        (
            f"| Передано модели | {sent} публикаций{sent_note} | "
            f"−{cleaned - sent} не отправлено из-за предела пакетов/бюджета |"
        ),
        (
            f"| Отобрано событий | {events} | "
            + (
                "отбор завершился исключением, события не сформированы"
                if selection is None
                else "события собираются из отправленных публикаций, поэтому "
                "прямое вычитание здесь не применяется"
            )
            + " |"
        ),
        (
            f"| Обогащено | {enriched} полных + {partial} частичных | "
            + (
                "этап не выполнялся: нет событий"
                if enrichment is None
                else f"{insufficient} событий без достаточных данных"
            )
            + " |"
        ),
        (
            f"| Допущено к публикации | {admitted} материалов | "
            + (
                "этап не выполнялся: нет событий"
                if issue is None
                else "остальные не прошли редакционный допуск"
            )
            + " |"
        ),
        (
            f"| Отрендерено | {rendered} событий | "
            + (
                "рендер не выполнялся: выпуск не сформирован"
                if issue is None
                else (
                    "расхождений композиции и рендера нет"
                    if not not_rendered
                    else f"{len(not_rendered)} расхождений рендера"
                )
            )
            + " |"
        ),
        "",
        "Очистка, отбор и допуск измеряются в разных единицах: публикации "
        "превращаются в события, а события — в материалы выпуска. Поэтому "
        "воронка показывает объём на каждом этапе, а не арифметическую "
        "цепочку вычитаний.",
        "",
        "## Время этапов",
        "",
        "| Этап | Секунды |",
        "| --- | --- |",
    ]
    )
    for name, label in (
        ("rss", "RSS-сбор"),
        ("search", "Активный поиск"),
        ("pool", "Пул кандидатов"),
        ("selection", "Редакционный отбор"),
        ("enrichment", "Обогащение"),
        ("analytical", "Аналитическая редакция"),
    ):
        value = run.timings.get(name)
        lines.append(
            f"| {label} | {value:.1f} |" if value is not None else f"| {label} | — |"
        )
    lines.extend(
        [
            f"| **Сумма** | **{stage_sum:.1f}** |",
            "",
        ]
    )

    # --- Потери по этапам -------------------------------------------------
    lines.extend(["## Потери по этапам", ""])

    lines.append("### Сбор")
    if run.resume:
        lines.append(
            "- RSS и активный поиск перенесены из сохранённого пула 3.4; "
            "повторно каналы не запускались."
        )
    if run.rss is not None:
        lines.append(
            f"- RSS: включено источников {run.rss.enabled_sources}, "
            f"успешно {run.rss.sources_ok}, с ошибкой {run.rss.sources_failed}, "
            f"технических дублей лент {len(run.rss.technical_duplicates)}."
        )
        if run.rss.errors:
            lines.append("- Ошибки RSS:")
            for item in run.rss.errors:
                record = _rss_error_record(item)
                lines.append(
                    f"  - `{record['source_id']}` "
                    f"({record['error_type']}): {record['message']}"
                )
    else:
        lines.append("- RSS не выполнен: " + run.errors.get("rss", "нет данных"))
    if search_stats is not None:
        lines.append(
            f"- Поиск: запросов {search_stats.queries_run} "
            f"(успешно {search_stats.queries_ok}, ошибок "
            f"{search_stats.queries_failed}), результатов "
            f"{search_stats.hits_total}, публикаций {search_stats.hits_kept}."
        )
        lines.append(
            "- Отброшено поиском: старые "
            f"{search_stats.dropped_old}, повторы {search_stats.dropped_duplicate}, "
            f"непригодные {search_stats.dropped_invalid}, неновостные "
            f"{search_stats.dropped_non_news} "
            f"({_counters(search_stats.non_news_reasons)})."
        )
        lines.append(
            "- Даты поиска: точное время "
            f"{search_stats.hits_dated_exact}, только день "
            f"{search_stats.hits_dated_day}, без даты "
            f"{search_stats.hits_undated}, неразбираемая дата "
            f"{search_stats.hits_date_invalid}; на границе окна "
            f"{search_stats.hits_window_edge}."
        )
        if search_stats.errors:
            lines.append("- Ошибки поиска API:")
            lines.extend(f"  - {item}" for item in search_stats.errors)
    else:
        lines.append(
            "- Активный поиск не выполнен: "
            + run.errors.get("search", "нет данных")
        )
    if run.pool is not None:
        lines.append(
            f"- Слияние каналов: поисковых публикаций, совпавших по ссылке с "
            f"RSS, {run.pool.stats.search_duplicates}; тем покрыто "
            f"{run.pool.stats.themes_covered} из 8."
        )
        lines.append(
            "- Точность дат пула: точное время "
            f"{run.pool.stats.date_exact}, только день "
            f"{run.pool.stats.date_day}, без даты "
            f"{run.pool.stats.date_unknown}."
        )

    lines.extend(["", "### Редакционный отбор"])
    if selection_stats is not None:
        lines.append(
            f"- Вход: {selection_stats.input_publications} публикаций; "
            f"после чистки {selection_stats.candidates}; отправлено "
            f"{selection_stats.sent}; не отправлено {selection_stats.unsent}."
        )
        lines.append(
            f"- Пакетов: {selection_stats.batches} (размеры "
            f"{selection_stats.batch_sizes or '—'}), из них повторно "
            f"использовано {selection_stats.reused_batches}; запросов "
            f"{selection_stats.requests}; разбираемых ответов "
            f"{selection_stats.parsed_batches}; ошибок пакетов "
            f"{len(selection_stats.failed_batches)}."
        )
        lines.append(
            f"- Шум отброшен: {_counters(selection_stats.noise_dropped)}; "
            f"точных дублей {selection_stats.duplicates_dropped}."
        )
        if selection is not None:
            lines.append(
                f"- Модель вернула {selection_stats.events_returned} событий; "
                f"слито {selection_stats.merged_events}; отброшено при проверке "
                f"{_counters(selection_stats.dropped_events)}; ниже порога S "
                f"{selection_stats.below_threshold}; отсечено лимитом "
                f"`max_events` {selection_stats.truncated}; оставлено "
                f"{selection_stats.events_kept}."
            )
        else:
            lines.append(
                "- Этап завершился исключением: события не сформированы, "
                "но статистика, расход и причины отказов сохранены."
            )
        if selection_stats.failed_batches:
            lines.append("- Ошибки пакетов отбора:")
            lines.extend(f"  - {item}" for item in selection_stats.failed_batches)
        if selection_stats.dropped_events:
            reasons = "; ".join(
                f"{key}: {value}"
                for key, value in selection_stats.dropped_events.items()
            )
            lines.append(f"- Причины отказов при проверке событий: {reasons}.")
        if selection_stats.reused_batches:
            lines.append(
                f"- Из контрольной точки повторно обработано пакетов: "
                f"{selection_stats.reused_batches}; их usage учтён в расходе, "
                "запросы не выполнялись."
            )
    elif plan_available:
        plan = run.selection_plan
        lines.append(
            "- Этап завершился исключением до возврата статистики; "
            "план восстановлен по тому же пулу теми же функциями "
            "`prepare_candidates` и `plan_batches`."
        )
        lines.append(
            f"  Кандидатов после чистки: {plan['candidates']}; шум: "
            f"{_counters(plan['noise_dropped'])}; точных дублей: "
            f"{plan['duplicates_dropped']}; пакетов: {plan['batches']} "
            f"(размеры {plan['batch_sizes']}); публикаций в плане: "
            f"{plan['planned_sent']}; не отправлено: {plan['unsent']}."
        )
        lines.append(
            f"  Фактических запросов отбора: {selection_requests}; успешных "
            f"HTTP 200: "
            f"{sum(amount for status, amount in run.chat_statuses.items() if status == 200)}."
        )
    else:
        lines.append(
            "- Отбор не выполнен: "
            + run.errors.get("selection", "нет данных")
        )

    lines.extend(["", "### Обогащение"])
    if enrichment_stats is not None:
        lines.append(
            f"- Событий на входе {enrichment_stats.events_total}: "
            f"полных {enrichment_stats.events_enriched}, частичных "
            f"{enrichment_stats.events_partial}, без достаточных данных "
            f"{enrichment_stats.events_insufficient}."
        )
        lines.append(
            f"- Fetch: попыток {enrichment_stats.fetches_attempted} из "
            f"{enrichment_stats.fetch_budget}, успешно "
            f"{enrichment_stats.fetches_ok}, ошибок "
            f"{enrichment_stats.fetches_failed}, из кеша "
            f"{enrichment_stats.fetches_reused}, пропущено из-за бюджета "
            f"{enrichment_stats.fetches_skipped_budget}."
        )
        lines.append(
            f"- Целевой поиск: использовано {enrichment_stats.searches_used} "
            f"из {enrichment_stats.search_budget} (общий бюджет "
            f"{enrichment_stats.search_budget_total}); ошибок "
            f"{enrichment_stats.searches_failed}, результатов "
            f"{enrichment_stats.search_hits}, повторов по ссылке "
            f"{enrichment_stats.search_hits_duplicate}."
        )
        lines.append(
            f"- Источники: всего {enrichment_stats.sources_total}, прочитано "
            f"{enrichment_stats.sources_read}, только описание "
            f"{enrichment_stats.sources_description_only}; сохранено "
            f"{enrichment_stats.text_chars} символов текста (в отчёт и "
            "JSON тексты не попадают)."
        )
        if enrichment_stats.errors:
            lines.append("- Ошибки обогащения:")
            lines.extend(f"  - {item}" for item in enrichment_stats.errors)
        if enrichment is not None:
            for item in enrichment.items:
                if item.status == "enriched":
                    continue
                lines.append(
                    f"- Событие `{item.event.event_id}`: {item.status}; "
                    f"источников прочитано {item.stats.sources_read}, "
                    f"только описание {item.stats.sources_description_only}; "
                    f"ограничения: {'; '.join(item.constraints) or 'нет'}."
                )
    else:
        lines.append(
            "- Обогащение не выполнено: "
            + run.errors.get("enrichment", "нет данных")
        )

    lines.extend(["", "### Аналитическая редакция и допуск"])
    if analytical_stats is not None:
        lines.append(
            f"- Событий передано {analytical_stats.events_sent} из "
            f"{analytical_stats.events_input}; не передано "
            f"{analytical_stats.events_unsent}; запросов "
            f"{analytical_stats.batches} "
            f"(ответов {analytical_stats.requests}, ошибок "
            f"{len(analytical_stats.failed_batches)}); размеры пакетов "
            f"{analytical_stats.batch_sizes or '—'}."
        )
        lines.append(
            f"- Модель вернула {analytical_stats.materials_returned} материалов; "
            f"объединено дедупликацией {analytical_stats.materials_merged}; "
            f"исключено при проверке "
            f"{_counters(analytical_stats.materials_excluded)}; "
            f"допущено {analytical_stats.materials_kept}; ведущее "
            f"{'есть' if analytical_stats.lead_present else 'нет'}; главный блок "
            f"{analytical_stats.main_count}; дополнительно "
            f"{analytical_stats.additional_count}."
        )
        if analytical_stats.failed_batches:
            lines.append("- Ошибки запросов аналитики:")
            lines.extend(
                f"  - {item}" for item in analytical_stats.failed_batches
            )
        if issue is None:
            lines.append(
                "- Этап завершился исключением: выпуск не сформирован, но "
                "статистика и расход сохранены."
            )
    else:
        lines.append(
            "- Аналитика не выполнена: "
            + run.errors.get("analytical", "нет данных")
        )
    if issue is not None:
        lines.append(
            f"- Статус выпуска: {issue.status} ({issue.status_label})."
        )
        if issue.coverage_limits:
            lines.append("- Ограничения охвата выпуска:")
            lines.extend(f"  - {item}" for item in issue.coverage_limits)
    if not_rendered:
        lines.append(
            "- Расхождения композиции и рендера: "
            + ", ".join(f"`{item}`" for item in not_rendered)
            + " (нет подтверждённых фактов или публикаций отбора)."
        )

    lines.extend(["", "### Ограничения токенов и передачи"])
    lines.append(
        f"- Отбор: бюджет входа {run.selection_config.input_budget_tokens} "
        f"токенов на пакет, ответа "
        f"{run.selection_config.output_budget_tokens}, описание публикации "
        f"{run.selection_config.summary_chars} символов, пакетов не больше "
        f"{run.selection_config.max_batches}. Не отправлено публикаций: "
        f"{selection_stats.unsent if selection_stats else (run.selection_plan.get('unsent', '—') if run.selection_plan else '—')}."
    )
    lines.append(
        f"- Аналитика: бюджет входа "
        f"{run.analytical_config.input_budget_tokens} токенов, ответа "
        f"{run.analytical_config.output_budget_tokens}, текста источника "
        f"{run.analytical_config.source_text_chars} символов (минимум "
        f"{run.analytical_config.min_source_text_chars}), источников на "
        f"событие {run.analytical_config.max_sources_per_event}, запросов не "
        f"больше {run.analytical_config.max_batches}. Не передано событий: "
        f"{analytical_stats.events_unsent if analytical_stats else '—'}."
    )
    if analytical_stats is not None:
        lines.append(
            f"- Передано текста источников {analytical_stats.sent_text_chars} "
            f"символов; повторно не отправлено "
            f"{analytical_stats.repeated_text_omitted_chars} символов; признак "
            f"тяжёлого сокращения: "
            f"{'да' if analytical_stats.transfer_severe else 'нет'}."
        )
        for note in analytical_stats.transfer_limits:
            lines.append(f"  - {note}")
    lines.append(
        "- Обогащение: не больше "
        f"{run.enrichment_config.fetches_per_event} Fetch на событие и "
        f"{run.enrichment_config.text_chars} символов текста на источник."
    )

    # --- API и стоимость --------------------------------------------------
    lines.extend(["", "## API, токены и стоимость", ""])
    lines.extend(
        [
            "| Канал | Попыток | Успешно | Ошибок/пропусков |",
            "| --- | --- | --- | --- |",
            (
                f"| Search API | {search_attempts_total} "
                f"| {search_ok_total} | "
                f"{search_failed_total} |"
            ),
            (
                f"| Fetch API | "
                f"{enrichment_stats.fetches_attempted if enrichment_stats else 0} "
                f"| {fetch_ok} | "
                f"{enrichment_stats.fetches_failed if enrichment_stats else 0} "
                f"(+{enrichment_stats.fetches_skipped_budget if enrichment_stats else 0} "
                "пропущено бюджетом) |"
            ),
            (
                f"| Chat: отбор | {selection_requests} | "
                f"{selection_success} | "
                f"{max(0, selection_requests - selection_success)} |"
            ),
            (
                f"| Chat: аналитика | {analytical_requests} | "
                f"{analytical_success} | "
                f"{max(0, analytical_requests - analytical_success)} |"
            ),
        ]
    )
    if targeted_attempts:
        lines.extend(
            [
                "",
                "Search API: активный поиск "
                f"{search_ok} успешных, целевой поиск обогащения "
                f"{targeted_ok} успешных.",
            ]
        )
    lines.extend(
        [
            "",
            "Токены чата:",
            "",
            "| Этап | prompt | completion | total | usage сообщён |",
            "| --- | --- | --- | --- | --- |",
            (
                f"| Отбор | {selection_prompt} "
                f"| {selection_completion} "
                f"| {selection_total} | "
                f"{'да' if selection_stats and (selection_prompt or selection_completion) or selection_usage else 'нет'} |"
            ),
            (
                f"| Аналитика | {analytical_prompt} "
                f"| {analytical_completion} "
                f"| {analytical_total} | "
                f"{'да' if (analytical_stats and analytical_stats.usage_available) or analytical_usage else 'нет'} |"
            ),
            (
                f"| **Итого** | **{prompt_tokens}** | **{completion_tokens}** | "
                f"**{total_tokens or prompt_tokens + completion_tokens}** | — |"
            ),
            "",
            "Причины завершения ответов модели: "
            + _counters(dict(finish_reasons))
            + ".",
            "",
        ]
    )
    if finish_by_stage:
        lines.append(
            "По этапам: "
            + "; ".join(
                f"{stage} — {_counters(counter)}"
                for stage, counter in finish_by_stage.items()
            )
            + "."
        )
        lines.append("")
    if selection is None and selection_stats is not None:
        lines.append(
            "Статистика отбора сохранена из исключения: запросы и доля "
            "успешных ответов видны выше, но события не сформированы."
        )
        lines.append("")
    elif selection is None and selection_chat:
        lines.append(
            "Расход токенов отбора не сохранён: этап завершился исключением "
            "до возврата статистики. Запросы при этом выполнены "
            f"({selection_chat}), но значения usage в отчёте отсутствуют."
        )
        lines.append("")
    if issue is None and analytical_requests:
        lines.append(
            "Расход токенов аналитики не сохранён по той же причине."
        )
        lines.append("")
    lines.extend(
        [
            "Стоимость по тарифу из репозитория ($0,75 за 1000 успешных "
            "запросов Search/Fetch):",
            "",
            f"- Search: {search_ok_total} × $0,75/1000 = "
            f"**${search_cost:.4f}**;",
            f"- Fetch: {fetch_ok} × $0,75/1000 = **${fetch_cost:.4f}**;",
            f"- Итого Search+Fetch: **${total_cost:.4f}**.",
            "",
            "Оценка Search — сверху: пустая выдача по документации не "
            "тарифицируется, но отдельного счётчика пустых успешных ответов "
            "в статистике нет.",
            "",
            "Стоимость токенов модели не рассчитывается: тариф DeepSeek для "
            "`deepseek-flash` в репозитории и конфигурации не зафиксирован, "
            "а выдумывать цену нельзя. Токены показаны там, где сервер "
            "сообщил usage и этап успел его сохранить.",
            "",
        ]
    )

    # --- Ошибки и ограничения --------------------------------------------
    lines.extend(["## Ошибки API и обрезанные ответы", ""])
    api_errors: list[str] = []
    if search_stats is not None:
        api_errors.extend(f"поиск: {item}" for item in search_stats.errors)
    if selection_stats is not None:
        api_errors.extend(
            f"отбор: {item}" for item in selection_stats.failed_batches
        )
    if enrichment_stats is not None:
        api_errors.extend(
            f"обогащение: {item}" for item in enrichment_stats.errors
        )
    if issue_stats is not None:
        api_errors.extend(
            f"аналитика: {item}" for item in issue_stats.failed_batches
        )
    elif analytical_stats is not None:
        api_errors.extend(
            f"аналитика: {item}" for item in analytical_stats.failed_batches
        )
    if api_errors:
        lines.extend(f"- {item}" for item in api_errors)
    else:
        lines.append(
            "- Ошибок транспорта и HTTP-статусов нет; обрезанные ответы "
            "учтены ниже."
        )
    truncated = finish_reasons.get("length", 0)
    lines.append(
        f"- Ответы с `finish_reason=length`: {truncated}. "
        "Обрезанный ответ не разбирался и не считался результатом пакета; "
        "автоматических повторов не было."
    )
    lines.append(
        "- HTTP-статусы запросов чата: "
        + (
            _counters(
                {str(key): value for key, value in run.chat_statuses.items()}
            )
            if run.chat_statuses
            else "нет данных"
        )
        + "."
    )
    if reused:
        lines.append(
            "Пакетов из контрольной точки, не сделавших запросов в этом "
            f"процессе: {reused}; счётчик HTTP-статусов меньше общего числа "
            "запросов отбора."
        )
    lines.append("")

    lines.extend(["## Ограничения доказательной базы и результата", ""])
    limitations = [
        "Оценки C и R — оценки модели, проверенные только на структуру и "
        "редакционные правила; независимого подтверждения нет.",
        "Полные тексты страниц остаются в памяти прогона; в `evidence.json` "
        "и `report.md` их нет, есть только метаданные и описания.",
        "Тексты Fetch сокращаются до "
        f"{run.enrichment_config.text_chars} символов на источник, а в "
        "аналитику передаются до "
        f"{run.analytical_config.source_text_chars} символов на источник.",
        "Даты с точностью «только день» не подтверждают время публикации; "
        "они учтены отдельно и не получают приоритет свежести.",
        "RSS использует собственное опорное время внутри сбора, поэтому "
        "окно RSS может отличаться от cutoff на секунды.",
        "Существующий Markdown-рендерер показывает только материалы с "
        "подтверждёнными фактами и известными публикациями отбора; "
        "остальные перечислены в служебном разделе.",
        "Прогон один; повторная генерация при неудовлетворительном "
        "редакционном результате не выполнялась.",
        "Отбор не повторяет запросы автоматически: каждый пакет "
        "запрашивается один раз, обрезанный ответ не принимается за "
        "результат.",
        "Стоимость токенов не оценена из-за отсутствия тарифа в "
        "репозитории; стоимость Search/Fetch посчитана по документированному "
        "тарифу.",
    ]
    if run.resume:
        limitations.append(
            "При возобновлении пул восстановлен из сохранённого "
            "`candidates.json`: описания в нём усечены до 500 символов, "
            "поэтому группировка событий может немного отличаться от "
            "полнотекстовой."
        )
    if selection_stats is not None and selection_stats.reused_batches:
        limitations.append(
            "Пакетов отбора из контрольной точки без повторного запроса: "
            f"{selection_stats.reused_batches}; их usage входит в итоговый "
            "расход."
        )
    if selection is None and selection_chat and selection_stats is None:
        limitations.append(
            "Статистика редакционного отбора и расход его токенов потеряны "
            "из-за исключения этапа; план очистки и пакетирования восстановлен "
            "по сохранённому пулу, где описания усечены до 500 символов, "
            "поэтому это оценка."
        )
    lines.extend(f"- {item}" for item in limitations)
    lines.append("")

    if run.errors:
        lines.extend(["## Ошибки этапов", ""])
        lines.extend(
            f"- `{name}`: {message}" for name, message in run.errors.items()
        )
        lines.append("")

    lines.extend(
        [
            "## Файлы",
            "",
            "- `digest.md` — выпуск и служебный раздел композиции;",
            "- `report.md` — этот отчёт;",
            "- `candidates.json` — пул с заголовками, описаниями, датами, "
            "ссылками;",
            "- `selection.json` — события, S и ID публикаций, статистика "
            "отбора и причины отказов;",
            "- `selection_checkpoint.json` — результаты успешных пакетов "
            "отбора для возобновления (без полных текстов статей);",
            "- `evidence.json` — метаданные доказательной базы без текстов;",
            "- `edition.json` — структурированный выпуск с C/R и композицией.",
            "",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


# ----------------------------------------------------------------------
# Ручной запуск
# ----------------------------------------------------------------------


def _parse_cutoff(value: str | None) -> datetime:
    """Разобрать cutoff из ISO 8601 или взять текущий момент UTC."""
    if value is None:
        return datetime.now(timezone.utc).replace(microsecond=0)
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


def main(argv: list[str] | None = None) -> int:
    """Точка входа экспериментального прогона."""
    parser = argparse.ArgumentParser(
        description=(
            "Один экспериментальный прогон нового конвейера NewsDigest. "
            "Выпуск не публикуется."
        )
    )
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--issue-date",
        default=None,
        help="дата выпуска YYYY-MM-DD; по умолчанию дата cutoff",
    )
    parser.add_argument(
        "--cutoff",
        default=None,
        help="граница прогона ISO 8601; по умолчанию текущий момент UTC",
    )
    parser.add_argument(
        "--sources", default=str(DEFAULT_SOURCES_PATH)
    )
    parser.add_argument("--search-config", default=str(DEFAULT_SEARCH_PATH))
    parser.add_argument(
        "--resume-from",
        default=None,
        help=(
            "candidates.json сохранённого прогона: RSS и поиск повторно "
            "не запускаются"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help=(
            "JSON контрольной точки пакетов отбора; по умолчанию "
            "<out>/selection_checkpoint.json"
        ),
    )
    parser.add_argument(
        "--analytical-checkpoint",
        default=None,
        help=(
            "JSON контрольной точки пакетов аналитики; по умолчанию "
            "<out>/analytical_checkpoint.json"
        ),
    )
    parser.add_argument(
        "--history-dir",
        default=None,
        help="каталог архива выпусков для межвыпускной дедупликации",
    )
    parser.add_argument(
        "--search",
        default="on",
        choices=("on", "off"),
        help="включать ли активный поиск в информационный сбор",
    )
    parser.add_argument(
        "--experiment-label",
        default="3.4",
        help="метка пакета эксперимента для отчёта",
    )
    args = parser.parse_args(argv)

    load_environment()

    try:
        cutoff = _parse_cutoff(args.cutoff)
    except ValueError as exc:
        print(f"Ошибка cutoff: {exc}", file=sys.stderr)
        return 2
    issue_date = args.issue_date or cutoff.date().isoformat()
    checkpoint_path = args.checkpoint or str(
        Path(args.out) / "selection_checkpoint.json"
    )
    analytical_checkpoint = args.analytical_checkpoint or str(
        Path(args.out) / "analytical_checkpoint.json"
    )

    print(
        f"Эксперимент {args.experiment_label}: выпуск {issue_date}, "
        f"cutoff {_utc_text(cutoff)}"
    )
    run = run_experiment(
        issue_date=issue_date,
        cutoff=cutoff,
        sources_path=args.sources,
        search_path=args.search_config,
        resume_from=args.resume_from,
        checkpoint_path=checkpoint_path,
        analytical_checkpoint_path=analytical_checkpoint,
        history_dir=args.history_dir,
        experiment_label=args.experiment_label,
        search_enabled=args.search == "on",
    )
    paths = write_artifacts(run, args.out)

    print(f"Длительность: {sum(run.timings.values()):.1f} с (этапы)")
    for name, value in run.timings.items():
        print(f"  {name}: {value:.1f} с")
    if run.selection is not None:
        print(
            f"Отбор: {len(run.selection.events)} событий из "
            f"{run.selection.stats.sent} публикаций"
        )
    elif run.selection_stats is not None:
        print(
            "Отбор не выполнен: "
            f"{len(run.selection_stats.failed_batches)} ошибок пакетов, "
            f"запросов {run.selection_stats.requests}"
        )
    if run.enrichment is not None:
        print(
            f"Обогащение: {run.enrichment.stats.events_enriched} полных, "
            f"{run.enrichment.stats.events_partial} частичных"
        )
    if run.issue is not None:
        print(
            f"Выпуск: {run.issue.status}; материалов "
            f"{run.issue.stats.materials_kept}"
        )
    if run.errors:
        for name, message in run.errors.items():
            print(f"Ошибка этапа {name}: {message}", file=sys.stderr)
    for name, path in paths.items():
        print(f"{name}: {path}")
    return 0 if not run.errors else 1


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    raise SystemExit(main())
