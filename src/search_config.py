"""Конфигурация активного информационного поиска NewsDigest.

Модуль читает ``config/search.yaml`` и превращает её в план запросов к
DeepSeek Search API. Сети здесь нет: только данные конфигурации, даты и
строки запросов — поэтому план можно напечатать и проверить бесплатно.

Что важно помнить:

* поиск — **дополнение** к RSS, а не замена: отключённый режим ничего не
  меняет в конвейере;
* восемь направлений из EDITORIAL_POLICY.md (5.1) — это категории
  мониторинга; код направления пишется в публикацию как ``search_topic``
  и в ``topics``;
* дневной бюджет 40 запросов делится на группы: 16 тематических,
  12 по компаниям и субъектам, 8 по первоисточникам и регуляторам,
  4 — резерв для будущего целевого поиска по пробелам. Резерв не входит в
  план обычного прогона, но проверяется при загрузке;
* временные операторы ``after:``/``before:`` строятся из даты выпуска и
  окна из конфигурации, а не зашиты в текст запроса;
* пределы запросов проверяются при загрузке: конфигурацию нельзя
  «незаметно» обрезать.

Пример::

    from src.search_config import load_search_config, plan_queries

    config = load_search_config("config/search.yaml")
    for plan in plan_queries(config, "2026-12-06"):
        print(plan.topic, plan.group, plan.query)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import yaml

from .themes import LEGACY_TOPICS, NEW_TO_LEGACY, TOPIC_CODES

__all__ = [
    "ALLOWED_LANGUAGES_RE",
    "DEFAULT_CONFIG_PATH",
    "GROUP_BUDGET_FIELDS",
    "MAX_QUERY_LIMIT",
    "MAX_QUERY_TEXT",
    "QUERY_GROUPS",
    "SEARCH_TOPICS",
    "QuerySpec",
    "SearchConfig",
    "SearchConfigError",
    "SearchPlan",
    "SearchTopic",
    "build_query",
    "load_search_config",
    "plan_queries",
    "time_window",
]

#: Путь к конфигурации по умолчанию (относительно корня проекта).
DEFAULT_CONFIG_PATH = Path("config/search.yaml")

#: Восемь направлений мониторинга из EDITORIAL_POLICY.md (5.1), в порядке
#: документа: порядок задаёт и порядок обхода тем в плане запросов.
SEARCH_TOPICS: tuple[str, ...] = TOPIC_CODES

#: Группы запросов и их смысл.
QUERY_GROUPS: dict[str, str] = {
    "thematic": "тематические запросы по направлениям",
    "entity": "запросы по ключевым компаниям и субъектам",
    "primary": "запросы по первоисточникам и регуляторам",
}

#: Поля бюджета, которые обязаны быть в конфигурации.
GROUP_BUDGET_FIELDS: tuple[str, ...] = (
    "daily_total",
    "thematic",
    "entity",
    "primary",
    "reserve",
)

#: Поле бюджета с резервом.
RESERVE_FIELD = "reserve"

#: Жёсткий стартовый предел запросов на один выпуск.
MAX_QUERY_LIMIT = 40

#: Предел длины поискового запроса по документации Search API.
MAX_QUERY_TEXT = 128

#: Допустимый вид оператора ``lang:``: код языка и, при необходимости,
#: список кодов через запятую (``lang:zh,en``).
ALLOWED_LANGUAGES_RE = re.compile(r"^[a-z]{2}(?:,[a-z]{2})*$")

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class SearchConfigError(ValueError):
    """Ошибка в конфигурации активного поиска.

    Наследуется от ``ValueError``: конфигурация — это данные, переданные
    функции, и вызывающий код вправе ловить обычный ``ValueError``.
    """


@dataclass(frozen=True, slots=True)
class QuerySpec:
    """Одна поисковая фраза из конфигурации.

    Атрибуты:
        text: Фраза без временных операторов; они добавляются кодом.
        language: Код языка для оператора ``lang:``.
        group: Группа бюджета: ``thematic``, ``entity`` или ``primary``.
    """

    text: str
    language: str
    group: str = "thematic"


@dataclass(frozen=True, slots=True)
class SearchTopic:
    """Направление мониторинга и его поисковые фразы.

    Атрибуты:
        code: Код направления (``oil_gas``, ``economy_ru`` и т. д.).
        label: Человекочитаемое название.
        legacy_topic: Старый код тематики для совместимости со старой схемой.
        queries: Поисковые фразы направления.
    """

    code: str
    label: str
    legacy_topic: str
    queries: tuple[QuerySpec, ...]


@dataclass(frozen=True, slots=True)
class SearchConfig:
    """Проверенная конфигурация активного поиска.

    Атрибуты:
        enabled: Включён ли поиск (по умолчанию выключен).
        max_queries_per_run: Сколько запросов выполнять за выпуск (без
            резерва).
        hard_query_limit: Жёсткий предел запросов за выпуск.
        results_per_query: Сколько результатов просить на запрос.
        lookback_days: Глубина поиска в днях назад от даты выпуска.
        lookahead_days: Запас в днях вперёд для ``before:``.
        timeout_seconds: Таймаут одного HTTP-запроса.
        max_retries: Число повторов при 408/429/5xx.
        max_description_chars: Предел сохраняемого описания результата.
        topics: Направления мониторинга в порядке документа.
        daily_query_budget: Дневной бюджет запросов вместе с резервом.
        reserve_queries: Резерв запросов для будущего целевого поиска.
        group_budget: Объявленное число запросов по группам.
    """

    enabled: bool
    max_queries_per_run: int
    hard_query_limit: int
    results_per_query: int
    lookback_days: int
    lookahead_days: int
    timeout_seconds: float
    max_retries: int
    max_description_chars: int
    topics: tuple[SearchTopic, ...]
    daily_query_budget: int = MAX_QUERY_LIMIT
    reserve_queries: int = 0
    group_budget: dict[str, int] = field(default_factory=dict)

    @property
    def queries(self) -> tuple[tuple[SearchTopic, QuerySpec], ...]:
        """Все фразы конфигурации в порядке направлений."""
        return tuple(
            (topic, spec) for topic in self.topics for spec in topic.queries
        )

    @property
    def total_queries(self) -> int:
        """Сколько активных фраз описано в конфигурации (без резерва)."""
        return sum(len(topic.queries) for topic in self.topics)

    def count_group(self, group: str) -> int:
        """Сколько фраз конфигурации относится к группе."""
        return sum(1 for _, spec in self.queries if spec.group == group)

    @property
    def active_budget(self) -> int:
        """Бюджет обычного прогона: дневной бюджет минус резерв."""
        return self.daily_query_budget - self.reserve_queries


@dataclass(frozen=True, slots=True)
class SearchPlan:
    """Готовый к отправке запрос одного направления.

    Атрибуты:
        topic: Код направления.
        label: Название направления.
        legacy_topic: Старый код тематики для обратной совместимости.
        group: Группа бюджета запроса.
        language: Код языка запроса.
        text: Исходная фраза без операторов.
        query: Фраза с ``lang:``, ``after:`` и ``before:``.
        results: Сколько результатов запросить.
    """

    topic: str
    label: str
    legacy_topic: str
    group: str
    language: str
    text: str
    query: str
    results: int
    after: date = field(default_factory=lambda: date.today())
    before: date = field(default_factory=lambda: date.today())


def _fail(path_label: str, field_name: str, message: str) -> SearchConfigError:
    """Собрать ошибку конфигурации с указанием места."""
    return SearchConfigError(f"{path_label}, поле {field_name!r}: {message}")


def _require_mapping(
    value: Any, path_label: str, field_name: str
) -> dict[str, Any]:
    """Проверить, что значение — словарь (YAML ``mapping``)."""
    if not isinstance(value, dict):
        raise _fail(path_label, field_name, f"ожидался словарь, получено {value!r}")
    return value


def _require_int(
    value: Any,
    path_label: str,
    field_name: str,
    *,
    minimum: int,
    maximum: int,
) -> int:
    """Проверить целое число в допустимом диапазоне."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise _fail(
            path_label, field_name, f"ожидалось целое число, получено {value!r}"
        )
    if not minimum <= value <= maximum:
        raise _fail(
            path_label,
            field_name,
            f"значение {value} вне диапазона {minimum}..{maximum}",
        )
    return value


def _require_number(
    value: Any,
    path_label: str,
    field_name: str,
    *,
    minimum: float,
    maximum: float,
) -> float:
    """Проверить число (int или float) в допустимом диапазоне."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _fail(path_label, field_name, f"ожидалось число, получено {value!r}")
    resolved = float(value)
    if not minimum <= resolved <= maximum:
        raise _fail(
            path_label,
            field_name,
            f"значение {resolved} вне диапазона {minimum}..{maximum}",
        )
    return resolved


def _require_text(value: Any, path_label: str, field_name: str) -> str:
    """Проверить непустую строку."""
    if not isinstance(value, str) or not value.strip():
        raise _fail(
            path_label,
            field_name,
            f"ожидалась непустая строка, получено {value!r}",
        )
    return value.strip()


def _parse_group(value: Any, path_label: str) -> str:
    """Проверить группу бюджета запроса."""
    group = _require_text(value, path_label, "group")
    if group not in QUERY_GROUPS:
        raise _fail(
            path_label,
            "group",
            f"неизвестная группа {group!r}; допустимо: {sorted(QUERY_GROUPS)}",
        )
    return group


def _parse_topic(code: str, raw: Any, path_label: str) -> SearchTopic:
    """Разобрать одно направление мониторинга."""
    label = path_label + f".{code}"
    data = _require_mapping(raw, label, "topics")

    topic_label = _require_text(data.get("label"), label, "label")
    legacy_raw = data.get("legacy_topic", NEW_TO_LEGACY[code])
    legacy_topic = _require_text(legacy_raw, label, "legacy_topic")
    if legacy_topic not in LEGACY_TOPICS:
        allowed = ", ".join(sorted(LEGACY_TOPICS))
        raise _fail(
            label,
            "legacy_topic",
            f"неизвестный код старой тематики {legacy_topic!r}; допустимо: {allowed}",
        )

    queries_raw = data.get("queries")
    if not isinstance(queries_raw, list) or not queries_raw:
        raise _fail(label, "queries", "ожидался непустой список запросов")

    queries: list[QuerySpec] = []
    for index, item in enumerate(queries_raw):
        item_label = f"{label}.queries[{index}]"
        item_data = _require_mapping(item, item_label, "queries")
        text = _require_text(item_data.get("text"), item_label, "text")
        language = _require_text(item_data.get("language"), item_label, "language")
        if not ALLOWED_LANGUAGES_RE.match(language):
            raise _fail(
                item_label,
                "language",
                f"ожидался код языка (ru, en, ...), получено {language!r}",
            )
        if len(text) > MAX_QUERY_TEXT:
            raise _fail(
                item_label,
                "text",
                f"фраза длиннее {MAX_QUERY_TEXT} символов и не помещается "
                "в запрос вместе с операторами",
            )
        group = _parse_group(item_data.get("group"), item_label)
        queries.append(QuerySpec(text=text, language=language, group=group))

    return SearchTopic(
        code=code,
        label=topic_label,
        legacy_topic=legacy_topic,
        queries=tuple(queries),
    )


def _parse_budget(data: Any, path_label: str) -> dict[str, int]:
    """Проверить дневной бюджет и его разбиение по группам."""
    budget = _require_mapping(data, path_label, "budget")
    parsed: dict[str, int] = {}
    for name in GROUP_BUDGET_FIELDS:
        parsed[name] = _require_int(
            budget.get(name),
            path_label,
            f"budget.{name}",
            minimum=0,
            maximum=MAX_QUERY_LIMIT,
        )

    daily = parsed["daily_total"]
    if daily <= 0:
        raise _fail(path_label, "budget.daily_total", "дневной бюджет должен быть больше нуля")
    if daily > MAX_QUERY_LIMIT:
        raise _fail(
            path_label,
            "budget.daily_total",
            f"дневной бюджет {daily} больше допустимых {MAX_QUERY_LIMIT}",
        )

    active = parsed["thematic"] + parsed["entity"] + parsed["primary"]
    if active + parsed["reserve"] != daily:
        raise _fail(
            path_label,
            "budget",
            "сумма групп "
            f"{active} и резерва {parsed['reserve']} не равна дневному "
            f"бюджету {daily}",
        )
    for group in QUERY_GROUPS:
        if parsed[group] <= 0:
            raise _fail(
                path_label,
                f"budget.{group}",
                f"группа {group!r} не может быть пустой",
            )
    return parsed


def parse_search_config(payload: Any, path_label: str = "search") -> SearchConfig:
    """Проверить загруженный словарь конфигурации и собрать объект.

    Аргументы:
        payload: Содержимое YAML (словарь).
        path_label: Метка для сообщений об ошибках.

    Возвращает:
        :class:`SearchConfig`.

    Исключения:
        SearchConfigError: структура или значения неверны, бюджет не сходится
            либо общее число запросов превышает жёсткий предел.
    """
    data = _require_mapping(payload, path_label, "root")

    enabled = data.get("enabled", False)
    if not isinstance(enabled, bool):
        raise _fail(path_label, "enabled", f"ожидалось true/false, получено {enabled!r}")

    budget = _parse_budget(data.get("budget", {}), path_label)

    limits = _require_mapping(data.get("limits", {}), path_label, "limits")
    max_queries = _require_int(
        limits.get("max_queries_per_run", 32),
        path_label,
        "limits.max_queries_per_run",
        minimum=1,
        maximum=MAX_QUERY_LIMIT,
    )
    hard_limit = _require_int(
        limits.get("hard_query_limit", MAX_QUERY_LIMIT),
        path_label,
        "limits.hard_query_limit",
        minimum=1,
        maximum=MAX_QUERY_LIMIT,
    )
    results_per_query = _require_int(
        limits.get("results_per_query", 6),
        path_label,
        "limits.results_per_query",
        minimum=1,
        maximum=50,
    )
    if max_queries > hard_limit:
        raise _fail(
            path_label,
            "limits.max_queries_per_run",
            f"значение {max_queries} больше жёсткого предела {hard_limit}",
        )
    expected_active = budget["thematic"] + budget["entity"] + budget["primary"]
    if max_queries != expected_active:
        raise _fail(
            path_label,
            "limits.max_queries_per_run",
            f"значение {max_queries} не равно активному бюджету {expected_active}",
        )
    if hard_limit != budget["daily_total"]:
        raise _fail(
            path_label,
            "limits.hard_query_limit",
            f"жёсткий предел {hard_limit} не равен дневному бюджету "
            f"{budget['daily_total']}",
        )

    window = _require_mapping(data.get("time_window", {}), path_label, "time_window")
    lookback = _require_int(
        window.get("lookback_days", 2),
        path_label,
        "time_window.lookback_days",
        minimum=0,
        maximum=30,
    )
    lookahead = _require_int(
        window.get("lookahead_days", 1),
        path_label,
        "time_window.lookahead_days",
        minimum=0,
        maximum=7,
    )

    transport = _require_mapping(data.get("transport", {}), path_label, "transport")
    timeout = _require_number(
        transport.get("timeout_seconds", 30),
        path_label,
        "transport.timeout_seconds",
        minimum=1,
        maximum=120,
    )
    retries = _require_int(
        transport.get("max_retries", 1),
        path_label,
        "transport.max_retries",
        minimum=0,
        maximum=3,
    )
    description_limit = _require_int(
        transport.get("max_description_chars", 1200),
        path_label,
        "transport.max_description_chars",
        minimum=100,
        maximum=5000,
    )

    topics_raw = _require_mapping(data.get("topics"), path_label, "topics")
    unknown = [code for code in topics_raw if code not in SEARCH_TOPICS]
    if unknown:
        allowed = ", ".join(SEARCH_TOPICS)
        raise _fail(
            path_label,
            "topics",
            f"неизвестные направления {sorted(unknown)}; допустимо: {allowed}",
        )
    missing = [code for code in SEARCH_TOPICS if code not in topics_raw]
    if missing:
        raise _fail(
            path_label, "topics", f"не описаны направления {missing} из восьми"
        )

    topics = tuple(
        _parse_topic(code, topics_raw[code], path_label) for code in SEARCH_TOPICS
    )
    total = sum(len(topic.queries) for topic in topics)
    if total != expected_active:
        raise _fail(
            path_label,
            "topics",
            f"в конфигурации {total} запросов, а активный бюджет — "
            f"{expected_active}",
        )
    for group in QUERY_GROUPS:
        actual = sum(
            1 for topic in topics for spec in topic.queries if spec.group == group
        )
        if actual != budget[group]:
            raise _fail(
                path_label,
                f"budget.{group}",
                f"объявлено {budget[group]} запросов группы {group!r}, "
                f"а в направлениях — {actual}",
            )
    if total > hard_limit:
        raise _fail(
            path_label,
            "limits.hard_query_limit",
            f"в конфигурации {total} запросов, а жёсткий предел — {hard_limit}",
        )

    return SearchConfig(
        enabled=enabled,
        max_queries_per_run=max_queries,
        hard_query_limit=hard_limit,
        results_per_query=results_per_query,
        lookback_days=lookback,
        lookahead_days=lookahead,
        timeout_seconds=timeout,
        max_retries=retries,
        max_description_chars=description_limit,
        topics=topics,
        daily_query_budget=budget["daily_total"],
        reserve_queries=budget["reserve"],
        group_budget={group: budget[group] for group in QUERY_GROUPS},
    )


def load_search_config(path: str | Path = DEFAULT_CONFIG_PATH) -> SearchConfig:
    """Прочитать и проверить ``search.yaml``.

    Аргументы:
        path: Путь к файлу конфигурации.

    Исключения:
        SearchConfigError: файл отсутствует, не читается, не является YAML
            или не проходит проверку.
    """
    target = Path(path)
    if not target.is_file():
        raise SearchConfigError(f"Конфигурация поиска не найдена: {target}")

    try:
        text = target.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise SearchConfigError(f"Не удалось прочитать {target}: {exc}") from exc

    try:
        payload = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SearchConfigError(f"{target}: некорректный YAML — {exc}") from exc

    return parse_search_config(payload, str(target))


def time_window(
    issue_date: str,
    *,
    lookback_days: int,
    lookahead_days: int,
) -> tuple[date, date]:
    """Границы окна дат для операторов ``after:`` и ``before:``.

    ``after`` — дата выпуска минус глубина поиска, ``before`` — дата выпуска
    плюс запас. Обратите внимание: ``before:`` в поиске не включает саму
    дату, поэтому запас в один день и оставляет в выдаче день выпуска.

    Исключения:
        ValueError: дата задана не в формате ``YYYY-MM-DD``.
    """
    if not isinstance(issue_date, str) or not _DATE_RE.match(issue_date):
        raise ValueError(f"Дата должна быть в формате YYYY-MM-DD, получено {issue_date!r}")
    try:
        issue = date.fromisoformat(issue_date)
    except ValueError as exc:
        raise ValueError(f"Некорректная дата {issue_date!r}: {exc}") from exc

    after = issue - timedelta(days=lookback_days)
    before = issue + timedelta(days=lookahead_days)
    return after, before


def build_query(text: str, language: str, after: date, before: date) -> str:
    """Собрать запрос с операторами языка и окна дат.

    Операторы берутся из документации Search API: ``lang:`` ограничивает
    язык, ``after:`` и ``before:`` — даты публикации.
    """
    return (
        f"{text} lang:{language} "
        f"after:{after.isoformat()} before:{before.isoformat()}"
    )


def plan_queries(
    config: SearchConfig,
    issue_date: str,
    *,
    limit: int | None = None,
) -> list[SearchPlan]:
    """Построить план запросов на выпуск.

    Запросы берутся по кругу между направлениями, поэтому при нехватке
    бюджета каждое направление получает хотя бы один запрос, а не только
    первые темы списка. Внутри направления фразы идут в порядке
    конфигурации: сначала тематические, затем по субъектам и первоисточникам.

    Резерв (:attr:`SearchConfig.reserve_queries`) в план обычного прогона не
    входит: он предназначен для будущего целевого поиска по пробелам.

    Аргументы:
        config: Проверенная конфигурация.
        issue_date: Дата выпуска ``YYYY-MM-DD``.
        limit: Сколько запросов выполнить. По умолчанию
            ``max_queries_per_run``; больше ``hard_query_limit`` быть не может.

    Исключения:
        ValueError: некорректная дата или предел запросов.
    """
    after, before = time_window(
        issue_date,
        lookback_days=config.lookback_days,
        lookahead_days=config.lookahead_days,
    )

    budget = config.max_queries_per_run if limit is None else limit
    if budget < 0:
        raise ValueError(f"Предел запросов не может быть отрицательным: {budget}")
    budget = min(budget, config.hard_query_limit, config.total_queries)

    queues = [[(topic, spec) for spec in topic.queries] for topic in config.topics]
    selected: list[tuple[SearchTopic, QuerySpec]] = []
    while len(selected) < budget:
        progressed = False
        for queue in queues:
            if not queue:
                continue
            if len(selected) >= budget:
                break
            selected.append(queue.pop(0))
            progressed = True
        if not progressed:
            break

    plans: list[SearchPlan] = []
    for topic, spec in selected:
        query = build_query(spec.text, spec.language, after, before)
        if len(query) > MAX_QUERY_TEXT:
            raise SearchConfigError(
                f"topics.{topic.code}: запрос длиннее {MAX_QUERY_TEXT} символов "
                f"после добавления операторов: {query!r}"
            )
        plans.append(
            SearchPlan(
                topic=topic.code,
                label=topic.label,
                legacy_topic=topic.legacy_topic,
                group=spec.group,
                language=spec.language,
                text=spec.text,
                query=query,
                results=config.results_per_query,
                after=after,
                before=before,
            )
        )
    return plans
