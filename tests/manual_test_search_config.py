"""Офлайн-тест конфигурации активного поиска ``src/search_config.py``.

Проверяются реальная ``config/search.yaml``, план запросов на дату выпуска,
временные операторы и отказ при некорректной конфигурации. Сети нет.

Запуск из корня проекта::

    python tests/manual_test_search_config.py
"""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.search_config import (  # noqa: E402
    MAX_QUERY_LIMIT,
    MAX_QUERY_TEXT,
    SEARCH_TOPICS,
    SearchConfigError,
    build_query,
    load_search_config,
    parse_search_config,
    plan_queries,
    time_window,
)

CONFIG_PATH = PROJECT_ROOT / "config" / "search.yaml"


def load_payload() -> dict:
    """Содержимое реальной конфигурации для точечных правок в тестах."""
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


class RealConfigTest(unittest.TestCase):
    """Реальная конфигурация проекта."""

    def setUp(self) -> None:
        self.config = load_search_config(CONFIG_PATH)

    def test_eight_topics(self) -> None:
        """Описаны ровно восемь направлений политики."""
        self.assertEqual(tuple(topic.code for topic in self.config.topics), SEARCH_TOPICS)

    def test_query_budget(self) -> None:
        """Активный бюджет — 36 запросов, дневной предел — 40 с резервом 4."""
        self.assertEqual(self.config.total_queries, 36)
        self.assertEqual(self.config.max_queries_per_run, 36)
        self.assertEqual(self.config.daily_query_budget, 40)
        self.assertEqual(self.config.reserve_queries, 4)
        self.assertEqual(self.config.hard_query_limit, 40)
        self.assertLessEqual(self.config.hard_query_limit, MAX_QUERY_LIMIT)

    def test_group_budget(self) -> None:
        """16 тематических, 12 по субъектам, 8 по первоисточникам."""
        self.assertEqual(self.config.group_budget["thematic"], 16)
        self.assertEqual(self.config.group_budget["entity"], 12)
        self.assertEqual(self.config.group_budget["primary"], 8)
        self.assertEqual(self.config.count_group("thematic"), 16)
        self.assertEqual(self.config.count_group("entity"), 12)
        self.assertEqual(self.config.count_group("primary"), 8)

    def test_every_topic_has_all_three_groups(self) -> None:
        """Каждое направление имеет тематику, субъект и первоисточник."""
        for topic in self.config.topics:
            groups = {spec.group for spec in topic.queries}
            with self.subTest(topic=topic.code):
                self.assertIn("thematic", groups)
                self.assertIn("entity", groups)
                self.assertIn("primary", groups)

    def test_disabled_by_default(self) -> None:
        """Активный поиск выключен, пока его не включат явно."""
        self.assertFalse(self.config.enabled)

    def test_legacy_topics_are_compatible(self) -> None:
        """Каждое направление переводится в старый код тематики."""
        allowed = {"oil_gas", "economy", "energy", "tech", "auto"}
        for topic in self.config.topics:
            with self.subTest(topic=topic.code):
                self.assertIn(topic.legacy_topic, allowed)

    def test_languages_are_mixed(self) -> None:
        """В конфигурации есть русские, английские и китайские запросы."""
        languages = {spec.language for _, spec in self.config.queries}
        self.assertIn("ru", languages)
        self.assertIn("en", languages)
        self.assertIn("zh", languages)

    def test_asia_is_covered(self) -> None:
        """Азиатская повестка присутствует в субъектах запросов."""
        texts = " ".join(spec.text for _, spec in self.config.queries).lower()
        for marker in ("china", "japan", "korea", "tsmc", "toyota", "sony"):
            with self.subTest(marker=marker):
                self.assertIn(marker, texts)


class PlanTest(unittest.TestCase):
    """План запросов на конкретную дату."""

    def setUp(self) -> None:
        self.config = load_search_config(CONFIG_PATH)

    def test_all_queries_planned(self) -> None:
        """За один выпуск планируются все 36 активных запросов."""
        self.assertEqual(len(plan_queries(self.config, "2026-12-06")), 36)

    def test_reserve_is_not_planned(self) -> None:
        """Резерв 4 запроса намеренно не входит в обычный план."""
        plans = plan_queries(self.config, "2026-12-06")

        self.assertEqual(len(plans), self.config.active_budget)
        self.assertEqual(self.config.active_budget, 36)

    def test_groups_preserved_in_plan(self) -> None:
        """План сохраняет разбиение 16 + 12 + 8."""
        plans = plan_queries(self.config, "2026-12-06")
        counts = {
            group: sum(1 for plan in plans if plan.group == group)
            for group in ("thematic", "entity", "primary")
        }

        self.assertEqual(counts, {"thematic": 16, "entity": 12, "primary": 8})

    def test_round_robin_covers_every_topic(self) -> None:
        """При малом бюджете каждое направление получает запрос."""
        plans = plan_queries(self.config, "2026-12-06", limit=8)
        topics = [plan.topic for plan in plans]

        self.assertEqual(len(plans), 8)
        self.assertEqual(set(topics), set(SEARCH_TOPICS))

    def test_limit_is_capped_by_hard_limit(self) -> None:
        """Предел запросов не может превысить жёсткий предел."""
        plans = plan_queries(self.config, "2026-12-06", limit=1000)

        self.assertEqual(len(plans), self.config.total_queries)

    def test_time_operators_are_added(self) -> None:
        """В каждом запросе есть lang:, after: и before:."""
        for plan in plan_queries(self.config, "2026-12-06"):
            with self.subTest(topic=plan.topic):
                self.assertIn(f"lang:{plan.language}", plan.query)
                self.assertIn("after:2026-12-04", plan.query)
                self.assertIn("before:2026-12-07", plan.query)

    def test_query_length_fits_api_limit(self) -> None:
        """Запросы с операторами не превышают 128 символов."""
        for plan in plan_queries(self.config, "2026-12-06"):
            with self.subTest(topic=plan.topic):
                self.assertLessEqual(len(plan.query), MAX_QUERY_TEXT)

    def test_custom_budget_and_date(self) -> None:
        """Дата выпуска и бюджет влияют на план."""
        plans = plan_queries(self.config, "2027-01-15", limit=3)

        self.assertEqual(len(plans), 3)
        self.assertIn("after:2027-01-13", plans[0].query)
        self.assertIn("before:2027-01-16", plans[0].query)

    def test_bad_date_raises(self) -> None:
        """Некорректная дата — ошибка, а не тихий пропуск."""
        for value in ("06.12.2026", "2026-13-01", ""):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    plan_queries(self.config, value)

    def test_negative_budget_rejected(self) -> None:
        """Отрицательный бюджет запросов — ошибка."""
        with self.assertRaises(ValueError):
            plan_queries(self.config, "2026-12-06", limit=-1)


class TimeWindowTest(unittest.TestCase):
    """Расчёт окна дат."""

    def test_window_math(self) -> None:
        """after — минус глубина, before — плюс запас."""
        after, before = time_window(
            "2026-12-06", lookback_days=2, lookahead_days=1
        )

        self.assertEqual(after.isoformat(), "2026-12-04")
        self.assertEqual(before.isoformat(), "2026-12-07")

    def test_zero_window(self) -> None:
        """Нулевые окна не ломают расчёт."""
        after, before = time_window("2026-12-06", lookback_days=0, lookahead_days=0)

        self.assertEqual(after.isoformat(), "2026-12-06")
        self.assertEqual(before.isoformat(), "2026-12-06")

    def test_build_query_format(self) -> None:
        """Операторы добавляются в документированном формате."""
        query = build_query(
            "нефть", "ru", *time_window("2026-12-06", lookback_days=1, lookahead_days=1)
        )

        self.assertEqual(
            query, "нефть lang:ru after:2026-12-05 before:2026-12-07"
        )


class ValidationTest(unittest.TestCase):
    """Некорректная конфигурация отклоняется с понятной причиной."""

    def setUp(self) -> None:
        self.payload = load_payload()

    def test_missing_topic_raises(self) -> None:
        """Отсутствие одного из восьми направлений — ошибка."""
        broken = copy.deepcopy(self.payload)
        del broken["topics"]["gaming"]

        with self.assertRaises(SearchConfigError):
            parse_search_config(broken)

    def test_unknown_topic_raises(self) -> None:
        """Незнакомое направление — ошибка."""
        broken = copy.deepcopy(self.payload)
        broken["topics"]["sports"] = broken["topics"]["gaming"]

        with self.assertRaises(SearchConfigError):
            parse_search_config(broken)

    def test_too_many_queries_raises(self) -> None:
        """Число запросов больше жёсткого предела — ошибка, а не обрезка."""
        broken = copy.deepcopy(self.payload)
        broken["limits"]["hard_query_limit"] = 20

        with self.assertRaises(SearchConfigError):
            parse_search_config(broken)

    def test_hard_limit_above_cap_raises(self) -> None:
        """Жёсткий предел не может быть больше 40."""
        broken = copy.deepcopy(self.payload)
        broken["limits"]["hard_query_limit"] = MAX_QUERY_LIMIT + 1

        with self.assertRaises(SearchConfigError):
            parse_search_config(broken)

    def test_budget_above_hard_limit_raises(self) -> None:
        """Бюджет прогона не может превышать жёсткий предел."""
        broken = copy.deepcopy(self.payload)
        broken["limits"]["max_queries_per_run"] = 41

        with self.assertRaises(SearchConfigError):
            parse_search_config(broken)

    def test_budget_groups_must_sum_to_daily_total(self) -> None:
        """Сумма групп и резерва обязана равняться дневному бюджету."""
        broken = copy.deepcopy(self.payload)
        broken["budget"]["reserve"] = 3

        with self.assertRaises(SearchConfigError):
            parse_search_config(broken)

    def test_declared_group_count_must_match_queries(self) -> None:
        """Объявленное число запросов группы проверяется по факту."""
        broken = copy.deepcopy(self.payload)
        broken["budget"]["entity"] = 11
        broken["budget"]["reserve"] = 5

        with self.assertRaises(SearchConfigError):
            parse_search_config(broken)

    def test_missing_budget_raises(self) -> None:
        """Конфигурация без дневного бюджета не принимается."""
        broken = copy.deepcopy(self.payload)
        del broken["budget"]

        with self.assertRaises(SearchConfigError):
            parse_search_config(broken)

    def test_daily_budget_above_limit_raises(self) -> None:
        """Дневной бюджет не может превышать 40 запросов."""
        broken = copy.deepcopy(self.payload)
        broken["budget"]["daily_total"] = 41

        with self.assertRaises(SearchConfigError):
            parse_search_config(broken)

    def test_unknown_group_raises(self) -> None:
        """Неизвестная группа запроса — ошибка."""
        broken = copy.deepcopy(self.payload)
        broken["topics"]["tech"]["queries"][0]["group"] = "gossip"

        with self.assertRaises(SearchConfigError):
            parse_search_config(broken)

    def test_missing_group_raises(self) -> None:
        """У каждого запроса должна быть объявлена группа."""
        broken = copy.deepcopy(self.payload)
        del broken["topics"]["auto"]["queries"][0]["group"]

        with self.assertRaises(SearchConfigError):
            parse_search_config(broken)

    def test_bad_language_raises(self) -> None:
        """Язык запроса должен быть кодом вида ru/en."""
        broken = copy.deepcopy(self.payload)
        broken["topics"]["tech"]["queries"][0]["language"] = "русский"

        with self.assertRaises(SearchConfigError):
            parse_search_config(broken)

    def test_bad_legacy_topic_raises(self) -> None:
        """Старая тематика должна существовать в схеме выпуска."""
        broken = copy.deepcopy(self.payload)
        broken["topics"]["tech"]["legacy_topic"] = "science"

        with self.assertRaises(SearchConfigError):
            parse_search_config(broken)

    def test_too_long_query_text_raises(self) -> None:
        """Слишком длинная фраза не поместится в запрос вместе с операторами."""
        broken = copy.deepcopy(self.payload)
        broken["topics"]["auto"]["queries"][0]["text"] = "а" * (MAX_QUERY_TEXT + 1)

        with self.assertRaises(SearchConfigError):
            parse_search_config(broken)

    def test_empty_queries_raise(self) -> None:
        """Направление без запросов бессмысленно."""
        broken = copy.deepcopy(self.payload)
        broken["topics"]["energy"]["queries"] = []

        with self.assertRaises(SearchConfigError):
            parse_search_config(broken)

    def test_non_bool_enabled_raises(self) -> None:
        """enabled — строго true/false."""
        broken = copy.deepcopy(self.payload)
        broken["enabled"] = "yes"

        with self.assertRaises(SearchConfigError):
            parse_search_config(broken)

    def test_missing_file_raises(self) -> None:
        """Отсутствующий файл — ошибка с путём."""
        with self.assertRaises(SearchConfigError):
            load_search_config(PROJECT_ROOT / "config" / "no-such-search.yaml")

    def test_broken_yaml_raises(self) -> None:
        """Повреждённый YAML объясняется."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "search.yaml"
            path.write_text("topics: [unclosed", encoding="utf-8")

            with self.assertRaises(SearchConfigError):
                load_search_config(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
