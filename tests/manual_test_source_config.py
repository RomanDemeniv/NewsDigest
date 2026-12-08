"""Автономный офлайн-тест загрузчика конфигурации источников.

Тест не обращается к интернету: читается только локальный
``config/sources.yaml`` и временные файлы в системном каталоге.

Запуск из корня проекта::

    python tests/manual_test_source_config.py
"""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

# При прямом запуске файла корень проекта не попадает в sys.path —
# добавляем вручную, иначе импорт пакета src завершится ошибкой.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.source_config import (  # noqa: E402  (импорт после правки sys.path)
    SourceConfigError,
    get_enabled_sources,
    load_sources_config,
    validate_sources_config,
)

#: Настоящий файл конфигурации проекта.
CONFIG_PATH = PROJECT_ROOT / "config" / "sources.yaml"

#: Ожидаемый набор идентификаторов после проверки девяти источников.
EXPECTED_IDS = {
    "energy_today",
    "eia_today",
    "eia_press",
    "cbr_press",
    "ixbt_news",
    "gsmarena_news",
    "kanobu_games",
    "gamesindustry_biz",
    "scmp_news",
}


class SourceConfigTest(unittest.TestCase):
    """Проверки чтения, валидации и фильтрации источников."""

    def setUp(self) -> None:
        """Загрузить настоящую конфигурацию проекта."""
        self.config: dict[str, Any] = load_sources_config(CONFIG_PATH)

    def _copy(self) -> dict[str, Any]:
        """Глубокая копия конфигурации: правки не должны задевать оригинал."""
        return copy.deepcopy(self.config)

    @staticmethod
    def _set_field(
        config: dict[str, Any], index: int, field: str, value: Any
    ) -> None:
        """Записать значение в поле источника, поддерживая путь через точку."""
        source = config["sources"][index]
        if "." in field:
            head, tail = field.split(".", 1)
            source[head][tail] = value
        else:
            source[field] = value

    # ------------------------------------------------------------------
    # Успешные сценарии
    # ------------------------------------------------------------------

    def test_loads_current_config(self) -> None:
        """Текущий sources.yaml читается как словарь со списком sources."""
        self.assertIsInstance(self.config, dict)
        self.assertIn("sources", self.config, "В конфигурации нет поля 'sources'")
        self.assertIsInstance(self.config["sources"], list)

    def test_finds_all_configured_sources(self) -> None:
        """В конфигурации ровно девять источников с ожидаемыми id."""
        sources = self.config["sources"]
        self.assertEqual(
            len(sources), 9, f"Ожидалось 9 источников, найдено {len(sources)}"
        )
        actual_ids = {source["id"] for source in sources}
        self.assertEqual(
            actual_ids, EXPECTED_IDS, f"Набор id отличается: {actual_ids}"
        )

    def test_validate_accepts_current_config(self) -> None:
        """Текущая конфигурация проходит валидацию без исключения."""
        self.assertIsNone(validate_sources_config(self.config))

    def test_returns_only_enabled_sources(self) -> None:
        """Возвращаются только источники с enabled: true."""
        enabled_all = get_enabled_sources(self.config)
        self.assertEqual(
            len(enabled_all), 9, "Все девять источников в текущем файле включены"
        )

        config = self._copy()
        config["sources"][1]["enabled"] = False
        enabled = get_enabled_sources(config)

        self.assertEqual(
            len(enabled), 8, f"Ожидалось 8 включённых источников, получено {len(enabled)}"
        )
        self.assertNotIn(
            "eia_today",
            {source["id"] for source in enabled},
            "Выключенный источник не должен попадать в результат",
        )

    # ------------------------------------------------------------------
    # Ошибки структуры
    # ------------------------------------------------------------------

    def test_duplicate_ids_detected(self) -> None:
        """Повторяющийся id обнаруживается с указанием самого id."""
        config = self._copy()
        duplicate = config["sources"][0]["id"]
        config["sources"][1]["id"] = duplicate

        with self.assertRaises(SourceConfigError) as ctx:
            validate_sources_config(config)

        message = str(ctx.exception)
        self.assertIn("повторяющийся id", message)
        self.assertIn(duplicate, message)
        self.assertIn("sources[1]", message)

    def test_missing_required_field(self) -> None:
        """Отсутствие обязательного поля указывает источник и поле."""
        config = self._copy()
        del config["sources"][0]["feed_url"]

        with self.assertRaises(SourceConfigError) as ctx:
            validate_sources_config(config)

        message = str(ctx.exception)
        self.assertIn("feed_url", message, "В ошибке должно быть имя поля")
        self.assertIn(
            "energy_today", message, "В ошибке должно быть имя источника"
        )

    def test_missing_file_raises(self) -> None:
        """Отсутствующий файл даёт понятную ошибку, а не FileNotFoundError."""
        missing = PROJECT_ROOT / "config" / "no_such_sources.yaml"

        with self.assertRaises(SourceConfigError) as ctx:
            load_sources_config(missing)

        self.assertIn("не найден", str(ctx.exception))

    def test_invalid_yaml_raises(self) -> None:
        """Синтаксически битый YAML превращается в SourceConfigError."""
        # Файл создаётся в системном временном каталоге, а не в проекте,
        # и удаляется сразу после проверки.
        with tempfile.TemporaryDirectory() as tmp_dir:
            broken = Path(tmp_dir) / "broken.yaml"
            broken.write_text("sources: [\n  - id: broken\n", encoding="utf-8")

            with self.assertRaises(SourceConfigError) as ctx:
                load_sources_config(broken)

            self.assertIn("некорректный YAML", str(ctx.exception))

    def test_sources_must_be_list(self) -> None:
        """Поле sources обязано быть списком."""
        with self.assertRaises(SourceConfigError):
            validate_sources_config({"sources": {"id": "single"}})

    def test_empty_sources_list_rejected(self) -> None:
        """Пустой список источников считается ошибкой."""
        with self.assertRaises(SourceConfigError):
            validate_sources_config({"sources": []})

    # ------------------------------------------------------------------
    # Ошибки значений
    # ------------------------------------------------------------------

    def test_invalid_feed_url(self) -> None:
        """Некорректный адрес ленты отклоняется."""
        for bad_url in ("ftp://example.org/rss", "example.org/rss", "https:///rss"):
            with self.subTest(url=bad_url):
                config = self._copy()
                self._set_field(config, 2, "feed_url", bad_url)

                with self.assertRaises(SourceConfigError) as ctx:
                    validate_sources_config(config)

                self.assertIn("feed_url", str(ctx.exception))

    def test_invalid_enabled(self) -> None:
        """enabled должен быть именно логическим значением."""
        for bad_value in ("yes", 1, 0, None):
            with self.subTest(value=bad_value):
                config = self._copy()
                self._set_field(config, 0, "enabled", bad_value)

                with self.assertRaises(SourceConfigError) as ctx:
                    validate_sources_config(config)

                self.assertIn("enabled", str(ctx.exception))

    def test_unknown_reference_values(self) -> None:
        """Неизвестные значения справочников отклоняются с именем поля."""
        cases = (
            ("access", "api"),
            ("type", "blog"),
            ("tier", 9),
            ("reliability", "excellent"),
            ("topics", ["weather"]),
            ("verify.status", "maybe"),
        )
        for field, bad_value in cases:
            with self.subTest(field=field, value=bad_value):
                config = self._copy()
                self._set_field(config, 3, field, bad_value)

                with self.assertRaises(SourceConfigError) as ctx:
                    validate_sources_config(config)

                self.assertIn(field.split(".")[0], str(ctx.exception))

    def test_empty_group_rejected(self) -> None:
        """Пустые группы независимости и дедупликации недопустимы."""
        for field in ("independence_group", "dedupe_group"):
            with self.subTest(field=field):
                config = self._copy()
                self._set_field(config, 4, field, "   ")

                with self.assertRaises(SourceConfigError) as ctx:
                    validate_sources_config(config)

                self.assertIn(field, str(ctx.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
