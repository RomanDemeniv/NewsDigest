"""Ручная проверка RSS-сборщика на реальных лентах.

ВАЖНО: этот тест ходит в интернет. Заглушек здесь нет — используются
настоящие RSS/Atom-ленты новостных сайтов, поэтому результат зависит от
доступности сайтов из вашей сети и от того, изменился ли адрес ленты.

Запуск из корня проекта:

    & ".\\.venv\\Scripts\\python.exe" ".\\tests\\manual_test_real_rss.py"

Тест не сохраняет ничего на диск: ни JSON, ни CSV, ни журналов.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

# При прямом запуске файла корень проекта не попадает в sys.path —
# добавляем вручную, иначе импорт пакета src упадёт с ModuleNotFoundError.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rss_collector import NewsItem, collect_feed, collect_feeds  # noqa: E402

#: Сколько заголовков показывать по каждой ленте.
TITLES_TO_SHOW = 3

#: Длина заголовка, после которой он обрезается при печати.
TITLE_MAX_LEN = 95

#: Таймаут одного запроса в секундах (больше, чем в модуле: сайты бывают медленными).
TIMEOUT = 20.0


@dataclass(frozen=True)
class Source:
    """Описание одной проверяемой ленты."""

    name: str
    url: str
    note: str = ""


# Список лент, которые тест реально скачивает.
SOURCES: list[Source] = [
    Source(
        name="Reuters — Business",
        url="https://feeds.reuters.com/reuters/businessNews",
        note="адрес взят из задания; сервис feeds.reuters.com прекратил работу "
        "несколько лет назад, поэтому здесь ожидаема ошибка — тест её покажет",
    ),
    Source(
        name="BBC Business",
        url="https://feeds.bbci.co.uk/news/business/rss.xml",
        note="стандартная лента BBC",
    ),
    Source(
        name="Energy Today",
        url="https://energytoday.pro/feed/",
        note="официальная RSS-лента сайта energytoday.pro (WordPress)",
    ),
    Source(
        name="EIA — Today in Energy",
        url="https://www.eia.gov/rss/todayinenergy.xml",
        note="официальная лента U.S. Energy Information Administration",
    ),
]

# Источники, для которых официальный RSS достоверно определить НЕ удалось.
# Пропускаем их и объясняем причину — выдумывать адреса нельзя.
SKIPPED_SOURCES: list[tuple[str, str]] = [
    (
        "IEA — International Energy Agency",
        "официальной RSS-ленты нет: iea.org/rss отдаёт 404, а лента, которую "
        "предлагает iea.org/news, — сторонний сервис-посредник, а не "
        "официальный канал IEA. Требует отдельного решения.",
    ),
]


def _shorten(text: str, limit: int = TITLE_MAX_LEN) -> str:
    """Обрезать длинный заголовок, чтобы строка отчёта оставалась читаемой."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _print_items(items: list[NewsItem], limit: int = TITLES_TO_SHOW) -> None:
    """Напечатать несколько заголовков с датами публикации."""
    if not items:
        print("        Заголовки: (лента не вернула ни одной новости)")
        return

    print("        Заголовки:")
    for item in items[:limit]:
        published = item.published or "дата не указана"
        print(f"          • {_shorten(item.title)}")
        print(f"            {published}")


def _check_single(source: Source, index: int, total: int) -> tuple[int, bool]:
    """Скачать одну ленту и напечатать отчёт по ней.

    Возвращает пару ``(сколько новостей получено, успешно ли)``.
    Любая ошибка перехватывается: сбой одной ленты не должен мешать остальным.
    """
    print()
    print(f"[{index}/{total}] {source.name}")
    print(f"        URL: {source.url}")
    if source.note:
        print(f"        Примечание: {source.note}")

    try:
        items = collect_feed(source.url, timeout=TIMEOUT)
    except Exception as exc:  # noqa: BLE001 — ловим намеренно всё
        # Печатаем тип исключения и текст: так видно, сетевая это проблема
        # или лента скачалась, но не разобралась.
        print(f"        Статус: ОШИБКА — {type(exc).__name__}: {exc}")
        return 0, False

    if not items:
        print("        Статус: OK, но новостей нет (пустая лента)")
        return 0, True

    print(f"        Статус: OK — новостей: {len(items)}")
    _print_items(items)
    return len(items), True


def _check_batch() -> None:
    """Проверить пакетный интерфейс ``collect_feeds`` на всём списке адресов.

    Отдельный проход: ``collect_feeds`` объединяет новости разных лент в один
    список и не сообщает, какая новость из какой ленты, поэтому для отчёта
    «по лентам» выше используется ``collect_feed``. Здесь же проверяется
    дедупликация между лентами и пакетная обработка ошибок.

    Внимание: этот вызов выполняет собственные сетевые запросы, поэтому
    каждый сайт за один прогон теста опрашивается дважды.
    """
    print()
    print("=" * 70)
    print("ПРОВЕРКА ПАКЕТНОГО РЕЖИМА collect_feeds()")
    print("=" * 70)

    urls = [source.url for source in SOURCES]

    try:
        merged, errors = collect_feeds(urls, timeout=TIMEOUT)
    except Exception as exc:  # noqa: BLE001 — пакетный вызов тоже не должен ронять тест
        print(f"  Пакетный сбор не удался целиком: {type(exc).__name__}: {exc}")
        return

    print(f"  Уникальных новостей после объединения: {len(merged)}")
    print(f"  Лент с ошибкой: {len(errors)}")
    for url, exc in errors:
        print(f"    • {url}")
        print(f"      {type(exc).__name__}: {exc}")


def main() -> int:
    """Точка входа: проверить все ленты и напечатать общую статистику."""
    print("=" * 70)
    print("РУЧНАЯ ПРОВЕРКА RSS-СБОРЩИКА НА РЕАЛЬНЫХ ИСТОЧНИКАХ")
    print("=" * 70)
    print(f"Лент к проверке: {len(SOURCES)}")

    checked = 0
    succeeded = 0
    failed = 0
    total_items = 0

    for index, source in enumerate(SOURCES, start=1):
        checked += 1
        count, ok = _check_single(source, index, len(SOURCES))
        total_items += count
        if ok:
            succeeded += 1
        else:
            failed += 1

    _check_batch()

    print()
    print("=" * 70)
    print("ИТОГО")
    print("=" * 70)
    print(f"  Лент проверено:        {checked}")
    print(f"  Успешно обработано:    {succeeded}")
    print(f"  Завершилось ошибкой:   {failed}")
    print(f"  Новостей собрано:      {total_items}")

    if SKIPPED_SOURCES:
        print()
        print(f"  Пропущено источников:  {len(SKIPPED_SOURCES)}")
        for name, reason in SKIPPED_SOURCES:
            print(f"    • {name}")
            print(f"      Причина: {reason}")

    print()
    if checked == 0:
        print("Ни одна лента не проверялась — список источников пуст.")
        return 1
    if succeeded == 0:
        print("Ни одна лента не обработалась успешно. Проверьте интернет и адреса.")
        return 1

    print("Проверка завершена. Результаты не сохранялись на диск.")
    return 0


if __name__ == "__main__":
    # На Windows консоль может не уметь печатать кириллицу — переключаем на UTF-8.
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

    raise SystemExit(main())
