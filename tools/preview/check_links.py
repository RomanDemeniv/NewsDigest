"""Проверка внутренних ссылок и якорей локальной сборки NewsDigest.

Скрипт читает собранный каталог (результат `tools/preview/render.mjs`),
обходит все HTML-страницы, проверяет:

* существование файлов, на которые ведут внутренние ссылки, картинки,
  стили и скрипты;
* наличие целей у якорей (`#event_id`, `#topic-<код>`, `#archive`, ...);
* уникальность `id` на странице: повтор ломает прямые ссылки.

Внешние адреса не загружаются: проверка полностью офлайн.

Запуск из корня проекта::

    python tools/preview/check_links.py .tmp/site-prod
    python tools/preview/check_links.py .tmp/site-b --baseurl /NewsDigest
"""

from __future__ import annotations

import argparse
import posixpath
import re
import sys
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ID_RE = re.compile(r'(?<![-\w])id="([^"]+)"')
NAME_RE = re.compile(r'(?<![-\w])name="([^"]+)"')


class LinkParser(HTMLParser):
    """Собрать ссылки, источники и идентификаторы одной страницы."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[str] = []
        self.assets: list[str] = []
        self.ids: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {name: value for name, value in attrs}
        if tag == "a" and values.get("href"):
            self.links.append(values["href"] or "")
        elif tag in ("img", "script", "source") and values.get("src"):
            self.assets.append(values["src"] or "")
        elif tag == "link" and values.get("href"):
            self.assets.append(values["href"] or "")
        if values.get("id"):
            self.ids.append(values["id"] or "")


def target_path(page: str, href: str, baseurl: str) -> tuple[str | None, str]:
    """Путь цели внутри сборки и якорь. ``None`` — внешняя ссылка.

    ``page`` — путь HTML-файла от корня сборки, например
    ``archive/index.html``. Это позволяет правильно разрешить ссылку
    ``#main``: она ведёт на тот же файл, а не в каталог ``archive``.
    """
    parts = urlsplit(href)
    if parts.scheme or parts.netloc:
        return None, ""
    path = unquote(parts.path)
    if not path:
        candidate = page
    elif path.startswith(baseurl + "/"):
        path = path[len(baseurl):]
        candidate = posixpath.normpath(path).lstrip("/")
    elif baseurl and path == baseurl:
        candidate = "index.html"
    elif path.startswith("/"):
        candidate = posixpath.normpath(path).lstrip("/")
    else:
        candidate = posixpath.normpath(
            posixpath.join(posixpath.dirname(page), path)
        ).lstrip("/")
    if path.endswith("/") or not candidate:
        candidate = posixpath.join(candidate, "index.html")
    return candidate, unquote(parts.fragment)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path, help="каталог собранного сайта")
    parser.add_argument("--baseurl", default="", help="префикс baseurl, например /NewsDigest")
    args = parser.parse_args(argv)

    site = args.site.resolve()
    if not site.is_dir():
        print(f"нет каталога сборки: {site}", file=sys.stderr)
        return 2

    pages = sorted(path for path in site.rglob("*.html"))
    parsed: dict[str, LinkParser] = {}
    problems: list[str] = []

    for absolute in pages:
        relative = absolute.relative_to(site).as_posix()
        source = absolute.read_text(encoding="utf-8")
        page = LinkParser()
        page.feed(source)
        # `name` — тоже допустимая цель якоря в старом HTML.
        page.ids.extend(NAME_RE.findall(source))
        parsed[relative] = page
        for identifier, count in _counts(ID_RE.findall(source)).items():
            if count > 1:
                problems.append(f"{relative}: повторяется id {identifier!r} ({count})")

    checked_links = 0
    checked_assets = 0
    for relative, page in parsed.items():
        for href in page.links:
            candidate, fragment = target_path(relative, href, args.baseurl)
            if candidate is None:
                continue
            checked_links += 1
            target = site / candidate
            if target.is_dir():
                candidate = posixpath.join(candidate, "index.html")
                target = site / candidate
            if not target.is_file():
                problems.append(f"{relative}: ссылка {href!r} ведёт в никуда ({candidate})")
                continue
            if fragment and candidate.endswith(".html"):
                target_page = parsed.get(candidate)
                if target_page is None:
                    target_page = LinkParser()
                    target_page.feed(target.read_text(encoding="utf-8"))
                if fragment not in target_page.ids:
                    problems.append(
                        f"{relative}: якорь {href!r} не найден на {candidate}"
                    )
        for src in page.assets:
            candidate, _fragment = target_path(relative, src, args.baseurl)
            if candidate is None:
                continue
            checked_assets += 1
            if not (site / candidate).is_file():
                problems.append(f"{relative}: файл {src!r} не найден ({candidate})")

    print(f"страниц: {len(parsed)}, ссылок: {checked_links}, файлов: {checked_assets}")
    if problems:
        for problem in problems:
            print(f"  - {problem}")
        print(f"проблем: {len(problems)}", file=sys.stderr)
        return 1
    print("внутренние ссылки, якоря и id в порядке")
    return 0


def _counts(values: list[str]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for value in values:
        counts[value] += 1
    return counts


if __name__ == "__main__":
    raise SystemExit(main())
