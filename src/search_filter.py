"""Узкие программные исключения очевидно неновостных страниц поиска.

Активный поиск приносит не только статьи: вакансии, профили компаний,
главные страницы, товарные каталоги, страницы комментариев и рекламные
подборки. Такие страницы не являются событием, сколько бы слов из темы в
них ни было.

Правила намеренно узкие и опираются прежде всего на **адрес** страницы:

* исключение невозможно по одному слову в заголовке или описании;
* для неоднозначных адресов (``/company/``, ``/category/``) требуется
  дополнительный текстовый признак;
* обычная статья с словом «вакансия» в тексте или с якорем ``#comments``
  не исключается: якорь не входит в путь, а путь статьи не заканчивается
  на ``/comments``;
* справочные хабы (``/topic/``, ``/tag/``, ``/sitemap``) исключаются
  отдельным правилом: это тоже не новость, а навигация.

Модуль не ходит в сеть и ничего не сохраняет.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "NON_NEWS_RULES",
    "RULE_LABELS",
    "ExclusionRule",
    "exclusion_reason",
    "exclusion_rule",
]

#: Названия причин для статистики и отчётов.
RULE_LABELS: dict[str, str] = {
    "vacancy": "вакансия",
    "company_profile": "профиль компании",
    "homepage": "главная страница",
    "catalog": "товарный каталог",
    "comments": "страница комментариев",
    "advertising": "рекламная подборка",
    "reference_hub": "справочный хаб",
}

#: Сегменты пути, которые бывают у вакансий.
_JOB_SEGMENTS = frozenset(
    {"job", "jobs", "vacancy", "vacancies", "career", "careers", "вакансии"}
)

#: Признаки площадок по трудоустройству в домене.
_JOB_HOST_MARKERS = ("job", "career", "apply", "vacanc", "rabota", "superjob", "hh.")

#: Текстовые признаки вакансии (только вместе с адресным признаком).
_VACANCY_TEXT = re.compile(
    r"\bваканси|vacanc|job opening|apply now|зарплата\s+от\b|"
    r"ищем\s+сотрудник|требуется\s+(?:менеджер|инженер|специалист)",
    re.IGNORECASE,
)

#: Последние сегменты пути, означающие профиль компании или страницу «о нас».
_PROFILE_LAST = frozenset(
    {"profile", "company-profile", "about", "about-us", "о-компании", "профиль"}
)

#: Сегменты, которые могут быть разделом профилей, а могут — тегом новостей.
_PROFILE_SEGMENTS = frozenset(
    {"company", "companies", "organization", "organizations", "brand", "brands"}
)

_PROFILE_TEXT = re.compile(
    r"профиль компании|company profile|о компании|company overview|"
    r"about the company|штаб-квартира|headquarters|рыночная капитализация|"
    r"market cap",
    re.IGNORECASE,
)

#: Какие сегменты пути означают корень сайта.
_INDEX_FILES = frozenset({"index.html", "index.htm", "index.php", "index.shtml"})

#: Двухбуквенные локали, корень которых — главная страница.
_LOCALE_ROOTS = frozenset(
    {"ru", "en", "de", "fr", "es", "it", "pt", "zh", "ja", "ko", "tr", "pl", "uk"}
)

#: Сегменты пути товарных каталогов и подборок.
_CATALOG_SEGMENTS = frozenset(
    {
        "catalog",
        "catalogs",
        "каталог",
        "каталоги",
        "shop",
        "store",
        "product",
        "products",
        "collection",
        "collections",
        "tovar",
        "tovary",
        "товары",
        "podborka",
        "подборка",
    }
)

_CATALOG_TEXT = re.compile(
    r"каталог|купить|в корзину|\bцена\b|price|buy now|shop now|товары|"
    r"подборка|скидк|промокод",
    re.IGNORECASE,
)

#: Последние сегменты пути страниц комментариев.
_COMMENT_LAST = frozenset(
    {"comments", "comment", "комментарии", "комментарий", "kommentarii"}
)

#: Сегменты пути рекламных материалов.
_AD_SEGMENTS = frozenset(
    {
        "promo",
        "promocode",
        "advert",
        "advertising",
        "advertorial",
        "sponsored",
        "partner-material",
        "podborka",
        "deals",
        "discount",
        "coupon",
    }
)

_AD_TEXT = re.compile(
    r"скидк|промокод|реклам|подборк|купить|\bцена\b|deal|discount|coupon|"
    r"advertorial|sponsored",
    re.IGNORECASE,
)

#: Заголовки рекламных подборок и «лучших товаров».
_AD_TITLE = re.compile(
    r"^\s*(?:лучшие|топ-?\s*\d*|подборка|обзор цен|скидки|промокод|deals|"
    r"best\s|top\s+\d+)",
    re.IGNORECASE,
)

#: Сегменты пути справочных хабов и навигации.
_HUB_SEGMENTS = frozenset({"topic", "topics", "tag", "tags", "sitemap"})


@dataclass(frozen=True, slots=True)
class ExclusionRule:
    """Одно правило исключения неновостной страницы.

    Атрибуты:
        code: Машинный код причины.
        label: Человеческое название.
    """

    code: str
    label: str


NON_NEWS_RULES: tuple[ExclusionRule, ...] = tuple(
    ExclusionRule(code=code, label=label) for code, label in RULE_LABELS.items()
)

_BY_CODE = {rule.code: rule for rule in NON_NEWS_RULES}


def _segments(url: str) -> tuple[str, ...]:
    """Сегменты пути в нижнем регистре, без пустых и без конечного слеша."""
    path = urlsplit(url).path
    return tuple(part for part in path.lower().split("/") if part)


def _host(url: str) -> str:
    """Домен без ``www.`` в нижнем регистре."""
    host = urlsplit(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def _has_any(segments: tuple[str, ...], values: frozenset[str]) -> bool:
    """Есть ли в пути хотя бы один сегмент из набора."""
    return any(segment in values for segment in segments)


def _vacancy(url: str, text: str) -> bool:
    """Вакансия: адрес вакансии и подтверждение площадкой или текстом."""
    segments = _segments(url)
    if not _has_any(segments, _JOB_SEGMENTS):
        return False
    host = _host(url)
    if any(marker in host for marker in _JOB_HOST_MARKERS):
        return True
    if segments and segments[-1] in _JOB_SEGMENTS:
        return True
    return bool(_VACANCY_TEXT.search(text))


def _company_profile(url: str, text: str) -> bool:
    """Профиль компании: ``/profile`` или ``/company/`` с профилем в тексте."""
    segments = _segments(url)
    if not segments:
        return False
    if segments[-1] in _PROFILE_LAST:
        return True
    # Профиль бывает не последним сегментом (``/quote/BEEM/profile/history``).
    if _has_any(segments[:-1], frozenset({"profile"})):
        return True
    if _has_any(segments, _PROFILE_SEGMENTS) and _PROFILE_TEXT.search(text):
        return True
    return False


def _homepage(url: str) -> bool:
    """Главная страница: корень, корневой ``index.*`` или корень локали.

    ``index.html`` в конце длинного пути — это страница статьи, а не
    главная: так публикуют, например, TweakTown. Поэтому индексный файл
    считается главной только в корне или в корне локали.
    """
    segments = _segments(url)
    if not segments:
        return True
    if segments[-1] in _INDEX_FILES:
        if len(segments) == 1:
            return True
        return len(segments) == 2 and segments[0] in _LOCALE_ROOTS
    # /en, /ru/, /zh — языковой корень, а не статья.
    return len(segments) == 1 and segments[0] in _LOCALE_ROOTS


def _catalog(url: str, text: str) -> bool:
    """Товарный каталог: сегмент каталога и товарный признак."""
    segments = _segments(url)
    if not _has_any(segments, _CATALOG_SEGMENTS):
        return False
    if segments and segments[-1] in _CATALOG_SEGMENTS:
        return True
    return bool(_CATALOG_TEXT.search(text))


def _comments(url: str) -> bool:
    """Страница комментариев: путь заканчивается на ``comments``.

    Раздел издания с названием ``comments`` в середине пути — это рубрика
    аналитики, а не страница обсуждения, поэтому проверяется только конец.
    """
    segments = _segments(url)
    return bool(segments) and segments[-1] in _COMMENT_LAST


def _advertising(url: str, text: str, title: str) -> bool:
    """Рекламная подборка: рекламный адрес или заголовок подборки с ценой."""
    segments = _segments(url)
    if _has_any(segments, _AD_SEGMENTS) and _AD_TEXT.search(f"{title} {text}"):
        return True
    if _AD_TITLE.search(title) and _AD_TEXT.search(text):
        return True
    return False


def _reference_hub(url: str) -> bool:
    """Справочный хаб: ``/topic/``, ``/tag/``, ``/sitemap``."""
    return _has_any(_segments(url), _HUB_SEGMENTS)


def exclusion_rule(url: str, title: str = "", text: str = "") -> ExclusionRule | None:
    """Правило, по которому страница считается неновостной, или ``None``.

    Аргументы:
        url: Адрес страницы (якорь и параметры не мешают: путь берётся
            отдельно).
        title: Заголовок страницы.
        text: Описание или выдержка (не полный текст статьи).

    Возвращает:
        :class:`ExclusionRule` или ``None``, если признаков неновостной
        страницы нет.
    """
    if not isinstance(url, str) or not url.strip():
        return None
    cleaned_title = title if isinstance(title, str) else ""
    cleaned_text = text if isinstance(text, str) else ""

    checks = (
        ("vacancy", lambda: _vacancy(url, f"{cleaned_title} {cleaned_text}")),
        ("company_profile", lambda: _company_profile(url, cleaned_text)),
        ("homepage", lambda: _homepage(url)),
        ("catalog", lambda: _catalog(url, f"{cleaned_title} {cleaned_text}")),
        ("comments", lambda: _comments(url)),
        ("advertising", lambda: _advertising(url, cleaned_text, cleaned_title)),
        ("reference_hub", lambda: _reference_hub(url)),
    )
    for code, check in checks:
        if check():
            return _BY_CODE[code]
    return None


def exclusion_reason(url: str, title: str = "", text: str = "") -> str | None:
    """Код причины исключения или ``None`` (краткая форма)."""
    rule = exclusion_rule(url, title, text)
    return rule.code if rule else None
