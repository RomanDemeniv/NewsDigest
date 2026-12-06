/**
 * Функциональные проверки интерфейса в headless Chrome (пакеты 4.2–4.6).
 *
 * Проверяется то, что не видно на статическом скриншоте: тема и её
 * сохранение, сетка главной, компактный краткий уровень, фильтр выпуска по
 * направлениям, якорные переходы, архив (дата, соседи, отсутствие
 * предпросмотров), визуализации, подписи источников, контраст текста,
 * мобильная адаптация и совместимость со старым архивом.
 *
 * Требуется запущенный Chrome с --remote-debugging-port=9222 и локальная
 * сборка на 127.0.0.1:8077 (предпросмотр) и 127.0.0.1:8078 (production-вид).
 *
 *   node tools/preview/check-ui.mjs
 */

import process from "node:process";
import { closeTab, evaluate, navigate, openTab } from "./cdp.mjs";

const HOME = "http://127.0.0.1:8077/";
const ISSUE = "http://127.0.0.1:8077/preview-src/3.4.5-c-full/digest.html";
// Демонстрационная страница живёт в отдельной сборке (8079): её нет в сборке,
// с которой снимаются скриншоты главной, чтобы условные данные не попадали
// в архив выпусков на снимке.
const COMPONENTS = "http://127.0.0.1:8079/preview-src/3.4.5-0-components/digest.html";
const ARCHIVE = "http://127.0.0.1:8077/archive/";
const LEGACY = "http://127.0.0.1:8078/archive/2026-12-06/digest.html";
const PROD_HOME = "http://127.0.0.1:8078/";
const PROD_ARCHIVE = "http://127.0.0.1:8078/archive/";

const failures = [];
const checks = [];

function check(name, condition, details = "") {
  checks.push({ name, condition: Boolean(condition), details });
  if (!condition) failures.push(`${name}${details ? ` — ${details}` : ""}`);
}

function equal(name, actual, expected) {
  check(name, actual === expected, `получено ${JSON.stringify(actual)}, ожидалось ${JSON.stringify(expected)}`);
}

function wait(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** Перейти по адресу, который отличается только якорем: полной загрузки нет. */
async function navigateHash(tab, url) {
  await tab.send("Page.navigate", { url });
  await wait(650);
}

/** Переход, инициированный кликом или сменой select: дождаться загрузки. */
async function navigateBy(tab, expression) {
  const loaded = tab.once("Page.loadEventFired");
  await evaluate(tab, expression);
  await loaded;
  await wait(400);
}

/** Скрипт, который считает колонки сетки и отсутствие переполнения. */
const LAYOUT_SCRIPT = `(() => {
  const stories = document.querySelector('.stories--main');
  const columns = stories ? getComputedStyle(stories).gridTemplateColumns.split(' ').filter(Boolean).length : 0;
  const image = document.querySelector('.media--illustration img');
  const leadCard = image ? image.closest('.story') : null;
  return {
    columns,
    overflow: document.documentElement.scrollWidth - window.innerWidth,
    briefCards: document.querySelectorAll('.stories--main > .story').length,
    compactLead: document.querySelectorAll('.story--lead.story--brief').length,
    detailsInBrief: document.querySelectorAll('.stories--main .story details').length,
    figuresInBrief: Array.from(document.querySelectorAll('.stories--main .story-figures')).map((list) => list.children.length),
    mediaInBrief: document.querySelectorAll('.stories--main .media').length,
    illustrations: document.querySelectorAll('.media--illustration').length,
    illustrationWidth: image ? Math.round(image.getBoundingClientRect().width) : 0,
    leadWidth: leadCard ? Math.round(leadCard.getBoundingClientRect().width) : 0,
    illustrationCaption: (document.querySelector('.media--illustration figcaption') || {}).textContent || '',
    illustrationAlt: (document.querySelector('.media--illustration img') || {}).alt || '',
    sourceMore: Array.from(document.querySelectorAll('.story-source-more')).map((node) => node.textContent.trim()),
    primaryNames: Array.from(document.querySelectorAll('.story-source > a')).slice(0, 3).map((node) => node.textContent.trim()),
    domains: Array.from(document.querySelectorAll('.story-source .source-domain')).slice(0, 3).map((node) => node.textContent.trim()),
    directionLinks: document.querySelectorAll('.directions .direction a').length,
    directionHrefs: Array.from(document.querySelectorAll('.directions .direction a')).slice(0, 2).map((node) => node.getAttribute('href')),
  };
})()`;

/** Состояние фильтра выпуска. */
const FILTER_SCRIPT = `(() => {
  const buttons = Array.from(document.querySelectorAll('[data-topic-filter]'));
  const cards = Array.from(document.querySelectorAll('.issue .story[data-event-id]'));
  const visible = cards.filter((card) => !card.hidden);
  const pressed = buttons.filter((button) => button.getAttribute('aria-pressed') === 'true');
  const counts = {};
  for (const button of buttons) {
    const value = button.querySelector('.topic-filter-count');
    counts[button.getAttribute('data-topic-filter')] = value ? Number(value.textContent) : null;
  }
  return {
    total: cards.length,
    visible: visible.length,
    visibleIds: visible.map((card) => card.id),
    visibleTopics: visible.map((card) => card.getAttribute('data-topics') || ''),
    active: pressed.length === 1 ? pressed[0].getAttribute('data-topic-filter') : null,
    pressedCount: pressed.length,
    disabled: buttons.filter((button) => button.disabled).length,
    counts,
    status: (document.querySelector('[data-topic-status]') || {}).textContent || '',
    emptyHidden: (document.querySelector('[data-topic-empty]') || {}).hidden,
    emptyText: (document.querySelector('[data-topic-empty]') || {}).textContent || '',
    hash: window.location.hash,
    extraChips: document.querySelectorAll('.story-topic--extra').length,
    hasTopicIndex: document.querySelectorAll('.topic-index').length,
    details: (() => {
      const node = document.querySelector('details.issue-visuals');
      return node ? { exists: true, open: node.open } : { exists: false, open: false };
    })(),
    visualsAfterAdditional: (() => {
      const additional = document.querySelector('#additional');
      const visuals = document.querySelector('#issue-visuals');
      return Boolean(additional && visuals && (additional.compareDocumentPosition(visuals) & Node.DOCUMENT_POSITION_FOLLOWING));
    })(),
  };
})()`;

/** Скрипт проверки блоков визуализации. */
const VISUALS_SCRIPT = `(() => {
  const svg = document.querySelector('svg.viz-series-svg');
  const polylines = Array.from(document.querySelectorAll('polyline.viz-line')).map((node) => node.getAttribute('points'));
  return {
    indicators: document.querySelectorAll('.viz-indicator').length,
    charts: document.querySelectorAll('.viz').length,
    share: document.querySelectorAll('.viz--share').length,
    series: document.querySelectorAll('.viz--series').length,
    steps: document.querySelectorAll('.viz--steps').length,
    comparison: document.querySelectorAll('.viz--comparison').length,
    segments: document.querySelectorAll('.viz-segment').length,
    dots: document.querySelectorAll('.viz-dot').length,
    seriesValues: document.querySelectorAll('.viz-series-values li').length,
    basis: Array.from(document.querySelectorAll('.viz-basis')).map((node) => node.className.replace('viz-basis ', '')),
    polylines,
    nan: /NaN|undefined/.test(document.querySelector('.issue') ? document.querySelector('.issue').innerHTML : ''),
    shareWidths: Array.from(document.querySelectorAll('.viz-segment')).map((node) => node.style.getPropertyValue('--w')),
    stepsStates: Array.from(document.querySelectorAll('.viz-step')).map((node) => node.className),
    svgLabel: svg ? svg.getAttribute('aria-label') : null,
    shareTitle: (document.querySelector('.viz--share .viz-title') || {}).textContent || '',
  };
})()`;

/** Состояние страницы архива. */
const ARCHIVE_SCRIPT = `(() => {
  const items = Array.from(document.querySelectorAll('.archive-item'));
  return {
    items: items.length,
    dates: items.map((item) => (item.querySelector('time[datetime]') || {}).getAttribute ? item.querySelector('time[datetime]').getAttribute('datetime') : null),
    titles: items.map((item) => (item.querySelector('.archive-title') || {}).textContent || ''),
    statuses: items.map((item) => (item.querySelector('.pill') || {}).textContent || ''),
    counts: Array.from(document.querySelectorAll('.archive-count')).map((node) => node.textContent.trim()),
    previews: Array.from(document.querySelectorAll('.badge')).filter((node) => node.textContent.includes('предпросмотр')).length,
    options: document.querySelectorAll('[data-archive-select] option').length,
    neighbors: document.querySelectorAll('.archive-neighbor:not(.archive-neighbor--empty)').length,
    emptyNeighbors: document.querySelectorAll('.archive-neighbor--empty').length,
    select: Boolean(document.querySelector('[data-archive-select]')),
    filters: document.querySelectorAll('[data-topic-filter]').length,
    overflow: document.documentElement.scrollWidth - window.innerWidth,
  };
})()`;

/** Отношение контраста по WCAG 2.1 для набора селекторов. */
const CONTRAST_SCRIPT = `(() => {
  const parse = (value) => {
    const match = value.match(/rgba?\\(([^)]+)\\)/);
    if (!match) return null;
    const parts = match[1].split(',').map((part) => parseFloat(part));
    return { r: parts[0], g: parts[1], b: parts[2], a: parts.length > 3 ? parts[3] : 1 };
  };
  const channel = (value) => {
    const srgb = value / 255;
    return srgb <= 0.03928 ? srgb / 12.92 : Math.pow((srgb + 0.055) / 1.055, 2.4);
  };
  const luminance = (color) => 0.2126 * channel(color.r) + 0.7152 * channel(color.g) + 0.0722 * channel(color.b);
  const blend = (top, bottom) => ({
    r: top.r * top.a + bottom.r * (1 - top.a),
    g: top.g * top.a + bottom.g * (1 - top.a),
    b: top.b * top.a + bottom.b * (1 - top.a),
    a: 1,
  });
  const backgroundOf = (node) => {
    let current = node;
    let result = { r: 255, g: 255, b: 255, a: 1 };
    const stack = [];
    while (current) {
      const parsed = parse(getComputedStyle(current).backgroundColor);
      if (parsed && parsed.a > 0) stack.push(parsed);
      if (parsed && parsed.a === 1) break;
      current = current.parentElement;
    }
    for (let index = stack.length - 1; index >= 0; index -= 1) result = blend(stack[index], result);
    return result;
  };
  const ratio = (node) => {
    const own = parse(getComputedStyle(node).color);
    if (!own) return null;
    const bg = backgroundOf(node);
    const fg = own.a === 1 ? own : blend(own, bg);
    const l1 = luminance(fg);
    const l2 = luminance(bg);
    const light = Math.max(l1, l2);
    const dark = Math.min(l1, l2);
    return Math.round(((light + 0.05) / (dark + 0.05)) * 100) / 100;
  };
  const selectors = [
    '.story-summary',
    '.story-consequence',
    '.story-source',
    '.story-source-access',
    '.source-domain',
    '.section-note',
    '.direction-count',
    '.viz-note',
    '.viz-legend-label',
    '.viz-bar-label',
    '.story-meta dt',
    '.topic-filter-button',
    '.topic-filter-count',
    '.topic-filter-status',
    '.topic-filter-empty',
    '.archive-count',
    '.archive-neighbor',
    '.archive-lead',
  ];
  const result = {};
  for (const selector of selectors) {
    const node = document.querySelector(selector);
    if (!node) continue;
    result[selector] = ratio(node);
  }
  return result;
})()`;

async function contrastCheck(tab, label) {
  const ratios = await evaluate(tab, CONTRAST_SCRIPT);
  for (const [selector, ratio] of Object.entries(ratios || {})) {
    check(`контраст ${label}: ${selector} ≥ 4.5`, typeof ratio === "number" && ratio >= 4.5, `отношение ${ratio}`);
  }
  return ratios;
}

async function main() {
  const { tab, targetId } = await openTab();
  await tab.send("Emulation.setDeviceMetricsOverride", {
    width: 1440,
    height: 1000,
    deviceScaleFactor: 1,
    mobile: false,
  });
  await tab.send("Page.addScriptToEvaluateOnNewDocument", {
    source: "window.__uiErrors = []; window.addEventListener('error', function (event) { window.__uiErrors.push(String(event.message)); });",
  });

  // --- Главная: тема по умолчанию, переключатель и сохранение выбора ---
  await navigate(tab, HOME);
  equal("тёмная тема по умолчанию", await evaluate(tab, "document.documentElement.dataset.theme"), "dark");
  equal("метка переключателя", await evaluate(tab, "document.querySelector('[data-theme-toggle]').getAttribute('aria-pressed')"), "false");

  await evaluate(tab, "document.querySelector('[data-theme-toggle]').click()");
  equal("переключение на светлую тему", await evaluate(tab, "document.documentElement.dataset.theme"), "light");
  equal("выбор сохранён", await evaluate(tab, "window.localStorage.getItem('newsdigest-theme')"), "light");
  equal("метка переключателя после клика", await evaluate(tab, "document.querySelector('[data-theme-toggle]').getAttribute('aria-pressed')"), "true");

  await navigate(tab, HOME);
  equal("выбор переживает перезагрузку", await evaluate(tab, "document.documentElement.dataset.theme"), "light");

  await contrastCheck(tab, "главная, светлая тема");

  await evaluate(tab, "document.querySelector('[data-theme-toggle]').click()");
  equal("возврат к тёмной теме", await evaluate(tab, "document.documentElement.dataset.theme"), "dark");
  equal("тёмный выбор сохранён", await evaluate(tab, "window.localStorage.getItem('newsdigest-theme')"), "dark");

  // --- Главная: состав композиции ---
  equal("ведущее событие на главной", await evaluate(tab, "document.querySelectorAll('.story--lead').length"), 1);
  equal("картины дня на главной", await evaluate(tab, "document.querySelectorAll('.day-picture').length"), 1);
  equal("направления на главной", await evaluate(tab, "document.querySelectorAll('.directions .direction').length"), 8);
  check("архив выпусков не пуст", (await evaluate(tab, "document.querySelectorAll('.archive-item').length")) >= 4);
  equal("предпросмотров на главной", await evaluate(tab, "Array.from(document.querySelectorAll('.archive .badge')).filter(function (node) { return node.textContent.includes('предпросмотр'); }).length"), 0);
  equal("ошибок JavaScript на главной", await evaluate(tab, "window.__uiErrors.length"), 0);

  // --- Главная: сетка 2×2, компактный краткий уровень, источники ---
  const layout = await evaluate(tab, LAYOUT_SCRIPT);
  equal("главных карточек в сетке", layout.briefCards, 4);
  equal("ведущая карточка в компактном режиме", layout.compactLead, 1);
  equal("колонок сетки на десктопе", layout.columns, 2);
  equal("раскрываемых уровней в кратких карточках", layout.detailsInBrief, 0);
  check(
    "ключевые цифры краткой карточки ограничены двумя и счётчиком",
    layout.figuresInBrief.every((count) => count <= 3),
    JSON.stringify(layout.figuresInBrief),
  );
  equal("изображений в кратких карточках", layout.mediaInBrief, 0);
  equal("тематическая иллюстрация на главной", layout.illustrations, 1);
  check(
    "тематическая иллюстрация не доминирует над карточкой",
    layout.illustrationWidth > 0 && layout.illustrationWidth <= 300 && layout.illustrationWidth <= layout.leadWidth * 0.6,
    `ширина ${layout.illustrationWidth} из ${layout.leadWidth}`,
  );
  check(
    "подпись иллюстрации не выдаёт её за фотографию",
    layout.illustrationCaption.toLowerCase().includes("не фотография события"),
    layout.illustrationCaption,
  );
  check(
    "alt иллюстрации называет её тематической",
    layout.illustrationAlt.includes("Тематическая иллюстрация"),
    layout.illustrationAlt,
  );
  check("число дополнительных источников видно в карточке", layout.sourceMore.length >= 1, JSON.stringify(layout.sourceMore));
  check(
    "подпись дополнительных источников склоняется",
    (layout.sourceMore[0] || "").startsWith("ещё "),
    layout.sourceMore[0],
  );
  check("ссылки направлений ведут к тематическому разделу", layout.directionLinks > 0 && layout.directionHrefs.every((href) => href && href.includes("#topic-")), JSON.stringify(layout.directionHrefs));

  await contrastCheck(tab, "главная, тёмная тема");

  // --- Главная на смартфоне: одна колонка, без горизонтального скролла ---
  await tab.send("Emulation.setDeviceMetricsOverride", {
    width: 390,
    height: 844,
    deviceScaleFactor: 1,
    mobile: true,
  });
  await navigate(tab, HOME);
  const mobile = await evaluate(tab, LAYOUT_SCRIPT);
  equal("колонок сетки на смартфоне", mobile.columns, 1);
  check("нет горизонтального переполнения на смартфоне", mobile.overflow <= 1, `переполнение ${mobile.overflow}`);
  check("мобильная иллюстрация ещё меньше", mobile.illustrationWidth > 0 && mobile.illustrationWidth <= 240, `ширина ${mobile.illustrationWidth}`);
  equal("ошибок JavaScript на смартфоне", await evaluate(tab, "window.__uiErrors.length"), 0);

  await tab.send("Emulation.setDeviceMetricsOverride", {
    width: 1440,
    height: 1000,
    deviceScaleFactor: 1,
    mobile: false,
  });

  // --- Выпуск: карточки, фильтр, уровни чтения ---
  await navigate(tab, ISSUE);
  equal("карточек в выпуске", await evaluate(tab, "document.querySelectorAll('.story').length"), 23);
  equal("раскрываемых уровней", await evaluate(tab, "document.querySelectorAll('details.story-more').length"), 23);
  equal("стабильный якорь ведущего материала", await evaluate(tab, "Boolean(document.getElementById('ev-d8d0993a59e9'))"), true);
  equal("дополнительных источников в первой карточке", await evaluate(tab, "document.querySelectorAll('#ev-d8d0993a59e9 details.story-sources').length"), 1);

  let filter = await evaluate(tab, FILTER_SCRIPT);
  equal("кнопок фильтра с «все»", filter.active, "all");
  equal("всего кнопок фильтра", Object.keys(filter.counts).length, 9);
  equal("карточек при выборе «все»", filter.visible, 23);
  equal("счётчик «все материалы»", filter.counts.all, 23);
  equal("счётчик технологий включает дополнительные метки", filter.counts.tech, 12);
  equal("кнопки фильтра включены скриптом", filter.disabled, 0);
  equal("старый индекс направлений убран", filter.hasTopicIndex, 0);
  check("дополнительные тематические метки видны", filter.extraChips > 0, String(filter.extraChips));
  equal("блок статистики раскрывается по клику", filter.details.exists && !filter.details.open, true);
  check("статистика стоит после дополнительных материалов", filter.visualsAfterAdditional);
  equal("ошибок JavaScript в выпуске", await evaluate(tab, "window.__uiErrors.length"), 0);

  await evaluate(tab, "document.querySelector('#topic-tech').click()");
  await wait(250);
  filter = await evaluate(tab, FILTER_SCRIPT);
  equal("фильтр технологий активирован", filter.active, "tech");
  equal("видимых материалов технологий", filter.visible, filter.counts.tech);
  equal("якорь фильтра в адресе", filter.hash, "#topic-tech");
  check("в выдаче только материалы с меткой технологии", filter.visibleTopics.every((topics) => topics.split(/\s+/).includes("tech")), JSON.stringify(filter.visibleTopics));
  check("карточки в выдаче не повторяются", new Set(filter.visibleIds).size === filter.visibleIds.length);
  check("статус называет число материалов", filter.status.includes(`из ${filter.total}`), filter.status);
  equal("пустое сообщение скрыто", filter.emptyHidden, true);

  await evaluate(tab, "document.querySelector('#topic-all').click()");
  await wait(250);
  filter = await evaluate(tab, FILTER_SCRIPT);
  equal("возврат ко всем материалам", filter.visible, 23);
  equal("адрес очищен от фильтра", filter.hash, "");
  equal("ошибок JavaScript после фильтра", await evaluate(tab, "window.__uiErrors.length"), 0);

  // --- Якорные переходы: тематический раздел и конкретный материал ---
  await navigateHash(tab, `${ISSUE}#topic-auto`);
  filter = await evaluate(tab, FILTER_SCRIPT);
  equal("переход по якорю направления включает фильтр", filter.active, "auto");
  equal("видны материалы выбранного направления", filter.visible, filter.counts.auto);

  await navigateHash(tab, `${ISSUE}#ev-d8d0993a59e9`);
  filter = await evaluate(tab, FILTER_SCRIPT);
  equal("переход к материалу не включает фильтр", filter.active, "all");
  equal("материал по event_id виден", await evaluate(tab, "Boolean(document.getElementById('ev-d8d0993a59e9')) && !document.getElementById('ev-d8d0993a59e9').hidden"), true);
  equal("якорь материала сохраняется", filter.hash, "#ev-d8d0993a59e9");

  // --- Переход с главной страницы в тематический раздел выпуска ---
  await navigate(tab, HOME);
  const directionHref = await evaluate(tab, "document.querySelector('.directions a[href*=\"#topic-tech\"]').getAttribute('href')");
  check("на главной есть ссылка на технологии", typeof directionHref === "string" && directionHref.includes("#topic-tech"), directionHref);
  await navigate(tab, new URL(directionHref, HOME).href);
  filter = await evaluate(tab, FILTER_SCRIPT);
  equal("ссылка с главной включает фильтр направления", filter.active, "tech");
  equal("ссылка с главной показывает технологии", filter.visible, filter.counts.tech);

  await navigate(tab, HOME);
  const moreHref = await evaluate(tab, "document.querySelector('a.more-link[href*=\"#additional\"]').getAttribute('href')");
  check("на главной есть ссылка на дополнительные материалы", typeof moreHref === "string" && moreHref.includes("#additional"), moreHref);
  await navigate(tab, new URL(moreHref, HOME).href);
  filter = await evaluate(tab, FILTER_SCRIPT);
  equal("ссылка «все дополнительные» не включает фильтр", filter.active, "all");
  equal("ссылка «все дополнительные» показывает весь выпуск", filter.visible, 23);
  equal("якорь дополнительных материалов сохраняется", filter.hash, "#additional");

  // --- Выпуск: показатели, графики, источники ---
  await evaluate(tab, "document.querySelector('details.issue-visuals').open = true");
  await wait(150);
  const visuals = await evaluate(tab, VISUALS_SCRIPT);
  equal("крупных показателей в выпуске", visuals.indicators, 3);
  check("графики выпуска на месте", visuals.share >= 1 && visuals.series >= 1, JSON.stringify({ share: visuals.share, series: visuals.series }));
  equal("сегментов структуры", visuals.segments, 5);
  check("доли описывают основное направление", visuals.shareTitle.toLowerCase().includes("основному"), visuals.shareTitle);
  check("у ряда есть точки и подписи значений", visuals.dots === visuals.seriesValues && visuals.dots >= 3, JSON.stringify({ dots: visuals.dots, values: visuals.seriesValues }));
  check("координаты ряда без NaN", !visuals.nan, visuals.nan ? "в разметке выпуска найдено NaN/undefined" : "");
  check("координаты полилинии числовые", visuals.polylines.every((points) => /^[-\d., ]+$/.test(points || "")), JSON.stringify(visuals.polylines));
  check("основание графика подписано", visuals.basis.some((name) => name.includes("viz-basis--fact")), JSON.stringify(visuals.basis));
  check("профиль значимости помечен как оценка",
    (await evaluate(tab, "document.querySelectorAll('.viz-basis--estimate').length")) >= 1);
  check("аря-подпись временного ряда описывает данные", (visuals.svgLabel || "").length > 10, visuals.svgLabel);

  check(
    "название издания показывается вместо домена, когда оно известно",
    (await evaluate(tab, "document.querySelector('#ev-5440dd370244 .story-source > a').textContent.trim()")) === "iXBT — новости",
    await evaluate(tab, "document.querySelector('#ev-5440dd370244 .story-source > a').textContent.trim()"),
  );
  check(
    "домен показан рядом с названием издания",
    (await evaluate(tab, "document.querySelector('#ev-5440dd370244 .story-source .source-domain').textContent.trim()")) === "ixbt.com",
  );
  check(
    "основной источник остаётся ссылкой",
    (await evaluate(tab, "document.querySelector('#ev-5440dd370244 .story-source > a').getAttribute('href')")).startsWith("http"),
  );
  check(
    "служебные оценки C/R/S остаются в раскрываемой части",
    (await evaluate(tab, "document.querySelector('#ev-d8d0993a59e9 .story-meta').closest('details') !== null")),
  );

  await evaluate(tab, "document.querySelector('#ev-cfee4a3ebc17 details.story-more').open = true");
  const cardBars = await evaluate(tab, "document.querySelectorAll('#ev-cfee4a3ebc17 .viz-bar').length");
  equal("строк профиля значимости в карточке", cardBars, 5);
  check(
    "основание оценки видно в карточке",
    (await evaluate(tab, "document.querySelector('#ev-cfee4a3ebc17 .viz-basis').textContent.trim()")) === "оценка",
  );
  check(
    "технические префиксы оценок не дублируются",
    !(await evaluate(tab, "document.querySelector('#ev-cfee4a3ebc17 .story-meta').textContent")).includes("C-2: "),
    "в основании C-2 остался префикс",
  );

  await contrastCheck(tab, "выпуск, тёмная тема");
  await evaluate(tab, "document.querySelector('[data-theme-toggle]').click()");
  await contrastCheck(tab, "выпуск, светлая тема");
  await evaluate(tab, "document.querySelector('[data-theme-toggle]').click()");

  // --- Направление без материалов: честное сообщение, а не «сбой мониторинга» ---
  await navigate(tab, COMPONENTS);
  filter = await evaluate(tab, FILTER_SCRIPT);
  equal("материалов на демонстрационной странице", filter.total, 1);
  equal("счётчик непредставленного направления", filter.counts.auto, 0);
  await evaluate(tab, "document.querySelector('#topic-auto').click()");
  await wait(250);
  filter = await evaluate(tab, FILTER_SCRIPT);
  equal("направление без материалов показывает ноль", filter.visible, 0);
  equal("пустое сообщение показано", filter.emptyHidden, false);
  check("сообщение прямо говорит об отсутствии материалов", filter.emptyText.includes("нет материалов"), filter.emptyText);
  check("сообщение не имитирует недостаточность мониторинга", !/мониторинг/i.test(filter.emptyText), filter.emptyText);
  equal("пустой основной блок скрыт", await evaluate(tab, "document.querySelector('#main-block').hidden"), true);
  equal("ошибок JavaScript на странице компонентов", await evaluate(tab, "window.__uiErrors.length"), 0);

  // --- Демонстрация компонентов: все пять типов ---
  await navigate(tab, COMPONENTS);
  await evaluate(tab, "document.querySelector('details.issue-visuals').open = true");
  const components = await evaluate(tab, VISUALS_SCRIPT);
  equal("показателей на странице компонентов", components.indicators, 3);
  check("структура, ряд и этапы отрисованы", components.share >= 1 && components.series >= 1 && components.steps >= 1,
    JSON.stringify({ share: components.share, series: components.series, steps: components.steps }));
  check("состояния этапов подписаны",
    components.stepsStates.some((name) => name.includes("viz-step--done")) && components.stepsStates.some((name) => name.includes("viz-step--current")),
    JSON.stringify(components.stepsStates.slice(0, 4)));
  equal("ошибок JavaScript на странице компонентов", await evaluate(tab, "window.__uiErrors.length"), 0);

  await evaluate(tab, "document.querySelectorAll('details.story-more').forEach(function (node) { node.open = true; });");
  check("этапы проекта видны в карточке", (await evaluate(tab, "document.querySelectorAll('.story-visuals .viz--steps').length")) >= 1);
  check("прогноз помечен отдельно от факта", (await evaluate(tab, "document.querySelectorAll('.viz-basis--forecast').length")) >= 1);
  check("целевой показатель помечен отдельно", (await evaluate(tab, "document.querySelectorAll('.viz-basis--target').length")) >= 1);

  // --- Архив: обратная хронология, статус, соседи, выбор даты ---
  await navigate(tab, ARCHIVE);
  const archive = await evaluate(tab, ARCHIVE_SCRIPT);
  equal("выпусков в архиве", archive.items, 4);
  check("архив в обратной хронологии", archive.dates.join(",") === "2026-12-06,2026-12-05,2026-12-04,2026-12-03", archive.dates.join(","));
  equal("предпросмотров в архиве", archive.previews, 0);
  equal("статусов в архиве", archive.statuses.filter((status) => status.trim().length > 0).length, 4);
  equal("выбор даты присутствует", archive.select, true);
  equal("опций выбора даты", archive.options, 5);
  check("ссылки на предыдущий и следующий выпуски", archive.neighbors >= 6, String(archive.neighbors));
  check("края архива подписаны", archive.emptyNeighbors >= 2, String(archive.emptyNeighbors));
  equal("в старом архиве нет выдуманного числа материалов", archive.counts.length, 0);
  equal("в архиве нет фильтра выпуска", archive.filters, 0);
  equal("ошибок JavaScript в архиве", await evaluate(tab, "window.__uiErrors.length"), 0);

  await contrastCheck(tab, "архив, тёмная тема");
  await evaluate(tab, "document.querySelector('[data-theme-toggle]').click()");
  await contrastCheck(tab, "архив, светлая тема");
  await evaluate(tab, "document.querySelector('[data-theme-toggle]').click()");

  await navigateBy(tab, `(() => {
    const select = document.querySelector('[data-archive-select]');
    select.value = select.options[1].value;
    select.dispatchEvent(new Event('change'));
  })()`);
  check("выбор даты открывает выпуск", (await evaluate(tab, "window.location.pathname")).endsWith("/archive/2026-12-06/digest.html"), await evaluate(tab, "window.location.pathname"));

  await tab.send("Emulation.setDeviceMetricsOverride", {
    width: 390,
    height: 844,
    deviceScaleFactor: 1,
    mobile: true,
  });
  await navigate(tab, ARCHIVE);
  const archiveMobile = await evaluate(tab, ARCHIVE_SCRIPT);
  equal("архив на смартфоне не теряет выпуски", archiveMobile.items, 4);
  check("архив на смартфоне без горизонтального скролла", archiveMobile.overflow <= 1, `переполнение ${archiveMobile.overflow}`);
  await navigate(tab, ISSUE);
  const filterMobile = await evaluate(tab, "document.documentElement.scrollWidth - window.innerWidth");
  check("фильтр на смартфоне без горизонтального скролла", filterMobile <= 1, `переполнение ${filterMobile}`);
  equal("ошибок JavaScript на смартфоне в выпуске", await evaluate(tab, "window.__uiErrors.length"), 0);

  await tab.send("Emulation.setDeviceMetricsOverride", {
    width: 1440,
    height: 1000,
    deviceScaleFactor: 1,
    mobile: false,
  });

  // --- Старый архивный выпуск: полный текст без карточек и графиков ---
  await navigate(tab, LEGACY);
  equal("старый выпуск отрисован текстом", await evaluate(tab, "document.querySelectorAll('.story').length"), 0);
  equal("в старом выпуске нет графиков", await evaluate(tab, "document.querySelectorAll('.viz').length"), 0);
  equal("в старом выпуске нет фильтра", await evaluate(tab, "document.querySelectorAll('[data-topic-filter]').length"), 0);
  check("старый выпуск сохраняет содержимое",
    (await evaluate(tab, "document.querySelector('.digest').textContent")).includes("Факт."));
  equal("статус старого выпуска", await evaluate(tab, "document.querySelector('.digest .pill').textContent.trim()"), "статус не указан");
  equal("ошибок JavaScript в старом выпуске", await evaluate(tab, "window.__uiErrors.length"), 0);

  // --- Production-вид: архив не содержит предпросмотров ---
  await navigate(tab, PROD_HOME);
  equal("production: архив без предпросмотров", await evaluate(tab, "Array.from(document.querySelectorAll('.archive .badge')).filter(function (node) { return node.textContent.includes('предпросмотр'); }).length"), 0);
  check("production: главная показывает старый выпуск", (await evaluate(tab, "document.querySelectorAll('.legacy-note').length")) >= 1);
  await navigate(tab, PROD_ARCHIVE);
  const prodArchive = await evaluate(tab, ARCHIVE_SCRIPT);
  equal("production: архив содержит четыре выпуска", prodArchive.items, 4);
  equal("production: предпросмотров в архиве нет", prodArchive.previews, 0);

  tab.close();
  await closeTab(targetId);

  for (const item of checks) {
    console.log(`${item.condition ? "ok  " : "FAIL"}  ${item.name}`);
  }
  console.log(`\nПроверок: ${checks.length}, провалов: ${failures.length}`);
  if (failures.length) {
    for (const failure of failures) console.error(`  - ${failure}`);
    process.exitCode = 1;
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
