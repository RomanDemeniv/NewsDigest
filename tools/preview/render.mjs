/**
 * Локальная сборка сайта NewsDigest.
 *
 * В окружении разработки нет Ruby и Jekyll, поэтому шаблоны собираются
 * совместимым с Jekyll рендерером Liquid: front matter, включаемые файлы,
 * цепочка layout'ов, Markdown и фильтры `relative_url` / `date`.
 *
 * Это инструмент проверки интерфейса, а не замена GitHub Pages: публикация
 * по-прежнему идёт через Jekyll. Рендерер не обращается к сети.
 *
 * Использование:
 *   node tools/preview/render.mjs --out _site
 *   node tools/preview/render.mjs --out _site-preview --include-preview
 */

import { promises as fs } from "node:fs";
import path from "node:path";
import process from "node:process";
import { Liquid } from "liquidjs";
import yaml from "js-yaml";
import { marked } from "marked";

const FRONT_MATTER = /^---\r?\n([\s\S]*?)\r?\n---\r?\n?/;

const SKIP_DIRS = new Set([
  ".git",
  ".venv",
  ".tmp",
  ".tmp2",
  ".tmp-tests",
  ".testsupport",
  ".state",
  ".experiments",
  ".acl-recovery",
  "node_modules",
  "_site",
  "_site-preview",
  "tools",
  "src",
  "tests",
  "config",
  "data",
  "newdir",
  "docs",
  "_layouts",
  "_includes",
  "_data",
  "_sass",
  "_plugins",
]);

const PAGE_EXTENSIONS = new Set([".md", ".markdown", ".html", ".htm"]);

/** Прочитать YAML из аргументов командной строки. */
function parseArgs(argv) {
  const args = { out: "_site", root: ".", preview: false, baseurl: "", exclude: [] };
  for (let index = 0; index < argv.length; index += 1) {
    const item = argv[index];
    if (item === "--out") args.out = argv[++index];
    else if (item === "--root") args.root = argv[++index];
    else if (item === "--include-preview") args.preview = true;
    else if (item === "--exclude") args.exclude.push(argv[++index] ?? "");
    else if (item === "--baseurl") args.baseurl = argv[++index] ?? "";
    else throw new Error(`неизвестный аргумент: ${item}`);
  }
  return args;
}

/** Рекурсивно собрать файлы каталога, пропуская служебные каталоги. */
async function walk(root, rel = "", out = []) {
  let entries;
  try {
    entries = await fs.readdir(path.join(root, rel), { withFileTypes: true });
  } catch {
    // Нечитаемый каталог не должен останавливать локальную сборку.
    return out;
  }
  for (const entry of entries) {
    const child = rel ? path.join(rel, entry.name) : entry.name;
    if (entry.isDirectory()) {
      if (SKIP_DIRS.has(entry.name)) continue;
      await walk(root, child, out);
    } else if (entry.isFile()) {
      out.push(child.split(path.sep).join("/"));
    }
  }
  return out;
}

/** Стабильный ISO-снимок даты для сравнения и сортировки. */
function toDate(value) {
  if (value instanceof Date) return value;
  if (typeof value !== "string") return null;
  const text = value.trim();
  if (!text) return null;
  if (/^\d{4}-\d{2}-\d{2}$/.test(text)) return new Date(`${text}T00:00:00Z`);
  const parsed = new Date(text.replace(" ", "T"));
  return Number.isNaN(parsed.getTime()) ? null : parsed;
}

const MONTHS = [
  "января", "февраля", "марта", "апреля", "мая", "июня",
  "июля", "августа", "сентября", "октября", "ноября", "декабря",
];

/** Форматирование даты как в Jekyll: подмножество strftime. */
function formatDate(value, format) {
  const date = toDate(value);
  if (!date) return "";
  const pad = (number) => String(number).padStart(2, "0");
  const map = {
    "%Y": String(date.getUTCFullYear()),
    "%y": pad(date.getUTCFullYear() % 100),
    "%m": pad(date.getUTCMonth() + 1),
    "%d": pad(date.getUTCDate()),
    "%e": String(date.getUTCDate()),
    "%H": pad(date.getUTCHours()),
    "%M": pad(date.getUTCMinutes()),
    "%S": pad(date.getUTCSeconds()),
    "%B": MONTHS[date.getUTCMonth()],
    "%b": MONTHS[date.getUTCMonth()].slice(0, 3),
    "%s": String(Math.floor(date.getTime() / 1000)),
    "%%": "%",
  };
  return String(format).replace(/%.|%%/g, (token) => map[token] ?? token);
}

/** URL страницы по умолчанию: index → каталог, иначе .html. */
function pageUrl(rel) {
  const normalized = rel.split(path.sep).join("/");
  if (/(^|\/)index\.(html|md|markdown)$/.test(normalized)) {
    return `/${normalized.replace(/index\.(html|md|markdown)$/, "")}`;
  }
  return `/${normalized.replace(/\.(md|markdown|html|htm)$/, ".html")}`;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const root = path.resolve(args.root);
  const out = path.resolve(args.out);

  const config = yaml.load(
    await fs.readFile(path.join(root, "_config.yml"), "utf8"),
  );
  const baseurl = args.baseurl ?? "";

  const liquid = new Liquid({
    root: [path.join(root, "_includes")],
    extname: ".html",
    jekyllInclude: true,
    cache: false,
    strictFilters: false,
    strictVariables: false,
  });

  liquid.registerFilter("relative_url", (value) => {
    const text = String(value ?? "");
    if (!text) return baseurl || "/";
    const withSlash = text.startsWith("/") ? text : `/${text}`;
    return `${baseurl}${withSlash}` || "/";
  });
  liquid.registerFilter("absolute_url", (value) => {
    const text = String(value ?? "");
    const withSlash = text.startsWith("/") ? text : `/${text}`;
    return `${config.url || ""}${baseurl}${withSlash}`;
  });
  liquid.registerFilter("date", (value, format) =>
    formatDate(value, format ?? "%Y-%m-%d"),
  );
  liquid.registerFilter("jsonify", (value) => JSON.stringify(value));

  const files = await walk(root);
  const pages = [];

  for (const rel of files) {
    const extension = path.extname(rel).toLowerCase();
    if (!PAGE_EXTENSIONS.has(extension)) continue;
    if (rel.startsWith("preview-src/") && !args.preview) continue;
    if (args.exclude.some((prefix) => prefix && rel.startsWith(prefix))) continue;

    const raw = await fs.readFile(path.join(root, rel), "utf8");
    const match = FRONT_MATTER.exec(raw);
    if (!match) continue;

    const data = yaml.load(match[1]) ?? {};
    const page = {
      ...data,
      path: rel,
      name: path.basename(rel),
      url: pageUrl(rel),
    };
    page.date = data.date ?? page.date ?? null;
    if (page.date === null) {
      const dirDate = /(\d{4}-\d{2}-\d{2})/.exec(rel);
      if (dirDate) page.date = dirDate[1];
    }
    pages.push({ page, body: raw.slice(match[0].length), extension });
  }

  // site.pages доступен шаблонам так же, как в Jekyll: массив с данными.
  const sitePages = pages.map(({ page }) => page);
  const site = {
    ...config,
    baseurl,
    pages: sitePages,
    time: new Date(),
  };

  const layouts = new Map();
  async function loadLayout(name) {
    if (layouts.has(name)) return layouts.get(name);
    const file = path.join(root, "_layouts", `${name}.html`);
    const raw = await fs.readFile(file, "utf8");
    const match = FRONT_MATTER.exec(raw);
    const data = match ? yaml.load(match[1]) ?? {} : {};
    const layout = {
      data,
      body: match ? raw.slice(match[0].length) : raw,
    };
    layouts.set(name, layout);
    return layout;
  }

  async function renderWithLayouts(name, page, content) {
    if (!name) return content;
    const layout = await loadLayout(name);
    const rendered = await liquid.parseAndRender(layout.body, {
      site,
      page,
      content,
    });
    const parent = layout.data.layout;
    if (parent) return renderWithLayouts(parent, page, rendered);
    return rendered;
  }

  const written = [];
  for (const { page, body, extension } of pages) {
    const scope = { site, page };
    const liquidBody = await liquid.parseAndRender(body, scope);
    const html = extension === ".md" || extension === ".markdown"
      ? marked.parse(liquidBody, { async: false })
      : liquidBody;
    const finalHtml = await renderWithLayouts(page.layout, page, html);

    const target = path.join(out, page.url.replace(/^\//, ""), page.url.endsWith("/") ? "index.html" : "");
    await fs.mkdir(path.dirname(target), { recursive: true });
    await fs.writeFile(target, finalHtml, "utf8");
    written.push(page.url);
  }

  // Статика: стили, скрипты и изображения переносятся как есть.
  async function copyTree(rel, targetRel = rel) {
    const absolute = path.join(root, rel);
    let entries;
    try {
      entries = await fs.readdir(absolute, { withFileTypes: true });
    } catch {
      return;
    }
    for (const entry of entries) {
      const sourceRel = path.join(rel, entry.name);
      const targetPath = path.join(out, targetRel, entry.name);
      if (entry.isDirectory()) {
        await copyTree(sourceRel, path.join(targetRel, entry.name));
      } else if (entry.isFile()) {
        await fs.mkdir(path.dirname(targetPath), { recursive: true });
        await fs.copyFile(path.join(root, sourceRel), targetPath);
      }
    }
  }
  await copyTree("assets");

  // 404 для локального сервера, чтобы не отдавать список каталога.
  await fs.writeFile(
    path.join(out, "404.html"),
    "<!doctype html><meta charset=\"utf-8\"><title>Страница не найдена</title><p>404</p>\n",
    "utf8",
  );

  await fs.writeFile(
    path.join(out, ".preview-manifest.json"),
    JSON.stringify({ baseurl, pages: written.sort() }, null, 2),
    "utf8",
  );

  console.log(`страниц: ${written.length}, каталог: ${path.relative(process.cwd(), out) || "."}`);
  for (const url of written.sort()) console.log(`  ${url}`);
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
