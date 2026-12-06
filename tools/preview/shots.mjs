/**
 * Скриншоты локальной сборки NewsDigest через headless Chrome (CDP).
 *
 * В этом окружении нет Ruby/Jekyll, а панель DSH не предоставляет
 * управляемый браузер, поэтому проверка интерфейса снимается напрямую с
 * локально собранного сайта. Скрипт не обращается к сети, кроме адресов
 * 127.0.0.1.
 *
 * Требуется запущенный Chrome с --remote-debugging-port=9222.
 *
 *   node tools/preview/shots.mjs --out screenshots
 */

import { promises as fs } from "node:fs";
import path from "node:path";
import process from "node:process";

import { closeTab, navigate, openTab } from "./cdp.mjs";

function parseArgs(argv) {
  const args = { out: "screenshots", only: null };
  for (let index = 0; index < argv.length; index += 1) {
    const item = argv[index];
    if (item === "--out") args.out = argv[++index];
    else if (item === "--only") args.only = argv[++index];
    else throw new Error(`неизвестный аргумент: ${item}`);
  }
  return args;
}

const SPECS = [
  {
    name: "home-dark-desktop",
    url: "http://127.0.0.1:8077/",
    width: 1440,
    height: 1000,
    theme: "dark",
    fullPage: true,
  },
  {
    name: "home-light-desktop",
    url: "http://127.0.0.1:8077/",
    width: 1440,
    height: 1000,
    theme: "light",
    fullPage: true,
  },
  {
    name: "home-main-grid-dark",
    url: "http://127.0.0.1:8077/",
    width: 1440,
    height: 1000,
    theme: "dark",
    clipTo: ".stories--main",
  },
  {
    name: "home-main-grid-light",
    url: "http://127.0.0.1:8077/",
    width: 1440,
    height: 1000,
    theme: "light",
    clipTo: ".stories--main",
  },
  {
    name: "home-dark-mobile",
    url: "http://127.0.0.1:8077/",
    width: 390,
    height: 844,
    theme: "dark",
    mobile: true,
    fullPage: true,
  },
  {
    name: "home-light-mobile",
    url: "http://127.0.0.1:8077/",
    width: 390,
    height: 844,
    theme: "light",
    mobile: true,
    fullPage: true,
  },
  {
    name: "issue-full-dark-desktop",
    url: "http://127.0.0.1:8077/preview-src/3.4.5-c-full/digest.html",
    width: 1440,
    height: 1200,
    theme: "dark",
  },
  {
    name: "issue-full-light-desktop",
    url: "http://127.0.0.1:8077/preview-src/3.4.5-c-full/digest.html",
    width: 1440,
    height: 1200,
    theme: "light",
  },
  {
    name: "issue-charts-dark",
    url: "http://127.0.0.1:8077/preview-src/3.4.5-c-full/digest.html",
    width: 1440,
    height: 1200,
    theme: "dark",
    prepare: "document.querySelector('details.issue-visuals').open = true;",
    clipTo: ".issue-visuals",
  },
  {
    name: "issue-charts-light",
    url: "http://127.0.0.1:8077/preview-src/3.4.5-c-full/digest.html",
    width: 1440,
    height: 1200,
    theme: "light",
    prepare: "document.querySelector('details.issue-visuals').open = true;",
    clipTo: ".issue-visuals",
  },
  {
    name: "issue-full-details-dark",
    url: "http://127.0.0.1:8077/preview-src/3.4.5-c-full/digest.html",
    width: 1440,
    height: 1400,
    theme: "dark",
    prepare:
      "document.querySelectorAll('details.story-more, details.story-sources').forEach(function (node) { node.open = true; });",
    clipTo: ".story--lead",
  },
  {
    name: "issue-card-factors-dark",
    url: "http://127.0.0.1:8077/preview-src/3.4.5-c-full/digest.html",
    width: 1440,
    height: 1200,
    theme: "dark",
    prepare:
      "document.querySelectorAll('#ev-cfee4a3ebc17 details').forEach(function (node) { node.open = true; });",
    clipTo: "#ev-cfee4a3ebc17",
  },
  {
    name: "issue-card-factors-light",
    url: "http://127.0.0.1:8077/preview-src/3.4.5-c-full/digest.html",
    width: 1440,
    height: 1200,
    theme: "light",
    prepare:
      "document.querySelectorAll('#ev-cfee4a3ebc17 details').forEach(function (node) { node.open = true; });",
    clipTo: "#ev-cfee4a3ebc17",
  },
  {
    name: "issue-source-outlet-dark",
    url: "http://127.0.0.1:8077/preview-src/3.4.5-c-full/digest.html",
    width: 1440,
    height: 1200,
    theme: "dark",
    clipTo: "#ev-5440dd370244 .story-source",
  },
  {
    name: "issue-filter-dark",
    url: "http://127.0.0.1:8077/preview-src/3.4.5-c-full/digest.html",
    width: 1440,
    height: 1200,
    theme: "dark",
    clipTo: ".topic-filter-section",
  },
  {
    name: "issue-filter-light",
    url: "http://127.0.0.1:8077/preview-src/3.4.5-c-full/digest.html",
    width: 1440,
    height: 1200,
    theme: "light",
    clipTo: ".topic-filter-section",
  },
  {
    name: "issue-filter-tech-dark",
    url: "http://127.0.0.1:8077/preview-src/3.4.5-c-full/digest.html",
    width: 1440,
    height: 1200,
    theme: "dark",
    prepare: "document.querySelector('#topic-tech').click();",
    clipTo: "#main-block",
  },
  {
    name: "issue-full-card-additional-dark",
    url: "http://127.0.0.1:8077/preview-src/3.4.5-c-full/digest.html",
    width: 1440,
    height: 1200,
    theme: "dark",
    prepare:
      "document.querySelectorAll('#additional details').forEach(function (node) { node.open = true; });",
    clipTo: "#additional .story",
  },
  {
    name: "issue-full-mobile-dark",
    url: "http://127.0.0.1:8077/preview-src/3.4.5-c-full/digest.html",
    width: 390,
    height: 844,
    theme: "dark",
    mobile: true,
  },
  {
    name: "issue-charts-mobile-dark",
    url: "http://127.0.0.1:8077/preview-src/3.4.5-c-full/digest.html",
    width: 390,
    height: 844,
    theme: "dark",
    mobile: true,
    clipTo: ".issue-visuals",
  },
  {
    name: "components-dark",
    url: "http://127.0.0.1:8079/preview-src/3.4.5-0-components/digest.html",
    width: 1440,
    height: 1200,
    theme: "dark",
    prepare:
      "document.querySelectorAll('details.story-more').forEach(function (node) { node.open = true; }); document.querySelector('details.issue-visuals').open = true;",
    fullPage: true,
  },
  {
    name: "components-light",
    url: "http://127.0.0.1:8079/preview-src/3.4.5-0-components/digest.html",
    width: 1440,
    height: 1200,
    theme: "light",
    prepare:
      "document.querySelectorAll('details.story-more').forEach(function (node) { node.open = true; }); document.querySelector('details.issue-visuals').open = true;",
    fullPage: true,
  },
  {
    name: "issue-reduced-dark",
    url: "http://127.0.0.1:8077/preview-src/3.4.5-b-reduced/digest.html",
    width: 1440,
    height: 1200,
    theme: "dark",
  },
  {
    name: "issue-reduced-limits-dark",
    url: "http://127.0.0.1:8077/preview-src/3.4.5-b-reduced/digest.html",
    width: 1440,
    height: 1200,
    theme: "dark",
    clipTo: ".issue-limits",
  },
  {
    name: "issue-no-lead-dark",
    url: "http://127.0.0.1:8077/preview-src/3.4.5-a-no-lead/digest.html",
    width: 1440,
    height: 1200,
    theme: "dark",
  },
  {
    name: "archive-dark",
    url: "http://127.0.0.1:8077/archive/",
    width: 1440,
    height: 1200,
    theme: "dark",
    fullPage: true,
  },
  {
    name: "archive-light",
    url: "http://127.0.0.1:8077/archive/",
    width: 1440,
    height: 1200,
    theme: "light",
    fullPage: true,
  },
  {
    name: "archive-mobile-dark",
    url: "http://127.0.0.1:8077/archive/",
    width: 390,
    height: 844,
    theme: "dark",
    mobile: true,
    fullPage: true,
  },
  {
    name: "home-legacy-dark",
    url: "http://127.0.0.1:8078/",
    width: 1440,
    height: 1000,
    theme: "dark",
    fullPage: true,
  },
  {
    name: "issue-legacy-dark",
    url: "http://127.0.0.1:8078/archive/2026-12-06/digest.html",
    width: 1440,
    height: 1200,
    theme: "dark",
  },
];

async function shoot(spec, outDir) {
  const { tab, targetId } = await openTab();

  await tab.send("Emulation.setDeviceMetricsOverride", {
    width: spec.width,
    height: spec.height,
    deviceScaleFactor: 1,
    mobile: Boolean(spec.mobile),
  });
  await tab.send("Page.addScriptToEvaluateOnNewDocument", {
    source: `try { window.localStorage.setItem("newsdigest-theme", ${JSON.stringify(spec.theme)}); } catch (error) {}`,
  });

  await navigate(tab, spec.url, 450);

  if (spec.prepare) {
    await tab.send("Runtime.evaluate", { expression: spec.prepare });
    await new Promise((resolve) => setTimeout(resolve, 200));
  }
  if (spec.scrollTo) {
    await tab.send("Runtime.evaluate", {
      expression: `document.querySelector(${JSON.stringify(spec.scrollTo)})?.scrollIntoView({ block: "start" });`,
    });
    await new Promise((resolve) => setTimeout(resolve, 250));
  }

  let clip;
  if (spec.clipTo) {
    const box = await tab.send("Runtime.evaluate", {
      expression: `(() => { const node = document.querySelector(${JSON.stringify(spec.clipTo)}); if (!node) return null; const rect = node.getBoundingClientRect(); return { x: rect.left + window.scrollX, y: rect.top + window.scrollY, width: rect.width, height: rect.height }; })()`,
      returnByValue: true,
    });
    if (box.result?.value) {
      clip = { ...box.result.value, scale: 1 };
    }
  } else if (spec.fullPage) {
    const metrics = await tab.send("Page.getLayoutMetrics");
    const content = metrics.cssContentSize ?? metrics.contentSize;
    clip = { x: 0, y: 0, width: content.width, height: content.height, scale: 1 };
  } else {
    const offset = await tab.send("Runtime.evaluate", {
      expression: "({ x: window.scrollX, y: window.scrollY })",
      returnByValue: true,
    });
    const scroll = offset.result?.value ?? { x: 0, y: 0 };
    clip = { x: scroll.x, y: scroll.y, width: spec.width, height: spec.height, scale: 1 };
  }

  const shot = await tab.send("Page.captureScreenshot", {
    format: "png",
    captureBeyondViewport: Boolean(spec.fullPage || spec.clipTo),
    clip,
  });

  const file = path.join(outDir, `${spec.name}.png`);
  await fs.writeFile(file, Buffer.from(shot.data, "base64"));
  const size = await fs.stat(file);
  console.log(
    `${spec.name}: ${Math.round(size.size / 1024)} КБ (${Math.round(clip.width)}×${Math.round(clip.height)})`,
  );

  tab.close();
  await closeTab(targetId);
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const outDir = path.resolve(args.out);
  await fs.mkdir(outDir, { recursive: true });

  const specs = args.only
    ? SPECS.filter((spec) => spec.name.includes(args.only))
    : SPECS;
  for (const spec of specs) {
    await shoot(spec, outDir);
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
