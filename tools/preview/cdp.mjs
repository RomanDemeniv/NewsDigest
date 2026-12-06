/**
 * Минимальный клиент DevTools Protocol для локальных проверок.
 *
 * Используется только инструментами каталога tools/preview: скриншоты и
 * проверки темы. Chromium запускается отдельно с
 * `--remote-debugging-port=9222`.
 */

const CDP = "http://127.0.0.1:9222";

/** Подключиться к WebSocket-цели DevTools. */
export async function connect(url) {
  const socket = new WebSocket(url);
  const pending = new Map();
  let nextId = 1;

  await new Promise((resolve, reject) => {
    socket.addEventListener("open", resolve, { once: true });
    socket.addEventListener("error", reject, { once: true });
  });

  socket.addEventListener("message", (event) => {
    const data = JSON.parse(event.data);
    if (data.id && pending.has(data.id)) {
      const { resolve, reject } = pending.get(data.id);
      pending.delete(data.id);
      if (data.error) reject(new Error(`${data.error.message} (${data.error.code})`));
      else resolve(data.result);
      return;
    }
    const listeners = pending.get(`event:${data.method}`);
    if (listeners) listeners.forEach((listener) => listener(data.params));
  });

  function send(method, params = {}) {
    const id = nextId++;
    socket.send(JSON.stringify({ id, method, params }));
    return new Promise((resolve, reject) => pending.set(id, { resolve, reject }));
  }

  function once(method, timeoutMs = 15000) {
    return new Promise((resolve, reject) => {
      const key = `event:${method}`;
      const listener = (params) => {
        clearTimeout(timer);
        pending.get(key)?.delete(listener);
        resolve(params);
      };
      const timer = setTimeout(() => {
        pending.get(key)?.delete(listener);
        reject(new Error(`таймаут ожидания ${method}`));
      }, timeoutMs);
      if (!pending.has(key)) pending.set(key, new Set());
      pending.get(key).add(listener);
    });
  }

  return { send, once, close: () => socket.close() };
}

/** Открыть новую вкладку и подключиться к её сессии. */
export async function openTab() {
  const response = await fetch(`${CDP}/json/new?about:blank`, { method: "PUT" });
  const target = await response.json();
  const tab = await connect(target.webSocketDebuggerUrl);
  await tab.send("Page.enable");
  await tab.send("Runtime.enable");
  // Локальные проверки не должны читать устаревший CSS/JS из кеша Chrome.
  await tab.send("Network.enable");
  await tab.send("Network.setCacheDisabled", { cacheDisabled: true });
  return { tab, targetId: target.id };
}

/** Закрыть вкладку. */
export async function closeTab(targetId) {
  await fetch(`${CDP}/json/close/${targetId}`);
}

/** Дождаться загрузки документа после навигации. */
export async function navigate(tab, url, settleMs = 400) {
  await tab.send("Page.navigate", { url });
  await tab.once("Page.loadEventFired");
  await new Promise((resolve) => setTimeout(resolve, settleMs));
}

/** Выполнить выражение и вернуть значение. */
export async function evaluate(tab, expression) {
  const result = await tab.send("Runtime.evaluate", {
    expression,
    returnByValue: true,
    awaitPromise: true,
  });
  return result.result?.value;
}
