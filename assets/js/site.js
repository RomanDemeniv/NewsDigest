/* NewsDigest — переключатель темы.
   Выбор хранится между посещениями. Тёмная тема — по умолчанию; атрибут
   data-theme выставляет встроенный скрипт в <head>, поэтому вспышки светлой
   темы при загрузке нет. Модуль не зависит от библиотек. */
(function () {
  "use strict";

  var STORAGE_KEY = "newsdigest-theme";
  var THEMES = { dark: "#101318", light: "#f6f7f9" };
  var root = document.documentElement;

  function stored() {
    try {
      var value = window.localStorage.getItem(STORAGE_KEY);
      return value === "light" || value === "dark" ? value : null;
    } catch (error) {
      return null;
    }
  }

  function remember(theme) {
    try {
      window.localStorage.setItem(STORAGE_KEY, theme);
    } catch (error) {
      /* Приватный режим: выбор действует до перезагрузки. */
    }
  }

  function current() {
    return root.getAttribute("data-theme") === "light" ? "light" : "dark";
  }

  function metaThemeColor() {
    var meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", THEMES[current()]);
  }

  function sync() {
    var theme = current();
    var next = theme === "light" ? "Тёмная тема" : "Светлая тема";
    var buttons = document.querySelectorAll("[data-theme-toggle]");
    for (var index = 0; index < buttons.length; index += 1) {
      var button = buttons[index];
      button.setAttribute("aria-pressed", theme === "light" ? "true" : "false");
      button.setAttribute("aria-label", "Переключить на " + next.toLowerCase());
      button.setAttribute("title", next);
      var label = button.querySelector("[data-theme-label]");
      if (label) label.textContent = next;
    }
    metaThemeColor();
  }

  function apply(theme) {
    root.setAttribute("data-theme", theme);
    sync();
  }

  function toggle() {
    var next = current() === "light" ? "dark" : "light";
    apply(next);
    remember(next);
  }

  function init() {
    if (!stored()) {
      // Первое посещение: тёмная тема по умолчанию, без записи в хранилище.
      apply("dark");
    } else {
      sync();
    }

    var buttons = document.querySelectorAll("[data-theme-toggle]");
    for (var index = 0; index < buttons.length; index += 1) {
      buttons[index].addEventListener("click", toggle);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();

/* NewsDigest — тематический фильтр выпуска.
   Показывает материалы одного направления, не создавая второй копии
   карточки: материал с дополнительными метками находится по любой из них.
   Ссылки `#topic-<код>` открывают нужный фильтр, ссылки `#<event_id>` —
   конкретный материал. Без JavaScript кнопки остаются выключенными, а все
   материалы показаны. */
(function () {
  "use strict";

  var group = document.querySelector("[data-topic-filter-group]");
  var issue = document.querySelector(".issue");
  if (!group || !issue) return;

  var buttons = Array.prototype.slice.call(
    group.querySelectorAll("[data-topic-filter]"),
  );
  var cards = Array.prototype.slice.call(
    issue.querySelectorAll(".story[data-event-id]"),
  );
  var status = issue.querySelector("[data-topic-status]");
  var empty = issue.querySelector("[data-topic-empty]");
  var sections = [issue.querySelector("#main-block"), issue.querySelector("#additional")].filter(Boolean);
  var total = cards.length;
  var names = {};
  var active = "all";

  for (var index = 0; index < buttons.length; index += 1) {
    var button = buttons[index];
    var direction = button.getAttribute("data-topic-filter");
    var label = button.querySelector(".topic-filter-label");
    names[direction] = label ? label.textContent.trim() : direction;
    button.disabled = false;
  }

  function topicsOf(card) {
    return (card.getAttribute("data-topics") || "").split(/\s+/).filter(Boolean);
  }

  function matches(card, direction) {
    return direction === "all" || topicsOf(card).indexOf(direction) !== -1;
  }

  function syncUrl(direction) {
    var hash = direction === "all" ? "" : "#topic-" + direction;
    try {
      window.history.replaceState(
        null,
        "",
        window.location.pathname + window.location.search + hash,
      );
    } catch (error) {
      /* Историю изменить нельзя: фильтр всё равно работает. */
    }
  }

  function apply(direction, options) {
    var settings = options || {};
    active = direction;
    var visible = 0;

    for (var cardIndex = 0; cardIndex < cards.length; cardIndex += 1) {
      var card = cards[cardIndex];
      var show = matches(card, direction);
      card.hidden = !show;
      if (show) visible += 1;
    }

    for (var sectionIndex = 0; sectionIndex < sections.length; sectionIndex += 1) {
      var section = sections[sectionIndex];
      var shown = section.querySelectorAll(".story[data-event-id]:not([hidden])").length;
      section.hidden = shown === 0;
    }

    for (var buttonIndex = 0; buttonIndex < buttons.length; buttonIndex += 1) {
      var current = buttons[buttonIndex];
      var on = current.getAttribute("data-topic-filter") === direction;
      current.classList.toggle("is-active", on);
      current.setAttribute("aria-pressed", on ? "true" : "false");
    }

    if (status) {
      status.textContent = direction === "all"
        ? "Показаны все материалы: " + total + "."
        : "Направление «" + names[direction] + "»: материалов " + visible + " из " + total + ".";
    }

    if (empty) {
      if (direction !== "all" && visible === 0) {
        empty.hidden = false;
        empty.textContent = "В этом выпуске нет материалов направления «" +
          names[direction] + "». Другие направления доступны в фильтре.";
      } else {
        empty.hidden = true;
      }
    }

    if (settings.updateHash !== false) syncUrl(direction);
    return visible;
  }

  function scrollToHash() {
    var hash = window.location.hash || "";
    if (hash.indexOf("#topic-") === 0) {
      var direction = hash.slice(7);
      if (Object.prototype.hasOwnProperty.call(names, direction)) {
        apply(direction, { updateHash: false });
        var section = document.getElementById("directions") || document.getElementById("topic-" + direction);
        if (section) section.scrollIntoView({ block: "start" });
      }
      return;
    }
    if (hash.indexOf("#ev-") === 0) {
      apply("all", { updateHash: false });
      var card = document.getElementById(hash.slice(1));
      if (card) card.scrollIntoView({ block: "start" });
      return;
    }
    if (hash === "#additional" || hash === "#main-block") {
      apply("all", { updateHash: false });
      var target = document.getElementById(hash.slice(1));
      if (target) target.scrollIntoView({ block: "start" });
    }
  }

  for (var listenerIndex = 0; listenerIndex < buttons.length; listenerIndex += 1) {
    buttons[listenerIndex].addEventListener("click", function () {
      apply(this.getAttribute("data-topic-filter"), { updateHash: true });
    });
  }

  window.addEventListener("hashchange", scrollToHash);
  apply("all", { updateHash: false });
  scrollToHash();
})();

/* NewsDigest — выбор выпуска по дате в архиве.
   Без JavaScript остаётся список выпусков: форма не нужна. */
(function () {
  "use strict";

  var select = document.querySelector("[data-archive-select]");
  if (!select) return;
  select.addEventListener("change", function () {
    if (select.value) window.location.href = select.value;
  });
})();
