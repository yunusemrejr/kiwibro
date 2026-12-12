/**
 * Command Palette (Ctrl+K / Cmd+K) and Light/Dark Theme Switcher.
 * Self-initializes on load and exports helpers for direct integration.
 */

import { $, el, icon, clear, announce } from "./ui.js";

const THEME_KEY = "kiwibro-theme";
const LIGHT_META = "#f6f7f9";
const DARK_META = "#1d1916";

const IS_MAC = typeof navigator !== "undefined" && /mac|iphone|ipad|ipod/i.test(navigator.platform || navigator.userAgent || "");

/* -------------------------------------------------------------------------- */
/* Theme Switcher                                                             */
/* -------------------------------------------------------------------------- */

export function getTheme() {
  try {
    return localStorage.getItem(THEME_KEY) === "dark" ? "dark" : "light";
  } catch {
    return document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
  }
}

export function applyTheme(theme, { persist = true, notify = false } = {}) {
  const next = theme === "dark" ? "dark" : "light";
  if (next === "dark") {
    document.documentElement.setAttribute("data-theme", "dark");
  } else {
    document.documentElement.removeAttribute("data-theme");
  }

  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute("content", next === "dark" ? DARK_META : LIGHT_META);

  const btn = $("#theme-toggle");
  if (btn) {
    btn.setAttribute("aria-pressed", String(next === "dark"));
    const label = next === "dark" ? "Switch to light theme" : "Switch to dark theme";
    btn.setAttribute("aria-label", label);
    btn.title = `${label} — Ctrl+K`;
  }

  if (persist) {
    try {
      localStorage.setItem(THEME_KEY, next);
    } catch {
      /* ignore storage restrictions */
    }
  }

  window.dispatchEvent(new CustomEvent("kiwibro:theme", { detail: { theme: next } }));
  if (notify) announce(`Switched to ${next} theme.`);
  return next;
}

export function toggleTheme() {
  return applyTheme(getTheme() === "dark" ? "light" : "dark", { persist: true, notify: true });
}

/* -------------------------------------------------------------------------- */
/* Fuzzy Scoring                                                              */
/* -------------------------------------------------------------------------- */

function fuzzyScore(query, target) {
  const q = String(query || "").trim().toLowerCase();
  const text = String(target || "").toLowerCase();
  if (!q) return 1;
  if (!text) return 0;

  if (text === q) return 120;
  if (text.startsWith(q)) return 95;
  const idx = text.indexOf(q);
  if (idx !== -1) return 75 - Math.min(25, idx);

  // Token + subsequence scoring
  let score = 0;
  let qi = 0;
  let streak = 0;
  for (let ti = 0; ti < text.length && qi < q.length; ti += 1) {
    if (text[ti] === q[qi]) {
      streak += 1;
      const boundary = ti === 0 || /[\s\-_/.:]/.test(text[ti - 1]);
      score += 6 + (boundary ? 8 : 0) + Math.min(6, streak);
      qi += 1;
    } else {
      streak = 0;
    }
  }
  return qi === q.length ? score : 0;
}

/* -------------------------------------------------------------------------- */
/* Command Palette                                                            */
/* -------------------------------------------------------------------------- */

let dialog = null;
let input = null;
let listEl = null;
let countEl = null;
let activeIndex = 0;
let currentItems = [];
let previousFocus = null;

function clickById(id) {
  const node = document.getElementById(id);
  if (node && !node.disabled) node.click();
}

function readConversations() {
  const rows = Array.from(document.querySelectorAll("#conv-list .conv-row"));
  return rows
    .map((row, idx) => {
      const btn = row.querySelector(".conv-open");
      const title = row.querySelector(".conv-title")?.textContent?.trim() || "";
      const time = row.querySelector(".conv-time")?.textContent?.trim() || "";
      if (!btn || !title) return null;
      return {
        id: `conv-${idx}`,
        group: "Conversations",
        title,
        subtitle: time ? `Chat · ${time}` : "Conversation",
        keywords: `chat conversation ${title}`,
        icon: row.querySelector(".conv-pin") ? "pin" : "message",
        run: () => btn.click(),
      };
    })
    .filter(Boolean);
}

function buildCommands() {
  const theme = getTheme();
  const agentOn = $("#agent-toggle")?.getAttribute("aria-checked") === "true";
  const privateOn = $("#private-toggle")?.getAttribute("aria-checked") === "true";
  const sidebarHidden = $("#app")?.getAttribute("data-sidebar") === "hidden";
  const senseExpanded = $("#sense-strip-toggle")?.getAttribute("aria-expanded") === "true";

  const actions = [
    {
      id: "act-new-chat",
      group: "Actions",
      title: "New chat",
      subtitle: "Start a fresh conversation",
      shortcut: IS_MAC ? "⌘N" : "Ctrl N",
      keywords: "new chat conversation start clear",
      icon: "plus",
      run: () => clickById("new-chat"),
    },
    {
      id: "act-find",
      group: "Actions",
      title: "Find messages",
      subtitle: "Search replies or jump to a question",
      shortcut: IS_MAC ? "⇧⌘F" : "Ctrl Shift F",
      keywords: "search history find outline messages",
      icon: "search",
      run: () => clickById("find-all"),
    },
    {
      id: "act-theme",
      group: "Actions",
      title: theme === "dark" ? "Switch to Light theme" : "Switch to Dark theme",
      subtitle: theme === "dark" ? "Mineral Daylight" : "Anodized Umber",
      keywords: "theme dark light mode appearance mineral daylight umber",
      icon: theme === "dark" ? "sun" : "moon",
      run: () => toggleTheme(),
    },
    {
      id: "act-agent",
      group: "Actions",
      title: agentOn ? "Disable Agent mode" : "Enable Agent mode",
      subtitle: "Tools, workspace access, and memory",
      keywords: "agent tools mode toggle",
      icon: "tool",
      run: () => clickById("agent-toggle"),
    },
    {
      id: "act-private",
      group: "Actions",
      title: privateOn ? "Turn off Private chat" : "Turn on Private chat",
      subtitle: "Keep this chat out of long-term memory",
      keywords: "private incognito shield memory toggle",
      icon: "shield",
      run: () => clickById("private-toggle"),
    },
    {
      id: "act-sidebar",
      group: "Actions",
      title: sidebarHidden ? "Show sidebar" : "Hide sidebar",
      subtitle: "Toggle conversation rail",
      keywords: "sidebar rail panel collapse toggle",
      icon: "panel",
      run: () => clickById("sidebar-toggle"),
    },
    {
      id: "act-sense",
      group: "Actions",
      title: "Toggle Kiwi Sense panel",
      subtitle: "Show or hide live routing, confidence, and memory grounding",
      shortcut: IS_MAC ? "⌘I" : "Ctrl I",
      keywords: "kiwi sense ml trace inspector machine runtime",
      icon: "activity",
      run: () => {
        if (window.innerWidth >= 1080) {
          window.dispatchEvent(new CustomEvent("kiwibro:marginalia-toggle"));
        } else {
          clickById("sense-strip-toggle");
        }
      },
    },
  ];

  const navigation = [
    {
      id: "nav-notes",
      group: "Navigation",
      title: "Notes",
      subtitle: "Open studio notebook",
      keywords: "notes notebook markdown journal",
      icon: "note",
      run: () => clickById("place-notes"),
    },
    {
      id: "nav-memory",
      group: "Navigation",
      title: "Memory",
      subtitle: "Inspect and manage saved memories",
      keywords: "memory facts preferences recall",
      icon: "bookmark",
      run: () => clickById("memory-btn"),
    },
    {
      id: "nav-models",
      group: "Navigation",
      title: "Models",
      subtitle: "Local GGUF models, Kiwi Mind, and runtime",
      keywords: "models gguf kiwi mind engine llama download",
      icon: "cube",
      run: () => clickById("place-models"),
    },
    {
      id: "nav-how",
      group: "Navigation",
      title: "How it works",
      subtitle: "Interactive Kiwi Sense & Mind explainer",
      keywords: "how it works architecture guide sense",
      icon: "route",
      run: () => clickById("place-how"),
    },
    {
      id: "nav-settings",
      group: "Navigation",
      title: "Settings",
      subtitle: "Permissions, workspace, inference, and engine",
      shortcut: IS_MAC ? "⌘," : "Ctrl ,",
      keywords: "settings preferences config workspace permissions",
      icon: "settings",
      run: () => clickById("settings-btn"),
    },
  ];

  return [...actions, ...navigation, ...readConversations()];
}

function renderList(query = "") {
  if (!listEl) return;
  const all = buildCommands();
  const scored = [];
  for (const item of all) {
    const score = Math.max(
      fuzzyScore(query, item.title),
      fuzzyScore(query, item.subtitle) * 0.8,
      fuzzyScore(query, item.keywords) * 0.65,
    );
    if (score > 0) scored.push({ item, score });
  }

  if (query.trim()) {
    scored.sort((a, b) => b.score - a.score);
  }

  currentItems = scored.map((entry) => entry.item);
  activeIndex = currentItems.length ? Math.min(activeIndex, currentItems.length - 1) : 0;
  clear(listEl);

  if (countEl) {
    countEl.textContent = `${currentItems.length} ${currentItems.length === 1 ? "item" : "items"}`;
  }

  if (!currentItems.length) {
    listEl.append(el("div", { class: "palette-empty", text: "No matching commands or chats." }));
    return;
  }

  let lastGroup = "";
  currentItems.forEach((item, index) => {
    if (!query.trim() && item.group !== lastGroup) {
      lastGroup = item.group;
      listEl.append(el("div", { class: "palette-group-label", text: item.group }));
    }

    const row = el(
      "button",
      {
        class: `palette-item${index === activeIndex ? " is-selected" : ""}`,
        type: "button",
        role: "option",
        "aria-selected": String(index === activeIndex),
        dataset: { index: String(index) },
        on: {
          mouseenter: () => setActive(index, { scroll: false }),
          click: () => executeItem(index),
        },
      },
      [
        icon(item.icon || "command"),
        el("span", { class: "palette-item-main" }, [
          el("span", { class: "palette-item-title", text: item.title }),
          item.subtitle ? el("span", { class: "palette-item-sub", text: item.subtitle }) : null,
        ]),
        item.shortcut ? el("kbd", { class: "palette-kbd", text: item.shortcut }) : null,
      ],
    );
    listEl.append(row);
  });
}

function setActive(index, { scroll = true } = {}) {
  if (!currentItems.length || !listEl) return;
  activeIndex = (index + currentItems.length) % currentItems.length;
  const rows = listEl.querySelectorAll(".palette-item");
  rows.forEach((row, i) => {
    const selected = i === activeIndex;
    row.classList.toggle("is-selected", selected);
    row.setAttribute("aria-selected", String(selected));
    if (selected && scroll) row.scrollIntoView({ block: "nearest" });
  });
}

function executeItem(index) {
  const item = currentItems[index];
  if (!item) return;
  closePalette({ restoreFocus: false });
  window.requestAnimationFrame(() => item.run());
}

export function openPalette() {
  if (!dialog || dialog.open) return;
  previousFocus = document.activeElement;
  activeIndex = 0;
  if (input) input.value = "";
  renderList("");
  dialog.showModal();
  window.requestAnimationFrame(() => {
    input?.focus({ preventScroll: true });
  });
}

export function closePalette({ restoreFocus = true } = {}) {
  if (!dialog || !dialog.open) return;
  dialog.close();
  if (restoreFocus && previousFocus instanceof HTMLElement && document.contains(previousFocus)) {
    previousFocus.focus({ preventScroll: true });
  }
  previousFocus = null;
}

function init() {
  // Sync theme state & shortcut label immediately
  applyTheme(getTheme(), { persist: false });

  const kbd = $("#palette-shortcut");
  if (kbd) kbd.textContent = IS_MAC ? "⌘K" : "Ctrl K";

  const trigger = $("#palette-trigger");
  if (trigger) {
    trigger.title = `Command palette — ${IS_MAC ? "⌘K" : "Ctrl+K"}`;
    trigger.addEventListener("click", () => openPalette());
  }

  const themeBtn = $("#theme-toggle");
  if (themeBtn) {
    themeBtn.addEventListener("click", () => toggleTheme());
  }

  dialog = $("#command-palette");
  input = $("#palette-input");
  listEl = $("#palette-list");
  countEl = $("#palette-count");

  if (!dialog || !input || !listEl) return;

  input.addEventListener("input", () => {
    activeIndex = 0;
    renderList(input.value);
  });

  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) closePalette();
  });

  dialog.addEventListener("cancel", (event) => {
    event.preventDefault();
    closePalette();
  });

  dialog.addEventListener("keydown", (event) => {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      setActive(activeIndex + 1);
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      setActive(activeIndex - 1);
    } else if (event.key === "Enter") {
      event.preventDefault();
      executeItem(activeIndex);
    } else if (event.key === "Escape") {
      event.preventDefault();
      closePalette();
    } else if (event.key === "Tab") {
      // Trap focus cleanly inside the palette dialog
      const focusables = Array.from(
        dialog.querySelectorAll('input, button:not([disabled]), [tabindex]:not([tabindex="-1"])'),
      ).filter((node) => node.getClientRects().length > 0);
      if (!focusables.length) return;
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }
  });

  document.addEventListener("keydown", (event) => {
    const mod = event.ctrlKey || event.metaKey;
    if (mod && !event.shiftKey && !event.altKey && event.key.toLowerCase() === "k") {
      event.preventDefault();
      if (dialog.open) closePalette();
      else openPalette();
    }
  });

  window.KiwiPalette = { openPalette, closePalette, toggleTheme, applyTheme, getTheme };
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init, { once: true });
} else {
  init();
}
