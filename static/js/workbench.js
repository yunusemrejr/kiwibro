import { $, el, clear, icon, relativeTime } from "./ui.js";
import { api } from "./api.js";

let mainEl = null;
let margEl = null;

function isEmptyView() {
  const empty = $("#empty-state");
  return Boolean(empty && !empty.hidden);
}

function formatBudget(tokens) {
  const n = Number(tokens) || 0;
  if (!n) return "768";
  return n >= 1000 ? `${(n / 1000).toFixed(1).replace(/\.0$/, "")}k` : String(n);
}

function syncDeskMode() {
  const empty = isEmptyView();
  if (mainEl) mainEl.classList.toggle("is-desk-home", empty);
  // Hide Sense column on empty home (zero placeholder modules); show immediately during active chats.
  if (margEl) margEl.hidden = empty;
}

function formatNoteSummary(raw) {
  const lines = String(raw || "")
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line && !line.startsWith("```"))
    .map((line) =>
      line
        .replace(/^\s*[-*•#>\d.]+\s*/, "")
        .replace(/\*\*([^*]+)\*\*/g, "$1")
        .replace(/__([^_]+)__/g, "$1")
        .replace(/`([^`]+)`/g, "$1")
        .replace(/[*_~`]+/g, "")
        .replace(/\s+/g, " ")
        .trim(),
    )
    .filter(Boolean);
  if (!lines.length) return "";
  const joined = lines.slice(0, 3).join(" · ");
  if (joined.length <= 76) return joined;
  const cut = joined.slice(0, 76).replace(/\s+\S*$/, "");
  return `${cut || joined.slice(0, 74)}…`;
}

function renderSenseState(reading, { streaming = false } = {}) {
  if (!reading || typeof reading !== "object") return;
  const pctEl = $("#ins-sense-pct");
  const routeEl = $("#ins-sense-route");
  const metaEl = $("#ins-sense-meta");
  const engineEl = $("#ins-sense-engine");
  const confBlock = $("#ins-conf-block");
  const barFillEl = $("#ins-sense-bar-fill");
  const matchesSec = $("#ins-matches-sec");
  const matchesEl = $("#ins-sense-matches");

  const isIdle = Boolean(reading.empty) && !streaming;
  const intent = reading.intent || "chat";
  const lang = String(reading.language || "en").toLowerCase();
  const budget = reading.budget_tokens || reading.adaptive_budget || 768;
  const latency = Number.isFinite(reading.latency_ms) ? `${reading.latency_ms.toFixed(1)} ms` : "";
  const conf = Number.isFinite(reading.confidence)
    ? Math.round(Math.max(0, Math.min(1, reading.confidence)) * 100)
    : Array.isArray(reading.signals) && reading.signals[0]
      ? Math.round(Math.max(0, Math.min(1, reading.signals[0].score || 0)) * 100)
      : null;

  if (pctEl) pctEl.textContent = isIdle || conf == null ? "" : `${conf}%`;
  if (routeEl) routeEl.textContent = isIdle ? "" : `${intent} · ${lang}`;
  if (metaEl) {
    metaEl.textContent = isIdle
      ? ""
      : `${formatBudget(budget)} token budget · ${reading.retrieval || "Hybrid RRF+MMR"}`;
  }
  if (confBlock && barFillEl) {
    confBlock.hidden = isIdle || conf == null;
    barFillEl.style.width = conf != null ? `${conf}%` : "0%";
    barFillEl.dataset.low = conf != null && conf < 70 ? "1" : "0";
  }
  if (engineEl) {
    engineEl.textContent = latency || "";
    engineEl.dataset.tone = "neutral";
  }

  if (matchesEl && matchesSec) {
    const hits = isIdle ? [] : Array.isArray(reading.memories) ? reading.memories : [];
    clear(matchesEl);
    if (!hits.length) {
      matchesSec.hidden = true;
    } else {
      matchesSec.hidden = false;
      for (const hit of hits.slice(0, 3)) {
        const text = typeof hit === "string" ? hit : hit.content || "";
        const score = typeof hit === "object" && hit.score != null ? `${Math.round(hit.score * 100)}%` : "";
        matchesEl.append(
          el("div", { class: "ins-match-row" }, [
            el("span", { class: "ins-match-text", text }),
            score ? el("span", { class: "ins-match-score", text: score }) : null,
          ]),
        );
      }
    }
  }
}

function renderDeskNotes(notes, openNote) {
  const listEl = $("#desk-notes-list");
  if (!listEl) return;
  clear(listEl);

  const items = Array.isArray(notes) ? notes.slice(0, 6) : [];
  if (!items.length) {
    listEl.append(el("li", { class: "desk-empty", text: "No notes yet. Ask Kiwibro to draft or save one." }));
    return;
  }

  for (const note of items) {
    const title = note.title || "Untitled note";
    const summary = formatNoteSummary(note.body || note.preview || "");
    const btn = el("button", { class: "desk-row", type: "button" }, [
      el("span", { class: "desk-row-title", text: title }),
      summary ? el("span", { class: "desk-row-line", text: summary }) : null,
    ]);
    btn.addEventListener("click", () => openNote(note.id));
    listEl.append(el("li", {}, [btn]));
  }
}

function renderDeskMemories(memories, openMemory) {
  const listEl = $("#desk-memory-list");
  if (!listEl) return;
  clear(listEl);

  const items = Array.isArray(memories) ? memories : [];
  const pinned = items.filter((m) => m && m.pinned);
  const rest = items.filter((m) => m && !m.pinned);
  const shown = [...pinned, ...rest].slice(0, 4);

  if (!shown.length) {
    listEl.append(el("li", { class: "desk-empty", text: "Nothing saved yet. Facts you share stay on this computer." }));
    return;
  }

  for (const mem of shown) {
    const btn = el("button", { class: "desk-row", type: "button" }, [
      el("span", { class: "desk-row-title", text: mem.content || "" }),
    ]);
    btn.addEventListener("click", () => openMemory(mem.content));
    listEl.append(el("li", {}, [btn]));
  }
}

export function updateMachine(boot) {
  const workspace = boot.settings?.workspace_mode === "temp" ? "Temporary folder"
    : (boot.workspace || boot.settings?.workspace || "").replace(/^\/home\/[^/]+(?=\/|$)/, "~");
  const source = boot.health?.engine === "attached" ? "Model server" : "On this computer";
  $("#ins-hw-backend").textContent = source;
  $("#ins-ram-fit").textContent = workspace;
  const status = $("#hero-machine-status");
  const count = boot.models?.length;
  status.textContent = count ? source + " · " + count + (count === 1 ? " model" : " models") : source;
}

export function renderRecent(chats, openChat) {
  const list = $("#desk-recent-list");
  clear(list);
  const recent = chats.filter(c => !c.private && c.message_count > 0)
    .sort((a, b) => Date.parse(b.updated_at) - Date.parse(a.updated_at)).slice(0, 5);
  if (!recent.length) {
    list.append(el("li", { class: "desk-empty", text: "Chats you start here will appear in this list." }));
    return;
  }
  for (const chat of recent) {
    const button = el("button", { type: "button", class: "resume-row", on: { click: () => openChat(chat.id) } }, [
      icon(chat.pinned ? "pin" : "message"),
      el("span", { class: "resume-text" }, [
        el("span", { class: "resume-title", text: chat.title || "New chat" }),
        chat.preview ? el("span", { class: "resume-preview", text: formatNoteSummary(chat.preview) }) : null,
      ]),
      el("span", { class: "resume-model", text: chat.model || "" }),
      el("time", { "data-ts": chat.updated_at, text: relativeTime(chat.updated_at) }),
      icon("arrow-right"),
    ]);
    list.append(el("li", {}, [button]));
  }
}

export function initWorkbench({openNote, openMemory}) {
  mainEl = $("#main");
  margEl = $("#workbench-inspector");
  syncDeskMode();
  const buttons = [...document.querySelectorAll(".desk-nav [data-section]")];
  let selected = "recent";
  let version = 0;
  async function select(section) {
    selected = section;
    const request = ++version;
    const list = $("#desk-" + section + "-list");
    for (const button of buttons) {
      const active = button.dataset.section === section;
      button.setAttribute("aria-pressed", String(active));
      $("#desk-" + button.dataset.section + "-list").hidden = !active;
    }
    if (section === "recent") return;
    list.replaceChildren(el("li", { class: "desk-empty", text: "Loading…" }));
    try {
      const data = await (section === "notes" ? api.notes() : api.memories());
      if (version !== request) return;
      if (section === "notes") renderDeskNotes(data.notes, openNote);
      else renderDeskMemories(data.memories, openMemory);
    } catch (error) {
      if (version === request) list.replaceChildren(el("li", { class: "desk-empty", text: error.message }));
    }
  }
  for (const button of buttons) button.addEventListener("click", () => select(button.dataset.section));
  const refreshDeskData = () => select(selected);
  const emptyEl = $("#empty-state");
  if (emptyEl) {
    const obs = new MutationObserver(syncDeskMode);
    obs.observe(emptyEl, { attributes: true, attributeFilter: ["hidden"] });
  }

  window.addEventListener("kiwibro:sense-state", (event) => {
    const detail = event.detail || {};
    if (detail.reading) renderSenseState(detail.reading, { streaming: Boolean(detail.streaming) });
  });

  window.addEventListener("kiwibro:marginalia-toggle", () => {
    if (mainEl && !isEmptyView()) {
      mainEl.classList.toggle("marginalia-hidden");
    }
  });

  window.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && !event.shiftKey && !event.altKey && event.key.toLowerCase() === "i") {
      if (document.querySelector("dialog[open]")) return;
      const target = event.target;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA") && target.id !== "composer-input") return;
      event.preventDefault();
      if (window.innerWidth >= 1080) {
        if (mainEl && !isEmptyView()) mainEl.classList.toggle("marginalia-hidden");
      } else {
        $("#sense-strip-toggle")?.click();
      }
    }
  });

  $("#memory-sheet")?.addEventListener("close", refreshDeskData);
  $("#notes-sheet")?.addEventListener("close", refreshDeskData);



  if (window.KiwiSensePanel?.getReading) {
    const reading = window.KiwiSensePanel.getReading();
    if (reading) renderSenseState(reading);
  }
}
