/**
 * Kiwibro Two-Track Field Ledger & Command-First Local Desk.
 *
 * - Empty Home State: positions the composer at the top of the bench with your
 *   real on-disk Recent notes (preserving line breaks) and Remembered locally
 *   directly beneath it, with zero repeated brand block or empty side panel.
 * - Active Chat State: reveals the Left Marginalia Track beside the turn spine
 *   displaying live Kiwi Sense route confidence, token budget, and genuinely
 *   relevant grounded memories right next to the work they govern.
 */

import { $, el, clear } from "./ui.js";
import { api } from "./api.js";

let mainEl = null;
let margEl = null;

function isEmptyView() {
  const empty = $("#empty-state");
  return Boolean(empty && !empty.hidden);
}

function formatGiB(bytes) {
  const n = Number(bytes) || 0;
  if (n <= 0) return "";
  const gb = n / (1024 ** 3);
  return gb >= 10 ? `${Math.round(gb)} GB` : `${gb.toFixed(1)} GB`;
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

function renderDeskNotes(notes) {
  const listEl = $("#desk-notes-list");
  if (!listEl) return;
  clear(listEl);

  const items = Array.isArray(notes) ? notes.slice(0, 4) : [];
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
    btn.addEventListener("click", () => {
      $("#place-notes")?.click();
      setTimeout(() => {
        const rows = document.querySelectorAll("#notes-sheet .nt-list button");
        for (const row of rows) {
          if (row.textContent?.includes(title)) {
            row.click();
            break;
          }
        }
      }, 120);
    });
    listEl.append(el("li", {}, [btn]));
  }
}

function renderDeskMemories(memories) {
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
    btn.addEventListener("click", () => {
      $("#memory-btn")?.click();
      const query = String(mem.content || "").trim().split(/\s+/).slice(0, 4).join(" ");
      setTimeout(() => {
        const search = $("#memory-search");
        if (search && query) {
          search.value = query;
          search.dispatchEvent(new Event("input", { bubbles: true }));
        }
      }, 120);
    });
    listEl.append(el("li", {}, [btn]));
  }
}

function renderMachineAndRuntime(boot, lib) {
  const backendEl = $("#ins-hw-backend");
  const ramFitEl = $("#ins-ram-fit");
  const heroStatusEl = $("#hero-machine-status");

  const hw = lib?.hardware || boot?.hardware || {};
  const engine = boot?.engine || lib?.engine || {};
  const settings = boot?.settings || {};
  const workspace = settings.workspace || "~/Kiwibro";

  const engineDetail = String(
    boot?.runtime?.label ||
      lib?.runtime?.label ||
      engine.label ||
      engine.detail ||
      engine.gpu ||
      hw.gpu_name ||
      "",
  );
  let backend = hw.backend || engine.backend || "";
  if (!backend) {
    if (/vulkan/i.test(engineDetail)) backend = "Vulkan";
    else if (/cuda/i.test(engineDetail)) backend = "CUDA";
    else if (/metal/i.test(engineDetail)) backend = "Metal";
    else if (/rocm/i.test(engineDetail)) backend = "ROCm";
    else backend = "CPU";
  }

  const totalRam = Number(hw.ram_bytes || hw.total_ram_bytes || lib?.memory?.total_bytes || 0);
  const activeModels = Array.isArray(lib?.models) ? lib.models.filter((m) => m.loaded || m.active) : [];
  const mindBytes = Number(lib?.mind?.memory_bytes || lib?.mind?.ram_bytes || lib?.mind?.size_bytes || 0);
  const usedBytes = mindBytes + activeModels.reduce((sum, m) => sum + (Number(m.size_bytes) || 0), 0);

  let memText = "";
  if (totalRam > 0 && usedBytes > 0) {
    memText = `${formatGiB(usedBytes)} / ${formatGiB(totalRam)} RAM`;
  } else if (usedBytes > 0) {
    memText = `${formatGiB(usedBytes)} active`;
  } else {
    memText = engine.ready === false ? "Engine idle" : "Ready";
  }

  if (backendEl) backendEl.textContent = `${backend} · ${memText}`;
  if (ramFitEl) ramFitEl.textContent = workspace;
  if (heroStatusEl) {
    heroStatusEl.textContent = `${engine.ready === false ? "Engine offline" : `llama.cpp ${backend}`} · ${memText} · ${workspace}`;
  }
}

async function hydrateDeskAndMachine() {
  try {
    const [boot, mems, notes, lib] = await Promise.all([
      api.bootstrap().catch(() => null),
      api.memories().catch(() => null),
      api.notes ? api.notes().catch(() => null) : Promise.resolve(null),
      api.library ? api.library().catch(() => null) : Promise.resolve(null),
    ]);
    if (boot || lib) renderMachineAndRuntime(boot || {}, lib || {});
    if (mems && Array.isArray(mems.memories)) renderDeskMemories(mems.memories);
    if (notes && Array.isArray(notes.notes)) renderDeskNotes(notes.notes);
  } catch {
    /* keep static fallback */
  }
}

async function refreshDeskData() {
  try {
    const [mems, notes] = await Promise.all([
      api.memories().catch(() => null),
      api.notes ? api.notes().catch(() => null) : Promise.resolve(null),
    ]);
    if (mems && Array.isArray(mems.memories)) renderDeskMemories(mems.memories);
    if (notes && Array.isArray(notes.notes)) renderDeskNotes(notes.notes);
  } catch {
    /* ignore */
  }
}

function init() {
  mainEl = $("#main");
  margEl = $("#workbench-inspector");

  syncDeskMode();

  $("#desk-open-notes")?.addEventListener("click", () => $("#place-notes")?.click());
  $("#desk-open-memory")?.addEventListener("click", () => $("#memory-btn")?.click());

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

  hydrateDeskAndMachine();

  if (window.KiwiSensePanel?.getReading) {
    const reading = window.KiwiSensePanel.getReading();
    if (reading) renderSenseState(reading);
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init, { once: true });
} else {
  init();
}
