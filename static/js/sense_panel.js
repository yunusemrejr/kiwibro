/**
 * Live Kiwi Sense Intelligence & Control Strip + Per-Turn ML Trace Renderer.
 * - Analyses composer drafts in real time (intent, language, complexity/budget,
 *   estimated memory hits) using in-browser Kiwi Sense WASM when loaded with a
 *   fast local fallback.
 * - Supports live streaming status updates via API and custom events.
 * - Renders expandable per-turn ML traces (.sense-trace / .sense-trace-drawer).
 */

import { $, el, icon, clear, debounce } from "./ui.js";
import { api } from "./api.js";
import { loadSense } from "./sense.js";

const INTENT_RULES = [
  { id: "code", label: "code", re: /\b(code|python|javascript|typescript|rust|sql|regex|script|function|class|bug|fix|refactor|css|html|api|test|diff)\b/i },
  { id: "terminal", label: "terminal", re: /\b(disk|cpu|ram|memory usage|shell|bash|command|port|process|systemd|git|docker|grep|find|terminal)\b/i },
  { id: "web_research", label: "web research", re: /\b(news|today|latest|search|web|online|weather|price|release|compare|look up|url|http)\b/i },
  { id: "workspace", label: "workspace", re: /\b(file|folder|note|notes|save|write|edit|read|csv|markdown|workspace|document|pdf)\b/i },
  { id: "memory", label: "memory", re: /\b(remember|recall|about me|prefer|preference|my name|forgot|forget|saved)\b/i },
  { id: "planning", label: "planning", re: /\b(plan|itinerary|roadmap|architecture|design|steps|schedule|strategy|goal)\b/i },
];

const TURKISH_RE = /[çğıöşüÇĞİÖŞÜ]|\b(ve|için|bir|nasıl|nedir|lütfen|dosya|yaz|ara|hatırla)\b/i;
const SPANISH_RE = /[ñ¿¡áéíóú]|\b(hola|para|como|archivo|buscar|recuerda)\b/i;
const FRENCH_RE = /[àâçéèêëîïôûùüÿœ]|\b(bonjour|avec|fichier|chercher|pourquoi)\b/i;
const GERMAN_RE = /[äöüß]|\b(und|nicht|datei|suche|bitte|warum)\b/i;

let wasmReader = null;
let wasmTried = false;
let cachedMemories = [];
let memoriesFetchedAt = 0;

let stripEl = null;
let summaryEl = null;
let toggleBtn = null;
let detailEl = null;
let progressEl = null;

let isStreaming = false;
let currentReading = null;

/* -------------------------------------------------------------------------- */
/* Local + WASM Sense Analysis                                                */
/* -------------------------------------------------------------------------- */

function warmWasm() {
  if (wasmTried) return;
  wasmTried = true;
  loadSense()
    .then((reader) => {
      wasmReader = reader;
    })
    .catch(() => {});
}

async function ensureMemories() {
  const now = Date.now();
  if (cachedMemories.length && now - memoriesFetchedAt < 45_000) return cachedMemories;
  memoriesFetchedAt = now;
  try {
    const data = await api.memories();
    if (Array.isArray(data?.memories)) cachedMemories = data.memories;
  } catch {
    /* keep existing cache */
  }
  return cachedMemories;
}

function detectLanguage(text) {
  if (!text.trim()) return "en";
  if (/[\u4e00-\u9fff]/.test(text)) return "zh";
  if (/[\u3040-\u30ff]/.test(text)) return "ja";
  if (/[\uac00-\ud7af]/.test(text)) return "ko";
  if (/[\u0400-\u04ff]/.test(text)) return "ru";
  if (TURKISH_RE.test(text)) return "tr";
  if (SPANISH_RE.test(text)) return "es";
  if (FRENCH_RE.test(text)) return "fr";
  if (GERMAN_RE.test(text)) return "de";
  return "en";
}

function scoreMemories(text, memories) {
  const tokens = String(text || "")
    .toLowerCase()
    .split(/[^a-z0-9çğıöşü]+/i)
    .filter((t) => t.length >= 3);
  if (!tokens.length || !memories.length) return [];

  const tokenSet = new Set(tokens);
  const scored = [];
  for (const mem of memories) {
    const content = String(mem.content || "");
    const lower = content.toLowerCase();
    let hits = 0;
    for (const tok of tokenSet) {
      if (lower.includes(tok)) hits += 1;
    }
    let sim = 0;
    if (wasmReader && text.length >= 6) {
      try {
        const s = wasmReader.similarity(text, content);
        if (typeof s === "number" && Number.isFinite(s)) sim = Math.max(0, s);
      } catch {
        /* ignore wasm similarity mismatch */
      }
    }
    const lexScore = hits / Math.max(2, Math.min(tokenSet.size, 6));
    const pinBoost = mem.pinned ? 0.12 : 0;
    const combined = Math.min(0.99, sim * 0.65 + lexScore * 0.55 + pinBoost);
    if (hits > 0 || sim >= 0.36) {
      scored.push({
        id: mem.id,
        kind: mem.kind || "fact",
        content,
        score: Number(combined.toFixed(2)),
      });
    }
  }
  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, 3);
}

export function analyzeDraft(text, memories = cachedMemories) {
  const trimmed = String(text || "").trim();
  const isGoal = /^\/goal\b/i.test(trimmed);
  const words = trimmed ? trimmed.split(/\s+/).length : 0;
  const language = detectLanguage(trimmed);

  // Score intents
  const signals = INTENT_RULES.map((rule) => {
    const matches = trimmed.match(new RegExp(rule.re.source, "gi"));
    const count = matches ? matches.length : 0;
    return { id: rule.id, label: rule.label, raw: count };
  });

  const totalHits = signals.reduce((sum, s) => sum + s.raw, 0);
  let topIntent = "chat";
  let confidence = 0.78;
  let signalRows = [];

  if (totalHits > 0) {
    signals.sort((a, b) => b.raw - a.raw);
    topIntent = signals[0].label;
    confidence = Math.min(0.97, 0.68 + signals[0].raw * 0.11);
    signalRows = signals.slice(0, 4).map((s, idx) => ({
      label: s.label,
      score: idx === 0 ? confidence : Math.max(0.08, Math.min(0.72, (s.raw / (totalHits + 1)) * 0.85)),
      top: idx === 0,
    }));
  } else if (trimmed) {
    signalRows = [
      { label: "chat", score: 0.84, top: true },
      { label: "workspace", score: 0.18, top: false },
    ];
  } else {
    signalRows = [];
  }

  // Complexity & adaptive token budget
  const hasCodeFence = /```|=>|def |class |import /.test(trimmed);
  let complexity = "low";
  let budgetTokens = 768;
  if (isGoal || words > 36 || hasCodeFence || (totalHits >= 2 && words > 16)) {
    complexity = "high";
    budgetTokens = isGoal ? 3072 : 2048;
  } else if (words > 12 || totalHits >= 1) {
    complexity = "medium";
    budgetTokens = 1408;
  }

  const matchedMemories = scoreMemories(trimmed, memories);

  // Optional WASM probe coverage check
  let engine = wasmReader ? "sense.wasm" : "local-fast";
  if (wasmReader && trimmed.length >= 4) {
    try {
      const emb = wasmReader.embed(trimmed);
      if (emb && emb.coverage > 0) engine = `sense.wasm · ${Math.round(emb.coverage * 100)}% cov`;
    } catch {
      /* keep default */
    }
  }

  return {
    empty: !trimmed,
    intent: isGoal ? "goal / deep" : topIntent,
    confidence: Number(confidence.toFixed(2)),
    language,
    complexity,
    budget_tokens: budgetTokens,
    retrieval: "Hybrid RRF+MMR",
    engine,
    memories: matchedMemories,
    signals: signalRows,
  };
}

function formatBudget(tokens) {
  const n = Number(tokens) || 0;
  if (n >= 1000) return `${(n / 1000).toFixed(1).replace(/\.0$/, "")}k`;
  return String(n);
}

/* -------------------------------------------------------------------------- */
/* Live Composer Sense Strip Rendering                                        */
/* -------------------------------------------------------------------------- */

function renderDetail(reading) {
  if (!detailEl) return;
  clear(detailEl);

  const kvGrid = el("div", { class: "sense-detail-grid" }, [
    el("div", { class: "sense-kv" }, [
      el("span", { class: "sense-kv-label", text: "Intent" }),
      el("span", { class: "sense-kv-val", text: `${reading.intent} (${Math.round((reading.confidence || 0.8) * 100)}%)` }),
    ]),
    el("div", { class: "sense-kv" }, [
      el("span", { class: "sense-kv-label", text: "Language" }),
      el("span", { class: "sense-kv-val", text: String(reading.language || "en").toUpperCase() }),
    ]),
    el("div", { class: "sense-kv" }, [
      el("span", { class: "sense-kv-label", text: "Adaptive budget" }),
      el("span", { class: "sense-kv-val", text: `${reading.complexity} · ${formatBudget(reading.budget_tokens)} tok` }),
    ]),
    el("div", { class: "sense-kv" }, [
      el("span", { class: "sense-kv-label", text: "Retrieval" }),
      el("span", { class: "sense-kv-val", text: reading.retrieval || "Hybrid RRF+MMR" }),
    ]),
  ]);
  detailEl.append(kvGrid);

  if (Array.isArray(reading.signals) && reading.signals.length) {
    const signalsBox = el(
      "div",
      { class: "sense-signals" },
      reading.signals.map((sig) => {
        const pct = Math.round(Math.max(0, Math.min(1, sig.score || 0)) * 100);
        return el("div", { class: `sense-signal-row${sig.top ? " is-top" : ""}` }, [
          el("span", { text: sig.label }),
          el("span", { class: "sense-signal-bar" }, [el("span", { style: { width: `${pct}%` } })]),
          el("span", { class: "sense-signal-pct", text: `${pct}%` }),
        ]);
      }),
    );
    detailEl.append(signalsBox);
  }

  if (Array.isArray(reading.memories) && reading.memories.length) {
    const memBox = el("div", { class: "sense-mem-preview" }, [
      el("span", { class: "sense-mem-title", text: `Grounded memories (${reading.memories.length})` }),
      ...reading.memories.map((mem) =>
        el("div", { class: "sense-mem-row" }, [
          el("span", { class: "sense-mem-text", text: mem.content }),
          el("span", { class: "sense-mem-score", text: `${Math.round((mem.score || 0) * 100)}%` }),
        ]),
      ),
    ]);
    detailEl.append(memBox);
  }
}

export function updateLiveStrip(reading, { streaming = false, statusText = "" } = {}) {
  if (!stripEl || !summaryEl) return;
  currentReading = reading;

  if (streaming) {
    stripEl.dataset.state = "streaming";
    summaryEl.textContent =
      statusText ||
      `${reading.intent} · ${reading.memories?.length || 0} mem · budget ${formatBudget(reading.budget_tokens)}`;
    if (progressEl) progressEl.style.width = "";
  } else if (!reading || reading.empty) {
    stripEl.dataset.state = "ready";
    summaryEl.textContent = "Ready · adaptive budget";
    if (progressEl) progressEl.style.width = "0%";
  } else {
    stripEl.dataset.state = "active";
    const memCount = reading.memories?.length || 0;
    const lang = String(reading.language || "en").toLowerCase();
    summaryEl.textContent = `${reading.intent} · ${lang} · ${memCount} mem · budget ${formatBudget(reading.budget_tokens)}`;
    if (progressEl) progressEl.style.width = `${Math.round((reading.confidence || 0.75) * 100)}%`;
  }

  if (detailEl && !detailEl.hidden && reading) {
    renderDetail(reading);
  }

  window.dispatchEvent(
    new CustomEvent("kiwibro:sense-state", {
      detail: { reading, streaming, statusText },
    }),
  );
}

/* -------------------------------------------------------------------------- */
/* Per-Turn Expandable Sense & ML Trace Renderer                              */
/* -------------------------------------------------------------------------- */

export function renderSenseTrace(trace) {
  if (!trace || typeof trace !== "object") return null;

  const intent = trace.intent || "chat";
  const lang = String(trace.language || "en").toUpperCase();
  const memHits = Array.isArray(trace.memories) ? trace.memories : [];
  const memCount = Number.isFinite(trace.memories_used) ? trace.memories_used : memHits.length;
  const budget = trace.budget_tokens || trace.adaptive_budget || 1408;
  const latency = Number.isFinite(trace.latency_ms) ? `${trace.latency_ms.toFixed(1)}ms` : "";
  const steered = Boolean(trace.steered || (Array.isArray(trace.steer_flags) && trace.steer_flags.length));
  const verdictLabel = steered ? "Steered" : trace.verdict || "Verified";

  const metaParts = [
    intent,
    lang,
    `${memCount} ${memCount === 1 ? "memory" : "memories"}`,
    `budget ${formatBudget(budget)}`,
  ];
  if (latency) metaParts.push(latency);

  const drawer = el("div", { class: "sense-trace-drawer", hidden: true });
  const metrics = el("div", { class: "sense-trace-metrics" }, [
    el("div", { class: "sense-kv" }, [
      el("span", { class: "sense-kv-label", text: "Intent" }),
      el("span", {
        class: "sense-kv-val",
        text: trace.confidence ? `${intent} · ${Math.round(trace.confidence * 100)}%` : intent,
      }),
    ]),
    el("div", { class: "sense-kv" }, [
      el("span", { class: "sense-kv-label", text: "Retrieval" }),
      el("span", { class: "sense-kv-val", text: trace.retrieval || "Hybrid RRF+MMR" }),
    ]),
    el("div", { class: "sense-kv" }, [
      el("span", { class: "sense-kv-label", text: "Budget" }),
      el("span", {
        class: "sense-kv-val",
        text: `${trace.complexity || "medium"} · ${formatBudget(budget)} tok`,
      }),
    ]),
    el("div", { class: "sense-kv" }, [
      el("span", { class: "sense-kv-label", text: "Language / Time" }),
      el("span", { class: "sense-kv-val", text: latency ? `${lang} · ${latency}` : lang }),
    ]),
  ]);
  drawer.append(metrics);

  if (memHits.length) {
    const memSection = el("div", { class: "sense-mem-preview" }, [
      el("span", { class: "sense-mem-title", text: `Memories fused via ${trace.retrieval || "Hybrid RRF+MMR"}` }),
      ...memHits.map((m) =>
        el("div", { class: "sense-mem-row" }, [
          el("span", { class: "sense-mem-text", text: typeof m === "string" ? m : m.content || "" }),
          typeof m === "object" && m.score != null
            ? el("span", { class: "sense-mem-score", text: `${Math.round(m.score * 100)}%` })
            : null,
        ]),
      ),
    ]);
    drawer.append(memSection);
  }

  if (trace.steer_note) {
    drawer.append(el("div", { class: "sense-trace-note", text: trace.steer_note }));
  }

  const toggle = el(
    "button",
    {
      class: "sense-trace-toggle",
      type: "button",
      "aria-expanded": "false",
      on: {
        click: () => {
          const open = toggle.getAttribute("aria-expanded") === "true";
          toggle.setAttribute("aria-expanded", String(!open));
          drawer.hidden = open;
        },
      },
    },
    [
      icon("activity", "sense-trace-icon"),
      el("span", { class: "sense-trace-title", text: "Kiwi Sense" }),
      el("span", { class: "sense-trace-meta", text: metaParts.join(" · ") }),
      el("span", {
        class: "sense-trace-verdict",
        "data-tone": steered ? "steered" : "ok",
        text: verdictLabel,
      }),
      icon("chevron-right", "sense-trace-chevron"),
    ],
  );

  return el("div", { class: "sense-trace" }, [toggle, drawer]);
}

function hydrateTraceNodes(root = document) {
  for (const node of root.querySelectorAll("[data-sense-trace]")) {
    if (node.dataset.senseHydrated === "1") continue;
    node.dataset.senseHydrated = "1";
    try {
      const trace = JSON.parse(node.dataset.senseTrace);
      const rendered = renderSenseTrace(trace);
      if (rendered) node.append(rendered);
    } catch {
      /* ignore malformed trace attribute */
    }
  }
}

/* -------------------------------------------------------------------------- */
/* Initialization                                                             */
/* -------------------------------------------------------------------------- */

function init() {
  stripEl = $("#sense-live-strip");
  summaryEl = $("#sense-strip-summary");
  toggleBtn = $("#sense-strip-toggle");
  detailEl = $("#sense-strip-detail");
  progressEl = $("#sense-strip-progress");

  const composerInput = $("#composer-input");
  const composerForm = $("#composer");
  const stopBtn = $("#stop-btn");
  const chatRoot = $("#chat");

  if (!stripEl) return;

  currentReading = analyzeDraft("");
  updateLiveStrip(currentReading);

  if (toggleBtn && detailEl) {
    toggleBtn.addEventListener("click", () => {
      if (window.innerWidth >= 1220 && $("#workbench-inspector")) {
        window.dispatchEvent(new CustomEvent("kiwibro:inspector-toggle"));
        return;
      }
      const open = toggleBtn.getAttribute("aria-expanded") === "true";
      toggleBtn.setAttribute("aria-expanded", String(!open));
      detailEl.hidden = open;
      if (!open) {
        renderDetail(currentReading || analyzeDraft(composerInput?.value || ""));
      }
    });
  }

  const runDraftAnalysis = debounce(async () => {
    if (isStreaming) return;
    warmWasm();
    const text = composerInput?.value || "";
    const memories = text.trim().length >= 3 ? await ensureMemories() : cachedMemories;
    const reading = analyzeDraft(text, memories);
    updateLiveStrip(reading, { streaming: false });
  }, 110);

  if (composerInput) {
    composerInput.addEventListener("input", runDraftAnalysis);
    composerInput.addEventListener("focus", () => {
      warmWasm();
      ensureMemories();
    }, { once: true });
  }

  if (composerForm) {
    composerForm.addEventListener("submit", () => {
      const reading = analyzeDraft(composerInput?.value || "", cachedMemories);
      isStreaming = true;
      updateLiveStrip(reading, {
        streaming: true,
        statusText: `${reading.intent} · ${reading.memories.length} memories · budget ${formatBudget(reading.budget_tokens)} · streaming…`,
      });
    });
  }

  // Detect when app.js finishes streaming (stopBtn becomes hidden again)
  if (stopBtn) {
    const stopObserver = new MutationObserver(() => {
      const active = !stopBtn.hidden;
      if (active && !isStreaming) {
        isStreaming = true;
        updateLiveStrip(currentReading || analyzeDraft(""), { streaming: true });
      } else if (!active && isStreaming) {
        isStreaming = false;
        const reading = analyzeDraft(composerInput?.value || "", cachedMemories);
        updateLiveStrip(reading, { streaming: false });
      }
    });
    stopObserver.observe(stopBtn, { attributes: true, attributeFilter: ["hidden"] });
  }

  // Hydrate any message nodes carrying data-sense-trace
  if (chatRoot) {
    hydrateTraceNodes(chatRoot);
    const chatObserver = new MutationObserver((mutations) => {
      for (const m of mutations) {
        for (const node of m.addedNodes) {
          if (node instanceof HTMLElement) {
            if (node.hasAttribute("data-sense-trace")) hydrateTraceNodes(node.parentElement || chatRoot);
            else if (node.querySelector?.("[data-sense-trace]")) hydrateTraceNodes(node);
          }
        }
      }
    });
    chatObserver.observe(chatRoot, { childList: true, subtree: true });
  }

  // Custom event listeners for app.js / chat.js integration
  window.addEventListener("kiwibro:sense-live", (event) => {
    const detail = event.detail || {};
    isStreaming = Boolean(detail.streaming);
    updateLiveStrip(detail.reading || detail, {
      streaming: isStreaming,
      statusText: detail.statusText || "",
    });
  });

  window.addEventListener("kiwibro:sense-reset", () => {
    isStreaming = false;
    updateLiveStrip(analyzeDraft(composerInput?.value || "", cachedMemories), { streaming: false });
  });

  window.KiwiSensePanel = {
    analyzeDraft,
    updateLiveStrip,
    renderSenseTrace,
    getReading() {
      return currentReading;
    },
    setStreaming(active, reading, statusText = "") {
      isStreaming = Boolean(active);
      updateLiveStrip(reading || currentReading || analyzeDraft(""), { streaming: isStreaming, statusText });
    },
  };
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init, { once: true });
} else {
  init();
}
