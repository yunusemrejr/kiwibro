/**
 * Kiwibro frontend controller: bootstrap, conversation lifecycle, chat stream,
 * composer, sidebar, model switching, sheets and keyboard shortcuts.
 */

import { api, IS_MOCK, consumeSSE, chatError } from "./api.js";
import { initWorkbench, updateMachine, renderRecent } from "./workbench.js";
import { initFinder } from "./history.js";
import { createChatView } from "./chat.js";
import { createShowFiles } from "./showfiles.js";
import { createAttachments } from "./attachments.js";
import { createInferenceUI } from "./inference.js";
import { createMemorySheet, createSettingsSheet } from "./sheets.js";
import { conversationMarkdown, exportFilename } from "./export.js";
import { createModelsView } from "./models.js";
import { createSafeCopy } from "./safecopy.js";
import { createNotesView } from "./notes.js";
import { createHowView } from "./how.js";
import {
  $,
  $$,
  el,
  icon,
  clear,
  openPopover,
  closePopover,
  repositionPopover,
  closeSheet,
  popoverIsOpen,
  wireDialog,
  toast,
  announce,
  relativeTime,
  absoluteTime,
  updateRelativeTimes,
  formatTokens,
} from "./ui.js";

const els = {
  app: $("#app"),
  sidebar: $("#sidebar"),
  sidebarToggle: $("#sidebar-toggle"),
  brandHome: $("#brand-home"),
  modelPill: $("#model-pill"),
  modelDot: $("#model-dot"),
  modelPillName: $("#model-pill-name"),
  offlineNote: $("#offline-note"),
  memoryBtn: $("#memory-btn"),
  settingsBtn: $("#settings-btn"),
  newChat: $("#new-chat"),
  convSearch: $("#conv-search"),
  convList: $("#conv-list"),
  convEmpty: $("#conv-empty"),
  sidebarMemory: $("#place-memory"),
  sidebarMemoryCount: $("#place-memory-count"),
  placeNotes: $("#place-notes"),
  placeNotesCount: $("#place-notes-count"),
  placeModels: $("#place-models"),
  placeModelsCount: $("#place-models-count"),
  placeHow: $("#place-how"),
  emptyTitle: $("#empty-title"),
  heroSetup: $("#hero-setup"),
  heroSetupText: $("#hero-setup-text"),
  transcript: $("#transcript"),
  chat: $("#chat"),
  empty: $("#empty-state"),
  scrim: $("#scrim"),
  scrollBottom: $("#scroll-bottom"),
  dockHint: $("#dock-hint"),
  dockHintText: $("#dock-hint-text"),
  dockRetry: $("#dock-retry"),
  composer: $("#composer"),
  input: $("#composer-input"),
  agentToggle: $("#agent-toggle"),
  simpleModeToggle: $("#simple-mode-toggle"),
  privateToggle: $("#private-toggle"),
  contextRing: $("#context-ring"),
  contextText: $("#context-text"),
  sendBtn: $("#send-btn"),
  stopBtn: $("#stop-btn"),
  memorySheet: $("#memory-sheet"),
  settingsSheet: $("#settings-sheet"),
  modelsSheet: $("#models-sheet"),
  notesSheet: $("#notes-sheet"),
  howSheet: $("#how-sheet"),
};

const STORAGE = {
  conversation: "kiwibro.conversation",
  sidebar: "kiwibro.sidebar",
};

const PHASE_LABELS = {
  thinking: "Thinking",
  web: "Searching the web",
  tool: "Using a tool",
  reading: "Reading",
  writing: "Writing",
  running: "Working",
};

const mobileQuery = window.matchMedia("(max-width: 860px)");

const state = {
  booted: false,
  unreachable: false,
  engineOk: false, // health.engine_ok / models engine_ok
  engineMode: "local", // "local" (Kiwibro runs models) or "attached" (model server at server_url)
  engineError: null,
  health: null,
  settings: null,
  models: [],
  currentModel: null,
  lastHelperId: null,
  mind: undefined, // GET /api/mind: undefined while loading, null when unavailable
  online: true, // health.online: false when the computer has no internet
  conversations: [],
  convFilter: "",
  convMatches: new Map(), // chat id -> snippet of a message that matches the filter
  conversationId: null,
  conversation: null,
  freshChat: null, // id of a chat made before its first message (a picked folder, an attached file)
  memoriesCount: 0,
  notesCount: 0,
  readiness: null,
  workspace: "",
  dataDir: "",
  streaming: false,
  controller: null,
  lastSend: null,
  privateNext: false, // the next new chat starts private (the composer's Private pill)
  drawerOpen: false,
};

const backgroundStreams = new Map();
let currentStream = null;

let renamingId = null;
let bootRetryTimer = 0;
let conversationRefreshTimer = 0;
let healthCheckAt = 0;
let memoryRefreshTimer = 0;
let memorySheet = null;
let settingsSheet = null;
let safeCopy = null;
const showFiles = createShowFiles({
  api,
  getConversationId: () => state.conversationId,
  getSettings: () => state.settings,
  onFolderChanged: dropStagedFiles,
});
let modelsView = null;
let notesView = null;
let howView = null;

/* -------------------------------------------------------------------------- */
/* Chat view                                                                  */
/* -------------------------------------------------------------------------- */

const chatView = createChatView({
  root: els.chat,
  transcript: els.transcript,
  resolveApproval: (approvalId, decision) => api.resolveApproval(approvalId, decision),
  files: showFiles,
  onRetry: () => retryLastSend(),
  onScrollState: (pinned) => {
    const hasContent = !els.chat.classList.contains("is-empty");
    els.scrollBottom.hidden = pinned || !hasContent;
  },
});

const inferenceUI = createInferenceUI({
  agentToggle: els.agentToggle,
  contextRing: els.contextRing,
  transcript: els.transcript,
  getState: () => state,
  patchSettings: (patch) => patchSettingsAndSync(patch),
  onModelsChanged: () => refreshModels({ quiet: true }),
});

const attachmentsUI = createAttachments({
  composer: els.composer,
  input: els.input,
  anchor: els.agentToggle,
  onChange: () => updateSendEnabled(),
  ensureConversation: () => ensureConversation(),
  disabled: IS_MOCK,
});

// A file is stored in the folder of the chat it was attached in: in another chat or folder it is gone.
function dropStagedFiles() {
  if (!attachmentsUI.count() && !attachmentsUI.busy()) return;
  attachmentsUI.clear();
  toast("Attached files were removed. Attach them again.");
}

/* -------------------------------------------------------------------------- */
/* Bootstrap                                                                  */
/* -------------------------------------------------------------------------- */

function applyBootstrap(data) {
  state.health = data.health || null;
  state.settings = data.settings || null;
  state.models = Array.isArray(data.models) ? data.models : [];
  state.currentModel =
    data.current_model ||
    state.settings?.model ||
    state.models.find((model) => model.state === "loaded")?.id ||
    state.models[0]?.id ||
    null;
  state.conversations = Array.isArray(data.conversations) ? data.conversations : [];
  state.memoriesCount = Number(data.memories_count) || 0;
  state.notesCount = Number(data.notes_count) || 0;
  state.workspace = data.workspace || state.settings?.workspace || "";
  applyEngineHealth(state.health);
  state.unreachable = false;
  applyReadiness(data.readiness);
}

// "local": Kiwibro runs models itself (the default). "attached": a llama.cpp-compatible
// server at settings.server_url answers instead.
function applyEngineHealth(health) {
  state.online = health?.online !== false;
  state.engineOk = Boolean(health?.engine_ok);
  state.engineMode = health?.engine === "attached" ? "attached" : "local";
  state.engineError = health?.engine_error || null;
}

async function boot() {
  window.clearTimeout(bootRetryTimer);
  try {
    const data = await api.bootstrap();
    state.booted = true;
    applyBootstrap(data);
    renderAll();
    refreshMind();
    watchReadiness(); // bootstrap queued a load + warm-up of the selected model
    await restoreConversation();
    restoreReloadDraft();
    focusComposerSoon();
    if (data.health?.ui_version) uiVersion = data.health.ui_version;
  } catch (error) {
    state.booted = false;
    state.unreachable = true;
    state.engineOk = false;
    state.models = [];
    renderOfflineState();
    if (!state.retryNotified) {
      state.retryNotified = true;
      toast("Can't reach the Kiwibro server", { tone: "error", iconName: "alert", timeout: 5000 });
    }
    window.clearTimeout(bootRetryTimer);
    bootRetryTimer = window.setTimeout(() => {
      if (state.unreachable) boot();
    }, 5000);
    void error;
  }
}

function isVisibleConversation(conversation) {
  return (Number(conversation?.message_count) || 0) > 0;
}

async function restoreConversation() {
  const saved = localStorage.getItem(STORAGE.conversation);
  if (saved && state.conversations.some((conversation) => conversation.id === saved && isVisibleConversation(conversation))) {
    const opened = await openConversation(saved, { silent: true });
    if (opened) return;
  }
  if (saved) localStorage.removeItem(STORAGE.conversation);
  showEmptyState();
}

function renderAll() {
  renderHome();
  renderHeaderModel();
  renderSidebar();
  renderMemoryCounts();
  applySettingsUI();
  updateComposerState();
  updateContext(null);
}

function renderOfflineState() {
  renderHome();
  renderHeaderModel();
  renderSidebar();
  renderMemoryCounts();
  updateComposerState();
  updateContext(null);
}

/* -------------------------------------------------------------------------- */
/* Home screen                                                                */
/* -------------------------------------------------------------------------- */

// What stands between the user and a first answer, if anything.
function setupStep() {
  if (state.unreachable || !state.booted) return null;
  if (!state.engineOk && !state.mind?.usable) {
    return state.engineMode === "attached"
      ? { text: "Check the model server", open: () => settingsSheet?.open() }
      : { text: "Set up the engine", open: () => modelsView?.open() };
  }
  if (!state.models.length && !state.mind?.usable) return { text: "Get a model", open: () => modelsView?.open() };
  return null;
}

function renderHome() {
  updateMachine(state);
  const name = (state.settings?.user_name || "").trim().split(/\s+/)[0];
  els.emptyTitle.textContent = name ? `Hi, ${name}` : "What’s on your mind?";
  const step = setupStep();
  els.heroSetup.hidden = !step;
  if (step) els.heroSetupText.textContent = step.text;
}

/* -------------------------------------------------------------------------- */
/* Header & model picker                                                      */
/* -------------------------------------------------------------------------- */

function renderHeaderModel() {
  inferenceUI.applySettings(state.settings);
  // Kiwi Mind answers every chat when usable; the selected helper (if any) only writes heavy answers.
  const mind = state.mind?.usable ? state.mind : null;
  const helper = mind?.helper?.id ? mind.helper : null;
  const helperPart = helper ? modelLabel(helper.id) : "";
  if (helper) state.lastHelperId = helper.id;
  const leads = Boolean(helper && state.settings?.helper_leads);
  let name = "Kiwibro";
  let tone = "idle";
  let title = "Switch model";

  if (state.unreachable) {
    name = "Offline";
    tone = "warn";
    title = "Kiwibro server is unreachable";
  } else if (!state.engineOk && !mind) {
    const attached = state.engineMode === "attached";
    name = attached ? "Server offline" : "No engine";
    tone = "warn";
    title = attached ? "The model server isn't reachable" : "Kiwibro needs its engine";
  } else if (mind) {
    name = "Kiwi Mind";
    tone = "loaded";
    title = "Kiwi Mind alone (one model)";
    if (helper && !state.engineOk) {
      tone = "warn";
      title = state.engineMode === "attached" ? "The model server isn't reachable" : "Kiwibro needs its engine";
    } else if (helper) {
      title = leads
        ? `${helperPart} leads the chat. Kiwi Mind steps in if it cannot answer.`
        : `Kiwi Mind runs the chat. ${helperPart} writes heavy answers.`;
      const ready = state.readiness;
      if (ready && ready.model === helper.id && READINESS_BUSY.has(ready.phase)) {
        tone = "preparing";
        title = `${ready.detail || "Getting ready"} — ${helper.id}`;
      }
    }
  } else if (!state.models.length) {
    name = "No models";
    tone = "amber";
    title = "No models yet";
  } else if (state.currentModel) {
    name = modelLabel(state.currentModel);
    tone = "loaded";
    title = `${state.currentModel} — switch model`;
    const ready = state.readiness;
    if (ready && ready.model === state.currentModel && READINESS_BUSY.has(ready.phase)) {
      // Loading or prefilling the prompt ahead of the first message (server: readiness.py).
      tone = "preparing";
      title = `${ready.detail || "Getting ready"} — ${state.currentModel}`;
    }
  }

  if (mind && helper && !state.unreachable) {
    els.modelPillName.replaceChildren(
      el("span", {
        class: "model-pill-main",
        text: leads ? helperPart : name,
      }),
      el("span", {
        class: "model-pill-helper",
        text: leads ? "· main" : `+ ${helperPart}`,
      }),
    );
  } else if (mind && !helper && !state.unreachable) {
    els.modelPillName.replaceChildren(
      el("span", { class: "model-pill-main", text: name }),
    );
  } else if (state.mind?.turned_off && state.currentModel && !state.unreachable) {
    els.modelPillName.replaceChildren(
      el("span", { class: "model-pill-main", text: modelLabel(state.currentModel) }),
      el("span", { class: "model-pill-helper", text: "· solo" }),
    );
    title = `${state.currentModel} — Kiwi Mind off`;
  } else {
    els.modelPillName.textContent = name;
  }
  els.modelPillName.classList.toggle("is-split", Boolean(((mind && helper) || (state.mind?.turned_off && state.currentModel)) && !state.unreachable));
  els.modelDot.dataset.tone = tone;
  els.modelPill.title = title;
  els.offlineNote.hidden = state.unreachable || state.online !== false;
  els.placeModelsCount.textContent = state.models.length ? String(state.models.length) : "";
  renderHome();
}

/* The model the user picked: the helper while Kiwi Mind runs, otherwise the current model. */
function currentChoice() {
  if (state.mind?.usable) return state.mind.helper?.id || "none";
  if (state.currentModel && state.currentModel !== "kiwimind") return state.currentModel;
  const fallback = state.settings?.model;
  if (fallback && fallback !== "none" && fallback !== "kiwimind") return fallback;
  return state.lastHelperId || state.models[0]?.id || null;
}

// Who wrote a reply, from the stream's `brain` event (server: mind/conductor.py).
function brainLine(data) {
  if (data?.brain === "kiwimind") return "Kiwi Mind";
  if (data?.brain === "helper" && state.mind?.usable && data.name) {
    const role = data.lead || state.settings?.helper_leads ? "main" : "helper";
    return `${modelLabel(data.name)} · ${role}`;
  }
  return "";
}

/* "empero-ai/qwen3.8-2b" reads as "qwen3.8-2b": the publisher is in the tooltip. */
function modelLabel(id) {
  return String(id || "").split("/").pop() || String(id || "");
}

/* One plain line per model: size and live memory state ("loaded in memory", "loading…", or "on disk"). */
function modelPlainLine(model) {
  const parts = [];
  if (model.size_bytes) parts.push(`${(model.size_bytes / 1e9).toFixed(1)} GB`);
  const busy = state.readiness?.model === model.id && READINESS_BUSY.has(state.readiness.phase);
  if (busy) parts.push("loading…");
  else parts.push(model.state === "loaded" ? "loaded in memory" : "on disk");
  return parts.join(" · ");
}

function buildModelMenu(menu) {
  clear(menu);
  const usable = Boolean(state.mind?.usable);
  const choice = currentChoice();

  if (state.mind && state.mind.installed === false && !state.mind.turned_off) {
    const get = el("button", { class: "menu-item menu-get", type: "button", role: "menuitem" }, [
      icon("cube"),
      el("span", { class: "menu-item-body" }, [el("span", { class: "menu-item-name", text: "Get Kiwi Mind" })]),
    ]);
    get.addEventListener("click", () => {
      closePopover({ restoreFocus: false });
      modelsView?.open();
    });
    menu.append(get, el("div", { class: "menu-sep" }));
  }

  if (state.mind?.installed || usable || state.mind?.turned_off) {
    const mindOn = !state.mind?.turned_off && state.settings?.kiwimind_enabled !== false;
    const activeHelper = (choice && choice !== "none" ? choice : state.lastHelperId) || state.models[0]?.id || "";
    const helperName = activeHelper ? modelLabel(activeHelper) : "a helper";
    const selected = !mindOn
      ? "mind-off"
      : !choice || choice === "none"
        ? "mind-only"
        : state.settings?.helper_leads
          ? "helper-leads"
          : "mind-leads";
    const group = el("div", { class: "menu-routing-group", role: "radiogroup", "aria-label": "Model routing" });
    const options = [
      ["mind-leads", `Kiwi Mind main · ${helperName} helper`],
      ["helper-leads", `${helperName} main · Kiwi Mind helper`],
      ["mind-only", "Kiwi Mind only · no helper"],
      ["mind-off", `${helperName} only · Kiwi Mind off`],
    ];
    for (const [id, label] of options) {
      const needsModel = id !== "mind-only";
      const unavailable = needsModel && !state.models.length;
      const isSelected = id === selected;
      const segment = el("button", {
        class: `menu-item menu-routing-option${isSelected ? " is-selected" : ""}`,
        type: "button",
        role: "radio",
        "aria-checked": String(isSelected),
        "data-routing": id,
        disabled: unavailable,
        title: unavailable ? "Download a model first" : label,
      }, [
        el("span", { class: "menu-item-body" }, [
          el("span", { class: "menu-item-name", text: label }),
        ]),
        el("span", { class: "menu-radio-dot", "aria-hidden": "true" }),
      ]);
      segment.addEventListener("click", async () => {
        for (const button of group.querySelectorAll("button")) button.disabled = true;
        try {
          if (choice && choice !== "none") state.lastHelperId = choice;
          if (id === "mind-off") {
            const target = state.models.find((m) => m.id === state.lastHelperId)?.id || state.models[0]?.id;
            if (target && choice === "none") await selectModel(target);
            await patchSettingsAndSync({ kiwimind_enabled: false, helper_leads: false });
          } else if (id === "mind-only") {
            if (!mindOn) await patchSettingsAndSync({ kiwimind_enabled: true, helper_leads: false });
            else if (state.settings?.helper_leads) await patchSettingsAndSync({ helper_leads: false });
            if (currentChoice() !== "none") await selectModel("none");
          } else {
            const target = state.models.find((m) => m.id === state.lastHelperId)?.id || state.models[0]?.id;
            if (!mindOn) await patchSettingsAndSync({ kiwimind_enabled: true, helper_leads: id === "helper-leads" });
            if (target && currentChoice() !== target) await selectModel(target);
            await patchSettingsAndSync({ helper_leads: id === "helper-leads" });
          }
        } catch (error) { toast(error?.message || "Couldn't change routing", { tone: "error" }); }
        finally { if (menu.isConnected) rebuildModelMenu(menu); }
      });
      group.append(segment);
    }
    group.addEventListener("keydown", (event) => {
      if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(event.key)) return;
      const buttons = [...group.querySelectorAll("button:not(:disabled)")];
      const index = buttons.indexOf(document.activeElement);
      if (index < 0) return;
      event.preventDefault();
      const step = event.key === "ArrowRight" || event.key === "ArrowDown" ? 1 : -1;
      buttons[(index + step + buttons.length) % buttons.length].focus();
    });
    const slotHeading = selected === "mind-leads"
      ? "Helper model"
      : selected === "helper-leads"
        ? "Main model"
        : selected === "mind-off"
          ? "Single model"
          : "Helper model (off)";
    menu.append(
      el("div", { class: "menu-group-label", text: "Routing" }),
      group,
      el("div", { class: "menu-sep" }),
      el("div", { class: "menu-group-label", text: slotHeading }),
    );
  }

  if (!state.engineOk) {
    const attached = state.engineMode === "attached";
    menu.append(
      el("div", { class: "menu-empty" }, [
        icon("alert"),
        el("div", { text: attached ? "The model server isn't reachable." : "Kiwibro has no engine to run models yet." }),
        el("div", { text: state.engineError || (attached ? "Check its address in Settings." : "Install it under Models.") }),
      ]),
    );
  } else if (!state.models.length) {
    menu.append(
      el("div", { class: "menu-empty" }, [
        icon("info"),
        el("div", { text: "No chat models available." }),
      ]),
    );
  } else {
    const ordered = [...state.models].sort((a, b) =>
      (b.id === choice) - (a.id === choice)
      || (b.state === "loaded") - (a.state === "loaded")
      || modelLabel(a.id).localeCompare(modelLabel(b.id)));
    for (const model of ordered) {
      const selected = model.id === choice;
      const row = el(
        "button",
        {
          class: `menu-item${selected ? " is-selected" : ""}`,
          type: "button",
          role: "menuitemradio",
          "aria-checked": String(selected),
          "data-model-id": model.id,
          title: model.id,
        },
        [
          el("span", { class: "menu-item-body" }, [
            el("span", { class: "menu-item-name", text: modelLabel(model.id) }),
            el("span", { class: "menu-item-meta", text: modelPlainLine(model) }),
          ]),
          el("span", { style: selected ? "color:var(--ink);" : "" }, [icon("check", "menu-item-check")]),
        ],
      );
      row.addEventListener("click", async () => {
        closePopover({ restoreFocus: false });
        const ok = await selectModel(model.id);
        if (ok) focusComposerSoon();
      });
      menu.append(row);
    }
    menu.append(el("div", { class: "menu-sep" }));
  }

  const manage = el("button", { class: "menu-item menu-manage", type: "button", role: "menuitem" }, [
    el("span", { class: "menu-item-body" }, [el("span", { class: "menu-item-name", text: "Get or remove models" })]),
  ]);
  manage.addEventListener("click", () => {
    closePopover({ restoreFocus: false });
    modelsView?.open();
  });
  menu.append(manage);
}

function modelMenuSignature() {
  const usable = Boolean(state.mind?.usable);
  const installed = state.mind?.installed;
  const choice = currentChoice() || "";
  const leads = Boolean(state.settings?.helper_leads);
  const modelsKey = state.models.map((m) => `${m.id}:${m.state}:${m.size_bytes || 0}`).join(",");
  return `${usable}|${installed}|${state.mind?.turned_off}|${choice}|${leads}|${state.engineOk}|${state.engineError || ""}|${modelsKey}`;
}

// Rebuilds an open menu with fresh data and keeps the keyboard focus on the same row.
function rebuildModelMenu(menu) {
  const active = menu.contains(document.activeElement) ? document.activeElement : null;
  const key = active ? menuRowKey(active) : "";
  buildModelMenu(menu);
  repositionPopover();
  if (!active) return;
  const rows = $$(".menu-item, .menu-routing-option", menu);
  (rows.find((row) => menuRowKey(row) === key) || rows[0])?.focus({ preventScroll: true });
}

function menuRowKey(row) {
  return row.dataset.modelId || row.dataset.menuKey || row.dataset.routing || (row.classList.contains("menu-manage") ? "manage" : "get");
}

function moveMenuFocus(event) {
  if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) return;
  const items = $$(".menu-item", event.currentTarget).filter((item) => !item.disabled);
  if (!items.length) return;
  event.preventDefault();
  const index = items.indexOf(document.activeElement);
  let next;
  if (event.key === "Home") next = items[0];
  else if (event.key === "End") next = items[items.length - 1];
  else {
    const delta = event.key === "ArrowDown" ? 1 : -1;
    next = items[(index + delta + items.length) % items.length];
  }
  next.focus({ preventScroll: true });
}

function toggleModelPopover() {
  if (popoverIsOpen()) {
    closePopover();
    return;
  }
  if (state.unreachable) {
    toast("The Kiwibro server isn't reachable", { tone: "error", iconName: "alert" });
    return;
  }
  const menu = el("div", { class: "menu", role: "menu", "aria-label": "Model" });
  menu.addEventListener("keydown", moveMenuFocus);
  let pressing = false;
  let pendingRebuild = false;
  menu.addEventListener("pointerdown", () => {
    pressing = true;
  });
  const releasePress = () => {
    if (!pressing) return;
    pressing = false;
    if (pendingRebuild && menu.isConnected) {
      pendingRebuild = false;
      rebuildModelMenu(menu);
    }
  };
  window.addEventListener("pointerup", releasePress, { passive: true });
  window.addEventListener("pointercancel", releasePress, { passive: true });
  const initialSig = modelMenuSignature();
  buildModelMenu(menu);
  refreshModels({ quiet: true }).then((ok) => {
    if (!ok || !menu.isConnected) return;
    if (modelMenuSignature() === initialSig) return;
    if (pressing) pendingRebuild = true;
    else rebuildModelMenu(menu);
  });
  els.modelPill.setAttribute("aria-expanded", "true");
  openPopover({
    anchor: els.modelPill,
    content: menu,
    align: "center",
    label: "Choose model",
    id: "model-popover",
    onClose: () => {
      window.removeEventListener("pointerup", releasePress);
      window.removeEventListener("pointercancel", releasePress);
      els.modelPill.setAttribute("aria-expanded", "false");
    },
  });
}

/* Model readiness: the server loads the selected model and prefills its prompt in the
   background; the header dot pulses until that is done so the first reply is fast. */
const READINESS_BUSY = new Set(["loading", "warming"]);
let readinessTimer = 0;
let readinessWatchUntil = 0; // after a trigger the job may not have started yet

function applyReadiness(readiness) {
  if (!readiness || typeof readiness !== "object") return;
  state.readiness = readiness;
  window.clearTimeout(readinessTimer);
  if (READINESS_BUSY.has(readiness.phase)) readinessTimer = window.setTimeout(pollReadiness, 1500);
  else if (Date.now() < readinessWatchUntil) readinessTimer = window.setTimeout(pollReadiness, 500);
}

function watchReadiness() {
  readinessWatchUntil = Date.now() + 2500;
  window.clearTimeout(readinessTimer);
  readinessTimer = window.setTimeout(pollReadiness, 300);
}

async function pollReadiness() {
  if (!state.booted || state.unreachable) return;
  try {
    const data = await api.modelReady();
    const before = state.readiness?.phase;
    applyReadiness(data.readiness);
    if (before !== state.readiness?.phase) renderHeaderModel();
  } catch {
    /* readiness is a nicety; the next action retries */
  }
}

async function selectModel(id) {
  if (!id) return true;
  const alreadySelected = id === currentChoice() && (!state.settings || state.settings.model === id);
  if (alreadySelected) {
    await refreshMind();
    return true;
  }
  try {
    const result = await api.selectModel(id);
    if (id !== "none") state.lastHelperId = id;
    state.currentModel = result.current || id;
    if (state.settings) state.settings.model = state.currentModel;
    if (state.mind) {
      const picked = state.models.find((m) => m.id === state.currentModel);
      state.mind = {
        ...state.mind,
        helper:
          state.currentModel === "none"
            ? null
            : { id: state.currentModel, name: picked?.name || state.currentModel },
      };
    }
    renderHeaderModel();
    applyReadiness(result.readiness);
    if (READINESS_BUSY.has(result.readiness?.phase)) watchReadiness();
    await refreshMind();
    modelsView?.refreshIfOpen();
    if (id === "none") {
      toast("No helper: Kiwi Mind answers everything", { iconName: "cube" });
      announce("Helper model cleared; Kiwi Mind answers everything");
    } else {
      toast(`Using ${modelLabel(state.currentModel)}`, { iconName: "cube" });
      announce(`Model switched to ${state.currentModel}`);
    }
    return true;
  } catch (error) {
    toast(error?.message || "Couldn't switch model", { tone: "error", iconName: "alert" });
    return false;
  }
}

// Kiwi Mind's state (GET /api/mind): whether it answers every chat, and the helper picked.
async function refreshMind() {
  try {
    state.mind = await api.mind();
  } catch {
    if (state.mind === undefined) state.mind = null;
  }
  renderHeaderModel();
  updateComposerState();
  howView?.refreshIfOpen();
}

async function refreshModels({ quiet = false } = {}) {
  try {
    const [data, mind] = await Promise.all([api.models(), api.mind().catch(() => undefined)]);
    state.models = Array.isArray(data.models) ? data.models : [];
    state.currentModel = data.current || state.currentModel;
    state.engineOk = Boolean(data.engine_ok);
    state.engineError = data.engine_error || null;
    if (mind !== undefined) state.mind = mind;
    else if (state.mind === undefined) state.mind = null;
    renderHeaderModel();
    howView?.refreshIfOpen();
    updateComposerState();
    return true;
  } catch (error) {
    if (state.mind === undefined) {
      state.mind = null;
      howView?.refreshIfOpen();
    }
    if (!quiet) toast(error?.message || "Couldn't refresh models", { tone: "error" });
    return false;
  }
}

/* -------------------------------------------------------------------------- */
/* Sidebar                                                                    */
/* -------------------------------------------------------------------------- */

function renderSidebar() {
  renderRecent(state.conversations, openConversation);
  const active = state.conversations.find(c => c.id === state.conversationId);
  $("#thread-bar").hidden = !active;
  $("#thread-name").textContent = active?.title || "";
  clear(els.convList);
  const q = (state.convFilter || "").trim().toLowerCase();
  const conversations = state.conversations
    .filter(isVisibleConversation)
    .filter((conversation) => {
      if (!q) return true;
      const title = (conversation.title || "").toLowerCase();
      const model = (conversation.model || "").toLowerCase();
      return title.includes(q) || model.includes(q) || state.convMatches.has(conversation.id);
    });
  els.convEmpty.textContent = q ? "No matching chats." : "No chats yet.";
  els.convEmpty.hidden = conversations.length > 0;

  for (const conversation of conversations) {
    const isStreaming =
      backgroundStreams.has(conversation.id) ||
      (state.streaming && state.conversationId === conversation.id) ||
      Boolean(conversation.busy);

    const row = el("div", {
      class: `conv-row${conversation.id === state.conversationId ? " is-active" : ""}${isStreaming ? " is-streaming" : ""}`,
      dataset: { id: conversation.id },
    });

    if (renamingId === conversation.id) {
      const input = el("input", {
        type: "text",
        value: conversation.title || "",
        "aria-label": "Chat title",
        maxlength: "120",
      });
      input.addEventListener("keydown", (event) => {
        if (event.key === "Enter") {
          event.preventDefault();
          commitRename(conversation, input.value);
        } else if (event.key === "Escape") {
          event.preventDefault();
          event.stopPropagation();
          renamingId = null;
          renderSidebar();
        }
      });
      input.addEventListener("blur", () => {
        if (renamingId === conversation.id) commitRename(conversation, input.value);
      });
      row.append(el("div", { class: "conv-rename" }, [input]));
      els.convList.append(row);
      window.requestAnimationFrame(() => {
        input.focus({ preventScroll: true });
        input.select();
      });
      continue;
    }

    const open = el("button", {
      class: "conv-open",
      type: "button",
      title: conversation.title,
      "aria-current": conversation.id === state.conversationId ? "page" : "false",
    });
    const snippet = q && !(conversation.title || "").toLowerCase().includes(q) && state.convMatches.get(conversation.id);
    if (snippet) {
      open.append(el("span", { class: "conv-text" }, [
        el("span", { class: "conv-title", text: conversation.title || "New chat" }),
        el("span", { class: "conv-snippet", text: snippet.snippet }),
      ]));
    } else {
      open.append(el("span", { class: "conv-title", text: conversation.title || "New chat" }));
    }
    if (isStreaming) {
      open.append(
        el("span", {
          class: "status-dot conv-running-dot",
          "data-tone": "loaded",
          "aria-label": "Replying in background",
          title: "Replying in background",
        }),
      );
    }
    if (conversation.pinned) open.append(icon("pin", "conv-pin"));
    if (conversation.private) {
      const shield = icon("shield", "conv-private");
      shield.setAttribute("aria-label", "Private");
      open.append(shield);
    }
    const time = el("span", { class: "conv-time", "data-ts": conversation.updated_at });
    time.textContent = relativeTime(conversation.updated_at);
    time.title = absoluteTime(conversation.updated_at);
    open.append(time);
    open.addEventListener("click", () => {
      closeDrawer();
      openConversation(conversation.id, { target: snippet?.seq });
    });

    const menuButton = el(
      "button",
      {
        class: "conv-menu-btn",
        type: "button",
        title: "Chat options",
        "aria-label": `Chat options for ${conversation.title || "chat"}`,
      },
      [icon("more")],
    );
    menuButton.addEventListener("click", (event) => {
      event.stopPropagation();
      showConversationMenu(conversation, menuButton, row);
    });

    row.append(open, menuButton);
    els.convList.append(row);
  }
}

function showConversationMenu(conversation, anchor, row) {
  row.classList.add("is-menu-open");
  const menu = el("div", { class: "menu", role: "menu", "aria-label": "Chat options" });
  const addItem = (iconName, label, handler, className = "") => {
    const button = el("button", {
      class: `menu-item${className}`,
      type: "button",
      role: "menuitem",
    }, [icon(iconName), el("span", { text: label })]);
    button.addEventListener("click", handler);
    menu.append(button);
  };

  menu.append(el("div", { class: "menu-label", text: "Chat" }));
  addItem("pin", conversation.pinned ? "Unpin" : "Pin", () => {
    closePopover({ restoreFocus: false });
    togglePin(conversation);
  });
  addItem("pencil", "Rename", () => {
    closePopover({ restoreFocus: false });
    renamingId = conversation.id;
    renderSidebar();
  });
  addItem("copy", "Fork chat", async () => {
    closePopover({ restoreFocus: false });
    try {
      const data = await api.forkConversation(conversation.id);
      await refreshConversations({ silent: true });
      const forkedId = data?.conversation?.id || data?.id;
      if (forkedId) {
        await openConversation(forkedId);
      }
      toast("Chat forked");
    } catch (error) {
      toast(error?.message || "Couldn't fork chat", { tone: "error" });
    }
  });
  addItem("file", "Export as Markdown", async () => {
    closePopover({ restoreFocus: false });
    try {
      const data = await api.conversation(conversation.id, { warm: false });
      const exported = data?.conversation ?? conversation;
      const markdown = conversationMarkdown(exported, data?.messages ?? []);
      const url = URL.createObjectURL(new Blob([markdown], { type: "text/markdown;charset=utf-8" }));
      const link = el("a", { href: url, download: exportFilename(exported.title) });
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) {
      toast(error?.message || "Couldn't export that chat", { tone: "error" });
    }
  });
  addItem("sparkles", "Compact context", async () => {
    closePopover({ restoreFocus: false });
    try {
      await api.compactConversation(conversation.id);
      if (state.conversationId === conversation.id) {
        await openConversation(conversation.id, { silent: true });
      }
      toast("Context compacted");
    } catch (error) {
      toast(error?.message || "Couldn't compact context", { tone: "error" });
    }
  });
  menu.append(el("div", { class: "menu-sep" }));
  addItem(
    "trash",
    "Delete",
    () => showDeleteConfirm(menu, conversation),
    " menu-danger",
  );
  menu.addEventListener("keydown", moveMenuFocus);

  openPopover({
    anchor,
    content: menu,
    align: "end",
    label: "Chat options",
    onClose: () => row.classList.remove("is-menu-open"),
  });
}

function showDeleteConfirm(menu, conversation) {
  const cancel = el("button", { class: "btn btn-ghost btn-compact", type: "button", text: "Cancel" });
  const confirm = el("button", {
    class: "btn btn-primary btn-compact",
    type: "button",
    text: "Delete",
  });
  menu.replaceChildren(
    el("div", { class: "confirm-row" }, [
      el("div", {
        class: "confirm-text",
        text: `Delete “${conversation.title || "this chat"}”?`,
      }),
      el("div", { class: "confirm-actions" }, [cancel, confirm]),
    ]),
  );
  cancel.addEventListener("click", () => closePopover());
  confirm.addEventListener("click", async () => {
    confirm.disabled = true;
    cancel.disabled = true;
    await deleteConversation(conversation);
  });
  cancel.focus({ preventScroll: true });
}

async function togglePin(conversation) {
  try {
    const data = await api.patchConversation(conversation.id, { pinned: !conversation.pinned });
    if (data?.conversation) Object.assign(conversation, data.conversation);
    else conversation.pinned = !conversation.pinned;
    await refreshConversations({ silent: true });
  } catch (error) {
    toast(error?.message || "Couldn't update chat", { tone: "error" });
  }
}

async function deleteConversation(conversation) {
  try {
    if (backgroundStreams.has(conversation.id)) {
      backgroundStreams.get(conversation.id)?.controller?.abort();
      backgroundStreams.delete(conversation.id);
    }
    await api.deleteConversation(conversation.id);
    closePopover();
    state.conversations = state.conversations.filter((entry) => entry.id !== conversation.id);
    drafts.delete(conversation.id);
    if (state.conversationId === conversation.id) {
      els.input.value = "";
      switchDraft(null);
      setHistoryMode(false);
      state.conversationId = null;
      state.conversation = null;
      localStorage.removeItem(STORAGE.conversation);
      chatView.reset();
      updateContext(null);
    }
    renderSidebar();
    updateComposerState();
    toast("Chat deleted");
    refreshConversations({ silent: true });
  } catch (error) {
    toast(error?.message || "Couldn't delete chat", { tone: "error" });
  }
}

async function commitRename(conversation, rawValue) {
  const title = String(rawValue || "").trim();
  renamingId = null;
  if (!title || title === conversation.title) {
    renderSidebar();
    return;
  }
  try {
    const data = await api.patchConversation(conversation.id, { title });
    conversation.title = data?.conversation?.title || title;
    if (state.conversation?.id === conversation.id) state.conversation.title = conversation.title;
    renderSidebar();
  } catch (error) {
    renderSidebar();
    toast(error?.message || "Couldn't rename chat", { tone: "error" });
  }
}

async function refreshConversations({ silent = true } = {}) {
  try {
    const data = await api.conversations();
    state.conversations = Array.isArray(data.conversations) ? data.conversations : [];
    renderSidebar();
  } catch (error) {
    if (!silent) toast(error?.message || "Couldn't load chats", { tone: "error" });
  }
}

function scheduleConversationRefresh() {
  window.clearTimeout(conversationRefreshTimer);
  conversationRefreshTimer = window.setTimeout(() => {
    refreshConversations({ silent: true });
  }, 250);
}

function updateConversationTitle(id, title) {
  const conversation = state.conversations.find((entry) => entry.id === id);
  if (conversation) {
    conversation.title = title;
    conversation.updated_at = new Date().toISOString();
  }
  if (state.conversation?.id === id) state.conversation.title = title;
  renderSidebar();
}

/* -------------------------------------------------------------------------- */
/* Conversations                                                              */
/* -------------------------------------------------------------------------- */

function detachCurrentStream() {
  if (!state.streaming || !currentStream) return;
  currentStream.isForeground = false;
  const cid = currentStream.conversationId || state.conversationId;
  if (cid) {
    const conv = state.conversations.find((c) => c.id === cid);
    const title = conv?.title || state.conversation?.title || "Chat";
    backgroundStreams.set(cid, {
      controller: currentStream.controller,
      title,
      status: "running",
      needsApproval: false,
    });
  }
  state.streaming = false;
  state.controller = null;
  setStreamingUI(false);
  renderSidebar();
}

// Drafts are tab-local and never written to disk. A private new draft keeps its switch.
const drafts = new Map();
let navigation;
let historyMode = false;
function switchDraft(next) {
  const id = state.conversationId;
  if (id === next) return;
  if (els.input.value) drafts.set(id, { text: els.input.value, private: state.privateNext });
  else drafts.delete(id);
  const saved = drafts.get(next);
  drafts.delete(next);
  if (!next) state.privateNext = Boolean(saved?.private);
  els.input.value = saved?.text || "";
  els.input.dispatchEvent(new Event("input", { bubbles: true }));
}

function setHistoryMode(earlier) {
  historyMode = earlier;
  $("#thread-latest").hidden = !earlier;
  $("#dock").hidden = earlier;
}

function focusMessage(hit) {
  els.chat.querySelector(".is-target")?.classList.remove("is-target");
  hit.classList.add("is-target");
  hit.tabIndex = -1;
  hit.focus({ preventScroll: true });
  hit.scrollIntoView({ block: "center" });
}

function renderOutline(atEnd = true) {
  const outline = $("#thread-outline");
  const questions = $$(".msg-user", els.chat);
  outline.replaceChildren();
  outline.hidden = questions.length < 2;
  if (outline.hidden) return;
  const list = el("div", { class: "outline-list" });
  for (const question of questions) {
    const label = question.querySelector(".bubble")?.textContent || "Attachment";
    list.append(el("button", { type: "button", text: label.slice(0, 140), title: label.slice(0, 250),
      on: { click: () => focusMessage(question) } }));
  }
  outline.append(el("h2", { text: "On this page" }), list);
  if (atEnd) list.scrollTop = list.scrollHeight;
}

function displayPage(data, target) {
  const { older, newer } = data.page || {};
  setHistoryMode(Boolean(newer));
  const conversation = data.conversation;
  // A later summary can give away the outcome when reading an earlier exchange.
  $("#main").classList.remove("is-desk-home");
  $("#workbench-inspector").hidden = false;
  chatView.renderConversation(data.messages, newer ? { ...conversation, summary: null } : conversation);
  function movePage(cursor, text) {
    return el("button", { type: "button", class: "history-page", text,
      on: { click: () => openConversation(conversation.id, { cursor }) } });
  }
  if (older) els.chat.prepend(movePage(older, "Earlier messages"));
  if (newer) els.chat.append(movePage(newer, "Newer messages"));
  renderOutline(!target);
  if (target) {
    const hit = els.chat.querySelector(`[data-seq="${Number(target)}"]`);
    if (hit) focusMessage(hit);
  } else if (!newer) chatView.scrollToBottom();
  else els.transcript.scrollTop = 0;
}

async function openConversation(id, { silent = false, target, cursor } = {}) {
  if (!id) return false;
  navigation?.abort();
  const same = id === state.conversationId;
  if (same && !cursor && !target && !historyMode) {
    closeDrawer();
    focusComposerSoon();
    return true;
  }
  if (same && state.streaming) {
    toast("Wait for the reply to finish before jumping through this chat.");
    return false;
  }
  navigation = new AbortController();
  const { signal } = navigation;
  try {
    const data = await api.conversation(id, { window: target || cursor || "latest", warm: !same && !target, signal });
    if (signal.aborted) return false;
    if (state.streaming) detachCurrentStream();
    if (!same) {
      switchDraft(id);
      attachmentsUI.clear();
    }
    state.conversationId = id;
    state.conversation = data.conversation || null;
    $("#ins-ram-fit").textContent = (state.conversation?.workspace || state.workspace || "").replace(/^\/home\/[^/]+(?=\/|$)/, "~");
    localStorage.setItem(STORAGE.conversation, id);
    renderSidebar();
    displayPage(data, target);
    renderPrivateToggle();
    if (!historyMode) offerRetryIfUnanswered(id, data);
    updateContext(data.context);
    updateComposerState();
    setStreamingUI(backgroundStreams.has(id));
    safeCopy?.refresh();
    showFiles.refresh();
    watchReadiness();
    closeDrawer();
    if (!silent && !target && !historyMode) focusComposerSoon();
    return true;
  } catch (error) {
    if (signal.aborted) return false;
    if (!silent) toast(error?.message || "Couldn’t open that chat.", { tone: "error" });
    return false;
  }
}

async function branchFromReply(button) {
  const id = state.conversationId;
  if (!$("#safecopy-strip").hidden && !window.confirm("This branch copies the conversation only. The safe copy and its changes stay in the original chat. Continue?")) return;
  button.disabled = true;
  try {
    const data = await api.branchReply(id, button.dataset.messageId);
    await refreshConversations();
    if (state.conversationId === id && button.isConnected) await openConversation(data.conversation.id);
    toast("Created a branch. The original chat is unchanged.");
  } catch (error) {
    toast(error.message || "Couldn’t create a branch.", { tone: "error" });
  } finally {
    button.disabled = false;
  }
}

// Re-reads the open chat's messages, for the note a safe copy apply or undo adds to the chat.
async function reloadCurrentChat() {
  const id = state.conversationId;
  if (!id) return;
  try {
    const data = await api.conversation(id, { window: "latest" });
    if (state.conversationId === id && !historyMode && !state.streaming) displayPage(data);
  } catch {
    /* the next time the chat opens it shows the note */
  }
}

// The chat's last message never got a reply (the app quit, or the reply failed before any
// text): offer Retry. The server reuses that message instead of storing it a second time.
function offerRetryIfUnanswered(id, data) {
  const messages = data.messages || [];
  const last = messages[messages.length - 1];
  if (!last || last.role !== "user" || data.busy || backgroundStreams.has(id)) return;
  if ((last.content || "").startsWith("[Steering note")) return;
  const attachments = (last.meta?.attachments || []).map(({ path, name }) => ({ path, name }));
  state.lastSend = { text: last.content || "", attachments };
  chatView.showError("This message has no reply yet.", { retry: true });
}

function showEmptyState() {
  attachmentsUI.clear();
  state.conversationId = null;
  safeCopy?.refresh();
  showFiles.refresh();
  state.conversation = null;
  renderPrivateToggle();
  chatView.reset();
  renderSidebar();
  updateContext(null);
  updateComposerState();
}

function newChat() {
  navigation?.abort();
  setHistoryMode(false);
  switchDraft(null);
  if (state.streaming) {
    detachCurrentStream();
  }
  attachmentsUI.clear();
  state.conversationId = null;
  state.conversation = null;
  safeCopy?.refresh();
  showFiles.refresh();
  renderPrivateToggle();
  localStorage.removeItem(STORAGE.conversation);
  chatView.reset();
  renderSidebar();
  updateContext(null);
  updateComposerState();
  setStreamingUI(false);
  closeDrawer();
  focusComposerSoon();
}

/* -------------------------------------------------------------------------- */
/* Composer                                                                   */
/* -------------------------------------------------------------------------- */

function composerReady() {
  return !state.unreachable && (Boolean(state.mind?.usable) || (state.engineOk && state.models.length > 0));
}

function updateComposerState() {
  const ready = composerReady();
  els.composer.classList.toggle("is-disabled", !ready);
  els.input.disabled = !ready;
  els.agentToggle.disabled = !state.settings || Boolean(state.settings.simple_mode);
  els.simpleModeToggle.disabled = !state.settings;

  let hint = "";
  if (state.unreachable) hint = "Can't reach the Kiwibro server. Is it running?";
  else if (!state.engineOk && !state.mind?.usable) hint = state.engineMode === "attached" ? "The model server isn't reachable. Check Settings → Models." : "No engine yet. Open Models to install it.";
  else if (!state.models.length && !state.mind?.usable) hint = "No models yet. Open Models to download one.";

  els.dockHint.hidden = !hint;
  if (hint) els.dockHintText.textContent = hint;
  updateSendEnabled();
}

function updateSendEnabled() {
  // While a reply runs, sending steers it (see sendMessage) — keep Enter enabled.
  els.sendBtn.disabled =
    !composerReady() || attachmentsUI.busy() || !(els.input.value.trim() || attachmentsUI.count());
  els.contextRing.classList.toggle("is-idle", !state.conversationId);
}

function autosize() {
  els.input.style.height = "auto";
  const height = Math.min(els.input.scrollHeight, 200);
  els.input.style.height = `${Math.max(46, height)}px`;
}

function focusComposerSoon() {
  if (mobileQuery.matches) return;
  window.requestAnimationFrame(() => {
    if (document.querySelector("dialog[open]")) return;
    els.input.focus({ preventScroll: true });
  });
}

let creatingChat = null;

/**
 * The open chat, or a new one made now. A new chat is made when something needs its folder
 * before the first message: a folder picked on the new-chat screen, or a file attached.
 */
function ensureConversation() {
  if (state.conversationId) return Promise.resolve(state.conversationId);
  creatingChat ||= (async () => {
    const picked = showFiles.pending();
    const data = await api.createConversation({
      workspace: picked?.path,
      private: state.privateNext || undefined,
      model: state.currentModel || undefined,
    });
    const conversation = data.conversation || data;
    if (picked?.temp) await api.workspaceSet({ conversation_id: conversation.id, temp: true });
    state.conversationId = conversation.id;
    state.conversation = conversation;
    state.freshChat = conversation.id; // the sidebar lists it once its first message is sent
    showFiles.forgetPick();
    showFiles.refresh();
    safeCopy?.refresh();
    return conversation.id;
  })().finally(() => {
    creatingChat = null;
  });
  return creatingChat;
}

async function sendMessage(rawText, { echo = true, attachments = null } = {}) {
  if (historyMode) return;
  navigation?.abort();
  const text = String(rawText || "").trim();
  if (!text && !attachments?.length && !attachmentsUI.count()) return;
  if (
    state.conversationId &&
    (state.streaming || backgroundStreams.has(state.conversationId))
  ) {
    // Sending while a reply runs steers it instead of queueing a new turn.
    if (!text) return; // files wait for the next turn
    try {
      await api.steerChat(state.conversationId, text);
      els.input.value = "";
      autosize();
      toast("Steering note queued — it applies at the next step");
    } catch (error) {
      toast(error?.message || "Couldn't queue the steering note", { tone: "error" });
    }
    return;
  }
  if (state.streaming) return;
  if (state.conversationId && backgroundStreams.has(state.conversationId)) {
    toast("This chat is already replying", { tone: "error" });
    return;
  }
  if (!composerReady()) {
    toastNotReady();
    return;
  }

  if (attachmentsUI.busy()) {
    toast("Wait for the upload to finish", { tone: "error", iconName: "alert" });
    return;
  }
  if (!state.conversationId && showFiles.pending()) {
    try {
      await ensureConversation();
    } catch (error) {
      toast(error?.message || "Couldn't start the chat", { tone: "error", iconName: "alert" });
      return;
    }
  }
  const files = attachments || attachmentsUI.take();
  if (echo) {
    chatView.beginUser(text || files.map((file) => file.name).join(", "), files);
    renderOutline();
  }
  else chatView.beginTurn();
  state.streaming = true;
  state.lastSend = { text, attachments: files };
  els.input.value = "";
  autosize();
  setStreamingUI(true);
  announce("Kiwibro is replying");

  const controller = new AbortController();
  state.controller = controller;
  let sawDone = false;

  const activeStream = {
    conversationId: state.conversationId,
    controller,
    isForeground: true,
  };
  currentStream = activeStream;

  try {
    const response = await api.chat(
      {
        conversation_id: state.conversationId,
        message: text,
        model: state.currentModel || undefined,
        attachments: files.length ? files : undefined,
        private: !state.conversationId && state.privateNext ? true : undefined,
      },
      { signal: controller.signal },
    );
    if (!response.ok) throw await chatError(response);
    await consumeSSE(response, (event, data) => {
      if (event === "done") sawDone = true;
      if (activeStream.isForeground) {
        handleStreamEvent(event, data, activeStream);
      } else {
        handleBackgroundStreamEvent(activeStream, event, data);
      }
    });
    if (!sawDone && activeStream.isForeground) chatView.finishDone({ aborted: false });
  } catch (error) {
    if (activeStream.isForeground) {
      if (error?.name === "AbortError" || controller.signal.aborted) {
        chatView.finishDone({ aborted: true });
      } else {
        if (error?.code === "busy") {
          toast("This chat is already replying", { tone: "error" });
          chatView.finishDone({ aborted: false });
        } else {
          chatView.showError(error?.message || "Something went wrong. Try again.", { retry: true });
        }
      }
    } else {
      if (error?.name !== "AbortError" && !controller.signal.aborted) {
        const bgTitle = backgroundStreams.get(activeStream.conversationId)?.title || "Chat";
        if (error?.code === "busy") {
          toast(`“${bgTitle}” is already replying`, { tone: "error" });
        } else {
          toast(error?.message || `Error in “${bgTitle}”`, { tone: "error" });
        }
      }
    }
  } finally {
    const cid = activeStream.conversationId;
    if (cid) {
      backgroundStreams.delete(cid);
    }
    if (activeStream.isForeground) {
      state.streaming = false;
      state.controller = null;
      setStreamingUI(false);
      scheduleConversationRefresh();
      if (sawDone) {
        announce("Reply complete");
        // Memory extraction runs after done and may not emit an event.
        scheduleMemoryRefresh();
      }
    } else {
      if (state.conversationId && state.conversationId === cid) {
        api.conversation(cid, { window: "latest" }).then((data) => {
          if (state.conversationId === cid && !state.streaming) {
            if (!historyMode) displayPage(data);
            updateContext(data.context);
            setStreamingUI(false);
          }
        }).catch(() => {});
      }
      renderSidebar();
      scheduleConversationRefresh();
      if (sawDone) scheduleMemoryRefresh();
    }
    if (currentStream === activeStream) {
      currentStream = null;
    }
  }
}

function handleStreamEvent(event, data, activeStream) {
  switch (event) {
    case "meta": {
      const isNew = !state.conversationId || state.freshChat === data.conversation_id;
      state.freshChat = null;
      if (data.conversation_id) {
        state.conversationId = data.conversation_id;
        if (activeStream) activeStream.conversationId = data.conversation_id;
        localStorage.setItem(STORAGE.conversation, data.conversation_id);
      }
      if (data.model) {
        state.currentModel = data.model;
        renderHeaderModel();
      }
      if (data.context) updateContext(data.context);
      if (isNew) {
        state.conversations.unshift({
          id: data.conversation_id,
          title: data.title || "New chat",
          model: data.model || state.currentModel,
          pinned: false,
          private: state.privateNext,
          message_count: 1,
          updated_at: new Date().toISOString(),
        });
        renderSidebar();
        refreshConversations({ silent: true });
      }
      updateSendEnabled();
      break;
    }
    case "status": {
      const label = data.label || PHASE_LABELS[data.phase] || "";
      if (label) {
        chatView.setStatus(label);
        window.KiwiSensePanel?.setStreaming(true, null, label);
      }
      break;
    }
    case "sense": {
      const trace = data?.trace || data;
      if (trace) {
        chatView.setSense?.(trace);
        window.KiwiSensePanel?.setStreaming(true, trace, data?.status || "");
      }
      break;
    }
    case "delta":
      if (typeof data.text === "string" && data.text) chatView.appendDelta(data.text);
      break;
    case "reasoning":
      if (typeof data.text === "string" && data.text) chatView.appendReasoning(data.text);
      break;
    case "rewrite":
      if (typeof data.text === "string") chatView.rewriteText(data.text, data.reasoning || "");
      break;
    case "retract":
      if (typeof data.text === "string") chatView.retractText(data.text, data.now === true);
      break;
    case "tool_call":
      chatView.addToolCall(data);
      window.KiwiSensePanel?.setStreaming(true, null, `Running ${data?.name || "tool"}`);
      break;
    case "tool_result":
      chatView.addToolResult(data);
      break;
    case "approval":
      chatView.addApproval(data);
      window.KiwiSensePanel?.setStreaming(true, null, "Waiting for approval");
      break;
    case "context":
      updateContext(data);
      if (data.compacted) chatView.addContextChip();
      break;
    case "brain":
      chatView.setBrain(brainLine(data));
      break;
    case "steering":
      chatView.addSteeringChip?.(data.text || "");
      break;
    case "plan":
      chatView.setPlan?.(data.steps);
      break;
    case "memory": {
      const added = Number(data.added) || 0;
      const removed = Number(data.removed) || 0;
      if (added || removed || data.updated) {
        state.memoriesCount = Math.max(0, state.memoriesCount + added - removed);
        renderMemoryCounts();
        chatView.addMemoryChip(data);
        memorySheet?.refreshIfOpen();
      }
      break;
    }
    case "title":
      if (data.id && data.title) updateConversationTitle(data.id, data.title);
      break;
    case "done":
      window.KiwiSensePanel?.setStreaming(false);
      chatView.finishDone({
        messageId: data.message_id,
        aborted: Boolean(data.aborted),
        steered: Array.isArray(data.inference?.steered) ? data.inference.steered : [],
        acted: data.inference?.acted_instead || "",
        shownFiles: Array.isArray(data.shown_files) ? data.shown_files : [],
      });
      inferenceUI.onDone(data);
      scheduleConversationRefresh();
      safeCopy?.refresh();
      showFiles.refresh();
      break;
    case "error":
      window.KiwiSensePanel?.setStreaming(false);
      chatView.showError(data.message || "Something went wrong. Try again.", { retry: true });
      if (data.code === "busy") toast("This chat is already replying", { tone: "error" });
      break;
    default:
      break;
  }
}

function handleBackgroundStreamEvent(activeStream, event, data) {
  let cid = activeStream.conversationId;
  const bg = cid ? backgroundStreams.get(cid) : null;
  const title = bg?.title || "Chat";

  switch (event) {
    case "meta":
      if (data.conversation_id) {
        activeStream.conversationId = data.conversation_id;
        cid = data.conversation_id;
        if (!backgroundStreams.has(data.conversation_id)) {
          backgroundStreams.set(data.conversation_id, {
            controller: activeStream.controller,
            title: data.title || "New chat",
            status: "running",
            needsApproval: false,
          });
          renderSidebar();
        }
      }
      if (data.title && cid) {
        updateConversationTitle(cid, data.title);
        if (bg) bg.title = data.title;
      }
      break;
    case "status":
      if (bg) bg.status = data.label || PHASE_LABELS[data.phase] || "running";
      break;
    case "title":
      if (data.id && data.title) {
        updateConversationTitle(data.id, data.title);
        if (bg) bg.title = data.title;
      }
      break;
    case "approval":
      if (bg) bg.needsApproval = true;
      toast(`Approval needed in “${title}”`, { tone: "info" });
      renderSidebar();
      break;
    case "context":
      break;
    case "memory": {
      const added = Number(data.added) || 0;
      const removed = Number(data.removed) || 0;
      if (added || removed || data.updated) {
        state.memoriesCount = Math.max(0, state.memoriesCount + added - removed);
        renderMemoryCounts();
        memorySheet?.refreshIfOpen();
      }
      break;
    }
    case "done":
      toast(`Reply complete in “${title}”`);
      break;
    case "error":
      if (data.code === "busy") {
        toast(`“${title}” is already replying`, { tone: "error" });
      } else {
        toast(data.message || `Error in “${title}”`, { tone: "error" });
      }
      break;
    default:
      break;
  }
}

function setStreamingUI(streaming) {
  els.sendBtn.hidden = streaming;
  els.stopBtn.hidden = !streaming;
  els.input.placeholder = streaming ? "Steer this reply… (Enter applies it)" : "Ask Kiwibro…";
  updateSendEnabled();
}

function stopStreaming() {
  if (state.streaming) {
    const conversationId = state.conversationId;
    if (conversationId) api.stopChat(conversationId).catch(() => {});
    chatView.finishDone({ aborted: true });
    state.controller?.abort();
    announce("Reply stopped");
    return;
  }
  if (state.conversationId && backgroundStreams.has(state.conversationId)) {
    const bg = backgroundStreams.get(state.conversationId);
    api.stopChat(state.conversationId).catch(() => {});
    bg?.controller?.abort();
    backgroundStreams.delete(state.conversationId);
    setStreamingUI(false);
    renderSidebar();
    announce("Reply stopped");
  }
}

function toastNotReady() {
  const attached = state.engineMode === "attached";
  const message = state.engineOk ? "No model is available" : attached ? "The model server isn't reachable" : "The engine isn't installed yet";
  toast(message, { tone: "error", iconName: "alert" });
}

function retryLastSend() {
  if (state.streaming) return;
  const { text = "", attachments = [] } = state.lastSend || {};
  if (!text && !attachments.length) return;
  if (!composerReady()) {
    // Nothing can be sent yet: keep the way back instead of dropping the Retry.
    toastNotReady();
    chatView.showError("This message has no reply yet.", { retry: true });
    return;
  }
  chatView.prepareRetry();
  sendMessage(text, { echo: false, attachments });
}

function isPrivateNow() {
  if (!state.conversationId) return state.privateNext;
  const listed = state.conversations.find((entry) => entry.id === state.conversationId);
  return Boolean(state.conversation?.private ?? listed?.private);
}

function renderPrivateToggle() {
  const on = isPrivateNow();
  els.privateToggle.setAttribute("aria-checked", String(on));
  els.privateToggle.title = on
    ? "Private chat — nothing from it is remembered or shown to other chats"
    : "Make this chat private";
}

// Private: nothing from the chat goes into memory, and other chats never see it.
// A new chat takes the setting with its first message; an open chat changes at once.
async function togglePrivate() {
  const next = !isPrivateNow();
  if (!state.conversationId) {
    state.privateNext = next;
    renderPrivateToggle();
    announce(next ? "The new chat will be private" : "The new chat will not be private");
    return;
  }
  const id = state.conversationId;
  els.privateToggle.setAttribute("aria-checked", String(next));
  try {
    const data = await api.patchConversation(id, { private: next });
    if (state.conversationId === id) state.conversation = { ...(state.conversation || {}), ...(data?.conversation || {}), private: next };
    const listed = state.conversations.find((entry) => entry.id === id);
    if (listed) listed.private = next;
    renderSidebar();
    announce(next ? "This chat is private" : "This chat is no longer private");
  } catch (error) {
    toast(error?.message || "Couldn't change privacy", { tone: "error" });
  }
  renderPrivateToggle();
}

async function toggleAgent() {
  if (!state.settings || state.settings.simple_mode) return;
  const next = state.settings.agent_enabled === false;
  els.agentToggle.setAttribute("aria-checked", String(next));
  try {
    await patchSettingsAndSync({ agent_enabled: next });
    announce(next ? "Agent mode on" : "Agent mode off");
  } catch (error) {
    els.agentToggle.setAttribute("aria-checked", String(!next));
    toast(error?.message || "Couldn't change agent mode", { tone: "error" });
  }
}

/* -------------------------------------------------------------------------- */
/* Settings & memory helpers                                                  */
/* -------------------------------------------------------------------------- */

async function patchSettingsAndSync(patch) {
  const data = await api.patchSettings(patch);
  const next = data?.settings || { ...(state.settings || {}), ...patch };
  state.settings = next;
  if (data?.mind) state.mind = data.mind;
  if (!state.mind?.usable && next.model && next.model !== "none" && next.model !== "kiwimind") {
    state.currentModel = next.model;
  }
  if (data?.readiness) applyReadiness(data.readiness);
  if (data?.data_dir) state.dataDir = data.data_dir;
  if (next.workspace) state.workspace = next.workspace;
  if ("workspace" in patch || "workspace_mode" in patch) showFiles.refresh(); // the badge of a new chat follows them
  applySettingsUI();
  updateComposerState();
  if ("server_url" in patch) {
    // The address decides which engine answers: refresh what the header and composer say.
    const health = await api.health().catch(() => null);
    if (health) {
      state.health = health;
      applyEngineHealth(health);
      await refreshModels({ quiet: true });
      renderHeaderModel();
      updateComposerState();
    }
  }
  if ("kiwimind_enabled" in patch) {
    await refreshMind();
    if (!state.mind?.usable) {
      const chosen = next.model && next.model !== "none" && next.model !== "kiwimind"
        ? next.model
        : state.lastHelperId || state.models[0]?.id || null;
      if (chosen) state.currentModel = chosen;
    }
    updateComposerState();
  }
  if ("simple_mode" in patch || "kiwimind_enabled" in patch || "helper_leads" in patch) {
    renderHeaderModel();
    modelsView?.refreshIfOpen();
  }
  watchReadiness(); // prompt-shaping settings re-warm the model
  return next;
}

function applySettingsUI() {
  const agentEnabled = state.settings?.agent_enabled !== false;
  const simple = Boolean(state.settings?.simple_mode);
  document.body.classList.toggle("is-simple-mode", simple);
  els.simpleModeToggle.setAttribute("aria-checked", String(simple));
  els.agentToggle.hidden = simple;
  els.agentToggle.disabled = !state.settings || simple;
  els.agentToggle.setAttribute("aria-disabled", String(els.agentToggle.disabled));
  els.agentToggle.setAttribute("aria-checked", String(agentEnabled && !simple));
  if (!state.streaming) els.input.placeholder = "Ask Kiwibro…";
  els.agentToggle.title = simple ? "Off in Simple Mode (no computer use or web search)" : agentEnabled
    ? "Agent mode — tools and memory"
    : "Agent mode is off — tools disabled";
  inferenceUI.applySettings(state.settings);
}

async function forgetAllMemories() {
  const result = await api.forgetMemories();
  state.memoriesCount = 0;
  renderMemoryCounts();
  memorySheet?.refreshIfOpen();
  return result?.deleted;
}

// Memory is learned in the background once the chat has been quiet for ~20 s, and on a
// laptop CPU that can take a minute, so look again with growing gaps until it changes.
const MEMORY_CHECKS_MS = [4200, 25000, 50000, 90000, 150000];

function scheduleMemoryRefresh(delay = MEMORY_CHECKS_MS[0]) {
  window.clearTimeout(memoryRefreshTimer);
  const later = MEMORY_CHECKS_MS.filter((ms) => ms > delay);
  memoryRefreshTimer = window.setTimeout(async () => {
    const changed = await refreshMemoryCount({ announce: true });
    if (!changed && later.length) scheduleMemoryRefresh(later[0]);
  }, delay);
}

async function refreshMemoryCount({ announce = false } = {}) {
  if (!state.booted || state.unreachable || state.streaming) return false;
  try {
    const count = await api.memoryCount();
    if (!Number.isFinite(count) || count === state.memoriesCount) return false;
    const gained = count - state.memoriesCount;
    state.memoriesCount = count;
    renderMemoryCounts();
    memorySheet?.refreshIfOpen();
    if (announce && gained > 0) {
      toast(gained === 1 ? "Remembered something new" : `Remembered ${gained} new things`, { iconName: "bookmark" });
    }
    return true;
  } catch {
    /* memory extraction is best-effort; stay quiet */
    return false;
  }
}

function renderMemoryCounts() {
  const count = state.memoriesCount;
  els.sidebarMemoryCount.textContent = count > 0 ? String(count) : "";
  els.placeNotesCount.textContent = state.notesCount > 0 ? String(state.notesCount) : "";
}

function updateContext(context) {
  const used = Number(context?.used) || 0;
  const budget = Number(context?.budget) || 0;
  let percent = Number(context?.percent);
  if (!Number.isFinite(percent)) percent = budget > 0 ? (used / budget) * 100 : 0;
  percent = Math.min(100, Math.max(0, percent));
  els.contextText.textContent = percent >= 1 ? `${Math.round(percent)}% context` : "Context";
  els.contextRing.dataset.level = percent >= 80 ? "high" : percent >= 55 ? "medium" : "low";
  els.contextRing.classList.toggle("is-idle", !state.conversationId);
  const description = budget
    ? `Context ${Math.round(percent)}% used — ${formatTokens(used)} of ${formatTokens(budget)} tokens`
    : `Context ${Math.round(percent)}% used`;
  els.contextRing.title = description;
  els.contextRing.setAttribute("aria-label", description);
  inferenceUI.setContext({ used, budget, percent });
}

/* -------------------------------------------------------------------------- */
/* Sidebar drawer / collapse                                                  */
/* -------------------------------------------------------------------------- */

function isMobile() {
  return mobileQuery.matches;
}

function setDrawer(open) {
  state.drawerOpen = Boolean(open) && isMobile();
  els.app.dataset.drawer = state.drawerOpen ? "open" : "closed";
  els.scrim.hidden = !state.drawerOpen;
  els.sidebarToggle.setAttribute("aria-expanded", String(state.drawerOpen));
  if (state.drawerOpen) {
    window.requestAnimationFrame(() => {
      els.sidebar.querySelector(".new-chat")?.focus({ preventScroll: true });
    });
  } else if (document.activeElement === els.sidebarToggle) {
    els.sidebarToggle.focus({ preventScroll: true });
  }
}

function closeDrawer() {
  if (state.drawerOpen) setDrawer(false);
}

function toggleSidebar() {
  if (isMobile()) {
    setDrawer(!state.drawerOpen);
    return;
  }
  const hidden = els.app.dataset.sidebar === "hidden";
  const next = hidden ? "shown" : "hidden";
  els.app.dataset.sidebar = next;
  localStorage.setItem(STORAGE.sidebar, next);
  els.sidebarToggle.setAttribute("aria-expanded", String(next !== "hidden"));
}

function applyViewport() {
  if (isMobile()) {
    els.app.dataset.sidebar = "shown";
    setDrawer(false);
    els.sidebarToggle.setAttribute("aria-expanded", "false");
  } else {
    state.drawerOpen = false;
    els.app.dataset.drawer = "closed";
    els.scrim.hidden = true;
    const preference = localStorage.getItem(STORAGE.sidebar) || "shown";
    els.app.dataset.sidebar = preference;
    els.sidebarToggle.setAttribute("aria-expanded", String(preference !== "hidden"));
  }
}

/* -------------------------------------------------------------------------- */
/* Health                                                                     */
/* -------------------------------------------------------------------------- */

async function reconnect() {
  els.dockRetry.disabled = true;
  try {
    if (state.unreachable) {
      await boot();
      return;
    }
    const health = await api.health();
    state.health = health;
    applyEngineHealth(health);
    if (state.engineOk) await refreshModels({ quiet: true });
    renderHeaderModel();
    updateComposerState();
    if (state.engineOk) toast(state.engineMode === "attached" ? "Server connected" : "Engine ready");
  } catch (error) {
    toast(error?.message || "Still offline", { tone: "error" });
  } finally {
    els.dockRetry.disabled = false;
  }
}

/* Self-update: the server re-executes itself on new code once it is idle (and the
   launcher restarts a stale one). When the page assets changed, reload onto them,
   keeping an unsent draft; a backend-only update needs no reload. */
const RELOAD_DRAFT_KEY = "kiwibro.reloadDraft";
let uiVersion = null;

async function checkForUpdate() {
  if (IS_MOCK || document.hidden || !state.booted) return;
  let info;
  try {
    info = await api.version();
  } catch {
    return; // restarting or offline: the next poll sees the new version
  }
  const next = info?.ui_version;
  if (!next) return;
  if (!uiVersion) {
    uiVersion = next;
    return;
  }
  if (next === uiVersion || state.streaming) return;
  try {
    if (els.input.value.trim()) sessionStorage.setItem(RELOAD_DRAFT_KEY, els.input.value);
  } catch {
    /* storage blocked: reload anyway */
  }
  window.location.reload();
}

function restoreReloadDraft() {
  let draft = null;
  try {
    draft = sessionStorage.getItem(RELOAD_DRAFT_KEY);
    sessionStorage.removeItem(RELOAD_DRAFT_KEY);
  } catch {
    return;
  }
  if (!draft || els.input.value) return;
  els.input.value = draft;
  autosize();
  updateSendEnabled();
}

async function maybeCheckHealth() {
  if (!state.booted || state.unreachable || state.streaming) return;
  if (Date.now() - healthCheckAt < 15_000) return;
  healthCheckAt = Date.now();
  try {
    const health = await api.health();
    const wasOnline = state.engineOk;
    state.health = health;
    applyEngineHealth(health);
    if (state.engineOk !== wasOnline) {
      if (state.engineOk) await refreshModels({ quiet: true });
      renderHeaderModel();
      updateComposerState();
      if (state.engineOk) toast(state.engineMode === "attached" ? "Server connected" : "Engine ready");
    }
    refreshMemoryCount();
  } catch {
    /* offline: keep the calm hint */
  }
}

// The header's "Offline" note follows /health (online: false when this computer has no internet).
async function refreshOnlineNote() {
  if (!state.booted || state.unreachable || document.hidden) return;
  try {
    const health = await api.health();
    state.online = health?.online !== false;
    renderHeaderModel();
  } catch {
    /* the next check retries */
  }
}

/* -------------------------------------------------------------------------- */
/* Event wiring                                                               */
/* -------------------------------------------------------------------------- */

function initSheets() {
  memorySheet = createMemorySheet({
    dialog: els.memorySheet,
    api,
    onOpenConversation: async (id) => {
      closeSheet(els.memorySheet);
      if (!(await openConversation(id))) toast("That chat no longer exists", { tone: "error" });
    },
    onChange: (count) => {
      if (!Number.isFinite(count) || state.unreachable) return;
      state.memoriesCount = count;
      renderMemoryCounts();
    },
  });

  safeCopy = createSafeCopy({
    api,
    getConversationId: () => state.conversationId,
    openChat: (id) => openConversation(id, { silent: true }),
    reloadChat: reloadCurrentChat,
  });
  settingsSheet = createSettingsSheet({
    dialog: els.settingsSheet,
    api,
    isMock: IS_MOCK,
    safeCopy,
    actions: {
      selectModel,
      patchSettings: patchSettingsAndSync,
      forgetMemories: forgetAllMemories,
    },
  });

  modelsView = createModelsView({
    dialog: els.modelsSheet,
    api,
    getState: () => state,
    actions: {
      selectModel,
      patchSettings: patchSettingsAndSync,
      // The set of models or the engine changed: refresh what the rest of the app shows.
      modelsChanged: async () => {
        try {
          state.health = await api.health();
          applyEngineHealth(state.health);
        } catch {
          /* the next health check catches up */
        }
        await refreshModels({ quiet: true });
        updateComposerState();
      },
      openSettings: () => settingsSheet?.open(),
    },
  });

  notesView = createNotesView({
    dialog: els.notesSheet,
    api,
    onCount: (count) => {
      if (!Number.isFinite(count)) return;
      state.notesCount = count;
      renderMemoryCounts();
    },
    onOpenConversation: async (id) => {
      closeSheet(els.notesSheet);
      if (!(await openConversation(id))) toast("That chat no longer exists", { tone: "error" });
    },
  });

  howView = createHowView({ dialog: els.howSheet, getMind: () => state.mind });

  for (const dialog of [els.memorySheet, els.settingsSheet, els.modelsSheet, els.notesSheet, els.howSheet]) {
    wireDialog(dialog);
  }
}

function initComposer() {
  // Typing "/" offers the one command there is: Tab or a click completes it.
  const hint = $("#composer-hint");
  const hintFits = () => /^\/[a-z]*$/i.test(els.input.value) && "/goal".startsWith(els.input.value.toLowerCase());
  const completeCommand = () => {
    els.input.value = "/goal ";
    hint.hidden = true;
    autosize();
    updateSendEnabled();
    els.input.focus();
  };
  hint.addEventListener("mousedown", (event) => event.preventDefault());
  hint.addEventListener("click", completeCommand);

  els.input.addEventListener("input", () => {
    hint.hidden = !hintFits();
    autosize();
    updateSendEnabled();
  });

  els.input.addEventListener("keydown", (event) => {
    if (event.key === "Tab" && !event.shiftKey && !hint.hidden) {
      event.preventDefault();
      completeCommand();
      return;
    }
    if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
    event.preventDefault();
    if (!els.sendBtn.disabled) sendMessage(els.input.value);
  });

  els.composer.addEventListener("submit", (event) => {
    event.preventDefault();
    if (!els.sendBtn.disabled) sendMessage(els.input.value);
  });

  els.agentToggle.addEventListener("click", toggleAgent);
  els.simpleModeToggle.addEventListener("click", async () => {
    if (!state.settings) return;
    els.simpleModeToggle.disabled = true;
    try { await patchSettingsAndSync({ simple_mode: !state.settings.simple_mode }); }
    catch (error) { toast(error?.message || "Couldn't change Simple Mode", { tone: "error" }); }
    finally { els.simpleModeToggle.disabled = !state.settings; }
  });
  els.privateToggle.addEventListener("click", togglePrivate);
  els.stopBtn.addEventListener("click", stopStreaming);
  autosize();
}

// The sidebar filter also finds chats by what was said in them (server full-text search),
// a moment after typing stops; titles still filter instantly.
let convSearchTimer = 0;
let convSearchAbort = null;
function searchConversationText(text) {
  window.clearTimeout(convSearchTimer);
  convSearchAbort?.abort();
  const q = text.trim();
  if (q.length < 2) {
    if (state.convMatches.size) {
      state.convMatches = new Map();
      renderSidebar();
    }
    return;
  }
  convSearchTimer = window.setTimeout(async () => {
    const controller = new AbortController();
    convSearchAbort = controller;
    try {
      const data = await api.searchConversations(q, { signal: controller.signal });
      if (controller.signal.aborted || state.convFilter.trim() !== q) return;
      state.convMatches = new Map((data.matches || []).map((match) => [match.id, match]));
      renderSidebar();
    } catch (error) {
      if (error?.name !== "AbortError") state.convMatches = new Map();
    }
  }, 220);
}

function openPlace(view) {
  closeDrawer();
  view?.open();
}

function initChrome() {
  els.sidebarToggle.addEventListener("click", toggleSidebar);
  els.brandHome.addEventListener("click", newChat);
  els.newChat.addEventListener("click", newChat);
  els.convSearch?.addEventListener("input", (event) => {
    state.convFilter = event.target.value || "";
    state.convMatches.clear();
    renderSidebar();
    searchConversationText(state.convFilter);
  });
  els.convSearch?.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && els.convSearch.value) {
      event.preventDefault();
      event.stopPropagation();
      els.convSearch.value = "";
      state.convFilter = "";
      searchConversationText("");
      renderSidebar();
    }
  });
  els.memoryBtn.addEventListener("click", () => memorySheet?.open());
  els.sidebarMemory?.addEventListener("click", () => openPlace(memorySheet));
  els.settingsBtn.addEventListener("click", () => settingsSheet?.open());
  els.placeNotes.addEventListener("click", () => openPlace(notesView));
  els.placeModels.addEventListener("click", () => openPlace(modelsView));
  els.placeHow.addEventListener("click", () => openPlace(howView));
  els.heroSetup.addEventListener("click", () => setupStep()?.open());
  els.modelPill.addEventListener("click", toggleModelPopover);
  els.dockRetry.addEventListener("click", reconnect);
  els.scrim.addEventListener("click", closeDrawer);
  els.scrollBottom.addEventListener("click", () => {
    if (historyMode) openConversation(state.conversationId, { cursor: "latest" });
    else chatView.scrollToBottom({ smooth: true });
  });

  els.empty.addEventListener("click", (event) => {
    const suggestion = event.target.closest("[data-prompt]");
    if (!suggestion) return;
    sendMessage(suggestion.dataset.prompt);
  });

  mobileQuery.addEventListener("change", applyViewport);
  window.addEventListener("resize", () => {
    if (state.drawerOpen && !isMobile()) closeDrawer();
    renderHeaderModel();
  });
  window.addEventListener("focus", maybeCheckHealth);
  window.addEventListener("online", refreshOnlineNote);
  window.addEventListener("offline", refreshOnlineNote);
  window.setInterval(() => {
    if (!document.hidden) refreshOnlineNote();
  }, 30_000);
  window.addEventListener("pagehide", () => {
    if (IS_MOCK) return;
    fetch("/api/window/closing", { method: "POST", cache: "no-store", keepalive: true }).catch(() => {});
  });
  let hiddenTicks = 0;
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) {
      hiddenTicks = 0;
      maybeCheckHealth();
      checkForUpdate();
    }
  });
  window.setInterval(() => {
    // Keep Presence alive in backgrounded tabs (every 60s < STALE_S 180s) without hammering every 10s.
    if (document.hidden && ++hiddenTicks % 6 !== 0) return;
    checkForUpdate();
  }, 10_000);

  window.setInterval(() => {
    if (!document.hidden) updateRelativeTimes();
  }, 30_000);
  updateRelativeTimes();
}

function initShortcuts() {
  document.addEventListener("keydown", (event) => {
    const mod = event.ctrlKey || event.metaKey;
    if (mod && !event.altKey && event.key.toLowerCase() === "n") {
      event.preventDefault();
      newChat();
      return;
    }
    if (mod && !event.altKey && (event.key === "," || event.code === "Comma")) {
      event.preventDefault();
      settingsSheet?.open();
      return;
    }
    if (event.key !== "Escape") return;
    if (document.querySelector("dialog[open]")) return;
    if (popoverIsOpen()) {
      closePopover();
      return;
    }
    if (state.drawerOpen) {
      closeDrawer();
      return;
    }
    if (chatView.hasPendingApproval()) {
      chatView.denyPending();
      return;
    }
    if (state.streaming) stopStreaming();
  });
}

/* -------------------------------------------------------------------------- */
/* Boot                                                                       */
/* -------------------------------------------------------------------------- */

function init() {
  applyViewport();
  initSheets();
  initWorkbench({ openNote: id => notesView.open(id), openMemory: text => memorySheet.open(text) });
  initFinder({
    currentId: () => els.empty.hidden ? state.conversationId : null,
    jump: (id, target) => openConversation(id, { target }),
  });
  $("#thread-latest").onclick = () => openConversation(state.conversationId, { cursor: "latest" });
  els.chat.addEventListener("click", event => {
    const branch = event.target.closest(".branch-reply");
    if (branch) branchFromReply(branch);
  });
  initComposer();
  initChrome();
  initShortcuts();
  boot();
}

init();
