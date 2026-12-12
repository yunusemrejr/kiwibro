/**
 * The transcript: message rendering, streaming segments, tool activity,
 * approvals, reasoning, chips and error rows.
 */

import { addBranchButton } from "./history.js";
import { attachmentChips } from "./attachments.js";
import { renderMarkdown, stableMarkdownEnd } from "./markdown.js";
import { enhanceRendered, handleRichClick } from "./richblocks.js";
import { detailBlock } from "./showfiles.js";
import { renderSenseTrace } from "./sense_panel.js";
import {
  el,
  icon,
  copyText,
  toast,
  announce,
  toolLabel,
  toolIcon,
  toolSummary,
  normalizeToolCall,
  prettyArgs,
  riskLevel,
  summarizeArgs,
} from "./ui.js";

const SENSE_LABELS = {
  other_identity: "spoke as another assistant",
  adopted_user: "spoke as you",
  denial: "said it could not use a tool it has",
  unbacked_claim: "claimed an action that did not happen",
  unkept_promise: "announced a step without taking it",
  meta_leak: "talked about its instructions",
  off_topic: "answered something else",
  wrong_result: "gave a wrong number",
  loop: "went in circles",
};

const ASSISTANT_PHRASE = {
  web_search: "search the web",
  fetch_page: "fetch a web page",
  multi_search: "search the web with several queries",
  fetch_pages: "fetch several web pages",
  web_research: "research a question on the web",
  browse_page: "browse a web page",
  browser: "use the browser",
  read_file: "read a file from your workspace",
  read_files: "read files from your workspace",
  list_files: "look through your workspace",
  glob_files: "find files in your workspace",
  grep_files: "search your files",
  file_outline: "outline a file",
  git: "inspect the git repository",
  write_file: "write a file in your workspace",
  replace_in_file: "edit a file in your workspace",
  apply_patch: "patch a file in your workspace",
  file_manage: "move, copy or delete files",
  run_command: "run a shell command",
  multi_command: "run several shell commands",
  terminal_session: "use a terminal session",
  run_python: "run a Python snippet",
  run_javascript: "run a JavaScript snippet",
  system_info: "check this computer",
  disk_usage: "measure disk space",
  open_path: "open something on your desktop",
  clipboard: "use your clipboard",
  notify: "show a notification",
  screenshot: "take a screenshot",
  model_info: "list your local models",
  delegate: "ask another local model",
  describe_image: "look at an image with a vision model",
  look_at_page: "look at a page it made in a browser",
  study_file: "study a long file with a helper model",
  task_board: "update the task board",
  recall: "search memory",
  remember: "save a memory",
  calculate: "calculate an exact result",
  analyze_table: "analyze a data table",
  doc_search: "search your documents",
  doc_read: "read a document",
  doc_add: "index documents in your workspace",
  doc_list: "list your documents",
  convert_document: "convert a document to another format",
  schedule: "manage scheduled prompts",
  remote: "work on a remote server",
  workspace: "switch the working folder",
  undo_changes: "undo its recent file changes",
  component: "use a ready-made component",
};

function caretSpan() {
  const caret = document.createElement("span");
  caret.className = "stream-caret";
  caret.setAttribute("aria-hidden", "true");
  return caret;
}

function injectCaret(container) {
  const last = container.lastElementChild;
  if (!last) {
    container.append(caretSpan());
    return;
  }
  if (last.classList.contains("code-block")) {
    const code = last.querySelector("code");
    (code || last).append(caretSpan());
    return;
  }
  if (/^(P|H1|H2|H3|H4|LI|BLOCKQUOTE)$/.test(last.tagName)) {
    last.append(caretSpan());
    return;
  }
  container.append(caretSpan());
}

function truncate(value, max) {
  const text = String(value ?? "");
  return text.length > max ? `${text.slice(0, max)}\n…` : text;
}

function riskBadge(risk) {
  const level = riskLevel(risk);
  return el("span", {
    class: "risk-badge",
    "data-risk": level,
    text: `${level[0].toUpperCase()}${level.slice(1)} risk`,
  });
}

function approvalDetailRows(approval) {
  let args = approval.args;
  if (typeof args === "string") {
    try {
      args = JSON.parse(args);
    } catch {
      args = { raw: args };
    }
  }
  if (!args || typeof args !== "object") return [{ label: "Arguments", value: String(args ?? "") }];

  const rows = [];
  switch (approval.tool) {
    case "run_command":
      rows.push({ label: "Command", value: truncate(args.command, 2000), pre: true });
      if (args.cwd) rows.push({ label: "Working directory", value: args.cwd, pre: false });
      break;
    case "write_file":
      if (args.path) rows.push({ label: "Path", value: args.path, pre: false });
      if (args.content != null) {
        rows.push({ label: "Content preview", value: truncate(args.content, 1600), pre: true });
      }
      break;
    case "replace_in_file":
      if (args.path) rows.push({ label: "Path", value: args.path, pre: false });
      if (args.old != null) rows.push({ label: "Replace", value: truncate(args.old, 600), pre: true });
      if (args.new != null) rows.push({ label: "With", value: truncate(args.new, 600), pre: true });
      break;
    case "fetch_page":
      if (args.url) rows.push({ label: "URL", value: args.url, pre: false });
      break;
    case "apply_patch":
      if (args.path) rows.push({ label: "Path", value: args.path, pre: false });
      if (Array.isArray(args.edits)) {
        for (const [index, edit] of args.edits.entries()) {
          rows.push({ label: `Edit ${index + 1} — replace`, value: truncate(edit.old, 500), pre: true });
          rows.push({ label: `Edit ${index + 1} — with`, value: truncate(edit.new, 500), pre: true });
        }
      }
      break;
    case "file_manage":
      if (args.action) rows.push({ label: "Action", value: args.action, pre: false });
      if (args.path) rows.push({ label: "Path", value: args.path, pre: false });
      if (args.destination) rows.push({ label: "Destination", value: args.destination, pre: false });
      if (args.recursive) rows.push({ label: "Recursive", value: "yes", pre: false });
      break;
    case "multi_command":
      if (Array.isArray(args.commands)) {
        rows.push({ label: "Commands", value: truncate(args.commands.join("\n"), 2000), pre: true });
      }
      if (args.cwd) rows.push({ label: "Working directory", value: args.cwd, pre: false });
      break;
    case "terminal_session":
      if (args.action) rows.push({ label: "Action", value: args.action, pre: false });
      if (args.command) rows.push({ label: "Command", value: truncate(args.command, 1000), pre: true });
      if (args.session_id) rows.push({ label: "Session", value: args.session_id, pre: false });
      if (args.input) rows.push({ label: "Input", value: truncate(args.input, 500), pre: true });
      break;
    case "run_python":
    case "run_javascript":
      if (args.code != null) rows.push({ label: "Code", value: truncate(args.code, 2000), pre: true });
      break;
    case "open_path":
      if (args.target) rows.push({ label: "Open", value: args.target, pre: false });
      break;
    case "clipboard":
      rows.push({ label: "Action", value: args.action || "", pre: false });
      if (args.text != null) rows.push({ label: "Text", value: truncate(args.text, 800), pre: true });
      break;
    case "screenshot":
      if (args.filename) rows.push({ label: "Save as", value: args.filename, pre: false });
      break;
    case "remember":
      if (args.content) rows.push({ label: "Memory", value: args.content, pre: false });
      break;
    default:
      rows.push({ label: "Arguments", value: prettyArgs(args), pre: true });
  }
  return rows;
}

function approvalTargetLabel(approval) {
  let args = approval.args;
  if (typeof args === "string") {
    try {
      args = JSON.parse(args);
    } catch {
      return "";
    }
  }
  if (!args || typeof args !== "object") return "";
  const raw = args.path ?? args.url ?? args.target ?? args.filename ?? args.cwd;
  return typeof raw === "string" ? raw : raw != null ? String(raw) : "";
}

function buildApprovalCard(approval, resolve, trail = null) {
  const tool = approval.tool || "tool";
  // The safety level (when present) grades this specific call, not just the tool.
  const level = riskLevel(approval.level || approval.risk);
  const summary = approval.summary || summarizeArgs(approval.args) || "";
  const target = approvalTargetLabel(approval);
  const reasons = Array.isArray(approval.reasons) ? approval.reasons.filter(Boolean) : [];
  const allRows = approvalDetailRows(approval);
  const previewRows = allRows.filter((row) => row.pre);
  const extraRows = allRows.filter((row) => !row.pre && row.value && row.value !== target);

  // Deduplicate redundant reasons that merely restate the target path already shown in the header.
  const usefulReasons = reasons.filter((text) => {
    if (!target) return true;
    const lower = String(text).toLowerCase();
    return !(lower.includes(target.toLowerCase()) && lower.startsWith("writes "));
  });

  let more = null;
  let detail = null;
  if (extraRows.length) {
    more = el(
      "button",
      { class: "approval-more", type: "button", "aria-expanded": "false" },
      [icon("chevron-right"), el("span", { text: "Details" })],
    );
    detail = el("div", { class: "approval-detail", hidden: true });
    for (const row of extraRows) {
      detail.append(
        el("div", {}, [
          el("div", { class: "detail-label", text: row.label }),
          el("div", { class: "detail-value", text: row.value }),
        ]),
      );
    }
    more.addEventListener("click", () => {
      const expanded = more.getAttribute("aria-expanded") === "true";
      more.setAttribute("aria-expanded", String(!expanded));
      detail.hidden = expanded;
    });
  }

  const previewNodes = previewRows.map((row) =>
    el("pre", { class: "approval-preview-code", "aria-label": row.label, text: row.value }),
  );

  const allow = el("button", { class: "btn btn-primary", type: "button", text: "Allow" });
  // Automatic mode: "always" lasts for this chat; Manual mode: it sets the tool to Auto.
  const chatScope = approval.always_scope === "chat";
  const always = el(
    "button",
    {
      class: "btn btn-ghost",
      type: "button",
      title: chatScope
        ? `Allow ${toolLabel(tool).toLowerCase()} for the rest of this chat`
        : `Always allow ${toolLabel(tool).toLowerCase()} without asking`,
      text: chatScope ? "Allow in this chat" : "Always",
    },
  );
  const deny = el("button", { class: "btn btn-deny", type: "button", text: "Deny" });

  const card = el(
    "div",
    {
      class: "approval",
      "data-risk": level,
      role: "group",
      "aria-label": `Approval required: ${toolLabel(tool)}`,
    },
    [
      el("div", { class: "approval-head" }, [
        el("span", { class: "approval-tool-icon" }, [icon(toolIcon(tool))]),
        el("div", { class: "approval-title" }, [
          el("span", { class: "approval-name", text: toolLabel(tool) }),
          target
            ? el("code", { class: "approval-target", text: target })
            : summary
              ? el("span", { class: "approval-sub", text: summary })
              : null,
        ]),
        riskBadge(level),
      ]),
      !previewNodes.length && summary && summary !== target
        ? el("div", { class: "approval-summary", text: summary })
        : null,
      ...previewNodes,
      usefulReasons.length
        ? el(
            "ul",
            { class: "approval-reasons", "aria-label": "Why Kiwibro is asking" },
            usefulReasons.map((text) => el("li", { text })),
          )
        : null,
      more,
      detail,
      // A step that can destroy data is approved one at a time: no "always" for it.
      el("div", { class: "approval-actions" }, approval.can_always === false ? [deny, allow] : [deny, always, allow]),
    ],
  );

  const setBusy = (busy) => {
    for (const button of [allow, always, deny, more]) {
      if (button) button.disabled = busy;
    }
    card.setAttribute("aria-busy", String(busy));
  };

  const markResolved = (decision, note) => {
    if (card.classList.contains("is-resolved")) return;
    card.classList.add("is-resolved");
    card.classList.toggle("is-approved", decision !== "deny");
    card.classList.toggle("is-denied", decision === "deny");
    card.querySelector(".approval-actions")?.remove();
    const approved = decision !== "deny";
    const label =
      note ||
      (decision === "allow"
        ? "Allowed"
        : decision === "always"
          ? chatScope ? "Allowed in this chat" : "Always allowed"
          : "Denied");
    if (trail) {
      // The answer belongs to the call's own row in the trail: the card steps aside.
      const hadFocus = card.contains(document.activeElement);
      if (trail.node) trail.node.hidden = false;
      trail.setOutcome(label, approved);
      card.remove();
      if (hadFocus) trail.focus();
      announce(approved ? "Tool call approved" : "Tool call denied");
      return;
    }
    card.append(
      el("div", { class: "approval-resolved" }, [
        icon(approved ? "check" : "ban"),
        el("span", { text: label }),
      ]),
    );
    if (approved) announce("Tool call approved");
    else announce("Tool call denied");
  };

  let settled = false;
  const choose = async (decision) => {
    if (settled) return;
    settled = true;
    setBusy(true);
    try {
      await resolve(decision);
      markResolved(decision);
    } catch (error) {
      settled = false;
      setBusy(false);
      if (error?.status === 404) {
        markResolved("deny", "Request expired");
        toast("That approval expired", { tone: "error" });
      } else {
        toast(error?.message || "Could not send the decision", { tone: "error" });
      }
    }
  };

  allow.addEventListener("click", () => choose("allow"));
  always.addEventListener("click", () => choose("always"));
  deny.addEventListener("click", () => choose("deny"));

  return {
    node: card,
    markResolved,
    expire() {
      if (!card.classList.contains("is-resolved")) markResolved("deny", "Expired");
      settled = true;
    },
  };
}

// The folder and file buttons (showfiles.js); set by createChatView.
let showFiles = null;

function createToolRow(entry) {
  const name = entry.name || "tool";
  const args = entry.args;
  const summary = summarizeArgs(args, "");
  const row = el("button", { class: "tool-row", type: "button", "aria-expanded": "false" }, [
    el("span", { class: "tool-icon" }, [icon(toolIcon(name))]),
    el("span", { class: "tool-name", text: toolLabel(name) }),
    el("span", { class: "tool-summary", text: toolSummary(name, args) || summary }),
    el("span", { class: "tool-outcome", hidden: true }),
    el("span", { class: "tool-duration", hidden: true }),
    el("span", { class: "tool-status" }, [el("span", { class: "spinner" })]),
    icon("chevron-right", "tool-chevron"),
  ]);
  const detail = el("div", { class: "tool-detail", hidden: true });
  const node = el("div", { class: "tool is-running" }, [row, detail]);
  let result = null;
  let expanded = false;

  const renderDetail = () => {
    detail.replaceChildren();
    const where = showFiles?.toolHeader(name, args, result);
    if (where) detail.append(where);
    if (args != null) detail.append(detailBlock("Arguments", prettyArgs(args)));
    if (result) detail.append(detailBlock("Result", truncate(result.preview, 4000), "tool-result-text"));
  };

  row.addEventListener("click", () => {
    expanded = !expanded;
    row.setAttribute("aria-expanded", String(expanded));
    node.classList.toggle("is-expanded", expanded);
    detail.hidden = !expanded;
    if (expanded) renderDetail();
  });

  const api = {
    id: entry.id,
    name,
    node,
    get awaitingAnswer() {
      return node.classList.contains("is-running") && !node.classList.contains("is-waiting");
    },
    setWaiting() {
      node.classList.add("is-waiting");
    },
    setOutcome(label, approved) {
      node.classList.remove("is-waiting");
      node.dataset.outcome = approved ? "allowed" : "denied";
      const outcome = node.querySelector(".tool-outcome");
      outcome.textContent = label;
      outcome.hidden = false;
    },
    focus() {
      row.focus({ preventScroll: true });
    },
    addResult(next) {
      result = next;
      node.classList.remove("is-running", "is-waiting");
      node.classList.add(next.ok === false ? "is-fail" : "is-ok");
      const status = node.querySelector(".tool-status");
      status.replaceChildren(icon(next.ok === false ? "x" : "check"));
      const duration = node.querySelector(".tool-duration");
      if (Number.isFinite(next.duration_ms) && next.duration_ms >= 0) {
        duration.textContent =
          next.duration_ms >= 1000
            ? `${(next.duration_ms / 1000).toFixed(1)}s`
            : `${Math.round(next.duration_ms)}ms`;
        duration.hidden = false;
      }
      if (expanded) renderDetail();
    },
    fail() {
      node.classList.remove("is-running", "is-waiting");
      node.classList.add("is-fail");
      node.querySelector(".tool-status")?.replaceChildren(icon("x"));
      if (expanded) renderDetail();
    },
  };
  return api;
}

export function createChatView({ root, transcript, resolveApproval, onRetry, onScrollState, files = null }) {
  showFiles = files;
  const empty = root.querySelector(".empty");
  let current = null;
  let pendingApprovals = new Map();
  let lastRender = 0;
  let pinned = true;
  let lastUserAt = 0;

  function refreshEmpty() {
    const hasMessages = root.querySelector(".msg, .conversation-summary");
    if (empty) empty.hidden = Boolean(hasMessages);
    root.classList.toggle("is-empty", !hasMessages);
  }

  function isPinned() {
    return transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight < 96;
  }

  function scrollToBottom({ smooth = false } = {}) {
    transcript.scrollTo({
      top: transcript.scrollHeight,
      behavior: smooth ? "smooth" : "auto",
    });
  }

  function scrollIfPinned() {
    if (!pinned) return;
    window.requestAnimationFrame(() => {
      if (pinned) transcript.scrollTop = transcript.scrollHeight;
    });
  }

  function enhance(node) {
    enhanceRendered(node);
    showFiles?.fileBlocks(node);
  }

  function finishReasoning(turn) {
    if (!turn.reasoningActive) return;
    turn.reasoningActive = false;
    turn.reasoning.classList.remove("is-thinking");
    const seconds = Math.max(1, Math.round((performance.now() - turn.reasoningStarted) / 1000));
    turn.reasoningLabel.textContent = `Reasoning · ${seconds}s`;
    turn.reasoningToggle.setAttribute("aria-expanded", String(turn.reasoningExpanded));
    turn.reasoningBody.hidden = !turn.reasoningExpanded;
  }

  function renderSegment(turn, withCaret) {
    const segment = turn.segment;
    if (!segment) return;
    const host = segment.element;
    if (!withCaret) {
      host.innerHTML = renderMarkdown(segment.text);
      segment.stableEnd = 0;
      segment.stableNodes = 0;
      return;
    }
    // While streaming, only the part after the last finished block is rendered again;
    // the blocks before it keep their nodes. Rendering all of a long reply on every
    // flush made each flush slower than the one before.
    const end = stableMarkdownEnd(segment.text, segment.stableEnd || 0);
    const keep = segment.stableNodes || 0;
    while (host.childNodes.length > keep) host.lastChild.remove();
    const stage = document.createElement("template");
    if (end > (segment.stableEnd || 0)) {
      stage.innerHTML = renderMarkdown(segment.text.slice(segment.stableEnd || 0, end));
      host.append(stage.content);
      segment.stableEnd = end;
      segment.stableNodes = host.childNodes.length;
    }
    stage.innerHTML = renderMarkdown(segment.text.slice(segment.stableEnd || 0));
    host.append(stage.content);
    injectCaret(host);
  }

  function flushSegment(turn) {
    if (turn.raf) {
      window.clearTimeout(turn.raf);
      turn.raf = 0;
    }
    if (!turn.segment) return;
    renderSegment(turn, false);
    enhance(turn.segment.element);
  }

  function closeSegment(turn) {
    if (!turn.segment) return;
    flushSegment(turn);
    turn.segment = null;
  }

  function scheduleRender(turn) {
    if (turn.raf) return;
    const run = () => {
      turn.raf = 0;
      lastRender = performance.now();
      if (!turn.segment) return;
      renderSegment(turn, true);
      scrollIfPinned();
    };
    const delay = Math.max(0, 70 - (performance.now() - lastRender));
    turn.raf = window.setTimeout(run, delay);
  }

  // Seconds on the current step, from the fifth on: a long step reads as working, not stuck.
  function startActivityClock(turn) {
    if (turn.activityClock) return;
    const tick = () => {
      if (turn.activity.hidden || !turn.activity.isConnected) {
        window.clearInterval(turn.activityClock);
        turn.activityClock = 0;
        turn.activitySince = 0;
        turn.activityTime.textContent = "";
        return;
      }
      const seconds = Math.floor((performance.now() - turn.activitySince) / 1000);
      turn.activityTime.textContent = seconds >= 5 ? `${seconds} s` : "";
    };
    turn.activityClock = window.setInterval(tick, 1000);
  }

  function createTurnShell() {
    if (empty) empty.hidden = true;
    root.classList.remove("is-empty");

    const reasoningLabel = el("span", { class: "reasoning-label", text: "Thinking…" });
    const reasoningToggle = el(
      "button",
      {
        class: "reasoning-toggle",
        type: "button",
        "aria-expanded": "false",
        "aria-controls": "",
        title: "Show reasoning",
      },
      [reasoningLabel, icon("chevron-right", "reasoning-chevron")],
    );
    const reasoningBody = el("div", { class: "reasoning-body", hidden: true });
    const reasoning = el("div", { class: "reasoning", hidden: true }, [
      reasoningToggle,
      reasoningBody,
    ]);

    const activityLabel = el("span", { class: "activity-label", text: "" });
    const activityTime = el("span", { class: "activity-time", text: "" });
    const activity = el("div", { class: "activity", hidden: true }, [
      el("span", { class: "spinner" }),
      activityLabel,
      activityTime,
    ]);

    const flow = el("div", { class: "assistant-flow" });
    const article = el("article", { class: "msg msg-assistant" }, [reasoning, flow]);
    root.append(article);

    const turn = {
      article,
      flow,
      reasoning,
      reasoningToggle,
      reasoningBody,
      reasoningLabel,
      reasoningText: "",
      reasoningActive: false,
      reasoningStarted: 0,
      reasoningExpanded: false,
      activity,
      activityLabel,
      activityTime,
      activitySince: 0,
      activityClock: 0,
      segment: null,
      texts: [],
      tools: new Map(),
      calls: [],
      startedAt: lastUserAt || Date.now(),
      chips: null,
      error: null,
      raf: 0,
      finished: false,
    };

    reasoningToggle.addEventListener("click", () => {
      turn.reasoningExpanded = !turn.reasoningExpanded;
      reasoningToggle.setAttribute("aria-expanded", String(turn.reasoningExpanded));
      reasoningBody.hidden = !turn.reasoningExpanded;
      if (turn.reasoningExpanded) scrollIfPinned();
    });

    return turn;
  }

  function ensureTurn() {
    if (!current) current = createTurnShell();
    return current;
  }

  function finishTurn({ aborted = false, shownFiles = [] } = {}) {
    if (!current) return;
    const turn = current;
    if (turn.finished) return;
    turn.finished = true;
    if (turn.raf) {
      window.clearTimeout(turn.raf);
      turn.raf = 0;
    }
    finishReasoning(turn);
    closeSegment(turn);
    turn.activity.hidden = true;
    for (const approval of pendingApprovals.values()) approval.expire();
    pendingApprovals.clear();
    if (aborted) {
      ensureChips(turn).append(
        el("span", { class: "chip chip-stopped" }, [icon("stop"), el("span", { text: "Stopped" })]),
      );
    }
    current = null;
    showFiles?.showTurn(turn.flow, turn.calls, turn.startedAt / 1000 - 3, scrollIfPinned,
      { requested: shownFiles, eager: true });
    scrollIfPinned();
  }

  function ensureChips(turn) {
    if (!turn.chips) {
      turn.chips = el("div", { class: "chips" });
      turn.flow.append(turn.chips);
    }
    return turn.chips;
  }

  // Kiwi Sense caught this reply drifting and Kiwibro corrected it (server: steer.py).
  function senseChip(kinds) {
    const what = [...new Set(kinds)].map((kind) => SENSE_LABELS[kind] || "drifted").join(", ");
    return el("span", { class: "chip chip-sense", title: `The first draft ${what}. Kiwi Sense caught it and Kiwibro answered again.` }, [
      icon("refresh"),
      el("span", { text: "Corrected by Kiwi Sense" }),
    ]);
  }

  // Kiwibro made a tool call the model was asked for and skipped (agent.py, _act_instead).
  const ACTED = {
    web_search: ["Searched by Kiwibro", "The model replied without searching, so Kiwibro ran the search you asked for and had it answer from the results."],
    note: ["Saved by Kiwibro", "The model replied without saving the note, so Kiwibro saved it as you wrote it."],
  };

  function actedChip(tool) {
    const [label, title] = ACTED[tool];
    return el("span", { class: "chip chip-sense", title }, [icon("check"), el("span", { text: label })]);
  }

  function appendChip(turn, chip) {
    const chips = ensureChips(turn);
    chips.append(chip);
    scrollIfPinned();
  }

  /** A message that starts with /goal is shown as the goal, marked: the command is not part of what was asked. */
  function userBubble(text, goal) {
    const sent = /^\/goal\s+([\s\S]+)$/i.exec(text);
    if (!goal && !sent) return el("div", { class: "bubble", text });
    return el("div", { class: "bubble" }, [el("span", { class: "bubble-goal", text: "Goal" }), el("span", { text: sent ? sent[1] : text })]);
  }

  function startUser(text, attachments = []) {
    if (empty) empty.hidden = true;
    root.classList.remove("is-empty");
    current = null;
    lastUserAt = Date.now();
    root.append(el("div", { class: "msg msg-user" }, [userBubble(text, false), attachmentChips(attachments)]));
    pinned = true;
    scrollToBottom();
  }

  function showError(message, { retry = true } = {}) {
    const turn = ensureTurn();
    finishReasoning(turn);
    closeSegment(turn);
    turn.activity.hidden = true;
    if (turn.error) {
      turn.error.querySelector(".msg-error-text").textContent = message;
      return;
    }
    const retryButton = el("button", { class: "text-btn", type: "button", text: "Retry" });
    retryButton.addEventListener("click", () => {
      if (turn.error) {
        turn.error.remove();
        turn.error = null;
      }
      const hasContent = Boolean(
        turn.article.querySelector(".md, .tool, .approval, .chips"),
      );
      if (!hasContent) {
        turn.article.remove();
        if (current === turn) current = null;
        refreshEmpty();
      }
      onRetry?.();
    });
    const row = el("div", { class: "msg-error", role: "alert" }, [
      icon("alert"),
      el("span", { class: "msg-error-text", text: message }),
      retry ? retryButton : null,
    ]);
    turn.error = row;
    turn.flow.append(row);
    scrollIfPinned();
  }

  function reset() {
    if (current?.raf) window.clearTimeout(current.raf);
    current = null;
    showFiles?.reset();
    pendingApprovals.clear();
    for (const node of Array.from(root.children)) {
      if (node !== empty) node.remove();
    }
    refreshEmpty();
    transcript.scrollTop = 0;
    pinned = true;
    onScrollState?.(true);
  }

  function openConversation(messages, conversation) {
    reset();
    const list = Array.isArray(messages) ? messages : [];
    if (!list.length) {
      refreshEmpty();
      return;
    }
    if (empty) empty.hidden = true;
    root.classList.remove("is-empty");

    if (conversation?.compacted && conversation.summary) {
      const panel = el("div", { class: "summary-panel", hidden: true, text: conversation.summary });
      const chip = el(
        "button",
        {
          class: "chip chip-context",
          type: "button",
          "aria-expanded": "false",
          title: "Older messages were summarized to fit the model's context",
        },
        [icon("layers"), el("span", { text: "Earlier conversation summarized" })],
      );
      chip.addEventListener("click", () => {
        const expanded = chip.getAttribute("aria-expanded") === "true";
        chip.setAttribute("aria-expanded", String(!expanded));
        panel.hidden = expanded;
      });
      root.append(el("div", { class: "conversation-summary" }, [chip, panel]));
    }

    const results = new Map();
    for (const message of list) {
      if (message.role === "tool" && message.tool_call_id) results.set(message.tool_call_id, message);
    }

    // The tool calls of one turn (from a user message to the next), to show the files they made.
    let turn = null;
    const startTurn = (message) => {
      const since = Date.parse(message.created_at) / 1000;
      turn = { calls: [], shownFiles: [], since: Number.isFinite(since) ? since - 3 : Date.now() / 1000, flow: null };
    };
    const endTurn = () => {
      if (turn?.flow && (turn.calls.length || turn.shownFiles.length)) {
        showFiles?.showTurn(turn.flow, turn.calls, turn.since, scrollIfPinned, { requested: turn.shownFiles });
      }
      turn = null;
    };

    for (const message of list) {
      if (message.role === "user") {
        endTurn();
        startTurn(message);
        root.append(
          el("div", { class: "msg msg-user", dataset: { seq: message.seq } }, [
            userBubble(message.content || "", message.meta?.goal === true),
            attachmentChips(message.meta?.attachments),
          ]),
        );
        continue;
      }
      if (message.role !== "assistant") continue;
      if (!turn) startTurn(message);
      if (Array.isArray(message.meta?.shown_files)) turn.shownFiles.push(...message.meta.shown_files);

      const flow = el("div", { class: "assistant-flow" });
      const article = el("article", { class: "msg msg-assistant", dataset: { seq: message.seq } }, [flow]);

      if (message.reasoning) {
        const label = el("span", { class: "reasoning-label", text: "Thought for a moment" });
        const toggle = el(
          "button",
          { class: "reasoning-toggle", type: "button", "aria-expanded": "false" },
          [icon("sparkles", "reasoning-icon"), label, icon("chevron-right", "reasoning-chevron")],
        );
        const body = el("div", { class: "reasoning-body", hidden: true, text: message.reasoning });
        toggle.addEventListener("click", () => {
          const expanded = toggle.getAttribute("aria-expanded") === "true";
          toggle.setAttribute("aria-expanded", String(!expanded));
          body.hidden = expanded;
        });
        article.prepend(el("div", { class: "reasoning" }, [toggle, body]));
      }

      if (message.content) {
        const md = el("div", { class: "md" });
        md.innerHTML = renderMarkdown(message.content);
        enhance(md);
        flow.append(md);
      }

      let calls = message.tool_calls;
      if (typeof calls === "string") {
        try {
          calls = JSON.parse(calls);
        } catch {
          calls = [];
        }
      }
      if (Array.isArray(calls) && calls.length) {
        const list = el("div", { class: "tool-list" });
        for (const raw of calls) {
          const call = normalizeToolCall(raw);
          if (!call) continue;
          const toolEntry = createToolRow(call);
          const result = results.get(call.id);
          turn.calls.push({ id: call.id, name: call.name, args: call.args, ok: result ? result.meta?.ok !== false : false, text: result?.content || "" });
          if (result) {
            toolEntry.addResult({
              ok: result.meta?.ok !== false,
              duration_ms: result.meta?.duration_ms,
              preview: result.content || "",
            });
          } else {
            toolEntry.fail();
          }
          list.append(toolEntry.node);
        }
        if (list.children.length) {
          const last = flow.lastElementChild;
          if (last?.classList.contains("tool-list")) last.append(...list.children);
          else flow.append(list);
        }
      }

      const senseTrace = message.meta?.sense || message.sense;
      if (senseTrace) {
        const traceEl = renderSenseTrace(senseTrace);
        if (traceEl) flow.append(traceEl);
      }

      if (article.querySelector(".md, .tool, .reasoning, .sense-trace")) {
        if (!calls?.length) addBranchButton(article, message.id);
        root.append(article);
        turn.flow = flow;
      }
    }
    endTurn();
    if (!root.querySelector(".msg")) {
      refreshEmpty();
      return;
    }
    transcript.scrollTop = transcript.scrollHeight;
    pinned = true;
    onScrollState?.(true);
  }

  transcript.addEventListener(
    "scroll",
    () => {
      const next = isPinned();
      if (next !== pinned) {
        pinned = next;
        onScrollState?.(pinned);
      }
    },
    { passive: true },
  );

  root.addEventListener("click", async (event) => {
    if (handleRichClick(event)) return;
    const button = event.target instanceof Element ? event.target.closest(".code-copy") : null;
    if (!button) return;
    const code = button.closest(".code-block")?.querySelector("pre code");
    if (!code) return;
    const ok = await copyText(code.textContent || "");
    if (!ok) {
      toast("Could not copy code", { tone: "error" });
      return;
    }
    button.classList.add("is-copied");
    const label = button.querySelector("span");
    if (label) label.textContent = "Copied";
    button.querySelector("use")?.setAttribute("href", "#i-check");
    window.setTimeout(() => {
      if (!button.isConnected) return;
      button.classList.remove("is-copied");
      if (label) label.textContent = "Copy";
      button.querySelector("use")?.setAttribute("href", "#i-copy");
    }, 1600);
  });

  const view = {
    reset,
    renderConversation: openConversation,
    showError,
    beginUser: startUser,
    beginTurn() {
      ensureTurn();
    },
    appendReasoning(text) {
      const turn = ensureTurn();
      turn.reasoning.hidden = false;
      if (!turn.reasoningActive) {
        turn.reasoningActive = true;
        turn.reasoningStarted = performance.now();
        turn.reasoning.classList.add("is-thinking");
        turn.reasoningLabel.textContent = "Thinking…";
        turn.reasoningToggle.setAttribute("aria-expanded", String(turn.reasoningExpanded));
        turn.reasoningBody.hidden = !turn.reasoningExpanded;
      }
      turn.reasoningText += text;
      turn.reasoningBody.textContent = turn.reasoningText;
      scrollIfPinned();
    },
    rewriteText(text, reasoning = "") {
      // The model wrote its reasoning as plain text: move it to the reasoning block.
      const turn = ensureTurn();
      if (reasoning) {
        this.appendReasoning(reasoning);
        finishReasoning(turn);
      }
      if (turn.segment) {
        turn.segment.text = text;
        turn.segment.stableEnd = 0; // the text before may have changed
        turn.segment.stableNodes = 0;
        scheduleRender(turn);
      }
    },
    retractText(text, now) {
      // The final reply says again what was written before a tool call: keep it once. "now": the text being
      // written is taken back (Kiwibro looked at the page and it was not done).
      const turn = ensureTurn();
      const repeated = turn.texts.find((part) => (now || part !== turn.segment) && part.text.trim() === text.trim());
      if (!repeated) return;
      repeated.element.remove();
      if (repeated === turn.segment) turn.segment = null;
    },
    appendDelta(text) {
      const turn = ensureTurn();
      if (!turn.segment) {
        turn.segment = { element: el("div", { class: "md" }), text: "" };
        turn.flow.append(turn.segment.element);
        turn.texts.push(turn.segment);
      }
      if (turn.reasoningActive) finishReasoning(turn);
      turn.activity.hidden = true;
      turn.segment.text += text;
      scheduleRender(turn);
      scrollIfPinned();
    },
    setStatus(label) {
      if (!label) return;
      const turn = ensureTurn();
      const step = (text) => text.split(" · ")[0]; // "Writing page.html · 84 lines" is one step as it grows
      if (!turn.activitySince || step(turn.activityLabel.textContent) !== step(label)) {
        turn.activitySince = performance.now();
      }
      turn.activityLabel.textContent = label;
      turn.activity.hidden = false;
      turn.flow.append(turn.activity);
      startActivityClock(turn);
      scrollIfPinned();
    },
    addToolCall(data) {
      const turn = ensureTurn();
      finishReasoning(turn);
      closeSegment(turn);
      turn.activity.hidden = true;
      const entry = createToolRow({
        id: data.id || "",
        name: data.name || data.tool || "tool",
        args: data.args,
      });
      // Consecutive calls (no text between them) read as one trail.
      let last = turn.flow.lastElementChild;
      if (last === turn.activity) last = last.previousElementSibling;
      if (last?.classList.contains("tool-list")) {
        last.append(entry.node);
      } else {
        turn.flow.append(el("div", { class: "tool-list" }, [entry.node]));
      }
      if (data.id) turn.tools.set(data.id, entry);
      const name = data.name || data.tool || "tool";
      turn.calls.push({ id: data.id || "", name, args: data.args });
      scrollIfPinned();
    },
    addToolResult(data) {
      if (!current) return;
      const entry = current.tools.get(data.id);
      if (entry) entry.addResult(data);
      const call = current.calls.find((item) => item.id === data.id);
      if (call) Object.assign(call, { ok: data.ok !== false, text: data.preview || "" });
      current.activity.hidden = true;
      scrollIfPinned();
    },
    addApproval(data) {
      const turn = ensureTurn();
      finishReasoning(turn);
      closeSegment(turn);
      turn.activity.hidden = true;
      const approvalId = data.approval_id || data.id || "";
      // The call this approval is about is the latest one of that tool still running.
      const callId = data.call_id || data.tool_call_id || "";
      let trail = callId ? turn.tools.get(callId) : null;
      if (!trail) {
        for (const entry of turn.tools.values()) {
          if (entry.name === (data.tool || data.name) && entry.awaitingAnswer) trail = entry;
        }
      }
      trail?.setWaiting();
      if (trail?.node) trail.node.hidden = true;
      const card = buildApprovalCard(data, (decision) => resolveApproval(approvalId, decision), trail);
      turn.flow.append(card.node);
      pendingApprovals.set(approvalId, card);
      announce("Kiwibro needs approval to continue");
      scrollIfPinned();
    },
    setPlan(steps) {
      // The steps of a multi-step request, ticked off as Kiwibro finishes them.
      if (!Array.isArray(steps) || steps.length < 2) return;
      const turn = ensureTurn();
      if (!turn.plan) {
        turn.plan = el("ol", { class: "plan", "aria-label": "Steps of this request" });
        turn.flow.prepend(turn.plan);
      }
      turn.plan.replaceChildren(
        ...steps.map((step) =>
          el("li", { class: step.done ? "plan-step is-done" : "plan-step" }, [
            icon(step.done ? "check" : "chevron-right", "plan-icon"),
            el("span", { text: step.text || "" }),
          ]),
        ),
      );
      scrollIfPinned();
    },
    addSteeringChip(text) {
      const turn = ensureTurn();
      const chip = el("span", {
        class: "chip chip-context",
        title: text || "Steering note sent while the reply was running",
      });
      chip.append(icon("message"), el("span", { text: "Steering note applied" }));
      appendChip(turn, chip);
    },
    addContextChip() {
      const turn = ensureTurn();
      if (turn.contextChip) return;
      const chip = el("span", {
        class: "chip chip-context",
        title: "Older messages were summarized to fit the model's context",
      });
      chip.append(icon("layers"), el("span", { text: "Context compacted" }));
      turn.contextChip = chip;
      appendChip(turn, chip);
    },
    addMemoryChip(ops) {
      const turn = ensureTurn();
      const added = Number(ops?.added) || 0;
      const updated = Number(ops?.updated) || 0;
      const removed = Number(ops?.removed) || 0;
      let label = "Memory updated";
      if (added && !updated && !removed) label = added === 1 ? "Memory saved" : `${added} memories saved`;
      else if (updated && !added) label = updated === 1 ? "Memory updated" : `${updated} memories updated`;
      else if (removed && !added && !updated) label = removed === 1 ? "Memory removed" : `${removed} memories removed`;
      const chip = el(
        "button",
        {
          class: "chip chip-memory",
          type: "button",
          title: "Open Memory",
          on: { click: () => document.getElementById("memory-btn")?.click() },
        },
        [icon("database"), el("span", { text: label })],
      );
      appendChip(turn, chip);
    },
    // Who wrote the reply (the stream's brain event, see app.js brainLine). The last one wins.
    setBrain(text) {
      ensureTurn().brain = text || "";
    },
    setSense(trace) {
      if (!trace) return;
      ensureTurn();
      // Route turn Sense telemetry to the single unified Sense strip & Inspector rail
      // instead of duplicating a second inline Sense banner above the reply text.
      window.dispatchEvent(new CustomEvent("kiwibro:sense-state", { detail: { reading: trace, streaming: false } }));
    },
    finishDone({ messageId, aborted = false, steered = [], acted = "", shownFiles = [] } = {}) {
      if (current && steered.length) appendChip(current, senseChip(steered));
      if (current && ACTED[acted]) appendChip(current, actedChip(acted));
      if (current?.brain) current.flow.append(el("div", { class: "msg-brain", text: current.brain }));
      const article = current?.article;
      finishTurn({ aborted, shownFiles });
      if (!aborted) addBranchButton(article, messageId);
    },
    prepareRetry() {
      if (!current) return;
      current.error?.remove();
      current.error = null;
      const hasContent = Boolean(current.article.querySelector(".md, .tool, .approval, .chips"));
      if (!hasContent) {
        current.article.remove();
        current = null;
        refreshEmpty();
      } else {
        finishTurn({ aborted: false });
      }
    },
    scrollToBottom(options) {
      pinned = true;
      onScrollState?.(true);
      scrollToBottom(options);
    },
    hasPendingApproval() {
      return pendingApprovals.size > 0;
    },
    denyPending() {
      const first = pendingApprovals.values().next().value;
      if (!first) return false;
      first.node.querySelector(".btn-deny")?.click();
      return true;
    },
    get isPinned() {
      return pinned;
    },
  };

  return view;
}
