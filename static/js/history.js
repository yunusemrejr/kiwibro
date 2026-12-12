/** On-demand, local message search. Empty input in a chat is its question outline. */
import { $, el, icon, relativeTime, absoluteTime } from "./ui.js";
import { api } from "./api.js";

function excerpt(text, query) {
  const span = el("span", { class: "match-text" });
  const terms = query.match(/[\p{L}\p{N}]+/gu);
  if (!terms) {
    span.textContent = text || "Attachment";
    return span;
  }
  const pattern = new RegExp(terms.join("|"), "giu");
  let pos = 0;
  for (const hit of text.matchAll(pattern)) {
    span.append(text.slice(pos, hit.index), el("mark", { text: hit[0] }));
    pos = hit.index + hit[0].length;
  }
  span.append(text.slice(pos));
  return span;
}

export function initFinder({ currentId, jump }) {
  const dialog = $("#finder");
  const input = $("#finder-input");
  const role = $("#finder-role");
  const scope = $("#finder-switch");
  const list = $("#finder-results");
  const status = $("#finder-status");
  let chatId = null;
  let timer, controller;
  function cancel() {
    clearTimeout(timer);
    controller?.abort();
  }
  async function search(before = null) {
    cancel();
    const q = input.value.trim();
    const outline = !q && chatId;
    role.disabled = !q;
    if (!before) {
      list.replaceChildren();
      list.scrollTop = 0;
    }
    if (!chatId && !q) {
      status.textContent = "Search across chats. Open a private chat to search it.";
      return;
    }
    controller = new AbortController();
    const { signal } = controller;
    status.textContent = "Searching…";
    try {
      const data = await api.exchanges({ q, role: q ? role.value : "", conversation_id: chatId, before_seq: before }, signal);
      if (signal.aborted || !dialog.open) return;
      list.querySelector(".find-more")?.remove();
      const first = list.children.length;
      for (const match of data.matches) {
        const who = match.role === "user" ? "You" : "Kiwibro";
        const button = el("button", { type: "button", class: "find-hit" }, [
          el("span", { class: "match-meta" }, [
            el("span", { text: chatId ? who : match.title + " · " + who }),
            el("time", { title: absoluteTime(match.created_at), text: relativeTime(match.created_at) }),
          ]),
          excerpt(match.snippet, q),
        ]);
        button.addEventListener("click", () => {
          dialog.close();
          jump(match.id, match.seq);
        });
        list.append(button);
      }
      const count = list.children.length;
      status.textContent = !count ? (outline ? "No questions yet." : "No matching messages.")
        : outline ? "Your questions, newest first" : data.has_more ? "Top 40 matches" : count + (count === 1 ? " match" : " matches");
      if (outline && data.has_more) {
        const more = el("button", { type: "button", class: "find-more", text: "Earlier questions" });
        more.onclick = () => search(data.matches.at(-1).seq);
        list.append(more);
      }
      if (before) list.children[first]?.focus();
    } catch (error) {
      if (!signal.aborted) status.textContent = error.message || "Couldn’t search chats.";
    }
  }
  function updateScope() {
    $("#finder-title").textContent = chatId ? "Find in chat" : "Find messages";
    input.placeholder = chatId ? "Search this chat…" : "Search across chats…";
    scope.hidden = !currentId();
    scope.textContent = chatId ? "Search all chats" : "This chat only";
    search();
    input.focus();
  }
  function open() {
    chatId = currentId();
    input.value = "";
    role.value = "";
    dialog.showModal();
    updateScope();
  }
  scope.onclick = () => {
    chatId = chatId ? null : currentId();
    updateScope();
  };
  input.oninput = () => {
    cancel();
    list.replaceChildren();
    status.textContent = "Searching…";
    timer = setTimeout(() => search(), 140);
  };
  role.onchange = () => search();
  dialog.onclose = () => {
    cancel();
    list.replaceChildren();
    input.value = "";
  };
  dialog.addEventListener("keydown", event => {
    if (event.isComposing || event.target === role) return;
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      dialog.close();
      return;
    }
    const row = event.target.closest(".find-hit, .find-more");
    if (!row && event.target !== input) return;
    if (event.key === "ArrowDown") {
      event.preventDefault();
      (row ? row.nextElementSibling : list.firstElementChild)?.focus();
    } else if (event.key === "ArrowUp" && row) {
      event.preventDefault();
      (row.previousElementSibling || input).focus();
    } else if (event.key === "Enter" && event.target === input) {
      event.preventDefault();
      list.firstElementChild?.click();
    }
  });
  $("#finder-close").onclick = () => dialog.close();
  $("#find-all").onclick = $("#thread-find").onclick = open;
  document.addEventListener("keydown", event => {
    if ((event.ctrlKey || event.metaKey) && event.shiftKey && event.key.toLowerCase() === "f" && !$("dialog[open]")) {
      event.preventDefault();
      open();
    }
  });
}

export function addBranchButton(article, messageId) {
  if (!messageId || !article?.querySelector(".md")) return;
  article.append(el("button", {
    type: "button", class: "branch-reply", dataset: { messageId },
    title: "Continue in a new chat up to this reply",
  }, [icon("branch"), "Branch here"]));
}
