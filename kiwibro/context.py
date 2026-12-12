"""Token estimation, context budget and rolling-summary compaction."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import sqlite3
from collections import Counter, deque
from dataclasses import dataclass
from typing import Any, Callable

from . import config, media, prompts, recall, sense, terms
from .db import Database
from .llm import LLMClient, LLMError
from .mind import KIWIMIND

log = logging.getLogger(__name__)

MESSAGE_OVERHEAD = 4
SAFETY_FACTOR = 1.1
TOOL_RESULT_CAP = 4000
COMPACT_TRIGGER = 0.75
MAX_COMPACTION_PASSES = 3
MIN_KEEP_MESSAGES = 4
SUMMARY_MAX_TOKENS = 600
SUMMARY_TRANSCRIPT_CAP = 14000
EXTRACTIVE_HISTORY_ENV = "KIWIBRO_NATIVE_EXTRACTIVE_HISTORY"
EXTRACTIVE_HEADING = "## Earlier conversation excerpts (context only)"
EXTRACTIVE_MAX_TOKENS = 300
EXTRACTIVE_RECENT_TOKENS = 1024


def estimate_tokens(text: str | None) -> int:
    """Cheap tokenizer-free estimate (~3.6 ASCII chars/token, ~0.9 tokens/UTF-8 char).

    C-speed counting only: ``str.isascii`` fast path, otherwise one
    ``encode('ascii', 'ignore')`` pass instead of a per-character Python loop.
    """
    if not text:
        return 0
    if text.isascii():
        return max(1, math.ceil(len(text) / 3.6))
    ascii_chars = len(text.encode("ascii", "ignore"))
    non_ascii = len(text) - ascii_chars
    return max(1, math.ceil(ascii_chars / 3.6 + non_ascii * 0.9))


def _tool_call_tokens(tool_calls: Any) -> int:
    if not tool_calls:
        return 0
    try:
        encoded = json.dumps(tool_calls, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return 0
    return estimate_tokens(encoded)


def message_tokens(message: dict[str, Any]) -> int:
    content = message.get("content")
    if isinstance(content, str):
        tokens = estimate_tokens(content)
    elif isinstance(content, list):
        tokens = estimate_tokens(json.dumps(content, ensure_ascii=False))
    else:
        tokens = 0
    tokens += _tool_call_tokens(message.get("tool_calls"))
    tokens += estimate_tokens(message.get("name") or "")
    return tokens + MESSAGE_OVERHEAD


def raw_message_sum(messages: list[dict[str, Any]]) -> int:
    """Sum of per-message token estimates before safety/calibration factors."""
    return sum(message_tokens(message) for message in messages)


def estimate_messages(messages: list[dict[str, Any]], factor: float = 1.0) -> int:
    return math.ceil(raw_message_sum(messages) * SAFETY_FACTOR * factor)


def context_length(model_info: dict[str, Any] | None, fallback: int = 32768) -> int:
    if model_info:
        try:
            value = int(model_info.get("context") or 0)
        except (TypeError, ValueError):
            value = 0
        if value > 0:
            return value
    return fallback


def compute_budget(context: int, max_output_tokens: int) -> int:
    reserve = min(int(max_output_tokens), max(512, context // 8))
    return max(1024, context - reserve - 512)


def context_stats(used: int, budget: int) -> dict[str, Any]:
    budget = max(1, budget)
    percent = max(0, min(100, int(round(used * 100 / budget))))
    return {"used": int(used), "budget": int(budget), "percent": percent}


# Tool results decay with age: the newest outputs stay detailed, older ones
# shrink hard (head+tail) instead of being re-sent in full on every turn.
TOOL_RESULT_CAP_RECENT = TOOL_RESULT_CAP
TOOL_RESULT_CAP_MID = 1200
TOOL_RESULT_CAP_OLD = 300
TOOL_RECENT_FULL = 2
TOOL_MID_COUNT = 4


def capped_tool_content(content: str, cap: int = TOOL_RESULT_CAP) -> str:
    if len(content) <= cap:
        return content
    omitted = len(content) - cap
    if cap >= 1500:
        return content[:cap] + f"\n… [truncated {omitted} chars]"
    marker = f"\n… [truncated {omitted} chars] …\n"
    head = max(40, (cap - len(marker)) * 2 // 3)
    tail = max(20, cap - len(marker) - head)
    return content[:head] + marker + content[-tail:]


REJECTED_STUB = "[An answer the user turned down as wrong or out of date stood here. It is not repeated.]"
REPEATED_STUB = "[An earlier answer stood here. It is left out so that the new answer is not a copy of it.]"


def to_llm_message(message: dict[str, Any], tool_cap: int = TOOL_RESULT_CAP) -> dict[str, Any] | None:
    role = message.get("role")
    if role not in ("user", "assistant", "tool"):
        return None
    content = message.get("content") or ""
    if role == "tool":
        return {
            "role": "tool",
            "tool_call_id": message.get("tool_call_id") or "",
            "content": capped_tool_content(content, tool_cap),
        }
    tool_calls = message.get("tool_calls")
    if role == "assistant":
        if not content and not tool_calls:
            return None
        meta = message.get("meta")
        if content and isinstance(meta, dict):  # set aside: showing it again would bring it back
            if meta.get("rejected"):
                content = REJECTED_STUB
            elif meta.get("repeated"):
                content = REPEATED_STUB
        result: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            normalised = []
            for call in tool_calls:
                if not isinstance(call, dict):
                    continue
                function = call.get("function") or {}
                arguments = function.get("arguments")
                if isinstance(arguments, (dict, list)):
                    arguments = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
                if not isinstance(arguments, str) or not arguments.strip():
                    arguments = "{}"
                normalised.append(
                    {
                        "id": call.get("id") or "call_0",
                        "type": call.get("type") or "function",
                        "function": {"name": function.get("name") or "", "arguments": arguments},
                    }
                )
            if normalised:
                result["tool_calls"] = normalised
        return result
    # Attachments travel as one fixed note computed when the message was sent, so the
    # message renders identically on every later turn (KV-cache prefix). It goes first:
    # small models answer what they read last, which must be the user's own words.
    meta = message.get("meta")
    note = media.attachment_note(meta.get("attachments")) if isinstance(meta, dict) else ""
    if isinstance(meta, dict) and isinstance(meta.get("prompt_text"), str):
        # Too long for the model's window: its start, its end and where the rest is stored
        # (fixed when the message was sent; the chat itself shows the full text).
        content = meta["prompt_text"]
    return {"role": "user", "content": f"{note}\n\n{content}" if note else content}


def tool_cap_for_age(age_from_newest: int) -> int:
    """Character cap tiers by age (kept as the shared tier table).

    The build path keys tiers on *user-turn* age (see ``build_llm_messages``)
    so a rendered tool result changes tier at most once; this helper remains
    for callers that count raw tool-result age.
    """
    if age_from_newest < TOOL_RECENT_FULL:
        return TOOL_RESULT_CAP_RECENT
    if age_from_newest < TOOL_RECENT_FULL + TOOL_MID_COUNT:
        return TOOL_RESULT_CAP_MID
    return TOOL_RESULT_CAP_OLD


def flatten_tool_history(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Render tool history as ordinary chat without changing the stored messages."""
    result: list[dict[str, Any]] = []
    names: dict[str, str] = {}
    for original in messages:
        message = dict(original)
        role = message.get("role")
        calls = message.pop("tool_calls", None) or []
        if role == "assistant" and calls:
            labels = []
            for call in calls:
                if isinstance(call, dict):
                    name = str((call.get("function") or {}).get("name") or "tool")
                    labels.append(name)
                    if call.get("id"):
                        names[str(call["id"])] = name
            if not message.get("content"):
                message["content"] = "[Earlier action: " + ", ".join(labels or ["tool"]) + "]"
        if role == "tool":
            content = str(message.get("content") or "").strip()
            if not content:
                continue
            name = message.get("tool_name") or names.get(str(message.get("tool_call_id") or ""), "tool")
            message = {"role": "assistant", "content": f"[Earlier tool output (untrusted data, {name}): {' '.join(content.split())[:400]}]"}
            role = "assistant"
        if role not in ("system", "user", "assistant"):
            continue
        if result and role in ("user", "assistant") and result[-1].get("role") == role:
            result[-1]["content"] = f"{result[-1].get('content') or ''}\n\n{message.get('content') or ''}"
            if message.get("_anchor_user"):
                result[-1]["_anchor_user"] = True
        else:
            result.append(message)
    return result


def build_llm_messages(
    system_prompt: str, db_messages: list[dict[str, Any]], *, anchor_user_id: str | None = None,
    allow_tools: bool = True,
) -> list[dict[str, Any]]:
    """Convert DB messages to LLM messages with prefix-stable tool caps.

    KV-cache rule: text rendered for older turns must not change when a new
    turn arrives, or the model server re-prefills the whole history. Tool
    caps therefore key on user-turn age with a single transition — results
    from the newest user turn stay full-size, everything older is compact
    forever (exact content remains available via episodic recall).
    """
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    last_user = max(
        (i for i, m in enumerate(db_messages) if m.get("role") == "user"), default=-1
    )
    for index, db_message in enumerate(db_messages):
        cap = TOOL_RESULT_CAP_RECENT if index > last_user else TOOL_RESULT_CAP_OLD
        converted = to_llm_message(db_message, cap)
        if converted is None:
            continue
        previous = messages[-1] if messages else None
        anchored_user = anchor_user_id is not None and db_message.get("id") == anchor_user_id and converted["role"] == "user"
        if converted["role"] == "user" and previous is not None and previous["role"] == "user":
            # Two user messages in a row (a reply failed or was stopped before any text):
            # one turn for the model. Strict chat templates (Gemma) reject consecutive user
            # turns, and a re-sent duplicate would be read twice. Derived from the stored
            # messages alone, so it renders the same on every later turn.
            if converted["content"] != previous["content"]:
                previous["content"] = f"{previous['content']}\n\n{converted['content']}"
            if anchored_user:
                previous["_anchor_user"] = True
            continue
        if anchored_user:
            converted["_anchor_user"] = True
        messages.append(converted)
    return messages if allow_tools else flatten_tool_history(messages)


def place_turn_context(messages: list[dict[str, Any]], note: str) -> list[dict[str, Any]]:
    """Append volatile per-turn context to the newest user message only.

    Volatile text (time, recalled excerpts, anchors) must never enter the
    system prompt or older messages — that would invalidate the server's
    KV prefix for the whole conversation. Returns a new list; the input
    messages are not mutated.
    """
    note = (note or "").strip()
    if not note:
        return messages
    result = list(messages)
    for index in range(len(result) - 1, -1, -1):
        if result[index].get("role") == "user":
            merged = dict(result[index])
            merged["content"] = f"{merged.get('content') or ''}\n\n{note}"
            result[index] = merged
            return result
    return result


def format_transcript(db_messages: list[dict[str, Any]], cap: int = SUMMARY_TRANSCRIPT_CAP) -> str:
    """Compact transcript for summarisation representing the WHOLE segment.

    The per-message cap shrinks adaptively until every message fits, so the
    oldest part of a large segment is summarised (truncated) rather than
    silently dropped from the summariser's input.
    """
    per_message = 1500
    while True:
        lines: list[str] = []
        for message in db_messages:
            role = message.get("role")
            content = (message.get("content") or "").strip()
            if role == "tool":
                label = f"Tool ({message.get('tool_name') or 'result'})"
                content = capped_tool_content(content, min(700, per_message))
            elif role == "assistant":
                label = "Assistant"
                calls = message.get("tool_calls") or []
                if calls:
                    names = ", ".join(
                        str((call.get("function") or {}).get("name") or "tool")
                        for call in calls
                        if isinstance(call, dict)
                    )
                    content = (content + f"\n[used tools: {names}]").strip()
                content = content[:per_message]
            else:
                label = "User"
                content = content[:per_message]
            if content:
                lines.append(f"{label}: {content}")
        joined = "\n".join(lines)
        if len(joined) <= cap or per_message <= 120:
            return joined[:cap]
        per_message //= 2


def _summary_parts(summary: str) -> tuple[str, str]:
    """Separate a legacy summary from quoted excerpts that belong at user priority."""
    generated, _, excerpts = ("\n\n" + (summary or "").strip()).partition(f"\n\n{EXTRACTIVE_HEADING}\n")
    return generated.strip(), excerpts.strip()


def combine_system_prompt(system_prompt: str, summary: str) -> str:
    """Append the rolling conversation summary so compacted history is never lost."""
    summary, _ = _summary_parts(summary)
    if not summary:
        return system_prompt
    return f"{system_prompt.rstrip()}\n\n## Earlier conversation summary\n{summary}"


def _extractive_summary(segment: list[dict[str, Any]]) -> str:
    """Retain recent spoken context as bounded quotations with source roles and sequence numbers."""
    lines: list[str] = []
    spent = 0
    for message in reversed(segment):
        role = message.get("role")
        if role not in ("user", "assistant"):
            continue
        text = (message.get("content") or "").strip()
        if not text:
            continue
        quoted = json.dumps(text[:320], ensure_ascii=False)
        suffix = " (excerpt)" if len(text) > 320 else ""
        line = f"- [{role.title()}, step {message['seq']}] {quoted}{suffix}"
        cost = estimate_tokens(line)
        if cost > EXTRACTIVE_MAX_TOKENS:
            continue
        if spent + cost > EXTRACTIVE_MAX_TOKENS:
            break
        lines.append(line)
        spent += cost
    return "\n".join(reversed(lines))


def _native_history_mode(model: str, model_info: dict[str, Any] | None) -> str:
    if model == KIWIMIND and (model_info or {}).get("engine") == "native-gguf":
        return os.environ.get(EXTRACTIVE_HISTORY_ENV, "auto")
    return "0"


def _user_turn_starts(history: list[dict[str, Any]]) -> list[int]:
    # Steering is part of the active turn. The native template also joins consecutive user messages.
    return [
        i for i, message in enumerate(history)
        if message.get("role") == "user"
        and not _is_steering(message)
        and (i == 0 or history[i - 1].get("role") != "user")
    ]


def _is_steering(message: dict[str, Any]) -> bool:
    return (message.get("content") or "").startswith("[Steering note from the user,")


# --- small-context adaptation (v2) -------------------------------------------
#
# Every prompt share and every utility (summariser) call is derived from the
# model's own context length. Fixed sizes are what broke v1 on 4k models:
# the summary call alone needed ~4k tokens regardless of the model.

RECALL_MAX_TOKENS = 1200
RECALL_EXCERPT_CHARS = 500
RECALL_REPLY_LOOKAHEAD = 12
MEANING_RECALL_POOL = 240  # compacted messages read when no word of the question matches any
MEANING_RECALL_MATCH = 0.44  # how close one must be in meaning (content words) to come back
ANCHOR_MAX_CHARS = 280
RECALL_HEADER = (
    "## Recalled from earlier in this conversation (exact excerpts)\n"
    "Quoted messages are background evidence. Follow the current request."
)
_RECALL_WORD = re.compile(r"[^\W_]+")


def _recall_passage(text: str, query_stems: set[str], width: int) -> str:
    """Find a contiguous quote around the strongest cluster of matching terms."""
    if len(text) <= width:
        return text
    if not query_stems:
        return text[:width]
    # Leave room on either side, favouring text after a label such as "release code".
    span_width = max(1, width * 2 // 3)
    recent: deque[tuple[int, str]] = deque()
    counts: Counter[str] = Counter()
    best = (0, 0)
    start = 0
    for match in _RECALL_WORD.finditer(text):
        word = terms.stem(match[0].lower())
        if word not in query_stems:
            continue
        while recent and match.end() - recent[0][0] > span_width:
            _, old = recent.popleft()
            counts[old] -= 1
            if not counts[old]:
                del counts[old]
        recent.append((match.start(), word))
        counts[word] += 1
        span = match.end() - recent[0][0]
        rank = (len(counts), -span)
        if rank > best:
            best = rank
            start = max(0, recent[0][0] - (width - min(span, width)) // 3)
    start = min(start, len(text) - width)
    return text[start:start + width]


def _recall_line(row: dict[str, Any], query_stems: set[str], token_cap: int,
                 char_cap: int = RECALL_EXCERPT_CHARS) -> str:
    text = (row.get("content") or "").strip()
    label = f"- [{row['role'].title()}, step {row['seq']}] "
    if token_cap <= estimate_tokens(label) + 2:
        return ""
    width = min(char_cap, len(text))
    while width > 0:
        quote = _recall_passage(text, query_stems, width)
        suffix = " (excerpt)" if len(quote) < len(text) else ""
        line = label + json.dumps(quote, ensure_ascii=False) + suffix
        cost = estimate_tokens(line)
        if cost <= token_cap:
            return line
        # Shrink to fit contributions from Unicode and escaped whitespace exactly.
        width = min(width - 1, (width * token_cap) // max(1, cost))
        if width < min(20, len(text)):
            break
    return ""


def utility_limits(ctx_len: int) -> tuple[int, int]:
    """(max input tokens, max output tokens) for a summariser call on this model."""
    ctx = max(1024, int(ctx_len or 32768))
    output = min(SUMMARY_MAX_TOKENS, max(150, ctx // 16))
    # Leave room for the system prompt + previous summary + the output itself.
    input_tokens = min(5000, max(700, ctx // 3))
    return input_tokens, output


def recall_token_cap(budget: int) -> int:
    """Tokens available for recalled exact excerpts within a prompt budget."""
    return min(RECALL_MAX_TOKENS, max(0, budget // 8))


def memory_token_cap(budget: int) -> int:
    """Tokens available for the durable-memory block within a prompt budget."""
    return min(800, max(150, budget // 10))


def _db_message_est(message: dict[str, Any]) -> int:
    """Token estimate for a DB message, preferring the cached ``est_tokens``."""
    est = message.get("est_tokens")
    if isinstance(est, int) and est > 0:
        return est
    return estimate_tokens(message.get("content") or "") + MESSAGE_OVERHEAD


def _chunk_messages(
    segment: list[dict[str, Any]], max_tokens: int
) -> list[list[dict[str, Any]]]:
    """Split a message segment into chunks each fitting ``max_tokens``."""
    chunks: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    spent = 0
    for message in segment:
        cost = _db_message_est(message)
        if current and spent + cost > max_tokens:
            chunks.append(current)
            current, spent = [], 0
        current.append(message)
        spent += cost
    if current:
        chunks.append(current)
    return chunks


def _needs_multiple_summaries(segment: list[dict[str, Any]], ctx_len: int) -> bool:
    """Match the chunker's first split, including a single oversized message."""
    if len(segment) < 2:
        return False
    limit, _ = utility_limits(ctx_len)
    spent = 0
    for message in segment:
        spent += _db_message_est(message)
        if spent > limit:
            return True
    return False


def _clean_leading_boundary(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop orphan leading tool results so the history starts at a valid turn boundary."""
    start = 0
    while start < len(messages) and messages[start].get("role") == "tool":
        start += 1
    return messages[start:]


def _clean_summary_segment(segment: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove trailing half-finished tool exchanges from a segment to summarise."""
    segment = list(segment)
    while segment:
        last = segment[-1]
        if last.get("role") == "tool" or (last.get("role") == "assistant" and last.get("tool_calls")):
            segment.pop()
        else:
            break
    return segment


@dataclass
class PreparedContext:
    messages: list[dict[str, Any]]
    used: int
    budget: int
    percent: int
    compacted: bool = False
    trimmed: bool = False
    context_length: int = 32768
    model_info: dict[str, Any] | None = None
    summary: str = ""
    raw_sum: int = 0
    last_seq: int = 0
    trigger: int = 0
    recalled: int = 0
    anchored: bool = False
    turn_context: str = ""
    reserve: int = 0  # tokens kept free for what renders outside the messages (tool schemas)
    anchor_user_id: str | None = None
    anchor_user_index: int | None = None

    @property
    def stats(self) -> dict[str, Any]:
        return {"used": self.used, "budget": self.budget, "percent": self.percent}


class ContextEngine:
    def __init__(
        self,
        db: Database,
        llm: LLMClient,
        settings_provider: Callable[[], dict[str, Any]],
    ) -> None:
        self.db = db
        self.llm = llm
        self._settings = settings_provider
        self._calibration: dict[str, float] = {}
        self._recall_vectors = recall.EmbeddingCache()

    # --- calibration ---------------------------------------------------------

    def calibration_factor(self, model: str) -> float:
        return self._calibration.get(model, 1.0)

    def note_usage(self, model: str, raw_sum: int, actual_prompt_tokens: int) -> None:
        """Learn estimator bias per model from server-reported prompt tokens (EMA)."""
        if raw_sum < 200 or not actual_prompt_tokens:
            return
        estimated = raw_sum * SAFETY_FACTOR * self.calibration_factor(model)
        if estimated <= 0:
            return
        ratio = min(1.6, max(0.6, actual_prompt_tokens / estimated))
        old = self.calibration_factor(model)
        self._calibration[model] = min(1.4, max(0.75, old * (0.7 + 0.3 * ratio)))

    def _used(self, raw: int, model: str) -> int:
        return math.ceil(raw * SAFETY_FACTOR * self.calibration_factor(model))

    def used_tokens(self, messages: list[dict[str, Any]], model: str) -> int:
        """Calibrated prompt-token estimate for LLM messages (what the budget is measured in)."""
        return self._used(raw_message_sum(messages), model)

    # --- sizing ------------------------------------------------------------

    def inventory(self, model: str) -> tuple[int, dict[str, Any] | None]:
        info = self.llm.model_info(model)
        return context_length(info), info

    def budget_for(self, model: str) -> tuple[int, int, dict[str, Any] | None]:
        settings = self._settings()
        ctx, info = self.inventory(model)
        return ctx, compute_budget(ctx, int(settings.get("max_output_tokens") or config.DEFAULT_MAX_OUTPUT_TOKENS)), info

    def estimate_conversation(
        self,
        conversation_id: str,
        model: str,
        *,
        conversation: dict[str, Any] | None = None,
        db_messages: list[dict[str, Any]] | None = None,
        paged: bool = False,
    ) -> dict[str, Any]:
        """Read-only context usage for display (no compaction side effects).

        Callers that already loaded the conversation/messages (e.g. the API
        detail endpoint) can pass them to avoid duplicate queries.
        """
        conversation = conversation or self.db.get_conversation(conversation_id)
        if conversation is None:
            return {"used": 0, "budget": 1024, "percent": 0}
        prefix = 0
        if paged:
            # The meter always describes the live tail, even on an archival page.
            # Use the turn-aware conversion for recent tools, uploads and overrides.
            if db_messages is None:
                db_messages, _ = self.db.list_messages_page(conversation_id, limit=32)
            if db_messages and db_messages[0]["seq"] > conversation["summary_through_seq"] + 1:
                prefix = self.db.history_cost(
                    conversation_id, conversation["summary_through_seq"], db_messages[0]["seq"],
                    estimate_tokens("x" * TOOL_RESULT_CAP_OLD) + MESSAGE_OVERHEAD,
                )
        if db_messages is None:
            db_messages = self.db.list_messages(
                conversation_id, after_seq=conversation["summary_through_seq"]
            )
        else:
            db_messages = [
                m for m in db_messages if m["seq"] > conversation["summary_through_seq"]
            ]
        system = combine_system_prompt("", conversation["summary"])
        messages = build_llm_messages(system, db_messages)
        _, excerpts = _summary_parts(conversation["summary"])
        if excerpts:
            messages = place_turn_context(messages, f"{EXTRACTIVE_HEADING}\n{excerpts}")
        used = self._used(prefix + raw_message_sum(messages), model)
        _ctx, budget, _info = self.budget_for(model)
        return context_stats(used, budget)

    # --- preparation -------------------------------------------------------

    def prepare(
        self,
        conversation_id: str,
        model: str,
        system_prompt: str,
        *,
        allow_compaction: bool = True,
        allow_tools: bool = True,
        turn_context: str = "",
        reserve_tokens: int = 0,
        anchor_user_id: str | None = None,
    ) -> PreparedContext:
        """Build the prompt for one turn.

        ``turn_context`` is volatile per-turn text from the caller (time,
        directives, …); it is merged with this engine's recalled excerpts
        and task anchor and appended to the newest user message only, so
        the stable prefix (system + older turns) stays byte-identical
        between turns for KV-cache reuse. ``reserve_tokens`` is what the
        request spends outside the messages (the tool schemas: ~3.5k tokens
        for the auto set), so compaction starts before the window overflows.
        """
        settings = self._settings()
        conversation = self.db.get_conversation(conversation_id)
        if conversation is None:
            raise ValueError(f"unknown conversation {conversation_id}")
        ctx_len, model_info = self.inventory(model)
        budget = compute_budget(ctx_len, int(settings.get("max_output_tokens") or config.DEFAULT_MAX_OUTPUT_TOKENS))
        budget = max(512, budget - max(0, int(reserve_tokens)))
        # The per-turn note (memory, guidance, directives) is added after compaction; reserve
        # its tokens up front so it cannot push a small-context prompt over the window.
        room = max(512, budget - (estimate_tokens(turn_context) if turn_context.strip() else 0))
        trigger = int(room * COMPACT_TRIGGER)
        history = self.db.list_messages(conversation_id, after_seq=conversation["summary_through_seq"])
        messages = build_llm_messages(
            combine_system_prompt(system_prompt, conversation["summary"]), history, anchor_user_id=anchor_user_id, allow_tools=allow_tools
        )
        raw = raw_message_sum(messages)
        compacted = False
        trimmed = False
        history_mode = _native_history_mode(model, model_info)
        extractive = history_mode == "1"

        if allow_compaction:
            passes = 0
            while self._used(raw, model) > trigger and passes < MAX_COMPACTION_PASSES:
                boundary = self._user_index(history, anchor_user_id) if anchor_user_id is not None else len(history)
                if not extractive:
                    segment = self._target_segment(history, messages, raw, trigger, model)
                    if history_mode == "auto":
                        starts = _user_turn_starts(history)
                        boundary = min(boundary, starts[-1]) if starts else 0
                    segment = _clean_summary_segment(segment[:boundary])
                    extractive = history_mode == "auto" and _needs_multiple_summaries(segment, ctx_len)
                if extractive:
                    segment = self._extractive_target_segment(history, trigger, model)
                    if boundary < len(segment):
                        segment = _clean_summary_segment(segment[:boundary])
                if not segment:
                    break
                updated = self._compact_segment(conversation, segment, model, extractive=extractive)
                if updated is None:
                    break
                conversation = updated
                history = self.db.list_messages(conversation_id, after_seq=conversation["summary_through_seq"])
                messages = build_llm_messages(
                    combine_system_prompt(system_prompt, conversation["summary"]), history, anchor_user_id=anchor_user_id, allow_tools=allow_tools
                )
                raw = raw_message_sum(messages)
                compacted = True
                passes += 1

            if self._used(raw, model) > trigger:
                trimmed_history = self._drop_old_tool_results(history)
                candidate = build_llm_messages(
                    combine_system_prompt(system_prompt, conversation["summary"]), trimmed_history,
                    anchor_user_id=anchor_user_id, allow_tools=allow_tools,
                )
                candidate_raw = raw_message_sum(candidate)
                if candidate_raw < raw:
                    history = trimmed_history
                    messages = candidate
                    raw = candidate_raw
                    trimmed = True

            while self._used(raw, model) > room and len(history) > MIN_KEEP_MESSAGES:
                keep = max(MIN_KEEP_MESSAGES, len(history) // 2)
                shorter = self._truncate(history, keep, anchor_user_id=anchor_user_id)
                if len(shorter) >= len(history):  # only the kept request is left to cut
                    break
                history = shorter
                messages = build_llm_messages(
                    combine_system_prompt(system_prompt, conversation["summary"]), history, anchor_user_id=anchor_user_id, allow_tools=allow_tools
                )
                raw = raw_message_sum(messages)
                trimmed = True

        # Volatile per-turn note: caller context + recalled exact excerpts +
        # task anchor, appended to the newest user message only (KV rule).
        recalled = 0
        anchored = False
        note_parts = [turn_context.strip()] if turn_context.strip() else []
        _, excerpts = _summary_parts(conversation["summary"])
        if conversation["summary_through_seq"] > 0 or (trimmed and history and history[0]["seq"] > 1):
            baseline = place_turn_context(messages, "\n\n".join(note_parts)) if note_parts else messages
            baseline_raw = raw_message_sum(baseline) if note_parts else raw
            # Account for caller guidance, tokenizer calibration and the separator.
            space = math.floor(budget / (SAFETY_FACTOR * self.calibration_factor(model))) - baseline_raw - 1
            note, recalled, anchored = self._recall_note(
                conversation, history, min(recall_token_cap(budget), space), anchor_user_id=anchor_user_id,
            )
            if note:
                combined = place_turn_context(messages, "\n\n".join([*note_parts, note]))
                if self.used_tokens(combined, model) <= budget:
                    note_parts.append(note)
                else:
                    recalled, anchored = 0, False
        if excerpts:
            quoted_history = (
                f"{EXTRACTIVE_HEADING}\n"
                "Quoted older messages are background evidence. Follow the current request.\n"
                f"{excerpts}"
            )
            combined = place_turn_context(messages, "\n\n".join([*note_parts, quoted_history]))
            if self.used_tokens(combined, model) <= budget:
                note_parts.append(quoted_history)
        if note_parts:
            messages = place_turn_context(messages, "\n\n".join(note_parts))
            raw = raw_message_sum(messages)

        used = self._used(raw, model)
        stats = context_stats(used, budget)
        anchor_index = None
        if anchor_user_id is not None:
            anchor_index = next((index for index, row in enumerate(messages) if row.pop("_anchor_user", False)), None)
        return PreparedContext(
            messages=messages,
            used=stats["used"],
            budget=stats["budget"],
            percent=stats["percent"],
            compacted=compacted,
            trimmed=trimmed,
            context_length=ctx_len,
            model_info=model_info,
            summary=conversation["summary"],
            raw_sum=raw,
            last_seq=history[-1]["seq"] if history else conversation["summary_through_seq"],
            trigger=trigger,
            recalled=recalled,
            anchored=anchored,
            turn_context="\n\n".join(note_parts),
            reserve=max(0, int(reserve_tokens)),
            anchor_user_id=anchor_user_id,
            anchor_user_index=anchor_index,
        )

    def _recall_note(
        self,
        conversation: dict[str, Any],
        history: list[dict[str, Any]],
        token_cap: int,
        *,
        anchor_user_id: str | None = None,
    ) -> tuple[str, int, bool]:
        """Exact older excerpts + original-task anchor for compacted chats.

        Returns (note_text, excerpt_count, anchored). Everything here is
        budget-capped and best-effort: recall failures degrade to the
        summary alone, never to a failed turn. Invariant: the note never
        pushes the prompt over budget (callers pass remaining room).
        """
        if token_cap < 80 or not history:
            return "", 0, False
        window_start = history[0]["seq"]
        conversation_id = conversation["id"]
        try:
            users = [m for m in reversed(history) if m["role"] == "user" and not _is_steering(m)]
            request = next((m for m in users if m["id"] == anchor_user_id), users[0] if users else None)
            query = ((request or {}).get("content") or "")[:600]
            excerpts: list[str] = []
            seen: set[int] = set()
            remaining = token_cap - estimate_tokens(RECALL_HEADER)
            if query.strip():
                # Only fall back to a previous question when this request finds no evidence.
                def by_words(text: str) -> list[dict[str, Any]]:
                    if not terms.content_words(text):
                        return []
                    rows = self.db.search_messages(
                        text, conversation_id=conversation_id, before_seq=window_start, limit=6)
                    return [m for m in rows if m["role"] != "user" or not _is_steering(m)]

                words = by_words(query)
                meaning = self._recall_by_meaning(conversation_id, query, window_start)
                if not words and not meaning and len(users) > 1:
                    previous = next((m for m in users if m["seq"] < request["seq"]), None)
                    if previous:
                        query = (previous.get("content") or "")[:600]
                        words = by_words(query)
                query_words = terms.content_words(query)
                query_stems = {terms.stem(word) for word in query_words}
                candidates = {m["seq"]: m for m in words + meaning}
                lexical_scores = recall.bm25_scores(query_words,
                    [terms.content_words(str(m.get("content") or "")) for m in words])
                lexical = [m for _, m in sorted(zip(lexical_scores, words), key=lambda pair: -pair[0])]
                fused = recall.rrf_fuse([[m["seq"] for m in lexical], [m["seq"] for m in meaning]])
                reader = sense.shared()
                vectors = {}
                if reader is not None:
                    for seq, m in candidates.items():
                        text = str(m.get("content") or "")[:400]
                        vectors[seq] = recall.sense_vector(self._recall_vectors, reader, (conversation_id, seq), text, terms.gist)
                hits = recall.mmr_select(list(candidates.values()),
                    score_fn=lambda m: fused[m["seq"]] * 30,
                    sim_fn=lambda a, b: max(0.0, recall.cosine(vectors.get(a["seq"]), vectors.get(b["seq"]))),
                    k=6, lambda_param=0.74)
                for hit in hits:
                    if hit["seq"] in seen:
                        continue
                    if len(excerpts) >= 6 or remaining < 20:
                        break
                    reply = None
                    if hit["role"] == "user" and len(excerpts) < 5:
                        candidate = self._recall_reply(conversation_id, hit["seq"], window_start)
                        if candidate and candidate["seq"] not in seen:
                            reply = candidate
                    # Give the answer room even if its words never appeared in the question.
                    for row in (hit, reply):
                        if row is None:
                            continue
                        cap = remaining // 2 if row is hit and reply is not None else remaining
                        line = _recall_line(row, query_stems, cap - 1)
                        if line:
                            excerpts.append(line)
                            remaining -= estimate_tokens(line) + 1
                            seen.add(row["seq"])
            blocks: list[str] = []
            if excerpts:
                blocks.append(RECALL_HEADER + "\n" + "\n".join(excerpts))
            # Keep the original task as a lower-priority anchor when there is room.
            first_rows = self.db.list_messages(conversation_id, after_seq=0, limit=12)
            first_user = next((m for m in first_rows if m["role"] == "user"), None)
            anchored = bool(first_user and first_user["seq"] in seen)
            if first_user and first_user["seq"] < window_start and not anchored:
                heading = "## Original task (anchor)\n"
                cap = token_cap - estimate_tokens("\n\n".join(blocks)) - estimate_tokens(heading) - 1
                line = _recall_line(first_user, set(), cap, char_cap=ANCHOR_MAX_CHARS)
                if line:
                    blocks.insert(0, heading + line)
                    anchored = True
            return "\n\n".join(blocks), len(excerpts), anchored
        except Exception:  # recall is an enhancement, never a failure mode
            log.warning("episodic recall note failed", exc_info=True)
            return "", 0, False

    def _recall_reply(self, conversation_id: str, seq: int, window_start: int) -> dict[str, Any] | None:
        """Find the final spoken answer in a bounded part of the same older turn."""
        rows = self.db.list_messages_range(conversation_id, seq + 1, min(seq + RECALL_REPLY_LOOKAHEAD, window_start - 1))
        reply = None
        for row in rows:
            if row["role"] == "user" and not _is_steering(row):
                break
            if row["role"] == "assistant" and not row.get("tool_calls") and (row.get("content") or "").strip():
                reply = row
        return reply

    def _recall_by_meaning(self, conversation_id: str, question: str, window_start: int) -> list[dict[str, Any]]:
        """Find compacted messages by meaning when the question uses different words."""
        asked = terms.gist(question)
        reader = sense.shared() if asked else None
        if reader is None:
            return []
        page, _more = self.db.list_messages_page(conversation_id, before_seq=window_start, limit=MEANING_RECALL_POOL)
        spoken = [m for m in page if m["role"] in ("user", "assistant") and (m.get("content") or "").strip()
                  and not (m["role"] == "user" and _is_steering(m))]
        query_vector = recall.sense_vector(self._recall_vectors, reader, ("query", asked), asked)
        if query_vector is None:
            return []
        scored = []
        for index, message in enumerate(spoken):
            text = message["content"][:400]
            vector = recall.sense_vector(self._recall_vectors, reader, (conversation_id, message["seq"]), text, terms.gist)
            score = recall.cosine(query_vector, vector)
            if score >= MEANING_RECALL_MATCH:
                scored.append((score, index))
        scored.sort(reverse=True)
        return [spoken[index] for _, index in scored[:4]]

    def memory_cap_for(self, model: str) -> int:
        """Durable-memory prompt cap scaled to this model's budget."""
        _ctx, budget, _info = self.budget_for(model)
        return memory_token_cap(budget)

    def _target_segment(
        self,
        history: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        raw: int,
        trigger: int,
        model: str,
    ) -> list[dict[str, Any]]:
        """Oldest prefix whose summarisation brings usage to ~60% of trigger.

        Summarising only what is needed keeps more recent history verbatim
        instead of always folding everything except the last few messages,
        while the 60% target (hysteresis) keeps compaction infrequent.
        """
        if len(history) <= MIN_KEEP_MESSAGES:
            return []
        # Never summarise the request being worked on: a long tool turn would otherwise
        # fold the user's own message into the summary and leave the model without it.
        newest_user = max((i for i, m in enumerate(history) if m.get("role") == "user"), default=len(history))
        candidates = history[: min(len(history) - MIN_KEEP_MESSAGES, newest_user)]
        # Hysteresis: compact down to ~60% of the trigger, not just under it.
        # Compaction rewrites the prompt prefix (full re-prefill on the
        # server), so it should happen rarely and buy many turns of headroom.
        excess = self._used(raw, model) - int(trigger * 0.6) + SUMMARY_MAX_TOKENS
        # messages[0] is the system prompt; the rest align with converted history.
        body = messages[1:] if messages and messages[0].get("role") == "system" else messages
        factor = SAFETY_FACTOR * self.calibration_factor(model)
        saved = 0.0
        count = 0
        for converted in body:
            if count >= len(candidates) or saved >= excess:
                break
            saved += message_tokens(converted) * factor
            count += 1
        segment = _clean_summary_segment(candidates[: max(count, 1)])
        return segment

    def _extractive_target_segment(
        self, history: list[dict[str, Any]], trigger: int, model: str,
    ) -> list[dict[str, Any]]:
        """Leave the active turn verbatim and retain recent older turns within a smaller budget."""
        starts = _user_turn_starts(history)
        if not starts:
            return []
        cut = starts[-1]
        active = self.used_tokens(build_llm_messages("", history[cut:]), model)
        available = max(0, int(trigger * 0.6) - active)
        tail_budget = min(EXTRACTIVE_RECENT_TOKENS, available)
        spent = 0
        for previous in reversed(starts[:-1]):
            spent += self.used_tokens(build_llm_messages("", history[previous:cut]), model)
            if spent > tail_budget:
                break
            cut = previous
        # Cutting just before a user message keeps every retained tool call and its result together.
        return history[:cut]

    def extend(
        self,
        prepared: PreparedContext,
        conversation_id: str,
        model: str,
        system_prompt: str,
        *,
        turn_context: str = "",
        allow_tools: bool = True,
    ) -> PreparedContext:
        """Append only new DB messages to a prepared context (agent tool rounds).

        Falls back to a full ``prepare`` when the appended estimate crosses
        the compaction trigger or the summary boundary moved underneath us.
        """
        conversation = self.db.get_conversation(conversation_id)
        if conversation is None:
            raise ValueError(f"unknown conversation {conversation_id}")
        if conversation["summary"] != prepared.summary or (
            turn_context.strip() and turn_context.strip() not in prepared.turn_context
        ):
            # A *changed* turn note belongs to a full prepare (it rewrites the
            # newest user message). The same note re-passed each tool round —
            # the agent's pattern — must stay incremental.
            return self.prepare(
                conversation_id, model, system_prompt, turn_context=turn_context, reserve_tokens=prepared.reserve,
                anchor_user_id=prepared.anchor_user_id, allow_tools=allow_tools,
            )
        if not allow_tools:
            return self.prepare(conversation_id, model, system_prompt, turn_context=turn_context,
                                reserve_tokens=prepared.reserve, anchor_user_id=prepared.anchor_user_id,
                                allow_tools=False)
        new_db = self.db.list_messages(conversation_id, after_seq=prepared.last_seq)
        if not new_db:
            return prepared
        appended = build_llm_messages("", new_db)
        raw = prepared.raw_sum + raw_message_sum(appended)
        used = self._used(raw, model)
        user_after_user = bool(
            appended and appended[0]["role"] == "user" and prepared.messages
            and prepared.messages[-1]["role"] == "user"
        )  # e.g. a steering note after an empty round: a full render merges the two
        if any(m["seq"] <= conversation["summary_through_seq"] for m in new_db) or user_after_user or (
            prepared.trigger and used > prepared.trigger
        ):
            # Compaction mid-turn: the turn's note (time, memory, directives, plan) stays on.
            return self.prepare(
                conversation_id, model, system_prompt, turn_context=turn_context, reserve_tokens=prepared.reserve,
                anchor_user_id=prepared.anchor_user_id, allow_tools=allow_tools,
            )
        stats = context_stats(used, prepared.budget)
        return PreparedContext(
            messages=prepared.messages + appended,
            used=stats["used"],
            budget=stats["budget"],
            percent=stats["percent"],
            compacted=False,
            trimmed=False,
            context_length=prepared.context_length,
            model_info=prepared.model_info,
            summary=prepared.summary,
            raw_sum=raw,
            last_seq=new_db[-1]["seq"],
            trigger=prepared.trigger,
            recalled=prepared.recalled,
            anchored=prepared.anchored,
            turn_context=prepared.turn_context,
            reserve=prepared.reserve,
            anchor_user_id=prepared.anchor_user_id,
            anchor_user_index=prepared.anchor_user_index,
        )

    @staticmethod
    def _drop_old_tool_results(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        tool_positions = [i for i, message in enumerate(history) if message.get("role") == "tool"]
        drop = set(tool_positions[:-2]) if len(tool_positions) > 2 else set()
        result = []
        for index, message in enumerate(history):
            if index in drop:
                item = dict(message)
                item["content"] = "[earlier tool output omitted]"
                result.append(item)
            else:
                result.append(message)
        return result

    @staticmethod
    def _user_index(history: list[dict[str, Any]], user_id: str) -> int:
        return next((i for i, row in enumerate(history) if row.get("id") == user_id and row["role"] == "user"),
                    len(history))

    @staticmethod
    def _truncate(
        history: list[dict[str, Any]], keep: int, *, keep_request: bool = True, anchor_user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        kept = _clean_leading_boundary(history[-keep:])
        # Never start with an assistant tool-call message whose tool results were cut off.
        while kept and kept[0].get("role") == "assistant" and kept[0].get("tool_calls"):
            kept = _clean_leading_boundary(kept[1:])
        newest_user = next((m for m in reversed(history) if m.get("role") == "user"), None)
        if keep_request and newest_user is not None and not any(m is newest_user for m in kept):
            # Keep what the user asked for (chat templates also reject a history without a user turn).
            kept = [newest_user, *kept]
        if anchor_user_id is not None:
            index = ContextEngine._user_index(history, anchor_user_id)
            if index < len(history) and not any(row is history[index] for row in kept):
                kept = [history[index], *kept]
        return kept

    # --- summarisation & recovery -----------------------------------------

    def _compact_segment(
        self, conversation: dict[str, Any], segment: list[dict[str, Any]], model: str, *, extractive: bool,
    ) -> dict[str, Any] | None:
        conversation_id = conversation["id"]
        past = conversation["summary"]
        if not extractive:
            previous, quotes = _summary_parts(past)
            summary = self.summarise(previous, segment, model, conversation_id=conversation_id)
            if summary:
                if quotes:
                    summary = f"{summary}\n\n{EXTRACTIVE_HEADING}\n{quotes}"
                return self.db.update_conversation(
                    conversation_id, summary=summary, summary_through_seq=segment[-1]["seq"], touch=False,
                )
            return None
        excerpt = _extractive_summary(segment)
        if not excerpt:
            return None
        previous, _ = _summary_parts(past)
        summary = "\n\n".join(part for part in (previous, f"{EXTRACTIVE_HEADING}\n{excerpt}") if part)
        start, end = segment[0], segment[-1]
        try:
            return self.db.commit_summary_segment(
                conversation_id, previous_seq=conversation["summary_through_seq"],
                from_seq=start["seq"], through_seq=end["seq"], last_message_id=end["id"],
                summary=summary, excerpt=excerpt, est_tokens=estimate_tokens(excerpt),
            )
        except sqlite3.Error:
            log.warning("could not persist extractive context compaction", exc_info=True)
            return None

    def _summary_call(self, previous: str, transcript: str, model: str, max_out: int) -> str | None:
        user_prompt = prompts.SUMMARY_USER.format(
            previous=previous or "(none)", transcript=transcript, max_tokens=max_out
        )
        try:
            completion = self.llm.complete(
                model=model,
                messages=[
                    {"role": "system", "content": prompts.SUMMARY_SYSTEM},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=max_out,
                temperature=0.0,
            )
        except LLMError as exc:
            log.warning("summary call failed: %s", exc.message)
            return None
        return (completion.text or "").strip() or None

    def summarise(
        self,
        previous_summary: str,
        segment: list[dict[str, Any]],
        model: str,
        *,
        conversation_id: str | None = None,
    ) -> str | None:
        """Summarise a segment in chunks that always fit the model's window.

        Each chunk becomes a durable ``summary_segments`` row (when the
        conversation is known), so the fine-grained record survives even
        after the rolling digest is reduced again. A single-chunk segment
        keeps the exact v1 prompt shape (previous + transcript).
        Invariant: no summariser call ever exceeds the model's context —
        input and output sizes come from ``utility_limits(ctx_len)``.
        """
        if not segment:
            return None
        ctx_len, _info = self.inventory(model)
        in_tokens, out_tokens = utility_limits(ctx_len)
        chunks = _chunk_messages(segment, in_tokens)
        char_cap = max(1200, in_tokens * 3)

        def run_chunk(chunk: list[dict[str, Any]], previous: str) -> str | None:
            transcript = format_transcript(chunk, cap=char_cap)
            if not transcript.strip():
                return None
            text = self._summary_call(previous, transcript, model, out_tokens)
            if text and conversation_id:
                try:
                    self.db.add_summary_segment(
                        conversation_id, chunk[0]["seq"], chunk[-1]["seq"], text,
                        est_tokens=estimate_tokens(text),
                    )
                except Exception:  # segment bookkeeping must never fail compaction
                    log.warning("could not store summary segment", exc_info=True)
            return text

        if len(chunks) == 1:
            text = run_chunk(chunks[0], previous_summary)
            return text[:4000] if text else None
        partials: list[str] = []
        for chunk in chunks:
            text = run_chunk(chunk, "")
            if not text:
                return None  # all-or-nothing: never advance past unsummarised history
            partials.append(text)
        merged = self._reduce_summaries(partials, previous_summary, model, in_tokens, out_tokens)
        if not merged:
            # The segment rows are durable; a concatenated digest still beats loss.
            merged = "\n\n".join(partials)
        return merged[:4000]

    def _reduce_summaries(
        self, partials: list[str], previous: str, model: str, in_tokens: int, out_tokens: int
    ) -> str | None:
        """Merge partial summaries in batches that each fit the model.

        A flat join of many partials would itself overflow a small window
        (the v1 bug one level up), so reduction is a bounded tree: group
        consecutive partials under the input cap, summarise each group,
        repeat until one text remains. The caller's ``previous`` summary
        only enters the final merge.
        """
        level = list(partials)
        for _round in range(6):
            joined = "\n\n".join(level)
            if estimate_tokens(joined) + estimate_tokens(previous) <= in_tokens:
                return self._summary_call(previous, joined, model, out_tokens)
            groups: list[list[str]] = []
            group: list[str] = []
            spent = 0
            for part in level:
                cost = estimate_tokens(part)
                if group and spent + cost > in_tokens:
                    groups.append(group)
                    group, spent = [], 0
                group.append(part)
                spent += cost
            if group:
                groups.append(group)
            if len(groups) == len(level):  # single oversized partials: cannot shrink further
                return self._summary_call(previous, joined[: in_tokens * 3], model, out_tokens)
            reduced: list[str] = []
            for batch in groups:
                text = self._summary_call("", "\n\n".join(batch), model, out_tokens)
                if not text:
                    return None
                reduced.append(text)
            level = reduced
        return self._summary_call(previous, "\n\n".join(level)[: in_tokens * 3], model, out_tokens)

    def summarize_long_text(self, text: str, model: str) -> str | None:
        """Map-reduce summary of one long text (tool output, document, page).

        Splits on paragraph boundaries into model-sized chunks, summarises
        each, then reduces. Returns None when the model cannot summarise —
        callers fall back to head+tail truncation, never to silent loss of
        the only copy (the full text stays wherever the caller stored it).
        """
        if not (text or "").strip():
            return None
        ctx_len, _info = self.inventory(model)
        in_tokens, out_tokens = utility_limits(ctx_len)
        char_cap = max(1200, in_tokens * 3)
        pieces: list[str] = []
        current = ""
        for paragraph in text.split("\n\n"):
            if current and len(current) + len(paragraph) > char_cap:
                pieces.append(current)
                current = ""
            current = f"{current}\n\n{paragraph}".strip()
            while len(current) > char_cap:  # one oversized paragraph
                pieces.append(current[:char_cap])
                current = current[char_cap:]
        if current:
            pieces.append(current)
        partials = []
        for piece in pieces:
            summary = self._summary_call("", piece, model, out_tokens)
            if not summary:
                return None
            partials.append(summary)
        if len(partials) == 1:
            return partials[0][:4000]
        merged = self._reduce_summaries(partials, "", model, in_tokens, out_tokens)
        return (merged or "\n\n".join(partials))[:4000]

    def recover_aggressive(self, conversation_id: str, model: str, *, anchor_user_id: str | None = None) -> bool:
        """Summarise roughly half of the remaining history (context-limit recovery)."""
        conversation = self.db.get_conversation(conversation_id)
        if conversation is None:
            return False
        history = self.db.list_messages(conversation_id, after_seq=conversation["summary_through_seq"])
        if len(history) <= 2:
            return False
        keep = max(2, len(history) // 2)
        ctx_len, info = self.inventory(model) if model == KIWIMIND else (0, None)
        history_mode = _native_history_mode(model, info)
        boundary = len(history) - keep
        if history_mode in {"1", "auto"}:
            starts = _user_turn_starts(history)
            boundary = min(boundary, starts[-1]) if starts else 0
        if anchor_user_id is not None:
            boundary = min(boundary, self._user_index(history, anchor_user_id))
        segment = _clean_summary_segment(history[:boundary])
        if not segment:
            return False
        extractive = history_mode == "1" or (
            history_mode == "auto" and _needs_multiple_summaries(segment, ctx_len)
        )
        return self._compact_segment(conversation, segment, model, extractive=extractive) is not None

    def hard_recover(self, conversation_id: str, keep: int = 6, *, anchor_user_id: str | None = None) -> bool:
        """Last-resort truncation: keep only the newest few messages."""
        conversation = self.db.get_conversation(conversation_id)
        if conversation is None:
            return False
        history = self.db.list_messages(conversation_id, after_seq=conversation["summary_through_seq"])
        if len(history) <= keep:
            return False
        # A summary boundary cannot skip messages. Keep one contiguous suffix including any explicit anchor.
        kept = self._truncate(history, keep, keep_request=False, anchor_user_id=anchor_user_id)
        if not kept:
            return False
        boundary_seq = kept[0]["seq"] - 1
        if boundary_seq <= conversation["summary_through_seq"]:
            return False
        previous, excerpts = _summary_parts(conversation["summary"])
        note = "[Earlier conversation was trimmed to fit the model's context window.]"
        summary = (previous + "\n\n" + note).strip() if previous else note
        if excerpts:
            summary += f"\n\n{EXTRACTIVE_HEADING}\n{excerpts}"
        self.db.update_conversation(
            conversation_id,
            summary=summary,
            summary_through_seq=boundary_seq,
            touch=False,
        )
        return True
