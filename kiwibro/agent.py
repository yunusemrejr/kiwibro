"""Agent loop: one worker thread per turn, SSE queue, tools, approvals, abort."""

from __future__ import annotations

import ast
import inspect
import json
import logging
import os
import queue
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from itertools import groupby
from pathlib import Path
from typing import Any, Callable, Iterator

from . import (
    adapters, autofacts, checkpoints, components, compute, config, connectivity, delegate, directives, guard, guidance, inference, grounding, knowledge, ledger, library, lookfirst, pagecheck, pageloop, plan, prompts, reactions, readings, recall, research, safety,
    preview, sessions, shape, specialists, steer, syntaxcheck, terms, textfacts, toolcall, tools, weather, workspaces, safemode, media,
    visual_action, visual_brief,
)
from .context import (
    COMPACT_TRIGGER, ContextEngine, PreparedContext, build_llm_messages, combine_system_prompt, compute_budget,
    estimate_tokens,
)
from .db import Database
from .llm import (
    ADAPTER_TASK, ADAPTERS_OFF, ChatResult, ContextLimitError, LLMError, LLMClient, bind_turn,
    TurnAborted,
)
from .memory import MemoryEngine
from .mind import KIWIMIND
from .mind.conductor import manual_text
from . import notes as notes_module
from .notes import Notebook
from .sandbox import LIST_MAX_DEPTH, SandboxError, Workspace
from .search import SearchEngine
from .tools import ToolContext, ToolResult

log = logging.getLogger(__name__)


def _keep(record: Callable[..., Any], *args: Any) -> None:
    """Write to the session ledger. The ledger helps long conversations; it must never stop a turn."""
    try:
        record(*args)
    except Exception:  # noqa: BLE001 - any failure here is only a lost ledger line
        log.exception("session ledger entry was not written")

NOTES_HEADER = "Notes the user kept that may bear on this message (use the note tool for the full text):"


# Shares of the message budget: the tool schemas may take at most this much of it (else
# a smaller set is sent), and one user message at most this much (else it is paged).
TOOLS_SHARE_MAX = 0.35
USER_MESSAGE_SHARE = 0.4
# Reply cap while a planned document is still unwritten (thinking + the whole file in one call).
WRITE_ROUND_MAX_TOKENS = 6144
DIRECT_IMAGE_ENV = "KIWIBRO_NATIVE_DIRECT_IMAGE"
DIRECT_IMAGE_TOKENS = 1280  # pinned Gemma 4 projector allows 1,120 image tokens, plus template overhead
WRITE_RETRY_MAX_TOKENS = 2600
WRITTEN_NOTE_MIN_CHARS = 40  # a reply shorter than this is a remark, not the note that was asked for
LATE_NOTE_PASSES = 2  # times a turn that is over answers the steering notes that arrived after its last reply
LATE_NOTE_ROUNDS = 3  # generations one such answer may take (tool calls included)
HELPER_AFTER_FAILED_REPAIRS = 2  # failed repairs of Kiwi Mind's replies in one turn before the helper leads
LOOK_TOOLS = ("system_info", "disk_usage", "list_files", "git")  # read-only looks at the user's own computer
MEASURES = ("system_info", "disk_usage")  # looks whose arguments say everything: a retry makes them again as they were


class BusyError(Exception):
    """A turn is already running for this conversation."""


class ConversationNotFound(Exception):
    """Unknown conversation id."""


_LEADING_NOISE = re.compile(
    r"^(?:(?:please|pls|kindly|hey|hi|hello|ok|okay|so|now|just)\b[\s,]+)+", re.IGNORECASE
)
_MODEL_PART = r"[a-z0-9][a-z0-9_-]*(?:\.[a-z0-9][a-z0-9_-]*)*"
_MODEL_LABEL = r"(?:the\s+)?(?:exact\s+)?(?:helper|model)\s+"
_NAMED_DELEGATE = re.compile(
    rf"^(?:only\s+)?(?:ask|delegate\s+(?:only\s+)?to|use(?=\s+(?:only\s+)?{_MODEL_LABEL}))"
    rf"\s+(?:only\s+)?(?P<label>{_MODEL_LABEL})?"
    rf"(?P<quote>[\x60\"“'])?(?P<model>{_MODEL_PART}(?:/{_MODEL_PART})?(?:[@:]{_MODEL_PART})?)"
    r"[\x60\"”']?(?=\s|[,.;:!?]|$)",
    re.IGNORECASE,
)
_DELEGATE_UNAVAILABLE = r"if\s+[^?!,;\n]{0,120}?\b(?:unavailable|not (?:available|installed)|fails?)\b"
_DELEGATE_CHOICE = (
    rf"(?:[\x60\"“']?{_MODEL_PART}/{_MODEL_PART}(?:[@:]{_MODEL_PART})?[\x60\"”']?|"
    rf"[\x60\"“']{_MODEL_PART}[\x60\"”']|"
    r"(?:(?:another|a different|any|an available)\s+(?:(?:available|installed|local)\s+)*|"
    r"(?:the|my)\s+(?:selected|configured|default)\s+)(?:helper|model)\b)"
)
_DELEGATE_ALTERNATIVE = rf"(?:use|try|ask|fall back to|delegate to)\s+{_DELEGATE_CHOICE}"
_DELEGATE_FALLBACK = re.compile(
    rf"^\s+or\s+(?:{_DELEGATE_ALTERNATIVE}|{_DELEGATE_CHOICE})|"
    rf"(?:^|\n|(?<=[,.!?;])\s+)(?:but\s+)?"
    rf"(?:(?:otherwise|{_DELEGATE_UNAVAILABLE})[,\s]+(?:then\s+)?(?:you\s+(?:can|may)\s+)?{_DELEGATE_ALTERNATIVE}"
    rf"|{_DELEGATE_ALTERNATIVE}\s+{_DELEGATE_UNAVAILABLE}|you\s+(?:can|may)\s+{_DELEGATE_ALTERNATIVE})",
    re.IGNORECASE,
)


def _named_delegate(message: str) -> str | None:
    """An exact model in a direct delegation request, unless the user allows a fallback."""
    request = _REQUEST_PREFIX.sub("", _LEADING_NOISE.sub("", message.lstrip()))
    match = _NAMED_DELEGATE.match(request)
    if match is None:
        return None
    model = match["model"]
    if "/" not in model and not match["quote"] and not (match["label"] and re.search(r"[\d_@:-]", model)):
        return None
    return None if _DELEGATE_FALLBACK.search(request[match.end():]) else model


_FILLER_PREFIX = re.compile(
    r"^(?:there\s+(?:has|have)\s+been|there\s+(?:is|are|was|were)|what(?:'s|\s+is)?\s+"
    r"(?:happened|happening|going\s+on)(?:\s+(?:yesterday|today|recently|lately|this\s+week"
    r"|last\s+(?:night|week|month)))?)\s+(?:a\s+|an\s+|the\s+)?",
    re.IGNORECASE,
)
_LEADING_PREPOSITION = re.compile(
    r"^(?:from|about|regarding|in|on|at|by|for|to|with)\s+", re.IGNORECASE
)
_REQUEST_PREFIX = re.compile(
    r"^(?:(?:can|could|would|will)\s+you(?:\s+please)?|i\s+(?:want|need)\s+you\s+to"
    r"|i'd\s+like\s+you\s+to|i\s+would\s+like\s+you\s+to"
    r"|(?:can|could)(?=\s+(?:search|find|look|write|make|create|help|explain|show|give|check|fix|build"
    r"|summari[sz]e)\b))\s+",
    re.IGNORECASE,
)
_TOOL_PREFIX = re.compile(
    r"^(?:please\s+)?(?:use|call|invoke|run)\s+(?:the\s+)?[\w.\-]+(?:\s+tool)?\s*(?:to\s+)?",
    re.IGNORECASE,
)
_SEARCH_PREFIX = re.compile(
    r"^(?:please\s+)?(?:search|look\s+up|find|google)\s+(?:the\s+web\s+)?(?:for\s+)?",
    re.IGNORECASE,
)
_REPLY_PREFIX = re.compile(
    r"^(?:please\s+)?(?:reply|respond|answer|say|output|tell\s+me|tell)\b"
    r"(?:\s+(?:with|only|just|exactly|back|me))*\s*:?\s*",
    re.IGNORECASE,
)
_TRAILING_STOPWORDS = {
    "a",
    "about",
    "into",
    "lately",
    "like",
    "recently",
    "an",
    "and",
    "as",
    "at",
    "but",
    "by",
    "for",
    "from",
    "in",
    "is",
    "of",
    "on",
    "or",
    "so",
    "than",
    "that",
    "the",
    "then",
    "this",
    "to",
    "was",
    "were",
    "with",
}
_TITLE_BLACKLIST = (
    "the user",
    "user wants",
    "user asked",
    "user wants me",
    "chat title",
    "conversation title",
    "write a",
    "the assistant",
    "assistant should",
    "here is",
    "sure,",
    "based on the",
    "prompt",
    "titled",
    "i will",
)


_PATH_LIKE = re.compile(r"[\w~+./-]+")


def _files_named(text: str, root: Path) -> set[str]:
    """The files and folders under ``root`` that ``text`` names by a path with a dot or a slash in it
    (``notes.txt``, ``src/app.py``). A bare word is not a file name, and nothing outside ``root`` counts."""
    base = root.resolve()
    found: set[str] = set()
    for token in _PATH_LIKE.findall(text or "")[:400]:
        name = token.removeprefix("./").rstrip("./")
        if not name or name.startswith("/") or ("." not in name and "/" not in name) or ".." in name.split("/"):
            continue
        try:
            target = (base / name).resolve()
            if target != base and target.is_relative_to(base) and target.exists():
                found.add(str(target.relative_to(base)))
        except (OSError, ValueError):
            continue
    return found


def derive_title(message: str) -> str:
    """Deterministic, fast conversation title from the first user message."""
    text = " ".join((message or "").split()).strip()
    for _pass in range(4):
        before = text
        for pattern in (
            _LEADING_NOISE,
            _REQUEST_PREFIX,
            _TOOL_PREFIX,
            _REPLY_PREFIX,
            _SEARCH_PREFIX,
            _FILLER_PREFIX,
            _LEADING_PREPOSITION,
        ):
            text = pattern.sub("", text).strip()
        if text == before:
            break
    text = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0]
    clause = re.split(r"\s*[,;]\s+", text, maxsplit=1)[0]
    if len(clause.split()) >= 2:
        text = clause
    text = text.strip("\"'\u201c\u201d\u2018\u2019`.,:;!?()[]{} ")
    if not text:
        return "New chat"
    words = text.split()[:5]
    while words and words[-1].lower() in _TRAILING_STOPWORDS:
        words.pop()
    title = " ".join(words).strip(" \"'\u201c\u201d\u2018\u2019`.,:;!?()[]{}")
    if len(title) > 40:
        title = title[:40].rstrip(" ,.;:-")
    if not title:
        return "New chat"
    return title[:1].upper() + title[1:]


_SMALL_TALK = frozenset(
    "good morning afternoon evening night day sup yo hola merhaba selam test testing whats up new chat howdy "
    "greetings hii hiii heyy there bye".split()
)


REPEAT_MIN_WORDS = 8  # a shorter text is a preface ("Let me look that up"), not an answer
REPEAT_SHARE = 0.6  # of its content words found again in the final reply


def _says_again(earlier: str, final: str) -> bool:
    """Whether ``final`` covers what ``earlier`` (written in the same turn) already said."""
    said, now = set(terms.content_words(earlier)), set(terms.content_words(final))
    return len(said) >= REPEAT_MIN_WORDS and len(said & now) >= REPEAT_SHARE * len(said)


def is_small_talk_title(title: str) -> bool:
    """A title that names no topic ("Hi", "How's it going", "Good morning")."""
    return not [word for word in terms.content_words(title) if word not in _SMALL_TALK]


def retitle_small_talk_chats(db: Database) -> int:
    """Give auto-titled chats that opened with small talk the title of their first real
    request (chats from before re-titling existed). Returns how many were renamed."""
    renamed = 0
    for conversation in db.list_conversations():
        if not conversation.get("title_auto") or not is_small_talk_title(conversation.get("title") or ""):
            continue
        request = next((
            m for m in db.list_messages(conversation["id"], limit=40)
            if m.get("role") == "user" and len(terms.content_words(m.get("content") or "")) >= 3
        ), None)
        title = derive_title(request["content"]) if request else ""
        if title and not is_small_talk_title(title):
            db.update_conversation(conversation["id"], title=title, touch=False)
            renamed += 1
    return renamed


def validate_llm_title(text: str | None, *, prompt_text: str = "") -> str | None:
    """Accept a model-written title only if it looks like a real title."""
    if not text:
        return None
    first = next((line for line in str(text).strip().splitlines() if line.strip()), "")
    first = " ".join(first.split()).strip("\"'\u201c\u201d\u2018\u2019` ")
    if first.lower().startswith("title:"):
        first = first[6:].strip()
    first = first.rstrip(".:;,!?")
    if not first or len(first) > 40 or ":" in first:
        return None
    if not any(char.isalpha() for char in first):
        return None
    words = first.split()
    if not 2 <= len(words) <= 6:
        return None
    lowered = first.lower()
    if any(bad in lowered for bad in _TITLE_BLACKLIST):
        return None
    if prompt_text and SequenceMatcher(None, lowered, prompt_text.lower()).ratio() >= 0.55:
        return None
    return first


@dataclass
class Approval:
    id: str
    conversation_id: str
    tool: str
    args: dict[str, Any]
    event: threading.Event = field(default_factory=threading.Event)
    decision: str | None = None


# Small models can loop on failing tool calls (e.g. guessing absolute paths) until the
# round limit: coach them after a few failures in a row, then refuse further calls so
# they answer. Refusing (not removing the tools) keeps the KV-cached prefix intact.
FAILURE_COACH_AT = 3
FAILURE_PAUSE_AT = 6


def _directives_note(db: Database, conversation_id: str) -> str:
    """The directive ledger's per-turn note ('' when it would add nothing)."""
    try:
        return directives.render_note(db, conversation_id)
    except Exception:  # the ledger must never break a turn
        log.warning("directive note failed", exc_info=True)
        return ""


# Always offered in text-protocol mode: deterministic helpers small models need most.
_TEXT_MODE_EXTRA = ("calculate", "doc_search", "doc_read")
_NATIVE_TEXT = frozenset({
    ".md", ".markdown", ".txt", ".text", ".csv", ".tsv", ".json", ".jsonl", ".yaml", ".yml",
    ".xml", ".ini", ".toml", ".log", ".py", ".js", ".ts", ".sh", ".html", ".htm",
})
_LITERAL_FIELD = r"[A-Za-z][A-Za-z0-9_-]*(?:[ \t]+[A-Za-z0-9][A-Za-z0-9_-]*)*"
_NATIVE_READ = re.compile(
    r"""^read\s+(?:(?:the\s+)?file\s+)?(?P<path>\x60[^\x60\n]+\x60|"[^"\n]+"|'[^'\n]+'|[^\s,;]+?)"""
    r"(?:\s+with\s+(?:the\s+)?(?:file[- ]reading tool|read_file))?"
    rf"(?:\.\s+reply\s+with\s+(?:only\s+(?:its|the)\s+(?P<field>{_LITERAL_FIELD})|[^.,;!?\n]+))?[.!?]?$",
    re.I,
)
_LITERAL_VALUE_LINE = re.compile(
    rf"(?P<label>{_LITERAL_FIELD}):[ \t]+(?P<value>[+-]?[A-Za-z0-9]+(?:[ ._-][A-Za-z0-9]+)*)[ \t]*",
)
_REPO_INSPECTION = re.compile(
    r"""^(?:please[ \t]+)?in[ \t]+(?P<quote>[`"']?)(?P<path>(?:\./)?(?:[A-Za-z0-9_-][A-Za-z0-9_.-]*/)+)"""
    r"(?P=quote),[ \t]+(?:please[ \t]+)?(?:inspect|trace|review)[ \t]+(?P<subject>.+)$",
    re.I | re.S,
)
_REPO_OTHER_ACTION = re.compile(
    r"(?:^|[.!?;,\n]|\b(?:and|then|also|before|after|to)\b)\s*(?:please\s+)?"
    r"(?:add|alter|apply|build|change|commit|compile|copy|create|delete|deploy|download|edit|execute|"
    r"fix|format|generate|implement|install|launch|modify|move|open|patch|publish|push|refactor|remove|rename|"
    r"replace|rewrite|run|save|send|switch|test|update|upload|write)\b",
    re.I,
)
_REPO_LIST_REFUSAL = re.compile(
    r"\b(?:do not|don['’]t|never|skip|without)\s+(?:list(?:ing)?|scan(?:ning)?|inventory|open(?:ing)?)\b|"
    r"\b(?:only\s+(?:read|inspect)|(?:read|inspect)\s+only)\b",
    re.I,
)
_REPO_SHARED_SOURCE = re.compile(
    r"(?:^|[.,!?;\n]|\b(?:and|then)\b)\s*(?:please\s+)?(?:read|inspect|trace)\b"
    r"[^.!?;\n]{0,80}\b(?:shared|common|imported)\b"
    r"[^.!?;\n]{0,50}\b(?:implementation|definition|module|source|dependency)\b",
    re.I,
)
_REPO_READ_REFUSAL = re.compile(
    r"\b(?:do not|don['’]t|never|skip|without)\s+(?:read\w*|inspect\w*|follow\w*|trac\w*)\b|"
    r"\b(?:only\s+(?:if|once|when|after)|unless|until|ask\s+(?:me|first)|wait\s+for\s+(?:me|my approval))\b",
    re.I,
)
_DOTTED_PYTHON_MODULE = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+", re.ASCII)
_RENDER_REQUEST = re.compile(
    r"(?:^|[.!?;\n]|\b(?:and|then)\b)\s*(?:please\s+)?(?:"
    r"use\s+`?look_at_page`?\s+to\s+(?:check|verify|inspect)\b|"
    r"(?:check|verify|inspect|look at)\s+(?:the\s+)?(?:phone\s+preview|saved\s+render|rendered\s+(?:page|output)|"
    r"render\s+of\s+the\s+(?:page|file)|saved\s+page\s+(?:(?:using|with)\s+`?look_at_page|in\s+the\s+browser))\b)",
    re.I,
)
_CODE_FENCES = re.compile(r"```.*?(?:```|\Z)", re.S)
_COMMAND_CWD = re.compile(r"in[ \t]+(.+)|with[ \t]+(.+)[ \t]+as[ \t]+the[ \t]+working[ \t]+directory", re.I)
_RENDER_REFUSAL = re.compile(
    r"\b(?:do not|don['’]t|never|skip|without)\b[^.!?;\n]{0,80}\b(?:check\w*|verif\w*|inspect\w*|"
    r"look\s+at|render\w*|preview\w*|look_at_page)\b", re.I,
)
_PAGE_REPLY_REQUEST = re.compile(
    r"\b(?:tell me|let me know|give me|reply with)\b|\?|"
    r"(?:^|[.!?;\n]|\b(?:and|then)\b)\s*(?:please\s+)?(?:report|reply|answer|explain|summari[sz]e)\b",
    re.I,
)
_REQUESTED_REPEAT = re.compile(r"\b(?:twice|two times|two passes|repeat|again|re-?run|second pass)\b", re.I)
_GEMMA_TOOL_MARKERS = ("<|tool_call>", "<tool_call|>")
_NATIVE_LITERAL_REPLY = re.compile(
    r"(?:please[ \t]+)?(?:answer|reply|respond|say|output)[ \t]+(?:with[ \t]+)?"
    r"(?:in[ \t]+)?exactly[ \t]+(?:"
    r"one[ \t]+word:[ \t]+[A-Za-z0-9][A-Za-z0-9_-]{0,63}|"
    r"`[^`\r\n]{1,128}`|\"[^\"\r\n]{1,128}\"|“[^”\r\n]{1,128}”)",
    re.I,
)
_HINGED_PANEL_REQUEST = re.compile(
    r"(?:please\s+)?(?:create|make|build)\s+(?P<quote>`?)"
    r"(?P<filename>[a-z0-9][a-z0-9_-]{0,95}\.html?)(?P=quote)\s+as\s+a\s+(?:3d\s+)?"
    r"hinged\s+panel\s+with\s+a\s+(?P<edge>top|bottom|left|right)(?:-edge)?\s+hinge\.?",
    re.I,
)
_HTML_BUILD_START = re.compile(
    r"^\s*(?:please\s+)?(?:create|make|build|save|write)\s+[^\r\n]{0,100}?\.html?\b", re.I,
)


def _native_mind(model: str | None, info: dict[str, Any] | None) -> bool:
    return model == KIWIMIND and (info or {}).get("engine") == "native-gguf"


def _direct_image_model(model: str, info: dict[str, Any] | None) -> bool:
    return bool(_native_mind(model, info) and info and info.get("vision") is True and info.get("arch") == "gemma4")


def _literal_read_value(result: ToolResult, field: str, path: str) -> str | None:
    """Get a single plain value from the checked tool observation, ahead of any plan note."""
    meta = result.meta or {}
    if not result.ok or meta.get("lines") != 1 or meta.get("path") != path or meta.get("guard") or meta.get("paged"):
        return None
    line = result.content.partition("\n")[0]
    found = _LITERAL_VALUE_LINE.fullmatch(line) if len(line) <= 160 else None
    if found is not None and found["label"].lower().split() == field.lower().split():
        return found["value"]
    return None


def _command_directories(message: str, command: str) -> list[str | None]:
    """Find directory clauses attached to a literal `Run <command>` instruction."""
    literal = re.escape(command)
    pattern = re.compile(
        rf"(?:^|\r?\n|(?<=[.!?])[ \t]+)[ \t]*(?:(?:\d{{1,2}}[.)]|[-*])[ \t]+)?"
        rf"(?i:(?:(?:please|then)[ \t]+)*run)[ \t]+"
        rf"(?:`{literal}`|{literal})(?P<tail>[ \t]+[^\r\n]*?)?(?=\r?\n|[.!?](?:\s|\Z)|\Z)"
    )
    directories = []
    visible = _CODE_FENCES.sub("", message)
    for match in pattern.finditer(visible):
        suffix = match["tail"] or ""
        tail = suffix.strip()
        folder = _COMMAND_CWD.fullmatch(tail)
        if folder:
            directories.append(folder[1] or folder[2])
        elif tail.lower() == "in":
            explicit_root = suffix[-1:].isspace() and visible[match.end():].startswith(".")
            directories.append("." if explicit_root else "")
        elif not tail:
            directories.append(None)  # a second, unscoped run makes the omitted cwd ambiguous
    return directories


_FileStamp = tuple[Path, int, int, int, int, int]


def _file_stamps(workspace: Workspace, paths: list[str]) -> tuple[_FileStamp, ...]:
    """Identify current workspace file versions without re-reading their contents."""
    stamps = []
    try:
        for raw_path in paths:
            path = workspace.resolve(raw_path)
            info = path.stat()
            stamps.append((path, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    except (SandboxError, OSError, RuntimeError):
        return ()
    return tuple(stamps)


def _compact_parameters(schema: dict[str, Any]) -> dict[str, Any]:
    """Keep JSON Schema constraints and argument names, omit argument prose in native Auto."""
    compact = {name: value for name, value in schema.items() if name != "description"}
    if isinstance(schema.get("properties"), dict):
        compact["properties"] = {name: _compact_parameters(item) for name, item in schema["properties"].items()}
    if isinstance(schema.get("items"), dict):
        compact["items"] = _compact_parameters(schema["items"])
    return compact


def _texts(value: Any) -> list[str]:
    """Every text inside a tool call's arguments (the keys are names, not content)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _texts(item)]
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in _texts(item)]
    return []


def _native_auto_names(turn: Turn | None) -> set[str] | None:
    """Scope simple, self-contained turns or retain the usual profile for open-ended work."""
    if turn is None or turn.goal or turn.attachments or turn.native_unscoped:
        return None
    if plan.is_small_talk(turn.message):
        return set()
    if turn.plan is None:
        return set() if turn.reaction is None and _NATIVE_LITERAL_REPLY.fullmatch(turn.message.strip()) else None
    reads = [step for step in turn.plan.steps if step.kind == "read"]
    if (not reads or any(step.kind not in {"read", "answer"} for step in turn.plan.steps)
            or any(step.target is None or step.target.outside or step.target.is_dir
                   or step.target.path.suffix.lower() not in _NATIVE_TEXT
                   or not _NATIVE_READ.fullmatch(step.text.strip()) for step in reads)):
        return None
    return {"read_file"}


def _text_mode_specs(settings: dict[str, Any]) -> list[tools.ToolSpec]:
    """Tools for the text protocol. Depends only on settings (never on the message),
    so the protocol block in message 0 stays byte-stable across turns."""
    profile = settings.get("tool_profile")
    if profile in (None, "auto"):
        profile = "minimal"
    names = [item["function"]["name"] for item in tools.tool_defs_for(profile=profile, settings=settings)]
    names += [
        name for name in _TEXT_MODE_EXTRA
        if name in tools.TOOL_SPECS and name not in names and tools.permission_mode(settings, name) != "deny"
    ]
    return [tools.TOOL_SPECS[name] for name in names]


@dataclass(frozen=True)
class _DirectImage:
    url: str = field(repr=False)
    version: str | None
    size_bytes: int | None


@dataclass
class Turn:
    conversation_id: str
    message: str
    requested_model: str | None
    queue: queue.Queue = field(default_factory=queue.Queue)
    abort: threading.Event = field(default_factory=threading.Event)
    started_at: float = field(default_factory=time.monotonic)
    model: str | None = None
    user_message_id: str | None = None
    last_message_id: str | None = None
    partial_text: str = ""
    partial_reasoning: str = ""
    usage_prompt: int = 0
    usage_completion: int = 0
    usage_total: int = 0
    has_usage: bool = False
    approval_ids: list[str] = field(default_factory=list)
    finished: bool = False
    terminal: tuple[str, dict[str, Any]] | None = None
    tool_signatures: dict[str, int] = field(default_factory=dict)
    tool_calls_made: int = 0
    failure_streak: int = 0  # consecutive failed tool calls (loop breaker)
    failing_tools: set[str] = field(default_factory=set)  # the tools that failed in that streak
    missing_reads: set[Path] = field(default_factory=set)
    checked_missing_read_folder: bool = False
    successful_evidence_calls: dict[tuple[Path, str], str] = field(default_factory=dict)
    evidence_epoch: int = 0
    repo_scope: Path | None = None
    visible_repo_reads: set[str] = field(default_factory=set)
    repo_source_reads: dict[Path, tuple[_FileStamp, str | None]] = field(default_factory=dict)
    repo_dependency_tried: bool = False
    stream_tail: str = ""  # last streamed text of this request (degeneration guard)
    loop_checked: int = 0  # stream_tail growth since the last (costlier) loop check
    tool_rounds: int = 0
    simple_mode: bool = False
    consecutive_dup_rounds: int = 0
    steering_notes: list[str] = field(default_factory=list)
    steering_received: bool = False
    attachments: list[dict[str, Any]] = field(default_factory=list)
    direct_image: _DirectImage | None = field(default=None, repr=False)
    steering_lock: threading.Lock = field(default_factory=threading.Lock)
    system_prompt: str = ""
    turn_context: str = ""
    prefix_memo: inference.PrefixMemo = field(default_factory=inference.PrefixMemo, repr=False)
    timer: inference.RoundTimer | None = None
    thinking: bool | None = None
    inference: dict[str, Any] = field(default_factory=dict)
    safety: dict[str, Any] = field(default_factory=dict)  # guard/safety turn state
    stream_filter: toolcall.StreamFilter | None = None
    page_limit: int = 8000  # tool outputs longer than this are paged into the library
    nudged: bool = False
    reserve: int = 0  # tool schemas and any direct image, outside the text message budget
    native_unscoped: bool = False  # steering can widen a previously narrow tool set
    native_tool_charge: int = 0  # the native schema charge in the last generation
    reviewed: bool = False  # the one end-of-turn self-check has been offered
    pending_review: str = ""  # checklist nudge for the next round (transient)
    plan: plan.TurnPlan | None = None  # the request's steps, when it has several or names a place
    reply_text: str = ""  # everything the model said this turn (the plan checks answers against it)
    truncated_calls: bool = False  # this round's tool calls were cut off by max_tokens
    truncated_writes: int = 0  # all write or exec calls refused for incomplete arguments
    visual_brief: pageloop.Brief | None = None  # the user's earlier request when revising a page
    text_calls: bool = False  # this round's tool calls were read out of the reply's text
    finished_files: list[str] = field(default_factory=list)  # files of a finished kit written this turn
    kit_called_for: bool = False  # the message asks for something a ready kit makes (components.suggest)
    finished_kit: str = ""  # the finished kit that wrote finished_files
    searches: list[tuple[frozenset[str], str]] = field(default_factory=list)  # (terms, query) this turn
    search_rounds: int = 0  # rounds that ran a web search
    plan_done_at: int | None = None  # search_rounds when every planned tool step was done
    seen_urls: set[str] = field(default_factory=set)  # search results already shown this turn
    think_chars: int = 0  # reasoning streamed by the current request
    think_budget: int = 0  # reasoning allowed before acting (0: no limit for this request)
    facts: steer.Facts | None = None  # what is true this turn; replies are checked against it
    steer_left: int = 1  # corrections Kiwi Sense may still ask for in this turn
    tools_ok: list[str] = field(default_factory=list)  # tools that ran and succeeded this turn
    changed_files: list[str] = field(default_factory=list)  # files a write call changed this turn, in order
    interim: list[tuple[str, str]] = field(default_factory=list)  # (message id, text) written beside tool calls
    acted_instead: str = ""  # the tool Kiwibro called for a model that was asked to and did not
    bulletin: str = ""  # the news Kiwibro found, shown under the model's answer as its sources
    own_search: bool = False  # the search running now is Kiwibro's own: the best pages are opened and read
    learned: tuple[str, ...] = ()  # facts about the user saved from this message, before the reply
    questions: list[str] = field(default_factory=list)  # the separate questions of a message that only asks
    worked: tuple[tuple[str, str], ...] = ()  # sums the message asks for, worked out exactly before the reply
    sense_trace: dict[str, Any] = field(default_factory=dict)
    semantic_stalled: bool = False
    reading: Any = None  # what the Kiwi Sense helpers make of the message (readings.TurnReading)
    before: str = ""  # the exchange before this message (for follow-ups and topic shifts)
    steered: list[str] = field(default_factory=list)  # kinds of correction made this turn
    adapter_task: str | None = None  # the task this turn's adapters follow, read once from the user's words
    adapters_tried: list[Any] = field(default_factory=list)  # on when a reply went wrong; off from then on
    adapters_judged: bool = False  # whether that reply was the adapters' doing is settled
    sense_checked: int = 0  # sentences of the streaming reply already read
    reaction: Any = None  # reactions.Reaction when the message turns the last answer down
    evidence: list[str] = field(default_factory=list)  # what this turn's tools returned; the answer is checked against it
    authored: list[str] = field(default_factory=list)  # the texts this turn's tools wrote or ran, spaces removed
    evidence_items: list[dict[str, Any]] = field(default_factory=list)  # search results, for showing them as found
    looked: dict[str, dict[str, Any]] = field(default_factory=dict)  # the figures of this turn's looks at the computer, by tool
    shown_before: str = ""  # the answer the user turned down (a redo lists what was not in it)
    must_mention: tuple[str, ...] = ()  # the subject a refined redo stays on
    redoing: bool = False  # this turn searches again for the request before (the user turned its answer down)
    recalled: list[dict[str, Any]] = field(default_factory=list)  # the saved memories this turn's context shows
    done_note: str = ""  # what the note tool did this turn, in a sentence ("Added to note “Shopping”: cheese.")
    ground_left: int = 1  # new attempts the source check may still ask for
    routes: dict[str, Any] = field(default_factory=dict)  # call id -> the user's folder a code-made look reads
    syntax: dict[str, tuple[syntaxcheck.Problem | None, Path]] = field(default_factory=dict)  # file written this turn -> its latest check and the folder it was checked in
    web_tried: int = 0  # web tool calls the model made this turn
    web_offline: int = 0  # web calls that ran and failed because there is no connection
    web_failed: int = 0  # web calls that ran and failed for another reason
    said_offline: bool = False  # a reply of this turn already starts with the no-connection line
    lead: str | None = None  # the helper model that writes this turn from here on, because Kiwi Mind was stuck
    lead_name: str = ""
    lead_said: bool = False  # the helper's lead has been announced
    lead_chosen: bool = False  # the user set the helper to lead (helper_leads): no takeover wording, no warning about earlier replies
    lead_lost: bool = False  # the helper could not answer: Kiwi Mind finishes the turn
    repairs_failed: int = 0  # corrected attempts at Kiwi Mind's replies that came back wrong again
    prompt_changed: bool = False  # earlier replies were set aside: the history is cut again before the next request
    repeats_set_aside: list[tuple[str, dict[str, Any]]] = field(default_factory=list)  # (message id, its meta) of replies hidden from this turn's new attempt
    steering_open: bool = True  # a steering note can still be queued; false once the turn has read its last one
    goal: str = ""  # goal mode (the message started with /goal): the goal, which is also the message the model sees
    goal_help: bool = False  # a bare /goal: answered by Kiwibro itself, no model is asked
    scheduled: bool = False  # started by the schedule runner: nobody is there to approve a step
    pages: pageloop.Pages = field(default_factory=pageloop.Pages)  # the HTML pages this turn wrote, and their looks
    said_next: str = ""  # Kiwibro's line after a look: it opens the model's next message
    lifted: list[str] = field(default_factory=list)  # files of a finished kit that failed its look and may be changed again
    reviews: int = 0  # goal reviews of work that is not a page sent so far

    def emit(self, event: str, data: dict[str, Any]) -> None:
        self.queue.put((event, data))

    def finish(self, event: str, data: dict[str, Any]) -> None:
        """Stage the terminal frame for publication after the chat becomes available."""
        self.terminal = (event, data)


class AgentManager:
    def __init__(
        self,
        db: Database,
        llm: LLMClient,
        context: ContextEngine,
        memory: MemoryEngine,
        search: SearchEngine,
        settings_provider: Callable[[], dict[str, Any]],
        notes: Notebook | None = None,
    ) -> None:
        self.db = db
        self.llm = llm
        self.context = context
        self.memory = memory
        self.search = search
        self.notes = notes
        self._settings = settings_provider
        self.data_dir = Path(db.path).resolve().parent  # checkpoints + document library live here
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        self._mind_lifecycle_lock = threading.Lock()
        self._turns: dict[str, Turn] = {}
        self._pending_mind_unload = False
        self._thinking: dict[str, bool] = {}  # conversation id -> last turn's thinking decision
        self._approvals: dict[str, Approval] = {}
        self._approvals_guard = threading.Lock()
        # Background memory extraction: queued per conversation, run one at a time once no
        # reply has streamed for memory_idle_s, cancelled (and re-queued) when one starts.
        self._extracting: dict[str, threading.Event] = {}  # running: conversation -> cancel
        self._memory_queue: dict[str, str] = {}  # waiting: conversation -> model
        self._extracting_guard = threading.Lock()
        self._memory_wake = threading.Event()
        self._memory_worker: threading.Thread | None = None
        self._turn_activity_at = time.monotonic()
        self.memory_idle_s = config.MEMORY_IDLE_S
        self.readiness: Any = None  # readiness.Readiness, wired by create_app (load + KV warm-up)
        # "Allow in this chat" (automatic modes): tools whose risky steps the user approved for
        # the rest of a conversation. In memory only: a restart asks again.
        self._chat_allowed: dict[str, set[str]] = {}

    # --- lifecycle ---------------------------------------------------------

    def _unload_mind(self) -> None:
        with self._mind_lifecycle_lock:
            with self._locks_guard:
                if self._turns:
                    self._pending_mind_unload = True
                    return
            try:
                mind = self.llm.mind()
                if not mind.user_enabled():
                    if mind.native_mode:
                        from .mind.native_generic import NATIVE_MODEL
                        self.llm.direct_engine().unload(NATIVE_MODEL)
                    else:
                        mind.host.stop()
                        mind.legacy_host.stop()
            except Exception:
                log.exception("Kiwi Mind unload failed")

    def cancel_mind_unload(self) -> None:
        with self._mind_lifecycle_lock:
            with self._locks_guard:
                self._pending_mind_unload = False

    def unload_mind_when_idle(self) -> bool:
        """Unload Kiwi Mind now if no turn is active, else defer until the last turn finishes."""
        with self._locks_guard:
            if self._turns:
                self._pending_mind_unload = True
                return False
            self._pending_mind_unload = False
        self._unload_mind()
        return True

    def _lock_for(self, conversation_id: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(conversation_id, threading.Lock())

    def start_chat(
        self,
        conversation_id: str | None,
        message: str,
        model: str | None = None,
        *,
        attachments: list[dict[str, Any]] | None = None,
        private: bool = False,
        scheduled: bool = False,
    ) -> Turn:
        is_goal, goal = pageloop.parse_goal(message)
        with self._locks_guard:
            # Check global idleness and register the turn under the same lock as interactive starts.
            if scheduled and self._turns:
                raise BusyError(conversation_id)
            if conversation_id and self.db.get_conversation(conversation_id) is None:
                if not scheduled:
                    raise ConversationNotFound(conversation_id)
                conversation_id = None  # its chat was deleted: a new one takes the run, with that chat's privacy
            if not conversation_id:
                settings = self._settings()
                conversation = workspaces.create_conversation(
                    self.db, settings, title=f"Scheduled: {message[:40]}" if scheduled else "New chat",
                    model=model or settings.get("model"), private=private,
                )
                conversation_id = conversation["id"]
            lock = self._locks.setdefault(conversation_id, threading.Lock())
            if not lock.acquire(blocking=False):
                raise BusyError(conversation_id)
            turn = Turn(
                conversation_id=conversation_id, message=goal if is_goal and goal else message, requested_model=model,
                attachments=list(attachments or []), goal=goal, goal_help=is_goal and not goal, scheduled=scheduled,
            )
            self._turn_activity_at = time.monotonic()
            self._turns[conversation_id] = turn
        self._cancel_memory_extraction()  # a live reply gets the whole CPU
        thread = threading.Thread(
            target=self._run_turn,
            args=(turn,),
            name=f"kiwibro-turn-{conversation_id}",
            daemon=True,
        )
        thread.start()
        return turn

    def run_scheduled(self, entry: dict[str, Any]) -> tuple[str | None, str, str] | None:
        """Run an ordinary turn and drain its events without an HTTP stream."""
        try:
            turn = self.start_chat(entry["conversation_id"], entry["prompt"], scheduled=True,
                                   private=bool(entry.get("private")))
        except BusyError:
            return None
        while turn.queue.get() is not None:
            pass
        event, info = turn.terminal or ("error", {})
        if event == "error":
            return turn.conversation_id, "", f"failed: {info.get('message') or 'No reply was generated'}"
        if info.get("aborted"):
            return turn.conversation_id, "", "failed: Turn stopped"
        saved = self.db.get_message(turn.last_message_id) if turn.last_message_id else None
        reply = (saved or {}).get("content", "")
        return turn.conversation_id, reply, "ok" if reply.strip() else "failed: No reply was generated"

    def stop(self, conversation_id: str) -> bool:
        with self._locks_guard:
            turn = self._turns.get(conversation_id)
        if turn is None:
            return False
        turn.abort.set()
        return True

    def steer(self, conversation_id: str, message: str) -> bool:
        """Queue a mid-turn steering note; the worker applies it at the next round."""
        note = (message or "").strip()
        if not note:
            return False
        with self._locks_guard:
            turn = self._turns.get(conversation_id)
        if turn is None:
            return False
        with turn.steering_lock:
            if not turn.steering_open:  # the turn has read its last note: say so rather than lose this one
                return False
            turn.steering_notes.append(note[:4000])
            turn.steering_received = True
        return True

    def _drain_steering(self, turn: Turn, *, last: bool = False) -> list[str]:
        """Persist queued steering notes as user messages the model will see. ``last``: when none is
        waiting, no more are accepted, so a note is never queued after the turn stopped reading."""
        with turn.steering_lock:
            notes, turn.steering_notes = turn.steering_notes, []
            if last and not notes:
                turn.steering_open = False
        if (notes and turn.model == KIWIMIND and _native_auto_names(turn) is not None
                and _native_mind(turn.model, self.llm.model_info(turn.model))):
            turn.native_unscoped = turn.prompt_changed = True
        for note in notes:
            self.db.add_message(
                turn.conversation_id,
                "user",
                f"[Steering note from the user, sent while you were working] {note}",
            )
            turn.emit("steering", {"text": note})
        return notes

    def is_busy(self, conversation_id: str) -> bool:
        with self._locks_guard:
            return conversation_id in self._turns

    def active_turns(self) -> int:
        with self._locks_guard:
            return len(self._turns)

    def resolve_approval(self, approval_id: str, decision: str) -> str | None:
        if decision not in ("allow", "always", "deny"):
            return None
        with self._approvals_guard:
            approval = self._approvals.get(approval_id)
        if approval is None or approval.event.is_set():
            return None
        approval.decision = decision
        approval.event.set()
        return decision

    # --- streaming ---------------------------------------------------------

    @staticmethod
    def _frame(event: str, data: dict[str, Any]) -> str:
        payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        return f"event: {event}\ndata: {payload}\n\n"

    def event_stream(self, turn: Turn) -> Iterator[str]:
        """Yield SSE frames from the turn queue, with idle heartbeats."""
        pending: Any = ...
        try:
            while True:
                if pending is not ...:
                    item, pending = pending, ...
                else:
                    try:
                        item = turn.queue.get(timeout=config.HEARTBEAT_S)
                    except queue.Empty:
                        yield ": ping\n\n"
                        continue
                if item is None:
                    break
                event, data = item
                # Coalesce queued token deltas into one frame: fewer SSE
                # writes and frontend renders when the consumer lags.
                if event in ("delta", "reasoning"):
                    texts = [str(data.get("text") or "")]
                    while True:
                        try:
                            nxt = turn.queue.get_nowait()
                        except queue.Empty:
                            break
                        if nxt is None or nxt[0] != event:
                            pending = nxt
                            break
                        texts.append(str(nxt[1].get("text") or ""))
                    data = {**data, "text": "".join(texts)}
                yield self._frame(event, data)
        finally:
            if not turn.finished:
                turn.abort.set()

    # --- worker ------------------------------------------------------------

    def _run_turn(self, turn: Turn) -> None:
        try:
            self._execute(turn)
        except TurnAborted:
            self._finish_aborted(turn)
        except LLMError as exc:
            self._finish_error(turn, exc.kind, exc.message)
        except Exception:  # never leak a traceback into the stream
            if self.db.get_conversation(turn.conversation_id) is None:
                # The chat was deleted mid-turn; nothing left to report to.
                log.info("turn %s closed because the conversation was deleted", turn.conversation_id)
            else:
                log.exception("turn crashed for %s", turn.conversation_id)
                self._finish_error(turn, "internal", "Something went wrong while generating the reply.")
        finally:
            with turn.steering_lock:
                turn.steering_open = False
            try:
                self._show_repeats_again(turn)
                safemode.commit_turn(self.db, turn)
            finally:
                self._cleanup(turn)

    def _show_repeats_again(self, turn: Turn) -> None:
        """The answers left out of this turn's new attempt were fine answers to their own questions: the next
        turn sees them again."""
        put_back, turn.repeats_set_aside = turn.repeats_set_aside, []
        for message_id, meta in put_back:
            try:
                self.db.update_message(message_id, meta=meta)
            except Exception:  # the chat may be gone; nothing to put back
                log.warning("turn %s: could not show an earlier answer again", turn.conversation_id, exc_info=True)

    def _cleanup(self, turn: Turn) -> None:
        with self._approvals_guard:
            for approval_id in turn.approval_ids:
                self._approvals.pop(approval_id, None)
        unload_now = False
        with self._locks_guard:
            self._turns.pop(turn.conversation_id, None)
            if not self._turns and self._pending_mind_unload:
                self._pending_mind_unload = False
                unload_now = True
            lock = self._locks.get(turn.conversation_id)
            # Keep each chat's lock object so callers that already hold a reference use the same lock.
            self._turn_activity_at = time.monotonic()
            turn.finished = True
            if lock is not None and lock.locked():
                lock.release()
        if unload_now:
            self._unload_mind()
        if turn.terminal is not None:
            turn.queue.put(turn.terminal)
        turn.queue.put(None)

    def _execute(self, turn: Turn) -> None:
        settings = self._settings()
        turn.simple_mode = bool(settings.get("simple_mode", False))
        conversation = self.db.get_conversation(turn.conversation_id)
        if conversation is None:
            raise ConversationNotFound(turn.conversation_id)
        repeated = self._unanswered_repeat(turn)
        user_message = repeated or self.db.add_message(
            turn.conversation_id, "user", turn.message,
            meta={**({"attachments": turn.attachments} if turn.attachments else {}), **({"goal": True} if turn.goal else {})} or None,
        )
        if not repeated:
            _keep(ledger.record_user, self.db, turn.conversation_id, int(user_message.get("seq") or 0), turn.message)
        turn.user_message_id = user_message["id"]
        # Content-safety state: taint from injected content and secret placeholders
        # carry over between turns of the same conversation.
        turn.safety = guard.begin_turn(turn.conversation_id, self._workspace(turn.conversation_id).root)
        turn.safety["user_message"] = turn.message  # lets safety tell user-asked folder switches apart
        self._raise_if_aborted(turn)

        if not turn.simple_mode and not turn.attachments and preview.show_request(turn.message) is not None:
            shown = preview.requested_reply(
                turn.message, self._workspace(turn.conversation_id), self._messages_before(turn, limit=64),
            )
            if shown is not None:
                self._say_alone(turn, conversation, settings, conversation["model"] or KIWIMIND,
                                shown.text, {"shown_files": shown.files}, kind="preview")
                return

        try:
            requested = turn.requested_model
            if requested == KIWIMIND and not self.llm.mind().usable():
                requested = None
            model = self.llm.resolve_model(requested)
        except LLMError as exc:
            self._emit_meta(turn, conversation, settings, model=None)
            raise exc
        turn.model = model
        if conversation["model"] != model:
            conversation = (
                self.db.update_conversation(turn.conversation_id, model=model, touch=False) or conversation
            )
        self._raise_if_aborted(turn)
        if turn.goal_help:
            self._say_alone(turn, conversation, settings, model, prompts.GOAL_USAGE, {"goal_help": True})
            return
        if self._english_only(turn, conversation, settings, model):
            return
        if not turn.simple_mode:
            turn.reading = self._read_message(turn, settings)
            turn.reaction = self._read_reaction(turn, settings)
            turn.visual_brief = self._visual_brief(turn)
        if settings.get("helper_leads"):
            self._helper_leads(turn, "the user set the helper to lead", chosen=True)
            model = turn.model
        if turn.reaction is not None and not turn.reaction.asks:
            # The answer the user turned down is cut out of the history before it is built, and when a helper
            # model is chosen, it writes the new one: Kiwi Mind wrote the answer that was turned down.
            self._set_aside_rejected(turn)
            if self._helper_leads(turn, "the user turned the last answer down"):
                model = turn.model

        model_info = self.llm.model_info(model)
        if turn.attachments:
            # meta is contractually the first SSE event: send it before looking at the
            # files (a vision helper can take a while); real context stats follow.
            self._emit_meta(turn, conversation, settings, model=model)
            if self._prepare_direct_image(turn, model, model_info):
                self._drain_steering(turn)
            else:
                self._see_attachments(turn, model, user_message)
        # KV-cache rule: message 0 stays byte-identical across turns so the server
        # reuses the cached prefix; the clock, retrieved memories and directives
        # ride on the newest user message (fixed for the whole turn).
        system_prompt = self._system_prompt(
            {**settings, "workspace": self._folder(turn.conversation_id)}, model=model, model_info=model_info
        )
        # One profile-sized set, identical for every turn and conversation: the tool list
        # renders ahead of all messages, so any change re-prefills them. Its tokens are
        # reserved in the budget so compaction starts before the window overflows.
        turn.plan = None if turn.simple_mode else self._plan_for(turn, settings)
        tool_list = self._tool_list(model, settings, model_info, turn=turn)
        literal_field = None
        if (_native_mind(model, model_info) and settings.get("tool_profile") in (None, "auto")
                and turn.plan is not None and turn.reaction is None and tool_list and _native_auto_names(turn) == {"read_file"}):
            request = _NATIVE_READ.fullmatch(turn.message.strip())
            target = turn.plan.steps[0].target
            if request is not None and target is not None and target.path.suffix.lower() == ".txt":
                literal_field = request["field"]
        # The file may answer this exact request by itself. Defer template counting
        # and any history compaction until the turn actually needs the model.
        turn.reserve = 0 if literal_field else self._tool_tokens(model, tool_list, model_info)
        if turn.direct_image:
            turn.reserve += DIRECT_IMAGE_TOKENS
        if not turn.simple_mode:
            self._page_long_message(turn, user_message, model)
        turn.questions = plan.questions(turn.message) if turn.plan is None and not turn.simple_mode else []
        turn.worked = () if turn.simple_mode else self._worked(turn)
        captured = {} if turn.simple_mode else self._capture_memory(turn, settings)
        text_mode = (not turn.simple_mode and bool(settings.get("agent_enabled", True))
                     and not (model_info or {}).get("tools", False))
        allow_tools = bool(tool_list or text_mode)
        turn_context = self._turn_context(turn, settings)
        turn.system_prompt, turn.turn_context = system_prompt, turn_context
        prepared = self.context.prepare(
            turn.conversation_id, model, system_prompt, turn_context=turn_context, reserve_tokens=turn.reserve,
            allow_compaction=literal_field is None, anchor_user_id=turn.user_message_id if turn.direct_image else None,
            allow_tools=allow_tools,
        )
        # meta is contractually the first SSE event; context follows it.
        if turn.attachments:
            turn.emit("context", {**prepared.stats, "compacted": prepared.compacted or prepared.trimmed})
        else:
            self._emit_meta(turn, conversation, settings, model=model, prepared=prepared)
            self._emit_context(turn, prepared)
        turn.emit("sense", {"type": "sense", "trace": dict(turn.sense_trace)})
        if turn.plan is not None:  # after meta, which is always the first event
            turn.emit("plan", {"steps": turn.plan.statuses()})
        if any(captured.values()):
            turn.emit("memory", captured)
        self._raise_if_aborted(turn)
        if not turn.simple_mode:
            turn.facts = self._facts(turn, settings, tool_list, model_info, captured, prepared)

        model_info = model_info or {}
        turn.page_limit = library.page_limit(prepared.budget)
        # Models without native tool calling use the text protocol: tools are
        # described in message 0 and calls are parsed from the reply text.
        try:
            max_rounds = int(settings.get("max_tool_rounds") or config.MAX_TOOL_ROUNDS)
        except (TypeError, ValueError):
            max_rounds = config.MAX_TOOL_ROUNDS
        max_rounds = max(config.TOOL_ROUNDS_RANGE[0], min(max_rounds, config.TOOL_ROUNDS_RANGE[1]))
        if turn.simple_mode:
            max_rounds = 1
        elif turn.goal:  # a goal keeps working: the top of the allowed range
            max_rounds = config.TOOL_ROUNDS_RANGE[1]

        answered = self._answer_first(turn, model) if not turn.simple_mode else False
        scene = self._scene_first(turn, model, native=_native_mind(model, model_info)) if not (answered or turn.simple_mode) else False
        browsed = self._browser_first(turn) if not (answered or scene or turn.simple_mode) else False
        looked = self._look_first(turn, settings) if not (answered or scene or browsed or turn.simple_mode) else False
        # A question the computer answers is never also a web search: "today" in a question about the
        # user's own disk is no reason to search the web.
        searched = self._search_first(turn, settings) if not (answered or scene or browsed or looked or turn.simple_mode) else False
        read = False
        if not (turn.simple_mode or answered or scene or browsed or looked or searched):
            read = (self._native_read_first(turn, settings, model_info, tool_list, literal_field=literal_field)
                    or self._native_repo_first(turn, model_info, tool_list))
        if answered or scene or searched or looked or browsed or read:
            self._raise_if_aborted(turn)
            if scene == "ended" or (not scene and turn.reply_text.strip()):  # answered without generation
                max_rounds = 0
                self._close_plan(turn, model)
            elif not literal_field and not (read and turn.prompt_changed):
                prepared = self.context.extend(prepared, turn.conversation_id, model, system_prompt,
                                               turn_context=turn_context, allow_tools=bool(tool_list or text_mode))
                self._emit_context(turn, prepared)
        if literal_field and max_rounds and not turn.prompt_changed:
            turn.reserve = self._tool_tokens(model, tool_list, model_info)
            prepared = self.context.prepare(turn.conversation_id, model, system_prompt, turn_context=turn_context,
                                            reserve_tokens=turn.reserve, allow_tools=bool(tool_list or text_mode))
            self._emit_context(turn, prepared)

        if max_rounds and self.readiness is not None:
            self.readiness.before_turn(
                model, turn.conversation_id, abort=turn.abort,
                on_wait=lambda: turn.emit("status", {"phase": "thinking", "label": "Getting the model ready"}),
                tools=tool_list,
            )
            self._raise_if_aborted(turn)

        if max_rounds and not (turn.simple_mode or answered or scene or browsed or looked or searched or read):
            visual = self._native_visual_first(turn, model, prepared, tool_list)
            if visual == "ended":
                max_rounds = 0
                self._close_plan(turn, model)
            elif visual and not turn.prompt_changed:
                prepared = self.context.extend(prepared, turn.conversation_id, model, system_prompt,
                                               turn_context=turn_context, allow_tools=bool(tool_list or text_mode))
                self._emit_context(turn, prepared)

        overthinking_stopped = False
        for round_index in range(max_rounds):
            self._raise_if_aborted(turn)
            if round_index > 0:
                self._drain_steering(turn)
            if model != turn.model or turn.prompt_changed:  # a helper took over, or replies were set aside
                model, system_prompt, tool_list, text_mode, prepared = self._state_for(turn)
            elif round_index > 0:
                # Append only the new assistant/tool messages; extend() falls
                # back to a full prepare if the compaction trigger is crossed.
                prepared = self.context.extend(
                    prepared, turn.conversation_id, model, system_prompt, turn_context=turn_context, allow_tools=bool(tool_list or text_mode)
                )
                self._emit_context(turn, prepared)
            dependency_review = ""
            dependency = (
                self._repo_dependency(turn, prepared, tool_list)
                if round_index > 0 and turn.repo_scope is not None and _native_mind(model, prepared.model_info)
                else None
            )
            if dependency and not turn.steering_received:
                root, path, can_auto_read = dependency
                turn.repo_dependency_tried = True
                if can_auto_read:
                    self._call_first(turn, "read_file", {"path": path}, automatic_workspace=root)
                    self._drain_steering(turn)
                    if turn.prompt_changed:
                        model, system_prompt, tool_list, text_mode, prepared = self._state_for(turn)
                    else:
                        prepared = self.context.extend(prepared, turn.conversation_id, model, system_prompt,
                                                       turn_context=turn_context, allow_tools=bool(tool_list or text_mode))
                        self._emit_context(turn, prepared)
                else:
                    dependency_review = (
                        f"The verified sources share a local Python import at {path}. Read this "
                        "implementation using read_file with normal permissions, then answer from the evidence."
                    )
            turn.emit(
                "status",
                {"phase": "thinking", "label": "Thinking" if round_index == 0 else "Working"},
            )
            turn.partial_text = ""
            turn.partial_reasoning = ""
            spoken = self._speak_next(turn)
            review, turn.pending_review = turn.pending_review, ""
            if dependency_review and not turn.steering_received:
                review = "\n".join(filter(None, (review, dependency_review)))
            # The message asks for something a kit makes: Kiwi Mind's first reply is opened as a tool call.
            # Left to choose, it sometimes answered a "make a 3D scene" message with code pasted into the chat.
            result = self._stream_with_recovery(
                turn, model, prepared, tool_list, round_index, text_mode=text_mode, nudge=review or None,
                open_call=tool_list is not None and (
                    (round_index == 0 and turn.kit_called_for)
                    or (turn.plan is not None and any(step.kind == "write" for step in turn.plan.remaining())
                        and (plan.html_artifact_request(turn.message) or self._editing_visual(turn)))
                ),
            )
            if review.endswith(plan.ANSWER_ONLY_FOLLOWUP) and result.tool_calls:
                # The correction only asked for more words. Small models rerun finished work here and
                # can change it; the tools stay offered so the cached prompt is reused, the calls are dropped.
                log.info("turn %s round %s: dropped %s tool call(s) on an answer-only correction",
                         turn.conversation_id, round_index, len(result.tool_calls))
                result.tool_calls = []
                turn.nudged = turn.nudged or not result.content.strip()  # the answer given before stands
            if not turn.nudged and result.finish_reason != "overthinking" and toolcall.is_empty_reply(result.content, result.tool_calls):
                # Small models sometimes stop with an empty reply (most often after tool
                # results); one transient nudge (never stored) gets them going.
                turn.nudged = True
                self._record_usage(turn, result, prepared)
                log.info("turn %s round %s: empty reply, nudging once", turn.conversation_id, round_index)
                result = self._stream_with_recovery(
                    turn, model, prepared, tool_list, round_index, text_mode=text_mode, nudge=toolcall.EMPTY_REPLY_NUDGE
                )
            log.info(
                "turn %s round %s: finish_reason=%s content_chars=%s tool_calls=%s",
                turn.conversation_id,
                round_index,
                result.finish_reason,
                len(result.content),
                len(result.tool_calls),
            )
            if turn.simple_mode:
                result.tool_calls = []
            if result.finish_reason == "overthinking" and not result.content.strip():
                overthinking_stopped = True
            if result.tools_disabled:
                tool_list = None
            if not turn.simple_mode:
                self._act_instead(turn, result)
                result = self._steer_reply(turn, model, prepared, tool_list, round_index, result, text_mode)
                result = self._from_memory(turn, model, prepared, round_index, result, text_mode)
                result = self._not_said_before(turn, model, prepared, round_index, result, text_mode)
                result = self._ground_reply(turn, model, prepared, tool_list, round_index, result, text_mode)
                self._shape_reply(turn, result)
                self._honest_reply(turn, result)
                if not result.tool_calls and result.finish_reason not in ("length", "degenerate", "overthinking"):
                    self._act_instead(turn, result, written_note=True)
            self._record_usage(turn, result, prepared)
            assistant_message = None
            if result.content or result.reasoning or result.tool_calls or spoken:
                assistant_message = self.db.add_message(
                    turn.conversation_id,
                    "assistant",
                    f"{spoken}\n\n{result.content}" if spoken and result.content else spoken + result.content,
                    reasoning=result.reasoning,
                    tool_calls=result.tool_calls or None,
                    model=turn.model,
                    tokens=(result.usage or {}).get("completion_tokens"),
                    meta={"sense": dict(turn.sense_trace)} if turn.sense_trace else None,
                )
                turn.last_message_id = assistant_message["id"]
                if result.tool_calls and result.content.strip():
                    turn.interim.append((assistant_message["id"], result.content))
            turn.partial_text = ""
            turn.partial_reasoning = ""
            if result.content:
                turn.reply_text += "\n" + result.content
            native = _native_mind(model, prepared.model_info)
            if not result.tool_calls:
                if round_index < max_rounds - 1:
                    outcome = self._look_or_review(turn, model, result.content, assistant_message, native=native)
                    if outcome == "more":
                        continue
                    if outcome == "ended":
                        self._close_plan(turn, model)
                        break
                self._retract_repeats(turn, result.content)
                last_round = round_index >= max_rounds - 1
                if last_round:
                    turn.pending_review = ""
                elif turn.plan is not None:
                    # Checked in code (files on disk, searches made, topics answered); the generic
                    # self-check round only runs for steps code cannot check.
                    turn.pending_review = turn.plan.followup(turn.reply_text) or (
                        "" if turn.plan.checkable else self._review_nudge(turn, settings)
                    )
                else:
                    turn.pending_review = self._unanswered_nudge(turn) or self._review_nudge(turn, settings)
                if not turn.pending_review:
                    self._close_plan(turn, model)
                    break
                turn.emit("status", {"phase": "thinking", "label": "Finishing the request" if turn.plan else "Checking the work"})
                continue
            turn.tool_rounds = round_index + 1
            turn.truncated_calls = result.finish_reason == "length"
            turn.text_calls = result.text_calls
            refused_before = turn.truncated_writes
            written_html: set[str] | None = (
                set() if native and not turn.simple_mode and round_index < max_rounds - 1
                and not _RENDER_REFUSAL.search(turn.message)
                else None
            )
            if native and turn.repo_scope is not None:
                turn.visible_repo_reads = {
                    message["tool_call_id"] for message in prepared.messages
                    if message["role"] == "tool" and message.get("tool_call_id")
                    and message.get("content") not in (None, "", "[earlier tool output omitted]")
                }
            outcomes = self._handle_tool_calls(turn, result.tool_calls, settings, recover_reads=native,
                                               written_html=written_html)
            self._raise_if_aborted(turn)
            if outcomes and all((outcome.meta or {}).get("duplicate_refused") for outcome in outcomes):
                turn.consecutive_dup_rounds += 1
            else:
                turn.consecutive_dup_rounds = 0
            if turn.consecutive_dup_rounds >= 2:
                self._answer_anyway(turn, model, prepared, None, text_mode=False)
                self._close_plan(turn, model)
                break
            if native and outcomes and all((outcome.meta or {}).get("repeated_missing_read") for outcome in outcomes):
                self._say(turn, model, "I stopped after the read retried a path that the workspace reported missing.",
                          {"checked_by_kiwibro": True}, "missing_read")
                self._close_plan(turn, model)
                break
            if native and outcomes:
                repo_repeat = not turn.steering_received and all(
                    (outcome.meta or {}).get("repeated_repo_read") for outcome in outcomes
                )
                table_repeat = all((outcome.meta or {}).get("repeated_table_result") for outcome in outcomes)
                if (repo_repeat or table_repeat) and (
                    turn.plan is None or all(step.kind == "answer" for step, _ in turn.plan.unmet(turn.reply_text))
                ):
                    # A blocked repo repeat contributes no new facts. Reuse the prompt that still
                    # contains the verified source reads, without appending another tool round.
                    self._answer_anyway(turn, model, prepared, tool_list if repo_repeat else None,
                                        text_mode=False, repo_answer=repo_repeat)
                    if repo_repeat:
                        turn.inference["repo_repeat_finished"] = True
                    self._close_plan(turn, model)
                    break
            if turn.truncated_writes > refused_before:
                if turn.truncated_writes >= 2:
                    self._say(turn, model,
                              "Two tool calls exceeded the output limit and did not run.",
                              {"checked_by_kiwibro": True}, "output_limit")
                    self._close_plan(turn, model)
                    break
                if not turn.pending_review:
                    turn.pending_review = prompts.CUT_OFF_RETRY
            if (turn.done_note and turn.acted_instead == "note" and turn.plan is None
                    and turn.pending_review in (prompts.APPENDED_FOR_YOU, prompts.NOTED_FOR_YOU)):
                # Kiwibro kept the dictated note itself: it says so itself too, in the tool's own words.
                turn.pending_review = ""
                said = self.db.add_message(turn.conversation_id, "assistant", turn.done_note, model=model,
                                           meta={"done_for_you": True})
                turn.last_message_id = said["id"]
                turn.emit("delta", {"text": ("\n\n" if turn.reply_text.strip() else "") + turn.done_note})
                turn.reply_text += "\n" + turn.done_note
                turn.inference["said_by_kiwibro"] = "note"
                break
            if written_html and all(result.ok and not (result.meta or {}).get("syntax_error") for result in outcomes):
                outcome = self._look_after_write(turn, model, written_html)
                if outcome == "more":
                    continue
                if outcome == "ended":
                    self._close_plan(turn, model)
                    break
            if turn.finished_files and turn.plan is None:
                outcome = (self._look_or_review(turn, model, "", None, native=native)
                           if round_index < max_rounds - 1 else "")
                if outcome == "more":
                    continue
                if outcome == "ended":
                    break
            if turn.finished_files and turn.plan is None:
                # A finished kit is the whole job. Kiwibro says so itself: a small model asked to go on
                # read, patched and ran the finished page for fourteen minutes and then described it wrongly.
                made = prompts.KIT_MADE.format(files=", ".join(turn.finished_files))
                said = self.db.add_message(turn.conversation_id, "assistant", made, model=model,
                                           meta={"done_for_you": True, "kit": turn.finished_kit,
                                                 "files": list(turn.finished_files)})
                turn.last_message_id = said["id"]
                turn.emit("delta", {"text": ("\n\n" if turn.reply_text.strip() else "") + made})
                turn.reply_text += "\n" + made
                turn.inference["said_by_kiwibro"] = "kit"
                break
            if round_index == max_rounds - 1:
                note = "I reached the tool-use limit for this turn, so I stopped here."
                if turn.changed_files:  # what the stopped turn still got done, before it asks to go on
                    listed = turn.changed_files[:6]
                    more = len(turn.changed_files) - len(listed)
                    note += f" Changed so far: {', '.join(listed)}" + (f" and {more} more" if more else "") + "."
                left = turn.plan.summary_line(turn.reply_text) if turn.plan is not None else ""
                note = f"{note} {left}" if left else note
                note += ' Say "go on" and I will continue from here.'
                note_message = self.db.add_message(
                    turn.conversation_id, "assistant", note, model=model, meta={"truncated": True}
                )
                turn.last_message_id = note_message["id"]
                turn.emit("delta", {"text": "\n\n" + note})
                break

        if model != turn.model or turn.prompt_changed:
            model, system_prompt, tool_list, text_mode, prepared = self._state_for(turn)
        if not turn.reply_text.strip() and not overthinking_stopped:
            self._answer_anyway(turn, model, prepared, tool_list, text_mode)
        self._show_bulletin(turn, model)
        self._report_broken_files(turn, model)
        if not turn.simple_mode:
            self._report_nothing_done(turn, model)
        self._goal_line(turn, model)

        # Title is deterministic so the terminal frame stays fast. Memory extraction
        # waits in the background for the chat to finish and the engine to be idle.
        self._raise_if_aborted(turn)
        self._show_repeats_again(turn)
        late = self._drain_steering(turn, last=True)
        for _ in range(LATE_NOTE_PASSES):  # notes that arrived after the last reply had read the chat
            if not late:
                break
            self._answer_late_notes(turn, settings)
            late = self._drain_steering(turn, last=True)
        self._maybe_title(turn)
        self._insert_usage(turn, model)
        if turn.sense_trace:
            turn.sense_trace["elapsed_ms"] = (time.monotonic() - turn.started_at) * 1000
            turn.sense_trace["route"] = turn.model
            if turn.last_message_id:
                saved = self.db.get_message(turn.last_message_id)
                if saved and saved.get("role") == "assistant":
                    self.db.update_message(turn.last_message_id, meta={**(saved.get("meta") or {}), "sense": dict(turn.sense_trace)})
            turn.emit("sense", {"type": "sense", "trace": dict(turn.sense_trace)})
            try:
                clean_turn = bool(turn.last_message_id and not turn.repairs_failed and not turn.semantic_stalled and not turn.steered)
                readings.brain().record_outcome(turn.model or model, turn.sense_trace.get("intent") or "general",
                    ok=True if clean_turn else None,
                    steer_failed=bool(turn.repairs_failed), semantic_stalled=turn.semantic_stalled,
                    tool_rescued=bool(turn.text_calls), latency_ms=turn.sense_trace["elapsed_ms"])
            except Exception:
                log.warning("adaptive outcome recording failed", exc_info=True)
        if not turn.simple_mode and (turn.inference.get("said_by_kiwibro") != "read_file" or turn.steering_received):
            self._start_memory_extraction(turn.conversation_id, model)
        safemode.commit_turn(self.db, turn)
        turn.finish(
            "done",
            {
                "message_id": turn.last_message_id or turn.user_message_id,
                "aborted": False,
                "model": model,
                "usage": self._usage_payload(turn),
                "stats": {
                    "tool_calls": turn.tool_calls_made,
                    "tool_rounds": turn.tool_rounds,
                    "duration_ms": int((time.monotonic() - turn.started_at) * 1000),
                },
                "inference": turn.inference or None,
                **({"plan": turn.plan.statuses()} if turn.plan is not None else {}),
            },
        )

    # --- looking at the pages a turn made ----------------------------------------------------

    def _look_options(self, turn: Turn, workspace: Workspace, path: str, kit: str = "") -> pagecheck.Options:
        """What this request expects of a page: the kit's own checks, what the message names, and in goal mode
        the phone look and the goal itself."""
        try:
            made = components.default_library().get(kit) if kit else None
        except components.ComponentError:
            made = None
        brief = turn.visual_brief
        if brief is not None and brief.path and path and Path(path) != Path(brief.path):
            brief = None
        moves = brief.requires_motion(turn.message) if brief else pagecheck.wants_motion(turn.message)
        goal = turn.goal
        if brief and (goal or brief.goal):
            goal = f"Original request: {brief.request[:500]}\nRevision: {turn.message[:300]}"
        return pagecheck.Options(
            moves=(moves or bool(made and made.name != "web/scene-3d" and made.moves)) and kit != components.HINGED_PANEL,
            phone=bool(turn.goal) or pagecheck.wants_phone(turn.message) or bool(
                brief and (brief.goal or pagecheck.wants_phone(brief.request))
            ),
            not_text=made.not_text if made else (),
            goal=goal,
            expected_ids=(
                pagecheck.requested_ids(_CODE_FENCES.sub("", turn.message), workspace, path)
                if not turn.steering_received and str(workspace.root) == turn.safety.get("workspace") else ()
            ),
        )

    @staticmethod
    def _speak_next(turn: Turn) -> str:
        """Kiwibro's line after a look opens the model's next message: shown first, stored with it."""
        line, turn.said_next = turn.said_next, ""
        if line:
            turn.emit("delta", {"text": ("\n\n" if turn.reply_text.strip() else "") + line + "\n\n"})
            turn.reply_text += "\n" + line
        return line

    def _say(self, turn: Turn, model: str, text: str, meta: dict[str, Any], kind: str) -> None:
        """A line Kiwibro says itself, as its own message."""
        said = self.db.add_message(turn.conversation_id, "assistant", text, model=model, meta=meta)
        turn.last_message_id = said["id"]
        turn.emit("delta", {"text": ("\n\n" if turn.reply_text.strip() else "") + text})
        turn.reply_text += "\n" + text
        turn.inference["said_by_kiwibro"] = kind

    def _say_alone(self, turn: Turn, conversation: dict[str, Any], settings: dict[str, Any], model: str,
                   text: str, meta: dict[str, Any], *, kind: str = "goal") -> None:
        """A whole turn answered by code: no model is asked."""
        self._emit_meta(turn, conversation, settings, model=model)
        reply = self.db.add_message(turn.conversation_id, "assistant", text, model=model,
                                    meta={"checked_by_kiwibro": True, **meta})
        turn.last_message_id = reply["id"]
        turn.reply_text = text
        turn.inference["said_by_kiwibro"] = kind
        turn.emit("delta", {"text": text})
        turn.finish("done", {
            "message_id": reply["id"], "aborted": False, "model": model, "usage": self._usage_payload(turn),
            "stats": {"tool_calls": 0, "tool_rounds": 0,
                      "duration_ms": int((time.monotonic() - turn.started_at) * 1000)},
            "inference": turn.inference,
            **({"shown_files": meta["shown_files"]} if "shown_files" in meta else {}),
        })

    @staticmethod
    def _note_page(turn: Turn, item: dict[str, Any], workspace: Workspace, target: Path) -> None:
        """A write put an HTML page, or a stylesheet or script beside one, in the workspace: it is looked at
        when the turn would end."""
        if item["location"]:  # a folder the user named, outside the workspace
            return
        if item["name"] == "component":
            try:
                kit = components.default_library().get(item["args"].get("name") or "")
                names = kit.output_paths(item["args"].get("values") or {})
            except components.ComponentError:
                return
            for name in names:
                if name.lower().endswith(pagecheck.HTML_SUFFIXES):
                    turn.pages.note_html(workspace, target / name, kit.name)
        elif target.suffix.lower() in pagecheck.HTML_SUFFIXES:
            turn.pages.note_html(workspace, target)
        else:
            turn.pages.note_changed(target)

    def _look_after_write(self, turn: Turn, model: str, written_html: set[str]) -> str:
        due = [page.path for page in turn.pages.pages.values() if page.dirty]
        if len(due) != 1 or due[0] not in written_html or turn.pages.unfinished() is not None:
            return ""
        # Only model text can satisfy an explicitly requested answer. Check the plan
        # before our automatic inspection adds any similarly worded text to the reply.
        needs_reply = (turn.goal or _PAGE_REPLY_REQUEST.search(turn.message)
                       or (turn.plan is not None and turn.plan.unmet(turn.reply_text)))
        outcome = self._look_or_review(turn, model, "", None, native=True)
        return "more" if outcome == "ended" and needs_reply else outcome

    def _look_or_review(self, turn: Turn, model: str, content: str,
                        message: dict[str, Any] | None, *, native: bool) -> str:
        """The turn would end here. A page it wrote or changed is looked at first, and a goal turn checks its other
        work. "more": the model gets another round; "ended": Kiwibro has said the last line; "": nothing to do."""
        if turn.abort.is_set():
            return ""
        try:
            return self._looking(turn, model, content, message, native=native)
        except TurnAborted:
            raise
        except Exception:  # a check must never break a turn
            log.warning("turn %s: the look at the page failed", turn.conversation_id, exc_info=True)
            return ""

    def _looking(self, turn: Turn, model: str, content: str, message: dict[str, Any] | None, *, native: bool) -> str:
        pages = turn.pages
        limit = pageloop.GOAL_LOOKS if turn.goal else pageloop.LOOKS
        page = pages.due()
        if page is None:
            stuck = pages.unfinished() if message is not None else None
            if stuck is not None:  # the problems were named and nothing was changed: more looks would say the same
                if native and _RENDER_REQUEST.search(_CODE_FENCES.sub("", turn.message)) and (
                    _PAGE_REPLY_REQUEST.search(turn.message) or (turn.plan is not None and turn.plan.remaining())
                ):
                    if not stuck.said:
                        self._stop_looking(turn, model, stuck, "", None)
                    return ""
                self._stop_looking(turn, model, stuck, content, message)
                return "ended"
            return self._review_goal(turn, content, message)
        if pages.looks >= limit:
            if not page.findings:
                return ""
            self._stop_looking(turn, model, page, content, message)
            return "ended"
        line = prompts.LOOK_FIRST.format(file=page.path) if page.looks == 0 else prompts.LOOK_AGAIN
        args = {"path": page.path}
        settings = self._settings()
        decision = None
        if native:
            with turn.steering_lock:
                if turn.steering_received:
                    return ""
            if (not settings.get("agent_enabled", True) or _RENDER_REFUSAL.search(turn.message)
                    or page.workspace.root != self._workspace(turn.conversation_id).root
                    or safety.permission(settings, "look_at_page") != "auto"
                    or safemode.gate(self.db, turn.conversation_id, "look_at_page").refusal):
                return ""
            decision = safety.decide(settings, "look_at_page", args, workspace=page.workspace,
                                     turn_state=turn.safety, risk="read")
            if decision.mode != "auto":
                return ""
        call = {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                "function": {"name": "look_at_page", "arguments": json.dumps(args)}}
        phase, label = tools.phase_for("look_at_page")
        turn.emit("status", {"phase": phase, "label": label})
        context = ToolContext(
            workspace=page.workspace, memory=self.memory, search=self.search, conversation_id=turn.conversation_id,
            llm=self.llm, current_model=turn.model, notes=self.notes, settings=settings,
            look=self._look_options(turn, page.workspace, page.path, page.kit),
        )
        started = time.monotonic()
        self._raise_if_aborted(turn)
        with safety.applied(decision):
            result = tools.execute_tool("look_at_page", args, context)  # nothing is stored before it has run
        duration = int((time.monotonic() - started) * 1000)
        self._raise_if_aborted(turn)
        # What the user sees: the line, then the look. A reply that already claimed the page was done is taken back.
        held = content if message is not None and content.strip() else ""
        if message is not None:
            lead = message["content"].removesuffix(content)
            self.db.update_message(message["id"], content=f"{lead.rstrip()}\n\n{line}".strip(), tool_calls=[call])
            turn.last_message_id = message["id"]
            if held:
                turn.emit("retract", {"text": held, "now": True})
        else:
            turn.last_message_id = self.db.add_message(
                turn.conversation_id, "assistant", line, tool_calls=[call], model=turn.model)["id"]
        turn.emit("delta", {"text": ("\n\n" if turn.reply_text.strip() else "") + line})
        turn.reply_text += "\n" + line
        turn.emit("tool_call", {"id": call["id"], "name": "look_at_page", "args": args, "risk": "read",
                                "requires_approval": False})
        turn.tool_calls_made += 1
        if result.ok:
            turn.tools_ok.append("look_at_page")
        look = (result.meta or {}).get("look") or {}
        found = list(look.get("findings") or [])
        before = list(page.findings) if page.looks else None
        self._note_look(turn, page, look if result.ok else {"could_not": True})
        if found and page.kit:  # a kit page is made again by the kit, with other values
            folder = page.workspace.public(page.folder)
            fix = prompts.LOOK_KIT_FIX.format(kit=page.kit, folder=folder or ".", file=page.path,
                                              lines=pageloop.settings_lines(page))
            result = replace(result, content=f"{result.content}\n{fix}".rstrip())
        self._record_tool_result(turn, call["id"], "look_at_page", result, duration, args)
        files = ", ".join(turn.finished_files or turn.lifted)
        kit_made = prompts.KIT_MADE.format(files=files) if page.kit and files else ""
        meta = {"done_for_you": True, "kit": turn.finished_kit, "files": list(turn.finished_files or turn.lifted)}
        if not result.ok or (look.get("could_not") and not found):  # no verdict: the page is left as it is
            why = str(look.get("could_not") or result.content.removeprefix("Error:")).strip().rstrip(".")
            turn.inference["looked"] = "could not"
            page.said = True
            self._say(turn, model, "\n\n".join(filter(None, (prompts.LOOK_BLIND.format(file=page.path, why=why), kit_made or held))),
                      meta if kit_made else {"checked_by_kiwibro": True}, "kit" if kit_made else "look")
            return "more" if self._continue_after_look(turn) else "ended"
        if not found:
            turn.inference["looked"] = "good"
            page.said = True
            self._say(turn, model, "\n\n".join(filter(None, (pageloop.good(look), kit_made or held))),
                      meta if kit_made else {"checked_by_kiwibro": True}, "kit" if kit_made else "look")
            return "more" if self._continue_after_look(turn) else "ended"
        if pages.looks >= limit:
            self._stop_looking(turn, model, page, "", None)
            return "ended"
        if turn.finished_files:  # a finished kit that failed its look may be changed again
            turn.lifted, turn.finished_files = list(turn.finished_files), []
        turn.said_next = pageloop.verdict(before, found)
        return "more"

    @staticmethod
    def _continue_after_look(turn: Turn) -> bool:
        if turn.plan is None or not turn.plan.unmet(turn.reply_text):
            return False
        turn.pending_review = turn.plan.progress_line(turn.reply_text)
        return True

    @staticmethod
    def _note_look(turn: Turn, page: pageloop.Page, look: dict[str, Any]) -> None:
        page.dirty = False
        page.said = False
        page.looks += 1
        turn.pages.looks += 1
        page.findings = list(look.get("findings") or [])
        page.confirmed = list(look.get("confirmed") or [])
        page.inconclusive = bool(look.get("could_not"))

    def _stop_looking(self, turn: Turn, model: str, page: pageloop.Page, content: str,
                      message: dict[str, Any] | None) -> None:
        """Kiwibro stops and says what is still wrong, in place of the reply that claimed the page was done."""
        n = turn.pages.looks
        line = prompts.LOOK_STOPPED.format(tries=f"{n} try" if n == 1 else f"{n} tries",
                                           problems="; ".join(item["short"] for item in page.findings))
        turn.inference["looked"] = "stopped"
        page.said = True
        if message is None or not content.strip():
            self._say(turn, model, line, {"checked_by_kiwibro": True}, "look")
            return
        lead = message["content"].removesuffix(content)
        redundant = re.search(r"(?:Not good enough yet:|Still not right:|Worse than before:|That made it worse:)", lead, re.I)
        if redundant:
            turn.emit("retract", {"text": lead[redundant.start():] + content, "now": True})
            lead = lead[:redundant.start()]
        else:
            turn.emit("retract", {"text": content, "now": True})
        self.db.update_message(message["id"], content=f"{lead.rstrip()}\n\n{line}".strip())
        turn.emit("delta", {"text": ("\n\n" if turn.reply_text.strip() else "") + line})
        turn.reply_text += "\n" + line
        turn.inference["said_by_kiwibro"] = "look"

    def _review_goal(self, turn: Turn, content: str, message: dict[str, Any] | None) -> str:
        """A goal turn that made no page: the written files are checked again, and the model is asked to check
        its work against the goal, up to three times."""
        if not turn.goal or turn.pages.pages or not turn.tool_calls_made or message is None:
            return ""
        if turn.reviews and re.fullmatch(r"\W*done\W*", content, re.IGNORECASE):  # it says all of it is done
            self.db.update_message(message["id"], content="")
            turn.emit("retract", {"text": content, "now": True})
            return ""
        if turn.reviews >= pageloop.GOAL_REVIEWS:
            return ""
        turn.reviews += 1
        broken = []
        for target, (_, root) in list(turn.syntax.items()):
            shown = Path(target).name
            try:
                problem = syntaxcheck.check(Path(target), shown, confine=self._confiner(root))
            except Exception:  # a check must never break a turn
                continue
            turn.syntax[target] = (problem, root)
            if problem is not None:
                broken.append(problem.for_tool())
        turn.pending_review = "\n".join([*broken, prompts.GOAL_REVIEW.format(goal=turn.goal)])
        turn.emit("status", {"phase": "thinking", "label": "Checking the work against the goal"})
        return "more"

    def _goal_line(self, turn: Turn, model: str) -> None:
        """The last line of a goal turn: what was checked and passed, what still fails. Only what a check showed."""
        if not turn.goal or turn.abort.is_set():
            return
        passed, failing, unlooked = [], [], []  # (what the check showed, whether an earlier line said it)
        inconclusive = 0
        for page in turn.pages.pages.values():
            if page.looks == 0 or page.dirty:
                unlooked.append(page.path)
            elif page.findings:
                failing.append((f"{page.path}: " + "; ".join(item["short"] for item in page.findings), page.said))
            elif page.inconclusive:
                inconclusive += 1
                if not page.said:
                    unlooked.append(page.path)
            else:
                passed.append((f"{page.path}: " + (pagecheck.join_words(page.confirmed) if page.confirmed
                                                    else "no problems were found"), page.said))
        parsed = []
        for target, (problem, root) in turn.syntax.items():
            if problem is None and syntaxcheck.can_check(Path(target)):
                parsed.append(Path(target).name)
            elif problem is not None and not turn.inference.get("broken_files"):
                failing.append((problem.for_reply(), False))
        turn.inference["goal_checked"] = {"passed": len(passed) + len(parsed), "failing": len(failing)}
        parts = [f"Checked {item}." for item, said in passed if not said]
        if parsed:
            parts.append(prompts.GOAL_CHECKED.format(files=", ".join(parsed)))
        if unlooked:
            parts.append(prompts.GOAL_UNLOOKED.format(files=", ".join(unlooked)))
        if any(not said for _, said in failing):
            parts.append(prompts.GOAL_FAILING.format(problems=" ".join(item for item, said in failing if not said)))
        if not parts and (passed or failing or inconclusive):
            return  # every page was reported by an earlier line of this turn
        if not parts and turn.plan is not None and any(
            step.kind == "write" for step, _reason in turn.plan.unmet(turn.reply_text)
        ):
            return  # the plan already reports the missing artifact
        self._say(turn, model, " ".join(parts) or prompts.GOAL_UNCHECKED, {"checked_by_kiwibro": True, "goal": True}, "goal")

    def _english_only(self, turn: Turn, conversation: dict[str, Any], settings: dict[str, Any], model: str) -> bool:
        """A message that is not in English gets one fixed reply asking for English, written by
        code: no model is asked, so it is the same whatever model is loaded."""
        if not settings.get("english_only", True) or not settings.get("sense_enabled", True):
            return False
        found = readings.language(turn.message)
        if found is None:
            return False
        text = readings.english_only_reply(found)
        log.info("turn %s: not English (%s, %.2f); asked for English", turn.conversation_id, found.code,
                 found.confidence)
        self._emit_meta(turn, conversation, settings, model=model)
        reply = self.db.add_message(turn.conversation_id, "assistant", text, model=model,
                                    meta={"english_only": True, "language": found.code})
        turn.last_message_id = reply["id"]
        turn.reply_text = text
        turn.inference["english_only"] = found.code
        turn.emit("delta", {"text": text})
        turn.finish("done", {
            "message_id": reply["id"], "aborted": False, "model": model, "usage": self._usage_payload(turn),
            "stats": {"tool_calls": 0, "tool_rounds": 0,
                      "duration_ms": int((time.monotonic() - turn.started_at) * 1000)},
            "inference": turn.inference,
        })
        return True

    def _read_message(self, turn: Turn, settings: dict[str, Any]) -> readings.TurnReading:
        """The helpers' reading of the message, with the exchange before it for topic shifts."""
        if not settings.get("sense_enabled", True):
            return readings.TurnReading()
        before = ""
        try:
            earlier = [m for m in self.db.recent_messages(turn.conversation_id, limit=6)
                       if m.get("role") in ("user", "assistant") and m.get("id") != turn.user_message_id
                       and str(m.get("content") or "").strip()]
            users = [i for i, m in enumerate(earlier) if m["role"] == "user"]
            if users:
                after = [m for m in earlier[users[-1] + 1:] if m["role"] == "assistant"]
                reply = str(after[-1]["content"]) if after else ""
                before = f"{str(earlier[users[-1]]['content'])[:600]} {reply[:300]}".strip()
        except Exception:  # a convenience; never break a turn
            log.warning("turn %s: could not read the exchange before", turn.conversation_id, exc_info=True)
        found = readings.read(turn.message, before)
        if turn.model:
            found.threshold = readings.brain().calibrated_threshold(turn.model, "steer_failed", readings.NEW_TOPIC_SURE)
        turn.before = before
        summary = found.summary()
        if summary:
            turn.inference["reading"] = summary
        return found

    def _search_first(self, turn: Turn, settings: dict[str, Any]) -> bool:
        """The message asks for a search, or about something only a search knows (news, weather,
        prices, who won): Kiwibro runs it before the model writes a word. A model that answers
        first writes from what it remembers, and a streamed reply cannot be taken back, so the
        answer is written from the results instead, whatever the model."""
        if not connectivity.online():
            return False
        if turn.facts is None or turn.facts.small_talk or "web_search" not in turn.facts.tools:
            return False
        # A reaction that carries a question of its own is answered as asked: nothing is done again,
        # so reading a normal message as a complaint by mistake starts no search and hides no answer.
        redo = turn.reaction if turn.reaction is not None and not turn.reaction.asks else None
        try:
            reading = turn.reading or readings.TurnReading()
            if redo is not None:
                query = reactions.redo_query(redo) if self._redo_on_web(turn, redo) else ""
                if query and redo.fresher and not re.search(r"\b(?:today|latest|current|now|this\s+(?:week|year))\b", query, re.I):
                    query = f"{query} latest"
            elif turn.reaction is None and reactions.score(turn.message, reading) >= reactions.SURE:
                query = ""  # a complaint with nothing before it: its own words are not a search
            else:
                query = self._own_search(turn, reading)
        except Exception:  # a convenience; never break a turn
            log.warning("turn %s: could not read the search the message asks for", turn.conversation_id, exc_info=True)
            return False
        if redo is None and weather.place_asked(turn.message):
            query = turn.message.strip()  # always looked up, as asked: the search reads the place from it
        if not query:
            return False
        if redo is not None:
            turn.redoing = True  # the rejected answer was already set aside when the reaction was read
        return self._run_search_first(turn, settings, query)

    def _browser_first(self, turn: Turn) -> bool:
        """Start an explicitly requested browser navigation at the URL the user gave."""
        if turn.facts is None or "browser" not in turn.facts.tools or not connectivity.online():
            return False
        found = re.fullmatch(
            r"\s*(?:please\s+)?(?:browse(?:\s+to)?|navigate\s+to)\s+<?(https?://[^\s<>]+)>?\s*",
            turn.message, re.I,
        )
        if found is None:
            return False
        turn.acted_instead = "browser"
        turn.inference["browser_started"] = True
        result = self._call_first(turn, "browser", {"action": "open", "url": found[1]})
        landed = str((result.meta or {}).get("url") or "")
        if result.ok and landed:
            said = f"Opened {landed} in the browser."
        else:
            said = f"The browser couldn't open the page. {result.preview or result.content}"
        self._say(turn, str(turn.model), said, {"checked_by_kiwibro": True}, "browser")
        return True

    def _scene_first(self, turn: Turn, model: str, *, native: bool) -> str:
        """Build a scene when the request fits the component's complete command syntax."""
        if turn.facts is None or "component" not in turn.facts.tools or turn.attachments:
            return ""
        request = turn.message
        if turn.visual_brief and not turn.visual_brief.path and re.fullmatch(
            r"\s*(?:please\s+)?(?:redesign\s+it|rebuild\s+it|redo\s+it|try\s+again)\s*[.!?]*", request, re.I,
        ):
            request = turn.visual_brief.request
        elif turn.reaction is not None:
            return ""
        hinge = _HINGED_PANEL_REQUEST.fullmatch(turn.message.strip()) if not turn.goal else None
        if hinge is not None:
            values = {"filename": hinge["filename"], "edge": hinge["edge"].lower()}
            result = self._call_first(turn, "component", {"action": "use", "name": components.HINGED_PANEL,
                                                          "values": values})
            if result.ok:
                turn.kit_called_for = False
                turn.inference["scene_started"] = True
                reviewed = self._look_or_review(turn, model, "", None, native=native)
                if reviewed:
                    return reviewed
                said = prompts.KIT_MADE.format(files=values["filename"])
            else:
                said = f"Could not create {values['filename']}. {result.content}"
            self._say(turn, model, said, {"checked_by_kiwibro": True}, "kit")
            return "ended"
        values = components.scene_request(request)
        if values is None or not values.get("filename"):
            return ""
        if components.requested_scene_filename(request) is None:
            filename = Path(values["filename"])
            folder = self._workspace(turn.conversation_id).root
            for number in range(1, 51):
                candidate = filename.name if number == 1 else f"{filename.stem}-{number}{filename.suffix}"
                target = folder / candidate
                if not (target.exists() or target.is_symlink()):
                    values["filename"] = candidate
                    break
            else:
                return ""
        self._call_first(turn, "component", {"action": "use", "name": "web/scene-3d", "values": values})
        if "component" in turn.tools_ok:
            turn.kit_called_for = False  # any remaining work starts from the file on disk
            turn.inference["scene_started"] = True
            return self._look_or_review(turn, model, "", None, native=native) or "continue"
        return "continue"

    def _native_visual_first(self, turn: Turn, model: str, prepared: PreparedContext,
                             tool_list: list[dict[str, Any]] | None) -> str:
        """Ask for one bounded component decision before general visual generation."""
        info = prepared.model_info or {}
        if (not _native_mind(model, info) or info.get("arch") != "gemma4" or turn.goal or turn.attachments
                or turn.reaction is not None or turn.steering_received or turn.prompt_changed
                or turn.plan is None or _PAGE_REPLY_REQUEST.search(turn.message) or plan.told_to_search(turn.message)
                or not any(item["function"]["name"] == "component" for item in tool_list or ())):
            return ""
        bindings = visual_brief.hinge_bindings(turn.message)
        if bindings is None:
            return ""
        target = self._workspace(turn.conversation_id).root / bindings["filename"]
        writes = [step for step in turn.plan.steps if step.kind == "write"]
        if (target.exists() or target.is_symlink() or len(writes) != 1 or writes[0].target is None
                or writes[0].target.path != target or any(step.kind in {"read", "run"} for step in turn.plan.steps)):
            return ""
        offered = visual_action.hinged_tools(bindings)
        if not offered:
            return ""
        messages = list(prepared.messages)
        # The normal scaffold repeats the entire ungrouped plan and kit instructions.
        # Keep the user's brief, memories and directives in this short-scoped request.
        note = prepared.turn_context
        latest = messages[-1]
        if note and latest["role"] == "user" and isinstance(latest.get("content"), str) and latest["content"].endswith(note):
            lean_note = note
            kit = components.default_library().get(components.HINGED_PANEL)
            for scaffold in (turn.plan.note(), components.advice(kit)):
                if scaffold:
                    lean_note = lean_note.replace(scaffold, "", 1)
            messages[-1] = {**latest, "content": latest["content"][:-len(note)] + lean_note}
        messages.append({"role": "user", "content": (
            "Choose one component action for my full brief above. Action use builds a rectangular panel on "
            "a fixed frame with the already bound values. Action show continues with a custom design if the "
            "kit cannot meet a requirement. Review these values bound from my brief. "
            + json.dumps(bindings, ensure_ascii=False)
        )})
        turn.emit("status", {"phase": "thinking", "label": "Choosing a visual component"})
        try:
            bind_turn(turn.conversation_id, turn.emit)
            result = self.llm.stream_chat(
                model=model, messages=messages, tools=offered, temperature=0, max_tokens=64, abort=turn.abort,
                extra={"tool_choice": "required", "parallel_tool_calls": False,
                       "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}},
            )
        except LLMError:
            log.info("turn %s: bounded visual action unavailable", turn.conversation_id)
            result = None
        self._raise_if_aborted(turn)
        self._drain_steering(turn)
        turn.kit_called_for = False
        if result is None:
            return ""
        self._record_usage(turn, result)
        if result.finish_reason not in {"stop", "tool_calls"} or turn.steering_received:
            return ""
        action = visual_action.hinged_action(bindings, result.tool_calls)
        if action is None or action["action"] != "use":
            return ""
        turn.inference["scene_started"] = True
        applied = self._call_first(turn, "component", action)
        if not applied.ok:
            return "continue"
        # The accepted kit covers this single file's specification. Keep its recorded
        # write in the plan and let the regular browser review check the resulting page.
        turn.plan.steps = writes
        turn.emit("plan", {"steps": turn.plan.statuses()})
        return self._look_or_review(turn, model, "", None, native=True) or "continue"

    def _redo_on_web(self, turn: Turn, reaction: Any) -> bool:
        """Whether doing the request again means searching: it asked for the web or for something
        only the web knows, the user now says to use the web, or the answer before came from a search."""
        if reaction.wants_web or reaction.fresher:
            return True
        if plan.search_request(reaction.request)[0] or research.asks_for_news(reaction.request):
            return True
        return bool(self._last_search(turn))

    def _last_search(self, turn: Turn) -> str:
        """The query of the web search the turn before this one ran ("" if it ran none)."""
        earlier = [m for m in self.db.recent_messages(turn.conversation_id, limit=14)
                   if m.get("id") != turn.user_message_id]
        users = [i for i, m in enumerate(earlier) if m.get("role") == "user"]
        for message in reversed(earlier[users[-1]:] if users else []):
            for call in message.get("tool_calls") or []:
                function = (call or {}).get("function") or {}
                if function.get("name") == "web_search":
                    try:
                        return str(json.loads(function.get("arguments") or "{}").get("query") or "")
                    except (TypeError, ValueError):
                        return ""
        return ""

    def _set_aside_rejected(self, turn: Turn) -> None:
        """The answer the user turned down is not shown to the model again: everything Kiwibro
        said in the turn before this one. A plain rejection also keeps what was shown, so the
        new search lists other stories first; a message that says what was meant keeps the
        subject of the request, so the new results stay on it."""
        shown: list[str] = []
        earlier = [m for m in self.db.recent_messages(turn.conversation_id, limit=14) if m.get("id") != turn.user_message_id]
        for message in reversed(earlier):
            if message.get("role") == "user":
                break
            text = str(message.get("content") or "").strip()
            if message.get("role") == "assistant" and text:
                self.db.update_message(message["id"], meta={**(message.get("meta") or {}), "rejected": True})
            if text:
                shown.append(text)
        reaction = turn.reaction
        if reaction is None:
            return
        if reaction.kind == reactions.REFINE:
            asked = research.news_request(plan.query_of(reaction.request) or reaction.request)
            subject = asked.topic if asked is not None and asked.topic else plan.query_of(reaction.request)
            turn.must_mention = tuple(word for word in terms.content_words(subject) if len(word) >= 3)[:6]
        else:
            turn.shown_before = "\n".join(shown)

    def _read_reaction(self, turn: Turn, settings: dict[str, Any]) -> Any:
        """Whether the message turns the last answer down (reactions.py), and the request it is about.
        The helpers' reading adds to the signs in the words; with the helpers off the words decide alone."""
        try:
            earlier = [m for m in self.db.recent_messages(turn.conversation_id, limit=14)
                       if m.get("role") in ("user", "assistant") and m.get("id") != turn.user_message_id]
            found = reactions.read(turn.message, turn.reading, earlier)
            if found is None:
                return None
            current = self.db.get_message(turn.user_message_id) or {}
            self.db.update_message(turn.user_message_id, meta={**(current.get("meta") or {}), "reaction": found.kind})
        except Exception:  # a convenience; never break a turn
            log.warning("turn %s: could not read the reaction", turn.conversation_id, exc_info=True)
            return None
        log.info("turn %s: the message turns the last answer down (%s, %.2f)", turn.conversation_id, found.kind, found.score)
        turn.inference["reaction"] = found.kind
        return found

    def _look_first(self, turn: Turn, settings: dict[str, Any]) -> bool:
        """A question about this computer or one of the user's folders: Kiwibro makes the
        read-only call first, so the answer is written from what is really there."""
        if turn.facts is None or turn.facts.small_talk or turn.plan is not None:
            return False
        redo = turn.reaction is not None and not turn.reaction.asks
        try:
            earlier = [m for m in self.db.recent_messages(turn.conversation_id, limit=8)
                       if m.get("role") == "user" and m.get("id") != turn.user_message_id]
            before = str(earlier[-1].get("content") or "") if earlier else ""
            # Not only the tools listed for the model: every read-only look the user has not switched off.
            allowed = frozenset(name for name in LOOK_TOOLS
                                if name in tools.TOOL_SPECS and tools.permission_mode(settings, name) != "deny")
            # "try again": what the turned-down answer measured is measured again, whichever model writes the new one
            looks = (self._measured_before(turn, allowed) if redo
                     else lookfirst.calls(turn.message, self._workspace(turn.conversation_id).root, allowed, before))
        except Exception:  # a convenience; never break a turn
            log.warning("turn %s: could not look first", turn.conversation_id, exc_info=True)
            return False
        if not looks:
            return False
        calls = []
        for look in looks:
            call = {"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                    "function": {"name": look.name, "arguments": json.dumps(look.args, ensure_ascii=False)}}
            if look.folder is not None:
                turn.routes[call["id"]] = plan.Route(Workspace(look.folder), dict(look.args), look.shown)
            calls.append(call)
        log.info("turn %s: looking first with %s", turn.conversation_id, [look.name for look in looks])
        message = self.db.add_message(turn.conversation_id, "assistant", "", tool_calls=calls, model=turn.model)
        turn.last_message_id = message["id"]
        turn.inference["looked_first"] = [look.name for look in looks]
        self._handle_tool_calls(turn, calls, settings)
        said = ""
        try:
            for look in looks:  # a folder inside the workspace is named by its path
                if look.name == "list_files" and "list_files" in turn.looked and not turn.looked["list_files"].get("shown"):
                    turn.looked["list_files"]["shown"] = look.shown or str(look.args.get("path") or "")
            if not redo and all(look.name in turn.looked for look in looks):
                said = lookfirst.answer(turn.message, turn.looked)
        except Exception:  # a convenience; the model answers from the result instead
            log.warning("turn %s: could not answer from the look", turn.conversation_id, exc_info=True)
        if said:
            log.info("turn %s: the look is the answer", turn.conversation_id)
            reply = self.db.add_message(turn.conversation_id, "assistant", said, model=turn.model, meta={"from_look": True})
            turn.last_message_id = reply["id"]
            turn.reply_text = said
            turn.inference["answered_from_look"] = True
            turn.emit("delta", {"text": said})
            return True
        turn.pending_review = prompts.LOOKED_FIRST
        return True

    def _measured_before(self, turn: Turn, allowed: frozenset[str]) -> list[lookfirst.Look]:
        """The measurements of this computer that the turned-down answer was written from, oldest first."""
        looks: list[lookfirst.Look] = []
        earlier = [m for m in self.db.recent_messages(turn.conversation_id, limit=14) if m.get("id") != turn.user_message_id]
        for message in reversed(earlier):
            if message.get("role") == "user":
                break
            for call in reversed(message.get("tool_calls") or []):
                function = call.get("function") or {}
                name, raw = str(function.get("name") or ""), function.get("arguments")
                try:
                    args = json.loads(raw) if isinstance(raw, str) else raw
                except ValueError:
                    continue
                look = lookfirst.Look(name, args if isinstance(args, dict) else {})
                if name in MEASURES and name in allowed and look not in looks:
                    looks.append(look)
        return looks[::-1]

    def _own_search(self, turn: Turn, reading: Any) -> str:
        """The search the message itself asks for ("" for none)."""
        query, _borrowed = plan.search_request(turn.message)
        if query and readings.needs_no_search(reading) and not plan.told_to_search(turn.message):
            log.info("turn %s: the helpers see no need for the web; no search first", turn.conversation_id)
            query = ""
        elif query and not plan.told_to_search(turn.message) and self._about_the_machine(turn):
            log.info("turn %s: a follow-up to a look at this computer; no search first", turn.conversation_id)
            query = ""
        elif (not query and readings.wants_search(reading) and not readings.follows_up(reading)
              and not readings.is_feedback(reading) and not readings.names_a_file_or_link(turn.message)
              and not self._about_the_machine(turn)):
            query = plan.query_of(turn.message)  # live data or an explicit ask the word rules missed
        query = research.with_time_words(query, turn.message) if query else ""
        if not query and research.asks_for_news(turn.message):  # "summarize today's ai news"
            query = turn.message.strip().rstrip("?.! ")
        if not query:
            query = self._follow_up_search(turn, reading)
        return query

    def _about_the_machine(self, turn: Turn) -> bool:
        """A short follow-up to an answer that came from a look at this computer ("and today?") is about the
        same computer. Nothing in it names the web (an explicit ask for a search or for news is read before
        this), so the helpers' guess that "today" means live data does not start a search."""
        if len(turn.message.split()) > lookfirst.FOLLOW_WORDS:
            return False
        earlier = [m for m in self.db.recent_messages(turn.conversation_id, limit=14) if m.get("id") != turn.user_message_id]
        users = [i for i, m in enumerate(earlier) if m.get("role") == "user"]
        answered = earlier[users[-1]:] if users else []  # the message before this one and what answered it
        called = {str(((call or {}).get("function") or {}).get("name") or "")
                  for m in answered if m.get("role") == "assistant" for call in m.get("tool_calls") or []}
        return bool(called) and called <= set(LOOK_TOOLS)

    def _follow_up_search(self, turn: Turn, reading: Any) -> str:
        """"And who came second?" after an answer that came from a search: the same subject is
        searched again with the new question, instead of being answered from memory."""
        text = turn.message.strip()
        if len(text.split()) > 12 or reactions.reworks(text) or plan._OWN.search(text):
            return ""
        asks = text.endswith("?") or bool(plan._QUESTION.match(text))
        leads = bool(re.match(r"(?:and|what\s+about|how\s+about|also|but|then)\b", text, re.I))
        if not ((asks or leads) and (leads or readings.follows_up(reading) or readings.continues(reading))):
            return ""
        previous = self._last_search(turn)
        if not previous:
            return ""
        return " ".join(f"{research.broader(previous)} {plan.query_of(text) or text}".split())[:200]

    def _run_search_first(self, turn: Turn, settings: dict[str, Any], query: str) -> bool:
        call = {
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {"name": "web_search", "arguments": json.dumps({"query": query}, ensure_ascii=False)},
        }
        log.info("turn %s: searching first for %s", turn.conversation_id, json.dumps(query, ensure_ascii=False)[:160])
        message = self.db.add_message(turn.conversation_id, "assistant", "", tool_calls=[call], model=turn.model)
        turn.last_message_id = message["id"]
        turn.acted_instead = "web_search"
        turn.inference["searched_first"] = True
        turn.own_search = True
        try:
            self._handle_tool_calls(turn, [call], settings)
        finally:
            turn.own_search = False
        more = turn.plan is not None and any(step.kind != "web" for step in turn.plan.remaining())
        found = [m for m in self.db.recent_messages(turn.conversation_id, limit=2) if m.get("role") == "tool"]
        news = bool(found) and str(found[-1].get("content") or "").startswith(research.NEWS_HEAD)
        bulletin = "\n".join(line for line in str(found[-1]["content"]).splitlines()
                             if not line.startswith("[Kiwibro")).strip() if news else ""  # notes for the model
        if news and not more and research.bulletin_is_the_answer(turn.message):
            log.info("turn %s: the news bulletin is the answer", turn.conversation_id)
            reply = self.db.add_message(turn.conversation_id, "assistant", bulletin, model=turn.model,
                                        meta={"news_bulletin": True})
            turn.last_message_id = reply["id"]
            turn.reply_text = bulletin
            turn.inference["news_bulletin"] = True
            turn.emit("delta", {"text": bulletin})
            return True
        told = str(found[-1].get("content") or "") if found else ""
        if told.startswith(research.WEATHER_HEAD) and not more and len(plan.questions(turn.message)) <= 1:
            said = told.split("\n\n", 1)[-1].strip()
            log.info("turn %s: the forecast data is the answer", turn.conversation_id)
            reply = self.db.add_message(turn.conversation_id, "assistant", said, model=turn.model, meta={"from_look": True})
            turn.last_message_id = reply["id"]
            turn.reply_text = said
            turn.inference["answered_from_look"] = True
            turn.emit("delta", {"text": said})
            return True
        if news and not more:
            turn.bulletin = bulletin
        then = prompts.SEARCHED_FIRST_THEN if more else ""
        if turn.redoing and turn.reaction is not None and not news:
            turn.pending_review = prompts.REDO_FIRST.format(request=turn.reaction.request.strip()[:300], then=then)
        else:
            turn.pending_review = (prompts.NEWS_FIRST if news else prompts.SEARCHED_FIRST).format(then=then)
        return True

    _PLACEHOLDER = re.compile(r"\[(?!Kiwibro)[A-Za-z][A-Za-z _/'-]{2,40}\](?!\()|\{\{[^{}\n]{1,40}\}\}|<(?:insert|your|placeholder)[^<>\n]{0,40}>", re.I)

    _ONLY_A_BRACKET = re.compile(r"\s*\[(?!Kiwibro)[^\[\]]{3,300}\]\s*")
    # "[One coherent paragraph summarizing the news from the results.]": a sentence in brackets
    # that describes the answer instead of giving it. No digits, quotes or code in it, and not a link.
    _BRACKET_SENTENCE = re.compile(r"\[(?!Kiwibro)([A-Za-z][^\[\]\n\d\"=`]{24,300})\](?!\()")
    _CODE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]+`", re.S)
    BRACKET_SENTENCE_WORDS = 5

    def _blanks(self, text: str) -> list[str]:
        """The placeholders in a reply: a slot left to fill ("[Name]", "{{city}}"), or a bracketed
        line that says what should be written there."""
        prose = self._CODE.sub(" ", text or "")
        found = list(self._PLACEHOLDER.findall(prose))
        found += [inner[:60] for inner in self._BRACKET_SENTENCE.findall(prose)
                  if len(inner.split()) >= self.BRACKET_SENTENCE_WORDS]
        if not found and self._ONLY_A_BRACKET.fullmatch(text or ""):
            found = [text.strip()[:60]]  # the whole reply is a template line
        return list(dict.fromkeys(found))

    def _sources(self, turn: Turn) -> tuple[list[str], bool]:
        """What the answer must come from, and whether it may say nothing else. This turn's tool
        results; for "summarize them", what the turn before found and said."""
        if turn.evidence and (plan.WEB_TOOLS.intersection(turn.tools_ok) or turn.inference.get("looked_first")):
            return turn.evidence, bool(plan.WEB_TOOLS.intersection(turn.tools_ok))
        if turn.evidence:  # other tools ran: the model may still answer from what it knows
            return [], False
        if not reactions.reworks(turn.message):
            return [], False
        earlier = [m for m in self.db.recent_messages(turn.conversation_id, limit=10)
                   if m.get("id") != turn.user_message_id and m.get("role") in ("assistant", "tool")]
        texts = [str(m.get("content") or "") for m in earlier if str(m.get("content") or "").strip()]
        return (texts, True) if any(m.get("role") == "tool" for m in earlier) else ([], False)

    def _known(self, turn: Turn) -> list[str]:
        known = [turn.message, turn.turn_context, *(turn.facts.asked_before if turn.facts else ())]
        known += [f"{asked} {result}" for asked, result in turn.worked]
        if turn.reaction is not None:
            known.append(turn.reaction.request)
        return known

    REPEAT_MIN_CHARS = 20

    def _not_said_before(self, turn: Turn, model: str, prepared: PreparedContext, round_index: int,
                         result: ChatResult, text_mode: bool) -> ChatResult:
        """A small model deep in a session sometimes answers a new question with an old answer,
        word for word ("where do I live?" gets the cat's name it gave three turns ago). Such a
        reply is written once more, with the two questions set side by side."""
        def bare(words: str) -> str:  # "**Pamuk**." and "pamuk" are the same answer
            return " ".join(re.sub(r"[^\w\s]", "", words.lower()).split())

        text = bare(result.content or "")
        if result.tool_calls or len(text) < self.REPEAT_MIN_CHARS or turn.tools_ok or turn.abort.is_set():
            return result
        if turn.facts is not None and turn.facts.small_talk:
            return result  # two greetings may well get the same greeting back
        try:
            earlier = [m for m in self.db.recent_messages(turn.conversation_id, limit=24)
                       if m.get("id") != turn.user_message_id and m.get("role") in ("user", "assistant")]
            asked, repeated = "", []
            for message in earlier:
                if message.get("role") == "user":
                    asked = " ".join(str(message.get("content") or "").split())
                elif bare(str(message.get("content") or "")) == text and asked and bare(asked) != bare(turn.message):
                    repeated.append((asked, message))
            if not repeated:
                return result
            asked = repeated[0][0]
            log.info("turn %s: the reply repeats an answer to an earlier question; asking again", turn.conversation_id)
            turn.inference["repeated_answer"] = True
            self._record_usage(turn, result, prepared)
            turn.partial_text = ""
            turn.emit("rewrite", {"text": "", "reasoning": ""})
            # The new attempt is not shown what it repeats, and when a helper is chosen it writes it.
            for _asked, message in repeated:
                meta = message.get("meta") or {}
                turn.repeats_set_aside.append((message["id"], meta))
                self.db.update_message(message["id"], meta={**meta, "repeated": True})
            turn.prompt_changed = True
            self._helper_leads(turn, "Kiwi Mind repeated an earlier answer")
            retry = self._stream_with_recovery(
                turn, model, prepared, None, round_index, text_mode=text_mode,
                nudge=prompts.SAID_BEFORE.format(earlier=asked[:200], message=turn.message.strip()[:300]))
            if retry.content.strip() and not retry.tool_calls and bare(retry.content) != text:
                return retry
            # The same again, or nothing: Kiwibro says so itself rather than show the copy or an empty reply.
            self._repair_failed(turn)
            turn.inference["said_by_kiwibro"] = "repeat"
            result.content, result.tool_calls = prompts.REPEATED_ANSWER, []
            turn.partial_text = result.content
            turn.emit("rewrite", {"text": result.content, "reasoning": ""})
        except (TurnAborted, LLMError):
            raise
        except Exception:  # a check must never break a reply
            log.warning("turn %s: repeat check failed", turn.conversation_id, exc_info=True)
        return result

    def _from_memory(self, turn: Turn, model: str, prepared: PreparedContext, round_index: int,
                     result: ChatResult, text_mode: bool) -> ChatResult:
        """"Where do I live?" is answered by a saved fact. A reply without that fact's own name or
        figure gets the fact shown once more; if it is still missing, Kiwibro says the fact itself."""
        if result.tool_calls or turn.tools_ok or turn.abort.is_set() or not turn.recalled:
            return result
        try:
            if not recall.asks_for_a_fact(turn.message):
                return result
            newest = sorted(turn.recalled, key=lambda memory: str(memory.get("updated_at") or ""), reverse=True)
            found = recall.answers(turn.message, [str(memory.get("content") or "") for memory in newest])
            if not found or recall.said(result.content or "", found):
                return result
            log.info("turn %s: the reply leaves out the saved fact it was asked for; showing it again", turn.conversation_id)
            turn.inference["from_memory"] = "asked again"
            self._record_usage(turn, result, prepared)
            turn.partial_text = ""
            turn.emit("rewrite", {"text": "", "reasoning": ""})
            retry = self._stream_with_recovery(
                turn, model, prepared, None, round_index, text_mode=text_mode, cool=True,
                nudge=prompts.FROM_MEMORY.format(facts="\n".join(f"- {fact}" for fact, _telling in found[:3]),
                                                 message=turn.message.strip()[:300]))
            if retry.content.strip() and not retry.tool_calls and recall.said(retry.content, found):
                return retry
            turn.inference["from_memory"] = "said by Kiwibro"
            self._repair_failed(turn)
            retry.content, retry.tool_calls = recall.told(found), []
            turn.partial_text = retry.content
            turn.emit("rewrite", {"text": retry.content, "reasoning": ""})
            return retry
        except (TurnAborted, LLMError):
            raise
        except Exception:  # a check must never break a reply
            log.warning("turn %s: memory check failed", turn.conversation_id, exc_info=True)
        return result

    def _ground_reply(
        self, turn: Turn, model: str, prepared: PreparedContext, tool_list: list[dict[str, Any]] | None,
        round_index: int, result: ChatResult, text_mode: bool,
    ) -> ChatResult:
        """A final answer written after tools ran is checked against what they returned. Names
        and figures found nowhere in the results get one new attempt; if they are still there,
        they are removed, and when too little is left the results are shown as found."""
        if result.tool_calls or not (result.content or "").strip() or turn.abort.is_set() or turn.facts is None:
            return result
        try:
            sources, strict = self._sources(turn)
            known = self._known(turn)
            # One text per result: a statement has to hold within the result it is about.
            separate = ([" ".join(str(entry.get(key) or "") for key in ("title", "source", "snippet", "passage", "url"))
                         for entry in turn.evidence_items] if turn.evidence_items and sources is turn.evidence
                        else grounding.results_in(sources)) if strict else []

            cited = " ".join(str(text or "") for text in (*sources, *known)).lower()

            def named(text: str) -> list[str]:  # "[Reuters]" after a story from Reuters is a reference, not a blank
                return [blank for blank in self._blanks(text) if blank.strip("[]{}<> ").lower() not in cited]

            def judge(text: str) -> tuple[list[Any], list[str]]:
                return (grounding.check(text, sources, known, separate) if sources else []), named(text)

            findings, blanks = judge(result.content)
            if not findings and not blanks:
                return result
            draft = result.content
            turn.inference["grounding"] = {"unsupported": grounding.missing(findings)[:8], "placeholders": blanks[:4]}
            log.info("turn %s: the answer says what no result has: %s %s", turn.conversation_id,
                     grounding.missing(findings)[:8], blanks[:4])
            if blanks and turn.facts.small_talk:  # "hi" answered with a template: there is no value to ask for
                result.content = turn.partial_text = plan.small_talk_reply(turn.message)
                turn.emit("rewrite", {"text": result.content, "reasoning": ""})
                return result
            if turn.ground_left > 0:
                turn.ground_left -= 1
                nudge = (prompts.PLACEHOLDER.format(items=", ".join(blanks[:4])) if blanks
                         else prompts.UNSUPPORTED.format(items=grounding.listed(findings)))
                self._record_usage(turn, result, prepared)
                turn.partial_text = ""
                turn.emit("rewrite", {"text": "", "reasoning": ""})
                turn.emit("status", {"phase": "thinking", "label": "Checking against the sources"})
                retry = self._stream_with_recovery(turn, model, prepared, None, round_index, text_mode=text_mode,
                                                   nudge=nudge, cool=True)
                if retry.content.strip() and not retry.tool_calls:
                    again, blanks_again = judge(retry.content)
                    if len(again) + len(blanks_again) <= len(findings) + len(blanks):
                        result, findings, blanks = retry, again, blanks_again
                if not findings and not blanks and not self._hollow(result.content, draft):
                    turn.inference["grounding"]["fixed"] = True
                    return result
                self._repair_failed(turn)
            cleaned = result.content
            if blanks:
                # the lines with a placeholder go, and with them a line that only announced one
                kept = [line for line in cleaned.split("\n") if not named(line)]
                while kept and (not kept[-1].strip() or kept[-1].rstrip().endswith(":")):
                    kept.pop()
                cleaned = grounding.tidy(kept)
            if findings and strict:
                cleaned = grounding.strip(cleaned, grounding.check(cleaned, sources, known, separate)) if cleaned else ""
            if cleaned and self._hollow(cleaned, draft):
                cleaned = ""
            if not cleaned:  # turned down twice: the facts as the sources give them, or that it was not found
                cleaned = self._as_found(turn, sources) if (sources or turn.evidence) else self._plain_fallback(turn)
                turn.inference["grounding"]["shown_as_found"] = True
            if cleaned != result.content:
                result.content = cleaned
            turn.partial_text = result.content
            turn.emit("rewrite", {"text": result.content, "reasoning": ""})
        except (TurnAborted, LLMError):
            raise
        except Exception:  # a check must never break a reply
            log.warning("turn %s: source check failed", turn.conversation_id, exc_info=True)
        return result

    @staticmethod
    def _hollow(text: str, draft: str) -> bool:
        """Whether a second attempt kept the form and lost the substance: "The answer is." after a
        draft full of names says nothing, and is no more an answer than an empty reply."""
        def said(words: str) -> set[str]:
            return set(terms.content_words(words)) | set(re.findall(r"\d+", words))

        return len(said(text)) < 2 and len(said(draft)) >= 8

    def _plain_fallback(self, turn: Turn) -> str:
        """What Kiwibro says when the model's words could not be used and there are no sources to
        show: a plain reply to a greeting, what was just done, or that no answer came."""
        if turn.facts is not None and turn.facts.small_talk:
            return plan.small_talk_reply(turn.message)
        if turn.done_note:
            return turn.done_note
        return prompts.NO_ANSWER_WITH_TOOLS if turn.tool_calls_made else prompts.NO_ANSWER

    AS_FOUND_CHARS = 700

    def _as_found(self, turn: Turn, sources: list[str]) -> str:
        """What Kiwibro found, in the sources' own words: shown when no wording of the model's
        could be trusted. Never empty: with nothing to show it says that it was not found."""
        if turn.bulletin:
            return prompts.STORIES_AS_FOUND  # the bulletin itself follows
        if turn.evidence_items:
            shown = grounding.digest(turn.evidence_items)
            if shown:
                return shown
        if turn.evidence:  # a look at the computer: the tool's own summary and first lines
            newest = "\n".join(line for line in turn.evidence[-1].split("\n") if not line.startswith("[Kiwibro"))
            head = newest.strip()[: self.AS_FOUND_CHARS]
            if len(newest.strip()) > self.AS_FOUND_CHARS:
                head = head.rsplit("\n", 1)[0] if "\n" in head else head.rsplit(" ", 1)[0] + "…"
            if head:
                return f"{prompts.AS_FOUND}\n\n{head}"
        titles = grounding.headlines(sources)
        if titles:  # "summarize them": the stories by their own titles
            return f"{prompts.IN_THEIR_WORDS} " + "; ".join(titles) + "."
        return prompts.NOT_FOUND

    def _shape_reply(self, turn: Turn, result: ChatResult) -> None:
        """The final reply in the form that was asked for (shape.py): no line said twice, and one
        paragraph when the user asked for one."""
        if result.tool_calls or not (result.content or "").strip() or turn.abort.is_set():
            return
        try:
            shaped = shape.without_repeats(result.content)
            reading = getattr(turn.reading, "reading", None)
            if shape.wants_one_paragraph(turn.message, tuple(getattr(reading, "asks", None) or ())):
                shaped = shape.as_one_paragraph(shaped)
        except Exception:  # tidying up; never break a reply
            log.warning("turn %s: could not shape the reply", turn.conversation_id, exc_info=True)
            return
        if shaped != result.content:
            turn.inference["shaped"] = True
            result.content = turn.partial_text = shaped
            turn.emit("rewrite", {"text": shaped, "reasoning": ""})

    def _show_bulletin(self, turn: Turn, model: str) -> None:
        """The news the model was asked to summarise or explain, under its answer: whatever the
        model made of it, the user sees the real stories, dated and linked."""
        if not turn.bulletin or turn.abort.is_set():
            return
        as_found = bool((turn.inference.get("grounding") or {}).get("shown_as_found"))
        text = turn.bulletin if as_found else f"{prompts.NEWS_SOURCES}\n\n{turn.bulletin}"
        message = self.db.add_message(turn.conversation_id, "assistant", text, model=model, meta={"news_bulletin": True})
        turn.last_message_id = message["id"]
        turn.reply_text += "\n" + text
        turn.emit("delta", {"text": "\n\n" + text})

    def _honest_reply(self, turn: Turn, result: ChatResult) -> None:
        """What only code knows about a final reply, put right in code: a citation marker with no source
        behind it is taken out, and a reply written while the web could not be reached starts by saying so."""
        if result.tool_calls or not (result.content or "").strip() or turn.abort.is_set():
            return
        try:
            text = result.content
            # only a turn that looked something up has sources to count: a reference list the user asked for is theirs
            looked_up = turn.web_tried > 0 or bool(turn.evidence_items) or (
                turn.reading is not None and readings.wants_search(turn.reading))
            if looked_up and not turn.bulletin:  # the stories under the answer are the sources of its markers
                web_ok = len(plan.WEB_TOOLS.intersection(turn.tools_ok))
                text = grounding.without_unsourced_markers(text, max(len(turn.evidence_items), web_ok))
            if self._no_connection(turn) and not turn.said_offline:
                turn.said_offline = True
                text = f"{prompts.NO_CONNECTION_LINE}\n\n{text}"
        except Exception:  # a check must never break a reply
            log.warning("turn %s: honesty check failed", turn.conversation_id, exc_info=True)
            return
        if text != result.content:
            turn.inference["honest"] = True
            result.content = turn.partial_text = text
            turn.emit("rewrite", {"text": text, "reasoning": ""})

    @staticmethod
    def _no_connection(turn: Turn) -> bool:
        """The web was wanted and could not be reached: no web tool worked this turn, and the computer is
        offline or every web call that ran failed for that reason."""
        if plan.WEB_TOOLS.intersection(turn.tools_ok):
            return False
        wanted = turn.web_tried > 0 or (turn.reading is not None and readings.wants_search(turn.reading))
        every_call = turn.web_offline > 0 and turn.web_failed == 0
        return wanted and (not connectivity.online() or every_call)

    @staticmethod
    def _note_finished(turn: Turn, item: dict[str, Any]) -> None:
        """Remember the files of a finished kit: the turn ends there, and in a turn with more
        steps to do, calls that name these files are refused."""
        try:
            kit = components.default_library().get(item["args"].get("name") or "")
        except components.ComponentError:
            return
        if not kit.finished:
            return
        turn.finished_kit = kit.name
        folder = (item["args"].get("path") or "").strip().strip("/")
        for path in kit.output_paths(item["args"].get("values") or {}):
            shown = f"{folder}/{path}" if folder not in ("", ".") else path
            if shown not in turn.finished_files:
                turn.finished_files.append(shown)

    @staticmethod
    def _replaceable(turn: Turn, name: str, args: dict[str, Any], workspace: Workspace) -> frozenset[str]:
        """The pages a component call may write again: the kit and the folder are the same as when the page was
        made in this turn, and the look at it found problems. Any other existing file stays refused."""
        if name != "component" or args.get("action") != "use":
            return frozenset()
        try:
            kit = components.default_library().get(args.get("name") or "").name
            folder = workspace.resolve(args.get("path") or ".")
        except (components.ComponentError, SandboxError):
            return frozenset()
        return frozenset(page.path for page in turn.pages.pages.values()
                         if page.kit == kit and page.findings and not page.dirty
                         and (page.folder == folder or folder in page.folder.parents))

    @staticmethod
    def _touches_finished(turn: Turn, name: str, args: dict[str, Any]) -> str:
        """The finished file a call is about, or ""."""
        if not turn.finished_files:
            return ""
        if name == "component" and args.get("action") == "use":
            try:
                again = components.default_library().get(args.get("name") or "").finished
            except components.ComponentError:
                again = False
            return turn.finished_files[0] if again else ""
        said = json.dumps(args, ensure_ascii=False, default=str)
        return next((path for path in turn.finished_files if path in said), "")

    def _note_changed(self, turn: Turn, item: dict[str, Any]) -> None:
        """Remember a file a successful write call changed, once, in the order it was changed: the
        step-limit message lists them, so a turn stopped by the tool budget says what it did do."""
        workspace = item["workspace"] or self._workspace(turn.conversation_id)
        if item["name"] == "component":  # a kit writes several files into one folder
            if item["args"].get("action") != "use":
                return
            self._note_finished(turn, item)
            try:
                target = workspace.resolve(item["args"].get("path") or ".")
            except SandboxError:
                return
        else:
            target = plan.written_path(item["name"], item["args"], workspace)
        if target is None:
            return
        shown = item["location"] or workspace.public(target)
        if shown not in turn.changed_files:
            turn.changed_files.append(shown)
        self._note_page(turn, item, workspace, target)

    def _check_written(self, turn: Turn, item: dict[str, Any], result: ToolResult) -> ToolResult:
        """After a file was written: does it parse? A file that does not gets one plain line in the tool result,
        so the model repairs it in its next round; the latest answer per file is kept for the end of the turn."""
        workspace = item["workspace"] or self._workspace(turn.conversation_id)
        try:
            target = plan.written_path(item["name"], item["args"], workspace)
            if target is None:
                return result
            shown = item["location"] or str(item["args"].get("path") or target.name)
            problem = syntaxcheck.check(target, shown, confine=self._confiner(workspace.root))
        except Exception:  # a check must never break a turn
            log.warning("turn %s: could not check the written file", turn.conversation_id, exc_info=True)
            return result
        turn.syntax[str(target)] = (problem, workspace.root)
        if problem is None:
            return result
        line = problem.for_tool()
        return replace(result, content=f"{result.content}\n{line}", preview=f"{result.preview} {line}".strip(),
                       meta={**(result.meta or {}), "syntax_error": True})

    @staticmethod
    def _confiner(root: Path) -> Callable[[list[str]], list[str]]:
        """The confinement the file tools use for a command: only the folder is writable, no network."""
        return lambda argv: safety.confine(argv, writable=[root], cwd=root, network=False)

    def _report_broken_files(self, turn: Turn, model: str) -> None:
        """A file written this turn that still does not parse is named under the reply, in Kiwibro's own words:
        whatever the model said about the file, the user is told. Each file is checked once more first, so a
        file mended by a command after the check is not reported."""
        if turn.abort.is_set():
            return
        lines = []
        for target, (problem, root) in turn.syntax.items():
            if problem is None:
                continue
            try:
                problem = syntaxcheck.check(Path(target), problem.path, confine=self._confiner(root))
            except Exception:  # a check must never break a turn
                log.warning("turn %s: could not check %s again", turn.conversation_id, target, exc_info=True)
            if problem is not None:
                lines.append(problem.for_reply())
        if not lines:
            return
        text = "\n".join(lines)
        turn.inference["broken_files"] = lines
        message = self.db.add_message(turn.conversation_id, "assistant", text, model=model, meta={"checked_by_kiwibro": True})
        turn.last_message_id = message["id"]
        turn.reply_text += "\n" + text
        turn.emit("delta", {"text": "\n\n" + text})

    def _report_nothing_done(self, turn: Turn, model: str) -> None:
        """A reply about a file the user named, in a turn where nothing ran: Kiwibro says in its own words that
        nothing was read, changed or removed. A small model writes "Done, I removed it" without calling a tool."""
        if turn.abort.is_set() or turn.tool_calls_made or turn.tools_ok or turn.routes or not turn.reply_text.strip():
            return
        try:
            root = self._workspace(turn.conversation_id).root
            named = _files_named(turn.message, root) & _files_named(turn.reply_text, root)
        except Exception:  # a check must never break a turn
            log.warning("turn %s: could not check what the reply names", turn.conversation_id, exc_info=True)
            return
        if not named:
            return
        turn.inference["nothing_done"] = sorted(named)
        message = self.db.add_message(
            turn.conversation_id, "assistant", prompts.NOTHING_DONE, model=model, meta={"checked_by_kiwibro": True},
        )
        turn.last_message_id = message["id"]
        turn.reply_text += "\n" + prompts.NOTHING_DONE
        turn.emit("delta", {"text": "\n\n" + prompts.NOTHING_DONE})

    def _answer_first(self, turn: Turn, model: str) -> bool:
        """Answer a standalone calculation or a dictated note without model generation."""
        if turn.attachments or turn.plan is not None or turn.goal or turn.reaction is not None:
            return False
        calculated = compute.direct_answer(turn.message)
        if calculated:
            self._say(turn, model, calculated, {"checked_by_kiwibro": True}, "calculate")
            return True
        found = self._note_call(turn) if turn.facts is not None else None
        if found is None:
            return False
        name, args, _, _ = found
        if not name:
            self._say(turn, model, prompts.NOTHING_TO_NOTE, {"checked_by_kiwibro": True}, "note")
            return True
        turn.acted_instead = name
        turn.inference["acted_instead"] = name
        self._call_first(turn, name, args)
        said = turn.done_note or "I couldn't save the note. The tool result gives the reason."
        self._say(turn, model, said, {"checked_by_kiwibro": True}, "note")
        return True

    def _call_first(
        self, turn: Turn, name: str, args: dict[str, Any], *, automatic_workspace: Path | None = None,
    ) -> ToolResult:
        """Record and execute an app-selected call through the same gates as a model call."""
        call = {"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
        message = self.db.add_message(turn.conversation_id, "assistant", "", tool_calls=[call], model=turn.model)
        turn.last_message_id = message["id"]
        result = self._handle_tool_call(turn, call, self._settings(), automatic_workspace=automatic_workspace)
        self._raise_if_aborted(turn)
        return result

    def _native_read_first(
        self, turn: Turn, settings: dict[str, Any], model_info: dict[str, Any],
        tool_list: list[dict[str, Any]] | None, *, literal_field: str | None = None,
    ) -> bool:
        """Run one exact native Auto read so the first generation can use its evidence."""
        if (not _native_mind(turn.model, model_info) or settings.get("tool_profile") not in (None, "auto")
                or not tool_list or tool_list[0]["function"]["name"] != "read_file"
                or _native_auto_names(turn) != {"read_file"} or turn.plan is None):
            return False
        first, *following = turn.plan.steps
        if first.kind != "read" or first.target is None or any(step.kind != "answer" for step in following):
            return False
        match = _NATIVE_READ.fullmatch(first.text.strip())
        if match is None:
            return False
        operand = match["path"]
        if operand[0] in ("\x60", '"', "'") and operand[0] == operand[-1]:
            operand = operand[1:-1]
        try:
            # A token found inside a quoted filename is not necessarily the named file.
            if self._workspace(turn.conversation_id).resolve(operand) != first.target.path:
                return False
        except (SandboxError, RuntimeError):
            return False
        if self._drain_steering(turn):
            return False
        result = self._call_first(turn, "read_file", {"path": first.target.shown})
        self._drain_steering(turn)
        if not result.ok or (result.meta or {}).get("paged"):
            turn.native_unscoped = turn.prompt_changed = True
        elif literal_field:
            value = _literal_read_value(result, literal_field, first.target.shown)
            if value is not None:
                with turn.steering_lock:
                    if not turn.steering_received:
                        self._raise_if_aborted(turn)
                        for step in following:
                            step.done = True
                        self._say(turn, str(turn.model), value, {"checked_by_kiwibro": True}, "read_file")
        return True

    def _native_repo_first(
        self, turn: Turn, model_info: dict[str, Any] | None, tool_list: list[dict[str, Any]] | None,
    ) -> bool:
        """Put one observed directory inventory ahead of a native repo inspection."""
        if (not _native_mind(turn.model, model_info) or turn.goal or turn.attachments or turn.reaction is not None
                or turn.plan is not None or not any(tool["function"]["name"] == "list_files" for tool in tool_list or [])):
            return False
        found = _REPO_INSPECTION.fullmatch(turn.message.strip())
        if found is None:
            return False
        subject = found["subject"]
        if "/" in subject or "```" in subject or _REPO_OTHER_ACTION.search(subject) or _REPO_LIST_REFUSAL.search(subject):
            return False
        settings = self._settings()
        if (settings.get("tool_profile") not in (None, "auto") or not settings.get("agent_enabled", True)
                or tools.permission_mode(settings, "list_files") != "auto"
                or safemode.gate(self.db, turn.conversation_id, "list_files").refusal):
            return False
        if self._drain_steering(turn):
            turn.prompt_changed = True
            return False
        workspace = self._workspace(turn.conversation_id)
        root = workspace.root
        if str(root) != turn.safety.get("workspace"):
            return False
        try:
            relative = Path(found["path"])
            folder = workspace.resolve(found["path"], must_exist=True)
            if folder != root / relative or not folder.is_dir():
                return False
        except (SandboxError, OSError, RuntimeError):
            return False
        with turn.steering_lock:
            received = turn.steering_received
        if received:
            if self._drain_steering(turn):
                turn.prompt_changed = True
            return False
        self._raise_if_aborted(turn)
        result = self._call_first(turn, "list_files", {"path": relative.as_posix()}, automatic_workspace=root)
        if self._drain_steering(turn):
            turn.prompt_changed = True
        if result.ok:
            turn.inference["repo_listed_first"] = True
            turn.repo_scope = folder
        return True

    def _repo_dependency(
        self, turn: Turn, prepared: PreparedContext, tool_list: list[dict[str, Any]] | None,
    ) -> tuple[Path, str, bool] | None:
        """Find one common absolute import through current, fully visible source reads."""
        scope = turn.repo_scope
        request = _CODE_FENCES.sub("", turn.message)
        if (scope is None or len(turn.repo_source_reads) < 2 or turn.repo_dependency_tried or turn.steering_received
                or not _REPO_SHARED_SOURCE.search(request) or _REPO_READ_REFUSAL.search(request)
                or not any(tool["function"]["name"] == "read_file" for tool in tool_list or [])):
            return None
        settings = self._settings()
        permission = tools.permission_mode(settings, "read_file")
        if (settings.get("tool_profile") not in (None, "auto") or not settings.get("agent_enabled", True)
                or permission == "deny" or safemode.gate(self.db, turn.conversation_id, "read_file").refusal):
            return None
        workspace = self._workspace(turn.conversation_id)
        root = workspace.root
        if str(root) != turn.safety.get("workspace") or not scope.is_relative_to(root):
            return None
        visible = {row["tool_call_id"]: row.get("content") for row in prepared.messages
                   if row["role"] == "tool" and row.get("tool_call_id")}
        imports: dict[str, int] = {}
        for path, (stamp, call_id) in list(turn.repo_source_reads.items())[-8:]:
            source = visible.get(call_id)
            if (path.suffix != ".py" or not isinstance(source, str) or len(source) > 8000 or "\n… [" in source
                    or _file_stamps(workspace, [path.relative_to(root).as_posix()]) != (stamp,)):
                continue
            try:
                tree = ast.parse(source)
            except (SyntaxError, ValueError, RecursionError):
                continue
            required = {node.module for node in tree.body if isinstance(node, ast.ImportFrom)
                        and not node.level and node.module and _DOTTED_PYTHON_MODULE.fullmatch(node.module)}
            for module in required:
                imports[module] = imports.get(module, 0) + 1
        common = [module for module, count in imports.items() if count >= 2]
        if not 1 <= len(common) <= 8:
            return None
        matches = []
        try:
            for module in common:
                base = scope.joinpath(*module.split("."))
                for path in (base.with_suffix(".py"), base / "__init__.py"):
                    if workspace.resolve(path) != path:
                        return None
                    if path.is_file():
                        matches.append(path)
        except (SandboxError, OSError, RuntimeError):
            return None
        if len(matches) != 1 or matches[0] in turn.repo_source_reads:
            return None
        path = matches[0].relative_to(root).as_posix()
        # Preflight on copied counters so only the ordinary tool path owns the action record.
        state = {**turn.safety, "counters": dict(turn.safety.get("counters", {}))}
        decision = safety.decide(settings, "read_file", {"path": path}, workspace=workspace,
                                 turn_state=state, risk=tools.TOOL_SPECS["read_file"].risk)
        if decision.mode == "deny" or turn.steering_received:
            return None
        return root, path, permission == "auto" and decision.mode == "auto"

    def _act_instead(self, turn: Turn, result: ChatResult, *, written_note: bool = False) -> None:
        """The user asked for something code can do exactly as asked (keep a dictated note,
        search the web) and the model replied without having done it, whatever else it
        called: Kiwibro adds the call itself, once per turn. A small model that only talks still gets the work done, and
        the answer comes from results instead of from what it happens to recall."""
        if result.tool_calls or turn.acted_instead or turn.abort.is_set():
            return
        if turn.facts is None or turn.facts.small_talk:
            return
        try:
            call = (self._written_note_call(turn, result) if written_note else
                    self._note_call(turn) or self._search_call(turn))
        except Exception:  # a convenience; never break a turn
            log.warning("turn %s: could not act for the model", turn.conversation_id, exc_info=True)
            return
        if call is None:
            return
        name, args, keep_reply, nudge = call
        if not name:  # nothing code can do, and the reply would only pretend: say what is true
            result.content = turn.partial_text = nudge
            turn.emit("rewrite", {"text": nudge, "reasoning": ""})
            return
        turn.acted_instead = name
        log.info("turn %s: the model made no call; Kiwibro calls %s %s", turn.conversation_id, name,
                 json.dumps(args, ensure_ascii=False)[:160])
        result.tool_calls = [{
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        }]
        result.finish_reason = "tool_calls"
        if not keep_reply:  # written without the work it promised or needed
            result.content = ""
            turn.partial_text = ""
            turn.emit("rewrite", {"text": "", "reasoning": ""})
        turn.inference["acted_instead"] = name
        turn.pending_review = nudge

    def _note_call(self, turn: Turn) -> tuple[str, dict[str, Any], bool, str] | None:
        """A `note` call for a note the user dictated, or for "save that as a note"."""
        if "note" not in turn.facts.tools or "note" in turn.tools_ok:
            return None
        added = notes_module.append_request(turn.message)
        if added:  # "add cheese to that note": the note meant is the named one, or the last one used
            reference, body = added
            title = reference or self._last_note_reference(turn)
            if not title:
                return None
            return "note", {"action": "append", "title": title, "content": body}, False, prompts.APPENDED_FOR_YOU
        found = notes_module.dictation(turn.message)
        if found is None:
            return None
        title, body = found
        if not body:  # it points at what was just said
            earlier = [m for m in self.db.recent_messages(turn.conversation_id, limit=8)
                       if m.get("id") != turn.user_message_id and m.get("role") == "assistant"
                       and str(m.get("content") or "").strip() and not (m.get("meta") or {}).get("plan_open")]
            if not earlier:
                return "", {}, True, prompts.NOTHING_TO_NOTE
            body = str(earlier[-1]["content"]).strip()
        return "note", {"action": "save", "content": body, **({"title": title} if title else {})}, False, prompts.NOTED_FOR_YOU

    def _last_note_reference(self, turn: Turn) -> str:
        """Identify the last successful note operation, using its stored ID when available."""
        succeeded: set[str] = set()
        for message in reversed(self.db.recent_messages(turn.conversation_id, limit=30)):
            if message.get("role") == "tool":
                meta = message.get("meta") or {}
                if meta.get("note_id"):
                    return str(meta["note_id"])
                if meta.get("ok") and message.get("tool_call_id"):
                    succeeded.add(message["tool_call_id"])
            for call in message.get("tool_calls") or []:
                function = (call or {}).get("function") or {}
                if function.get("name") == "note" and call.get("id") in succeeded:
                    try:
                        title = str(json.loads(function.get("arguments") or "{}").get("title") or "").strip()
                    except (TypeError, ValueError):
                        title = ""
                    if title:
                        return title
        return ""

    def _written_note_call(self, turn: Turn, result: ChatResult) -> tuple[str, dict[str, Any], bool, str] | None:
        """A `note` call saving the reply itself, when the user asked for a note to be written and
        the model wrote it without saving it."""
        if "note" not in turn.facts.tools or "note" in turn.tools_ok:
            return None
        topic = notes_module.written_request(turn.message)
        body = result.content.strip()
        if topic is None or len(body) < WRITTEN_NOTE_MIN_CHARS:
            return None
        args = {"action": "save", "content": body, **({"title": topic[:1].upper() + topic[1:]} if topic else {})}
        return "note", args, True, prompts.NOTED_FOR_YOU

    def _search_call(self, turn: Turn) -> tuple[str, dict[str, Any], bool, str] | None:
        """A `web_search` call for the search the message asks for."""
        if "web_search" not in turn.facts.tools or plan.WEB_TOOLS.intersection(turn.tools_ok):
            return None
        query, borrowed = plan.search_request(turn.message)
        if not query or (not plan.told_to_search(turn.message) and self._about_the_machine(turn)):
            return None
        more = turn.plan is not None and any(step.kind != "web" for step in turn.plan.remaining())
        nudge = prompts.SEARCHED_FOR_YOU.format(
            then=prompts.SEARCHED_THEN_GO_ON if more else prompts.SEARCHED_THEN_ANSWER)
        # A reply to the very question the search is for was written without looking.
        return "web_search", {"query": query}, not borrowed and turn.plan is not None, nudge

    def _plan_for(self, turn: Turn, settings: dict[str, Any]) -> plan.TurnPlan | None:
        """The request's step plan (None for chat, plain questions or when tools are off)."""
        if not settings.get("agent_enabled", True):
            return None
        try:
            root = self._workspace(turn.conversation_id).root
            if self._editing_visual(turn):
                brief = turn.visual_brief
                assert brief is not None
                built = (plan.artifact_revision(turn.message, root, brief.path) if brief.path
                         else plan.build(brief.request, root))
            else:
                built = plan.build(turn.message, root)
        except Exception:  # the plan is guidance; it must never break a turn
            log.warning("plan failed", exc_info=True)
            return None
        if built is not None:
            log.info("turn %s plan: %s", turn.conversation_id, [(s.kind, s.short) for s in built.steps])
        return built

    def _messages_before(self, turn: Turn, *, limit: int) -> list[dict[str, Any]]:
        return [msg for msg in self.db.recent_messages(turn.conversation_id, limit=limit)
                if msg.get("id") != turn.user_message_id]

    @staticmethod
    def _editing_visual(turn: Turn) -> bool:
        return turn.visual_brief is not None and plan.artifact_edit_request(turn.message)

    def _visual_brief(self, turn: Turn) -> pageloop.Brief | None:
        """Retain the original request across adjacent revisions and presentation requests."""
        if not (plan.artifact_edit_request(turn.message) or pageloop.visual_feedback(turn.message)):
            return None
        messages = self._messages_before(turn, limit=64)
        workspace = self._workspace(turn.conversation_id)
        end = len(messages)
        path = None
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if message.get("role") != "user":
                continue
            request = str(message.get("content") or "")
            origin = plan.html_artifact_request(request)
            if not (origin or plan.artifact_edit_request(request) or pageloop.visual_feedback(request)
                    or preview.show_request(request) is not None):
                break
            if path is None:
                path = preview.previous_artifact(workspace, messages[index:end], suffixes=pagecheck.HTML_SUFFIXES)
            if origin:
                return pageloop.Brief(request, path or "", bool((message.get("meta") or {}).get("goal")))
            end = index
        return None

    def _close_plan(self, turn: Turn, model: str) -> None:
        """An honest closing line when the model stopped with steps still open."""
        if turn.plan is None:
            return
        turn.plan.settle(turn.reply_text)
        turn.emit("plan", {"steps": turn.plan.statuses()})
        left = turn.plan.summary_line(turn.reply_text)
        if not left:
            return
        log.info("turn %s ended with open steps: %s", turn.conversation_id, left)
        note_message = self.db.add_message(turn.conversation_id, "assistant", left, model=model, meta={"plan_open": True})
        turn.last_message_id = note_message["id"]
        turn.emit("delta", {"text": "\n\n" + left})

    @staticmethod
    def _facts_now(turn: Turn) -> steer.Facts:
        """The turn's facts as they stand now: how many tools ran, and no sum that the turn itself put into a
        file or a command. "A file with the line x = 41 + 1" dictates text; it does not ask for 42, and a
        reply held to 42 was made to report output the program never printed."""
        def dictated(asked: str) -> bool:
            whole = re.compile(rf"(?<![\w.]){re.escape(''.join(asked.split()))}(?!\w|\.\d)")
            return any(whole.search(text) for text in turn.authored)

        worked = tuple((asked, result) for asked, result in turn.facts.worked if not dictated(asked))
        return replace(turn.facts, tools_ran=len(turn.tools_ok), worked=worked)

    @staticmethod
    def _worked(turn: Turn) -> tuple[tuple[str, str], ...]:
        """The sums and letter counts in the message, done exactly in code: a small model gets them
        wrong with confidence."""
        try:
            return tuple(compute.worked(turn.message)) + tuple(textfacts.worked(turn.message))
        except Exception:  # a convenience; never break a turn
            log.warning("turn %s: could not work out the sums", turn.conversation_id, exc_info=True)
            return ()

    def _retract_repeats(self, turn: Turn, final: str) -> None:
        """A small model often answers, calls one more tool, and answers again. What it wrote
        beside its tool calls is taken back when the final reply says it again: the user reads
        the answer once, and the chat's context carries it once."""
        kept: list[tuple[str, str]] = []
        for message_id, text in turn.interim:
            if not _says_again(text, final):
                kept.append((message_id, text))
                continue
            try:
                self.db.update_message(message_id, content="")
            except Exception:  # tidying up; never break a turn
                log.warning("turn %s: could not retract a repeated text", turn.conversation_id, exc_info=True)
                continue
            turn.emit("retract", {"text": text})
        turn.interim = kept

    @staticmethod
    def _unanswered_nudge(turn: Turn) -> str:
        """One push for a question the reply skipped ("who is my wife and what am I allergic to?"
        answered with the wife alone). Asked once: the questions are cleared."""
        asked, turn.questions = turn.questions, []
        if not asked or turn.abort.is_set():
            return ""
        missing = plan.unanswered(asked, turn.reply_text)
        if not missing:
            return ""
        log.info("turn %s: reply skipped %s", turn.conversation_id, missing)
        return prompts.UNANSWERED.format(questions="; ".join(f"“{question.strip(' ?')}?”" for question in missing))

    def _review_nudge(self, turn: Turn, settings: dict[str, Any]) -> str:
        """One end-of-turn self-check against the directive ledger, after real work.

        Small models often stop one step short; a single checklist round catches
        missed instructions cheaply (the prefix is KV-cached). Supervised turns
        skip it: a human is already reviewing every step."""
        if turn.reviewed or settings.get("autonomy", config.DEFAULT_AUTONOMY) == "supervised":
            return ""
        if turn.safety.get("counters", {}).get("actions", 0) < directives.REVIEW_MIN_ACTIONS:
            return ""
        turn.reviewed = True
        try:
            return directives.review_prompt(self.db, turn.conversation_id)
        except Exception:  # the ledger must never break a turn
            log.warning("review prompt failed", exc_info=True)
            return ""

    def _helper_leads(self, turn: Turn, why: str, *, chosen: bool = False) -> bool:
        """The model the user selected writes everything left of this turn, tool calls included, as it did
        before Kiwi Mind existed: because Kiwi Mind is stuck (the next turn starts on Kiwi Mind again), or, with
        ``chosen``, because the user set the helper to lead every turn. False when no helper is chosen, or it
        already leads or could not start."""
        if turn.model != KIWIMIND or turn.lead_lost or turn.direct_image:
            return False
        helper = self.llm.helper()
        if helper is None:
            return False
        turn.lead, turn.lead_name = str(helper["id"]), str(helper.get("name") or helper["id"])
        turn.lead_chosen = chosen
        turn.model = turn.lead
        turn.inference["helper_led"] = why
        log.info("turn %s: %s leads (%s)", turn.conversation_id, turn.lead_name, why)
        return True

    def _repair_failed(self, turn: Turn) -> None:
        """A corrected attempt at a reply came out wrong again. The second one in a turn hands it to the helper."""
        turn.repairs_failed += 1
        if turn.repairs_failed >= HELPER_AFTER_FAILED_REPAIRS:
            self._helper_leads(turn, "Kiwi Mind's replies failed their repair twice")

    def _state_for(self, turn: Turn) -> tuple[str, str, list[dict[str, Any]] | None, bool, PreparedContext]:
        """What the model that writes the turn now (turn.model) is given: its message 0 and tools, the protocol
        it speaks, and the chat cut to its window. For a model that took over or gave back mid-turn, and
        after replies were set aside."""
        settings, model = self._settings(), str(turn.model)
        info = self.llm.model_info(model)
        system_prompt = self._system_prompt(
            {**settings, "simple_mode": turn.simple_mode, "workspace": self._folder(turn.conversation_id)}, model=model, model_info=info
        )
        tool_list = self._tool_list(model, settings, info, turn=turn)
        text_mode = (not turn.simple_mode and bool(settings.get("agent_enabled", True))
                     and not (info or {}).get("tools", False))
        turn.system_prompt = system_prompt
        turn.reserve = self._tool_tokens(model, tool_list, info)
        if turn.direct_image:
            turn.reserve += DIRECT_IMAGE_TOKENS
        turn.prompt_changed = False
        prepared = self.context.prepare(
            turn.conversation_id, model, system_prompt, turn_context=turn.turn_context, reserve_tokens=turn.reserve,
            anchor_user_id=turn.user_message_id if turn.direct_image else None,
            allow_tools=bool(tool_list or text_mode),
        )
        turn.page_limit = library.page_limit(prepared.budget)
        self._emit_context(turn, prepared)
        return model, system_prompt, tool_list, text_mode, prepared

    def _stream_with_recovery(
        self,
        turn: Turn,
        model: str,
        prepared: PreparedContext,
        tool_list: list[dict[str, Any]] | None,
        round_index: int = 0,
        *,
        text_mode: bool = False,
        nudge: str | None = None,
        cool: bool = False,
        open_call: bool = False,
        answer_only: bool = False,
    ) -> ChatResult:
        settings = self._settings()
        if model != turn.model or turn.prompt_changed:  # who writes the turn changed since the caller read its state
            model, _prompt, tools_now, text_mode, prepared = self._state_for(turn)
            tool_list = tools_now if tool_list is not None and not answer_only else None
        if turn.lead and model == turn.lead and not turn.lead_said:
            turn.lead_said = True
            if not turn.lead_chosen:
                turn.emit("status", {"phase": "thinking", "label": f"{turn.lead_name} is taking over."})
            turn.emit("brain", {"brain": "helper", "name": turn.lead_name, "lead": True})
        temperature = float(settings.get("temperature", config.DEFAULT_TEMPERATURE))
        if cool:  # a corrected attempt: less chance, same prompt prefix
            temperature = min(temperature, steer.RETRY_TEMPERATURE)
        max_tokens = self._max_tokens(turn, prepared, settings)
        profile = inference.model_profile(model, prepared.model_info)
        native_mind = _native_mind(model, prepared.model_info)
        if answer_only:
            text_mode = open_call = False
            if not native_mind:
                tool_list = None
        budgets = inference.uses_budgets(profile, native_mind or self.llm.direct_on())
        must_act = not answer_only and (round_index > 0 or (turn.plan is not None and bool(turn.plan.remaining())))

        def request_fields(thinking: bool) -> dict[str, Any]:
            cap = inference.SIMPLE_THINK_BUDGET_TOKENS if turn.simple_mode else None
            fields = (inference.budget_payload(profile, think=thinking, must_act=must_act, max_budget=cap) if budgets
                      else inference.reasoning_payload(profile, think=thinking))
            if budgets and thinking and not turn.simple_mode and turn.sense_trace and float(turn.sense_trace.get("complexity") or 0.0) >= 0.65:
                boosted = min(inference.OPEN_THINK_BUDGET_TOKENS * 2, max(fields["thinking_budget_tokens"], int(turn.sense_trace.get("budget") or 0)))
                fields["thinking_budget_tokens"] = boosted
                fields["reasoning_budget"] = boosted
            explicit_off = settings.get("reasoning") == "off"
            if not thinking and (explicit_off or native_mind or profile.reasoning_toggle or not profile.reasoning):
                # Enforce Off in the chat template too (Basil-1B, Qwen3, Gemma4, unannotated GGUFs, attached servers).
                fields = {**fields, **inference.NO_THINKING, "chat_template_kwargs": {"enable_thinking": False}}
                fields["thinking_budget_tokens"] = 0
                fields["reasoning_budget"] = 0
            return fields

        def rendered(fields: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in fields.items() if k not in inference.BUDGET_KEYS}

        # The native server has one slot, and its template renders the tool block and the thinking switch at the
        # top of the prompt: a request that changes either has the whole prompt read again (measured on the
        # laptop: 96 s and 112 s before the first word). ``held`` is that top as the slot holds it now.
        held = inference.PREFIX_TRACKER.held(model, self.llm.mind_server()) if native_mind else None
        catalog = None  # the whole tool block, for a request of this turn that offers no tools
        if not turn.simple_mode and held is not None and not tool_list and not text_mode and turn.direct_image is None:
            catalog = self._tool_list(model, settings, prepared.model_info)
        if turn.thinking is None:  # decided once per turn: with the server a flip re-prefills everything
            previous, flip_reads = self._thinking.get(turn.conversation_id), 0 if budgets else prepared.used
            limit = inference.SWITCH_PREFILL_TOKENS
            sends = tool_list or catalog  # the tool block this request carries when the slot holds it
            if held is not None and held.thinking is not None and held.salt == inference.top_salt(
                sends, rendered(request_fields(held.thinking))
            ):
                # The slot holds this request's top with its switch as it is. The switch changes only where
                # reading the prompt again is cheap; "on" and "off" in Settings stay absolute.
                previous = held.thinking
                flip_reads = prepared.used + self._tool_tokens(model, sends, prepared.model_info)
                limit = inference.SPEEDS.switch_limit(model)
                if previous and tool_list:
                    # Thinking nobody asked for costs every round of a working turn; one reading ends it.
                    flip_reads = 0
            turn.thinking = inference.turn_reasoning(
                settings.get("reasoning"), turn.message, previous=previous, prompt_tokens=flip_reads, limit=limit,
            )
            self._thinking[turn.conversation_id] = turn.thinking
        if turn.simple_mode and settings.get("reasoning") in (None, "auto") and plan.is_small_talk(turn.message):
            turn.thinking = False
        think = turn.thinking
        extra = request_fields(think)
        prompt_extra = rendered(extra)  # what renders
        # Small talk and a plain answer offer no tools. Dropping the block would change the top of the prompt, and
        # the next working turn would read it all again. Where the slot holds the block it stays, switched off.
        muted: list[dict[str, Any]] | None = None
        if catalog and held is not None and held.salt == inference.top_salt(catalog, prompt_extra):
            window = int((prepared.model_info or {}).get("context") or 0)
            if prepared.used + self._tool_tokens(model, catalog, prepared.model_info) + max_tokens <= window:
                muted = catalog
        attempts = 0
        collapsed = False  # the reply collapsed once; this request recovers it
        kept = ""  # the good start of a reply that began repeating itself (continued, not redone)
        overthought = False  # thought past the budget without acting; retried with thinking off
        correction = ""  # Kiwi Sense cut the reply off; the next attempt is told why (transient)
        if self._trait(model, steer.LOOP) >= steer.LOOP_HABIT:  # this model keeps circling: sample against it
            extra = {**extra, **inference.ANTI_REPEAT}
        while True:
            self._raise_if_aborted(turn)
            messages = toolcall.to_text_protocol(prepared.messages) if text_mode else prepared.messages
            if nudge:  # transient: steers this one request, never stored
                messages = [*messages, {"role": "user", "content": nudge}]
            request_extra = extra
            if collapsed:  # continue the good start without repeating it (also transient)
                recovery = ([{"role": "assistant", "content": kept}, {"role": "user", "content": prompts.DEGENERATE_CONTINUE}]
                            if kept else [{"role": "user", "content": prompts.DEGENERATE_NUDGE}])
                messages = [*messages, *recovery]
                request_extra = {**extra, **inference.ANTI_REPEAT}
            if correction:
                messages = [*messages, {"role": "user", "content": correction}]
            if overthought:  # act without thinking this once (also transient)
                if not answer_only and not turn.simple_mode:
                    messages = [*messages, {"role": "user", "content": prompts.ACT_NOW.format(step=self._next_step(turn))}]
                request_extra = {k: v for k, v in request_extra.items() if k != "reasoning_budget_message"}
                request_extra = {
                    **request_extra,
                    **inference.reasoning_payload(profile, think=False),
                    **inference.NO_THINKING,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "thinking_budget_tokens": 0,
                    "reasoning_budget": 0,
                }
            off_think_limit = min(2000, inference.THINK_BUDGET_CHARS)  # catches a runtime that ignores thinking=off without cutting short normal answers
            no_thinking = overthought or not think or request_extra.get("reasoning_effort") == "none"
            if no_thinking:
                limit = off_think_limit
            elif budgets:  # llama.cpp ends the thought at its budget; this only catches a runtime that doesn't
                tok_cap = int(request_extra.get("thinking_budget_tokens") or 0)
                limit = off_think_limit if tok_cap <= 0 else 6 * max(250, tok_cap)
            elif turn.simple_mode:
                limit = inference.SIMPLE_THINK_BUDGET_TOKENS * 4
            elif must_act:
                limit = inference.THINK_BUDGET_CHARS
            else:
                limit = inference.OPEN_THINK_BUDGET_TOKENS * 5
            turn.think_chars, turn.think_budget = 0, limit
            request_extra = {**request_extra, **self._adapter_extra(turn, model, prepared)}
            request_tools = tool_list or muted
            silent = bool(request_tools) and (answer_only or not tool_list)
            if silent:
                # Native llama.cpp keeps these schemas in the template and switches off tool parsing.
                request_extra["tool_choice"] = "none"
            if turn.direct_image is not None:
                messages = self._image_request(turn, model, prepared, messages)
                self._raise_if_aborted(turn)
                max_tokens = self._max_tokens(turn, prepared, settings)
                reuse = {}  # only native server timings know the real image token count and reuse
            else:
                # Prepared context appends stable message objects; only its changes need to be counted again.
                reuse = inference.PREFIX_TRACKER.observe(
                    model, messages, request_tools, prompt_extra, memo=None if text_mode else turn.prefix_memo,
                )
            turn.timer = inference.RoundTimer()
            no_calls = answer_only or silent  # nothing the reply writes is taken as a call
            turn.stream_filter = None if turn.simple_mode else toolcall.StreamFilter(additional_openers=_GEMMA_TOOL_MARKERS if no_calls else ())
            turn.stream_tail, turn.loop_checked, turn.sense_checked = "", 0, 0
            turn.native_tool_charge = (
                self._tool_tokens(model, request_tools, prepared.model_info)
                if native_mind else 0
            )
            if native_mind:
                inference.PREFIX_TRACKER.release(model)  # in flight: what the slot holds is not known
            try:
                # Kiwi Mind: this chat's cache slot and status line. A leading helper was announced above, once.
                bind_turn(turn.conversation_id, None if model == turn.lead else turn.emit)
                parameters = inspect.signature(self.llm.stream_chat).parameters
                first_token = ({"on_first_token": turn.timer.mark_first}
                               if "on_first_token" in parameters or any(
                                   p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()
                               ) else {})
                result = self.llm.stream_chat(
                    model=model,
                    messages=messages,
                    tools=request_tools,
                    temperature=min(temperature, steer.RETRY_TEMPERATURE) if correction else temperature,
                    max_tokens=max_tokens,
                    on_delta=self._delta_callback(turn),
                    on_reasoning=self._reasoning_callback(turn),
                    on_rewrite=self._rewrite_callback(turn, answer_only=no_calls),
                    abort=turn.abort,
                    extra=request_extra or None,
                    open_call=open_call,
                    **first_token,
                )
                turn.timer.finish()
                if native_mind and turn.direct_image is None:
                    switch = {k: request_extra[k] for k in ("chat_template_kwargs", "reasoning_effort") if k in request_extra}
                    inference.PREFIX_TRACKER.hold(model, request_tools, {**prompt_extra, **switch}, self.llm.mind_server())
                self._note_round(turn, round_index, think=think, reuse=reuse, result=result)
                if not turn.simple_mode:
                    self._rescue_tool_calls(turn, result, settings, answer_only=no_calls)
                if kept:  # the stored reply is what the user saw: the good start, then the rest
                    result.content = f"{kept}\n\n{result.content.lstrip()}" if result.content.strip() else kept
                return result
            except inference.Overthinking:
                turn.timer.finish()
                log.info("turn %s round %s: thought %s chars without acting; acting with thinking off",
                         turn.conversation_id, round_index, turn.think_chars)
                if overthought or (not think and (answer_only or turn.simple_mode)):  # thinking could not be switched off: stop cleanly
                    return ChatResult(content=turn.partial_text, finish_reason="overthinking")
                overthought = True
                turn.partial_reasoning = ""
                turn.partial_text = ""
                turn.emit("rewrite", {"text": "", "reasoning": ""})
                turn.emit("status", {"phase": "thinking", "label": "Acting on it"})
            except steer.Redirect as redirect:
                # Cut off after the sentence that went wrong; the next attempt reuses the cached prefix.
                turn.timer.finish()
                trial = self._try_without_adapters(turn, model, prepared)
                self._note_steer(turn, redirect.verdict, model, trait=not trial)
                if not trial:  # the same request without its adapter comes first, uncorrected
                    self._judge_adapters(turn, spoiled=False)
                    correction = prompts.STEER_NOTE.format(note=redirect.verdict.note)
                    # Told that it has the tool, a small model often says again that it cannot.
                    open_call = open_call or (not answer_only and redirect.verdict.call and model == KIWIMIND
                                              and tool_list is not None and not text_mode)
                turn.partial_text = ""
                turn.emit("rewrite", {"text": "", "reasoning": ""})
                turn.emit("status", {"phase": "thinking", "label": "Correcting course"})
            except inference.DegenerateOutput as collapse:
                # Cut off (closing the stream stops the server generating). A reply that began
                # well and then repeated itself keeps its start and is continued with
                # anti-repetition sampling; a circling one is cleared and redone. Both reuse
                # the cached prefix. A second collapse ends the round with what is good, and so
                # does a reply that was being said again: what it said first is the answer, and
                # a model that copies figures is not one to sample against repetition.
                turn.timer.finish()
                clean = "" if collapse.circling else inference.trim_degenerate(turn.partial_text)
                done = collapse.said and bool(clean)
                if not done:
                    self._note_trait(model, steer.LOOP)
                log.info("turn %s round %s: output %s; cut off", turn.conversation_id, round_index,
                         "circled" if collapse.circling else "said itself again" if done else "repeated itself")
                if collapsed or done:
                    turn.partial_text = clean
                    turn.emit("rewrite", {"text": clean, "reasoning": ""})
                    if not clean:
                        turn.partial_text = prompts.DEGENERATE_GAVE_UP
                        turn.emit("delta", {"text": prompts.DEGENERATE_GAVE_UP})
                    return ChatResult(content=turn.partial_text, finish_reason="degenerate")
                collapsed, kept = True, clean
                turn.partial_text = f"{clean}\n\n" if clean else ""
                turn.emit("rewrite", {"text": turn.partial_text, "reasoning": ""})
                turn.emit("status", {"phase": "thinking", "label": "It started repeating itself. Trying again"})
            except ContextLimitError:
                if muted and not tool_list:  # the kept tool block did not fit after all: ask without it
                    muted = None
                    continue
                if answer_only and tool_list:
                    tool_list = None
                    if turn.partial_text or turn.partial_reasoning:
                        turn.partial_text = turn.partial_reasoning = ""
                        turn.emit("rewrite", {"text": "", "reasoning": ""})
                    continue
                attempts += 1
                anchor = prepared.anchor_user_id
                if attempts == 1 and self.context.recover_aggressive(turn.conversation_id, model, anchor_user_id=anchor):
                    log.info("context limit hit; summarised half the history and retrying")
                elif attempts <= 2 and self.context.hard_recover(turn.conversation_id, anchor_user_id=anchor):
                    log.info("context limit hit again; hard-trimmed history and retrying")
                else:
                    raise
                if turn.abort.is_set():
                    raise TurnAborted()
                prepared = self.context.prepare(
                    turn.conversation_id, model, turn.system_prompt, turn_context=turn.turn_context,
                    reserve_tokens=turn.reserve, anchor_user_id=anchor, allow_tools=bool(tool_list or text_mode),
                )
                self._emit_context(turn, prepared)
                turn.partial_text = ""
                turn.partial_reasoning = ""
            except LLMError as exc:
                if answer_only and exc.kind == "tools":
                    if turn.partial_text or turn.partial_reasoning:
                        turn.partial_text = turn.partial_reasoning = ""
                        turn.emit("rewrite", {"text": "", "reasoning": ""})
                    if tool_list:
                        tool_list = None
                        continue
                    return ChatResult()
                if turn.lead is None or model != turn.lead or turn.partial_text or turn.partial_reasoning:
                    raise
                if not self.llm.mind().usable():
                    raise
                # The helper could not start, or failed before showing anything: Kiwi Mind finishes the turn.
                log.info("turn %s: %s could not answer (%s); Kiwi Mind answers", turn.conversation_id, turn.lead_name, exc.message)
                turn.emit("status", {"phase": "thinking", "label": f"{turn.lead_name} could not answer. Kiwi Mind is answering."})
                turn.lead, turn.model, turn.lead_lost = None, KIWIMIND, True
                return self._stream_with_recovery(
                    turn, model, prepared, tool_list, round_index, text_mode=text_mode, nudge=nudge, cool=cool,
                    answer_only=answer_only,
                )

    @staticmethod
    def _max_tokens(turn: Turn, prepared: PreparedContext, settings: dict[str, Any]) -> int:
        """The reply cap for one request. While a document still has to be written, the
        cap is raised (within the window's free room) so thinking plus the file's text fit
        in one tool call; a call cut off mid-content cannot run and costs a whole round."""
        cap = int(settings.get("max_output_tokens", config.DEFAULT_MAX_OUTPUT_TOKENS))
        room = prepared.context_length - prepared.used - turn.reserve - 256
        if turn.plan is not None and any(step.kind == "write" for step in turn.plan.remaining()):
            cap = max(cap, min(WRITE_ROUND_MAX_TOKENS, room))
        if turn.truncated_writes:
            cap = min(cap, WRITE_RETRY_MAX_TOKENS)
        if turn.truncated_writes or turn.direct_image:
            return max(1, min(cap, room))
        return cap

    @staticmethod
    def _note_round(
        turn: Turn, round_index: int, *, think: bool, reuse: dict[str, int], result: ChatResult
    ) -> None:
        """Fold one round's inference telemetry into the turn's ``done.inference``."""
        timing = turn.timer.stats((result.usage or {}).get("completion_tokens")) if turn.timer else {}
        counted = result.timings or {}
        if "ttft_ms" not in timing and counted.get("prompt_ms", 0) > 0:
            timing["ttft_ms"] = round(counted["prompt_ms"])
        reuse = inference.server_reuse(counted) or reuse  # the direct engine counts exactly
        if counted.get("predicted_per_second") and counted.get("predicted_n", 0) >= 8:
            timing["tokens_per_s"] = round(counted["predicted_per_second"], 1)
        if round_index == 0:
            turn.inference.update(reuse, thinking=think)
            if "ttft_ms" in timing:
                turn.inference["ttft_ms"] = timing["ttft_ms"]
        if "tokens_per_s" in timing:
            turn.inference["tokens_per_s"] = timing["tokens_per_s"]
        if turn.model:  # measured speeds size background-call timeouts (memory extraction)
            exact = "prompt_ms" in counted
            inference.SPEEDS.note(
                turn.model,
                new_tokens=int(reuse.get("prompt_tokens_est", 0)) - int(reuse.get("reused_tokens_est", 0)),
                ttft_ms=round(counted["prompt_ms"]) if exact else timing.get("ttft_ms"),
                tokens_per_s=timing.get("tokens_per_s"),
            )
        log.info(
            "turn %s round %s: think=%s reuse=%s%% ttft=%sms %s tok/s",
            turn.conversation_id, round_index, think, reuse.get("reuse_percent"),
            timing.get("ttft_ms"), timing.get("tokens_per_s"),
        )

    @staticmethod
    def _rescue_tool_calls(
        turn: Turn, result: ChatResult, settings: dict[str, Any], *, answer_only: bool = False,
    ) -> None:
        """Recover tool calls the model wrote as text; release stream text held back for nothing."""
        held_back, turn.stream_filter = turn.stream_filter, None
        if not result.tool_calls and settings.get("agent_enabled", True):
            calls, cleaned = toolcall.extract_calls(result.content, tools.TOOL_SPECS)
            if calls:
                result.text_calls = True
                log.info("turn %s: recovered %s tool call(s) written as text", turn.conversation_id, len(calls))
                result.tool_calls, result.content = calls, cleaned
        if answer_only:
            # A parser without tool grammar can still put literal tool markup in its text.
            held_call = held_back and held_back.held and not (
                held_back.closer and held_back.held.startswith(held_back.closer)
            )
            if result.tool_calls or held_call or any(marker in result.content for marker in _GEMMA_TOOL_MARKERS):
                raise LLMError("tools", "The model returned a tool call for a plain answer.")
        written = result.content
        result.content = toolcall.unwrap(written)  # "<output>400</output>" is the answer 400
        if held_back is not None:
            release = held_back.flush() + ("" if result.tool_calls else held_back.held)
            if held_back.opener and result.content != written:
                release = release.replace(held_back.closer, "").rstrip()
            elif held_back.opener and not result.tool_calls:
                # It only began like a wrapper ("<output> is an HTML element…"): show the tag after all.
                turn.partial_text = held_back.opener + turn.partial_text
                turn.emit("rewrite", {"text": turn.partial_text, "reasoning": ""})
            if release:
                turn.partial_text += release
                turn.emit("delta", {"text": release})

    # --- event helpers -----------------------------------------------------

    def _delta_callback(self, turn: Turn) -> Callable[[str], None]:
        def on_delta(text: str) -> None:
            if turn.abort.is_set():
                raise TurnAborted()
            if turn.timer is not None:
                turn.timer.mark_first()
            self._guard_stream(turn, text)
            # Tool-call markup is held back so users never see raw call syntax.
            visible = turn.stream_filter.feed(text) if turn.stream_filter is not None else text
            if visible:
                turn.partial_text += visible
                turn.emit("delta", {"text": visible})
                if turn.steer_left > 0 and turn.facts is not None and any(mark in visible for mark in ".!?\n"):
                    self._read_opening(turn)

        return on_delta

    @staticmethod
    def _read_opening(turn: Turn) -> None:
        """Kiwi Sense reads each finished sentence of the reply's opening; a wrong one stops the stream."""
        if len(turn.partial_text) > steer.EARLY_CHARS:
            return
        try:
            facts = AgentManager._facts_now(turn)
            verdict, turn.sense_checked = steer.early(turn.partial_text, facts, turn.sense_checked)
        except Exception:  # reading must never break a reply
            log.warning("turn %s: sense check failed", turn.conversation_id, exc_info=True)
            turn.steer_left = 0
            return
        if verdict is not None:
            turn.steer_left -= 1
            raise steer.Redirect(verdict)

    @staticmethod
    def _rewrite_callback(turn: Turn, *, answer_only: bool = False) -> Callable[[str, str], None]:
        """The model wrote reasoning as plain text: show it as reasoning, keep the answer."""

        def on_rewrite(text: str, reasoning: str) -> None:
            if answer_only:
                turn.stream_filter = toolcall.StreamFilter(additional_openers=_GEMMA_TOOL_MARKERS)
                text = turn.stream_filter.feed(text)
            turn.partial_text = text
            turn.partial_reasoning += reasoning
            turn.emit("rewrite", {"text": text, "reasoning": reasoning})

        return on_rewrite

    @staticmethod
    def _guard_stream(turn: Turn, text: str) -> None:
        """Raise DegenerateOutput when the reply collapses into repetition or circles."""
        turn.stream_tail = (turn.stream_tail + text)[-3000:]
        turn.loop_checked += len(text)
        if inference.is_degenerate(turn.stream_tail):
            raise inference.DegenerateOutput(said=inference.said_again_at(turn.stream_tail) is not None)
        if turn.loop_checked >= 250:  # the phrase-recurrence check is costlier: run it in steps
            turn.loop_checked = 0
            lexical_loop = inference.is_looping(turn.stream_tail)
            semantic_loop = not lexical_loop and inference.is_looping(turn.stream_tail, semantic=True)
            if lexical_loop or semantic_loop:
                turn.semantic_stalled = turn.semantic_stalled or semantic_loop
                if turn.sense_trace:
                    turn.sense_trace["guard"] = "stalled"
                    turn.emit("sense", {"type": "sense", "trace": dict(turn.sense_trace)})
                raise inference.DegenerateOutput(circling=True)

    def _reasoning_callback(self, turn: Turn) -> Callable[[str], None]:
        def on_reasoning(text: str) -> None:
            if turn.abort.is_set():
                raise TurnAborted()
            if turn.timer is not None:
                turn.timer.mark_first()
            self._guard_stream(turn, text)  # thinking loops burn the budget too
            turn.think_chars += len(text)
            if turn.think_budget and turn.think_chars > turn.think_budget and not turn.partial_text.strip():
                raise inference.Overthinking()
            turn.partial_reasoning += text
            turn.emit("reasoning", {"text": text})

        return on_reasoning

    def _emit_context(self, turn: Turn, prepared: PreparedContext) -> None:
        if prepared.compacted or prepared.trimmed:
            turn.emit(
                "context",
                {
                    "used": prepared.used,
                    "budget": prepared.budget,
                    "percent": prepared.percent,
                    "compacted": True,
                },
            )

    def _emit_meta(
        self,
        turn: Turn,
        conversation: dict[str, Any],
        settings: dict[str, Any],
        *,
        model: str | None,
        prepared: PreparedContext | None = None,
    ) -> None:
        if prepared is not None:
            stats = prepared.stats
            title = conversation["title"]
        else:
            ctx = self.context.inventory(model)[0] if model else 32768
            budget = compute_budget(
                ctx, int(settings.get("max_output_tokens", config.DEFAULT_MAX_OUTPUT_TOKENS))
            )
            stats = {"used": 0, "budget": budget, "percent": 0}
            title = conversation["title"]
        turn.emit(
            "meta",
            {
                "conversation_id": turn.conversation_id,
                "user_message_id": turn.user_message_id,
                "model": model,
                "title": title,
                "context": stats,
            },
        )

    def _see_attachments(self, turn: Turn, model: str, user_message: dict[str, Any]) -> None:
        """Describe the user's attachments once, before the main model runs.

        Images and videos are looked at by the main model when it can see, else by
        the smallest installed vision model (loaded for this and unloaded after);
        audio and SVG get facts measured by code; documents keep just their path
        for the file and document tools. Stored in the message's meta, the result
        renders identically on every later turn.
        """
        workspace = self._workspace(turn.conversation_id)
        seen = []
        for item in turn.attachments:
            self._raise_if_aborted(turn)
            if item.get("kind") in ("image", "video", "audio", "svg") and "seen" not in item:
                turn.emit("status", {"phase": "seeing", "label": f"Looking at {item['name']}"})
                try:
                    item = {**item, "seen": delegate.see_attachment(
                        self.llm, workspace, item, question=turn.message, current_model=model
                    )}
                except (SandboxError, OSError) as exc:  # moved or unreadable since upload
                    log.warning("attachment %s unreadable: %s", item.get("path"), exc)
            seen.append(item)
        turn.attachments = seen
        meta = {**(user_message.get("meta") or {}), "attachments": seen}
        self.db.update_message(user_message["id"], meta=meta)

    def _prepare_direct_image(self, turn: Turn, model: str, info: dict[str, Any] | None) -> bool:
        if (os.environ.get(DIRECT_IMAGE_ENV) != "1" or not _direct_image_model(model, info)
                or len(turn.attachments) != 1):
            return False
        attachment = turn.attachments[0]
        if attachment.get("kind") != "image" or "seen" in attachment:
            return False
        self._raise_if_aborted(turn)
        workspace = self._workspace(turn.conversation_id)
        try:
            root = workspace.root
            path = attachment["path"]
            resolved = workspace.resolve(path, must_exist=True)
            if (str(root) != turn.safety.get("workspace") or resolved != root / path
                    or not resolved.is_relative_to(root / media.ATTACHMENTS_DIR)):
                return False
            url, _ = delegate.image_data_url(workspace, path, strict_raster=True)
        except (delegate.DelegateError, SandboxError, OSError, RuntimeError):
            return False  # the ordinary caption or media facts path handles ineligible inputs
        self._raise_if_aborted(turn)
        assert info is not None
        turn.direct_image = _DirectImage(url, info.get("version"), info.get("size_bytes"))
        turn.emit("status", {"phase": "seeing", "label": f"Looking at {attachment['name']}"})
        return True

    def _image_request(
        self, turn: Turn, model: str, prepared: PreparedContext, messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Attach the pixels at dispatch to the original authored request, including after recovery."""
        image = turn.direct_image
        assert image is not None
        info = self.llm.model_info(model)
        if (not _direct_image_model(model, info) or info is None
                or (info.get("version"), info.get("size_bytes")) != (image.version, image.size_bytes)):
            raise LLMError("vision", "The Kiwi Mind vision model changed during the request. Send the image again.")
        index = prepared.anchor_user_index
        if (index is None or prepared.anchor_user_id != turn.user_message_id
                or index >= len(messages) or messages[index]["role"] != "user"):
            raise LLMError("vision", "The image request could not be kept in context. Send it again in a shorter chat.")
        request = messages[index]
        return [*messages[:index], {**request, "content": [
            {"type": "text", "text": request["content"]},
            {"type": "image_url", "image_url": {"url": image.url}},
        ]}, *messages[index + 1:]]

    def warm_prefix(
        self, model: str, conversation_id: str | None = None
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, dict[str, Any]] | None:
        """The leading messages, tools and server knobs of the next request to ``model``,
        rendered exactly as that turn will render them (readiness prefills them).

        Without a chat this is message 0 plus the tools, which every new chat shares. A
        chat's history is rendered as if a new user message followed it (older tool
        results already compact). None when the next turn compacts first anyway or the
        chat is too long to prefill ahead of time."""
        from . import readiness  # local: readiness imports routing, which imports this package's tools

        settings = self._settings()
        model_info = self.llm.model_info(model)
        if _native_mind(model, model_info) and settings.get("tool_profile") in (None, "auto"):
            # Auto may advertise a narrow schema or no tools. Prefilling the
            # generic catalog would delay the caller and miss that prefix.
            return None
        system_prompt = self._system_prompt(
            {**settings, "workspace": self._prompt_folder(conversation_id)}, model=model, model_info=model_info
        )
        summary, history = "", []
        if conversation_id:
            conversation = self.db.get_conversation(conversation_id)
            if conversation is None:
                return None
            summary = conversation["summary"]
            history = self.db.list_messages(conversation_id, after_seq=conversation["summary_through_seq"])
        tool_list = self._tool_list(model, settings, model_info)
        info = model_info or {}
        text_mode = (not settings.get("simple_mode") and bool(settings.get("agent_enabled", True))
                     and not info.get("tools", False))
        messages = build_llm_messages(
            combine_system_prompt(system_prompt, summary),
            [*history, {"role": "user", "content": "…"}],
            allow_tools=bool(tool_list or text_mode),
        )
        if history:
            _ctx, budget, _info = self.context.budget_for(model)
            if _native_mind(model, model_info):
                budget = max(512, budget - self._tool_tokens(model, tool_list, model_info))
            used = self.context.used_tokens(messages, model)
            if used > int(budget * COMPACT_TRIGGER) or used > readiness.warm_limit(model):
                return None
        if text_mode:
            messages = toolcall.to_text_protocol(messages)
        profile = inference.model_profile(model, info)
        previous = self._thinking.get(conversation_id) if conversation_id else None
        think = previous if previous is not None else inference.wants_reasoning(settings.get("reasoning"), "")
        native_mind = _native_mind(model, model_info)
        if native_mind and not think:
            return messages, tool_list, {**inference.NO_THINKING, "chat_template_kwargs": {"enable_thinking": False}}
        if inference.uses_budgets(profile, native_mind or self.llm.direct_on()):
            return messages, tool_list, dict(inference.TEMPLATE_THINKING) if profile.reasoning_toggle else {}
        extra = inference.reasoning_payload(profile, think=think)
        return messages, tool_list, extra

    def _tool_list(
        self, model: str, settings: dict[str, Any], model_info: dict[str, Any] | None, *, turn: Turn | None = None,
    ) -> list[dict[str, Any]] | None:
        """Native tool definitions for this model, sized to its window.

        The auto set is ~3.5k tokens. In a window where it would crowd out the
        conversation (a model that cannot be reloaded larger), the minimal set is
        sent instead; others still run when called by name."""
        info = model_info or {}
        if settings.get("simple_mode") or (turn and turn.simple_mode):
            return None
        if not settings.get("agent_enabled", True) or not info.get("tools", False):
            return None
        if _native_mind(model, info):
            catalog = tools.tool_defs_for(settings=settings)
            if settings.get("tool_profile") not in (None, "auto"):
                return catalog
            names = _native_auto_names(turn)
            selected = catalog if names is None else [item for item in catalog if item["function"]["name"] in names]
            return [
                {**item, "function": {**item["function"],
                 "parameters": _compact_parameters(item["function"]["parameters"])}}
                for item in selected
            ] or None
        if model == KIWIMIND:  # trained on the whole catalog in one fixed order: the same text for every skill
            return tools.tool_defs_for("full", settings=settings)
        _ctx, budget, _info = self.context.budget_for(model)
        room = int(budget * TOOLS_SHARE_MAX)
        tool_list = tools.tool_defs_for(settings=settings)
        if estimate_tokens(json.dumps(tool_list, ensure_ascii=False)) <= room:
            return tool_list
        small = tools.tool_defs_for("minimal", settings=settings)
        log.info("model %s: window too small for the full tool set; using the minimal set", model)
        return small if estimate_tokens(json.dumps(small, ensure_ascii=False)) <= room else None

    def _tool_tokens(
        self, model: str, tool_list: list[dict[str, Any]] | None, model_info: dict[str, Any] | None = None,
    ) -> int:
        """Reserve room for the tool definitions that this model's template receives."""
        if not tool_list:
            return 0
        if _native_mind(model, model_info):
            count = self.llm.native_schema_tokens(tool_list)
            if count is not None:
                return count
            # JSON fields and their punctuation survive the native template. Budget the
            # actual advertised schemas, with room for its function wrappers.
            return estimate_tokens(json.dumps(tool_list, ensure_ascii=False, separators=(",", ":"))) + 6 * len(tool_list)
        if model == KIWIMIND:
            return estimate_tokens(manual_text(tool_list))
        return estimate_tokens(json.dumps(tool_list, ensure_ascii=False))

    def _page_long_message(self, turn: Turn, user_message: dict[str, Any], model: str) -> None:
        """A message too long for the model's window goes into the document library; the
        model reads its start, its end and how to read the rest (the chat shows it whole)."""
        _ctx, budget, _info = self.context.budget_for(model)
        limit = max(4000, int((budget - turn.reserve) * USER_MESSAGE_SHARE * 3.6))
        text = turn.message
        if len(text) <= limit or (user_message.get("meta") or {}).get("paged"):
            return
        try:
            stored = self._library().stash_text(text, title=derive_title(text) or "Long message", source="chat")
        except Exception:  # paging is an optimisation; the full message still goes out
            log.warning("could not store a long message", exc_info=True)
            return
        current = self.db.get_message(user_message["id"]) or user_message  # attachments may have added meta
        meta = {**(current.get("meta") or {}), "prompt_text": library.excerpt(text, stored, limit),
                "paged": {"handle": stored["handle"], "chars": len(text)}}
        self.db.update_message(user_message["id"], meta=meta)
        log.info("turn %s: %s-char message stored as %s", turn.conversation_id, len(text), stored["handle"])

    def _capture_memory(self, turn: Turn, settings: dict[str, Any]) -> dict[str, int]:
        """Facts the user just stated, saved by code before the reply (memory.capture)."""
        if not settings.get("memory_enabled", True) or notes_module.writes_as_dictated(turn.message):
            return {"added": 0, "updated": 0, "removed": 0}
        try:
            counts = self.memory.capture(turn.message, conversation_id=turn.conversation_id)
            if counts.get("added") or counts.get("updated"):
                turn.learned = tuple(fact.content for fact in autofacts.extract(turn.message) if not fact.forget)
            return counts
        except Exception:  # memory must never break a turn
            log.warning("turn %s: memory capture failed", turn.conversation_id, exc_info=True)
            return {"added": 0, "updated": 0, "removed": 0}

    def _turn_context(self, turn: Turn, settings: dict[str, Any]) -> str:
        """Volatile per-turn note: clock, retrieved memories, directive ledger (never message 0)."""
        if turn.simple_mode:
            return inference.time_line()
        reading = turn.reading or readings.TurnReading()
        # "and in Rust?" finds what the question before it was about
        lookup = f"{turn.before[:300]} {turn.message}" if readings.continues(reading) and turn.before else turn.message
        memory_trace = {"lexical_hits": 0, "dense_hits": 0, "selected": 0, "mmr_pruned": 0}
        if settings.get("memory_enabled", True) and isinstance(self.memory, MemoryEngine) and "build_block" not in vars(self.memory):
            turn.recalled, memory_trace = self.memory.retrieve_with_trace(lookup)
            cap = self.context.memory_cap_for(turn.model) if turn.model else 800
            overhead = estimate_tokens(prompts.MEMORY_BLOCK.format(bullets=""))
            bullets = self.memory.render_block(turn.recalled, max_tokens=max(30, cap - overhead))
            memory_block = prompts.MEMORY_BLOCK.format(bullets=bullets) if bullets else ""
            if not bullets:
                turn.recalled = []
        else:
            memory_block, turn.recalled = self.memory.build_block(
                lookup, enabled=bool(settings.get("memory_enabled", True)),
                max_tokens=self.context.memory_cap_for(turn.model) if turn.model else 800)
        detail = reading.telemetry()
        estimate = inference.adaptive_budget(turn.message, sense_reading=reading.reading,
                                             history_turns=len(self._messages_before(turn, limit=40)) // 2,
                                             model_id=turn.model)
        lang = readings.language(turn.message)
        turn.sense_trace = {"intent": detail.get("intent"), "confidence": detail.get("confidence", 0.0),
                            "entropy": detail.get("entropy", 0.0), "language": getattr(lang, "code", "en"),
                            "shift": readings.new_topic(reading), "complexity": estimate["score"],
                            "budget": estimate["budget"], "memories": {k: memory_trace.get(k, 0) for k in
                                ("lexical_hits", "dense_hits", "selected", "mmr_pruned")},
                            "route": turn.model, "guard": "clean",
                            "elapsed_ms": (time.monotonic() - turn.started_at) * 1000}
        plan_note = turn.plan.note() if turn.plan is not None else ""
        steps = turn.plan.steps if turn.plan is not None else []
        guidance_note = guidance.note(guidance.select(
            turn.message,
            tools=bool(settings.get("agent_enabled", True)),
            attachments=bool(turn.attachments),
            plan_kinds=[step.kind for step in steps],
            plan_steps=len(steps),
        ), direct_image=turn.direct_image is not None)
        ready_part = self._ready_part(turn, settings)
        earlier_part = "" if ready_part else self._made_earlier(turn)
        tool_names = {
            name for name in tools.select_tool_names(settings.get("tool_profile"))
            if tools.permission_mode(settings, name) != "deny"
        } if settings.get("agent_enabled", True) else set()
        specialist_part = specialists.note(
            turn.message,
            browser="browser" in tool_names and connectivity.online(),
            visual=not turn.kit_called_for and bool({"component", "write_file"} & tool_names),
            code={"read_file", "run_command"} <= tool_names,
            # analyze_table is available by exact name even outside the active profile.
            tables="run_python" in tool_names and tools.permission_mode(settings, "analyze_table") != "deny",
            documents={"doc_search", "doc_read"} <= tool_names,
        )
        knowledge_part = "" if ready_part else self._knowledge_part(turn)
        learned = prompts.JUST_LEARNED.format(facts="\n".join(f"- {fact}" for fact in turn.learned)) if turn.learned else ""
        worked = prompts.WORKED_OUT.format(
            lines="\n".join(f"- {asked} = {result}" for asked, result in turn.worked)
        ) if turn.worked else ""
        several = prompts.SEVERAL_QUESTIONS.format(
            count=len(turn.questions), questions="\n".join(f"{i}. {q}" for i, q in enumerate(turn.questions, 1)),
        ) if turn.questions else ""
        clock = inference.time_line()
        if not connectivity.online():
            clock = f"{clock}\n{connectivity.OFFLINE_LINE}"
        conversation = self.db.get_conversation(turn.conversation_id) or {}
        session_so_far = ledger.block(self.db, turn.conversation_id, int(conversation.get("summary_through_seq") or 0))
        blocks = [  # the first blocks are in the order the Kiwi Mind skills were trained on
            clock, worked, memory_block, self._notes_block(turn), self._earlier_chats_note(turn), session_so_far,
            safemode.context_line(self.db, turn.conversation_id),
            _directives_note(self.db, turn.conversation_id), plan_note, several, readings.note(reading),
            turn.visual_brief.note() if turn.visual_brief else "",
            guidance_note, ready_part, earlier_part, specialist_part, knowledge_part, learned,
            turn.reaction.note() if turn.reaction is not None else "",
            prompts.TAKING_OVER if turn.lead and not turn.lead_chosen else "",
            self._standing_reminders(turn, settings, memory_block),
        ]
        body = "\n\n".join(block.strip() for block in blocks if block and block.strip())
        return f"{prompts.TURN_CONTEXT_HEADER}\n{body}"

    def _made_earlier(self, turn: Turn) -> str:
        """How to change the page a finished kit made earlier in this chat. Without it a small model
        answered "make it night" by reading the whole page, patching its title or making a second page."""
        if not (reactions.reworks(turn.message) or turn.reaction is not None or
                re.search(r"\b(?:change|fix|update|adjust|edit)\s+(?:the\s+)?(?:sky|ground|scene|page|animation|it)\b",
                          turn.message, re.I) or re.search(r"\.html?\b", turn.message, re.I)):
            return ""
        try:
            for message in reversed(self.db.recent_messages(turn.conversation_id, limit=12)):
                meta = message.get("meta") or {}
                if message.get("role") == "assistant" and meta.get("kit") and meta.get("files"):
                    kit = components.default_library().get(meta["kit"])
                    file = str(meta["files"][0])
                    change = kit.change.replace("{file}", file)
                    return prompts.MADE_EARLIER.format(file=file, change=change) if change else ""
        except Exception:  # a convenience; never break a turn
            log.warning("turn %s: could not look for an earlier kit page", turn.conversation_id, exc_info=True)
        return ""

    @staticmethod
    def _ready_part(turn: Turn, settings: dict[str, Any]) -> str:
        """The library component this message calls for, named in the note so the model starts from
        a kit or follows a recipe's steps without searching for it first."""
        if not settings.get("agent_enabled", True) or plan.is_small_talk(turn.message):
            return ""
        if ("component" not in tools.select_tool_names(settings.get("tool_profile"))
                or tools.permission_mode(settings, "component") == "deny"):
            return ""
        try:
            fitting = components.suggest(f"make {turn.message}" if turn.goal else turn.message)  # a goal asks for it to be made
            if fitting is None and len(turn.message) <= 2048 and _HTML_BUILD_START.match(turn.message):
                hinge = components.default_library().get(components.HINGED_PANEL)
                if components.called_for(hinge, turn.message):
                    fitting = hinge  # a structured HTML brief may be longer than generic component matching accepts
            turn.kit_called_for = fitting is not None and fitting.kind == components.KIT and (
                fitting.name != "web/scene-3d" or components.scene_request(turn.message) is not None
            )
            if fitting is not None and fitting.name == "web/scene-3d" and not turn.kit_called_for:
                return ""  # a generic scene match does not establish that the kit covers the request
            return components.advice(fitting) if fitting is not None else ""
        except Exception:  # a convenience; never break a turn
            log.warning("turn %s: could not pick a component", turn.conversation_id, exc_info=True)
            return ""

    @staticmethod
    def _knowledge_part(turn: Turn) -> str:
        """What Kiwibro's own read-only reference holds on this question: there when the model would
        otherwise guess, with or without the internet, and absent when the base does not cover it."""
        if plan.is_small_talk(turn.message):
            return ""
        try:
            return knowledge.note(turn.message)
        except Exception:  # a convenience; never break a turn
            log.warning("turn %s: could not look into the knowledge base", turn.conversation_id, exc_info=True)
            return ""

    def _notes_block(self, turn: Turn) -> str:
        """The user's notes that bear on this message (never in a private chat, never for small talk)."""
        if self.notes is None or plan.is_small_talk(turn.message):
            return ""
        try:
            if self.memory.is_private(turn.conversation_id):
                return ""
            reading = turn.reading or readings.TurnReading()
            lookup = f"{turn.before[:300]} {turn.message}" if readings.continues(reading) and turn.before else turn.message
            found = self.notes.relevant(lookup, limit=2)
            text = turn.message.strip()
            if not found and plan._OWN.search(text) and (text.endswith("?") or plan._QUESTION.match(text)):
                # "what did I ask you to buy?" shares no word with "Groceries: milk, eggs": a question about
                # the user's own things is shown the note this chat last kept or read.
                reference = self._last_note_reference(turn)
                last = self.notes.find(reference) if reference else None
                found = [last] if last else []
            return f"{NOTES_HEADER}\n{Notebook.render_block(found, max_chars=600)}" if found else ""
        except Exception:  # notes must never break a turn
            log.warning("turn %s: notes lookup failed", turn.conversation_id, exc_info=True)
            return ""

    # --- Kiwi Sense: facts of the turn, corrections, what a model tends to get wrong ---

    def _user_names(self, settings: dict[str, Any], memory_block: str = "") -> tuple[str, ...]:
        names = [str(settings.get("user_name") or "").strip()]
        names += re.findall(r"(?:[Uu]ser(?:'s|’s)? name is|[Uu]ser is called|The user is)\s+([A-Z][\w'’-]+)", memory_block or "")
        return tuple(dict.fromkeys(name for name in names if name))

    def _facts(
        self, turn: Turn, settings: dict[str, Any], tool_list: list[dict[str, Any]] | None,
        model_info: dict[str, Any] | None, captured: dict[str, int], prepared: PreparedContext,
    ) -> steer.Facts | None:
        """What is true this turn, for judging the reply (None switches the checks off)."""
        if not settings.get("sense_enabled", True):
            return None
        if tool_list:
            names = {str((tool.get("function") or {}).get("name") or "") for tool in tool_list}
        elif settings.get("agent_enabled", True) and not (model_info or {}).get("tools"):
            names = {spec.name for spec in _text_mode_specs(settings)}
        else:
            names = set()
        recent: list[str] = []
        asked: list[str] = []
        for message in prepared.messages[1:-1][-6:]:
            content = message.get("content")
            if message.get("role") in ("user", "assistant") and isinstance(content, str) and content.strip():
                text = content.split(prompts.TURN_CONTEXT_HEADER, 1)[0].strip()[:1500]
                recent.append(text)
                if message.get("role") == "user":
                    asked.append(text)
        return steer.Facts(
            question=turn.message,
            user_names=self._user_names(settings, turn.turn_context),
            tools=frozenset(name for name in names if name),
            memory_on=bool(settings.get("memory_enabled", True)),
            memory_saved=any(captured.values()),
            recent=tuple(recent[-4:]),
            asked_before=tuple(asked),
            small_talk=plan.is_small_talk(turn.message),
            model=turn.model or "",
            note=turn.turn_context or "",
            learned=turn.learned,
            told_only=bool(turn.learned) and autofacts.stated_only(turn.message),
            worked=turn.worked,
        )

    def _trait(self, model: str | None, kind: str) -> int:
        """How often ``model`` needed this correction in the last weeks."""
        if not model:
            return 0
        try:
            return self._traits(model).get(kind, 0)
        except Exception:  # traits are advice; never break a turn
            return 0

    def _traits(self, model: str) -> dict[str, int]:
        since = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(time.time() - steer.TRAIT_DAYS * 86400))
        return self.db.traits(model, since=since)

    def _note_trait(self, model: str | None, kind: str) -> None:
        if not model:
            return
        try:
            self.db.note_trait(model, kind)
        except Exception:
            log.warning("could not record trait %s for %s", kind, model, exc_info=True)

    def _note_steer(self, turn: Turn, verdict: steer.Verdict, model: str, trait: bool = True) -> None:
        log.info("turn %s: sense verdict %s (%.2f) on %r", turn.conversation_id, verdict.kind, verdict.score,
                 verdict.sentence[:120])
        if verdict.kind not in turn.steered:
            turn.steered.append(verdict.kind)
        turn.inference["steered"] = list(turn.steered)
        if verdict.kind == steer.LOOP:
            turn.semantic_stalled = True
        if turn.sense_trace:
            turn.sense_trace["guard"] = "stalled" if verdict.kind == steer.LOOP else "steered"
            turn.emit("sense", {"type": "sense", "trace": dict(turn.sense_trace)})
        if trait:  # not yet the model's habit while an adapter may be the cause
            self._note_trait(model, verdict.kind)

    # --- task adapters that adjust themselves (adapters.py) ---

    def _adapter_extra(self, turn: Turn, model: str, prepared: PreparedContext) -> dict[str, Any]:
        """How this turn's requests use the task adapters: one task for the whole turn, read
        from the user's own messages (Kiwibro's passing notes must not flip the adapter and
        with it the server's cache), and none at all once one of them is being tested."""
        if turn.adapters_tried:
            return {ADAPTERS_OFF: True}
        if turn.adapter_task is None:
            if not self.llm.has_adapters(model):
                return {}  # none loaded with this model (or it is still starting): nothing to pin
            messages = prepared.messages
            if turn.attachments and _native_mind(model, prepared.model_info):
                # Native attachment notes precede the request. Classify the user's own text.
                latest_user = next((index for index in range(len(messages) - 1, -1, -1)
                                    if messages[index].get("role") == "user"), len(messages))
                messages = [*messages[:latest_user], {"role": "user", "content": turn.message}]
            turn.adapter_task = adapters.task_of(messages)
        return {ADAPTER_TASK: turn.adapter_task}

    def _try_without_adapters(self, turn: Turn, model: str, prepared: PreparedContext) -> bool:
        """A reply went wrong with a task adapter on: the same request runs once more without
        it, uncorrected, to see whether the adapter was the cause. False when none was on."""
        if turn.adapters_tried or turn.adapters_judged:
            return False
        turn.adapters_tried = self.llm.adapters_on(model, prepared.messages, turn.adapter_task)
        if not turn.adapters_tried:
            turn.adapters_judged = True
            return False
        turn.steer_left += 1  # a test, not one of the turn's corrections
        log.info("turn %s: trying without adapter %s", turn.conversation_id,
                 ", ".join(a.name for a in turn.adapters_tried))
        return True

    def _judge_adapters(self, turn: Turn, spoiled: bool) -> None:
        """Settle the test: right without the adapter counts against it (after a few it runs
        at half scale, then not at all); wrong either way is the model's own doing."""
        if not turn.adapters_tried or turn.adapters_judged:
            return
        turn.adapters_judged = True
        if not spoiled:
            return
        try:
            counts = self.llm.blame_adapters(turn.adapters_tried)
        except Exception:
            log.warning("turn %s: could not record adapter trouble", turn.conversation_id, exc_info=True)
            return
        turn.inference["adapters_turned_down"] = [
            {"name": name, "trouble": count, "strength": adapters.strength(count)} for name, count in counts.items()]
        log.info("turn %s: the reply was right without adapter %s", turn.conversation_id,
                 ", ".join(f"{name} ({count})" for name, count in counts.items()))

    def _standing_reminders(self, turn: Turn, settings: dict[str, Any], memory_block: str) -> str:
        """Reminders for a model that needed correcting before (volatile note, never message 0)."""
        if not turn.model or not settings.get("sense_enabled", True):
            return ""
        try:
            traits = self._traits(turn.model)
        except Exception:
            return ""
        if not traits:
            return ""
        tools_on = bool(settings.get("agent_enabled", True))
        facts = steer.Facts(user_names=self._user_names(settings, memory_block),
                            tools=frozenset({"web_search"}) if tools_on else frozenset())
        return "\n".join(f"- {line}" for line in steer.reminders(traits, facts))

    def _steer_reply(
        self, turn: Turn, model: str, prepared: PreparedContext, tool_list: list[dict[str, Any]] | None,
        round_index: int, result: ChatResult, text_mode: bool,
    ) -> ChatResult:
        """Check a finished reply against the turn's facts. One corrected attempt; if that
        fails the same way, the sentences that are wrong are removed."""
        if turn.facts is None or not (result.content or "").strip() or turn.abort.is_set():
            return result
        try:
            facts = self._facts_now(turn)
            verdict = steer.review(result.content, facts, final=not result.tool_calls)
        except Exception:  # reading must never break a reply
            log.warning("turn %s: sense review failed", turn.conversation_id, exc_info=True)
            return result
        if verdict is None:
            self._judge_adapters(turn, spoiled=True)  # a reply redone without its adapter came out right
            return result
        if verdict.kind == steer.UNKEPT_PROMISE and self._plan_will_chase(turn, result):
            return result  # the plan's own follow-up names the open steps, which is the better push
        if verdict.rewrite:  # code can put it right exactly: no second attempt, no wait
            self._note_steer(turn, verdict, model)
        while turn.steer_left > 0 and not verdict.rewrite:
            turn.steer_left -= 1
            # With a task adapter on, the first new attempt only drops the adapter; the
            # corrected attempt follows if that was not it.
            trial = self._try_without_adapters(turn, model, prepared)
            self._note_steer(turn, verdict, model, trait=not trial)
            if not trial:
                self._judge_adapters(turn, spoiled=False)
            self._record_usage(turn, result, prepared)
            turn.partial_text = ""
            turn.emit("rewrite", {"text": "", "reasoning": ""})
            turn.emit("status", {"phase": "thinking", "label": "Correcting course"})
            # A small model told it promised, or that it has the tool, often does the same again: the corrected
            # attempt starts as the call itself.
            open_call = (not trial and verdict.call and turn.model == KIWIMIND and tool_list is not None
                         and not text_mode)
            retry = self._stream_with_recovery(
                turn, model, prepared, tool_list, round_index, text_mode=text_mode,
                nudge=None if trial else prompts.STEER_NOTE.format(note=verdict.note), cool=not trial,
                open_call=open_call,
            )
            if retry.tool_calls or retry.content.strip():
                again = steer.review(retry.content, facts, final=not retry.tool_calls) if retry.content.strip() else None
                if again is None:
                    self._judge_adapters(turn, spoiled=True)
                if again is None or again.kind != verdict.kind:
                    return retry
                result, verdict = retry, again
                self._repair_failed(turn)
            else:  # the new attempt came back empty: keep the one before, repaired below
                self._repair_failed(turn)
                turn.partial_text = result.content
                turn.emit("rewrite", {"text": result.content, "reasoning": ""})
        cleaned = steer.repair(result.content, verdict, facts)
        if not cleaned and verdict.kind in (steer.OTHER_IDENTITY, steer.ADOPTED_USER):
            # Nothing true was left. What stands in is true: who Kiwibro is, or that the fact is saved.
            cleaned = prompts.REMEMBERED_LINE if verdict.kind == steer.ADOPTED_USER and facts.learned else prompts.IDENTITY_LINE
        if cleaned != result.content and (cleaned or verdict.kind == steer.META_LEAK):  # a copied note is never shown
            log.info("turn %s: removed what %s", turn.conversation_id, steer.LABELS.get(verdict.kind, verdict.kind))
            result.content = cleaned
            turn.partial_text = cleaned
            turn.emit("rewrite", {"text": cleaned, "reasoning": ""})
        return result

    @staticmethod
    def _plan_will_chase(turn: Turn, result: ChatResult) -> bool:
        """Whether the turn's plan will send its own follow-up for work left undone."""
        current = turn.plan
        if current is None or result.tool_calls or current.followups >= plan.MAX_FOLLOWUPS:
            return False
        try:
            return any(step.kind != "answer" for step, _why in current.unmet(f"{turn.reply_text}\n{result.content}"))
        except Exception:
            return False

    def _answer_anyway(
        self, turn: Turn, model: str, prepared: PreparedContext, tool_list: list[dict[str, Any]] | None,
        text_mode: bool, *, repo_answer: bool = False,
    ) -> None:
        """The turn produced no words at all: ask once more for a plain answer, and if the
        model still says nothing, say so honestly instead of leaving an empty reply."""
        text = ""
        try:
            nudge = prompts.ANSWER_NOW
            if repo_answer:
                nudge += (" Name relevant source files by their workspace-relative paths, preserving the exact "
                          "directories and filenames from the successful read tool arguments.")
            else:
                prepared = self.context.extend(
                    prepared, turn.conversation_id, model, turn.system_prompt, turn_context=turn.turn_context,
                    allow_tools=not turn.simple_mode and bool(tool_list or text_mode or (prepared.model_info or {}).get("tools", False)),
                )
            turn.emit("status", {"phase": "thinking", "label": "Putting the answer together"})
            result = self._stream_with_recovery(
                turn, model, prepared, tool_list, 1, text_mode=text_mode, nudge=nudge, cool=True, answer_only=True,
            )
            self._record_usage(turn, result, prepared)
            text = (result.content or "").strip()
        except (TurnAborted, LLMError):
            raise
        except Exception:
            log.warning("turn %s: could not force an answer", turn.conversation_id, exc_info=True)
        meta = None
        if not text:
            text = self._plain_fallback(turn)
            meta = {"fallback": True}
            turn.emit("rewrite", {"text": "", "reasoning": ""})
            turn.emit("delta", {"text": text})
        message = self.db.add_message(turn.conversation_id, "assistant", text, model=model, meta=meta)
        turn.last_message_id = message["id"]
        turn.reply_text = "\n".join(filter(None, (turn.reply_text.strip(), text)))

    def _answer_late_notes(self, turn: Turn, settings: dict[str, Any]) -> None:
        """A steering note reached the turn after its last generation had read the chat. It is answered here, as
        the next turn would be, in the same reply: the note is the newest message and the tools stay on."""
        model, _prompt, tool_list, text_mode, prepared = self._state_for(turn)
        said = False
        for round_index in range(1, LATE_NOTE_ROUNDS + 1):
            self._raise_if_aborted(turn)
            turn.emit("status", {"phase": "thinking", "label": "Answering your note"})
            turn.partial_text = turn.partial_reasoning = ""
            if turn.reply_text.strip():
                turn.emit("delta", {"text": "\n\n"})  # a new reply, not a continuation of the last
            result = self._stream_with_recovery(turn, model, prepared, tool_list, round_index, text_mode=text_mode)
            self._record_usage(turn, result, prepared)
            if result.content or result.reasoning or result.tool_calls:
                message = self.db.add_message(
                    turn.conversation_id, "assistant", result.content, reasoning=result.reasoning,
                    tool_calls=result.tool_calls or None, model=turn.model,
                    tokens=(result.usage or {}).get("completion_tokens"),
                )
                turn.last_message_id = message["id"]
            turn.partial_text = turn.partial_reasoning = ""
            said = said or bool(result.content.strip())
            turn.reply_text += "\n" + result.content
            if not result.tool_calls:
                break
            self._handle_tool_calls(turn, result.tool_calls, settings)
            prepared = self.context.extend(
                prepared, turn.conversation_id, model, turn.system_prompt, turn_context=turn.turn_context,
                allow_tools=bool(tool_list or text_mode)
            )
        if not said:  # never leave a note without a reply
            message = self.db.add_message(turn.conversation_id, "assistant", prompts.NO_ANSWER, model=turn.model,
                                          meta={"fallback": True})
            turn.last_message_id = message["id"]
            turn.emit("delta", {"text": "\n\n" + prompts.NO_ANSWER})

    def _earlier_chats_note(self, turn: Turn) -> str:
        """Other recent chats, only when the message refers back to one (sessions.py)."""
        if not sessions.refers_back(turn.message):
            return ""
        budget = self.context.budget_for(turn.model)[1] if turn.model else 4096
        return sessions.recent_note(
            self.db, turn.conversation_id, turn.message, max_tokens=min(sessions.NOTE_MAX_TOKENS, budget // 10)
        )

    @staticmethod
    def _system_prompt(
        settings: dict[str, Any],
        *,
        model: str | None = None,
        model_info: dict[str, Any] | None = None,
    ) -> str:
        """Message 0: everything here must be stable across turns (KV-cache prefix)."""
        if settings.get("simple_mode"):
            return prompts.SIMPLE_MODE_SYSTEM_PROMPT
        name = str(settings.get("user_name") or "").strip()
        user_block = prompts.USER_BLOCK.format(name=name) if name else ""
        model_block = prompts.MODEL_BLOCK.format(model=model) if model else ""
        workspace = str(settings.get("workspace") or "").strip()
        if workspace and workspaces.in_temp_root(workspace):
            workspace_block = prompts.WORKSPACE_TEMP_BLOCK  # no path: the same text in every temporary chat
        else:
            workspace_block = prompts.WORKSPACE_BLOCK.format(workspace=config.display_path(workspace)) if workspace else ""
        if _native_mind(model, model_info):
            enabled = bool(settings.get("agent_enabled", True))
            permissions = (prompts.NATIVE_MANUAL if settings.get("autonomy") == "supervised"
                           else prompts.NATIVE_AUTOMATIC) if enabled else prompts.NATIVE_TOOLS_DISABLED
            return prompts.NATIVE_SYSTEM.format(workspace_block=workspace_block, permissions=permissions,
                                                user_block=user_block)
        if not settings.get("agent_enabled", True):
            tools_block = prompts.TOOLS_DISABLED_BLOCK
        elif model_info is not None and not model_info.get("tools"):
            tools_block = toolcall.protocol_block(_text_mode_specs(settings))
        else:
            manual = settings.get("autonomy", config.DEFAULT_AUTONOMY) == "supervised"
            permissions_line = prompts.PERMISSIONS_MANUAL if manual else prompts.PERMISSIONS_AUTOMATIC
            tools_block = prompts.TOOLS_BLOCK.replace("{permissions_line}", permissions_line) + tools.more_tools_line(settings)
        return prompts.SYSTEM_PROMPT.format(
            model_block=model_block,
            workspace_block=workspace_block,
            tools_block=tools_block,
            user_block=user_block,
        )

    def _record_usage(self, turn: Turn, result: ChatResult, prepared: PreparedContext | None = None) -> None:
        usage = result.usage
        if not usage:
            return
        if prepared is not None and turn.model and not turn.direct_image:
            charge = 0 if result.tools_disabled else turn.native_tool_charge
            self.context.note_usage(turn.model, prepared.raw_sum, max(0, int(usage.get("prompt_tokens") or 0) - charge))
        turn.has_usage = True
        turn.usage_prompt += int(usage.get("prompt_tokens") or 0)
        turn.usage_completion += int(usage.get("completion_tokens") or 0)
        turn.usage_total += int(usage.get("total_tokens") or 0)

    @staticmethod
    def _usage_payload(turn: Turn) -> dict[str, int] | None:
        if not turn.has_usage:
            return None
        return {
            "prompt_tokens": turn.usage_prompt,
            "completion_tokens": turn.usage_completion,
            "total_tokens": turn.usage_total or (turn.usage_prompt + turn.usage_completion),
        }

    def _insert_usage(self, turn: Turn, model: str) -> None:
        if not turn.has_usage:
            return
        try:
            self.db.add_usage(
                turn.conversation_id, model, turn.usage_prompt, turn.usage_completion
            )
        except Exception:  # pragma: no cover - usage logging must not fail a turn
            log.warning("could not record usage", exc_info=True)

    # --- tools & approvals -------------------------------------------------

    def _handle_tool_call(
        self, turn: Turn, call: dict[str, Any], settings: dict[str, Any], *, automatic_workspace: Path | None = None,
    ) -> ToolResult:
        """Single-call convenience wrapper (see _handle_tool_calls)."""
        return self._handle_tool_calls(turn, [call], settings, automatic_workspace=automatic_workspace)[0]

    def _handle_tool_calls(
        self, turn: Turn, calls: list[dict[str, Any]], settings: dict[str, Any], *, recover_reads: bool = False,
        written_html: set[str] | None = None, automatic_workspace: Path | None = None,
    ) -> list[ToolResult]:
        """Validate, approve and run one round of tool calls.

        Approvals are always sequential. Consecutive independent read-only/web calls
        run concurrently. A write or stateful call is an ordering barrier. Results are recorded
        in the original call order, and an identical call repeated 3+ times in
        a turn is refused (loop guard) instead of re-executed.
        """
        prepared_calls: list[dict[str, Any]] = []
        outcomes: dict[str, tuple[ToolResult, int]] = {}
        searched = False

        def run_one(item: dict[str, Any]) -> tuple[ToolResult, int]:
            started = time.monotonic()
            name, args = item["name"], item["args"]
            if item.get("cwd_from_request"):
                try:
                    self._check_command_directory(turn, self._workspace(turn.conversation_id), Path(args["cwd"]))
                except ValueError as exc:
                    return ToolResult(ok=False, content=str(exc), preview="Working directory changed"), 0
            workspace = item["workspace"] or self._workspace(turn.conversation_id)
            context = ToolContext(
                workspace=workspace,
                memory=self.memory,
                search=self.search,
                conversation_id=turn.conversation_id,
                llm=self.llm,
                current_model=turn.model,
                notes=self.notes,
                shown_before=turn.shown_before,
                must_mention=turn.must_mention,
                deep=turn.own_search,
                settings=self._settings(),
                look=self._look_options(turn, workspace, args["path"], turn.finished_kit) if name == "look_at_page" else None,
                replace=self._replaceable(turn, name, args, workspace),
            )
            risk = tools.TOOL_SPECS[name].risk
            if recover_reads and risk in ("write", "exec"):
                # Even a failed command can already have changed a source file.
                turn.evidence_epoch += 1
                turn.successful_evidence_calls.clear()
                turn.repo_scope = None
                turn.repo_source_reads.clear()
            if risk == "write":  # every file change stays undoable
                checkpoints.snapshot_call(self.data_dir, context.workspace, name, args, turn.conversation_id)
            elif item["decision"] is not None and item["decision"].targets:  # and what a command changes or removes
                checkpoints.snapshot_command(self.data_dir, context.workspace, name, item["decision"].targets,
                                             turn.conversation_id)
            with safety.applied(item["decision"], approved_by_user=item["approved"]):
                result = tools.execute_tool(name, guard.reveal(name, args, turn.safety), context)
            return result, int((time.monotonic() - started) * 1000)

        def record(item: dict[str, Any], result: ToolResult, duration: int) -> None:
            result = guard.postprocess(item["name"], item["args"], result, turn.safety)
            result = library.page_output(self._library(), item["name"], result, turn.page_limit)
            repo_read = item.get("repo_read")
            if repo_read or (recover_reads and item["name"] in ("analyze_table", "calculate")):
                workspace = item["workspace"]
                key = (workspace.root, item["signature"])
                stamps = item.get("source_stamps")
                meta = result.meta or {}
                usable = result.ok and (not stamps or stamps == _file_stamps(workspace, item["source_paths"]))
                if repo_read:
                    usable = (usable and bool(meta.get("lines")) and bool(result.content.strip())
                              and not (meta.get("guard") or meta.get("paged"))
                              and not result.content.endswith("\n… [batch truncated]"))
                if usable:
                    turn.successful_evidence_calls[key] = item["id"]
                    if repo_read:
                        args = item["args"]
                        complete = (item["name"] == "read_file" and args.get("start") in (None, 1)
                                    and args.get("end") is None)
                        for stamp in stamps:
                            turn.repo_source_reads[stamp[0]] = (stamp, item["id"] if complete else None)
                else:
                    turn.successful_evidence_calls.pop(key, None)
            outcomes[item["id"]] = result, duration

        def prepare(index: int, call: dict[str, Any]) -> dict[str, Any]:
            self._raise_if_aborted(turn)
            cut_off = turn.truncated_calls and index == len(calls) - 1
            item = self._prepare_tool_call(turn, call, settings, cut_off=cut_off, native=recover_reads,
                                           automatic_workspace=automatic_workspace)
            prepared_calls.append(item)
            return item

        def run_serial(item: dict[str, Any]) -> None:
            self._raise_if_aborted(turn)
            if item["result"] is not None:
                return
            phase, label = tools.phase_for(item["name"])
            turn.emit("status", {"phase": phase, "label": label})
            result, duration = run_one(item)
            record(item, result, duration)
            self._raise_if_aborted(turn)

        def parallel(pair: tuple[int, dict[str, Any]]) -> bool:
            function = pair[1].get("function") if isinstance(pair[1], dict) else None
            name = function.get("name") if isinstance(function, dict) else None
            return isinstance(name, str) and tools.is_parallel_safe(name)

        def run_parallel(item: dict[str, Any]) -> tuple[ToolResult, int] | None:
            return None if turn.abort.is_set() else run_one(item)

        try:
            for can_parallel, group in groupby(enumerate(calls), key=parallel):
                if not can_parallel:
                    for index, call in group:
                        item = prepare(index, call)
                        run_serial(item)
                        searched |= item["result"] is None and item["name"] in plan.SEARCH_TOOLS
                    continue
                batch = [prepare(index, call) for index, call in group]
                runnable = [item for item in batch if item["result"] is None]
                searched |= any(item["name"] in plan.SEARCH_TOOLS for item in runnable)
                if len(runnable) <= 1 or not all(tools.is_parallel_safe(item["name"]) for item in runnable):
                    for item in runnable:
                        run_serial(item)
                    continue
                phase, label = tools.phase_for(runnable[0]["name"])
                turn.emit("status", {"phase": phase, "label": label})
                workers = max(1, min(config.MAX_PARALLEL_TOOLS, len(runnable)))
                with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="kiwibro-tool") as pool:
                    batch_results = list(pool.map(run_parallel, runnable))
                for item, outcome in zip(runnable, batch_results):
                    if outcome is not None:
                        record(item, *outcome)
                self._raise_if_aborted(turn)
        except TurnAborted:
            # The assistant's tool-call message already exists. Complete its transcript even
            # when a later approval interrupted the round after an earlier mutation ran.
            if self.db.get_conversation(turn.conversation_id) is not None:
                cancelled = ToolResult(ok=False, content="Cancelled before execution because the turn stopped.",
                                       preview="Cancelled before execution")
                for index, call in enumerate(calls):
                    if index < len(prepared_calls):
                        item = prepared_calls[index]
                        outcome = outcomes.get(item["id"])
                        result, duration = outcome or (item["result"] or cancelled, 0)
                        if result.ok:
                            turn.tools_ok.append(item["name"])
                        args = item["args"] if result is not cancelled else None
                        self._record_tool_result(turn, item["id"], item["name"], result, duration, args,
                                                 workspace=item.get("workspace"))
                    elif isinstance(call, dict) and call.get("id"):
                        function = call.get("function")
                        name = str(function.get("name") or "") if isinstance(function, dict) else ""
                        self._record_tool_result(turn, str(call["id"]), name, cancelled, 0)
            raise
        turn.search_rounds += searched
        finished: list[tuple[dict[str, Any], ToolResult, int]] = []
        for item in prepared_calls:
            if item["result"] is not None:
                result, duration = item["result"], 0
            else:
                result, duration = outcomes[item["id"]]
            turn.tool_calls_made += 1
            if result.ok:
                turn.tools_ok.append(item["name"])
                spec = tools.TOOL_SPECS.get(item["name"])
                if spec is None or spec.risk != "read":
                    turn.authored.extend("".join(text.split()) for text in _texts(item["args"]))
                if item["name"] == "note" and item["args"].get("action") in ("save", "append"):
                    added = str(item["args"].get("content") or "").strip() if item["args"].get("action") == "append" else ""
                    turn.done_note = (f"{result.content.rstrip('.')}: {added}." if added and len(added) <= 200
                                      else result.content)
                if item["name"] == "disk_usage":  # its result is text only: lookfirst reads the figures from it
                    turn.looked["disk_usage"] = {"output": result.content}
                elif item["name"] in LOOK_TOOLS and isinstance(result.meta, dict):
                    turn.looked[item["name"]] = {**result.meta, "shown": item["location"] or "",
                                                 "depth": LIST_MAX_DEPTH}
                if item["name"] not in ("note", "memory") and (result.meta or {}).get("count") != 0:  # found something
                    turn.evidence.append(result.content)
                    found = (result.meta or {}).get("results")
                    if isinstance(found, list):
                        turn.evidence_items.extend(entry for entry in found if isinstance(entry, dict))
            if item["name"] in plan.WEB_TOOLS:
                turn.web_tried += 1
                if item["result"] is None and not result.ok:  # it ran, and did not work
                    if connectivity.OFFLINE_ERROR in result.content:
                        turn.web_offline += 1
                    else:
                        turn.web_failed += 1
            if item["name"] == "look_at_page" and result.ok:  # its own look counts as the page's look
                looked = (result.meta or {}).get("look") or {}
                page = turn.pages.pages.get(looked.get("page") or "")
                if page is not None:
                    self._note_look(turn, page, looked)
            if (result.ok and (result.meta or {}).get("changed") is not False
                    and (item["name"] in plan.WRITE_TOOLS or item["name"] == "component")):
                self._note_changed(turn, item)
                if item["name"] in plan.WRITE_TOOLS and item["name"] != "convert_document":
                    result = self._check_written(turn, item, result)
                    if written_html is not None and not item["location"]:
                        meta = result.meta or {}
                        path = meta.get("path")
                        if path in turn.pages.pages and not meta.get("syntax_error"):
                            written_html.add(path)
            if item["notes"]:  # show small models how their call was corrected
                result = replace(result, content=f"{result.content}\n[Kiwibro fixed this call: {'; '.join(item['notes'][:4])}]")
            if item["location"] and result.ok:  # ran in a folder the user named, outside the workspace
                result = replace(result, content=f"{result.content}\n[Location: {item['location']}]")
            if item["name"] in ("web_search", "multi_search") and result.ok:
                result = replace(result, content=research.drop_seen_snippets(result.content, turn.seen_urls))
            turn.failure_streak = 0 if result.ok else turn.failure_streak + 1
            if result.ok:
                turn.failing_tools.clear()
            else:
                turn.failing_tools.add(item["name"])
            if turn.failure_streak == FAILURE_COACH_AT:
                result = replace(result, content=f"{result.content}\n{prompts.FAILURE_COACH.format(count=FAILURE_COACH_AT)}")
            finished.append((item, result, duration))
        # What is next rides on the round's last result: stored with it, so the next
        # request's prefix matches what the server already has cached.
        progress = self._advance_plan(turn, finished)
        if turn.pages.due() and "No more tool calls are needed" in progress:
            progress = ""
        if searched and turn.search_rounds == plan.SEARCH_ROUNDS_SOFT:
            progress = "\n".join(filter(None, (progress, prompts.SEARCH_ENOUGH.format(count=turn.search_rounds))))
        for position, (item, result, duration) in enumerate(finished):
            if progress and position == len(finished) - 1:
                result = replace(result, content=f"{result.content}\n{progress}")
            self._record_tool_result(turn, item["id"], item["name"], result, duration, item.get("args"),
                                     workspace=item.get("workspace"))
        if recover_reads:
            self._recover_missing_reads(turn, finished)
        return [result for _, result, _ in finished]

    def _recover_missing_reads(self, turn: Turn, finished: list[tuple[dict[str, Any], ToolResult, int]]) -> None:
        """Provide one real workspace inventory after a read proves a path is missing."""
        candidate: tuple[Workspace, Path] | None = None
        for item, result, _ in finished:
            missing = (result.meta or {}).get("missing_path")
            workspace = item["workspace"]
            if not missing or workspace is None or item["location"]:
                continue
            try:
                path = workspace.resolve(missing)
            except (SandboxError, OSError, RuntimeError):
                continue
            turn.missing_reads.add(path)
            if candidate is None:
                candidate = workspace, path
        if candidate is None or turn.checked_missing_read_folder:
            return
        settings = self._settings()
        if not settings.get("agent_enabled", True) or tools.permission_mode(settings, "list_files") == "deny":
            return
        workspace, path = candidate
        try:
            root = workspace.root
            if self._workspace(turn.conversation_id).root != root:
                return
            ancestor = next((parent for parent in path.parents if parent.is_relative_to(root) and parent.is_dir()), None)
            if ancestor is None:
                return
            args = {"path": workspace.public(ancestor)}
            if turn.plan is not None and turn.plan.route("list_files", args, workspace):
                return
        except (OSError, RuntimeError):
            return
        turn.checked_missing_read_folder = True
        if not turn.tool_signatures.get(tools.tool_call_signature("list_files", args)):
            self._raise_if_aborted(turn)
            self._call_first(turn, "list_files", args)

    @staticmethod
    def _repeated_missing_read(turn: Turn, name: str, args: dict[str, Any], workspace: Workspace) -> bool:
        if not turn.missing_reads or name not in ("read_file", "read_files"):
            return False
        paths = [args["path"]] if name == "read_file" else args["paths"]
        try:
            for path in paths:
                resolved = workspace.resolve(path)
                if resolved in turn.missing_reads and not resolved.exists():
                    return True
        except (SandboxError, OSError, RuntimeError):
            pass
        return False

    def _advance_plan(self, turn: Turn, finished: list[tuple[dict[str, Any], ToolResult, int]]) -> str:
        """Tick off the plan steps this round completed; the progress line ('' if none)."""
        if turn.plan is None:
            return ""
        advanced = False
        for item, result, _duration in finished:
            ok = result.ok and (result.meta or {}).get("count") != 0  # a search that found nothing
            ok = ok and not (result.meta or {}).get("syntax_error")
            ok = ok and (result.meta or {}).get("changed") is not False
            written = None
            if result.ok and item["name"] in plan.WRITE_TOOLS and (result.meta or {}).get("changed") is not False:
                written = plan.written_path(item["name"], item["args"], item["workspace"] or self._workspace(turn.conversation_id))
            if ok and item["name"] == "component" and item["args"].get("action") == "use":
                args = item["args"]
                kit = components.default_library().get(args["name"])
                if kit.kind != components.KIT:
                    continue
                workspace = item["workspace"] or self._workspace(turn.conversation_id)
                folder = workspace.resolve(args.get("path") or ".")
                for output in kit.output_paths(args.get("values") or {}):
                    path = folder / output
                    if path.is_file():
                        advanced = turn.plan.observe("write_file", {}, True, path) or advanced
            else:
                advanced = turn.plan.observe(item["name"], item["args"], ok, written) or advanced
        if not advanced:
            return ""
        if not turn.plan.remaining() and turn.plan_done_at is None:
            turn.plan_done_at = turn.search_rounds
        turn.emit("plan", {"steps": turn.plan.statuses()})
        return turn.plan.progress_line(turn.reply_text)

    def _anchor_searches(self, turn: Turn, item: dict[str, Any]) -> None:
        """Complete a search that points at the conversation ("how old is he") with what it is about."""
        if item["name"] not in ("web_search", "multi_search"):
            return
        try:
            earlier = [m for m in self.db.recent_messages(turn.conversation_id, limit=8)
                       if m.get("id") != turn.user_message_id and m.get("role") in ("user", "assistant")]
        except Exception:  # pragma: no cover - defensive
            return
        args = item["args"]
        if item["name"] == "web_search":
            fixed = research.anchor_query(args["query"], turn.message, earlier)
            changed = fixed != args["query"]
            item["args"] = {**args, "query": fixed}
        else:
            queries = [research.anchor_query(query, turn.message, earlier) for query in args["queries"]]
            changed = queries != args["queries"]
            fixed = "; ".join(queries)
            item["args"] = {**args, "queries": queries}
        if changed:
            item["notes"] = [*item["notes"], f"searched for \"{fixed}\" so the query names its subject"]

    @staticmethod
    def _check_command_directory(turn: Turn, workspace: Workspace, relative: Path) -> None:
        if turn.steering_received:
            raise ValueError("The request changed. Give run_command an explicit cwd.")
        try:
            root = workspace.root
            if str(root) != turn.safety.get("workspace"):
                raise ValueError("The workspace changed. Give run_command an explicit cwd.")
            directory = workspace.resolve(relative, must_exist=True)
            if directory == root / relative and directory.is_dir():
                return
        except (SandboxError, OSError, RuntimeError):
            pass
        raise ValueError("The named working directory must be an existing folder inside this workspace.")

    def _requested_command_cwd(self, turn: Turn, args: dict[str, Any]) -> str | None:
        command = args.get("command")
        if ("cwd" in args or not isinstance(command, str) or not 0 < len(command) <= 4000
                or command != command.strip() or any(char in command for char in "\r\n`")):
            return None
        directories = _command_directories(turn.message, command)
        if all(directory is None for directory in directories):
            return None
        relative_paths = set()
        for directory in directories:
            source = (directory or "").strip()
            quoted = len(source) >= 2 and source[0] in ("`", "'", '"') and source[-1] == source[0]
            value = source[1:-1] if quoted else source
            path = Path(value)
            if (not re.fullmatch(r"[A-Za-z0-9_./ -]+" if quoted else r"[A-Za-z0-9_./-]+", value)
                    or value != value.strip() or path.is_absolute() or ".." in path.parts):
                raise ValueError("The command's working directory is ambiguous or outside the workspace. Specify cwd.")
            relative_paths.add(path)
        if len(relative_paths) != 1:
            raise ValueError("The request names more than one working directory for this command. Specify cwd.")
        relative, = relative_paths
        self._check_command_directory(turn, self._workspace(turn.conversation_id), relative)
        return relative.as_posix()

    def _prepare_tool_call(
        self, turn: Turn, call: dict[str, Any], settings: dict[str, Any], *, cut_off: bool = False, native: bool = False,
        automatic_workspace: Path | None = None,
    ) -> dict[str, Any]:
        """Rescue, validate, safety-check and approve one call (no execution)."""
        rescued = toolcall.prepare_call(call, tools.TOOL_SPECS)
        name = rescued.name
        item: dict[str, Any] = {
            "id": rescued.id, "name": name, "args": rescued.args, "notes": rescued.notes,
            "result": None, "decision": None, "approved": False, "workspace": None, "location": "",
        }

        def refuse(content: str, preview: str) -> dict[str, Any]:
            item["result"] = ToolResult(ok=False, content=content, preview=preview)
            return item

        def refuse_shown(content: str, preview: str, risk: str) -> dict[str, Any]:  # refused before approval
            turn.emit("tool_call", {"id": item["id"], "name": name, "args": item["args"], "risk": risk,
                                    "requires_approval": False})
            return refuse(content, preview)

        def refuse_truncated(risk: str) -> dict[str, Any]:
            turn.truncated_writes += 1
            return refuse_shown(prompts.CUT_OFF_CALL, "Call cut off by the reply length limit", risk)

        # Stop a guessing loop: the tools that kept failing are paused. A tool that has not failed still runs:
        # on 16 Nov 2026 six guesses at a "component" named html paused the write_file that made the page.
        if turn.failure_streak >= FAILURE_PAUSE_AT and name in turn.failing_tools:
            return refuse(prompts.TOOLS_PAUSED.format(tools=", ".join(sorted(turn.failing_tools))),
                          "Tools paused after repeated failures")
        # A finished kit draws a fixed set of things. Asked for a kiwi walking to a tree, the 2D animation
        # kit drew bouncing balls and the turn called that done (16 Nov 2026): it runs only when called for.
        if name == "component" and isinstance(rescued.args, dict) and rescued.args.get("action") == "use":
            try:
                kit = components.default_library().get(str(rescued.args.get("name") or ""))
            except components.ComponentError:
                kit = None
            brief = turn.visual_brief
            request = brief.request if brief is not None and not brief.path and self._editing_visual(turn) else turn.message
            if (kit is not None and kit.kind == components.KIT and kit.finished
                    and not components.called_for(kit, request)):
                return refuse(prompts.KIT_DOES_NOT_FIT.format(name=kit.name, makes=kit.summary),
                              "This kit does not make what was asked")
        spec = tools.TOOL_SPECS.get(name)
        if rescued.damaged and spec is not None and not cut_off:  # a guess is never written, run or searched for
            # A read is the exception: stray characters after complete arguments only cost a look,
            # so it runs once it validates. Refusing every damaged call cost one failed chat three
            # identical read_file calls, and three of its sixteen tool rounds.
            intact_read = spec.risk == "read"
            if intact_read:
                try:
                    tools.validate_args(name, rescued.args)
                except ValueError:
                    intact_read = False
            if not intact_read:
                message = toolcall.correction(spec, prompts.DAMAGED_CALL.format(reason=rescued.damaged))
                return refuse_shown(message, message.splitlines()[0], "read")
        try:
            if rescued.error or spec is None:
                raise ValueError(rescued.error or f"unknown tool: {name}")
            if native and name == "run_command" and not cut_off and not rescued.damaged:
                cwd = self._requested_command_cwd(turn, rescued.args)
                if cwd is not None:
                    item["args"] = {**rescued.args, "cwd": cwd}
                    item["cwd_from_request"] = True
            item["args"] = tools.validate_args(name, item["args"])
            self._anchor_searches(turn, item)
        except ValueError as exc:
            if cut_off and spec is not None and spec.risk in ("write", "exec") and not (turn.text_calls and not rescued.damaged):
                # Arguments missing because the length limit cut the call: "new must be a string" would
                # have it send the same long call again (16 Nov 2026: twice, three minutes each).
                return refuse_truncated(spec.risk)
            # Small models fix calls far better when shown the exact valid usage.
            message = toolcall.correction(spec, str(exc)) if spec is not None else f"Error: {exc}"
            return refuse_shown(message, message.splitlines()[0], "read")
        if name == "delegate" and (model := _named_delegate(turn.message)):
            chosen = item["args"]["model"]
            if chosen and chosen != model:
                return refuse_shown(
                    f"Delegation is restricted to {model} by the user's request. "
                    "If that model is unavailable, report that to the user.",
                    f"Delegation restricted to {model}", spec.risk,
                )
            item["args"]["model"] = model  # An omitted model would otherwise trigger automatic selection.
        # Repaired JSON would save a truncated file. A call read out of the reply's text whose JSON closed
        # by itself is whole: the model wrote it and then ran on to the length limit, and refusing it cost
        # a chat its one right call. A call from the engine may have been closed by the engine, so it stays refused.
        whole = turn.text_calls and not rescued.damaged
        if cut_off and not whole and spec.risk in ("write", "exec"):
            return refuse_truncated(spec.risk)
        finished = self._touches_finished(turn, name, item["args"])
        if finished:
            return refuse_shown(prompts.KIT_FINISHED.format(files=finished), "Already finished", spec.risk)
        pacing = self._pacing_refusal(turn, name, item["args"])
        if pacing:
            return refuse_shown(pacing, pacing.split(":")[0], spec.risk)
        workspace, state = self._workspace(turn.conversation_id), turn.safety
        if item.get("cwd_from_request"):
            try:
                self._check_command_directory(turn, workspace, Path(item["args"]["cwd"]))
            except ValueError as exc:
                return refuse_shown(str(exc), "Working directory changed", spec.risk)
            workspace = Workspace(workspace.root)
        if automatic_workspace is not None and workspace.root != automatic_workspace:
            return refuse_shown("The workspace changed before the automatic check.", "Workspace changed", spec.risk)
        if automatic_workspace is not None and turn.steering_received:
            return refuse_shown("The user sent a new instruction before the automatic check.", "Steered", spec.risk)
        safe = safemode.gate(self.db, turn.conversation_id, name)
        if safe.refusal:  # a safe copy refuses some tools whatever the autonomy setting says
            return refuse_shown(f"Error: {safe.refusal}", safe.refusal, spec.risk)
        route = None if safe.active else turn.routes.get(item["id"]) or (
            turn.plan.route(name, item["args"], workspace) if turn.plan is not None else None)
        if automatic_workspace is not None and route is not None:
            return refuse_shown("The automatic check must stay in this workspace.", "Workspace changed", spec.risk)
        if route is not None:  # a file or folder the user named outside the workspace
            workspace, item["args"], item["location"] = route.workspace, route.args, route.shown
            turn.safety.setdefault("counters", {"writes": 0, "deletes": 0})  # shared by the copy below
            state = {**turn.safety, "workspace": str(workspace.root)}
        elif name in plan.ROUTED_TOOLS and isinstance(item["args"].get("path"), str):
            try:  # outside the workspace and not named by the user: refuse now, never ask for a call that cannot run
                resolved = workspace.resolve(item["args"]["path"])
                if automatic_workspace is not None and resolved != automatic_workspace / item["args"]["path"]:
                    return refuse_shown("The directory changed before the automatic check.", "Directory changed", spec.risk)
            except SandboxError as exc:
                return refuse_shown(f"Error: {exc}. {prompts.OUTSIDE_HINT}", str(exc), spec.risk)
        item["workspace"] = workspace
        current_settings = self._settings()
        decision = safety.decide(
            current_settings, name, item["args"], workspace=workspace, turn_state=state, risk=spec.risk
        )
        if automatic_workspace is not None and (
            current_settings.get("tool_profile") not in (None, "auto") or not current_settings.get("agent_enabled", True)
            or tools.permission_mode(current_settings, name) != "auto"
            or decision.mode != "auto"
        ):
            return refuse_shown("The automatic check requires Auto permission.", "Automatic check skipped", spec.risk)
        if (decision.mode != "deny" and route is None
                and self._repeated_missing_read(turn, name, item["args"], workspace)):
            stopped = refuse_shown(
                "This path is still missing. Use the observed workspace paths or report what could not be found.",
                "Repeated missing read stopped", spec.risk,
            )
            stopped["result"].meta["repeated_missing_read"] = True
            return stopped
        requires = decision.mode == "ask"
        if turn.scheduled and name == "schedule":  # whatever its permission: an unattended run never plans more of them
            return refuse_shown(
                "A scheduled run cannot change scheduled prompts. Answer the prompt itself.",
                "Schedules are not changed by a scheduled run", spec.risk,
            )
        if requires and turn.scheduled:
            return refuse_shown(
                "This scheduled run cannot ask for approval; say what you would have done.",
                "Approval unavailable in a scheduled run", spec.risk,
            )
        # "Allow in this chat" covers the same kind of step only, and never one that can destroy data.
        allowed_here = requires and decision.can_always and decision.allow_key in self._chat_allowed.get(
            turn.conversation_id, ()
        )
        if allowed_here:
            requires = False
            decision = replace(decision, mode="auto", reasons=(*decision.reasons, "allowed for this chat"))
        # The user sees where a routed call really goes, not its folder-relative path.
        shown_args = {**item["args"], "path": item["location"]} if item["location"] else item["args"]
        turn.emit(
            "tool_call",
            {
                "id": item["id"],
                "name": name,
                "args": shown_args,
                "risk": spec.risk,
                "requires_approval": requires,
                **decision.payload(),
            },
        )
        item["decision"] = decision
        if decision.mode == "deny":
            preview = "Tool disabled" if decision.source == "permission" else "Blocked by a safety check"
            return refuse(decision.denial_text(), preview)
        signature = tools.tool_call_signature(name, item["args"], conversation_id=turn.conversation_id)
        repo_scope = turn.repo_scope
        repo_read = (repo_scope is not None and (native or automatic_workspace is not None)
                     and name in ("read_file", "read_files") and str(workspace.root) == turn.safety.get("workspace"))
        if route is None and (repo_read or (native and name == "analyze_table")):
            paths = item["args"]["paths"] if name == "read_files" else [item["args"]["path"]]
            stamps = _file_stamps(workspace, paths)
            if stamps and (not repo_read or all(stamp[0].is_relative_to(repo_scope) for stamp in stamps)):
                item["repo_read"] = repo_read
                item["source_stamps"], item["source_paths"] = stamps, paths
                signature = f"{signature}:{turn.evidence_epoch}:{stamps!r}"
        item["signature"] = signature
        seen = turn.tool_signatures.get(signature, 0)
        turn.tool_signatures[signature] = seen + 1
        observed = turn.successful_evidence_calls.get((workspace.root, signature))
        stable = (observed is not None and not requires and not turn.steering_received
                  and not _REQUESTED_REPEAT.search(turn.message))
        stable_table_repeat = stable and name == "analyze_table" and bool(item.get("source_stamps"))
        stable_repo_repeat = stable and item.get("repo_read") and observed in turn.visible_repo_reads
        if stable_repo_repeat or stable_table_repeat or seen >= 2:
            message = ("Error: this exact tool call was already made twice this turn with the "
                       "same arguments. Use the earlier result, change the arguments, or move on.")
            if stable_repo_repeat:
                message = "This exact source read already succeeded and the source is unchanged. Use the earlier result."
            elif stable_table_repeat:
                message = "This exact table analysis already succeeded for the unchanged file. Use the earlier result."
            stopped = refuse(message, "Duplicate tool call stopped")
            if seen >= 2:
                stopped["result"].meta["duplicate_refused"] = True
            table_workflow = name == "analyze_table" or (name == "calculate" and "analyze_table" in turn.tools_ok)
            if table_workflow and observed:
                stopped["result"].meta["repeated_table_result"] = True
            if stable_repo_repeat:
                stopped["result"].meta["repeated_repo_read"] = True
            return stopped
        if requires:
            allow_key = decision.allow_key if decision.can_always else None
            if not self._request_approval(turn, name, spec.risk, shown_args, decision.payload(), allow_key=allow_key):
                return refuse("The user denied permission for this tool call. Do not retry it.", "Denied by user")
            item["approved"] = True
        elif allowed_here:
            item["approved"] = True  # the user's in-chat approval covers it (runs as an approved call)
        return item

    @staticmethod
    def _next_step(turn: Turn) -> str:
        """The plan's next open step as an instruction, for the act-now nudge."""
        left = turn.plan.remaining() if turn.plan is not None else []
        if left:
            return f"{left[0].index}. {left[0].short} → {left[0].hint()}."
        return "make the tool call you need, or answer the user directly."

    @staticmethod
    def _pacing_refusal(turn: Turn, name: str, args: dict[str, Any]) -> str:
        """Why a call should not run: a greeting needs no tools, and searching has a budget
        (near-repeats refused; after the plan's tool steps, one more round). '' to run it."""
        if plan.is_small_talk(turn.message):
            return prompts.SMALL_TALK_NO_TOOLS
        if plan.is_about_kiwibro(turn.message):
            return prompts.ABOUT_YOU_NO_TOOLS
        if name not in plan.SEARCH_TOOLS or not connectivity.online():
            return ""  # offline, the tool itself answers (the same words every time) and costs nothing
        limit = plan.SEARCH_ROUNDS_MAX
        if turn.plan_done_at is not None:
            limit = min(limit, turn.plan_done_at + plan.SEARCH_ROUNDS_AFTER_PLAN)
        if turn.search_rounds >= limit:
            return prompts.SEARCH_SPENT
        terms = plan.search_terms(name, args)
        earlier = plan.repeated(terms, turn.searches)
        if earlier is not None:
            return prompts.SEARCH_REPEATED.format(query=json.dumps(earlier[:120], ensure_ascii=False))
        query = " | ".join(map(str, args.get("queries") or [])) if name == "multi_search" else str(args.get("query") or "")
        turn.searches.append((terms, query))
        return ""

    def _folder(self, conversation_id: str | None = None) -> str:
        """The conversation's own folder when it has one, else the Settings workspace.

        A chat with a safe copy open works in the copy's work folder and nowhere else."""
        copy = safemode.copy_folder(self.db, conversation_id)
        if copy:
            return copy
        bound = workspaces.folder_for(self.db, conversation_id)
        return bound or str(self._settings().get("workspace") or config.default_workspace())

    def _prompt_folder(self, conversation_id: str | None = None) -> str:
        """The folder message 0 is written for. A chat that does not exist yet gets a temporary folder
        of its own once it starts (temp mode), so what is prefilled ahead of it is that chat's message 0."""
        if conversation_id is None and workspaces.mode(self._settings()) == "temp":
            return str(workspaces.temp_root() / "chat")
        return self._folder(conversation_id)

    def _workspace(self, conversation_id: str | None = None) -> Workspace:
        confined = safemode.workspace_for(self.db, conversation_id)
        return confined or Workspace(self._folder(conversation_id))

    def _library(self) -> library.Library:
        return library.get_library(self.data_dir / "library.db")

    def _record_tool_result(
        self, turn: Turn, call_id: str, name: str, result: ToolResult, duration_ms: int,
        arguments: dict[str, Any] | None = None, *, workspace: Workspace | None = None,
    ) -> None:
        meta = result.meta or {}
        artifacts = (preview.written_artifacts(workspace, name, arguments or {}, result.content or "")
                     if workspace is not None and result.ok and meta.get("changed") is not False else {})
        stored = self.db.add_message(
            turn.conversation_id,
            "tool",
            tools.shape_content(result.content or "", 8000),
            tool_call_id=call_id,
            tool_name=name,
            meta={"ok": result.ok, "duration_ms": duration_ms, **artifacts,
                  **({"note_id": result.meta["note_id"]} if name == "note" and result.meta and result.meta.get("note_id") else {})},
        )
        _keep(ledger.record_tool, self.db, turn.conversation_id, int((stored or {}).get("seq") or 0), name,
              arguments or {}, result.ok, result.content or "", result.meta)
        turn.emit(
            "tool_result",
            {
                "id": call_id,
                "name": name,
                "ok": result.ok,
                "duration_ms": duration_ms,
                "preview": (result.preview or result.content or "")[:400],
            },
        )

    def _request_approval(
        self,
        turn: Turn,
        name: str,
        risk: str,
        args: dict[str, Any],
        safety_info: dict[str, Any] | None = None,
        *,
        allow_key: str | None = "",
    ) -> bool:
        """Ask the user. ``allow_key`` is what "allow in this chat" would remember (None: the
        step can destroy data, so it is offered once only and the choice is never kept)."""
        approval_id = f"ap_{uuid.uuid4().hex}"
        approval = Approval(
            id=approval_id,
            conversation_id=turn.conversation_id,
            tool=name,
            args=args,
        )
        with self._approvals_guard:
            self._approvals[approval_id] = approval
        turn.approval_ids.append(approval_id)
        manual = self._settings().get("autonomy", config.DEFAULT_AUTONOMY) == "supervised"
        turn.emit(
            "approval",
            {
                "approval_id": approval_id,
                "tool": name,
                "args": args,
                "summary": tools.summary_for(name, args),
                "risk": risk,
                "timeout_s": int(config.APPROVAL_TIMEOUT_S),
                # What "always" means: Manual mode sets the tool's permission to auto; the
                # automatic modes allow this tool's risky steps for the rest of the chat.
                "always_scope": "tool" if manual else "chat",
                **(safety_info or {}),
            },
        )
        deadline = time.monotonic() + config.APPROVAL_TIMEOUT_S
        while not approval.event.wait(0.25):
            if turn.abort.is_set():
                with self._approvals_guard:
                    self._approvals.pop(approval_id, None)
                raise TurnAborted()
            if time.monotonic() >= deadline:
                break
        decision = approval.decision or "deny"
        with self._approvals_guard:
            self._approvals.pop(approval_id, None)
        if decision == "always" and allow_key is not None:
            if manual:
                try:
                    self.db.set_permission(name, "auto")
                except ValueError:  # pragma: no cover - defensive
                    log.warning("could not persist always permission for %s", name)
            else:
                self._chat_allowed.setdefault(turn.conversation_id, set()).add(allow_key or name)
        return decision in ("allow", "always")

    # --- finish paths ------------------------------------------------------

    def _raise_if_aborted(self, turn: Turn) -> None:
        if turn.abort.is_set():
            raise TurnAborted()

    def _finish_aborted(self, turn: Turn) -> None:
        try:
            if turn.partial_text or turn.partial_reasoning:
                message = self.db.add_message(
                    turn.conversation_id,
                    "assistant",
                    turn.partial_text,
                    reasoning=turn.partial_reasoning,
                    model=turn.model,
                    meta={"aborted": True},
                )
                turn.last_message_id = message["id"]
            self._insert_usage(turn, turn.model or "")
            turn.finish(
                "done",
                {
                    "message_id": turn.last_message_id or turn.user_message_id,
                    "aborted": True,
                    "model": turn.model,
                    "usage": self._usage_payload(turn),
                },
            )
        except Exception:  # pragma: no cover - best effort
            log.exception("failed to finish aborted turn")

    def _finish_error(self, turn: Turn, code: str, message: str) -> None:
        try:
            if turn.partial_text or turn.partial_reasoning:
                saved = self.db.add_message(
                    turn.conversation_id,
                    "assistant",
                    turn.partial_text,
                    reasoning=turn.partial_reasoning,
                    model=turn.model,
                    meta={"error": code},
                )
                turn.last_message_id = saved["id"]
            self._insert_usage(turn, turn.model or "")
            recoverable = code in ("connection", "timeout", "stream", "server", "no_model")
            turn.finish(
                "error",
                {"message": message, "code": code, "recoverable": recoverable},
            )
        except Exception:  # pragma: no cover - best effort
            log.exception("failed to finish error turn")

    # --- title -------------------------------------------------------------

    def _unanswered_repeat(self, turn: Turn) -> dict[str, Any] | None:
        """The chat's last message when it is this same user message, still unanswered.

        Retry (and re-sending after a failed or stopped turn) repeats the text; storing it
        again showed the model the request twice in a row and searched it twice."""
        last = self.db.recent_messages(turn.conversation_id, limit=1)
        if not last or last[0].get("role") != "user":
            return None
        message = last[0]
        if " ".join((message.get("content") or "").split()) != " ".join(turn.message.split()):
            return None
        stored = (message.get("meta") or {}).get("attachments") or []
        if [{k: v for k, v in item.items() if k != "seen"} for item in stored] != (turn.attachments or []):
            return None
        turn.attachments = stored  # already looked at: _see_attachments keeps the descriptions
        return message

    def _maybe_title(self, turn: Turn) -> None:
        """Deterministic title (no extra LLM call): from the first user message, and again
        from the first real request when the chat opened with small talk ("Hi")."""
        conversation = self.db.get_conversation(turn.conversation_id)
        if conversation is None or not conversation.get("title_auto"):
            return
        current = conversation.get("title") or "New chat"
        if current != "New chat":
            if not is_small_talk_title(current) or len(terms.content_words(turn.message)) < 3:
                return
        title = derive_title(turn.message)
        if not title or title == current or (current != "New chat" and is_small_talk_title(title)):
            return
        updated = self.db.update_conversation(turn.conversation_id, title=title, touch=False)
        if updated:
            turn.emit("title", {"id": turn.conversation_id, "title": title})

    def _start_memory_extraction(self, conversation_id: str, model: str | None) -> None:
        """Queue memory extraction for this chat. It runs in the background once no reply
        has streamed for ``memory_idle_s``: on a CPU-only machine an extraction running
        beside the next reply slowed its first token from 2.8 s to 8.4 s (measured), and
        could store a fact that reply had just changed."""
        if not model:
            return
        with self._extracting_guard:
            self._memory_queue[conversation_id] = model
            if self._memory_worker is None or not self._memory_worker.is_alive():
                self._memory_worker = threading.Thread(
                    target=self._memory_loop, name="kiwibro-memory", daemon=True
                )
                self._memory_worker.start()
        self._memory_wake.set()

    def _cancel_memory_extraction(self) -> None:
        with self._extracting_guard:
            for cancel in self._extracting.values():
                cancel.set()

    def _wait_until_idle(self) -> None:
        """Until no reply streams, none did for ``memory_idle_s`` and no warm-up runs."""
        while True:
            quiet = time.monotonic() - self._turn_activity_at
            warming = self.readiness is not None and self.readiness.status().get("phase") in ("loading", "warming")
            busy = bool(self.active_turns()) or warming
            if not busy and quiet >= self.memory_idle_s:
                return
            time.sleep(0.25 if busy else max(0.05, min(0.5, self.memory_idle_s - quiet)))

    def _memory_loop(self) -> None:
        while True:
            self._memory_wake.wait(30.0)
            self._memory_wake.clear()
            while True:
                self._wait_until_idle()
                with self._extracting_guard:
                    if not self._memory_queue:
                        break
                    conversation_id = next(iter(self._memory_queue))
                    model = self._memory_queue.pop(conversation_id)
                    cancel = self._extracting[conversation_id] = threading.Event()
                self._memory_extraction_worker(conversation_id, model, cancel)

    def _memory_extraction_worker(self, conversation_id: str, model: str, cancel: threading.Event) -> None:
        try:
            counts = self.memory.extract_and_apply(conversation_id, model, abort=cancel)
            if counts.get("cancelled"):
                with self._extracting_guard:  # a reply started: try again once it is over
                    self._memory_queue.setdefault(conversation_id, model)
                log.info("memory extraction for %s paused for a reply", conversation_id)
            else:
                log.info("memory extraction for %s: %s", conversation_id, counts)
        except Exception:  # never fail anything because of memory extraction
            log.warning("memory extraction worker failed", exc_info=True)
        finally:
            with self._extracting_guard:
                self._extracting.pop(conversation_id, None)
