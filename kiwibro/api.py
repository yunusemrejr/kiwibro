"""HTTP API and SSE endpoints, implementing docs/API.md."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from urllib.parse import quote

from flask import Blueprint, Response, current_app, jsonify, render_template, request, send_file
from werkzeug.exceptions import HTTPException

from . import config, connectivity, desktop, inference, media, preview, readings, routing, safemode, safecopy, safety, sense, terms, workspaces
from .agent import BusyError, ConversationNotFound
from .llm import LLMError
from .sandbox import SandboxError, Workspace
from .sense.helpers import INTENTS

log = logging.getLogger(__name__)

bp = Blueprint("api", __name__)


class ApiError(Exception):
    def __init__(self, code: str, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


def services():
    return current_app.extensions["kiwibro"]


NO_MIND = {"usable": False, "running": False, "pid": None,
           "little": {"available": False, "running": False, "pid": None, "port": None}}


def _mind(svc: Any) -> Any:
    """Kiwi Mind of this app's model client (None for a client that has none)."""
    maker = getattr(svc.llm, "mind", None)
    return maker() if callable(maker) else None


def error_body(code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message}}


# Settings that change the prompt prefix (message 0 or the tool list), or which model gets it: a change re-warms.
PREFIX_SETTINGS = frozenset({
    "helper_leads", "simple_mode", "kiwimind_enabled", "user_name", "workspace", "agent_enabled", "tool_profile", "reasoning",
    "autonomy", "direct_runtime", "direct_models_dir", "direct_threads", "direct_gpu",
})
# Settings that change how the engine launches llama.cpp: running servers restart.
DIRECT_LAUNCH_SETTINGS = frozenset({"direct_runtime", "direct_models_dir", "direct_threads", "direct_gpu"})


def public_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Settings for the browser (keys an older version stored are left out)."""
    return {key: value for key, value in settings.items() if key not in config.RETIRED_SETTINGS}


def _prepare_model(svc: Any, model: str | None = None, *, conversation_id: str | None = None) -> dict[str, Any]:
    """Load + warm the model in the background (never blocks the request)."""
    try:
        return svc.agent.readiness.request(model, conversation_id)
    except Exception:  # readiness is an optimisation; requests never fail over it
        log.warning("could not queue model readiness", exc_info=True)
        return svc.agent.readiness.status()


def _json_body() -> dict[str, Any]:
    max_length = current_app.config.get("MAX_CONTENT_LENGTH")
    length = request.content_length
    if max_length and length and length > max_length:
        raise ApiError("too_large", "Request body is too large.", 413)
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ApiError("bad_request", "A JSON object body is required.", 400)
    return data


def _conversation_full(conversation: dict[str, Any], *, with_messages: bool = False) -> dict[str, Any]:
    summary = conversation.get("summary") or ""
    view: dict[str, Any] = {
        "id": conversation["id"],
        "title": conversation["title"],
        "model": conversation["model"],
        "pinned": conversation["pinned"],
        "title_auto": conversation["title_auto"],
        "created_at": conversation["created_at"],
        "updated_at": conversation["updated_at"],
        "summary": summary or None,
        "summary_through_seq": conversation["summary_through_seq"],
        "workspace": conversation.get("workspace"),
        "compacted": bool(summary),
        "private": bool(conversation.get("private")),
    }
    if with_messages:
        view["messages"] = []
    return view


def _conversation_list_item(conversation: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": conversation["id"],
        "title": conversation["title"],
        "model": conversation["model"],
        "pinned": conversation["pinned"],
        "private": bool(conversation.get("private")),
        "message_count": conversation.get("message_count", 0),
        "preview": conversation.get("preview") if not conversation.get("private") else None,
        "created_at": conversation["created_at"],
        "updated_at": conversation["updated_at"],
    }


def _memory_view(memory: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": memory["id"],
        "kind": memory["kind"],
        "content": memory["content"],
        "pinned": memory["pinned"],
        "confidence": memory["confidence"],
        # you | chat | learned (None: saved by an older version); the chat it came from.
        "origin": memory.get("origin"),
        "source_conversation_id": memory.get("source_conversation_id"),
        "created_at": memory["created_at"],
        "updated_at": memory["updated_at"],
        "last_used_at": memory["last_used_at"],
    }


def _note_view(note: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": note["id"],
        "title": note["title"],
        "body": note["body"],
        "tags": note["tags"],
        "pinned": note["pinned"],
        "origin": note["origin"],
        "source_conversation_id": note["source_conversation_id"],
        "created_at": note["created_at"],
        "updated_at": note["updated_at"],
    }


def _current_model(models: list[dict[str, Any]] | None) -> str | None:
    svc = services()
    chosen = svc.settings_provider().get("model")
    mind = _mind(svc)
    if chosen == "none" and mind is not None and mind.usable():
        return chosen  # Kiwi Mind alone: no helper model is in use
    if models:
        return svc.llm.pick_model(models)
    return chosen


# --- health & bootstrap -----------------------------------------------------


def _runtime_status(svc: Any) -> dict[str, Any]:
    """Which code this process runs, and whether it may be restarted (launcher + UI)."""
    agent = svc.agent
    status: dict[str, Any] = {
        "version": config.VERSION,
        "started_at": config.STARTED_AT,
        "pid": os.getpid(),
        "busy": agent.active_turns() > 0 or bool(getattr(agent, "_extracting", None)),
        "code_version": None,
        "ui_version": None,
        "update_pending": False,
    }
    updater = current_app.extensions.get("kiwibro_updater")
    if updater is not None:
        status.update(updater.status())
    return status


def _window_seen() -> None:
    presence = current_app.extensions.get("kiwibro_presence")
    if presence is not None:
        presence.seen()


@bp.get("/api/sense/status")
def sense_status() -> Response:
    reader = sense.shared()
    memory = services().memory
    return jsonify({"sense": {"available": reader is not None, "engine": reader.engine if reader else None},
                    "adaptive": readings.brain().snapshot(),
                    "hybrid_retrieval": {"available": callable(getattr(memory, "retrieve_with_trace", None))}})


@bp.post("/api/sense/analyze")
def sense_analyze() -> Response:
    data = _json_body()
    text = data.get("text")
    if not isinstance(text, str) or len(text) > 16000:
        raise ApiError("bad_request", "text must be a string of at most 16000 characters.", 400)
    reader = sense.shared()
    raw = reader.head_text("Hmsg", sense.normalize(text)) if reader else None
    probs = dict(zip(INTENTS, sense.softmax(raw[:len(INTENTS)]))) if raw else {}
    intent, confidence, margin, entropy = sense.calibrate_probs(probs)
    detail = {"intent": intent, "confidence": confidence, "entropy": entropy}
    estimate = inference.adaptive_budget(text, sense_reading={"intent": intent, "sure": {"intent": confidence}})
    language = readings.language(text)
    # Search is read-only: draft analysis must not mark memories as used.
    words = list(terms.key_terms(text))[:4]
    matches = services().db.search_memories(" ".join(words), 12) if words else []
    return jsonify({"intent": detail.get("intent"), "confidence": detail.get("confidence", 0.0),
                    "entropy": detail.get("entropy", 0.0), "language": getattr(language, "code", "en"),
                    "complexity": estimate["score"], "budget": estimate["budget"],
                    "memory_matches": len(matches)})


@bp.get("/api/version")
def version() -> Response:
    """Cheap poll (no model call): open windows reload when ``code_version`` changes."""
    _window_seen()
    return jsonify({"ok": True, **_runtime_status(services())})


@bp.post("/api/window/closing")
def window_closing() -> Response:
    """Sent on pagehide, usually as a beacon: no body or JSON is read."""
    presence = current_app.extensions.get("kiwibro_presence")
    if presence is not None:
        presence.closing()
    return jsonify({"ok": True})


@bp.get("/health")
def health() -> Response:
    svc = services()
    mind = _mind(svc)
    settings = svc.settings_provider()
    ok, models, error = svc.llm.models_status()
    payload: dict[str, Any] = {
        "ok": True,
        **_runtime_status(svc),
        "engine_ok": ok,
        "engine": svc.llm.engine_mode(),
        "online": connectivity.state()["online"],
        "model": _current_model(models) if ok else settings.get("model"),
        "mind": mind.health() if mind else NO_MIND,
    }
    if error:
        payload["engine_error"] = error
    return jsonify(payload)


@bp.get("/api/bootstrap")
def bootstrap() -> Response:
    _window_seen()
    svc = services()
    settings = svc.settings_provider()
    ok, models, error = svc.llm.models_status()
    mind = _mind(svc)
    can_prepare = (ok and bool(models)) or (mind is not None and mind.native_mode and mind.usable())
    payload: dict[str, Any] = {
        "health": {
            "ok": True,
            **_runtime_status(svc),
            "engine_ok": ok,
            "engine": svc.llm.engine_mode(),
        },
        "settings": public_settings(settings),
        "models": models if ok else [],
        "current_model": _current_model(models) if ok else settings.get("model"),
        "readiness": _prepare_model(svc) if can_prepare else svc.agent.readiness.status(),
        "conversations": [_conversation_list_item(c) for c in svc.db.list_conversations()],
        "memories_count": svc.db.count_memories(),
        "notes_count": svc.db.count_notes(),
        "workspace": settings.get("workspace"),
    }
    if error:
        payload["health"]["engine_error"] = error
    return jsonify(payload)


# --- models -----------------------------------------------------------------


@bp.get("/api/models")
def list_models() -> Response:
    svc = services()
    ok, models, error = svc.llm.models_status(force=request.args.get("refresh") == "1")
    payload: dict[str, Any] = {
        "ok": True,
        "engine_ok": ok,
        "current": _current_model(models) if ok else svc.settings_provider().get("model"),
        "models": [
            {**m, "context_choices": routing.context_choices(m)} if m.get("state") == "loaded" else m
            for m in models
        ] if ok else [],
        "readiness": svc.agent.readiness.status(),
    }
    if error:
        payload["engine_error"] = error
    return jsonify(payload)


@bp.get("/api/engine")
def engine_status() -> Response:
    """What the engine found (llama.cpp build, model folders) and which servers it runs."""
    svc = services()
    return jsonify({"ok": True, "engine": svc.llm.engine_mode(), "direct": svc.llm.direct_engine().status()})


@bp.post("/api/engine/stop")
def engine_stop() -> Response:
    """Stop the engine's llama.cpp servers (frees their memory; the next message restarts one)."""
    svc = services()
    if svc.agent.active_turns():
        raise ApiError("busy", "Wait for the current reply to finish.", 409)
    svc.llm.stop_direct()
    svc.agent.readiness.invalidate()
    return jsonify({"ok": True, "direct": svc.llm.direct_engine().status()})


@bp.get("/api/models/ready")
def model_readiness() -> Response:
    """Loading / warm-up state of the selected model (the header polls it while busy)."""
    return jsonify({"ok": True, "readiness": services().agent.readiness.status()})


@bp.post("/api/models/select")
def select_model() -> Response:
    svc = services()
    data = _json_body()
    model_id = data.get("id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ApiError("bad_request", "id is required", 400)
    model_id = model_id.strip()
    mind = _mind(svc)
    if model_id == "none" and mind is not None and not mind.user_enabled() and mind.describe().get("installed"):
        svc.db.set_setting("kiwimind_enabled", True)
    mind_usable = mind is not None and mind.usable()
    if model_id == "none" and mind_usable:  # Kiwi Mind alone, no helper model
        from .mind import KIWIMIND

        svc.db.set_setting("model", model_id)
        svc.agent.readiness.cancel_and_release(keep={KIWIMIND}, model=KIWIMIND, preserve_current=True)
        readiness_state = _prepare_model(svc)
        return jsonify({"ok": True, "current": model_id, "readiness": readiness_state})
    ok, models, _error = svc.llm.models_status(force=True)
    matched = next((model for model in models if model["id"] == model_id), None) if ok else None
    if ok and matched is None:
        raise ApiError("unknown_model", f"Unknown model: {model_id}", 400)
    svc.db.set_setting("model", model_id)
    if mind_usable and not svc.settings_provider().get("helper_leads"):
        # Kiwi Mind leads the chat: keep Kiwi Mind's readiness intact and keep the
        # fallback helper on-demand so picking one does not stall the GPU until needed.
        from .mind import KIWIMIND

        keep = {KIWIMIND, model_id}
        if matched and matched.get("key"):
            keep.add(str(matched["key"]))
        readiness_state = svc.agent.readiness.cancel_and_release(keep=keep, model=model_id, preserve_current=True)
        return jsonify({"ok": True, "current": model_id, "readiness": readiness_state})
    return jsonify({"ok": True, "current": model_id, "readiness": _prepare_model(svc, model_id)})


@bp.get("/api/mind")
def mind_status() -> Response:
    mind = _mind(services())
    if mind is None:
        raise ApiError("not_found", "Kiwi Mind is not part of this build.", 404)
    return jsonify(mind.describe())


def _mind_download_pack() -> Any:
    mind = _mind(services())
    if mind is None:
        raise ApiError("not_found", "Kiwi Mind is not part of this build.", 404)
    pack = mind.download_pack(request.args.get("target", "primary"))
    if pack is None:
        raise ApiError("invalid_target", "Unknown Kiwi Mind download target.")
    return pack


@bp.post("/api/mind/download")
def mind_download() -> Response:
    return jsonify({"ok": True, "download": _mind_download_pack().start_download()})


@bp.post("/api/mind/download/cancel")
def mind_download_cancel() -> Response:
    pack = _mind_download_pack()
    return jsonify({"ok": pack.cancel_download(), "download": pack.download_state()})


@bp.post("/api/models/context")
def resize_model_context() -> Response:
    """Reload the selected loaded model with a larger context window (long chats)."""
    svc = services()
    data = _json_body()
    model_id, size = data.get("id"), data.get("context_length")
    if not isinstance(model_id, str) or isinstance(size, bool) or not isinstance(size, int):
        raise ApiError("bad_request", "id and context_length are required", 400)
    ok, models, error = svc.llm.models_status(force=True)
    model = next((m for m in models if m["id"] == model_id), None) if ok else None
    if model is None or model.get("state") != "loaded":
        raise ApiError("unknown_model", error or f"{model_id} is not loaded.", 400)
    if size not in routing.context_choices(model):
        raise ApiError("bad_request", "That context length is not available for this model.", 400)
    if svc.agent.active_turns():
        raise ApiError("busy", "Wait for the current reply to finish.", 409)
    try:
        current = routing.reload_with_context(svc.llm, model, size)
    except LLMError as exc:
        raise ApiError(exc.kind, exc.message, 409 if exc.kind == "no_memory" else 502) from exc
    svc.db.set_setting("model", current)
    svc.agent.readiness.invalidate()
    return jsonify({"ok": True, "current": current, "context_length": size, "readiness": _prepare_model(svc, current)})


# --- conversations ----------------------------------------------------------


@bp.get("/api/conversations")
def list_conversations() -> Response:
    svc = services()
    return jsonify(
        {"ok": True, "conversations": [_conversation_list_item(c) for c in svc.db.list_conversations()]}
    )


@bp.get("/api/conversations/search")
def search_conversations() -> Response:
    """Chats whose messages mention the query (the sidebar filter also matches titles)."""
    query = (request.args.get("q") or "").strip()[:200]
    if len(query) < 2:
        return jsonify({"ok": True, "matches": []})
    return jsonify({"ok": True, "matches": services().db.search_conversations(query)})


@bp.get("/api/exchanges")
def find_exchanges() -> Response:
    db = services().db
    query = request.args.get("q", "").strip()
    role = request.args.get("role", "")
    cid = request.args.get("conversation_id") or None
    if len(query) > 200 or role not in ("", "user", "assistant"):
        raise ApiError("bad_request", "Invalid search text or role.", 400)
    if cid and not db.get_conversation(cid):
        raise ApiError("not_found", "Conversation not found.", 404)
    before = request.args.get("before_seq")
    if before is not None and (query or not cid):
        raise ApiError("bad_request", "Only the chat outline accepts a cursor.", 400)
    rows = db.find_exchanges(query, conversation_id=cid, role=role, limit=41,
                             before_seq=_positive_seq(before) if before is not None else None)
    return jsonify({"ok": True, "matches": rows[:40], "has_more": len(rows) > 40})


def _positive_seq(raw: str) -> int:
    if not raw.isascii() or not raw.isdigit() or len(raw) > 18 or int(raw) < 1:
        raise ApiError("bad_request", "Expected a positive message number.", 400)
    return int(raw)


@bp.post("/api/conversations")
def create_conversation() -> Response:
    svc = services()
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        raise ApiError("bad_request", "A JSON object body is required.", 400)
    title = data.get("title")
    if title is not None:
        if not isinstance(title, str) or not title.strip():
            raise ApiError("bad_request", "title must be a non-empty string", 400)
        if len(title) > 200:
            raise ApiError("bad_request", "title is too long", 400)
        title = title.strip()
    else:
        title = "New chat"
    model = data.get("model")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise ApiError("bad_request", "model must be a non-empty string", 400)
    private = data.get("private", False)
    if not isinstance(private, bool):
        raise ApiError("bad_request", "private must be a boolean", 400)
    folder = data.get("workspace")
    if folder is not None and not isinstance(folder, str):
        raise ApiError("bad_request", "workspace must be a folder path", 400)
    try:
        conversation = workspaces.create_conversation(
            svc.db, svc.settings_provider(), title=title, model=model or svc.settings_provider().get("model"),
            private=private, workspace=folder,
        )
    except ValueError as exc:
        raise ApiError("bad_request", str(exc), 400) from None
    view = _conversation_full(conversation)
    view["summary"] = None
    view["messages"] = []
    return jsonify(view), 201


def _page_params() -> tuple[int | None, int | None]:
    """Opt-in keyset pagination for long conversations (?limit=&before_seq=)."""
    raw_limit = request.args.get("limit")
    raw_before = request.args.get("before_seq")
    limit: int | None = None
    before: int | None = None
    if raw_limit is not None:
        try:
            limit = int(raw_limit)
        except ValueError:
            raise ApiError("bad_request", "limit must be an integer", 400) from None
        if not 1 <= limit <= 500:
            raise ApiError("bad_request", "limit must be between 1 and 500", 400)
    if raw_before is not None:
        try:
            before = int(raw_before)
        except ValueError:
            raise ApiError("bad_request", "before_seq must be an integer", 400) from None
        if before < 1:
            raise ApiError("bad_request", "before_seq must be positive", 400)
    return limit, before


@bp.get("/api/conversations/<conversation_id>")
def get_conversation(conversation_id: str) -> Response:
    svc = services()
    conversation = svc.db.get_conversation(conversation_id)
    if conversation is None:
        raise ApiError("not_found", "Conversation not found.", 404)
    limit, before_seq = _page_params()
    page: dict[str, Any] = {}
    window = request.args.get("window")
    if window is not None:
        if limit is not None or before_seq is not None:
            raise ApiError("bad_request", "Use either a turn window or message pagination.", 400)
        before = window.startswith("before.")
        anchor = None if window == "latest" else _positive_seq(window.removeprefix("before."))
        try:
            messages, page = svc.db.turn_window(conversation_id, anchor, before=before)
        except LookupError as exc:
            raise ApiError("not_found", str(exc), 404) from None
        estimate_messages = None if page["newer"] else messages
    elif limit is None:
        messages = svc.db.list_messages(conversation_id)
        estimate_messages = messages
    else:
        messages, has_more = svc.db.list_messages_page(
            conversation_id, before_seq=before_seq, limit=limit
        )
        page = {
            "has_more": has_more,
            "oldest_seq": messages[0]["seq"] if messages else None,
        }
        estimate_messages = None  # estimate from the summary window, not the page
    busy = svc.agent.is_busy(conversation_id)
    # ?warm=0 reads a chat without prefilling it (an export is not a next turn).
    if window in (None, "latest") and before_seq is None and not busy and request.args.get("warm") != "0":
        _prepare_model(svc, conversation_id=conversation_id)  # the next turn re-reads this history
    model = conversation.get("model") or svc.settings_provider().get("model")
    context = (
        svc.context.estimate_conversation(
            conversation_id, model or "", conversation=conversation, db_messages=estimate_messages, paged=window is not None
        )
        if model
        else {"used": 0, "budget": 30720, "percent": 0}
    )
    return jsonify(
        {
            "ok": True,
            **({"page": page} if page else {}),
            "conversation": _conversation_full(conversation),
            "messages": [
                {
                    "id": message["id"],
                    "seq": message["seq"],
                    "role": message["role"],
                    "content": message["content"],
                    "reasoning": message["reasoning"],
                    "tool_calls": message["tool_calls"],
                    "tool_call_id": message["tool_call_id"],
                    "tool_name": message["tool_name"],
                    "model": message["model"],
                    "created_at": message["created_at"],
                    "meta": message["meta"],
                }
                for message in messages
            ],
            "context": context,
            "busy": busy,
        }
    )


@bp.patch("/api/conversations/<conversation_id>")
def patch_conversation(conversation_id: str) -> Response:
    svc = services()
    conversation = svc.db.get_conversation(conversation_id)
    if conversation is None:
        raise ApiError("not_found", "Conversation not found.", 404)
    data = _json_body()
    fields: dict[str, Any] = {}
    if "title" in data:
        title = data["title"]
        if not isinstance(title, str) or not title.strip():
            raise ApiError("bad_request", "title must be a non-empty string", 400)
        if len(title) > 200:
            raise ApiError("bad_request", "title is too long", 400)
        fields["title"] = title.strip()
        fields["title_auto"] = False
    if "pinned" in data:
        if not isinstance(data["pinned"], bool):
            raise ApiError("bad_request", "pinned must be a boolean", 400)
        fields["pinned"] = data["pinned"]
    if "private" in data:
        if not isinstance(data["private"], bool):
            raise ApiError("bad_request", "private must be a boolean", 400)
        fields["private"] = data["private"]
    if not fields:
        raise ApiError("bad_request", "nothing to update", 400)
    updated = svc.db.update_conversation(conversation_id, **fields)
    return jsonify({"ok": True, "conversation": _conversation_full(updated or conversation)})


@bp.delete("/api/conversations/<conversation_id>")
def delete_conversation(conversation_id: str) -> Response:
    svc = services()
    if svc.db.get_conversation(conversation_id) is None:
        raise ApiError("not_found", "Conversation not found.", 404)
    svc.agent.stop(conversation_id)
    if not svc.db.delete_conversation(conversation_id):
        raise ApiError("not_found", "Conversation not found.", 404)
    return jsonify({"ok": True})


@bp.post("/api/conversations/<conversation_id>/clear")
def clear_conversation(conversation_id: str) -> Response:
    svc = services()
    conversation = svc.db.clear_conversation(conversation_id)
    if conversation is None:
        raise ApiError("not_found", "Conversation not found.", 404)
    return jsonify({"ok": True, "conversation": _conversation_full(conversation)})


@bp.post("/api/conversations/<conversation_id>/fork")
def fork_conversation(conversation_id: str) -> Response:
    svc = services()
    conv = svc.db.get_conversation(conversation_id)
    if conv is None:
        raise ApiError("not_found", "Conversation not found.", 404)
    data = request.get_json(silent=True)
    through_seq = (data if isinstance(data, dict) else {}).get("seq")
    if through_seq is not None and (
        isinstance(through_seq, bool) or not isinstance(through_seq, int) or through_seq < 0
    ):
        raise ApiError("bad_request", "seq must be a non-negative integer.", 400)
    reply_id = data.get("reply_id") if isinstance(data, dict) else None
    if reply_id is not None and (through_seq is not None or not isinstance(reply_id, str) or not reply_id):
        raise ApiError("bad_request", "Choose a single reply or sequence.", 400)
    try:
        new_conv = svc.db.fork_conversation(conversation_id, through_seq=through_seq, reply_id=reply_id)
    except ValueError as exc:
        raise ApiError("bad_request", str(exc), 400) from None
    if new_conv is None:
        raise ApiError("not_found", "Conversation not found.", 404)
    if not new_conv.get("model"):
        model = svc.settings_provider().get("model")
        if model:
            new_conv = svc.db.update_conversation(new_conv["id"], touch=False, model=model) or new_conv
    return jsonify({"ok": True, "conversation": _conversation_full(new_conv)}), 201


@bp.post("/api/conversations/<conversation_id>/compact")
def compact_conversation(conversation_id: str) -> Response:
    svc = services()
    conv = svc.db.get_conversation(conversation_id)
    if conv is None:
        raise ApiError("not_found", "Conversation not found.", 404)
    model = conv.get("model") or svc.settings_provider().get("model") or ""
    ok = False
    if hasattr(svc.context, "recover_aggressive"):
        try:
            ok = svc.context.recover_aggressive(conversation_id, model)
        except Exception:
            ok = False
    if not ok and hasattr(svc.context, "hard_recover"):
        try:
            ok = svc.context.hard_recover(conversation_id)
        except Exception:
            ok = False
    updated = svc.db.get_conversation(conversation_id) or conv
    return jsonify({"ok": True, "conversation": _conversation_full(updated), "compacted": bool(ok)})



# --- chat -------------------------------------------------------------------


@bp.post("/api/chat")
def chat() -> Response:
    svc = services()
    data = _json_body()
    message = data.get("message")
    attachments = _chat_attachments(svc, data.get("attachments"), data.get("conversation_id"))
    if not isinstance(message, str) or not (message.strip() or attachments):
        raise ApiError("bad_request", "message is required", 400)
    if not message.strip():  # attachments alone: name them, like a caption
        message = ", ".join(item["name"] for item in attachments)
    if len(message) > config.MAX_MESSAGE_CHARS:
        raise ApiError("message_too_long", "message is too long", 400)
    conversation_id = data.get("conversation_id")
    if conversation_id is not None and not isinstance(conversation_id, str):
        raise ApiError("bad_request", "conversation_id must be a string", 400)
    model = data.get("model")
    if model is not None:
        if not isinstance(model, str) or not model.strip():
            raise ApiError("bad_request", "model must be a non-empty string", 400)
        model = model.strip()
    private = data.get("private", False)  # a new chat only; an open chat changes it with PATCH
    if not isinstance(private, bool):
        raise ApiError("bad_request", "private must be a boolean", 400)
    try:
        turn = svc.agent.start_chat(conversation_id or None, message, model, attachments=attachments, private=private)
    except ConversationNotFound:
        raise ApiError("not_found", "Conversation not found.", 404) from None
    except BusyError:
        raise ApiError("busy", "A reply is already being generated for this chat.", 409) from None
    response = Response(svc.agent.event_stream(turn), mimetype="text/event-stream")
    response.headers["Cache-Control"] = "no-cache"
    response.headers["X-Accel-Buffering"] = "no"
    response.headers["Connection"] = "keep-alive"
    return response


def _chat_attachments(svc: Any, raw: Any, conversation_id: Any) -> list[dict[str, Any]]:
    """Attachments named in a chat request, re-derived from the files (never trusted as sent)."""
    if raw in (None, []):
        return []
    if not isinstance(raw, list) or len(raw) > media.MAX_ATTACHMENTS:
        raise ApiError("bad_request", f"attachments must be a list of at most {media.MAX_ATTACHMENTS}", 400)
    _, workspace = _chat_workspace(svc, conversation_id)
    result = []
    for item in raw:
        path = item.get("path") if isinstance(item, dict) else None
        if not isinstance(path, str) or not path.startswith(f"{media.ATTACHMENTS_DIR}/"):
            raise ApiError("bad_request", "each attachment needs the path returned by /api/attachments", 400)
        try:
            resolved = workspace.resolve(path, must_exist=True)
        except SandboxError as exc:
            raise ApiError("bad_attachment", str(exc), 400) from None
        name = item.get("name") if isinstance(item.get("name"), str) else resolved.name
        result.append({
            "path": workspace.public(resolved),
            "name": name.strip()[:120] or resolved.name,
            "kind": media.media_kind(resolved),
            "size": resolved.stat().st_size,
        })
    return result


@bp.post("/api/attachments")
def upload_attachment() -> Response:
    """Store one file the user attached, inside the chat's folder (form field conversation_id; none: the Settings folder) so every tool can reach it."""
    svc = services()
    request.max_content_length = media.MAX_ATTACHMENT_BYTES + 64 * 1024  # this route only
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        raise ApiError("bad_request", "Send the file as the multipart field 'file'.", 400)
    try:
        _, workspace = _chat_workspace(svc, request.form.get("conversation_id"))
        attachment = media.save_attachment(workspace.root, upload.filename, upload.read())
    except ValueError as exc:
        raise ApiError("bad_attachment", str(exc), 400) from None
    except OSError as exc:
        raise ApiError("storage", f"Could not store the file: {exc.strerror or exc}", 500) from None
    return jsonify({"ok": True, "attachment": attachment})


@bp.post("/api/chat/stop")
def stop_chat() -> Response:
    svc = services()
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        raise ApiError("bad_request", "A JSON object body is required.", 400)
    conversation_id = data.get("conversation_id")
    if not isinstance(conversation_id, str) or not conversation_id:
        raise ApiError("bad_request", "conversation_id is required", 400)
    svc.agent.stop(conversation_id)
    return jsonify({"ok": True})


@bp.post("/api/chat/steer")
def steer_chat() -> Response:
    """Queue a steering note into a running turn (applied at the next round)."""
    svc = services()
    data = _json_body()
    conversation_id = data.get("conversation_id")
    if not isinstance(conversation_id, str) or not conversation_id:
        raise ApiError("bad_request", "conversation_id is required", 400)
    message = data.get("message")
    if not isinstance(message, str) or not message.strip():
        raise ApiError("bad_request", "message is required", 400)
    if len(message) > config.MAX_MESSAGE_CHARS:
        raise ApiError("message_too_long", "message is too long", 400)
    if svc.db.get_conversation(conversation_id) is None:
        raise ApiError("not_found", "Conversation not found.", 404)
    queued = svc.agent.steer(conversation_id, message)
    if not queued:
        raise ApiError("not_busy", "No reply is being generated for this chat.", 409)
    return jsonify({"ok": True, "queued": True})


@bp.get("/api/turns")
def get_turns() -> Response:
    svc = services()
    return jsonify({
        "ok": True,
        "active_count": svc.agent.active_turns(),
        "conversations": list(svc.agent._turns.keys()),
    })


@bp.post("/api/approvals/<approval_id>")
def resolve_approval(approval_id: str) -> Response:
    svc = services()
    data = _json_body()
    decision = data.get("decision")
    if decision not in ("allow", "always", "deny"):
        raise ApiError("bad_request", "decision must be allow, always or deny", 400)
    resolved = svc.agent.resolve_approval(approval_id, decision)
    if resolved is None:
        raise ApiError("not_found", "Approval not found or already expired.", 404)
    return jsonify({"ok": True, "decision": resolved})


# --- memories ---------------------------------------------------------------


@bp.get("/api/memories")
def list_memories() -> Response:
    svc = services()
    query = request.args.get("q") or None
    kind = request.args.get("kind") or None
    if kind is not None and kind not in config.MEMORY_KINDS:
        raise ApiError("bad_request", f"unknown memory kind: {kind}", 400)
    memories = svc.db.list_memories(query=query, kind=kind)
    total = svc.db.count_memories(kind=kind, query=query)
    return jsonify({"ok": True, "memories": [_memory_view(m) for m in memories], "total": total})


@bp.post("/api/memories")
def create_memory() -> Response:
    svc = services()
    data = _json_body()
    content = data.get("content")
    kind = data.get("kind") or "fact"
    try:
        memory = svc.memory.remember(content, kind)
    except ValueError as exc:
        raise ApiError("bad_request", str(exc), 400) from None
    return jsonify({"ok": True, "memory": _memory_view(memory)})


@bp.patch("/api/memories/<memory_id>")
def patch_memory(memory_id: str) -> Response:
    svc = services()
    if svc.db.get_memory(memory_id) is None:
        raise ApiError("not_found", "Memory not found.", 404)
    data = _json_body()
    try:
        memory = svc.memory.update(
            memory_id,
            content=data.get("content"),
            kind=data.get("kind"),
            pinned=data.get("pinned"),
        )
    except ValueError as exc:
        raise ApiError("bad_request", str(exc), 400) from None
    if memory is None:
        raise ApiError("not_found", "Memory not found.", 404)
    return jsonify({"ok": True, "memory": _memory_view(memory)})


@bp.delete("/api/memories/<memory_id>")
def delete_memory(memory_id: str) -> Response:
    svc = services()
    if not svc.db.delete_memory(memory_id):
        raise ApiError("not_found", "Memory not found.", 404)
    return jsonify({"ok": True})


@bp.delete("/api/memories")
def delete_all_memories() -> Response:
    svc = services()
    deleted = svc.db.delete_all_memories()
    return jsonify({"ok": True, "deleted": deleted})


# --- notes ------------------------------------------------------------------


@bp.get("/api/notes")
def list_notes() -> Response:
    svc = services()
    query = (request.args.get("q") or "").strip() or None
    tag = (request.args.get("tag") or "").strip() or None
    notes = svc.db.list_notes(query=query, tag=tag)
    total = svc.db.count_notes(query=query, tag=tag)
    tags = [{"tag": name, "count": count} for name, count in svc.db.note_tags()]
    return jsonify({"ok": True, "notes": [_note_view(n) for n in notes], "total": total, "tags": tags})


@bp.post("/api/notes")
def create_note() -> Response:
    svc = services()
    data = _json_body()
    try:
        note = svc.notes.save(data.get("body"), data.get("title"), data.get("tags"))
    except ValueError as exc:
        raise ApiError("bad_request", str(exc), 400) from None
    return jsonify({"ok": True, "note": _note_view(note)})


@bp.get("/api/notes/<note_id>")
def get_note(note_id: str) -> Response:
    svc = services()
    note = svc.db.get_note(note_id)
    if note is None:
        raise ApiError("not_found", "Note not found.", 404)
    return jsonify({"ok": True, "note": _note_view(note)})


@bp.patch("/api/notes/<note_id>")
def patch_note(note_id: str) -> Response:
    svc = services()
    if svc.db.get_note(note_id) is None:
        raise ApiError("not_found", "Note not found.", 404)
    data = _json_body()
    if "pinned" in data and not isinstance(data["pinned"], bool):
        raise ApiError("bad_request", "pinned must be true or false.", 400)
    try:
        note = svc.notes.update(
            note_id,
            title=data.get("title"),
            body=data.get("body"),
            tags=data.get("tags"),
            pinned=data.get("pinned"),
        )
    except ValueError as exc:
        raise ApiError("bad_request", str(exc), 400) from None
    if note is None:
        raise ApiError("not_found", "Note not found.", 404)
    return jsonify({"ok": True, "note": _note_view(note)})


@bp.delete("/api/notes/<note_id>")
def delete_note(note_id: str) -> Response:
    svc = services()
    if not svc.notes.delete(note_id):
        raise ApiError("not_found", "Note not found.", 404)
    return jsonify({"ok": True})


# --- settings ---------------------------------------------------------------


@bp.get("/api/settings")
def get_settings() -> Response:
    svc = services()
    return jsonify(
        {
            "ok": True,
            "settings": public_settings(svc.settings_provider()),
            "data_dir": str(svc.data_dir),
        }
    )


@bp.patch("/api/settings")
def patch_settings() -> Response:
    svc = services()
    data = _json_body()
    current = svc.settings_provider()
    try:
        cleaned = config.validate_settings_patch(data, current)
    except ValueError as exc:
        raise ApiError("bad_request", str(exc), 400) from None
    if not cleaned:
        raise ApiError("bad_request", "nothing to update", 400)
    if "kiwimind_enabled" in cleaned and not cleaned["kiwimind_enabled"]:
        target_model = cleaned.get("model", current.get("model"))
        if target_model in (None, "", "none"):
            ok, models, _error = svc.llm.models_status()
            selected = svc.llm.pick_model(models) if ok and models else None
            if not selected:
                raise ApiError("no_model", "Install or connect a chat model before turning Kiwi Mind off.", 400)
            cleaned["model"] = selected
    changed = {key for key in cleaned if current.get(key) != cleaned[key]}
    svc.db.patch_settings(cleaned)
    if changed & DIRECT_LAUNCH_SETTINGS:
        svc.llm.stop_direct()  # relaunch with the new runtime, folder or threads
    if "workspace" in cleaned:
        try:
            Path(cleaned["workspace"]).mkdir(parents=True, exist_ok=True)
        except OSError:  # validation already created it
            pass
    readiness = svc.agent.readiness
    mind = _mind(svc) if changed & {"kiwimind_enabled", "helper_leads", "simple_mode"} else None
    if changed & {"kiwimind_enabled", "helper_leads", "simple_mode"}:
        readiness.abort_current()
    if "kiwimind_enabled" in changed:
        if cleaned["kiwimind_enabled"]:
            svc.agent.cancel_mind_unload()
        else:
            svc.agent.unload_mind_when_idle()
    if changed & PREFIX_SETTINGS:
        readiness.invalidate()
        helper = svc.settings_provider().get("model")
        if "helper_leads" in changed and cleaned["helper_leads"] and helper not in (None, "", "none"):
            _prepare_model(svc, helper)
        else:
            _prepare_model(svc)
    response = {"ok": True, "settings": public_settings(svc.settings_provider())}
    if set(cleaned) & {"kiwimind_enabled", "helper_leads", "simple_mode", "model"}:
        mind = mind if mind is not None else _mind(svc)
        response.update(mind=mind.describe() if mind else None, readiness=readiness.status())
    return jsonify(response)


# --- workspace --------------------------------------------------------------


@bp.get("/api/workspace")
def workspace_files() -> Response:
    """The files of the Settings folder, or of a chat's own folder with ?conversation_id=."""
    svc = services()
    _, workspace = _chat_workspace(svc, request.args.get("conversation_id"))
    try:
        files = workspace.list_files(".")
    except SandboxError as exc:
        raise ApiError("workspace_error", str(exc), 400) from None
    return jsonify({"ok": True, "root": str(workspace.root), "files": files})


# --- what Kiwibro made: folder badge, previews, open -------------------------


def _chat_workspace(svc: Any, raw_id: Any) -> tuple[str | None, Workspace]:
    """The chat and the folder it works in (a new chat has no id yet and uses the Settings folder)."""
    chat_id = raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else None
    if chat_id and (not preview.CHAT_ID.match(chat_id) or svc.db.get_conversation(chat_id) is None):
        raise ApiError("not_found", "Conversation not found.", 404)
    return chat_id, svc.agent._workspace(chat_id)


def _path_list(data: dict[str, Any], key: str) -> list[str]:
    items = data.get(key, [])
    if not isinstance(items, list) or len(items) > 200 or not all(isinstance(i, str) and len(i) <= 500 for i in items):
        raise ApiError("bad_request", f"{key} must be a list of at most 200 short paths", 400)
    return items


@bp.get("/api/workspace/info")
def workspace_info() -> Response:
    """The folder a chat works in, for the badge: `~/path`, git branch, and the real folder of a safe copy."""
    svc = services()
    chat_id, workspace = _chat_workspace(svc, request.args.get("conversation_id"))
    return jsonify({"ok": True, **_folder_info(svc, chat_id, workspace)})


def _folder_info(svc: Any, chat_id: str | None, workspace: Workspace) -> dict[str, Any]:
    """What the folder badge shows; `temp` says the chat works in a temporary folder of Kiwibro's."""
    info = preview.folder_badge(workspace.root)
    copy = safemode.status(svc.db, chat_id) if chat_id else {"active": False}
    info["safe_copy"] = {"real": config.display_path(copy["real"])} if copy["active"] else None
    bound = workspaces.folder_for(svc.db, chat_id)
    info["temp"] = bool(bound and workspaces.in_temp_root(bound))
    return info


@bp.post("/api/workspace/set")
def workspace_set() -> Response:
    """The user picks a chat's folder by hand (`path`), or sends it back to its temporary one (`temp`: true)."""
    svc = services()
    data = _json_body()
    chat_id = _conversation_id_from(data)
    if svc.db.get_conversation(chat_id) is None:
        raise ApiError("not_found", "Conversation not found.", 404)
    path, temp = data.get("path"), data.get("temp")
    if (temp is not None and temp is not True) or (temp is True) == ("path" in data):
        raise ApiError("bad_request", "Send either path (an absolute or ~/ folder) or temp: true.", 400)
    if temp is None:
        try:
            folder = str(workspaces.resolve_folder(path if isinstance(path, str) else ""))
        except ValueError as exc:
            raise ApiError("bad_request", str(exc), 400) from None
    refusal = safemode.gate(svc.db, chat_id, "workspace").refusal
    if refusal:
        raise ApiError("not_allowed", refusal, 403)
    lock = svc.agent._lock_for(chat_id)  # held for a whole reply: a folder never changes under a running turn
    if not lock.acquire(blocking=False):
        raise ApiError("busy", "A reply is already being generated for this chat.", 409)
    try:
        if temp:
            folder = str(workspaces.make_temp_folder(workspaces.temp_folder_of(chat_id)))
        svc.db.update_conversation(chat_id, workspace=folder, touch=False)
    finally:
        lock.release()
    return jsonify({"ok": True, **_folder_info(svc, chat_id, svc.agent._workspace(chat_id))})


@bp.get("/api/workspace/folders")
def workspace_folders() -> Response:
    """The sub-folders of a folder for the folder picker (default: the home folder)."""
    try:
        listing = workspaces.browse(request.args.get("path"))
    except PermissionError as exc:
        raise ApiError("not_allowed", str(exc), 403) from None
    except ValueError as exc:
        raise ApiError("bad_request", str(exc), 400) from None
    return jsonify({"ok": True, **listing})


@bp.get("/api/workspace/recent")
def workspace_recent() -> Response:
    """Folders chats worked in lately, newest first, for the folder picker; not the one this chat uses."""
    svc = services()
    chat_id, _ = _chat_workspace(svc, request.args.get("conversation_id"))
    settings = svc.settings_provider()
    here = workspaces.folder_for(svc.db, chat_id) or (settings.get("workspace") if chat_id else None)
    return jsonify({"ok": True, "folders": workspaces.recent_folders(svc.db, settings, exclude=here)})


@bp.post("/api/workspace/files")
def workspace_visual_files() -> Response:
    """Which of the files a turn wrote or named can be shown in the chat, with the address to show them from."""
    svc = services()
    data = _json_body()
    chat_id, workspace = _chat_workspace(svc, data.get("conversation_id"))
    if chat_id is None:
        raise ApiError("bad_request", "conversation_id is required.", 400)
    since = data.get("since", 0)
    if not isinstance(since, (int, float)) or isinstance(since, bool):
        raise ApiError("bad_request", "since must be a number", 400)
    files = preview.shown_files(workspace, _path_list(data, "written"), _path_list(data, "named"), float(since))
    for item in files:
        item.pop("mtime")
        item["url"] = f"/api/preview/{chat_id}/{quote(item['path'])}"
    present = {raw: rel for raw in _path_list(data, "check") if (rel := preview.present(workspace, raw))}
    return jsonify({"ok": True, "files": files, "present": present})


@bp.get("/api/preview/<chat_id>/<path:rel>")
def preview_file(chat_id: str, rel: str) -> Response:
    """One workspace file for a sandboxed preview: contained, a known type, and told what it may load."""
    svc = services()
    chat_id, workspace = _chat_workspace(svc, chat_id)
    info = preview.entry(workspace, rel)
    if info is None:
        raise ApiError("not_found", "That file cannot be shown.", 404)
    content_type = preview.TYPES[Path(info["abs"]).suffix.lower()][0]
    if info["kind"] == "html" and info["size"] <= preview.PAGE_MAX_BYTES:
        response = Response(preview.page_bytes(Path(info["abs"])), content_type=content_type)
    else:
        response = send_file(info["abs"], mimetype=content_type.split(";")[0], conditional=True)
    response.headers["Content-Security-Policy"] = preview.policy(f"{request.host_url}api/preview/{chat_id}/", info["kind"])
    if request.headers.get("Origin") == "null":  # a sandboxed page of this chat reading its own files
        response.headers["Access-Control-Allow-Origin"] = "null"
        response.headers.add("Vary", "Origin")
    return response


@bp.post("/api/workspace/open")
def workspace_open() -> Response:
    """Open a workspace file, or the folder holding it, on the desktop: the open_path tool's rules."""
    svc = services()
    data = _json_body()
    chat_id, workspace = _chat_workspace(svc, data.get("conversation_id"))
    action, raw = data.get("action"), data.get("path")
    if action not in ("open", "reveal") or not isinstance(raw, str) or not raw.strip():
        raise ApiError("bad_request", "action (open or reveal) and path are required.", 400)
    refusal = safemode.gate(svc.db, chat_id, "open_path").refusal  # a safe copy never reaches the desktop
    if refusal:
        raise ApiError("not_allowed", refusal, 403)
    try:
        target = workspace.resolve(raw, must_exist=True)
        target = target.parent if action == "reveal" else target
        # A click is the user's own request, which is what an "ask" setting waits for;
        # a disabled tool and anything that could run as a program still stop here.
        decision = safety.decide(svc.settings_provider(), "open_path", {"target": str(target)},
                                 workspace=workspace, turn_state={}, risk="exec")
        if decision.mode == "deny" or decision.level in ("high", "critical"):
            raise ApiError("not_allowed", decision.denial_text(), 403)
        opened = desktop.open_path(workspace, str(target))
    except (SandboxError, desktop.DesktopError) as exc:
        raise ApiError("open_failed", str(exc), 400) from None
    return jsonify({"ok": True, "opened": config.display_path(opened["opened"])})


# --- safe copy --------------------------------------------------------------


def _conversation_id_from(data: Any, key: str = "conversation_id") -> str:
    value = data.get(key) if isinstance(data, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise ApiError("bad_request", "conversation_id is required.", 400)
    return value.strip()


@bp.post("/api/safecopy/start")
def safe_copy_start() -> Response:
    """Open a safe copy of a folder for this chat, or return the session it already has."""
    svc = services()
    data = _json_body()
    conversation_id = _conversation_id_from(data)
    folder = data.get("folder")
    if not isinstance(folder, str) or not folder.strip():
        raise ApiError("bad_request", "folder is required.", 400)
    result = safemode.start(svc.db, conversation_id, folder.strip())
    return jsonify({"ok": True, **result})


@bp.get("/api/safecopy/status")
def safe_copy_status() -> Response:
    svc = services()
    conversation_id = request.args.get("conversation_id", "").strip()
    if not conversation_id:
        raise ApiError("bad_request", "conversation_id is required.", 400)
    return jsonify({"ok": True, **safemode.status(svc.db, conversation_id)})


@bp.get("/api/safecopy/proof")
def safe_copy_proof() -> Response:
    """The proof the user reads: what changed, where, and the exact undo command."""
    svc = services()
    conversation_id = request.args.get("conversation_id", "").strip()
    if not conversation_id:
        raise ApiError("bad_request", "conversation_id is required.", 400)
    return jsonify({"ok": True, "proof": safemode.proof(svc.db, conversation_id)})


@bp.post("/api/safecopy/apply")
def safe_copy_apply() -> Response:
    """Write the approved proof into the real folder and say in the chat how to undo it."""
    svc = services()
    data = _json_body()
    conversation_id = _conversation_id_from(data)
    fingerprint = data.get("fingerprint")
    result = safemode.apply(svc.db, conversation_id, fingerprint if isinstance(fingerprint, str) else "")
    return jsonify({"ok": True, "applied": result})


@bp.post("/api/safecopy/undo")
def safe_copy_undo() -> Response:
    """Put the last apply's files back; added files stay and come back as commands."""
    svc = services()
    data = _json_body()
    conversation_id = _conversation_id_from(data)
    return jsonify({"ok": True, "undo": safemode.undo(svc.db, conversation_id)})


@bp.post("/api/safecopy/end")
def safe_copy_end() -> Response:
    """Detach the chat from its safe copy, and remove the copy when asked."""
    svc = services()
    data = _json_body()
    conversation_id = _conversation_id_from(data)
    discard = data.get("discard", False)
    if not isinstance(discard, bool):
        raise ApiError("bad_request", "discard must be a boolean.", 400)
    return jsonify({"ok": True, **safemode.end(svc.db, conversation_id, discard)})


# --- terminals --------------------------------------------------------------


@bp.get("/api/terminals")
def list_terminals() -> Response:
    from .sandbox import TERMINALS

    conv_id = request.args.get("conversation_id")
    terms = TERMINALS.list_sessions(conversation_id=conv_id)
    return jsonify({"ok": True, "terminals": terms})


@bp.post("/api/terminals/<session_id>/kill")
def kill_terminal(session_id: str) -> Response:
    from .sandbox import SandboxError, TERMINALS

    try:
        info = TERMINALS.kill(session_id)
    except SandboxError as exc:
        raise ApiError("not_found", str(exc), 404) from exc
    return jsonify({"ok": True, "terminal": info})


# --- tasks ------------------------------------------------------------------


@bp.get("/api/tasks")
def list_tasks_route() -> Response:
    from .tasks import TASK_BOARD

    conv_id = request.args.get("conversation_id")
    status = request.args.get("status")
    tasks = TASK_BOARD.list_tasks(conversation_id=conv_id, status=status)
    return jsonify({"ok": True, "tasks": tasks})


@bp.post("/api/tasks")
def modify_tasks_route() -> Response:
    from .tasks import TASK_BOARD

    data = request.get_json(silent=True) or {}
    action = data.get("action", "add")
    conv_id = data.get("conversation_id") or request.args.get("conversation_id")
    res = TASK_BOARD.execute(action, data, conversation_id=conv_id)
    code = 200 if res.get("ok", True) else 400
    return jsonify(res), code



# --- schedules --------------------------------------------------------------


@bp.get("/api/schedules")
def list_schedules() -> Response:
    from .schedule import ScheduleStorageError

    try:
        return jsonify({"schedules": services().schedules.list()})
    except ScheduleStorageError as exc:
        raise ApiError("schedule_storage", str(exc), 500) from None


@bp.delete("/api/schedules/<schedule_id>")
def delete_schedule(schedule_id: str) -> Response:
    from .schedule import ScheduleStorageError

    try:
        removed = services().schedules.remove(schedule_id)
    except ScheduleStorageError as exc:
        raise ApiError("schedule_storage", str(exc), 500) from None
    if not removed:
        raise ApiError("not_found", "Schedule not found.", 404)
    return jsonify({"ok": True})


@bp.patch("/api/schedules/<schedule_id>")
def patch_schedule(schedule_id: str) -> Response:
    from .schedule import ScheduleStorageError, local_now

    data = _json_body()
    if set(data) != {"enabled"} or type(data["enabled"]) is not bool:
        raise ApiError("bad_request", "Send an enabled boolean.", 400)
    try:
        entry = services().schedules.set_enabled(schedule_id, data["enabled"], local_now())
    except ScheduleStorageError as exc:
        raise ApiError("schedule_storage", str(exc), 500) from None
    except ValueError as exc:
        raise ApiError("schedule_finished", str(exc), 409) from None
    if entry is None:
        raise ApiError("not_found", "Schedule not found.", 404)
    return jsonify({"schedule": entry})


# --- static shell -----------------------------------------------------------


@bp.get("/")
def index() -> Response:
    try:
        return render_template("index.html")
    except Exception:
        return Response(
            "<!doctype html><title>Kiwibro</title><h1>Kiwibro</h1>"
            "<p>The UI has not been installed yet.</p>",
            mimetype="text/html",
        )


@bp.get("/favicon.ico")
def favicon() -> Response:
    static_folder = Path(current_app.static_folder or "")
    for name in ("favicon.ico", "favicon.svg"):
        candidate = static_folder / "img" / name
        if candidate.is_file():
            return current_app.send_static_file(f"img/{name}")
    return Response(status=404)


# --- errors -----------------------------------------------------------------


@bp.errorhandler(ApiError)
def handle_api_error(exc: ApiError) -> Response:
    return jsonify(error_body(exc.code, exc.message)), exc.status


@bp.errorhandler(safecopy.SafeCopyError)
def handle_safe_copy_error(exc: safecopy.SafeCopyError) -> Response:
    """A safe copy refusal the user can act on: 4xx with the code and the plain sentence."""
    status = {"not_found": 404, "stale": 409, "conflict": 409, "partial": 409}.get(exc.code, 400)
    return jsonify(error_body(exc.code, exc.message)), status


@bp.errorhandler(HTTPException)
def handle_http_error(exc: HTTPException) -> Response:
    if request.path.startswith("/api/") or request.path == "/health":
        code = {400: "bad_request", 404: "not_found", 405: "method_not_allowed", 413: "too_large"}.get(
            exc.code or 500, "http_error"
        )
        return jsonify(error_body(code, exc.description or "Request failed.")), exc.code or 500
    return exc.get_response()


@bp.errorhandler(Exception)
def handle_unexpected(exc: Exception) -> Response:
    log.exception("unhandled API error on %s", request.path)
    if request.path.startswith("/api/") or request.path == "/health":
        return jsonify(error_body("internal", "Something went wrong.")), 500
    return Response("Internal Server Error", status=500, mimetype="text/plain")


__all__ = ["bp", "services", "error_body", "ApiError"]

from . import api_models  # noqa: E402,F401
