"""Model client: discovery, streaming chat, non-streaming JSON helpers.

Kiwibro runs llama.cpp itself (:mod:`kiwibro.engine`) and this client talks to the
servers it starts. With ``KIWIBRO_SERVER_URL`` set it attaches to a llama.cpp-compatible
server that is already running instead; everything above this module is the same."""

from __future__ import annotations

import json
import http.client
import logging
import os
import re
import socket
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping
from urllib.parse import urlsplit

import requests

from . import capabilities as caps
from . import config
from .inference import NO_THINKING, PREFIX_TRACKER
from .mind import KIWIMIND

log = logging.getLogger(__name__)

CONNECT_TIMEOUT = 5
STREAM_READ_TIMEOUT = 600
COMPLETE_READ_TIMEOUT = 300
MODEL_CACHE_TTL = 5.0
USER_AGENT = "Kiwibro/1.0 (local)"

_CORE_PAYLOAD_KEYS = frozenset({"model", "messages", "stream", "tools"})
# Keys in ``extra`` that steer the task adapters of one request and are never sent to the server.
ADAPTERS_OFF = "_adapters_off"  # run without task adapters
ADAPTER_TASK = "_adapter_task"  # the task the adapters follow (else read from the messages)
# Keys in ``extra`` that tell Kiwi Mind which conversation a call belongs to and where to report which brain answers.
_ADAPTER_KEYS = frozenset({ADAPTERS_OFF, ADAPTER_TASK})
_NO_TURN: tuple[str | None, Callable[[str, dict[str, Any]], None] | None] = (None, None)
_TURN: ContextVar[tuple[str | None, Callable[[str, dict[str, Any]], None] | None]] = ContextVar(
    "kiwibro_turn", default=_NO_TURN)
_FIRST_TOKEN: ContextVar[Callable[[], None] | None] = ContextVar("kiwibro_first_token", default=None)
_CONTEXT_MARKERS = ("context", "n_ctx", "token", "too long", "too many", "exceeds")
_TOOL_MARKERS = ("tool",)
NO_MODELS = "No models yet. Open Models to download one, or drop a GGUF file into Kiwibro's models folder."
NO_MODELS_ATTACHED = "The attached model server lists no chat models."


class LLMError(Exception):
    """Recoverable/expected model-server failure with a calm, user-facing message."""

    def __init__(self, kind: str, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.status = status


class ContextLimitError(LLMError):
    def __init__(self, message: str = "The conversation is too long for the model's context window.") -> None:
        super().__init__("context", message)


class ToolsUnsupportedError(LLMError):
    def __init__(self, message: str = "This model does not support tools.") -> None:
        super().__init__("tools", message)


class TurnAborted(Exception):
    """Raised inside the streaming callback when the user stops the turn."""


@dataclass
class ChatResult:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, int] | None = None
    tools_disabled: bool = False
    leaked_reasoning: bool = False  # the model "thought" in plain content (moved to reasoning)
    text_calls: bool = False  # tool_calls were read out of the content (toolcall.extract_calls)
    timings: dict[str, float] | None = None  # llama.cpp's own counts (direct engine): see _timings


@dataclass
class Completion:
    text: str = ""
    usage: dict[str, int] | None = None
    finish_reason: str | None = None


def bind_turn(conversation_id: str | None, events: Callable[[str, dict[str, Any]], None] | None = None) -> None:
    """Name the conversation (and where its status events go) for the next ``stream_chat`` or ``prefill`` on this
    thread. Kiwi Mind keeps one cache slot per conversation. It travels beside the request options, never in
    them, so no model server ever sees it."""
    _TURN.set((conversation_id, events))


def _take_turn() -> tuple[str | None, Callable[[str, dict[str, Any]], None] | None]:
    """What ``bind_turn`` named, once: a call that was not bound gets nothing, never the turn before."""
    bound = _TURN.get()
    _TURN.set(_NO_TURN)
    return bound


def _int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _usage(raw: Any) -> dict[str, int] | None:
    if not isinstance(raw, dict):
        return None
    prompt = _int(raw.get("prompt_tokens"))
    completion = _int(raw.get("completion_tokens"))
    total = _int(raw.get("total_tokens"))
    if prompt is None and completion is None and total is None:
        return None
    return {
        "prompt_tokens": prompt or 0,
        "completion_tokens": completion or 0,
        "total_tokens": total if total is not None else (prompt or 0) + (completion or 0),
    }


_TIMING_KEYS = ("cache_n", "prompt_n", "prompt_ms", "predicted_n", "predicted_ms", "predicted_per_second")


def _timings(raw: Any) -> dict[str, float] | None:
    """llama-server's per-request ``timings``: tokens served from the KV cache (``cache_n``),
    tokens prefilled (``prompt_n``) and their times. Exact where Kiwibro otherwise estimates."""
    if not isinstance(raw, dict):
        return None
    out = {key: float(raw[key]) for key in _TIMING_KEYS
           if isinstance(raw.get(key), (int, float)) and not isinstance(raw.get(key), bool) and raw[key] >= 0}
    return out if "prompt_n" in out else None


def normalize_model(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Normalise one model entry for the UI (the engine's, or an attached server's
    ``/v1/models`` item). Returns None for embeddings."""
    model_id = raw.get("id")
    if not isinstance(model_id, str) or not model_id:
        return None
    model_type = raw.get("type") or "llm"
    if model_type not in ("llm", "vlm"):
        return None
    state = raw.get("state") or "not-loaded"
    max_ctx = _int(raw.get("max_context_length"))
    loaded_ctx = _int(raw.get("loaded_context_length"))
    if state == "loaded" and loaded_ctx:
        context = loaded_ctx
    else:
        context = min(max_ctx or 32768, 32768)
    capabilities = raw.get("capabilities") or []
    if not isinstance(capabilities, list):
        capabilities = []
    lowered_caps = {str(cap).lower() for cap in capabilities}
    vision = (
        model_type == "vlm"
        or "vision" in lowered_caps
        or bool(raw.get("vision"))
    )
    return {
        "id": model_id,
        "name": raw.get("name") or model_id,
        "type": model_type,
        "state": "loaded" if state == "loaded" else "not-loaded",
        "context": context,
        "max_context": max_ctx or context,
        "tools": "tool_use" in capabilities or bool(raw.get("tool_use")),
        "vision": vision,
        "capabilities": [str(cap) for cap in capabilities],
        "publisher": raw.get("publisher") or "",
        "quantization": raw.get("quantization") or "",
    }


def merge_native_metadata(models: list[dict[str, Any]], native: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add the engine's file facts to model records (additive; returns copies): reasoning
    toggle options, parameter count, file size, architecture and the running server's
    config. A record id is either an entry ``key`` or one of its ``loaded_instances[].id``.
    """
    by_id: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for entry in native:
        if not isinstance(entry, dict) or not entry.get("key"):
            continue
        instances = [i for i in entry.get("loaded_instances") or [] if isinstance(i, dict)]
        by_id.setdefault(str(entry["key"]), (entry, (instances[0].get("config") or {}) if instances else {}))
        for instance in instances:
            if instance.get("id"):
                by_id[str(instance["id"])] = (entry, instance.get("config") or {})
    out = []
    for model in models:
        match = by_id.get(str(model.get("id")))
        if match is None:
            out.append(model)
            continue
        entry, loaded_config = match
        caps_v1 = entry.get("capabilities") if isinstance(entry.get("capabilities"), dict) else {}
        reasoning = caps_v1.get("reasoning") if isinstance(caps_v1.get("reasoning"), dict) else {}
        quant = entry.get("quantization") if isinstance(entry.get("quantization"), dict) else {}
        merged = dict(model)
        merged.update({
            "key": entry["key"],
            "display_name": entry.get("display_name") or model.get("name"),
            "arch": entry.get("architecture") or "",
            "params": entry.get("params_string") or "",
            "size_bytes": _int(entry.get("size_bytes")),
            "quant_bits": quant.get("bits_per_weight"),
            "reasoning": [str(o) for o in reasoning.get("allowed_options") or []],
            "reasoning_default": reasoning.get("default"),
            "vision": bool(model.get("vision") or caps_v1.get("vision")),
            "tools": bool(model.get("tools") or caps_v1.get("trained_for_tool_use")),
            # Where the file lives; only Kiwibro's own downloads can be deleted from the app.
            "source": str(entry.get("source") or ""),
            "deletable": bool(entry.get("deletable")),
        })
        if loaded_config and model.get("state") == "loaded":
            merged["loaded_config"] = {
                k: loaded_config.get(k) for k in ("context_length", "parallel", "flash_attention")
                if k in loaded_config
            }
        out.append(merged)
    return out


def classify_http_error(status: int, body: str) -> LLMError:
    """Map a non-200 response from the model server to a typed error."""
    text = (body or "").lower()
    if status >= 500:
        if "errordevicelost" in text or "vk_error_device_lost" in text:
            return LLMError("device_lost", "The graphics device stopped responding.", status)
        return LLMError("server", "The model server had an error. Try again.", status)
    if status in (400, 413, 422):
        if any(marker in text for marker in _TOOL_MARKERS):
            return ToolsUnsupportedError()
        if any(marker in text for marker in _CONTEXT_MARKERS):
            return ContextLimitError()
    if status in (401, 403):
        return LLMError("http", "The model server rejected the request (check its API key).", status)
    return LLMError("http", "The model could not handle that request.", status)


def parse_json_loose(text: str) -> Any:
    """The first JSON object/array in model text, repaired the way small models need
    (fences, prose, trailing commas, single quotes, Python literals). One repair
    implementation for the whole app: toolcall.repair_json."""
    from .toolcall import repair_json  # stdlib-only module; imported lazily to keep llm.py a leaf

    return repair_json(text) if text else None


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_reasoning(text: str) -> str:
    """Drop <think> blocks (and an unclosed trailing one) so a JSON example the model
    considered while thinking is never parsed as its answer."""
    text = _THINK_RE.sub("", text or "")
    head, sep, tail = text.partition("</think>")
    if sep:  # template opened the block for us; only the closer is in the text
        text = tail
    opened = text.lower().find("<think>")
    return text[:opened] if opened >= 0 else text


def _has_pictures(messages: list[dict[str, Any]]) -> bool:
    return any(
        isinstance(m.get("content"), list)
        and any(isinstance(part, dict) and part.get("type") in ("image_url", "image") for part in m["content"])
        for m in messages
    )


def _socket_of(response: requests.Response) -> socket.socket | None:
    """The socket under a streaming response. urllib3 2.x detaches it from the connection
    while the body streams; it sits under the http.client response's file object then."""
    raw = response.raw
    sock = getattr(getattr(raw, "_connection", None), "sock", None)
    if sock is None:
        reader = getattr(getattr(raw, "_fp", None), "fp", None)  # BufferedReader over SocketIO
        sock = getattr(getattr(reader, "raw", None), "_sock", None)
    return sock if isinstance(sock, socket.socket) else None


class LLMClient:
    """Small, synchronous client for the model servers, shared by all request threads."""

    def __init__(
        self,
        settings_provider: Callable[[], dict[str, Any]],
        *,
        cache_ttl: float = MODEL_CACHE_TTL,
        data_dir: str | Path | None = None,
    ) -> None:
        self._settings = settings_provider
        self._data_dir = data_dir
        self._direct: Any = None  # engine.DirectEngine, created on first use
        self._direct_lock = threading.Lock()
        self._cache: list[dict[str, Any]] | None = None
        self._cache_at = 0.0
        self._cache_ttl = cache_ttl
        self._lock = threading.Lock()
        self._fetch_lock = threading.Lock()
        self._props: dict[str, dict[str, Any]] = {}  # attached server: /props per model id
        self._mind: Any = None  # mind.service.Mind, created on first use
        self._mind_lock = threading.Lock()

    # --- engine switch -----------------------------------------------------

    def server_url(self) -> str:
        """The already-running server Kiwibro is attached to ('' when it runs its own)."""
        return str(self._settings().get("server_url") or "").strip().rstrip("/")

    def engine_mode(self) -> str:
        return "attached" if self.server_url() else "local"

    def direct_on(self) -> bool:
        """Kiwibro starts and stops the llama.cpp servers itself (the normal case)."""
        return not self.server_url()

    def direct_engine(self) -> Any:
        """The engine that runs llama.cpp (created lazily: an attached client never needs it)."""
        with self._direct_lock:
            if self._direct is None:
                from .engine import DirectEngine
                from .mind.native_generic import NATIVE_MODEL

                self._direct = DirectEngine(
                    self._settings, self._data_dir,
                    managed={NATIVE_MODEL: lambda: self.mind().managed_native_model()},
                )
            return self._direct

    def mind(self) -> Any:
        """Kiwi Mind, Kiwibro's own model stack (created lazily; nothing starts until it is used)."""
        with self._mind_lock:
            if self._mind is None:
                from .mind.service import Mind

                candidate = os.environ.get("KIWIMIND_CANDIDATE") == "1"
                self._mind = Mind(self._data_dir, helper=self.helper, helper_stream=self.stream_chat,
                                  runtime=self._mind_runtime, native_engine=self.direct_engine if candidate else None,
                                  settings_provider=self._settings)
            return self._mind

    def native_schema_tokens(self, tools: list[dict[str, Any]]) -> int | None:
        return self.mind().native_schema_tokens(tools)

    def mind_server(self) -> int | None:
        """The process that runs Kiwi Mind's model now, None while none does. A new one starts with an empty cache."""
        pid = self.mind().health().get("pid")
        return pid if isinstance(pid, int) else None

    def _mind_runtime(self) -> Any:
        """The llama.cpp build a Kiwi Mind 3 pack runs on (None when none is installed)."""
        from .engine import _runtime_env
        from .mind.llama import LlamaRuntime

        choice = self.direct_engine().runtime_choice()
        if choice is None:
            return None
        runtime, flags, offload = choice
        return LlamaRuntime(runtime.path, flags, offload, _runtime_env(runtime))

    def helper(self) -> dict[str, Any] | None:
        """The model the user selected, which supports Kiwi Mind and never leads (None when none is chosen)."""
        chosen = str(self._settings().get("model") or "").strip()
        if not chosen or chosen == "none" or chosen == KIWIMIND:
            return None
        try:
            models = self.list_models()
        except LLMError:
            return None
        by_id = {m["id"]: m for m in models}
        if chosen in by_id:
            return by_id[chosen]
        return by_id.get(self.direct_engine().canonical(chosen)) if self.direct_on() else None

    def leading_helper(self) -> dict[str, Any] | None:
        """The chosen helper when the user set it to write every turn (``helper_leads``) and Kiwi Mind could
        otherwise lead; None otherwise. Clearing the helper switches the effect off without touching the flag."""
        if not self._settings().get("helper_leads") or not self.mind().usable():
            return None
        return self.helper()

    def lead_model(self, requested: str | None = None) -> str:
        """The model whose request comes first: the leading helper, else the one ``resolve_model`` names. Warm-ups
        use this so a leading helper is loaded instead of Kiwi Mind's own model."""
        helper = self.leading_helper()
        return str(helper["id"]) if helper is not None else self.resolve_model(requested)

    def _adapter_model(self, model: str) -> str | None:
        if model == KIWIMIND:
            from .mind.native_generic import NATIVE_MODEL

            return NATIVE_MODEL if self.mind().native_mode else None
        return model if self.direct_on() else None

    def has_adapters(self, model: str) -> bool:
        """Whether ``model`` is running with task adapters loaded."""
        try:
            native_id = self._adapter_model(model)
            server = self.direct_engine().loaded(native_id) if native_id is not None else None
        except Exception:  # noqa: BLE001
            return False
        return bool(server is not None and server.adapters)

    def adapters_on(self, model: str, messages: list[dict[str, Any]], task: str | None = None) -> list[Any]:
        """The local task adapters a request with these messages runs with."""
        try:
            native_id = self._adapter_model(model)
            return self.direct_engine().adapters_on(native_id, messages, task) if native_id is not None else []
        except Exception:  # noqa: BLE001 - adapters are optional; never break a turn over them
            return []

    def blame_adapters(self, found: list[Any]) -> dict[str, int]:
        """Count a spoiled reply against each adapter; returns {name: count now}."""
        health = self.direct_engine().adapter_health
        return {adapter.name: health.note(adapter.path) for adapter in found}

    def stop_direct(self) -> None:
        """Stop every llama.cpp server the engine runs (frees their memory at once)."""
        with self._direct_lock:
            engine = self._direct
        if engine is not None:
            engine.shutdown()
        self.clear_cache()

    def stop_idle(self, min_idle_s: float) -> int:
        """Stop the llama.cpp servers nobody has used for ``min_idle_s``; how many stopped."""
        with self._direct_lock:
            engine = self._direct
        stopped = engine.stop_idle(min_idle_s) if engine is not None else 0
        if stopped:
            self.clear_cache()
        return stopped + (self._mind.stop_idle(min_idle_s) if self._mind is not None else 0)

    @contextmanager
    def _serving(self, model: str) -> Iterator[tuple[str, Callable[..., requests.Response]]]:
        """The model URL and its transport, with any managed server held busy for the request."""
        attached = self.server_url()
        if attached:
            yield attached, requests.post
            return
        from .engine import EngineError, loopback_request

        engine = self.direct_engine()
        try:
            server = engine.acquire(model)
        except EngineError as exc:
            raise LLMError("engine", str(exc)) from exc
        try:
            yield server.url, partial(loopback_request, "POST")
        finally:
            engine.release(server)

    # --- model discovery ---------------------------------------------------

    def base_url(self) -> str:
        return self.server_url()

    def _headers(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        """Request headers; our own servers take the engine's key, an attached one the
        key in ``KIWIBRO_SERVER_KEY`` (when it has authentication on)."""
        headers = {"User-Agent": USER_AGENT, **(extra or {})}
        if self.direct_on():
            headers["Authorization"] = f"Bearer {self.direct_engine().api_key}"
            return headers
        token = str(os.environ.get("KIWIBRO_SERVER_KEY") or "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def clear_cache(self) -> None:
        with self._lock:
            self._cache = None
            self._cache_at = 0.0
            self._props.clear()

    def list_models(self, force: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            if not force and self._cache is not None and time.monotonic() - self._cache_at < self._cache_ttl:
                return [dict(item) for item in self._cache]
        # Single-flight: concurrent callers share one fetch instead of stampeding.
        with self._fetch_lock:
            with self._lock:
                if not force and self._cache is not None and time.monotonic() - self._cache_at < self._cache_ttl:
                    return [dict(item) for item in self._cache]
            models = self._fetch_models()
            with self._lock:
                self._cache = models
                self._cache_at = time.monotonic()
            return [dict(item) for item in models]

    def _fetch_models(self) -> list[dict[str, Any]]:
        models = [m for m in (normalize_model(raw) for raw in self._fetch_raw_models()) if m]
        return merge_native_metadata(models, self._native_models())

    def models_status(self, force: bool = False) -> tuple[bool, list[dict[str, Any]], str | None]:
        try:
            return True, self.list_models(force=force), None
        except LLMError as exc:
            return False, [], exc.message

    def pick_model(self, models: list[dict[str, Any]], requested: str | None = None) -> str | None:
        ids = [m["id"] for m in models]
        preferred = requested or self._settings().get("model")
        if preferred == "none":
            preferred = None
        if preferred and preferred in ids:
            return preferred
        if preferred and self.direct_on():
            # An id saved by an older version (e.g. liquid/lfm2.5-1.2b) names the same file here.
            canonical = self.direct_engine().canonical(preferred)
            if canonical in ids:
                return canonical
        for model in models:
            if model["state"] == "loaded":
                return model["id"]
        return models[0]["id"] if models else None

    def resolve_model(self, requested: str | None = None) -> str:
        mind = self.mind()
        if mind.usable():  # Kiwi Mind always leads; the selected model is its helper
            return KIWIMIND
        if mind.native_mode and mind.user_enabled():
            raise LLMError("no_model", mind.reason())
        ok, models, error = self.models_status()
        if not ok:
            if self.direct_on():
                raise LLMError("no_engine", error or NO_MODELS)
            raise LLMError("connection", self._connection_message(self.server_url()))
        if not models:
            raise LLMError("no_model", self._no_model_message())
        model = self.pick_model(models, None if requested in (None, KIWIMIND, "none") else requested)
        if not model:  # pragma: no cover - guarded by models check
            raise LLMError("no_model", error or NO_MODELS)
        return model

    def _no_model_message(self) -> str:
        if not self.direct_on():
            return NO_MODELS_ATTACHED
        mind = self.mind()
        return f"{mind.reason()} {NO_MODELS}" if mind.enabled and "not installed" in mind.reason() else NO_MODELS

    def model_info(self, model_id: str) -> dict[str, Any] | None:
        if model_id == KIWIMIND:
            mind = self.mind()
            return mind.model_info() if mind.usable() else None
        try:
            models = self.list_models()
        except LLMError:
            return None
        for model in models:
            if model["id"] == model_id:
                return model
        return None

    def _connection_message(self, base: str) -> str:
        if self.direct_on():
            return "The model engine stopped responding. Try again."
        return f"The model server at {base} is not reachable."

    # --- streaming chat ----------------------------------------------------

    def _payload(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        temperature: float,
        max_tokens: int,
        stream: bool,
        response_format: dict[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if response_format:
            payload["response_format"] = response_format
        adapters_off = bool(extra and extra.get(ADAPTERS_OFF))
        adapter_task = extra.get(ADAPTER_TASK) if extra else None
        if extra:
            # Server knobs such as reasoning_effort, ttl or draft_model; never the core fields.
            payload.update({k: v for k, v in extra.items() if k not in _CORE_PAYLOAD_KEYS and k not in _ADAPTER_KEYS})
        if self.direct_on():
            from .engine import adapt_payload

            try:
                family = self.direct_engine().family(model)
            except Exception:  # noqa: BLE001 - a profile lookup must never fail a request
                family = None
            payload = adapt_payload(payload, family)
            try:  # task adapters: which LoRA is on for this request (adapters.py)
                lora = self.direct_engine().lora_for(model, messages, off=adapters_off, task=adapter_task)
            except Exception:  # noqa: BLE001 - an adapter problem must never fail a request
                lora = None
            if lora is not None:
                payload["lora"] = lora
        return payload

    def stream_chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = config.DEFAULT_TEMPERATURE,
        max_tokens: int = config.DEFAULT_MAX_OUTPUT_TOKENS,
        on_delta: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
        abort: threading.Event | None = None,
        extra: Mapping[str, Any] | None = None,
        on_rewrite: Callable[[str, str], None] | None = None,
        open_call: bool = False,
        on_first_token: Callable[[], None] | None = None,
    ) -> ChatResult:
        conversation, events = _take_turn()
        on_first_token = on_first_token or _FIRST_TOKEN.get()
        if model == KIWIMIND:  # open_call is Kiwi Mind's: other models ignore it
            mind = self.mind()
            native = {"extra": extra, "on_reasoning": on_reasoning, "on_rewrite": on_rewrite} if mind.native_mode else {}
            seen = False
            def first() -> None:
                nonlocal seen
                if not seen:
                    seen = True
                    if on_first_token:
                        on_first_token()
            def delta(text: str) -> None:
                if text:
                    first()
                if on_delta:
                    on_delta(text)
            if mind.native_mode:
                def reasoning(text: str) -> None:
                    if text:
                        first()
                    if on_reasoning:
                        on_reasoning(text)
                native["on_reasoning"] = reasoning
            token = _FIRST_TOKEN.set(first)
            try:
                result = mind.stream(
                    messages=messages, tools=tools, temperature=temperature, max_tokens=max_tokens, on_delta=delta,
                    abort=abort, conversation=conversation, events=events, open_call=open_call, **native,
                )
                if result.content or result.reasoning or result.tool_calls:
                    first()
                return result
            finally:
                _FIRST_TOKEN.reset(token)
        if events is not None:
            self._announce_helper(model, events)
        use_tools = bool(tools)
        base = url = ""  # set by _serving below, before attempt() runs
        generated = False
        first_token_seen = False

        def attempt(with_tools: bool, post: Callable[..., requests.Response]) -> ChatResult:
            nonlocal generated, first_token_seen
            payload = self._payload(
                model, messages, tools if with_tools else None, temperature, max_tokens, stream=True,
                extra=extra,
            )
            result = ChatResult()
            tool_acc: dict[int, dict[str, Any]] = {}
            finished = threading.Event()
            try:
                with post(
                    url,
                    json=payload,
                    stream=True,
                    timeout=(CONNECT_TIMEOUT, STREAM_READ_TIMEOUT),
                    headers=self._headers({"Accept": "text/event-stream"}),
                ) as response:
                    if abort is not None:
                        # Stop must work during prefill too, when the server sends nothing for
                        # minutes: closing the socket makes it drop the request at its next
                        # batch (measured: a 75 s prefill stopped ~20 s after the abort).
                        threading.Thread(
                            target=self._close_on_abort, args=(response, abort, finished),
                            name="kiwibro-stream-watch", daemon=True,
                        ).start()
                    if response.status_code != 200:
                        body = self._read_body(response)
                        raise classify_http_error(response.status_code, body)
                    # The server streams UTF-8 but requests would decode SSE text as
                    # ISO-8859-1; iterate raw bytes and decode explicitly so non-ASCII
                    # content survives (fixes mojibake such as emoji and em-dashes).
                    response.encoding = "utf-8"
                    for raw_line in response.iter_lines(decode_unicode=False):
                        if abort is not None and abort.is_set():
                            raise TurnAborted()
                        if not raw_line:
                            continue
                        if isinstance(raw_line, bytes):
                            line = raw_line.decode("utf-8", errors="replace").strip()
                        else:  # pragma: no cover - requests always yields bytes here
                            line = str(raw_line).strip()
                        if not line or line.startswith(":"):
                            continue
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                        except ValueError:
                            log.debug("skipping malformed stream chunk: %.200s", data)
                            continue
                        self._consume_chunk(chunk, result, tool_acc, on_delta, on_reasoning, on_rewrite)
                        generated = generated or bool(result.content or result.reasoning or tool_acc)
                        if generated and not first_token_seen:
                            first_token_seen = True
                            if on_first_token:
                                on_first_token()
                    if abort is not None and abort.is_set():
                        raise TurnAborted()
            except requests.RequestException as exc:
                if abort is not None and abort.is_set():
                    raise TurnAborted() from exc  # our own watcher closed the connection
                if isinstance(exc, requests.ConnectionError):
                    raise LLMError("connection", self._connection_message(base)) from exc
                if isinstance(exc, requests.Timeout):
                    raise LLMError("timeout", "The model stopped responding. Try again.") from exc
                raise LLMError("stream", "The connection to the model was interrupted.") from exc
            finally:
                finished.set()
            result.tool_calls = self._finish_tool_calls(tool_acc)
            return result

        def run() -> ChatResult:
            nonlocal base, url
            with self._serving(model) as (base, post):
                url = f"{base}/v1/chat/completions"
                try:
                    return attempt(use_tools, post)
                except ToolsUnsupportedError:
                    if not use_tools:
                        raise
                    log.info("model %s rejected tools; retrying without tools", model)
                    result = attempt(False, post)
                    result.tools_disabled = True
                    return result

        try:
            return run()
        except LLMError as error:
            if error.kind != "device_lost" or not self.direct_on():
                raise
            recovered = self.direct_engine().fallback_managed_gpu(model, base)
            if not recovered or generated:
                raise
            if abort is not None and abort.is_set():
                raise TurnAborted() from error
            return run()

    def _announce_helper(self, model: str, events: Callable[[str, dict[str, Any]], None]) -> None:
        """A model that is not Kiwi Mind leads this turn: say so, and say why once."""
        info = self.model_info(model) or {}
        name = str(info.get("name") or model)
        notice = self.mind().notice(name)
        if notice:
            events("status", {"phase": "thinking", "label": notice})
        events("brain", {"brain": "helper", "name": name, "skill": None, "hard": False})

    def prefill(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        extra: Mapping[str, Any] | None = None,
        abort: threading.Event | None = None,
    ) -> None:
        """Process a prompt and stop at its first token (KV-cache warm-up).

        The server sends nothing while it prefills, so an abort flag checked per stream
        line would wait minutes; a watcher shuts the socket down instead, which ends
        the request mid-prefill."""
        conversation, _events = _take_turn()
        if model == KIWIMIND:
            mind = self.mind()
            native = {"extra": extra, "abort": abort} if mind.native_mode else {}
            mind.warm(messages, tools, conversation, **native)
            return
        with self._serving(model) as (base, post):
            payload = self._payload(model, messages, tools, 0.0, 1, stream=True, extra=extra)
            if abort is not None:
                self._abortable_prefill(base, payload, abort)
                return
            finished = threading.Event()
            try:
                with post(
                    f"{base}/v1/chat/completions", json=payload, stream=True,
                    timeout=(CONNECT_TIMEOUT, STREAM_READ_TIMEOUT),
                    headers=self._headers({"Accept": "text/event-stream"}),
                ) as response:
                    if abort is not None:
                        threading.Thread(
                            target=self._close_on_abort, args=(response, abort, finished),
                            name="kiwibro-prefill-watch", daemon=True,
                        ).start()
                    if response.status_code != 200:
                        raise classify_http_error(response.status_code, self._read_body(response))
                    for raw_line in response.iter_lines(decode_unicode=False):
                        if raw_line and raw_line.startswith(b"data:"):
                            break  # the first token: the whole prompt is in the cache now
            except requests.RequestException as exc:
                if abort is not None and abort.is_set():
                    raise TurnAborted() from exc
                raise LLMError("connection", self._connection_message(base)) from exc
            finally:
                finished.set()
            if abort is not None and abort.is_set():
                raise TurnAborted()

    def _abortable_prefill(self, base: str, payload: dict[str, Any], abort: threading.Event) -> None:
        """Close the socket even when the server has not sent response headers yet."""
        if abort.is_set():
            raise TurnAborted()
        url = urlsplit(base + "/v1/chat/completions")
        if url.scheme not in ("http", "https") or not url.hostname:
            raise LLMError("connection", self._connection_message(base))
        cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        conn = cls(url.hostname, url.port, timeout=CONNECT_TIMEOUT)
        done = threading.Event()
        watcher = None
        try:
            conn.connect()
            raw_sock = conn.sock
            if raw_sock is not None:
                raw_sock.settimeout(STREAM_READ_TIMEOUT)
            def watch() -> None:
                while not done.wait(0.02):
                    if abort.is_set():
                        sock = conn.sock or raw_sock
                        if sock is not None:
                            try:
                                sock.shutdown(socket.SHUT_RDWR)
                            except OSError:
                                pass
                        conn.close()
                        return
            watcher = threading.Thread(target=watch, name="kiwibro-prefill-watch", daemon=True)
            watcher.start()
            if abort.is_set():
                raise TurnAborted()
            headers = self._headers({"Accept": "text/event-stream", "Content-Type": "application/json"})
            path = url.path + ("?" + url.query if url.query else "")
            conn.request("POST", path, body=json.dumps(payload).encode("utf-8"), headers=headers)
            response = conn.getresponse()
            if response.status != 200:
                raise classify_http_error(response.status, response.read(4000).decode("utf-8", "replace"))
            while True:
                line = response.readline()
                if not line or line.startswith(b"data:"):
                    break
        except (OSError, http.client.HTTPException) as exc:
            if abort.is_set():
                raise TurnAborted() from exc
            raise LLMError("connection", self._connection_message(base)) from exc
        finally:
            done.set()
            conn.close()
            if watcher is not None:
                watcher.join()
        if abort.is_set():
            raise TurnAborted()

    @staticmethod
    def _close_on_abort(response: requests.Response, abort: threading.Event, finished: threading.Event) -> None:
        """Shut the socket down once ``abort`` is set: the reading thread wakes with EOF or an
        error and closes the response itself (closing it from here races its read)."""
        while not finished.wait(0.2):
            if abort.is_set():
                sock = _socket_of(response)
                if sock is not None:  # unknown layout: the abort is seen at the next line instead
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                return

    @staticmethod
    def _read_body(response: requests.Response) -> str:
        try:
            return response.text[:4000]
        except Exception:  # pragma: no cover - defensive
            return ""

    @staticmethod
    def _consume_chunk(
        chunk: dict[str, Any],
        result: ChatResult,
        tool_acc: dict[int, dict[str, Any]],
        on_delta: Callable[[str], None] | None,
        on_reasoning: Callable[[str], None] | None,
        on_rewrite: Callable[[str, str], None] | None = None,
    ) -> None:
        if not isinstance(chunk, dict):
            return
        if error := chunk.get("error"):
            status = error.get("code", 500) if isinstance(error, dict) else 500
            raise classify_http_error(status if type(status) is int else 500, json.dumps(error))
        usage = _usage(chunk.get("usage"))
        if usage:
            result.usage = usage
        timings = _timings(chunk.get("timings"))
        if timings:
            result.timings = timings
        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            return
        choice = choices[0] if isinstance(choices[0], dict) else {}
        if choice.get("finish_reason"):
            result.finish_reason = str(choice["finish_reason"])
        delta = choice.get("delta") or {}
        if not isinstance(delta, dict):
            return
        content = delta.get("content")
        if isinstance(content, str) and not result.content:
            content = content.lstrip()  # a reply does not open with blank lines (left after a think block)
        if isinstance(content, str) and content:
            result.content += content
            if on_delta:
                on_delta(content)
            if not result.leaked_reasoning and "</think>" in result.content:
                LLMClient._split_leaked_reasoning(result, on_rewrite)
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            result.reasoning += reasoning
            if on_reasoning:
                on_reasoning(reasoning)
        fragments = delta.get("tool_calls")
        if isinstance(fragments, list):
            for fragment in fragments:
                if not isinstance(fragment, dict):
                    continue
                index = fragment.get("index")
                if not isinstance(index, int):
                    index = len(tool_acc)
                entry = tool_acc.setdefault(
                    index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                )
                if fragment.get("id"):
                    entry["id"] = str(fragment["id"])
                if fragment.get("type"):
                    entry["type"] = str(fragment["type"])
                function = fragment.get("function") or {}
                if not isinstance(function, dict):
                    continue
                if function.get("name"):
                    entry["function"]["name"] += str(function["name"])
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    entry["function"]["arguments"] += arguments
                elif isinstance(arguments, dict):
                    entry["function"]["arguments"] += json.dumps(
                        arguments, ensure_ascii=False, separators=(",", ":")
                    )

    @staticmethod
    def _split_leaked_reasoning(result: ChatResult, on_rewrite: Callable[[str, str], None] | None) -> None:
        """Move reasoning a model wrote into plain content (ending in a bare ``</think>``).

        With thinking switched off, the template pre-fills an empty think block and
        some small models think anyway, closing a tag the server never saw opened.
        """
        before, _sep, after = result.content.partition("</think>")
        opened = before.lstrip().startswith("<think>")
        if "<think>" in before and not opened:
            return  # a literal tag pair inside an answer, not leaked reasoning
        reasoning = before.lstrip()[len("<think>"):] if opened else before
        result.leaked_reasoning = True
        result.reasoning += reasoning.strip()
        result.content = after.lstrip()
        if on_rewrite:
            on_rewrite(result.content, reasoning.strip())

    @staticmethod
    def _finish_tool_calls(tool_acc: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
        calls: list[dict[str, Any]] = []
        for index in sorted(tool_acc):
            entry = tool_acc[index]
            if not entry["function"]["name"]:
                continue
            if not entry["id"]:
                entry["id"] = f"call_{index}"
            calls.append(entry)
        return calls

    # --- non-streaming -----------------------------------------------------

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 900,
        temperature: float = 0.0,
        read_timeout: int = COMPLETE_READ_TIMEOUT,
        retries: int = 1,
        response_format: dict[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
        abort: threading.Event | None = None,
    ) -> Completion:
        lead = self.leading_helper()
        if lead is not None and model in ("", KIWIMIND, lead["id"]) and not (
            model == KIWIMIND and self.mind().sees() and _has_pictures(messages)
        ):
            # The helper leads the chat: Kiwi Mind's big model stays asleep for routine work. Background jobs go to
            # the little CPU helper, and anything else to the helper itself.
            little = self._little_complete(messages, max_tokens, temperature, abort)
            if little is not None:
                return little
            model = str(lead["id"])
        elif model in ("", KIWIMIND) and self.mind().usable():
            mind = self.mind()
            if mind.native_mode:
                from .mind.little import current_job
                from .mind.native_generic import MEMORY_RESPONSE_FORMAT

                job = current_job()
                if job is not None and job.kind == "memory" and mind.memory_expert.available():
                    # The trained 0.6B expert writes memory notes on two CPU threads, so the trunk and the
                    # graphics chip stay with the reply. Without its file the trunk writes them, as below.
                    expert = self._little_complete(messages, max_tokens, temperature, abort)
                    if expert is not None:
                        return expert
                if job is not None and job.kind == "memory" and response_format is None:
                    response_format = MEMORY_RESPONSE_FORMAT
                # This request takes the model's one slot. The slot holds what finished last, so the chat's
                # prompt is forgotten when this starts and again when it ends.
                PREFIX_TRACKER.release(KIWIMIND)
                try:
                    return mind.complete(messages, max_tokens=max_tokens, temperature=temperature, abort=abort,
                                         response_format=response_format)
                finally:
                    PREFIX_TRACKER.release(KIWIMIND)
        if model in ("", KIWIMIND) and self.mind().usable():
            # Utility work goes to the selected helper when there is one, else to Kiwi Mind itself. A picture
            # put to Kiwi Mind by name is its own to look at when its pack has vision layers.
            helper = self.helper()
            if helper is None or (model == KIWIMIND and self.mind().sees() and _has_pictures(messages)):
                if helper is None:  # no helper chosen: the little CPU model takes the background jobs
                    little = self._little_complete(messages, max_tokens, temperature, abort)
                    if little is not None:
                        return little
                return self.mind().complete(messages, max_tokens=max_tokens, temperature=temperature, abort=abort)
            model = helper["id"]
        elif model in ("", KIWIMIND):
            model = self.resolve_model(None)
        if extra is None:
            # Non-streaming calls are utility work (summaries, memory, titles, helpers):
            # they never think. Reasoning tokens cost as much as answer tokens on a
            # laptop, and an all-reasoning answer would come back as the content.
            extra = NO_THINKING
        if abort is not None and response_format is None:
            # Cancellable background work (memory extraction) streams, so an abort can
            # close the connection mid-prefill; raises TurnAborted when it does.
            streamed = self.stream_chat(
                model=model, messages=messages, temperature=temperature, max_tokens=max_tokens,
                abort=abort, extra=extra,
            )
            return Completion(
                text=streamed.content or streamed.reasoning or "", usage=streamed.usage,
                finish_reason=streamed.finish_reason,
            )
        with self._serving(model) as (base, post):
            url = f"{base}/v1/chat/completions"
            payload = self._payload(
                model, messages, None, temperature, max_tokens, stream=False,
                response_format=response_format, extra=extra,
            )
            last_error: LLMError | None = None
            for attempt in range(retries + 1):
                try:
                    response = post(
                        url,
                        json=payload,
                        timeout=(CONNECT_TIMEOUT, read_timeout),
                        headers=self._headers(),
                    )
                except requests.ConnectionError as exc:
                    last_error = LLMError("connection", self._connection_message(base))
                    if attempt < retries:
                        time.sleep(0.4)
                        continue
                    raise last_error from exc
                except requests.Timeout as exc:
                    last_error = LLMError("timeout", "The model did not answer in time.")
                    if attempt < retries:
                        continue
                    raise last_error from exc
                except requests.RequestException as exc:  # pragma: no cover - defensive
                    last_error = LLMError("connection", self._connection_message(base))
                    if attempt < retries:
                        continue
                    raise last_error from exc
                if response.status_code != 200:
                    error = classify_http_error(response.status_code, self._read_body(response))
                    if isinstance(error, (ContextLimitError, ToolsUnsupportedError)):
                        raise error
                    last_error = error
                    if attempt < retries:
                        time.sleep(0.4)
                        continue
                    raise error
                try:
                    data = response.json()
                except ValueError as exc:
                    raise LLMError("bad_response", "The model server returned an invalid response.") from exc
                choices = data.get("choices") if isinstance(data, dict) else None
                if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                    raise LLMError("bad_response", "The model server returned an empty response.")
                message = choices[0].get("message") or {}
                content = message.get("content") or message.get("reasoning_content") or ""
                return Completion(
                    text=str(content),
                    usage=_usage(data.get("usage")),
                    finish_reason=str(choices[0].get("finish_reason") or "") or None,
                )
            raise last_error or LLMError("http", "The model could not handle that request.")

    def _little_complete(
        self, messages: list[dict[str, Any]], max_tokens: int, temperature: float, abort: threading.Event | None,
    ) -> Completion | None:
        """The little helper's answer to a background job (memory, summary: see ``mind.little.background``), or
        None when this call is no such job or the little helper cannot take it: Kiwi Mind then answers."""
        from .mind.little import LittleError, current_job

        job = current_job()
        if job is None or _has_pictures(messages):
            return None
        mind = self.mind()
        trained = (job.kind == "memory" and job.messages is not None and job.convert is not None
                   and not job.as_json and mind.memory_expert.available())
        workers = (mind.memory_expert, mind.little) if trained else (mind.little,)
        for worker in workers:
            try:
                prompt = job.messages or messages
                if worker is mind.memory_expert:
                    # The expert learned the direct prompt. The stock model keeps the examples.
                    prompt = [prompt[0], prompt[-1]]
                done = worker.complete(
                    prompt, max_tokens=max_tokens, temperature=temperature, abort=abort,
                    defer=job.defer, as_json=job.as_json,
                )
                if job.convert is None:
                    return done
                text = done.text.rpartition("\n")[0] if done.finish_reason == "length" else done.text
                converted = job.convert(text)
                if worker is mind.memory_expert and (
                    done.finish_reason == "length"
                    or (text.strip().casefold() != "none" and not json.loads(converted).get("ops"))
                ):
                    raise LittleError("the memory expert did not return a complete grounded result")
                return Completion(text=converted, usage=done.usage, finish_reason="stop")
            except LittleError as exc:
                log.debug("trying the next worker for a %s job: %s", job.kind, exc)
        return None

    def complete_json(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 900,
        temperature: float = 0.0,
        read_timeout: int = COMPLETE_READ_TIMEOUT,
        retries: int = 1,
        response_format: dict[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
        abort: threading.Event | None = None,
    ) -> Any:
        """JSON from a utility call, or None. With ``abort``, TurnAborted propagates."""
        try:
            completion = self.complete(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                read_timeout=read_timeout,
                retries=retries,
                response_format=response_format,
                extra=extra,
                **({"abort": abort} if abort is not None else {}),
            )
        except LLMError as exc:
            log.debug("complete_json failed: %s", exc.message)
            return None
        text = strip_reasoning(completion.text)
        if completion.finish_reason == "length":
            # Cut off by max_tokens: a leniently repaired tail ("User lives in Berl")
            # would be stored as fact, so only fully closed JSON is trusted.
            try:
                return json.loads(text.strip().removeprefix("```json").strip("`").strip())
            except ValueError:
                log.debug("complete_json: truncated JSON reply ignored")
                return None
        return parse_json_loose(text)

    # --- capability catalog, vision, embeddings, load control -------------
    # Serving primitives consumed by the routing layers. Selection policy
    # (which helper model to run) is NOT here; see routing.py.

    def _native_models(self) -> list[dict[str, Any]]:
        """File facts for the engine's models; [] for an attached server (optional metadata)."""
        return self.direct_engine().native_entries() if self.direct_on() else []

    def _fetch_raw_models(self) -> list[dict[str, Any]]:
        if self.direct_on():
            engine = self.direct_engine()
            if not engine.has_runtime():
                from .engine import NO_RUNTIME

                raise LLMError("no_engine", NO_RUNTIME)
            return engine.raw_entries()
        base = self.server_url()
        try:
            response = requests.get(f"{base}/v1/models", timeout=(CONNECT_TIMEOUT, 15), headers=self._headers())
        except requests.Timeout as exc:
            raise LLMError("timeout", "The model server did not answer in time.") from exc
        except requests.RequestException as exc:
            raise LLMError("connection", self._connection_message(base)) from exc
        if response.status_code != 200:
            raise LLMError("http", "The model server did not return a model list.", response.status_code)
        try:
            payload = response.json()
        except ValueError as exc:
            raise LLMError("bad_response", "The model server returned an invalid model list.") from exc
        data = payload.get("data") if isinstance(payload, dict) else None
        return [self._described(base, raw) for raw in data or [] if isinstance(raw, dict) and raw.get("id")]

    def _described(self, base: str, raw: dict[str, Any]) -> dict[str, Any]:
        """What a plain llama.cpp ``/v1/models`` item leaves out (window, tools, vision),
        read from ``/props``. An item that already describes itself is used as it is."""
        if "max_context_length" in raw or "capabilities" in raw:
            return raw
        entry = dict(raw)
        status = raw.get("status") if isinstance(raw.get("status"), dict) else {}
        entry.setdefault("state", "not-loaded" if status.get("value") == "unloaded" else "loaded")
        props = self._server_props(base, str(raw["id"]))
        generation = props.get("default_generation_settings")
        meta = raw.get("meta") if isinstance(raw.get("meta"), dict) else {}
        window = _int((generation or {}).get("n_ctx") if isinstance(generation, dict) else None) or _int(meta.get("n_ctx_train"))
        if window:
            entry["max_context_length"] = entry["loaded_context_length"] = window
        template = str(props.get("chat_template") or "").lower()
        capabilities = ["tool_use"] if "tools" in template or "tool_call" in template else []
        modalities = props.get("modalities") if isinstance(props.get("modalities"), dict) else {}
        if modalities.get("vision"):
            entry["type"] = "vlm"
            capabilities.append("vision")
        entry["capabilities"] = capabilities
        return entry

    def _server_props(self, base: str, model_id: str) -> dict[str, Any]:
        with self._lock:
            cached = self._props.get(model_id)
        if cached is not None:
            return cached
        try:
            response = requests.get(
                f"{base}/props", params={"model": model_id}, timeout=(CONNECT_TIMEOUT, 5), headers=self._headers()
            )
            props = response.json() if response.status_code == 200 else {}
        except (requests.RequestException, ValueError):  # optional facts: never fail the list over them
            props = {}
        props = props if isinstance(props, dict) else {}
        with self._lock:
            self._props[model_id] = props
        return props

    def catalog(self, force: bool = False) -> list[dict[str, Any]]:
        """ALL installed models (chat + vision + embeddings), capability-annotated.

        Unlike :meth:`list_models` (the UI's chat picker), nothing is filtered
        out, and each entry carries ``vision``/``audio``/``embeddings``/
        ``params_b``/``est_memory_gb`` from :mod:`kiwibro.capabilities`.
        """
        entries: list[dict[str, Any]] = []
        for raw in self._fetch_raw_models():
            entry = normalize_model(raw) or {
                "id": raw.get("id"), "name": raw.get("id"),
                "type": raw.get("type") or "embeddings",
                "state": "loaded" if raw.get("state") == "loaded" else "not-loaded",
                "context": _int(raw.get("loaded_context_length"))
                or _int(raw.get("max_context_length")) or 2048,
                "tools": False, "vision": False,
                "capabilities": raw.get("capabilities") or [],
                "publisher": raw.get("publisher") or "",
                "quantization": raw.get("quantization") or "",
            }
            entries.append(entry)
        return [caps.infer_capabilities(e) for e in merge_native_metadata(entries, self._native_models())]

    def complete_vision(
        self,
        *,
        model: str,
        prompt: str,
        image_data_uris: list[str],
        system: str | None = None,
        max_tokens: int = 900,
        temperature: float = 0.0,
        read_timeout: int = COMPLETE_READ_TIMEOUT,
        extra: Mapping[str, Any] | None = None,
    ) -> Completion:
        """One non-streaming vision call. ``image_data_uris``: ``data:image/...;base64,...``."""
        uris = [u for u in image_data_uris if isinstance(u, str) and u.startswith("data:image/")]
        if not uris:
            raise LLMError("bad_request", "No valid image data was provided.")
        if len(uris) > 4 or sum(len(u) for u in uris) > 12_000_000:
            raise LLMError("bad_request", "Too much image data for one request.")
        parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        parts += [{"type": "image_url", "image_url": {"url": uri}} for uri in uris]
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": parts})
        return self.complete(
            model=model, messages=messages, max_tokens=max_tokens,
            temperature=temperature, read_timeout=read_timeout, retries=0, extra=extra,
        )

    def embed(
        self,
        *,
        model: str,
        texts: list[str],
        read_timeout: int = 120,
    ) -> list[list[float]]:
        """Embed texts via ``/v1/embeddings``; returns vectors in input order."""
        if not texts:
            return []
        with self._serving(model) as (base, post):
            try:
                response = post(
                    f"{base}/v1/embeddings",
                    json={"model": model, "input": texts},
                    timeout=(CONNECT_TIMEOUT, read_timeout),
                    headers=self._headers(),
                )
            except requests.ConnectionError as exc:
                raise LLMError("connection", self._connection_message(base)) from exc
            except requests.RequestException as exc:
                raise LLMError("timeout", "The model did not answer in time.") from exc
            if response.status_code != 200:
                raise classify_http_error(response.status_code, self._read_body(response))
            try:
                payload = response.json()
            except ValueError as exc:
                raise LLMError("bad_response", "The model server returned an invalid embedding response.") from exc
            data = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(data, list):
                raise LLMError("bad_response", "The model server returned no embeddings.")
            ordered = sorted(
                (d for d in data if isinstance(d, dict)),
                key=lambda d: d.get("index") if isinstance(d.get("index"), int) else 0,
            )
            return [[float(v) for v in d.get("embedding") or []] for d in ordered]

    def load_model(self, model: str, context_length: int | None = None, parallel: int | None = None) -> bool:
        """Start ``model`` now (optionally with a window size). False for an attached
        server, which loads what it was started with."""
        if not self.direct_on():
            return False
        loaded = self.direct_engine().load(model, context_length, parallel)
        self.clear_cache()
        return loaded

    def loaded_instance(self, model: str) -> str | None:
        """The id requests should use for ``model`` once it is loaded."""
        return self.direct_engine().canonical(model) if self.direct_on() else None

    def unload_model(self, model: str) -> bool:
        """Stop ``model``'s server and free its memory (False for an attached server)."""
        if not self.direct_on():
            return False
        unloaded = self.direct_engine().unload(model)
        self.clear_cache()
        return unloaded
