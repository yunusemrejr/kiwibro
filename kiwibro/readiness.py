"""Model readiness: the selected model is loaded with a working window and the
prompt prefix of the next request is prefilled before the user sends anything.

Measured on this laptop (Ryzen 5 7530U, CPU only): Kiwibro's
stable prefix (identity + the auto tool set) is ~4.7k tokens. With
``liquid/lfm2.5-1.2b`` the first request took 47 s cold and 6 s once that prefix
was in the server's KV cache. So opening Kiwibro, picking a model or opening a
chat starts one background job:

1. **Load** the model explicitly when it is not loaded (or is loaded with a
   window too small to work in). The server's just-in-time load uses the model's
   own defaults — sometimes a single parallel slot, where any background call
   (memory, titles) evicts the chat's cache.
2. **Warm**: send the exact leading messages of the next request (system
   prompt + tools, plus the chat's history when a chat is open) with
   ``max_tokens=1``, so the real request only prefills the new message.

A turn that starts while a job prefills the same prefix waits for it instead
of prefilling the same tokens again in another slot; a job for some other chat
is cancelled so it never competes with a live reply.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

from . import inference, routing
from .engine import EngineError
from .llm import LLMError, TurnAborted, bind_turn
from .mind import KIWIMIND
from .mind.native_generic import NATIVE_FORMAT, NATIVE_MODEL

log = logging.getLogger(__name__)

TARGET_CONTEXT = 32768  # window Kiwibro loads models with (capped by the model's maximum)
MIN_CONTEXT = 16384  # a loaded model below this is reloaded larger while nothing is running
LOAD_LADDER = (32768, 16384, 8192)  # tried in order when the server's memory guardrails refuse
PARALLEL_SLOTS = 4  # one slot for the chat, others for background calls (shared KV pool)
WARM_HISTORY_TOKENS = 24000  # longer chats are not prefilled ahead of time
# Warming an opened chat is speculative: it is wasted when the chat is only read. So it
# may take at most this long at the model's measured prefill speed (a 24k-token chat is
# ~7 minutes of every CPU core at 54 tok/s; on an iGPU at ~95 tok/s about 4).
WARM_MAX_S = 180.0
WARM_MIN_TOKENS = 6000
_WARM_MEMO = 32


def warm_limit(model: str) -> int:
    """The longest chat (in tokens) worth prefilling before the user sends anything."""
    tokens = int(inference.SPEEDS.prefill_tps(model) * WARM_MAX_S)
    return max(WARM_MIN_TOKENS, min(WARM_HISTORY_TOKENS, tokens))

PHASES = ("idle", "loading", "warming", "ready", "error")

PrefixFn = Callable[[str, "str | None"], "tuple[list[dict[str, Any]], list[dict[str, Any]] | None, dict[str, Any]] | None"]


def signature(model: str, messages: list[dict[str, Any]], tools: Any, extra: Any, context: Any = None) -> str:
    """Identity of one prefix on one loaded instance (a reload empties the cache)."""
    encoded = json.dumps([model, context, messages, tools, extra], sort_keys=True, ensure_ascii=False)
    return hashlib.blake2b(encoded.encode("utf-8"), digest_size=16).hexdigest()


def load_sizes(max_context: int) -> list[int]:
    """Windows to try for an explicit load, largest first, never above the model's maximum."""
    if max_context <= 0:
        return list(LOAD_LADDER)
    sizes = [min(size, max_context) for size in LOAD_LADDER]
    return list(dict.fromkeys(sizes))


_UNSET = object()


def _tools_sig(tools: Any) -> str:
    encoded = json.dumps(tools or [], sort_keys=True, ensure_ascii=False)
    return hashlib.blake2b(encoded.encode("utf-8"), digest_size=8).hexdigest()


@dataclass
class _Job:
    model: str | None
    conversation_id: str | None
    abort: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    tools_sig: str | None = None
    waiting_tools_sig: str | None = None


class Readiness:
    def __init__(
        self,
        llm: Any,
        prefix_fn: PrefixFn,
        *,
        busy_fn: Callable[[], int],
        on_job: Callable[[], None] | None = None,
        enabled: bool = True,
    ) -> None:
        self.llm = llm
        self._prefix = prefix_fn
        self._busy = busy_fn
        self._on_job = on_job  # e.g. pause background memory extraction: the user is waiting on this
        self.enabled = enabled
        self._lock = threading.Lock()
        self._pending: list[_Job] = []
        self._current: _Job | None = None
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._warm: OrderedDict[str, float] = OrderedDict()
        self._loaded: set[str] = set()  # models this worker loaded (and so may unload again)
        self._status: dict[str, Any] = {"model": None, "phase": "idle", "detail": "", "context_length": None}

    # --- public -------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def request(self, model: str | None = None, conversation_id: str | None = None) -> dict[str, Any]:
        """Queue a load + warm job (deduplicated). ``model=None`` means the selected model."""
        if not self.enabled:
            return self.status()
        with self._lock:
            wanted = (model, conversation_id)
            if (
                self._current
                and not self._current.abort.is_set()
                and (self._current.model, self._current.conversation_id) == wanted
            ):
                # Drop queued jobs for other models, while preserving any queued chat warm-up for this one.
                self._pending = [job for job in self._pending if job.model in (None, model)]
                return dict(self._status)
            if self._current is not None and (
                (model is not None and self._current.model not in (None, model))
                or (conversation_id is not None and self._current.conversation_id not in (None, conversation_id))
            ):
                # User switched model or chat: abort stale warm-up immediately instead of
                # waiting minutes for it to finish before starting the new selection.
                self._current.abort.set()
            if model is not None:
                self._pending = [job for job in self._pending if job.model == model and job.conversation_id is None][-1:]
            elif not any((job.model, job.conversation_id) == wanted for job in self._pending):
                # Newest request first; the base prefix (no chat) is shared by every chat.
                self._pending = [job for job in self._pending if job.conversation_id is None][-1:]
            if not any((job.model, job.conversation_id) == wanted for job in self._pending):
                self._pending.append(_Job(model, conversation_id))
            self._start_locked()
        self._wake.set()
        return self.status()

    def abort_current(self, *, keep: set[str] | None = None) -> _Job | None:
        """Stop any running or queued background warm-up (except models in ``keep``). Returns the aborted job."""
        aborted: _Job | None = None
        with self._lock:
            if keep:
                self._pending = [job for job in self._pending if job.model is None or job.model in keep]
                if self._current is not None and self._current.model not in keep:
                    self._current.abort.set()
                    aborted = self._current
            else:
                self._pending.clear()
                if self._current is not None:
                    self._current.abort.set()
                    aborted = self._current
        return aborted

    def cancel_and_release(
        self, *, keep: str | set[str] = "", model: str | None = None, preserve_current: bool = False
    ) -> dict[str, Any]:
        """Abort stale warm-up work and unload previously readiness-loaded models except ``keep``."""
        keep_keys = {k for k in (keep if isinstance(keep, set) else {keep}) if k}
        aborted = self.abort_current(keep=keep_keys if preserve_current else None)
        if aborted is not None and not aborted.done.is_set():
            aborted.done.wait(1.0)
        self._release_others(keep_keys)
        selected = model if model is not None else (keep if isinstance(keep, str) and keep else next(iter(keep_keys), None))
        with self._lock:
            if not keep_keys or (self._status.get("model") not in keep_keys and not preserve_current):
                self._status = {"model": selected, "phase": "idle", "detail": "", "context_length": None}
            return dict(self._status)

    def release_all(self) -> None:
        """Unload every model this worker loaded (the engine is switching: free their RAM)."""
        aborted = self.abort_current()
        if aborted is not None and not aborted.done.is_set():
            aborted.done.wait(1.0)
        self._release_others("")
        with self._lock:
            self._warm.clear()

    def invalidate(self) -> None:
        """Settings that shape the prefix changed: forget what was warmed."""
        with self._lock:
            self._warm.clear()

    def before_turn(
        self,
        model: str,
        conversation_id: str,
        *,
        abort: threading.Event | None = None,
        on_wait: Callable[[], None] | None = None,
        tools: Any = _UNSET,
    ) -> None:
        """Called by a turn before its first request: share the job's work or stop it."""
        with self._lock:
            self._pending.clear()
            job = self._current
        if job is None:
            return
        if job.model is not None and job.model != model:
            job.abort.set()
            return
        same_model = job.model in (None, model)
        turn_tools_sig = _tools_sig(tools) if tools is not _UNSET else None
        tools_mismatch = (
            turn_tools_sig is not None and job.tools_sig is not None and turn_tools_sig != job.tools_sig
        )
        if not same_model or job.conversation_id not in (None, conversation_id) or tools_mismatch:
            job.abort.set()  # another chat, model, or mismatched tool schema: never block a live reply
            return
        if turn_tools_sig is not None:
            job.waiting_tools_sig = turn_tools_sig
            # Re-check in case _run() set tools_sig concurrently while we were registering.
            if job.tools_sig is not None and job.tools_sig != turn_tools_sig:
                job.abort.set()
                return
        if not job.done.is_set() and on_wait is not None:
            on_wait()
        while not job.done.wait(0.25):
            if abort is not None and abort.is_set():
                return

    # --- worker -------------------------------------------------------------

    def _start_locked(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._loop, name="kiwibro-readiness", daemon=True)
            self._thread.start()

    def _set(self, **fields: Any) -> None:
        with self._lock:
            self._status.update(fields)

    def _loop(self) -> None:
        while True:
            self._wake.wait(30.0)
            self._wake.clear()
            while True:
                with self._lock:
                    if not self._pending:
                        self._current = None
                        break
                    job = self._pending.pop(0)
                    self._current = job
                try:
                    if not self._busy():  # a live reply prefills for itself
                        if self._on_job is not None:
                            self._on_job()
                        self._run(job)
                except Exception:  # readiness is an optimisation: never crash the worker
                    log.exception("model readiness job failed")
                    self._set(phase="error", detail="Could not prepare the model.")
                finally:
                    job.done.set()

    def _run(self, job: _Job) -> None:
        try:
            model = job.model or self.llm.lead_model()
        except LLMError as exc:
            self._set(model=job.model, phase="error", detail=exc.message, context_length=None)
            return
        job.model = model
        if job.abort.is_set():
            return
        own = model == KIWIMIND  # Kiwi Mind uses its pack's context and serving options.
        info = self.llm.model_info(model) if own else self._info(model, force=True)
        if job.abort.is_set():
            return
        if info is None:
            self._set(model=model, phase="error", detail=f"{model} is not installed.")
            return
        if not own:
            info = self._ensure_loaded(model, info, job)
        if job.abort.is_set():
            return
        context = (info.get("loaded_config") or {}).get("context_length") or info.get("context")
        settings = getattr(self.llm, "_settings", lambda: {})()
        prefix = None if settings.get("simple_mode") else self._prefix(model, job.conversation_id)
        if prefix is None:
            if own and info.get("engine") == NATIVE_FORMAT and os.environ.get("KIWIMIND_AUTOSTART", "1") != "0":
                # Auto tool selection has no known prefix. Load the verified pack while the window opens.
                engine = self.llm.direct_engine()
                server = engine.loaded(NATIVE_MODEL)
                if server is None:
                    if job.abort.is_set():
                        return
                    self._set(model=model, phase="loading", detail="Loading the model", context_length=context)
                    try:
                        server = engine.ensure(NATIVE_MODEL)
                    except EngineError as exc:
                        if job.abort.is_set():
                            self._set(phase="idle", detail="")
                        else:
                            self._set(phase="error", detail=str(exc))
                        return
                context = server.context_length
            self._set(model=model, phase="ready", detail="", context_length=context)
            return
        messages, tools, extra = prefix
        key = signature(model, messages, tools, extra, context if info.get("state") == "loaded" else None)
        with self._lock:
            warmed = key in self._warm
        if warmed and info.get("state") == "loaded":
            self._set(model=model, phase="ready", detail="", context_length=context)
            return
        job.tools_sig = _tools_sig(tools)
        if job.waiting_tools_sig is not None and job.waiting_tools_sig != job.tools_sig:
            # A live turn waited for model load with different tools: yield immediately instead of
            # warming a prefix the turn cannot reuse.
            self._set(phase="ready", detail="", context_length=context)
            return
        self._set(model=model, phase="warming", detail="Reading the conversation" if job.conversation_id
                  else "Getting ready", context_length=context)
        reuse = inference.PREFIX_TRACKER.observe(model, messages, tools, extra)
        started = time.monotonic()
        if model == KIWIMIND:
            inference.PREFIX_TRACKER.release(model)  # until it is read, what the slot holds is not known
        try:
            bind_turn(job.conversation_id)  # Kiwi Mind: warm this chat's own cache slot
            self.llm.prefill(model=model, messages=messages, tools=tools, extra=extra or None, abort=job.abort)
        except TurnAborted:
            with self._lock:
                if self._status.get("model") in (None, model):
                    self._status.update(phase="ready", detail="")
            return
        except LLMError as exc:
            log.info("warm-up for %s failed: %s", model, exc.message)
            if not job.abort.is_set():
                self._set(phase="error", detail=exc.message)
            return
        if job.abort.is_set():
            return
        if model == KIWIMIND:  # the turn that follows keeps to the tool block and thinking switch read here
            inference.PREFIX_TRACKER.hold(model, tools, extra, self.llm.mind_server())
        elapsed_ms = int((time.monotonic() - started) * 1000)
        inference.SPEEDS.note(
            model,
            new_tokens=int(reuse.get("prompt_tokens_est", 0)) - int(reuse.get("reused_tokens_est", 0)),
            ttft_ms=elapsed_ms, tokens_per_s=None,
        )
        info = (info if own else self._info(model, force=True)) or info
        context = (info.get("loaded_config") or {}).get("context_length") or info.get("context")
        with self._lock:
            self._warm[signature(model, messages, tools, extra, context)] = time.time()
            while len(self._warm) > _WARM_MEMO:
                self._warm.popitem(last=False)
        log.info("warmed %s (%s, ~%s new tokens) in %.1fs", model,
                 "chat " + job.conversation_id if job.conversation_id else "base prefix",
                 reuse.get("prompt_tokens_est"), elapsed_ms / 1000)
        self._set(phase="ready", detail="", context_length=context)

    def _release_others(self, keep: str | set[str]) -> None:
        """Unload the models this worker loaded for an earlier selection: each holds
        gigabytes of RAM, and a CPU laptop with two 4B models resident swaps. Models the
        user loaded in the server, and helpers leased by routing, are never touched; jobs
        only run while no reply streams, so none of these is in use."""
        keep_keys = {k for k in (keep if isinstance(keep, set) else {keep}) if k}
        with self._lock:
            stale = list(self._loaded - keep_keys)
        label = next(iter(keep_keys), "")
        for model in stale:
            if self.llm.unload_model(model):
                with self._lock:
                    self._loaded.discard(model)
                log.info("unloaded %s: %s is the selected model now", model, label)

    def _info(self, model: str, *, force: bool = False) -> dict[str, Any] | None:
        try:
            models = self.llm.list_models(force=force)
        except LLMError:
            return None
        return next((m for m in models if m.get("id") == model or m.get("key") == model), None)

    def _ensure_loaded(self, model: str, info: dict[str, Any], job: _Job) -> dict[str, Any]:
        """Load (or enlarge) the model's window; on any refusal the server's JIT load remains."""
        max_context = int(info.get("max_context") or 0)
        if info.get("state") == "loaded":
            current = int((info.get("loaded_config") or {}).get("context_length") or info.get("context") or 0)
            target = min(TARGET_CONTEXT, max_context)
            if current >= MIN_CONTEXT or target <= current or self._busy():
                return info
            self._set(model=model, phase="loading", detail=f"Enlarging the window to {target // 1024}K")
            try:
                routing.reload_with_context(self.llm, info, target)
            except LLMError as exc:
                log.info("could not enlarge %s: %s", model, exc.message)
            return self._info(model, force=True) or info
        self._set(model=model, phase="loading", detail="Loading the model", context_length=None)
        key = str(info.get("key") or model)
        self._release_others(key)  # first: two models resident at once may not fit in memory
        if job.abort.is_set():
            return info
        for size in load_sizes(max_context):
            if job.abort.is_set():
                break
            if self.llm.load_model(key, size, parallel=PARALLEL_SLOTS):
                should_unload = False
                with self._lock:
                    if job.abort.is_set():
                        should_unload = True
                    else:
                        self._loaded.add(key)
                if should_unload:
                    self.llm.unload_model(key)
                    return info
                break
            if callable(getattr(self.llm, "direct_on", None)) and not self.llm.direct_on():
                break  # an attached server loads what it was started with
        return self._info(model, force=True) or info
