"""Regression tests for helper selection/activation, readiness preemption,
presence warm-up cancellation, settings cache race, engine arch-skip, and DB indexes."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from kiwibro import create_app
from kiwibro.db import Database
from kiwibro.engine import DirectEngine, LocalModel, Runtime, Server, _Crashed
from kiwibro.mind.service import Mind
from kiwibro.presence import Presence
from kiwibro.readiness import Readiness
from test_readiness import FakeLLM, wait_phase


def test_native_mind_describe_reports_selected_helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chosen: dict[str, Any] | None = {"id": "nanbeige/nanbeige4.3-3b", "name": "Nanbeige 4.3 3B"}

    class StubNative:
        def direct_engine(self) -> Any:
            return SimpleNamespace(loaded=lambda _m: None)

        def unload(self) -> None:
            pass

    mind = Mind(tmp_path, helper=lambda: chosen, helper_stream=lambda **_: None, native_engine=lambda: StubNative().direct_engine())
    monkeypatch.setattr(mind, "_native_health", lambda: {"ok": True, "usable": True, "running": False, "pid": None, "reason": ""})

    desc = mind.describe()
    assert desc["helper"] == {"id": "nanbeige/nanbeige4.3-3b", "name": "Nanbeige 4.3 3B"}

    chosen = None
    assert mind.describe()["helper"] is None


def test_settings_provider_does_not_hide_concurrent_write(tmp_path: Path) -> None:
    app = create_app({"TESTING": True, "KIWIBRO_DATA_DIR": str(tmp_path), "KIWIBRO_WORKSPACE": str(tmp_path / "ws")})
    svc = app.extensions["kiwibro"]
    svc.db.set_setting("model", "model-a")
    assert svc.settings_provider()["model"] == "model-a"

    # Simulate a write occurring while get_settings() is reading an older snapshot.
    real_get = svc.db.get_settings
    raced = {"done": False}

    def racing_get(defaults: dict[str, Any]) -> dict[str, Any]:
        snap = real_get(defaults)
        if not raced["done"]:
            raced["done"] = True
            svc.db.set_setting("model", "model-b")
        return snap

    svc.db.get_settings = racing_get  # type: ignore[method-assign]
    svc.db.set_setting("model", "model-a-2")  # bump version to trigger refresh
    _ = svc.settings_provider()
    # The next read MUST observe the newer version written during the race, not stay stuck.
    assert svc.settings_provider()["model"] == "model-b"


def test_select_model_defers_fallback_helper_and_cancels_on_none(env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(type(env.svc.llm.mind()), "usable", lambda self: True)
    requested: list[tuple[str | None, str | None]] = []
    cancelled: list[str] = []

    monkeypatch.setattr(env.svc.agent.readiness, "request", lambda m=None, c=None: requested.append((m, c)) or {"phase": "loading", "model": m})
    monkeypatch.setattr(
        env.svc.agent.readiness,
        "cancel_and_release",
        lambda keep="", model=None, preserve_current=False: cancelled.append(keep) or {"phase": "idle", "model": model},
    )

    # Helper selected while Kiwi Mind leads (helper_leads=False): persist without eager load, preserving KIWIMIND.
    resp = env.client.post("/api/models/select", json={"id": "fake-1"})
    assert resp.status_code == 200
    assert env.svc.settings_provider()["model"] == "fake-1"
    assert requested == []
    assert cancelled == [{"kiwimind", "fake-1"}]

    # Selecting "none" clears helper, releases helpers while preserving Kiwi Mind, and prepares Kiwi Mind.
    resp = env.client.post("/api/models/select", json={"id": "none"})
    assert resp.status_code == 200
    assert env.svc.settings_provider()["model"] == "none"
    assert cancelled[-1] == {"kiwimind"}
    assert requested == [(None, None)]

    # When helper_leads=True, selecting a helper eagerly prepares it.
    env.settings_patch({"helper_leads": True})
    requested.clear()
    resp = env.client.post("/api/models/select", json={"id": "fake-1"})
    assert resp.status_code == 200
    assert requested == [("fake-1", None)]


def test_readiness_preempts_on_model_switch_and_tools_mismatch() -> None:
    llm = FakeLLM(state="loaded")
    llm.gate = threading.Event()
    ready = Readiness(
        llm,
        lambda m, c: ([{"role": "system", "content": "s"}, {"role": "user", "content": "…"}], [{"name": "a"}], {}),
        busy_fn=lambda: 0,
    )
    ready.request("m", conversation_id="c1")
    assert llm.started.wait(5)

    # A turn with a different tool list must preempt immediately instead of blocking on a mismatched warm-up.
    t0 = time.monotonic()
    ready.before_turn("m", "c1", tools=[{"name": "b"}])
    assert time.monotonic() - t0 < 1.0
    wait_phase(ready, "ready")

    # Switching to a different model also aborts an active warm-up immediately.
    llm.started.clear()
    llm.gate = threading.Event()
    ready.request("m", conversation_id="c1")
    assert llm.started.wait(5)
    t1 = time.monotonic()
    ready.abort_current()
    wait_phase(ready, "ready")
    assert time.monotonic() - t1 < 1.0


def test_presence_aborts_readiness_when_window_gone() -> None:
    now = [100.0]
    aborted = threading.Event()
    stopped: list[float] = []
    presence = Presence(
        busy=lambda: False,
        stop_idle=lambda s: stopped.append(s) or 1,
        on_gone=aborted.set,
        clock=lambda: now[0],
        close_grace_s=10.0,
    )
    presence.closing()
    now[0] += 12.0
    assert presence.check() == 1
    assert aborted.is_set()
    assert stopped == [20.0]


def test_engine_skips_unsupported_arch_runtime_and_preserves_adapters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine = DirectEngine(lambda: {}, data_dir=tmp_path)
    r_bad = Runtime("/fake/b12443/llama-server", "b12443", "vulkan", "kiwibro")
    r_good = Runtime("/fake/2.83.0/llama-server", "2.83.0", "vulkan", "found")
    model = LocalModel(
        id="unsloth/inkling-2-mini", path=str(tmp_path / "inkling.gguf"), size_bytes=100,
        publisher="unsloth", repo="inkling-2-mini", source="lmstudio", name="inkling-2-mini",
        arch="inkling2_loop", quantization="IQ1_S", params="1B", context_length=32768,
    )
    fake_adapter = SimpleNamespace(name="test-lora", path=str(tmp_path / "a.gguf"))
    monkeypatch.setattr(engine, "_runtimes", lambda: [r_bad, r_good])
    monkeypatch.setattr(engine, "adapters_for", lambda _m: (fake_adapter,))

    calls: list[tuple[str, bool, int]] = []

    def fake_launch(runtime: Runtime, m: LocalModel, ctx: int, par: int, speculative: bool = True, loras: tuple = ()) -> Server:
        calls.append((runtime.path, speculative, len(loras)))
        if runtime.path == r_bad.path:
            raise _Crashed("llama.cpp stopped: error loading model: unknown model architecture: 'inkling2_loop'")
        proc = SimpleNamespace(poll=lambda: None, pid=999999, terminate=lambda: None, kill=lambda: None, wait=lambda _t=None: 0)
        return Server(m, runtime, proc, 12345, ctx, par, 4, str(tmp_path / "srv.log"), "GPU", loras)

    monkeypatch.setattr(engine, "_launch", fake_launch)
    srv = engine._start(model, 32768, 4)
    assert srv.runtime.path == r_good.path
    # Never retried r_bad with speculative=False and never poisoned adapters over an arch error.
    assert calls == [(r_bad.path, True, 1), (r_good.path, True, 1)]
    assert model.id not in engine._bad_adapters
    assert (r_bad.path, r_bad.version, "inkling2_loop") in engine._unsupported_arch
    assert engine._preferred_runtime[(model.id, True, None)] == r_good.path
    engine._servers.clear()


def test_readiness_a_b_a_switch_only_warms_a() -> None:
    """Selecting A -> B -> A while A is still loading/warming must end on A, never B."""
    llm = FakeLLM(state="loaded")
    llm.model.update(id="A", key="A")
    llm.list_models = lambda force=False: [
        {"id": "A", "key": "A", "state": "loaded", "context": 32768, "max_context": 32768, "loaded_config": {"context_length": 32768}},
        {"id": "B", "key": "B", "state": "loaded", "context": 32768, "max_context": 32768, "loaded_config": {"context_length": 32768}},
    ]
    llm.gate = threading.Event()
    ready = Readiness(
        llm,
        lambda m, c: ([{"role": "system", "content": f"s-{m}"}, {"role": "user", "content": "…"}], None, {}),
        busy_fn=lambda: 0,
    )
    ready.request("A")
    assert llm.started.wait(5)
    # Rapidly switch to B, then back to A before A's aborted prefill exits.
    ready.request("B")
    ready.request("A")
    llm.gate.set()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        st = ready.status()
        if st["phase"] == "ready" and st["model"] == "A" and ready._current is None and not ready._pending:
            break
        time.sleep(0.02)
    assert ready.status()["model"] == "A"
    assert [p["model"] for p in llm.prefills][-1] == "A"
    assert "B" not in [p["model"] for p in llm.prefills]


def test_engine_timeout_error_does_not_retry_other_runtimes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kiwibro.engine import EngineError

    engine = DirectEngine(lambda: {}, data_dir=tmp_path)
    r1 = Runtime("/fake/r1/llama-server", "b1", "vulkan", "kiwibro")
    r2 = Runtime("/fake/r2/llama-server", "b2", "cpu", "found")
    model = LocalModel(
        id="test/slow", path=str(tmp_path / "slow.gguf"), size_bytes=100,
        publisher="test", repo="slow", arch="llama",
    )
    monkeypatch.setattr(engine, "_runtimes", lambda: [r1, r2])
    monkeypatch.setattr(engine, "adapters_for", lambda _m: ())
    seen: list[str] = []

    def fake_launch(runtime: Runtime, *args: Any, **kwargs: Any) -> Server:
        seen.append(runtime.path)
        raise EngineError("llama.cpp did not finish loading in time.")

    monkeypatch.setattr(engine, "_launch", fake_launch)
    with pytest.raises(EngineError, match="did not finish loading"):
        engine._start(model, 32768, 4)
    assert seen == [r1.path]


def test_engine_log_tail_surfaces_specific_root_cause(tmp_path: Path) -> None:
    log_file = tmp_path / "srv.log"
    log_file.write_text(
        "0.00.272 E llama_model_load: error loading model: unknown model architecture: 'inkling2_loop'\n"
        "0.00.332 E srv server_run_i: exiting due to model loading error\n",
        encoding="utf-8",
    )
    srv = SimpleNamespace(log_path=str(log_file))
    tail = DirectEngine._log_tail(srv)  # type: ignore[arg-type]
    assert "unknown model architecture" in tail


def test_db_migration_v11_creates_hot_indexes(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    db.initialize()
    with db.connect() as conn:
        indexes = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert "idx_conversations_pinned_updated" in indexes
    assert "idx_usage_conversation_created" in indexes
    # Closing the cached thread-local handle must reconnect cleanly on the next call.
    db._thread_connection().close()
    with db.connect() as conn:
        assert conn.execute("SELECT 1").fetchone()[0] == 1
