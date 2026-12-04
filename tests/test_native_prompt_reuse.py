"""Native one-slot prompt reuse and thinking decisions."""

import pytest

from kiwibro import inference
from kiwibro.llm import ChatResult, ContextLimitError
from kiwibro.mind import KIWIMIND
import test_backend
from test_backend import Env, chat_events, tool_call_result
from test_mind_little import native_client, MESSAGES
from test_native_prompt import INFO

env = test_backend.env
SERVER = 4242
QUESTION = "Explain why the sky is blue in two lines."


@pytest.fixture(autouse=True)
def clear_tracker(monkeypatch):
    monkeypatch.setattr(inference, "SPEEDS", inference.SpeedBook())
    inference.PREFIX_TRACKER.forget()
    yield
    inference.PREFIX_TRACKER.forget()


@pytest.fixture
def native(env: Env, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(env.svc.llm, "resolve_model", lambda _requested=None: KIWIMIND)
    monkeypatch.setattr(env.svc.llm, "model_info", lambda _model: INFO)
    monkeypatch.setattr(env.svc.llm, "mind_server", lambda: SERVER)
    env.settings_patch({"reasoning": "auto"})
    env.fake.stream_script = [ChatResult(content="A response from the model.", finish_reason="stop")]


def hold_catalog(env, thinking):
    agent = env.svc.agent
    catalog = agent._tool_list(KIWIMIND, agent._settings(), INFO)
    assert catalog
    options = dict(inference.TEMPLATE_THINKING) if thinking else {
        **inference.NO_THINKING, "chat_template_kwargs": {"enable_thinking": False},
    }
    inference.PREFIX_TRACKER.hold(KIWIMIND, catalog, options, SERVER)
    return catalog


def request(env, message):
    chat_events(env, message)
    assert env.fake.stream_calls
    return env.fake.stream_calls[0]


def evidence(call):
    return f"tools={len(call['tools'] or [])}, extra={call['extra']!r}"


@pytest.mark.parametrize("switch", [True, False, None])
def test_hold_records_rendered_top_and_switch(switch):
    tracker = inference.PrefixTracker()
    tools = [{"type": "function", "function": {"name": "example"}}]
    options = {} if switch is None else {"chat_template_kwargs": {"enable_thinking": switch}}
    tracker.hold("model", tools, options, SERVER, now=100)
    top = tracker.held("model", SERVER, now=100)
    assert isinstance(top, inference.HeldTop)
    assert top.thinking is switch
    assert top.salt == inference.top_salt(tools, options)


def test_held_requires_live_same_server_and_is_cleared():
    tracker = inference.PrefixTracker()
    tracker.hold("model", None, {}, SERVER, now=100)
    assert tracker.held("model", SERVER + 1, now=100) is None
    assert tracker.held("model", None, now=100) is None
    assert tracker.held("model", SERVER, now=100 + inference.HELD_FOR_S) is not None
    assert tracker.held("model", SERVER, now=101 + inference.HELD_FOR_S) is None
    tracker.release("model")
    assert tracker.held("model", SERVER, now=100) is None
    tracker.hold("model", None, {}, SERVER, now=100)
    tracker.forget("model")
    assert tracker.held("model", SERVER, now=100) is None
    tracker.hold("model", None, {}, SERVER, now=100)
    tracker.hold("model", None, {}, None, now=100)
    assert tracker.held("model", SERVER, now=100) is None


def test_reasoning_limit_and_prefill_speed():
    message = "why is the sky blue"
    assert inference.turn_reasoning("auto", message, previous=False, prompt_tokens=3000) is False
    assert inference.turn_reasoning("auto", message, previous=False, prompt_tokens=3000, limit=4000) is True
    assert inference.turn_reasoning("on", "hi", previous=False, prompt_tokens=3000, limit=0) is True
    assert inference.turn_reasoning("off", message, previous=True, prompt_tokens=3000, limit=0) is False
    speeds = inference.SpeedBook()
    assert speeds.switch_limit("model") == inference.SWITCH_PREFILL_TOKENS
    speeds.note("model", new_tokens=1000, ttft_ms=1000, tokens_per_s=None)
    assert speeds.switch_limit("model") == int(1000 * inference.SWITCH_PREFILL_S)


def test_cold_small_talk_omits_tools(env, native):
    call = request(env, "hi")
    assert not call["tools"], evidence(call)
    assert "tool_choice" not in (call["extra"] or {}), evidence(call)


def test_warm_small_talk_mutes_catalog(env, native):
    catalog = hold_catalog(env, False)
    call = request(env, "hi")
    assert call["tools"] == catalog, evidence(call)
    assert call["extra"]["tool_choice"] == "none", evidence(call)
    assert call["extra"]["chat_template_kwargs"] == {"enable_thinking": False}, evidence(call)


def test_muted_catalog_does_not_execute_tool_calls(env, native):
    catalog = hold_catalog(env, False)
    env.fake.stream_script = [
        tool_call_result("write_file", {"path": "x.txt", "content": "y"}),
        ChatResult(content="Hello."),
    ]
    events, _ = chat_events(env, "hi")
    call = env.fake.stream_calls[0]
    assert call["tools"] == catalog and call["extra"]["tool_choice"] == "none", evidence(call)
    assert not (env.workspace / "x.txt").exists(), events
    assert not any(kind == "tool_result" and data.get("name") == "write_file"
                   for kind, data in events), events


def test_muted_catalog_context_limit_retries_without_tools(env, native):
    catalog = hold_catalog(env, False)
    env.fake.stream_script = [ContextLimitError(), ChatResult(content="Hello.", finish_reason="stop")]
    chat_events(env, "hi")
    assert len(env.fake.stream_calls) == 2
    first, second = env.fake.stream_calls
    assert first["tools"] == catalog, evidence(first)
    assert first["extra"]["tool_choice"] == "none", evidence(first)
    assert not second["tools"], evidence(second)
    assert "tool_choice" not in (second["extra"] or {}), evidence(second)


def test_warm_off_keeps_thinking_off_for_question(env, native):
    assert inference.wants_reasoning("auto", QUESTION)
    hold_catalog(env, False)
    call = request(env, QUESTION)
    assert call["extra"]["chat_template_kwargs"]["enable_thinking"] is False, evidence(call)


def test_cold_question_turns_thinking_on(env, native):
    assert inference.wants_reasoning("auto", QUESTION)
    call = request(env, QUESTION)
    assert call["extra"].get("chat_template_kwargs", {}).get("enable_thinking") is True, evidence(call)
    assert call["extra"].get("thinking_budget_tokens", 1) > 0, evidence(call)


def test_explicit_on_overrides_warm_off(env, native):
    env.settings_patch({"reasoning": "on"})
    hold_catalog(env, False)
    call = request(env, "hi")
    assert call["extra"].get("chat_template_kwargs", {}).get("enable_thinking") is True, evidence(call)
    assert call["extra"].get("thinking_budget_tokens", 1) > 0, evidence(call)


def test_working_turn_may_switch_warm_thinking_off(env, native):
    message = "list the files here"
    assert not inference.wants_reasoning("auto", message)
    hold_catalog(env, True)
    call = request(env, message)
    assert call["tools"], evidence(call)
    assert call["extra"]["chat_template_kwargs"]["enable_thinking"] is False, evidence(call)


def test_working_question_ignores_tool_free_held_top(env, native):
    message = "List the files here and explain why their names are useful."
    assert inference.wants_reasoning("auto", message)
    options = {**inference.NO_THINKING, "chat_template_kwargs": {"enable_thinking": False}}
    inference.PREFIX_TRACKER.hold(KIWIMIND, None, options, SERVER)
    call = request(env, message)
    assert call["tools"], evidence(call)
    assert call["extra"]["chat_template_kwargs"]["enable_thinking"] is True, evidence(call)


def test_native_utility_releases_held_top(tmp_path, monkeypatch):
    client, trunk = native_client(tmp_path, monkeypatch, None)
    inference.PREFIX_TRACKER.hold(KIWIMIND, None, {}, 1)
    assert inference.PREFIX_TRACKER.held(KIWIMIND, 1) is not None
    client.complete(model=KIWIMIND, messages=MESSAGES)
    assert len(trunk) == 1
    assert inference.PREFIX_TRACKER.held(KIWIMIND, 1) is None


def test_small_talk_keeps_warm_thinking_on(env, native):
    catalog = hold_catalog(env, True)
    call = request(env, "hi")
    assert call["tools"] == catalog, evidence(call)
    assert call["extra"]["tool_choice"] == "none", evidence(call)
    assert call["extra"]["chat_template_kwargs"]["enable_thinking"] is True, evidence(call)
    assert call["extra"]["thinking_budget_tokens"] > 0, evidence(call)


def test_finished_turn_records_top_and_server_identity(env, native, monkeypatch):
    call = request(env, "hi")
    rendered = {key: value for key, value in (call["extra"] or {}).items()
                if key not in inference.BUDGET_KEYS and key != "tool_choice"}
    held = inference.PREFIX_TRACKER.held(KIWIMIND, SERVER)
    assert held is not None, evidence(call)
    assert held.salt == inference.top_salt(call["tools"], rendered), evidence(call)
    monkeypatch.setattr(env.svc.llm, "mind_server", lambda: SERVER + 1)
    assert inference.PREFIX_TRACKER.held(KIWIMIND, env.svc.llm.mind_server()) is None
