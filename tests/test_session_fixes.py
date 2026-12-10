from types import SimpleNamespace

from test_backend import chat_events, tool_call_result
from test_page_loop import PAGE, looks, messages, shown, write
from test_pagecheck import CLEAN, Fake, script_error

from kiwibro import inference, pagecheck, prompts, readings
from kiwibro.agent import AgentManager, Turn
from kiwibro.llm import ChatResult
from kiwibro.sense.helpers import Language


def test_simple_mode_html_and_switch_from_tool_history(env):
    env.fake.stream_script = [tool_call_result("list_files", {}), ChatResult(content="Files listed.")]
    chat_events(env, "List files in my workspace")
    conversation_id = env.svc.db.list_conversations()[0]["id"]
    assert any(m["role"] == "tool" for m in env.svc.db.list_messages(conversation_id))
    env.settings_patch({"simple_mode": True})
    html = "```html\n<html><body>Hello</body></html>\n```"
    env.fake.stream_script = [ChatResult(content=html)]
    events, _ = chat_events(env, "Make an HTML page", conversation_id)
    request = env.fake.stream_calls[-1]
    assert request["tools"] is None
    assert request["messages"][0]["content"] == prompts.SIMPLE_MODE_SYSTEM_PROMPT
    assert all(m["role"] != "tool" and not m.get("tool_calls") for m in request["messages"])
    assert "Match the user's language unless instructed otherwise" in request["messages"][0]["content"]
    assert shown(events).strip() == html


def test_simple_mode_respects_english_only(env, monkeypatch):
    env.settings_patch({"simple_mode": True, "english_only": True})
    monkeypatch.setattr(readings, "language", lambda _: Language(False, "tr", "Turkish", 0.98, True))
    events, _ = chat_events(env, "Bugün hava nasıl?")
    assert not env.fake.stream_calls
    assert next(data for event, data in events if event == "done")["inference"]["english_only"] == "tr"


def test_page_verdict_is_not_duplicated(env, monkeypatch):
    monkeypatch.setattr(pagecheck, "chrome_render", Fake(script_error(2)))
    env.fake.stream_script = [write("index.html", PAGE, "call_1"), ChatResult(content="Done."), ChatResult(content="It is fine.")]
    events, _ = chat_events(env, "make an html page with an animation of a bouncing ball")
    assert len(looks(env)) == 1
    assert "I stopped after 1 try. Still wrong:" in shown(events)
    assert "Not good enough yet:" not in shown(events)
    assert "Not good enough yet:" not in messages(env, "assistant")[-1]["content"]


def test_html_without_render_keyword_is_checked(env, monkeypatch):
    monkeypatch.setattr(pagecheck, "chrome_render", Fake(CLEAN))
    monkeypatch.setattr(env.svc.agent, "_advance_plan", lambda *_: "No more tool calls are needed")
    env.fake.stream_script = [write("index.html", PAGE, "call_1"), ChatResult(content="Done.")]
    chat_events(env, "write me an html that has a picture perfect apple")
    assert looks(env)
    tool_messages = messages(env, "tool")
    assert not any("No more tool calls are needed" in m["content"] for m in tool_messages if m["tool_name"] == "write_file")


def test_tool_only_round_records_ttft():
    turn = Turn(conversation_id="one", message="hello", requested_model=None)
    turn.timer = inference.RoundTimer()
    result = ChatResult(tool_calls=[], timings={"prompt_ms": 42.4})
    AgentManager._note_round(turn, 0, think=False, reuse={}, result=result)
    assert turn.inference["ttft_ms"] == 42


def test_first_token_callback_is_passed_to_capable_stream(env, monkeypatch):
    calls = []
    orig_stream = env.svc.llm.stream_chat
    def stream(**kwargs):
        callback = kwargs.pop("on_first_token")
        calls.append(callback)
        callback()
        return orig_stream(**kwargs)
    monkeypatch.setattr(env.svc.llm, "stream_chat", stream)
    env.settings_patch({"simple_mode": True})
    events, _ = chat_events(env, "Hello")
    assert calls
    assert isinstance(next(data for event, data in events if event == "done")["inference"]["ttft_ms"], int)


def test_duplicate_calls_end_after_two_refused_rounds(env):
    env.fake.stream_script = [tool_call_result("list_files", {}, f"call_{n}") for n in range(1, 8)] + [ChatResult(content="Finished.")]
    events, _ = chat_events(env, "List the files in my workspace")
    assert len(env.fake.stream_calls) <= 5
    assert env.fake.stream_calls[-1]["tools"] is None
    assert any(event == "done" for event, _ in events)


def test_deferred_unload_after_active_turn(env, monkeypatch):
    agent = env.svc.agent
    turn = Turn(conversation_id="one", message="hello", requested_model=None)
    agent._turns[turn.conversation_id] = turn
    unloaded = []
    mind = SimpleNamespace(user_enabled=lambda: False, native_mode=True)
    monkeypatch.setattr(agent.llm, "mind", lambda: mind)
    monkeypatch.setattr(agent.llm, "direct_engine", lambda: SimpleNamespace(unload=unloaded.append))
    monkeypatch.setattr(agent, "_execute", lambda _: agent.unload_mind_when_idle())
    monkeypatch.setattr("kiwibro.agent.safemode.commit_turn", lambda *_: None)
    agent._run_turn(turn)
    from kiwibro.mind.native_generic import NATIVE_MODEL
    assert unloaded == [NATIVE_MODEL]
    assert not agent._pending_mind_unload
    # Idle call unloads immediately without waiting for another turn.
    assert agent.unload_mind_when_idle() is True
    assert unloaded == [NATIVE_MODEL, NATIVE_MODEL]


def test_deferred_unload_respects_reenabled_mind(env, monkeypatch):
    agent = env.svc.agent
    turn = Turn(conversation_id="one", message="hello", requested_model=None)
    agent._turns[turn.conversation_id] = turn
    monkeypatch.setattr(agent.llm, "mind", lambda: SimpleNamespace(user_enabled=lambda: True))
    monkeypatch.setattr(agent.llm, "direct_engine", lambda: (_ for _ in ()).throw(AssertionError("unloaded")))
    agent.unload_mind_when_idle()
    agent._cleanup(turn)
    assert not agent._pending_mind_unload


def test_thinking_off_disables_template_thinking_and_bounds_budget():
    profile = inference.model_profile("x-1b", {"key": "x-1b", "capabilities": {"reasoning": {"allowed_options": ["off", "on"]}}})
    off = inference.budget_payload(profile, think=False, must_act=False)
    assert off["chat_template_kwargs"] == {"enable_thinking": False}
    assert off["reasoning_effort"] == "none"
    assert off["thinking_budget_tokens"] == 0
    assert off["reasoning_budget"] == 0

    on_simple = inference.budget_payload(profile, think=True, must_act=False, max_budget=inference.SIMPLE_THINK_BUDGET_TOKENS)
    assert on_simple["chat_template_kwargs"] == {"enable_thinking": True}
    assert on_simple["thinking_budget_tokens"] == inference.SIMPLE_THINK_BUDGET_TOKENS
    assert on_simple["reasoning_budget"] == inference.SIMPLE_THINK_BUDGET_TOKENS
    assert inference.OPEN_THINK_BUDGET_TOKENS <= 512
    assert inference.THINK_BUDGET_TOKENS <= 384


def test_explicit_thinking_off_applies_to_unannotated_model(env):
    env.settings_patch({"simple_mode": True, "reasoning": "off"})
    env.fake.stream_script = [ChatResult(content="Fast reply.")]
    events, _ = chat_events(env, "hi")
    assert any(e == "done" for e, _ in events)
    extra = env.fake.stream_calls[-1]["extra"] or {}
    assert extra.get("chat_template_kwargs") == {"enable_thinking": False}
    assert extra.get("reasoning_effort") == "none"
    assert extra.get("thinking_budget_tokens") == 0
    assert extra.get("reasoning_budget") == 0


def test_auto_no_thinking_and_overthinking_stop_on_stubborn_attached_model(env, monkeypatch):
    env.settings_patch({"simple_mode": True, "reasoning": "auto"})
    calls: list[dict] = []
    chunks_per_call: list[int] = []

    def stream_chat(**kwargs):
        calls.append(kwargs)
        sent = 0
        try:
            for i in range(100):
                sent += 1
                kwargs["on_reasoning"](f"Stubborn thought {i} ignoring off switch; ")
        finally:
            chunks_per_call.append(sent)
        return ChatResult(reasoning="never stops")

    monkeypatch.setattr(env.svc.llm, "stream_chat", stream_chat)
    chat_events(env, "hi")
    # Small talk disables thinking even on an unannotated/attached server, and a runtime that
    # ignores thinking-off is cut short once without cascading into redundant aborted retries.
    assert len(calls) == 1
    assert chunks_per_call[0] < 60, chunks_per_call
    extra = calls[0]["extra"] or {}
    assert extra.get("chat_template_kwargs") == {"enable_thinking": False}
    assert extra.get("reasoning_effort") == "none"
    assert extra.get("thinking_budget_tokens") == 0
    assert extra.get("reasoning_budget") == 0


def test_round_zero_attached_model_thinking_is_bounded(env, monkeypatch):
    env.settings_patch({"simple_mode": False, "reasoning": "on"})
    calls: list[dict] = []

    def stream_chat(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            for i in range(120):
                kwargs["on_reasoning"](f"Long open thought {i} without answering yet; ")
            return ChatResult(reasoning="unbounded")
        return ChatResult(content="Bounded answer.")

    monkeypatch.setattr(env.svc.llm, "stream_chat", stream_chat)
    events, _ = chat_events(env, "Explain how TCP congestion control works in detail")
    assert any(e == "done" for e, _ in events)
    assert len(calls) == 2
    retry_extra = calls[1]["extra"] or {}
    assert retry_extra.get("chat_template_kwargs") == {"enable_thinking": False}
    assert retry_extra.get("reasoning_effort") == "none"
