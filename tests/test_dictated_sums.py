"""Dictated arithmetic is not an answer to the user's question."""

from types import SimpleNamespace

import pytest

from kiwibro import steer
from kiwibro.llm import ChatResult
import test_backend
from test_backend import Env, chat_events, tool_call_result

env = test_backend.env


def test_dictated_sum_does_not_steer_program_output(env: Env):
    env.fake.stream_script = [
        tool_call_result("write_file", {"path": "quiet.py", "content": "x = 41 + 1"}),
        ChatResult(content="quiet.py is written."),
    ]
    events, _ = chat_events(env, "write a file quiet.py that contains only the line x = 41 + 1")
    conversation_id = events[0][1]["conversation_id"]
    replies = [m["content"] for m in env.svc.db.list_messages(conversation_id) if m["role"] == "assistant"]
    calls = env.fake.stream_calls
    assert (env.workspace / "quiet.py").read_text() == "x = 41 + 1"
    assert replies[-1] == "quiet.py is written.", (replies, calls)
    done = next(payload for event, payload in events if event == "done")
    assert not any("wrong_result" in item for item in done.get("inference", {}).get("steered", [])), done
    assert not any("worked it out exactly" in str(call["messages"]) for call in calls), calls
    assert len(calls) == 2, calls


def test_unwritten_sum_still_triggers_correction(env: Env):
    env.fake.stream_script = [ChatResult(content="quiet.py is written."),
                              ChatResult(content="quiet.py is written.")]
    events, _ = chat_events(env, "write a file quiet.py that contains only the line x = 41 + 1")
    conversation_id = events[0][1]["conversation_id"]
    replies = [m["content"] for m in env.svc.db.list_messages(conversation_id) if m["role"] == "assistant"]
    calls = env.fake.stream_calls
    assert any("worked it out exactly" in str(call["messages"]) for call in calls) or "42" in replies[-1], (replies, calls)


@pytest.mark.parametrize("authored,expected", [
    (['{"path":"quiet.py","content":"x=41+1"}'], (("15% of 1280", "192"),)),
    ([], (("41 + 1", "42"), ("15% of 1280", "192"))),
])
def test_facts_now_filters_only_authored_sums_and_counts_tools(env, authored, expected):
    facts = steer.Facts(worked=(("41 + 1", "42"), ("15% of 1280", "192")))
    turn = SimpleNamespace(facts=facts, tools_ok=["read_file", "write_file"], authored=authored)
    result = env.svc.agent._facts_now(turn)
    assert result.worked == expected
    assert result.tools_ran == 2
    assert facts.worked == (("41 + 1", "42"), ("15% of 1280", "192"))


@pytest.mark.parametrize("authored,expected", [
    (["x=11+20"], (("1 + 2", "3"),)),
    (["total=1+2."], ()),
    (["v=1+2.5"], (("1 + 2", "3"),)),
])
def test_facts_now_matches_whole_expressions(env, authored, expected):
    facts = steer.Facts(worked=(("1 + 2", "3"),))
    turn = SimpleNamespace(facts=facts, tools_ok=[], authored=authored)
    assert env.svc.agent._facts_now(turn).worked == expected
