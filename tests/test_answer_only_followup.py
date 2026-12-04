"""Answer-only plan follow-ups cannot rerun completed tool work."""

from pathlib import Path

import pytest
from test_backend import Env, chat_events, tool_call_result

from kiwibro import plan
from kiwibro.llm import ChatResult


REQUEST = "Create notes.txt containing kiwi. What is DNS?"
ANSWER = "DNS translates domain names into IP addresses."


def test_followup_marks_only_answer_work_as_tool_free(tmp_path: Path) -> None:
    needs_write = plan.build(REQUEST, tmp_path)
    assert needs_write is not None
    tool_nudge = needs_write.followup(ANSWER)
    assert tool_nudge and not tool_nudge.endswith(plan.ANSWER_ONLY_FOLLOWUP)

    needs_answer = plan.build(REQUEST, tmp_path)
    assert needs_answer is not None
    target = tmp_path / "notes.txt"
    target.write_text("kiwi", encoding="utf-8")
    assert needs_answer.observe("write_file", {"path": "notes.txt"}, ok=True, written=target)
    assert needs_answer.followup("Saved.").endswith(plan.ANSWER_ONLY_FOLLOWUP)


@pytest.mark.parametrize("correction_text", [ANSWER, ""], ids=["with-text", "tool-only"])
def test_answer_only_followup_drops_tool_calls(env: Env, correction_text: str) -> None:
    correction_count = 1 if correction_text else plan.MAX_FOLLOWUPS
    env.fake.stream_script = [
        tool_call_result("write_file", {"path": "notes.txt", "content": "kiwi"}),
        ChatResult(content="Saved."),
    ]
    for index in range(correction_count):
        repeat_write = tool_call_result(
            "write_file", {"path": "notes.txt", "content": "rewritten"}, f"retry_{index}",
        )
        repeat_write.content = correction_text
        env.fake.stream_script.append(repeat_write)
    events, _raw = chat_events(env, REQUEST)

    names = [event for event, _ in events]
    assert names.count("tool_result") == 1
    assert (env.workspace / "notes.txt").read_text(encoding="utf-8") == "kiwi"
    assert names[-1] == "done" and "error" not in names
    write_round, _, *followup_rounds = env.fake.stream_calls
    assert write_round["tools"]
    assert len(followup_rounds) == correction_count
    for followup_round in followup_rounds:
        assert followup_round["tools"] == write_round["tools"]
        assert followup_round["messages"][-1]["content"].endswith(plan.ANSWER_ONLY_FOLLOWUP)

    messages = env.svc.db.list_messages(events[0][1]["conversation_id"])
    replies = [
        m["content"] for m in messages
        if m["role"] == "assistant" and not m["tool_calls"] and not (m.get("meta") or {}).get("plan_open")
    ]
    assert replies == (["Saved.", correction_text] if correction_text else ["Saved."])
