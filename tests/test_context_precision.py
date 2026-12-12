"""Regression tests for exact evidence in long, compacted chats."""

import json
import re

import pytest

from kiwibro import context
from kiwibro.db import Database


class LexicalOnlyModel:
    def model_info(self, _model):
        return {"context": 8192}

    def complete(self, **_kwargs):
        pytest.fail("recall must not call the model")


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.setattr(context.sense, "shared", lambda: None)
    db = Database(tmp_path / "archive.db")
    db.initialize()
    cid = db.create_conversation(private=True)["id"]
    db.add_message(cid, "user", "Plan the office move.")
    db.add_message(cid, "assistant", "Let's start with the timeline.")
    engine = context.ContextEngine(db, LexicalOnlyModel(), lambda: {"max_output_tokens": 512})
    return db, cid, engine


def compacted_tail(db, cid):
    # Place the evidence well outside both the working window and semantic pool.
    for i in range(140):
        db.add_message(cid, "user", f"Routine logistics discussion {i}.")
        db.add_message(cid, "assistant", "The discussion is recorded.")
    db.update_conversation(cid, summary="The relocation is in progress.",
                           summary_through_seq=db.last_message_seq(cid), touch=False)


def test_recall_quotes_matching_passage_with_original_whitespace(archive):
    db, cid, engine = archive
    evidence = "Tamper seal:\n    Tangerine-739"
    source = db.add_message(cid, "user", "General archive introduction. " * 270 + evidence + "\nFiled safely.")
    compacted_tail(db, cid)
    db.add_message(cid, "user", "What was the tamper seal?")

    prepared = engine.prepare(cid, "test", "SYSTEM")

    line = next(line for line in prepared.turn_context.splitlines() if "Tangerine-739" in line)
    found = re.fullmatch(rf'- \[User, step {source["seq"]}\] (".*")(?: \(excerpt\))?', line)
    assert found and evidence in json.loads(found[1]) in source["content"]
    assert "Tangerine-739" not in prepared.messages[0]["content"]
    assert prepared.used <= prepared.budget


@pytest.mark.parametrize("steering", [False, True])
def test_lexical_question_recovers_its_answer_and_respects_turn_boundaries(archive, steering):
    db, cid, engine = archive
    db.add_message(cid, "user", "What is the archive checkpoint?")
    cid_other = db.create_conversation(private=True)["id"]
    db.add_message(cid_other, "user", "Archive checkpoint is OTHER-CHAT-661.")
    db.add_message(cid, "assistant", "I'll check.", tool_calls=[{"id": "lookup"}])
    db.add_message(cid, "tool", "Looked it up.", tool_call_id="lookup", tool_name="read_file")
    db.add_message(cid, "user", "[Steering note from the user, sent while you were working] Report it briefly.")
    reply = db.add_message(cid, "assistant", "Juniper-406.")
    db.add_message(cid, "user", "One unanswered question about the drawing revision?")
    db.add_message(cid, "user", "How are you?")
    db.add_message(cid, "assistant", "UNRELATED-REPLY-333.")
    compacted_tail(db, cid)
    request = db.add_message(cid, "user", "Recall the archive checkpoint and drawing revision.")
    if steering:
        db.add_message(cid, "assistant", "Looking.")
        db.add_message(cid, "user", "[Steering note from the user, sent while you were working] Be brief.")

    prepared = engine.prepare(cid, "test", "SYSTEM", anchor_user_id=request["id"])

    assert f'[Assistant, step {reply["seq"]}] "Juniper-406."' in prepared.turn_context
    assert "UNRELATED-REPLY-333" not in prepared.turn_context
    assert "OTHER-CHAT-661" not in prepared.turn_context
    assert prepared.anchor_user_index is not None
    assert prepared.messages[prepared.anchor_user_index]["content"].startswith(request["content"])
    assert prepared.used <= prepared.budget


def test_recall_stays_inside_remaining_prompt_room(archive):
    db, cid, engine = archive
    db.add_message(cid, "user", "Lunch details moved.")
    db.add_message(cid, "assistant", 'Delivery address: "' + "İç" * 250 + '"')
    compacted_tail(db, cid)
    db.add_message(cid, "user", "Where is the delivery address?")
    # Fill most of the reused budget with existing caller-supplied context.
    caller_note = "Guidance. " * 201

    prepared = engine.prepare(cid, "test", "SYSTEM", turn_context=caller_note, reserve_tokens=6400)

    assert caller_note.strip() in prepared.turn_context
    assert prepared.used <= prepared.budget
    assert prepared.recalled > 0
    assert "Delivery address" in prepared.turn_context
