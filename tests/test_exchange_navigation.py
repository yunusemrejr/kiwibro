"""Search and navigate long transcripts without changing the model's working set."""

import pytest


def test_find_visible_exchanges_by_role_and_scope(env):
    db = env.svc.db
    first = db.create_conversation(title="Archive")["id"]
    private = db.create_conversation(title="Diary", private=True)["id"]
    db.add_message(first, "user", "Where is the invoice?")
    db.add_message(first, "tool", "hidden invoice number")
    db.add_message(first, "assistant", "details " * 500 + "invoice number 9284")
    db.add_message(private, "user", "secret invoice number")
    result = env.client.get("/api/exchanges?q=invoice+num&role=assistant").get_json()["matches"]
    assert len(result) == 1 and result[0]["seq"] == 3
    assert "9284" in result[0]["snippet"] and len(result[0]["snippet"]) < 300
    matches = env.client.get("/api/conversations/search?q=invoice+number").get_json()["matches"]
    assert matches == [{"id": first, "seq": 3, "snippet": result[0]["snippet"]}]
    scoped = env.client.get(f"/api/exchanges?q=invoice&conversation_id={private}").get_json()
    assert scoped["matches"][0]["snippet"] == "secret invoice number"
    assert env.client.get("/api/exchanges?q=%22%29+OR+NOT+*").status_code == 200
    assert env.client.get("/api/exchanges?role=tool").status_code == 400
    assert env.client.get("/api/exchanges?conversation_id=missing").status_code == 404


def test_windows_and_outline_cover_every_turn_in_both_directions(env):
    db = env.svc.db
    cid = db.create_conversation(title="Long")["id"]
    for i in range(49):
        db.add_message(cid, "user", f"Question {i}")
        db.add_message(cid, "assistant", "", tool_calls=[{"id": str(i)}])
        db.add_message(cid, "tool", "result", tool_call_id=str(i))
        db.add_message(cid, "assistant", f"Answer {i}")
    url = f"/api/conversations/{cid}"
    outline = env.client.get(f"/api/exchanges?conversation_id={cid}").get_json()
    assert outline["has_more"] and len(outline["matches"]) == 40
    cursor = outline["matches"][-1]["seq"]
    rest = env.client.get(f"/api/exchanges?conversation_id={cid}&before_seq={cursor}").get_json()
    assert not rest["has_more"] and len(rest["matches"]) == 9
    tail = env.client.get(url + "?window=latest&warm=0").get_json()
    assert len(tail["messages"]) == 64 and tail["page"]["newer"] is None
    assert tail["messages"][-1]["content"] == "Answer 48"
    target = env.client.get(url + "?window=4").get_json()
    assert target["messages"][0]["seq"] == 1 and target["messages"][3]["content"] == "Answer 0"
    for direction, start in (("older", tail), ("newer", target)):
        page, seqs = start, []
        while True:
            messages = page["messages"]
            assert messages[0]["role"] == "user" and messages[-1]["role"] == "assistant"
            seqs.extend(m["seq"] for m in messages)
            key = page["page"][direction]
            if not key:
                break
            assert len(seqs) < 196
            page = env.client.get(f"{url}?window={key}").get_json()
        assert sorted(seqs) == list(range(1, 197))
    assert len(env.client.get(url + "?warm=0").get_json()["messages"]) == 196


@pytest.mark.parametrize("window", ["0", "-1", "x", "2&limit=1", "9" * 30])
def test_bad_window(env, window):
    cid = env.svc.db.create_conversation(title="Empty")["id"]
    assert env.client.get(f"/api/conversations/{cid}?window={window}").status_code == 400


def test_branch_by_reply_id_and_reject_stale_or_foreign_targets(env):
    db = env.svc.db
    cid = db.create_conversation(title="Project", private=True)["id"]
    other = db.create_conversation()["id"]
    ask = db.add_message(cid, "user", "Budget?")
    tool = db.add_message(cid, "assistant", "", tool_calls=[{"id": "event"}])
    db.add_message(cid, "tool", "200", tool_call_id="event")
    answer = db.add_message(cid, "assistant", "200 euros")
    db.add_message(cid, "user", "Make it double")
    foreign = db.add_message(other, "assistant", "elsewhere")
    url = f"/api/conversations/{cid}/fork"
    for target in [ask["id"], tool["id"], foreign["id"], "deleted", 3]:
        assert env.client.post(url, json={"reply_id": target}).status_code == 400
    res = env.client.post(url, json={"reply_id": answer["id"]})
    assert res.status_code == 201
    branch = res.get_json()["conversation"]
    assert branch["private"]
    assert [m["content"] for m in db.list_messages(branch["id"])] == ["Budget?", "", "200", "200 euros"]
    assert len(db.list_messages(cid)) == 5


def test_paged_meter_counts_old_text_without_loading_the_archive(env, monkeypatch):
    db = env.svc.db
    cid = db.create_conversation(title="Long", model="fake-1")["id"]
    for _ in range(70):
        db.add_message(cid, "user", "How far?")
        db.add_message(cid, "assistant", "Two miles.")
    expected = env.svc.context.estimate_conversation(cid, "fake-1")
    monkeypatch.setattr(db, "list_messages", lambda *args, **kwargs: pytest.fail("unbounded read"))
    for window in ("latest", "3"):
        data = env.client.get(f"/api/conversations/{cid}?window={window}&warm=0").get_json()
        assert data["context"] == expected


def test_recent_preview_skips_private_chats_and_tool_output(env):
    db = env.svc.db
    private = db.create_conversation(private=True)["id"]
    cid = db.create_conversation()["id"]
    db.add_message(private, "user", "Private message")
    db.add_message(cid, "user", "Public question")
    db.add_message(cid, "tool", "File contents")
    chats = {c["id"]: c for c in env.client.get("/api/conversations").get_json()["conversations"]}
    assert chats[private]["preview"] is None
    assert chats[cid]["preview"] == "Public question"


def test_turn_window_keeps_steering_with_the_question(env):
    db = env.svc.db
    cid = db.create_conversation()["id"]
    db.add_message(cid, "user", "Plan a trip")
    db.add_message(cid, "assistant", "Checking.")
    db.add_message(cid, "user", "[Steering note from the user, sent while you were working] By train.")
    db.add_message(cid, "assistant", "Take the train.")
    for i in range(15):
        db.add_message(cid, "user", f"Route {i}")
        db.add_message(cid, "assistant", "Details.")
    for anchor in (None, 4):
        messages, page = db.turn_window(cid, anchor)
        assert page == {"newer": None, "older": None}
        assert len(messages) == 34
