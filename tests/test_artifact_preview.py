"""Showing a real workspace artifact without asking a model what it can display."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from kiwibro import preview
from kiwibro.llm import ChatResult
from kiwibro.sandbox import Workspace
from test_backend import Env, chat_events, tool_call_result


def _history(path: str, body: str, *, receipt: dict[str, Any] | None = None,
             ok: bool = True) -> list[dict[str, Any]]:
    call = tool_call_result("write_file", {"path": path, "content": body}, "write-1")
    return [
        {"role": "user", "content": "Make a little animation."},
        {"role": "assistant", "tool_calls": call.tool_calls},
        {"role": "tool", "tool_name": "write_file", "tool_call_id": "write-1",
         "meta": {"ok": ok, **(receipt or {})}, "content": f"Wrote {len(body.encode('utf-8'))} bytes to {path}."},
        {"role": "assistant", "content": "Done."},
    ]


@pytest.mark.parametrize("message", ["shhow it to me", "Show it to me again, please",
                                     "Could you show me the animation?"])
def test_show_request_recognizes_preview_intent(message: str):
    assert preview.show_request(message) == ""


@pytest.mark.parametrize("message", ["show me the HTML code for a page", "show it and write a new file",
                                     "show me the result of 2+2", "should I show it to you?"])
def test_non_preview_requests_stay_with_the_model(message: str):
    assert preview.show_request(message) is None


def test_shhow_reuses_only_a_verified_legacy_write(env: Env):
    db = env.svc.db
    cid = db.create_conversation()["id"]
    path = env.workspace / "kiwi.html"
    body = "<!doctype html><title>Kiwi</title><p>Dance</p>"
    path.write_text(body, encoding="utf-8")
    for entry in _history(path.name, body):
        db.add_message(cid, **entry)
    events, _ = chat_events(env, "shhow it to me", conversation_id=cid)
    assert not env.fake.stream_calls
    assert [name for name, _ in events] == ["meta", "delta", "done"]
    assert events[-1][1]["shown_files"] == [str(path)]
    assert db.recent_messages(cid, limit=1)[0]["meta"]["shown_files"] == [str(path)]

    available = env.client.post("/api/workspace/files", json={"conversation_id": cid, "written": [str(path)]})
    [file] = available.get_json()["files"]
    html = env.client.get(file["url"])
    assert html.status_code == 200
    assert "sandbox allow-scripts" in html.headers["Content-Security-Policy"]
    assert b"<p>Dance</p>" in html.data

    repeated, _ = chat_events(env, "Show it again", conversation_id=cid)
    assert repeated[-1][1]["shown_files"] == [str(path)]
    assert not env.fake.stream_calls


def test_a_new_artifact_receipt_survives_edits_but_stays_scoped(tmp_path: Path):
    home = tmp_path / "working"
    other = tmp_path / "different"
    home.mkdir()
    other.mkdir()
    page = home / "visual.html"
    page.write_text("<p>original</p>", encoding="utf-8")
    working = Workspace(home)
    receipt = preview.written_artifacts(working, "write_file", {"path": page.name}, "")
    page.write_text("<p>edited</p>", encoding="utf-8")
    (other / page.name).write_text("<p>unrelated</p>", encoding="utf-8")
    history = _history(page.name, "<p>original</p>", receipt=receipt)
    assert preview.previous_artifact(working, history, suffixes=(".html", ".htm")) == page.name
    assert preview.previous_artifact(Workspace(other), history) is None
    assert preview.previous_artifact(working, history + [
        {"role": "user", "content": "What is two plus two?"},
        {"role": "assistant", "content": "Four."},
    ]) is None


def test_a_successful_write_records_an_artifact_for_the_next_turn(env: Env):
    env.fake.stream_script = [
        tool_call_result("write_file", {
            "path": "leaf.svg", "content": '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"/>',
        }),
        ChatResult(content="The SVG is saved."),
    ]
    events, _ = chat_events(env, "Save a small SVG as leaf.svg.")
    cid = events[0][1]["conversation_id"]
    stored = env.svc.db.recent_messages(cid, limit=8)
    [write] = [message for message in stored if message["tool_name"] == "write_file"]
    assert write["meta"]["artifacts"] == [str(env.workspace / "leaf.svg")]
    env.fake.stream_calls.clear()
    shown, _ = chat_events(env, "Show it to me", conversation_id=cid)
    assert shown[-1][1]["shown_files"] == [str(env.workspace / "leaf.svg")]
    assert not env.fake.stream_calls


def test_legacy_writes_require_matching_bytes_and_success(tmp_path: Path):
    workspace = Workspace(tmp_path)
    page = tmp_path / "kiwi.html"
    page.write_text("<p>other</p>", encoding="utf-8")
    assert preview.previous_artifact(workspace, _history(page.name, "<p>original</p>")) is None
    assert preview.previous_artifact(workspace, _history(page.name, "<p>other</p>", ok=False)) is None
    assert preview.requested_reply("show it", workspace, []) is None


def test_preview_checks_named_paths_and_keeps_check_screenshots_out_of_revision(tmp_path: Path):
    root = tmp_path / "inside"
    root.mkdir()
    outside = tmp_path / "outside.html"
    outside.write_text("<p>outside</p>", encoding="utf-8")
    (root / "linked.html").symlink_to(outside)
    named = root / "my work.html"
    named.write_text("<p>inside</p>", encoding="utf-8")
    (root / "screenshots").mkdir()
    shot = root / "screenshots" / "look-kiwi.png"
    shot.write_bytes(b"image bytes")
    ws = Workspace(root)
    assert preview.requested_reply("show me `my work.html`", ws, []).files == [str(named)]
    assert preview.requested_reply("show linked.html", ws, []).files == []
    assert preview.requested_reply("show ../outside.html", ws, []).files == []
    assert preview.previous_artifact(ws, _history(
        "screenshots/look-kiwi.png", "", receipt={"artifacts": [str(shot)]},
    )) is None
