"""Regressions from chats that lost the file, subject or motion requirement."""

from __future__ import annotations

import pytest

from kiwibro import pagecheck
from kiwibro.llm import ChatResult
from test_backend import Env, chat_events, tool_call_result
from test_pagecheck import Fake


DANCE = "create an animated html kiwi that dances"


@pytest.mark.parametrize("prefix", ["", "/goal "])
def test_natural_dance_request_writes_and_checks_an_html_file(env: Env, monkeypatch, prefix: str):
    monkeypatch.setattr(pagecheck, "chrome_render", Fake())
    events, _ = chat_events(env, prefix + DANCE)
    file = env.workspace / "kiwi-dancing.html"
    assert file.is_file() and "kiwi dances" in file.read_text()
    assert not env.fake.stream_calls
    assert next(data for event, data in events if event == "done")["inference"]["looked"] == "good"


def test_default_name_collision_cannot_replace_an_existing_artifact(env: Env, monkeypatch):
    monkeypatch.setattr(pagecheck, "chrome_render", Fake())
    original = env.workspace / "kiwi-dancing.html"
    original.write_text("Existing page")
    chat_events(env, DANCE)
    assert original.read_text() == "Existing page"
    assert (env.workspace / "kiwi-dancing-2.html").is_file()


def _record_old_page(env: Env) -> str:
    chat = env.svc.db.create_conversation(model="fake-1")["id"]
    file = env.workspace / "kiwi.html"
    file.write_text("<!doctype html><p>Old draft.</p>")
    env.svc.db.add_message(chat, "user", DANCE)
    call = tool_call_result("write_file", {"path": file.name, "content": file.read_text()}, "original-write").tool_calls
    env.svc.db.add_message(chat, "assistant", "", tool_calls=call)
    env.svc.db.add_message(chat, "tool", "Wrote kiwi.html.", tool_call_id="original-write", tool_name="write_file",
                           meta={"ok": True, "artifacts": [str(file)]})
    env.svc.db.add_message(chat, "assistant", "The draft is an apple-like orb.")
    env.svc.db.add_message(chat, "user", "it looks bad. pure slop.")
    env.svc.db.add_message(chat, "assistant", "I can redraw it.")
    return chat


@pytest.mark.parametrize("revision", ["redesign it", "looks bad. fix it", "make it night", "try again"])
def test_redesign_inherits_the_bird_brief_and_checks_motion(env: Env, monkeypatch, revision: str):
    chat = _record_old_page(env)
    checks: list[tuple[str, bool]] = []
    original = pagecheck.look

    def render(workspace, path, options=None, **kwargs):
        checks.append((path, bool(options and options.moves)))
        return original(workspace, path, options, **kwargs)

    monkeypatch.setattr(pagecheck, "look", render)
    monkeypatch.setattr(pagecheck, "chrome_render", Fake())
    updated = "<!doctype html><p>Updated dancing bird.</p>"
    env.fake.stream_script = [
        tool_call_result("write_file", {"path": "kiwi.html", "content": updated}),
        ChatResult(content="I redrew the kiwi bird."),
    ]
    events, _ = chat_events(env, revision, chat)
    assert (env.workspace / "kiwi.html").read_text() == updated
    assert checks == [("kiwi.html", True)]
    context = env.fake.stream_calls[0]["messages"][-1]["content"]
    assert DANCE in context and "Continue the existing workspace file `kiwi.html`." in context
    assert next(payload for event, payload in events if event == "plan")["steps"][0]["target"] == "kiwi.html"


def test_redo_recovers_from_a_pasted_draft_without_an_existing_file(env: Env, monkeypatch):
    monkeypatch.setattr(pagecheck, "chrome_render", Fake())
    chat = env.svc.db.create_conversation(model="fake-1")["id"]
    for role, content in (("user", DANCE), ("assistant", "Here is a pasted draft."),
                          ("user", "it looks bad. pure slop."), ("assistant", "I can redraw it.")):
        env.svc.db.add_message(chat, role, content)
    chat_events(env, "redesign it", chat)
    assert (env.workspace / "kiwi-dancing.html").is_file()
    assert not env.fake.stream_calls


def test_identical_repair_keeps_failed_render_and_does_not_touch_file(env: Env, monkeypatch):
    look = Fake(moves=False)
    monkeypatch.setattr(pagecheck, "chrome_render", look)
    html = "<!doctype html><div>Still scene</div>"
    env.fake.stream_script = [
        tool_call_result("write_file", {"path": "scene.html", "content": html}, "initial"),
        ChatResult(content="It is ready."),
        tool_call_result("write_file", {"path": "scene.html", "content": html}, "unchanged"),
        ChatResult(content="It moves now."),
    ]
    events, _ = chat_events(env, "Create an animated HTML file scene.html with a moving triangle.")
    results = [payload for event, payload in events if event == "tool_result"]
    assert sum(payload["name"] == "look_at_page" for payload in results) == 1
    assert "No change was made" in next(payload["preview"] for payload in results if payload["id"] == "unchanged")
    assert next(payload for event, payload in events if event == "done")["inference"]["looked"] == "stopped"
