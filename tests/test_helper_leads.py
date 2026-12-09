"""The helper leads (setting ``helper_leads``): the model the user chose writes every turn from its first round;
Kiwi Mind stays the lead when the setting is off or no helper is chosen, finishes a turn the helper cannot start,
and its big model is not loaded for a chat the helper leads."""

from __future__ import annotations

import threading
from typing import Any

import pytest
from test_backend import Env, chat_events

from kiwibro import prompts
from kiwibro.llm import ChatResult, Completion, LLMError
from kiwibro.mind import KIWIMIND
from kiwibro.mind.little import background
from kiwibro.mind.native_generic import NATIVE_MODEL
from kiwibro.readiness import Readiness, _Job

HELPER = "fake-1"
ASK = "which planet is closest to the sun"
ANSWER = "Mercury is the closest planet to the sun, about 58 million km away."


@pytest.fixture
def mind(env: Env, monkeypatch: pytest.MonkeyPatch) -> Env:
    """Kiwi Mind is installed and would lead; the selected model (the fake) is its helper."""
    monkeypatch.setattr(type(env.svc.llm.mind()), "usable", lambda self: True)
    return env


def set_up(env: Env, *, leads: bool, helper: str | None = HELPER) -> None:
    env.settings_patch({"model": helper, "helper_leads": leads})


def asked(env: Env, message: str = ASK) -> list[tuple[str, dict]]:
    events, _raw = chat_events(env, message, None)
    return events


def models_called(env: Env) -> list[str]:
    return [call["model"] for call in env.fake.stream_calls]


def labels(events: list[tuple[str, dict]]) -> list[str]:
    return [payload.get("label", "") for name, payload in events if name == "status"]


def brains(events: list[tuple[str, dict]]) -> list[dict]:
    return [payload for name, payload in events if name == "brain"]


def prompt_text(call: dict[str, Any]) -> str:
    return "\n".join(str(m.get("content") or "") for m in call["messages"])


# --- who leads --------------------------------------------------------------------------------------

def test_the_setting_is_off_by_default_and_a_boolean(env: Env) -> None:
    assert env.client.get("/api/settings").get_json()["settings"]["helper_leads"] is False
    bad = env.client.patch("/api/settings", json={"helper_leads": "yes"})
    assert bad.status_code == 400


def test_the_helper_writes_the_turn_from_the_first_round_when_it_leads(mind: Env) -> None:
    set_up(mind, leads=True)
    mind.fake.stream_script = [ChatResult(content=ANSWER)]
    events = asked(mind)
    assert models_called(mind) == [HELPER]
    assert brains(events) == [{"brain": "helper", "name": "fake-1", "lead": True}]
    assert not any("taking over" in label for label in labels(events))
    assert prompts.TAKING_OVER not in prompt_text(mind.fake.stream_calls[0])
    assert events[-1][0] == "done"
    saved = [m for m in mind.svc.db.list_messages(events[0][1]["conversation_id"]) if m["role"] == "assistant"]
    assert [m["model"] for m in saved] == [HELPER]


def test_kiwi_mind_leads_when_the_setting_is_off(mind: Env) -> None:
    set_up(mind, leads=False)
    asked(mind)
    assert models_called(mind) == [KIWIMIND]


def test_kiwi_mind_leads_when_no_helper_is_chosen_even_with_the_setting_on(mind: Env) -> None:
    set_up(mind, leads=True, helper=None)
    events = asked(mind)
    assert models_called(mind) == [KIWIMIND] and brains(events) == []
    set_up(mind, leads=True, helper="none")
    asked(mind)
    assert models_called(mind) == [KIWIMIND, KIWIMIND]


def test_lead_model_names_the_helper_only_while_it_leads(mind: Env) -> None:
    llm = mind.svc.llm
    set_up(mind, leads=False)
    assert llm.lead_model() == KIWIMIND and llm.leading_helper() is None
    set_up(mind, leads=True)
    assert llm.lead_model() == HELPER and llm.leading_helper()["id"] == HELPER
    set_up(mind, leads=True, helper="none")
    assert llm.lead_model() == KIWIMIND


# --- the helper cannot start ------------------------------------------------------------------------

def test_kiwi_mind_finishes_the_turn_when_the_leading_helper_cannot_start(mind: Env) -> None:
    set_up(mind, leads=True)
    mind.fake.stream_script = [LLMError("connection", "not reachable"), ChatResult(content=ANSWER)]
    events = asked(mind)
    assert models_called(mind) == [HELPER, KIWIMIND]
    assert "fake-1 could not answer. Kiwi Mind is answering." in labels(events)
    assert events[-1][0] == "done"
    saved = [m for m in mind.svc.db.list_messages(events[0][1]["conversation_id"]) if m["role"] == "assistant"]
    assert saved[-1]["content"] == ANSWER and saved[-1]["model"] == KIWIMIND


# --- Kiwi Mind's big model stays asleep ---------------------------------------------------------------

def test_opening_a_chat_warms_the_leading_helper_and_never_loads_the_big_mind_model(
    mind: Env, monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_up(mind, leads=True)
    llm = mind.svc.llm
    ensured: list[str] = []
    prefilled: list[str] = []
    monkeypatch.setattr(llm.direct_engine(), "ensure", lambda model, *a, **k: ensured.append(model))
    monkeypatch.setattr(llm, "prefill", lambda **kwargs: prefilled.append(kwargs["model"]))
    ready = Readiness(llm, mind.svc.agent.warm_prefix, busy_fn=lambda: False, enabled=True)
    ready._run(_Job(None, None))
    assert prefilled == [HELPER]
    assert NATIVE_MODEL not in ensured


def test_background_jobs_use_the_little_helper_or_the_leading_model_never_the_big_mind_model(
    mind: Env, monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_up(mind, leads=True)
    llm, big = mind.svc.llm, mind.svc.llm.mind()
    asked_big: list[Any] = []
    monkeypatch.setattr(type(big), "complete", lambda self, *a, **k: asked_big.append(a) or Completion("big"))
    streamed: list[str] = []

    def fake_stream(**kwargs: Any) -> ChatResult:
        streamed.append(kwargs["model"])
        return ChatResult(content="from the helper")

    monkeypatch.setattr(llm, "stream_chat", fake_stream)
    messages = [{"role": "user", "content": "summarise this"}]
    # The class's own complete() runs here (the fixture patched the instance's). A plain utility call named for Kiwi Mind goes to the leading helper.
    done = type(llm).complete(llm, model=KIWIMIND, messages=messages, abort=threading.Event())
    assert done.text == "from the helper" and streamed == [HELPER]
    # A background job goes to the little CPU helper when it can take it.
    monkeypatch.setattr(llm, "_little_complete", lambda *a, **k: Completion("from little"))
    with background("summary"):
        assert type(llm).complete(llm, model=KIWIMIND, messages=messages).text == "from little"
        assert type(llm).complete(llm, model=HELPER, messages=messages).text == "from little"
    assert asked_big == [] and streamed == [HELPER]
