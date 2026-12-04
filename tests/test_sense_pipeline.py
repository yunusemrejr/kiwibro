from types import SimpleNamespace

from kiwibro import adaptive, inference, readings, routing, steer
from kiwibro.sense import calibrate_probs


def test_budget_uses_complexity():
    result = inference.adaptive_budget("Analyze code, then compare two algorithms.")
    assert result == adaptive.estimate_complexity("Analyze code, then compare two algorithms.")
    assert result["budget"] > inference.adaptive_budget("Hi")["budget"]


def test_reading_calibration(monkeypatch):
    helper = SimpleNamespace(tags={"Hmsg": 1}, read=lambda text: SimpleNamespace(scores={"intent": {"task": 0.8, "question": 0.2}}, times=[]), has=lambda _: False)
    monkeypatch.setattr(readings, "helpers", lambda: helper)
    result = readings.read("hello", model_id="model")
    label, confidence, margin, entropy = calibrate_probs({"task": 0.8, "question": 0.2})
    assert result.telemetry() == {"intent": label, "confidence": confidence, "margin": margin, "entropy": entropy}
    assert result.threshold == readings.brain().calibrated_threshold("model", "steer_failed", readings.NEW_TOPIC_SURE)


def test_helper_ranking_observed(monkeypatch):
    brain = adaptive.AdaptiveBrain()
    monkeypatch.setattr(readings, "brain", lambda: brain)
    models = [{"id": "small", "size_bytes": 1}, {"id": "large", "size_bytes": 2}]
    first = routing.pick_helper(models, "general")
    other = next(m for m in models if m["id"] != first["id"])
    for _ in range(20):
        brain.record_outcome(first["id"], "general", ok=False)
        brain.record_outcome(other["id"], "general", ok=True)
    assert routing.pick_helper(models, "general")["id"] == other["id"]


def test_semantic_stall_guard(monkeypatch):
    class Reader:
        meta = {}
        def semantic_stall(self, chunks, threshold):
            assert threshold == 0.96
            return {"stalled": True, "streak": 3, "max_sim": 0.99}
        def topic_coherence(self, question, reply):
            return {"coherent": False}
        def probe(self, text):
            return {}
    monkeypatch.setattr(steer, "_reader", lambda: Reader())
    text = " ".join(["The same point is repeated with enough words for a guarded test."] * 6)
    verdict = steer.review(text, steer.Facts(question="What is the answer?"))
    assert verdict and verdict.kind == steer.LOOP


def test_status_and_analyze(env):
    status = env.client.get("/api/sense/status")
    assert status.status_code == 200
    assert {"sense", "adaptive", "hybrid_retrieval"} <= status.get_json().keys()
    response = env.client.post("/api/sense/analyze", json={"text": "Explain how code works"})
    assert response.status_code == 200
    assert {"intent", "confidence", "entropy", "language", "complexity", "budget", "memory_matches"} <= response.get_json().keys()
    assert env.client.post("/api/sense/analyze", json={"text": 1}).status_code == 400


def test_turn_stream_and_persisted_trace(env):
    from test_backend import chat_events
    events, _ = chat_events(env, "Explain how a bicycle works")
    traces = [data["trace"] for kind, data in events if kind == "sense"]
    assert traces and traces[-1]["guard"] == "clean"
    assert set(traces[-1]["memories"]) == {"lexical_hits", "dense_hits", "selected", "mmr_pruned"}
    done = next(data for kind, data in events if kind == "done")
    message = env.svc.db.get_message(done["message_id"])
    assert message["meta"]["sense"] == traces[-1]
