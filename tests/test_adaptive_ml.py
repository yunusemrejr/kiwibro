import json
import threading
import time

import pytest

from kiwibro.adaptive import AdaptiveBrain, estimate_complexity


def test_prior_shrinks_and_moves_in_correct_direction():
    bad, clean = AdaptiveBrain(), AdaptiveBrain()
    assert bad.calibrated_threshold('m', 'steer_failed', .7) == pytest.approx(.7)
    bad.record_outcome('m', 'chat', steer_failed=True)
    assert .67 < bad.calibrated_threshold('m', 'steer_failed', .7) < .7
    for _ in range(100):
        bad.record_outcome('m', 'chat', steer_failed=True)
        clean.record_outcome('m', 'chat', ok=True)
    assert bad.calibrated_threshold('m', 'steer_failed', .7) < .6
    assert .7 < clean.calibrated_threshold('m', 'steer_failed', .7) < .76


def test_silence_does_not_reward_failure():
    brain = AdaptiveBrain()
    brain.record_outcome('m', 'task', ok=False)
    before = brain.score_helper('m', 'task')
    for _ in range(30):
        brain.record_outcome('m', 'task')
    assert brain.score_helper('m', 'task') == before
    row = brain.snapshot()['arms'][0]
    assert row['failure'] == 1 and row['success'] == 0


def test_complexity_scales_continuously():
    easy = estimate_complexity('Hi')
    medium = estimate_complexity('Explain how to implement a Python function and test it.')
    hard = estimate_complexity('First analyze the algorithm, then implement Python code. Prove correctness, compare alternatives, and ensure constraints. Never use external packages. How should it handle errors?')
    assert 256 <= easy['budget'] < medium['budget'] < hard['budget'] <= 3200
    assert easy['score'] < medium['score'] < hard['score']
    assert easy['temperature'] > hard['temperature']


def test_helper_quality_exploration_and_latency():
    brain = AdaptiveBrain()
    for _ in range(20):
        brain.record_outcome('good', 'task', ok=True, latency_ms=100)
        brain.record_outcome('bad', 'task', ok=False, latency_ms=60000)
    assert brain.score_helper('good', 'task') > brain.score_helper('bad', 'task')
    assert brain.score_helper('unknown', 'task') > brain.score_helper('bad', 'task')


def test_threads_and_persistence(tmp_path):
    path = tmp_path / 'brain.json'
    brain = AdaptiveBrain()
    def work():
        for _ in range(100):
            brain.record_outcome('m', 'task', ok=True)
    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert brain.snapshot()['arms'][0]['success'] == 800
    saved = AdaptiveBrain(path, state=brain.snapshot())
    saved.record_outcome('m', 'task', ok=False, tokens=2)
    saved.flush()
    assert AdaptiveBrain(path).snapshot() == saved.snapshot()
    assert json.loads(path.read_text())['version'] == 1


def test_record_outcome_debounced_save_is_fast(tmp_path):
    path = tmp_path / 'fast_brain.json'
    brain = AdaptiveBrain(path)
    start = time.perf_counter()
    for _ in range(100):
        brain.record_outcome('m', 'task', ok=True)
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert elapsed_ms < 15
    brain.flush()
    assert AdaptiveBrain(path).snapshot()['arms'][0]['success'] == 100


def test_invalid_inputs():
    brain = AdaptiveBrain()
    with pytest.raises(ValueError): brain.record_outcome('m', 'task', latency_ms=float('nan'))
    with pytest.raises(ValueError): brain.calibrated_threshold('m', 'unknown', .5)
    with pytest.raises(ValueError): estimate_complexity('x', history_turns=-1)
