"""Small, evidence-driven online routing statistics and complexity estimates.

Only explicit outcomes update success rates. A missing outcome is unknown, not success.
State can be exported as JSON-compatible data or saved atomically to an optional path.
"""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
import threading
import time
from pathlib import Path

_SIGNALS = ("steer_failed", "semantic_stalled", "tool_rescued", "user_retried")
_WORD = re.compile(r"\b[\w]+\b", re.UNICODE)


def estimate_complexity(text: str, *, sense_reading=None, history_turns: int = 0) -> dict:
    """Estimate a budget from bounded, observable text features; not model confidence."""
    if not isinstance(text, str) or not isinstance(history_turns, int) or history_turns < 0:
        raise ValueError("text must be a string and history_turns a nonnegative integer")
    text = text[:16000]
    lower = text.lower()
    words = _WORD.findall(lower)
    score = 0.06 + min(len(words) / 500, 0.20)
    reasons = []
    features = (
        (r"\b(?:then|after|before|first|second|finally|step|next)\b|\n\s*(?:\d+[.)]|[-*])\s", 0.055, 0.20, "multiple steps"),
        (r"```|\b(?:code|function|algorithm|debug|implement|sql|python|typescript)\b", 0.09, 0.18, "technical work"),
        (r"[=∑∫]|\b(?:prove|derive|theorem|equation|optimize|compare|analy[sz]e|reason)\b", 0.08, 0.16, "analysis or logic"),
        (r"\b(?:must|should|without|unless|only|never|ensure|constraint|require|except)\b", 0.04, 0.16, "constraints"),
        (r"\?|\b(?:why|how|whether)\b", 0.025, 0.10, "questions"),
    )
    for pattern, weight, cap, reason in features:
        n = len(re.findall(pattern, lower))
        if n:
            score += min(cap, n * weight)
            reasons.append(reason)
    score += min(history_turns, 20) * 0.004
    if history_turns:
        reasons.append("conversation history")
    if sense_reading is not None:
        get = sense_reading.get if isinstance(sense_reading, dict) else lambda key, default=None: getattr(sense_reading, key, default)
        intent = get("intent", "")
        sure = get("sure", {}) or {}
        confidence = sure.get("intent", 0) if isinstance(sure, dict) else 0
        if intent in ("task", "question") and isinstance(confidence, (int, float)) and math.isfinite(confidence):
            score += max(0.0, min(1.0, confidence)) * 0.04
            reasons.append("sense intent")
        shift = get("shift", None)
        if isinstance(shift, (tuple, list)) and len(shift) == 2 and shift[0] == "followup" and isinstance(shift[1], (int, float)) and math.isfinite(shift[1]):
            score += max(0.0, min(1.0, shift[1])) * 0.03
            reasons.append("sense follow-up")
    score = max(0.0, min(1.0, score))
    return {"score": score, "budget": round(256 + score * 2944),
            "temperature": round(0.7 - 0.4 * score, 3), "reasons": reasons}


class AdaptiveBrain:
    """Thread-safe in-process learner. A path is optional and is owned by this instance."""
    def __init__(self, path=None, *, state=None, save_interval_s=2.0):
        if isinstance(save_interval_s, bool) or not isinstance(save_interval_s, (int, float)) or not math.isfinite(save_interval_s) or save_interval_s < 0:
            raise ValueError("save_interval_s must be a finite nonnegative number")
        self._lock = threading.RLock()
        self.path = Path(path) if path is not None else None
        self._dirty = False
        self._last_save = 0.0
        self._save_interval_s = float(save_interval_s)
        if state is not None:
            data = state
        elif self.path is not None and self.path.exists():
            with self.path.open(encoding="utf-8") as source:
                data = json.load(source)
        else:
            data = {"version": 1, "arms": []}
        if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("arms"), list):
            raise ValueError("invalid adaptive state")
        self._arms = {}
        for row in data["arms"]:
            if not isinstance(row, dict) or not isinstance(row.get("model_id"), str) or not isinstance(row.get("task_kind"), str):
                raise ValueError("invalid adaptive arm")
            key = (row["model_id"], row["task_kind"])
            if key in self._arms:
                raise ValueError("duplicate adaptive arm")
            if not all(isinstance(row.get(k), int) and not isinstance(row[k], bool) and row[k] >= 0
                       for k in ("success", "failure", "latency_count", "tokens_count")):
                raise ValueError("invalid adaptive counts")
            if not all(isinstance(row.get(k), (int, float)) and not isinstance(row[k], bool)
                       and math.isfinite(row[k]) and row[k] >= 0 for k in ("latency_total", "tokens_total")):
                raise ValueError("invalid adaptive metrics")
            signals = row.get("signals")
            if not isinstance(signals, dict) or any(
                not isinstance(signals.get(signal), dict) or any(
                    not isinstance(signals[signal].get(k), int) or isinstance(signals[signal][k], bool)
                    or signals[signal][k] < 0 for k in ("clean", "failure")) for signal in _SIGNALS
            ):
                raise ValueError("invalid adaptive signals")
            # Keep an independent JSON-compatible copy.
            self._arms[key] = json.loads(json.dumps(row))

    def _state(self):
        return {"version": 1, "arms": [dict(row) for row in self._arms.values()]}

    def _save(self):
        if self.path is None:
            self._dirty = False
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=".adaptive-", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                json.dump(self._state(), out, allow_nan=False)
            os.replace(name, self.path)
        finally:
            if os.path.exists(name):
                os.unlink(name)
        self._dirty = False
        self._last_save = time.monotonic()

    def flush(self):
        with self._lock:
            self._save()

    def record_outcome(self, model_id, task_kind, *, ok=None, steer_failed=False,
                       semantic_stalled=False, tool_rescued=False, user_retried=False,
                       latency_ms=None, tokens=None):
        if not all(isinstance(x, str) and x for x in (model_id, task_kind)):
            raise ValueError("model_id and task_kind must be nonempty strings")
        flags = (steer_failed, semantic_stalled, tool_rescued, user_retried)
        if ok is not None and not isinstance(ok, bool) or any(not isinstance(f, bool) for f in flags):
            raise ValueError("outcomes must be booleans")
        for value in (latency_ms, tokens):
            if value is not None and (isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0):
                raise ValueError("metrics must be finite nonnegative numbers")
        with self._lock:
            key = (model_id, task_kind)
            row = self._arms.setdefault(key, {"model_id": model_id, "task_kind": task_kind, "success": 0, "failure": 0,
                                                "signals": {s: {"failure": 0, "clean": 0} for s in _SIGNALS},
                                                "latency_total": 0.0, "latency_count": 0, "tokens_total": 0, "tokens_count": 0})
            # A verified negative signal is a failure even without an explicit ok.
            if ok is False or any(flags):
                row["failure"] += 1
            elif ok is True:
                row["success"] += 1
            for signal, flag in zip(_SIGNALS, flags):
                if flag:
                    row["signals"][signal]["failure"] += 1
                elif ok is True and not any(flags):
                    row["signals"][signal]["clean"] += 1
            if latency_ms is not None:
                row["latency_total"] += latency_ms
                row["latency_count"] += 1
            if tokens is not None:
                row["tokens_total"] += tokens
                row["tokens_count"] += 1
            self._dirty = True
            if self.path is not None and time.monotonic() - self._last_save >= self._save_interval_s:
                self._save()

    def calibrated_threshold(self, model_id, signal_name, base_threshold, *, min_t=0.35, max_t=0.92):
        if signal_name not in _SIGNALS or not all(isinstance(x, (float, int)) and math.isfinite(x) for x in (base_threshold, min_t, max_t)) or not 0 <= min_t <= max_t <= 1:
            raise ValueError("invalid signal or threshold bounds")
        with self._lock:
            rows = [r["signals"][signal_name] for (model, _), r in self._arms.items() if model == model_id]
            failures = sum(r["failure"] for r in rows)
            clean = sum(r["clean"] for r in rows)
        rate = (2 + failures) / (10 + failures + clean)
        return min(max_t, max(min_t, base_threshold + 0.3 * (0.2 - rate)))

    def score_helper(self, model_id, task_kind, *, base_score=0.5):
        if isinstance(base_score, bool) or not isinstance(base_score, (float, int)) or not math.isfinite(base_score) or not 0 <= base_score <= 1:
            raise ValueError("base_score must be between 0 and 1")
        with self._lock:
            row = self._arms.get((model_id, task_kind))
            n = row["success"] + row["failure"] if row else 0
            successes = row["success"] if row else 0
            total = sum(r["success"] + r["failure"] for (_, kind), r in self._arms.items() if kind == task_kind)
            mean_latency = row["latency_total"] / row["latency_count"] if row and row["latency_count"] else 0
        quality = (8 + successes) / (10 + n)
        adjustment = (quality - 0.8) * 0.6
        bonus = min(0.15, 0.08 * math.sqrt(math.log(total + 2) / (n + 1)))
        penalty = min(0.15, mean_latency / 60000 * 0.15)
        return max(0.0, min(1.0, base_score + adjustment + bonus - penalty))

    def snapshot(self, model_id=None):
        with self._lock:
            return json.loads(json.dumps({"version": 1, "arms": [row for (model, _), row in self._arms.items() if model_id is None or model == model_id]}))


_SHARED_LOCK = threading.Lock()
_SHARED_BRAIN: AdaptiveBrain | None = None


def shared(path: str | Path | None = None) -> AdaptiveBrain:
    """Return the process-wide AdaptiveBrain, persisted under DATA_DIR when available."""
    global _SHARED_BRAIN
    with _SHARED_LOCK:
        if _SHARED_BRAIN is None:
            target = path
            if target is None:
                try:
                    from . import config
                    target = Path(config.DATA_DIR) / "adaptive_brain.json"
                except Exception:
                    target = None
            _SHARED_BRAIN = AdaptiveBrain(path=target)
        return _SHARED_BRAIN
