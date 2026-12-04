"""Kiwi Sense: a small reading model that watches the language model.

It runs beside whichever model is loaded and never asks that model anything, so it
works the same for every model. It answers four questions about text, in well under a
millisecond each:

    how close in meaning are these two texts?     (static word-piece embeddings)
    what kind of sentence is this?                (a small trained probe)
    is this text going round in circles?          (repeated four-word runs)
    do these two texts share wording?             (byte trigrams, any language)

The core is WebAssembly (core.c -> static/sense/sense.wasm). With the `wasmtime`
package installed the server runs that file; otherwise an identical Python twin runs.
The browser always runs the WebAssembly file.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import unicodedata
from array import array
from collections import OrderedDict
from pathlib import Path
from typing import Any

from . import blob as blobfile
from .pyengine import PyEngine

DATA_DIR = Path(__file__).resolve().parents[2] / "static" / "sense"
MAX_CHARS = 4000
CACHE_SIZE = 1024
# Cosine at or above which two texts are about the same thing. Measured on content words
# (terms.gist): a question and the note that answers it score 0.43 and up, unrelated pairs
# 0.40 or less.
MEANING_MATCH = 0.42

_ASCII_PUNCT = frozenset(range(33, 48)) | frozenset(range(58, 65)) | frozenset(range(91, 97)) | frozenset(range(123, 127))
_ASCII_NORMALIZE = {
    **dict.fromkeys((*range(32), 127)),
    **dict.fromkeys((9, 10, 13), " "),
    **{code: f" {chr(code)} " for code in _ASCII_PUNCT},
}
_CJK_RANGES = (
    (0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0x20000, 0x2A6DF), (0x2A700, 0x2B73F),
    (0x2B740, 0x2B81F), (0x2B820, 0x2CEAF), (0xF900, 0xFAFF), (0x2F800, 0x2FA1F),
)
_FENCE_RE = re.compile(r"```.*?(?:```|\Z)", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_MARKUP_RE = re.compile(r"(?m)^\s{0,3}(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s?)|[*_~]{1,3}")
_SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+|\n+")


def normalize(text: str) -> str:
    """Lower case, accents removed, every word and punctuation mark separated by one space.

    This is the text form the core expects (it matches the tokenizer the embeddings
    were made with)."""
    text = text[:MAX_CHARS].lower()
    if text.isascii():
        return " ".join(text.translate(_ASCII_NORMALIZE).split())
    out: list[str] = []
    for ch in unicodedata.normalize("NFD", text):
        category = unicodedata.category(ch)
        if category == "Mn":
            continue
        if ch in "\t\n\r" or category == "Zs":
            out.append(" ")
            continue
        if category[0] == "C":
            continue
        code = ord(ch)
        if code in _ASCII_PUNCT or category[0] == "P" or any(lo <= code <= hi for lo, hi in _CJK_RANGES):
            out.append(f" {ch} ")
        else:
            out.append(ch)
    return " ".join("".join(out).split())


def prose(text: str) -> str:
    """A reply without code blocks, inline code or markdown marks: the part that is talk."""
    text = _FENCE_RE.sub(" ", text or "")
    text = _INLINE_CODE_RE.sub(" ", text)
    text = _LINK_RE.sub(r"\1", text)
    return _MARKUP_RE.sub("", text)


def sentences(text: str, limit: int = 12) -> list[str]:
    """The first ``limit`` sentences of the prose in ``text``."""
    parts = [part.strip() for part in _SENTENCE_RE.split(prose(text))]
    return [part for part in parts if part][:limit]


def softmax(scores: list[float]) -> list[float]:
    top = max(scores)
    weights = [math.exp(score - top) for score in scores]
    total = sum(weights)
    return [weight / total for weight in weights]


def calibrate_probs(probs: dict[str, float], temperature: float = 1.0) -> tuple[str | None, float, float, float]:
    """Temperature-scale a probability distribution; empty input is unknown."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not probs:
        return None, 0.0, 0.0, 0.0
    if any(not math.isfinite(p) or p < 0 for p in probs.values()) or not any(probs.values()):
        raise ValueError("probabilities must be finite, nonnegative and have positive mass")
    logs = [math.log(p) if p else -math.inf for p in probs.values()]
    highest = max(logs)
    logs = [(p - highest) / temperature if p != -math.inf else p for p in logs]
    scaled = softmax(logs)
    order = sorted(range(len(scaled)), key=scaled.__getitem__, reverse=True)
    top = scaled[order[0]]
    margin = top - (scaled[order[1]] if len(order) > 1 else 0.0)
    entropy = -sum(p * math.log(p) for p in scaled if p) / math.log(len(scaled)) if len(scaled) > 1 else 0.0
    return list(probs)[order[0]], top, margin, min(1.0, max(0.0, entropy))


class VectorIndex:
    """Reusable semantic index with token postings and cached compact vectors.

    A lexical prefilter alone misses paraphrases, so every readable vector is scored.
    Construction is separate from query timing and must be repeated if texts change.
    """

    def __init__(self, sense: "Sense", texts: list[str]) -> None:
        self.sense = sense
        self.texts = tuple(texts)
        self.vectors: list[array | None] = []
        self._precise: list[tuple[float, ...] | None] = []
        self._lexical: list[tuple[dict[int, int], int]] = []
        self.postings: dict[str, list[int]] = {}
        self._cache: OrderedDict[tuple[str, int, float], tuple[tuple[int, float], ...]] = OrderedDict()
        self._lock = threading.Lock()
        for i, text in enumerate(self.texts):
            entry = sense._vector(text)
            self.vectors.append(array('f', entry[0]) if entry and entry[1] >= 0.5 else None)
            self._precise.append(entry[0] if entry and entry[1] >= 0.5 else None)
            normal = normalize(text)
            bins = PyEngine._trigrams(normal.encode('utf-8'))
            sparse = {i: n for i, n in enumerate(bins) if n}
            self._lexical.append((sparse, sum(n * n for n in sparse.values())))
            for token in set(normal.split()):
                self.postings.setdefault(token, []).append(i)

    def candidates(self, query: str) -> set[int]:
        """Indexes sharing a normalized token, useful for optional lexical retrieval."""
        return {index for token in set(normalize(query).split()) for index in self.postings.get(token, ())}

    def nearest(self, query: str, limit: int = 3, floor: float = MEANING_MATCH) -> list[tuple[int, float]]:
        key = (normalize(query), limit, floor)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return list(cached)
        asked = self.sense._vector(query)
        if asked is None or asked[1] < 0.5:
            return []
        vector = asked[0]
        dot = getattr(math, 'sumprod', lambda a, b: sum(x * y for x, y in zip(a, b)))
        indices = None
        if len(self.vectors) > 128:
            cands = self.candidates(query)
            if len(cands) >= max(limit * 4, 32):
                indices = cands
        if indices is not None:
            hits = [(i, dot(vector, self._precise[i])) for i in indices if self._precise[i] is not None]
        else:
            hits = [(i, dot(vector, v)) for i, v in enumerate(self._precise) if v is not None]
        hits = [hit for hit in hits if hit[1] >= floor]
        hits.sort(key=lambda hit: -hit[1])
        result = hits[:limit]
        with self._lock:
            self._cache[key] = tuple(result)
            if len(self._cache) > 128:
                self._cache.popitem(last=False)
        return result

    def rank(self, query: str) -> list[tuple[int, float]]:
        """Rank with the existing meaning/wording fallback contract."""
        asked = self.sense._vector(query)
        bins = PyEngine._trigrams(normalize(query).encode('utf-8'))
        sparse = {i: n for i, n in enumerate(bins) if n}
        norm = sum(n * n for n in sparse.values())
        hits = []
        for i, (other, other_norm) in enumerate(self._lexical):
            dot = sum(n * other.get(k, 0) for k, n in sparse.items())
            wording = dot / (math.sqrt(norm) * math.sqrt(other_norm)) if norm and other_norm else 0.0
            vector = self._precise[i]
            if asked is None or asked[1] < 0.5 or vector is None:
                score = wording
            else:
                score = max(sum(x * y for x, y in zip(asked[0], vector)), 0.6 * wording)
            hits.append((i, score))
        return sorted(hits, key=lambda hit: -hit[1])


class Sense:
    """Thread-safe front door to the core. One instance serves the whole app."""

    def __init__(self, directory: Path | None = None, engine: str | None = None) -> None:
        directory = Path(directory or DATA_DIR)
        blob = (directory / "sense.bin").read_bytes()
        sections = blobfile.unpack(blob)
        self.meta: dict[str, Any] = json.loads(bytes(sections["META"])) if "META" in sections else {}
        self.labels: list[str] = list(self.meta.get("classes") or [])
        self._lock = threading.Lock()
        self._vectors: OrderedDict[str, tuple[tuple[float, ...], float] | None] = OrderedDict()
        self._nearest_cache: OrderedDict[tuple, tuple[tuple[int, float], ...]] = OrderedDict()
        wanted = (engine or os.environ.get("KIWIBRO_SENSE_ENGINE") or "auto").lower()
        self._engine: Any = None
        if wanted in ("auto", "wasm"):
            try:
                from .wasmengine import WasmEngine

                self._engine = WasmEngine(directory / "sense.wasm", blob)
            except Exception:
                if wanted == "wasm":
                    raise
        if self._engine is None:
            self._engine = PyEngine(blob)

    @property
    def engine(self) -> str:
        """"wasm" or "python": what is running the core in this process."""
        return self._engine.name

    # ---- meaning ----

    def _vector(self, text: str) -> tuple[tuple[float, ...], float] | None:
        """(unit vector, share of words recognised) for a text, or None when no word is known."""
        key = normalize(text)
        with self._lock:
            if key in self._vectors:
                self._vectors.move_to_end(key)
                return self._vectors[key]
            vector, known = self._engine.embed(key.encode("utf-8"))
            words = self._engine.last_words
            entry = (tuple(vector), known / words) if known else None
            self._vectors[key] = entry
            if len(self._vectors) > CACHE_SIZE:
                self._vectors.popitem(last=False)
            return entry

    def embed(self, text: str) -> tuple[float, ...] | None:
        entry = self._vector(text)
        return entry[0] if entry else None

    def coverage(self, text: str) -> float:
        """Share of the text's words the embeddings know (low for languages they were not made for)."""
        entry = self._vector(text)
        return entry[1] if entry else 0.0

    def similarity(self, a: str, b: str) -> float | None:
        """Cosine of the two meanings (-1..1); None when the embeddings cannot read one of them."""
        first, second = self._vector(a), self._vector(b)
        if first is None or second is None or min(first[1], second[1]) < 0.5:
            return None
        return sum(x * y for x, y in zip(first[0], second[0]))

    def lexical(self, a: str, b: str) -> float:
        """Shared wording (0..1), whatever the language."""
        with self._lock:
            return self._engine.lexsim(normalize(a).encode("utf-8"), normalize(b).encode("utf-8"))

    def closeness(self, a: str, b: str) -> float:
        """One number for ranking: meaning when it can be read, wording otherwise."""
        meaning = self.similarity(a, b)
        wording = self.lexical(a, b)
        return wording if meaning is None else max(meaning, 0.6 * wording)

    def nearest(self, query: str, texts: list[str], limit: int = 3,
                floor: float = MEANING_MATCH) -> list[tuple[int, float]]:
        """The texts that mean something close to the query, in other words or the same:
        (index, cosine) at or above ``floor``, closest first. Empty when the embeddings
        cannot read the query (another language, no known word)."""
        cache_key = (normalize(query), tuple(texts), limit, floor)
        with self._lock:
            cached = self._nearest_cache.get(cache_key)
            if cached is not None:
                self._nearest_cache.move_to_end(cache_key)
                return list(cached)
        asked = self._vector(query)
        if asked is None or asked[1] < 0.5:
            return []
        hits: list[tuple[int, float]] = []
        for index, text in enumerate(texts):
            entry = self._vector(text)
            if entry is None or entry[1] < 0.5:
                continue
            score = sum(x * y for x, y in zip(asked[0], entry[0]))
            if score >= floor:
                hits.append((index, score))
        hits.sort(key=lambda item: -item[1])
        result = hits[:limit]
        with self._lock:
            self._nearest_cache[cache_key] = tuple(result)
            if len(self._nearest_cache) > 8:
                self._nearest_cache.popitem(last=False)
        return result

    def rank(self, query: str, texts: list[str]) -> list[tuple[int, float]]:
        """(index, closeness) for every text, closest first."""
        scored = [(index, self.closeness(query, text)) for index, text in enumerate(texts)]
        return sorted(scored, key=lambda item: -item[1])

    # ---- behaviour ----

    def probe(self, sentence: str) -> dict[str, float]:
        """Probability of each behaviour class for one sentence ({} without a trained probe)."""
        key = normalize(sentence)
        if not key or not self.labels:
            return {}
        with self._lock:
            scores = self._engine.probe(key.encode("utf-8"))
        if not scores:
            return {}
        return dict(zip(self.labels, softmax(scores)))

    def probe_detail(self, text: str, temperature: float = 1.0) -> dict:
        probs = self.probe(text)
        label, confidence, margin, entropy = calibrate_probs(probs, temperature)
        return {"raw_probabilities": probs, "label": label, "confidence": confidence,
                "margin": margin, "entropy": entropy}

    def head_confidence(self, tag: str, text: str, labels: list[str], temperature: float = 1.0) -> tuple[str | None, float, float, float]:
        scores = self.head_text(tag, text)
        if scores is None:
            return calibrate_probs({}, temperature)
        if len(scores) != len(labels) or len(set(labels)) != len(labels):
            raise ValueError("labels must uniquely match head outputs")
        return calibrate_probs(dict(zip(labels, softmax(scores))), temperature)

    def semantic_stall(self, chunks: list[str], threshold: float = 0.86) -> dict:
        """Detect adjacent paraphrases; max_sim is a bounded heuristic, not a probability."""
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        parts = [part for chunk in chunks for part in sentences(chunk) if part.strip()]
        streak = longest = 0
        maximum = 0.0
        for a, b in zip(parts, parts[1:]):
            cosine = self.similarity(a, b)
            # Static word-piece cosine underestimates many paraphrases. Map its
            # positive range to a sensitivity scale; unknown text uses wording.
            score = max(0.0, min(1.0, 0.6 + 0.4 * cosine)) if cosine is not None else self.lexical(a, b)
            maximum = max(maximum, score)
            streak = streak + 1 if score >= threshold else 0
            longest = max(longest, streak)
        return {"stalled": longest >= 2, "max_sim": maximum, "streak": longest,
                "reason": "repeated semantic similarity" if longest >= 2 else "no sustained repetition"}

    def topic_coherence(self, query: str, response: str) -> dict:
        """Estimate topic alignment from embeddings and shared content words."""
        stop = {"what", "when", "where", "which", "with", "that", "this", "from", "your", "about", "would", "could", "please", "explain", "tell", "have", "does", "the", "and", "for", "how", "why", "are", "you"}
        anchors = {word for word in normalize(query).split() if len(word) > 2 and word not in stop}
        reply = set(normalize(response).split())
        lexical = len(anchors & reply) / len(anchors) if anchors else 0.0
        similarity = self.similarity(query, response)
        semantic = max(0.0, min(1.0, similarity)) if similarity is not None else 0.0
        score = 0.65 * semantic + 0.35 * lexical
        return {"coherent": bool(query.strip() and response.strip()) and score >= 0.3,
                "score": score, "semantic": semantic, "lexical": lexical}

    def repeat(self, text: str) -> float:
        """Share of four-word runs that already appeared earlier in the text (0..1)."""
        with self._lock:
            return self._engine.repeat(normalize(text).encode("utf-8"))

    # ---- helpers (trained heads; texts arrive already prepared) ----

    def head_index(self, tag: str) -> int | None:
        for index, head in enumerate(getattr(self._engine, "heads", [])):
            if head.tag == tag:
                return index
        return None

    def head_text(self, tag: str, text: str) -> list[float] | None:
        index = self.head_index(tag)
        if index is None or not text:
            return None
        with self._lock:
            return self._engine.head_text(index, text.encode("utf-8"))

    def head_pair(self, tag: str, a: str, b: str) -> list[float] | None:
        index = self.head_index(tag)
        if index is None:
            return None
        with self._lock:
            return self._engine.head_pair(index, a.encode("utf-8"), b.encode("utf-8"))

    def head_tokens(self, tag: str, text: str) -> list[list[float]] | None:
        index = self.head_index(tag)
        if index is None or not text:
            return None
        with self._lock:
            return self._engine.head_tokens(index, text.encode("utf-8"))

    @property
    def helpers(self):
        """The helper deciders (kiwibro.sense.helpers.Helpers) of this data file."""
        if getattr(self, "_helpers", None) is None:
            from .helpers import Helpers

            self._helpers = Helpers(self)
        return self._helpers


_shared: Sense | None = None
_shared_lock = threading.Lock()
_shared_failed = False


def shared() -> Sense | None:
    """The app-wide instance, loaded on first use; None when the data file is missing or damaged."""
    global _shared, _shared_failed
    if _shared is None and not _shared_failed:
        with _shared_lock:
            if _shared is None and not _shared_failed:
                try:
                    _shared = Sense()
                except Exception:
                    _shared_failed = True
    return _shared
