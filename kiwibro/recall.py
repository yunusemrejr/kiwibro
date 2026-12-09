"""A question about the user's own saved facts, checked against what is saved.

"Where do I live?" has its answer in memory ("User lives in Ankara"). A small model deep in a
session sometimes answers it with an older answer, or says it was never told. The fact's own
name or figure has to be in the reply: if it is not, the model is shown the fact once more, and
after that Kiwibro says the fact itself. Only questions that ask for the fact are checked;
"what should I cook tonight?" is the model's to answer.
"""

from __future__ import annotations

import re
from typing import Any

from . import terms

MAX_WORDS = 14
_ASKS_FOR_A_FACT = re.compile(
    r"^\W*(?:(?:and|so|ok|okay|hey|kiwibro|now|then|also)\W+)*(?:"
    r"what(?:'s|s|\s+is|\s+are|\s+was)\s+(?:the\s+name\s+of\s+)?my\b|"
    r"(?:where|when)\s+(?:do|did|am|was|is)\s+(?:i|my)\b|who\s+(?:is|are|was)\s+my\b|how\s+old\s+(?:am\s+i|is\s+my)\b|"
    r"which\s+\w+\s+(?:do|did|am)\s+i\b|what\s+(?:do|did)\s+i\s+(?:do|like|prefer|use|own|have|study|drive|work)\b|"
    r"(?:do|can)\s+you\s+(?:remember|know|recall)\b.*\b(?:my|i)\b|what\s+do\s+you\s+(?:remember|know)\s+about\s+m[ey]\b)",
    re.I,
)
_ABOUT_USER = re.compile(r"^\W*(?:the\s+)?user(?:(?P<owns>'s|’s)|\b)\s*", re.I)
_ATTRIBUTE = frozenset({"name", "call", "remember", "know", "recall", "tell"})  # they ask for the fact, they are not its subject
_BE = {"is": "are", "has": "have", "was": "were", "does": "do", "doesn't": "don't", "isn't": "aren't", "hasn't": "haven't"}
_WORD = re.compile(r"[^\W_][\w'’-]*")


def asks_for_a_fact(message: str) -> bool:
    """The question asks for something the user told Kiwibro about themselves."""
    text = (message or "").replace("’", "'").strip()
    return len(text.split()) <= MAX_WORDS and bool(_ASKS_FOR_A_FACT.match(text))


def _stems(text: str) -> set[str]:
    return {terms.stem(word) for word in terms.content_words(text)} - {"user"}


def answers(message: str, facts: list[str]) -> list[tuple[str, tuple[str, ...]]]:
    """The saved facts a question asks for, each with the words that are its answer: the names
    and figures it has and the question does not (all its other words, for a fact without any)."""
    asked = _stems(re.sub(r"\bwhats\b", "what is", message or "", flags=re.I))
    subject = asked - {terms.stem(word) for word in _ATTRIBUTE}
    found: list[tuple[str, tuple[str, ...]]] = []
    for fact in facts:
        if not asked or not _ABOUT_USER.match(fact) or not (subject or asked) <= _stems(fact):
            continue
        if not subject:  # "what's my name?" asks about the user: "User's name is Ana", not "User has a cat named Pamuk"
            first = terms.content_words(_ABOUT_USER.sub("", fact))[:1]
            if not first or terms.stem(first[0]) not in asked:
                continue
        new = [word for word in _WORD.findall(_ABOUT_USER.sub("", fact))
               if terms.stem(word.lower()) not in asked and word.lower() not in terms.STOPWORDS]
        named = [word for word in new if word[0].isupper() or word[0].isdigit()]
        if named or new:
            found.append((fact, tuple(named or new)))
    return found


def said(reply: str, found: list[tuple[str, tuple[str, ...]]]) -> bool:
    """The reply gives the answer word of one of the facts."""
    spoken = {word.lower().strip("'’") for word in _WORD.findall(reply or "")}
    spoken |= {terms.stem(word) for word in spoken}
    return any(word.lower() in spoken or terms.stem(word.lower()) in spoken for _fact, telling in found for word in telling)


def to_the_user(fact: str) -> str:
    """A saved fact as it is said to the user: "User lives in Ankara" -> "you live in Ankara"."""
    about = _ABOUT_USER.match(fact)
    rest = fact[about.end():].strip().rstrip(".") if about else fact.strip().rstrip(".")
    if not about:
        return rest
    if about.group("owns"):
        return f"your {rest}"
    verb, _, tail = rest.partition(" ")
    low = verb.lower()
    if low in _BE:
        verb = _BE[low]
    elif low.endswith("ies") and len(low) > 4:
        verb = low[:-3] + "y"
    elif low.endswith(("sses", "shes", "ches", "xes", "zes", "oes")):
        verb = low[:-2]
    elif low.endswith("s") and not low.endswith("ss"):
        verb = low[:-1]
    return f"you {verb} {tail}".strip()


def told(found: list[tuple[str, tuple[str, ...]]], newest: Any = None) -> str:
    """The answer in the saved fact's own words."""
    fact = found[0][0] if newest is None else newest
    return f"From what you told me: {to_the_user(fact)}."

# Shared local retrieval primitives. The cache is process-local and bounded; callers
# supply stable document IDs and the current text so edits invalidate old vectors.
from array import array
from collections import Counter, OrderedDict
from collections.abc import Mapping
from math import exp, log1p, sqrt, sumprod
from threading import Lock


def bm25_scores(query_tokens, docs_tokens, *, k1=1.5, b=0.75):
    query_list = list(query_tokens)
    docs_list = [doc if isinstance(doc, Mapping) else list(doc) for doc in docs_tokens]
    n = len(docs_list)
    if not n:
        return []
    if not any(isinstance(doc, Mapping) for doc in docs_list):
        from . import native
        fast = native.bm25_scores(query_list, docs_list, float(k1), float(b))
        if fast is not None:
            return fast
    docs = [Counter(doc) for doc in docs_list]
    lengths = [sum(doc.values()) for doc in docs]
    avg = sum(lengths) / n or 1.0
    query = set(query_list)
    frequencies = Counter(token for doc in docs for token in query if token in doc)
    weights = {token: log1p((n - count + 0.5) / (count + 0.5)) for token, count in frequencies.items()}
    scores = []
    for doc, length in zip(docs, lengths):
        norm = k1 * (1 - b + b * length / avg)
        scores.append(sum(weights[t] * doc[t] * (k1 + 1) / (doc[t] + norm) for t in weights if doc[t]))
    return scores


def rrf_fuse(ranked_lists: list[list[str]], *, k: int = 60, weights: list[float] | None = None) -> dict[str, float]:
    if k < 0 or (weights is not None and len(weights) != len(ranked_lists)):
        raise ValueError('invalid RRF parameters')
    scores: dict[str, float] = {}
    for ranking, weight in zip(ranked_lists, weights if weights is not None else [1.0] * len(ranked_lists)):
        seen = set()
        for rank, item in enumerate(ranking, 1):
            if item not in seen:
                scores[item] = scores.get(item, 0.0) + weight / (k + rank)
                seen.add(item)
    return scores


def ebbinghaus_decay(age_days: float, *, use_count: int = 0, pinned: bool = False, half_life_days: float = 21.0) -> float:
    if half_life_days <= 0:
        raise ValueError('half_life_days must be positive')
    if pinned:
        return 1.0
    lifetime = half_life_days * (1 + log1p(max(0, use_count)))
    return 0.15 + 0.85 * exp(-0.6931471805599453 * max(0.0, age_days) / lifetime)


def mmr_select(candidates, *, score_fn, sim_fn, k: int, lambda_param: float = 0.72) -> list:
    if not 0 <= lambda_param <= 1:
        raise ValueError('lambda_param must be between 0 and 1')
    remaining = list(candidates)
    scores = [score_fn(item) for item in remaining]
    similarities = [0.0] * len(remaining)
    selected = []
    while remaining and len(selected) < max(0, k):
        index = max(range(len(remaining)), key=lambda i: lambda_param * scores[i] - (1 - lambda_param) * similarities[i])
        chosen = remaining.pop(index)
        scores.pop(index)
        similarities.pop(index)
        selected.append(chosen)
        for i, item in enumerate(remaining):
            similarities[i] = max(similarities[i], sim_fn(chosen, item))
    return selected


class EmbeddingCache:
    """Thread-safe LRU keyed by document identity and text content."""
    def __init__(self, max_size=2048):
        if max_size < 1:
            raise ValueError('max_size must be positive')
        self.max_size = max_size
        self._entries = OrderedDict()
        self._lock = Lock()
        self.hits = 0
        self.misses = 0

    def get_or_compute(self, doc_id, text, embed):
        # Retaining the actual text avoids hash collisions and detects edits reliably.
        key = (doc_id, text)
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                self.hits += 1
                return self._entries[key]
            self.misses += 1
            value = embed(text)
            self._entries[key] = value
            if len(self._entries) > self.max_size:
                self._entries.popitem(last=False)
            return value

    def get_or_embed(self, doc_id, text, embed):
        """The unit vector of ``text`` as a compact ``array('f')``, embedded once per text.

        Stored normalized so the dense pass and MMR only ever need a dot product
        (``cosine``), and float32 so hundreds of memories stay small in memory.
        ``None`` (text the embeddings cannot read) is cached too: it is a real answer.
        """
        return self.get_or_compute(doc_id, text, lambda value: _unit(embed(value)))


def _unit(vector):
    """A unit ``array('f')`` of a vector (float32 keeps hundreds of memories small), or None."""
    if vector is None:
        return None
    values = array('f', vector)
    norm = sqrt(sumprod(values, values))
    if norm > 0:
        for index, value in enumerate(values):
            values[index] = value / norm
    return values


def sense_vector(cache, reader, doc_id, text, preprocess=None):
    """The meaning of ``text`` as read by Kiwi Sense, unit-normalized and cached per document.

    Nothing when the embeddings do not read the text: fewer than half its words known
    (``coverage``) is not something to rank closeness on, and a memory it cannot read
    never becomes a dense hit.
    """
    def embed(value):
        value = preprocess(value) if preprocess else value
        return reader.embed(value) if reader.coverage(value) >= 0.5 else None
    return cache.get_or_embed((id(reader), doc_id), text, embed)


def cosine(a, b):
    """Cosine of two unit vectors: a dot product, 0.0 when either is missing."""
    if a is None or b is None or len(a) != len(b):
        return 0.0
    return sumprod(a, b)


def batch_cosine(query, vectors):
    """Cosine of one unit vector against a list of unit vectors (Rust fast path)."""
    if query is None or not vectors:
        return [0.0] * len(vectors)
    if isinstance(query, array) and query.typecode == 'f':
        from . import native
        fast = native.batch_cosine_f32(query, vectors)
        if fast is not None:
            return fast
    return [cosine(query, vec) for vec in vectors]


def mmr_select_vectors(candidates, *, score_fn, vector_fn, k: int, lambda_param: float = 0.72) -> list:
    """MMR selection over unit `array('f')` vectors using Rust when available."""
    if not 0 <= lambda_param <= 1:
        raise ValueError('lambda_param must be between 0 and 1')
    items = list(candidates)
    if not items or k <= 0:
        return []
    vectors = [vector_fn(item) for item in items]
    scores = [float(score_fn(item)) for item in items]
    from . import native
    if any(isinstance(v, array) and v.typecode == 'f' for v in vectors):
        indices = native.mmr_select_f32(scores, vectors, k, float(lambda_param))
        if indices is not None:
            return [items[i] for i in indices]
    by_id = {id(item): (score, vec) for item, score, vec in zip(items, scores, vectors)}
    return mmr_select(
        items,
        score_fn=lambda item: by_id[id(item)][0],
        sim_fn=lambda a, b: max(0.0, cosine(by_id[id(a)][1], by_id[id(b)][1])),
        k=k,
        lambda_param=lambda_param,
    )
