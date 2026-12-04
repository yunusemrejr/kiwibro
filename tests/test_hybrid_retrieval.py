"""Hybrid retrieval primitives and integration regressions."""
from kiwibro import recall, sense
from kiwibro.db import Database
from kiwibro.memory import MemoryEngine


def test_bm25_prefers_rare_terms():
    scores = recall.bm25_scores(['common', 'rare'], [['common', 'rare'], ['common'], ['common']])
    assert scores[0] > scores[1] > 0
    assert recall.bm25_scores([], []) == []


def test_rrf_combines_independent_rankings():
    scores = recall.rrf_fuse([['lexical', 'shared'], ['paraphrase', 'shared']])
    assert scores['shared'] > scores['lexical']
    assert 'paraphrase' in scores


def test_mmr_diversifies():
    items = ['a', 'duplicate', 'different']
    scores = {'a': 1.0, 'duplicate': .99, 'different': .9}
    result = recall.mmr_select(items, score_fn=scores.get,
        sim_fn=lambda a, b: 1.0 if {a, b} == {'a', 'duplicate'} else 0.0, k=2)
    assert result == ['a', 'different']


def test_decay_and_reinforcement():
    decay = recall.ebbinghaus_decay
    assert decay(0) == 1
    assert decay(21) == .575
    assert .15 <= decay(10000) < decay(21, use_count=4) < 1
    assert decay(10000, pinned=True) == 1


def test_cache_hits_invalidation_and_eviction():
    cache = recall.EmbeddingCache(2)
    calls = []
    def embed(text):
        calls.append(text)
        return text.upper()
    assert cache.get_or_compute('a', 'one', embed) == 'ONE'
    assert cache.get_or_compute('a', 'one', embed) == 'ONE'
    cache.get_or_compute('a', 'changed', embed)
    cache.get_or_compute('b', 'two', embed)
    cache.get_or_compute('a', 'one', embed)
    assert calls == ['one', 'changed', 'two', 'one']
    assert cache.hits == 1 and cache.misses == 4


class FakeSense:
    def embed(self, text):
        if 'car' in text or 'automobile' in text:
            return (1.0, 0.0)
        return (0.0, 1.0)
    def coverage(self, text):
        return 1.0


def test_semantic_dedup_and_conflicting_names(tmp_path, monkeypatch):
    reader = FakeSense()
    monkeypatch.setattr(sense, 'shared', lambda: reader)
    db = Database(tmp_path / 'db.sqlite')
    db.initialize()
    engine = MemoryEngine(db, None, lambda: {})
    first = engine.remember('User owns a car')
    second = engine.remember('User has an automobile')
    assert first['id'] == second['id']
    first = engine.remember('User owns a car named Alice')
    second = engine.remember('User owns an automobile named Bob')
    assert first['id'] != second['id']


def test_dense_candidate_survives_existing_lexical_hit(tmp_path, monkeypatch):
    reader = FakeSense()
    monkeypatch.setattr(sense, 'shared', lambda: reader)
    db = Database(tmp_path / 'db.sqlite')
    db.initialize()
    db.create_memory('fact', 'User likes the workshop', 'user likes the workshop')
    paraphrase = db.create_memory('fact', 'User owns an automobile', 'user owns an automobile')
    engine = MemoryEngine(db, None, lambda: {})
    assert paraphrase['id'] in {item['id'] for item in engine.retrieve('car workshop')}


def test_retrieval_latency_500_memories_240_turns(tmp_path):
    """Measure the combined real SQLite/Sense paths, including a new query."""
    import time
    import pytest
    from kiwibro.context import ContextEngine
    from kiwibro.memory import normalize

    if sense.shared() is None:
        pytest.skip('Kiwi Sense is unavailable')
    db = Database(tmp_path / 'benchmark.sqlite')
    db.initialize()
    for i in range(500):
        text = f'User works on project {i} involving industrial manufacturing data and operations'
        db.create_memory('fact', text, normalize(text))
    conversation = db.create_conversation()
    for i in range(240):
        db.add_message(conversation['id'], 'user' if i % 2 == 0 else 'assistant',
                       f'Project planning manufacturing operations context number {i}')
    memory = MemoryEngine(db, None, lambda: {})
    context = ContextEngine(db, None, lambda: {})

    def measure(query):
        start = time.perf_counter()
        memory.retrieve(query)
        context._recall_note(conversation, [{'seq': 241, 'role': 'user', 'content': query}], 500)
        return (time.perf_counter() - start) * 1000

    cold = measure('manufacturing operations')
    warm = max(measure('manufacturing operations') for _ in range(3))
    new_query = measure('industrial project planning')

    # Measure the pure-Python ML hybrid ranking hot path (500 cached docs: BM25 + dense + RRF + MMR)
    docs_tokens = [f'project {i} industrial manufacturing data operations'.split() for i in range(500)]
    reader = sense.shared()
    q_vec = recall.sense_vector(memory._vectors, reader, 'q_bench', 'industrial project planning')
    doc_vecs = [
        recall.sense_vector(memory._vectors, reader, f'd_{i}', f'project {i} industrial manufacturing operations')
        for i in range(500)
    ]
    samples = []
    for _ in range(5):
        t0 = time.perf_counter()
        bm25 = recall.bm25_scores(['industrial', 'project', 'planning'], docs_tokens)
        lex_ids = [f'd_{i}' for i in sorted(range(500), key=lambda i: -bm25[i])[:24]]
        dense_scores = [(i, recall.cosine(q_vec, doc_vecs[i])) for i in range(500) if doc_vecs[i] is not None]
        dense_ids = [f'd_{i}' for i, _ in sorted(dense_scores, key=lambda pair: -pair[1])[:12]]
        fused = recall.rrf_fuse([lex_ids, dense_ids])
        ranked = sorted(fused, key=lambda key: -fused[key])[:20]
        recall.mmr_select(
            ranked,
            score_fn=lambda key: fused[key],
            sim_fn=lambda a, b: recall.cosine(doc_vecs[int(a[2:])], doc_vecs[int(b[2:])]),
            k=8,
        )
        samples.append((time.perf_counter() - t0) * 1000)
    ml_hot_ms = sorted(samples)[len(samples) // 2]
    timings = f'ml_hot_median={ml_hot_ms:.2f}ms cold={cold:.2f}ms warm_max={warm:.2f}ms new_query={new_query:.2f}ms'
    print(timings)
    assert ml_hot_ms < 5.0, timings
    assert max(warm, new_query) < 250.0, timings


def test_retrieve_with_trace_reports_the_hybrid_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(sense, 'shared', lambda: FakeSense())
    db = Database(tmp_path / 'db.sqlite')
    db.initialize()
    db.create_memory('fact', 'User likes the workshop', 'user likes the workshop')
    db.create_memory('fact', 'User owns an automobile', 'user owns an automobile')
    engine = MemoryEngine(db, None, lambda: {})
    memories, trace = engine.retrieve_with_trace('car workshop')
    assert isinstance(memories, list) and memories
    assert set(trace) == {'lexical_hits', 'dense_hits', 'fused', 'selected', 'mmr_pruned', 'elapsed_ms'}
    assert all(isinstance(trace[key], int) for key in
               ('lexical_hits', 'dense_hits', 'fused', 'selected', 'mmr_pruned'))
    assert isinstance(trace['elapsed_ms'], float) and trace['elapsed_ms'] >= 0.0
    assert trace['selected'] == len(memories)
    assert trace['dense_hits'] >= 1  # the paraphrase rides along without a shared word
    assert trace['fused'] >= 1
    # the trace pass marked these as used, so compare the selected ID set
    assert {m['id'] for m in engine.retrieve('car workshop')} == {m['id'] for m in memories}
