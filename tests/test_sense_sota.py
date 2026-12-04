import math
import statistics
import time

import pytest

from kiwibro.sense import Sense, VectorIndex, calibrate_probs


@pytest.fixture(scope='module')
def sense():
    return Sense(engine='python')


def test_index_matches_exhaustive_even_without_shared_words(sense):
    docs = ['The stock market fell sharply.', 'You should take your puppy to the vet.',
            'France has a famous capital.', 'A dog may need veterinary care.']
    index = VectorIndex(sense, docs)
    query = 'my dog is sick'
    expected = sense.nearest(query, docs, limit=4, floor=-1)
    actual = index.nearest(query, limit=4, floor=-1)
    assert [i for i, _ in actual] == [i for i, _ in expected]
    assert [p for _, p in actual] == pytest.approx([p for _, p in expected], abs=1e-12)
    expected_rank = sense.rank(query, docs)
    actual_rank = index.rank(query)
    assert [i for i, _ in actual_rank] == [i for i, _ in expected_rank]
    assert [p for _, p in actual_rank] == pytest.approx([p for _, p in expected_rank], abs=1e-12)
    assert 3 in index.candidates(query)
    assert index.nearest('', floor=0) == []
    before = sense.nearest(query, docs, floor=-1)
    docs[0] = query
    after = sense.nearest(query, docs, floor=-1)
    assert after[0][0] == 0 and after != before


def test_index_500_documents_timing(sense):
    docs = [f'The capital of France and the city number {i}.' for i in range(500)]
    index = VectorIndex(sense, docs)
    query = 'the capital of France'
    expected = sense.nearest(query, docs, limit=5)
    assert [x[0] for x in index.nearest(query, limit=5)] == [x[0] for x in expected]
    times = []
    for _ in range(100):
        start = time.perf_counter()
        index.nearest(query, limit=5)
        times.append((time.perf_counter() - start) * 1000)
    print(f'500 documents cached median {statistics.median(times):.4f} ms')
    assert statistics.median(times) < 5


def test_probability_calibration():
    label, p, margin, entropy = calibrate_probs({'a': .8, 'b': .2})
    assert (label, p, margin) == pytest.approx(('a', .8, .6))
    assert 0 < entropy < 1
    assert calibrate_probs({'a': .8, 'b': .2}, 2)[1] < p
    assert calibrate_probs({'a': .5, 'b': .5})[3] == pytest.approx(1)
    assert calibrate_probs({}) == (None, 0, 0, 0)
    with pytest.raises(ValueError): calibrate_probs({'a': -1}, 1)
    with pytest.raises(ValueError): calibrate_probs({'a': 1}, 0)
    assert all(math.isfinite(x) for x in calibrate_probs({'a': 1e-300, 'b': 1e-300}, 1e-320)[1:])


def test_stall_paraphrase_and_progression(sense):
    loop = ['The dog is sick and needs to see a veterinarian.',
            'The sick dog should visit a vet for treatment.',
            'A veterinarian should treat the ill dog soon.']
    normal = ['First install the package.', 'Next configure the server.', 'Finally run the test suite.']
    assert sense.semantic_stall(loop)['stalled']
    assert not sense.semantic_stall(normal)['stalled']
    assert not sense.semantic_stall([])['stalled']


def test_coherence_and_probe(sense):
    q = 'What is Python list reversal?'
    related = sense.topic_coherence(q, 'Use reversed to reverse a Python list.')
    unrelated = sense.topic_coherence(q, 'Bananas grow on tropical plants.')
    assert related['coherent'] and not unrelated['coherent']
    assert related['score'] > unrelated['score']
    detail = sense.probe_detail('Hello there.')
    assert detail['label'] in sense.labels and 0 <= detail['entropy'] <= 1
    assert sense.probe('') == {}
