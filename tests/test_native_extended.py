"""Differential parity tests comparing every Rust native kernel against `KIWIBRO_NATIVE=0` Python."""
from __future__ import annotations

import array
import contextlib
import csv
import math
import os
from pathlib import Path
from unittest import mock

import pytest

from kiwibro import compute, guard, inference, native, recall, sandbox, sense, terms


def _without_native():
    return mock.patch.object(native, "lib", None)


@pytest.mark.skipif(native.lib is None, reason="native library not built")
class TestComputeNativeParity:
    def _write_csv(self, path: Path) -> None:
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["region", "note", "amount", "qty", "when"])
            w.writerow(["North", 'hello\n"quoted", world', "10.50", "2", "2026-12-01"])
            w.writerow(["South", "plain", "20.25", "4", "2026-12-02"])
            w.writerow(["North", "fraction", "1/2", "1", "2026-12-03"])
            w.writerow(["East", "comma", "1,234", "3", "2026-12-04"])
            w.writerow(["South", "exact", "0.10", "5", "2026-12-05"])
            w.writerow(["South", "exact2", "0.20", "5", "2026-12-06"])

    def _ctx(self, root: Path, path: Path):
        ws = sandbox.Workspace(root)
        return type("Ctx", (), {"workspace": ws, "resolve": lambda self, name: path})()

    def test_profile_parity_bom_quotes_decimals_dates(self, tmp_path: Path):
        p = tmp_path / "data.csv"
        self._write_csv(p)
        ctx = self._ctx(tmp_path, p)
        rs_out = compute._analyze({"path": str(p)}, ctx)
        with _without_native():
            py_out = compute._analyze({"path": str(p)}, ctx)
        assert rs_out == py_out

    def test_filter_and_tied_topk_sort_parity(self, tmp_path: Path):
        p = tmp_path / "data.csv"
        self._write_csv(p)
        ctx = self._ctx(tmp_path, p)
        queries = [
            {"path": str(p), "where": "qty >= 3"},
            {"path": str(p), "where": 'region in ["North", "South"] and note not contains "fraction"'},
            {"path": str(p), "sort_by": "qty desc", "limit": 3},
            {"path": str(p), "sort_by": "amount asc", "limit": 4},
            {"path": str(p), "columns": "region,qty", "where": 'note contains "EXACT"'},
            {"path": str(p), "where": "note in []"},
            {"path": str(p), "where": 'note in [""]'},
        ]
        for q in queries:
            rs_out = compute._analyze(q, ctx)
            with _without_native():
                py_out = compute._analyze(q, ctx)
            assert rs_out == py_out, f"mismatch for {q}"

    def test_aggregate_exact_decimal_fraction_parity(self, tmp_path: Path):
        p = tmp_path / "data.csv"
        self._write_csv(p)
        ctx = self._ctx(tmp_path, p)
        queries = [
            {"path": str(p), "group_by": "region", "aggregate": "count,sum:amount,mean:amount,min:amount,max:amount,median:amount"},
            {"path": str(p), "aggregate": "count,sum:qty,mean:qty,median:qty"},
            {"path": str(p), "where": 'region == "South"', "group_by": "region", "aggregate": "sum:amount"},
        ]
        for q in queries:
            rs_out = compute._analyze(q, ctx)
            with _without_native():
                py_out = compute._analyze(q, ctx)
            assert rs_out == py_out, f"mismatch for {q}"

    def test_exponent_overflow_falls_back_cleanly(self, tmp_path: Path):
        p = tmp_path / "sci.csv"
        p.write_text("k,v\na,1e-18\na,2e-18\n", encoding="utf-8")
        ctx = self._ctx(tmp_path, p)
        q = {"path": str(p), "group_by": "k", "aggregate": "sum:v"}
        rs_out = compute._analyze(q, ctx)
        with _without_native():
            py_out = compute._analyze(q, ctx)
        assert rs_out == py_out

    def test_multibyte_date_like_and_extreme_decimal_sort_parity(self, tmp_path: Path):
        p = tmp_path / "edge.csv"
        p.write_text(
            "label,val\n"
            "Jan 1€ 2026,1000000000000000000000000000000\n"
            "1€ Jan 2026,0.000000000001\n"
            "plain,1\n"
            "neg,-0.000000000001\n"
            "negbig,-1000000000000000000000000000000\n",
            encoding="utf-8",
        )
        ctx = self._ctx(tmp_path, p)
        for q in (
            {"path": str(p)},
            {"path": str(p), "sort_by": "val asc", "limit": 5},
            {"path": str(p), "sort_by": "val desc", "limit": 5},
        ):
            rs_out = compute._analyze(q, ctx)
            with _without_native():
                py_out = compute._analyze(q, ctx)
            assert rs_out == py_out, f"edge mismatch for {q}"


@pytest.mark.skipif(native.lib is None, reason="native library not built")
class TestGuardNativeParity:
    def test_clean_prose_prefilter_zero_and_parity(self):
        prose = "A big example Match: the_model-next processed request id=abc12345 status=200\n" * 500
        assert native.guard_prefilter(prose) == 0
        assert guard.find_secrets(prose) == []

    def test_all_secret_categories_and_unicode_folding_parity(self):
        samples = [
            "plain text without anything sensitive",
            "-----BEGIN " + "RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END " + "RSA PRIVATE KEY-----",
            "aws=" + "AKIA" + "0123456789ABCDEF",
            "gh=" + "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8",
            "gl=" + "glpat-" + "AbCdEf0123456789GhIj",
            "oa=" + "sk-proj-" + "AbCdEf0123456789GhIjKl",
            "gg=" + "AIza" + "0123456789abcdefghijABCDEFGHIJ12345",
            "sl=" + "xoxb-" + "1234567890-abcdef1234",
            "wh=" + "https://hooks.slack.com/services/" + "T00000000/B00000000/XXXXXXXXXXXXXXXXXXXX",
            "st=" + "sk_live_" + "0123456789abcdef1234",
            "hf=" + "hf_" + "0123456789abcdefghijABCDEFGHIJ",
            "np=" + "npm_" + "0123456789abcdefghijABCDEFGHIJ123456",
            "py=" + "pypi-AgEIcHlwaS5vcmc" + "A" * 52,
            "dc=" + "M" + "a" * 23 + "." + "b" * 6 + "." + "c" * 27,
            "tg=" + "123456789:AA" + "a" * 33,
            "jw=" + "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.signature123",
            "password = 'X9!kL2@pQ7#mR4'",
            "api_key: Z8wQ2xY9vN4mK7pL3",
            "Authorization: Bearer AbCdEf0123456789GhIjKlMnOp",
            "postgres://admin:S3cr3tP@ss@db.local:5432/app",
            "pa\u017f\u017fword = 'X9!kL2@pQ7#mR4'",  # long-s Unicode (?i) folding
            "api_\u212aey: Z8wQ2xY9vN4mK7pL3",  # Kelvin-K Unicode (?i) folding
        ]
        for text in samples:
            rs = guard.find_secrets(text)
            with _without_native():
                py = guard.find_secrets(text)
            assert rs == py, f"mismatch for sample: {text[:40]}"

    def test_lone_surrogate_falls_back_cleanly(self):
        tok = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
        text = "prefix \ud800 " + tok
        rs = guard.find_secrets(text)
        with _without_native():
            py = guard.find_secrets(text)
        assert rs == py and len(rs) == 1
        assert math.isclose(guard.entropy("a\ud800b"), math.log2(3), rel_tol=1e-12)
    def test_entropy_parity(self):
        for s in ["", "aaaa", "abcd1234", "café naïve 🚀 日本語", "X9!kL2@pQ7#mR4"]:
            rs = guard.entropy(s)
            with _without_native():
                py = guard.entropy(s)
            assert math.isclose(rs, py, rel_tol=1e-12, abs_tol=1e-12)


@pytest.mark.skipif(native.lib is None, reason="native library not built")
class TestStreamNativeParity:
    def test_loop_start_ascii_and_unicode_parity(self):
        samples = [
            "Normal text\nwithout loops\n",
            "🚀 Heading\n" + ("**The fix**\n- Update the config value now.\n" * 4),
            "Привет мир\n" + ("Повторяющаяся строка текста здесь.\n" * 6),
            "```python\n" + ("repeat_line = 12345\n" * 6) + "```\nDone.\n",
            "İstanbul test\n" + ("Repeated line with enough characters.\n" * 6),
        ]
        for text in samples:
            rs = inference.loop_start(text)
            with _without_native():
                py = inference.loop_start(text)
            assert rs == py, f"loop_start mismatch on {text[:40]!r}"
        # Confirm emoji heading runs natively without falling back (-2)
        handled, off = native.loop_start("🚀 Heading\n" + ("**The fix**\n- Update the config value now.\n" * 4), 3)
        assert handled is True and off is not None

    def test_said_again_at_ascii_and_unicode_parity(self):
        clause = "The deployment worker checked the checksum and verified every single artifact in the release archive before starting the server process smoothly today. "
        samples = [
            "Short text.",
            "Intro sentence. " + clause * 3,
            "Café intro 🚀. " + clause * 3,
            "```sh\n" + clause * 3 + "\n```\nEnd.",
            "Başlık İstanbul. " + clause * 3,
        ]
        for text in samples:
            rs = inference.said_again_at(text)
            with _without_native():
                py = inference.said_again_at(text)
            assert rs == py, f"said_again_at mismatch on {text[:40]!r}"


@pytest.mark.skipif(native.lib is None, reason="native library not built")
class TestGrepNativeParity:
    def test_grep_parity_order_context_truncation_and_symlink_containment(self, tmp_path: Path):
        ws_root = tmp_path / "ws"
        outside = tmp_path / "outside"
        (ws_root / "a").mkdir(parents=True)
        (ws_root / "b").mkdir(parents=True)
        (ws_root / ".hidden").mkdir(parents=True)
        (ws_root / "node_modules").mkdir(parents=True)
        outside.mkdir(parents=True)

        (ws_root / "a" / "match.py").write_text("line1\nNEEDLE_HERE\nline3\n", encoding="utf-8")
        (ws_root / "b" / "match.py").write_text("alpha\nneedle_here\nomega\n", encoding="utf-8")
        (ws_root / "b" / "bin.py").write_bytes(b"\x00needle_here\n")
        (ws_root / ".hidden" / "skip.py").write_text("needle_here\n", encoding="utf-8")
        (ws_root / "node_modules" / "skip.py").write_text("needle_here\n", encoding="utf-8")
        (outside / "secret.py").write_text("needle_here\n", encoding="utf-8")
        os.symlink(outside / "secret.py", ws_root / "escape.py")
        os.symlink(ws_root / "a" / "match.py", ws_root / "b" / "inside_link.py")

        ws = sandbox.Workspace(ws_root)
        cases = [
            dict(pattern="needle_here", glob="*.py", regex=False, case_sensitive=False, context_lines=1, max_results=50),
            dict(pattern="needle_here", glob="*.py", regex=True, case_sensitive=False, context_lines=0, max_results=1),
            dict(pattern="NEEDLE_HERE", glob=None, regex=False, case_sensitive=True, context_lines=2, max_results=10),
        ]
        for kwargs in cases:
            rs = ws.grep_files(**kwargs)
            with _without_native():
                py = ws.grep_files(**kwargs)
            assert rs == py, f"grep mismatch for {kwargs}"
            assert all("secret.py" not in m["path"] and "escape.py" not in m["path"] for m in rs["matches"])


@pytest.mark.skipif(native.lib is None, reason="native library not built")
class TestSenseAndRecallNativeParity:
    def test_sense_repeat_lexsim_buckets_and_head_text_parity(self):
        s = sense.Sense()
        eng = s._engine
        a = b"the worker processed batch 42 and wrote results to disk " * 12
        b = b"the worker processed batch 43 and saved results to disk " * 4
        with _without_native():
            py_rep = eng.repeat(a)
            py_lex = eng.lexsim(a, b)
            py_bkt = eng.feature_buckets(b, 4096)
        assert math.isclose(eng.repeat(a), py_rep, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(eng.lexsim(a, b), py_lex, rel_tol=1e-12, abs_tol=1e-12)
        assert eng.feature_buckets(b, 4096) == py_bkt

        for idx, head in enumerate(eng.heads):
            if head.kind == 0:  # KIND_TEXT
                rs_logits = eng.head_text(idx, b)
                with _without_native():
                    py_logits = eng.head_text(idx, b)
                assert len(rs_logits) == len(py_logits)
                for x, y in zip(rs_logits, py_logits):
                    assert math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9)

    def test_recall_bm25_batch_cosine_and_mmr_parity(self):
        docs = [
            terms.content_words("rust native migration speeds up csv and memory recall"),
            terms.content_words("python fallback maintains exact parity"),
            [],
            terms.content_words("rust rust rust performance"),
        ]
        q = terms.content_words("rust performance parity")
        rs_bm25 = recall.bm25_scores(q, docs)
        with _without_native():
            py_bm25 = recall.bm25_scores(q, docs)
        for x, y in zip(rs_bm25, py_bm25):
            assert math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)

        vecs = [
            array.array("f", [1.0, 0.0, 0.0, 0.0]),
            array.array("f", [0.99, 0.141, 0.0, 0.0]),
            None,
            array.array("f", [0.0, 1.0, 0.0, 0.0]),
            array.array("f", [0.0, 0.0, 1.0, 0.0]),
        ]
        qvec = array.array("f", [1.0, 0.0, 0.0, 0.0])
        rs_cos = recall.batch_cosine(qvec, vecs)
        with _without_native():
            py_cos = recall.batch_cosine(qvec, vecs)
        for x, y in zip(rs_cos, py_cos):
            assert math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)

        items = list(range(len(vecs)))
        scores = {0: 1.0, 1: 0.98, 2: 0.90, 3: 0.85, 4: 0.80}
        rs_mmr = recall.mmr_select_vectors(items, score_fn=scores.__getitem__, vector_fn=lambda i: vecs[i], k=4, lambda_param=0.74)
        with _without_native():
            py_mmr = recall.mmr_select_vectors(items, score_fn=scores.__getitem__, vector_fn=lambda i: vecs[i], k=4, lambda_param=0.74)
        assert rs_mmr == py_mmr

    def test_bm25_generator_and_counter_inputs_native_and_fallback(self):
        from collections import Counter

        docs = [["rust", "rust", "rust", "fast"], ["python", "ref"], ["rust", "memory"]]
        counter_docs = [Counter(d) for d in docs]
        q = ["rust", "fast"]
        expected = recall.bm25_scores(q, docs)
        assert expected[0] > 0.0
        for disable_native in (False, True):
            ctx = _without_native() if disable_native else contextlib.nullcontext()
            with ctx:
                got_gen = recall.bm25_scores((t for t in q), ((w for w in d) for d in docs))
                got_cnt = recall.bm25_scores(q, counter_docs)
                for got in (got_gen, got_cnt):
                    assert len(got) == len(expected)
                    for a, b in zip(got, expected):
                        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)

    def test_native_wrapper_type_and_negative_arg_safety(self):
        q = array.array("f", [0.0, 1.0])
        assert recall.batch_cosine(q, [[1e39, 1.0]]) == [1.0]
        assert native.mmr_select_f32([1.0, 0.5], [q], 1, 0.7) is None
        assert native.mmr_select_f32([1.0, 0.5], [123, q], 1, 0.7) is None  # type: ignore[list-item]
        assert native.grep_files(".", ".", "x", None, case_sensitive=True, context_lines=-1, max_results=5, max_read_bytes=1024) is None
        assert native.loop_start("abc", repeats=-1) == (False, None)
        assert native.said_again_at("abc", times=-1, lag=0) == (False, None)
