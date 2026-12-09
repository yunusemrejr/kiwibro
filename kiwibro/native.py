"""Optional, dependency-free Rust native kernels; Python remains the exact reference."""
from __future__ import annotations

import ctypes
import json
import os
from array import array
from pathlib import Path
from typing import Any


def _load():
    if os.environ.get("KIWIBRO_NATIVE") == "0":
        return None
    package = Path(__file__).resolve().parent
    candidates = []
    if os.environ.get("KIWIBRO_NATIVE_LIB"):
        candidates.append(Path(os.environ["KIWIBRO_NATIVE_LIB"]))
    candidates.extend(
        (
            package / "libkiwibro_native.so",
            package.parent / "native/target/release/libkiwibro_native.so",
        )
    )
    f64p = ctypes.POINTER(ctypes.c_double)
    f32p = ctypes.POINTER(ctypes.c_float)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    i8p = ctypes.POINTER(ctypes.c_int8)
    u16p = ctypes.POINTER(ctypes.c_uint16)
    i64p = ctypes.POINTER(ctypes.c_int64)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    sizep = ctypes.POINTER(ctypes.c_size_t)
    voidpp = ctypes.POINTER(ctypes.c_void_p)
    sz = ctypes.c_size_t

    for path in candidates:
        try:
            cdll = ctypes.CDLL(str(path))
            # Core Sense kernels (v0.1 ABI preserved verbatim)
            cdll.kb_forward.argtypes = [f64p, sz, f64p, f64p, sz, f64p, f64p, sz, f64p]
            cdll.kb_forward.restype = None
            cdll.kb_embedding_sum.argtypes = [u32p, sz, i8p, sz, u16p, sz, sz, i64p]
            cdll.kb_embedding_sum.restype = ctypes.c_int32
            cdll.kb_feature_sums.argtypes = [u32p, sz, i8p, sz, sz, i64p]
            cdll.kb_feature_sums.restype = None

            # Extended v0.2 kernels (optional so older .so files still work for v0.1 kernels)
            _bind_optional(
                cdll,
                "kb_free_buf",
                [ctypes.c_void_p, sz, sz],
                None,
            )
            _bind_optional(
                cdll,
                "kb_sense_repeat",
                [ctypes.c_char_p, sz],
                ctypes.c_double,
            )
            _bind_optional(
                cdll,
                "kb_sense_lexsim",
                [ctypes.c_char_p, sz, ctypes.c_char_p, sz],
                ctypes.c_double,
            )
            _bind_optional(
                cdll,
                "kb_sense_feature_buckets",
                [ctypes.c_char_p, sz, sz, u32p, sz],
                ctypes.c_ssize_t,
            )
            _bind_optional(
                cdll,
                "kb_sense_text_mean_forward",
                [ctypes.c_char_p, sz, i8p, sz, sz, ctypes.c_double, f64p, f64p, sz, f64p, f64p, sz, f64p],
                ctypes.c_int32,
            )
            _bind_optional(
                cdll,
                "kb_shannon_entropy",
                [ctypes.c_char_p, sz],
                ctypes.c_double,
            )
            _bind_optional(
                cdll,
                "kb_guard_prefilter",
                [ctypes.c_char_p, sz],
                ctypes.c_uint32,
            )
            _bind_optional(
                cdll,
                "kb_loop_start",
                [ctypes.c_char_p, sz, sz],
                ctypes.c_int64,
            )
            _bind_optional(
                cdll,
                "kb_said_again_at",
                [ctypes.c_char_p, sz, sz, sz],
                ctypes.c_int64,
            )
            _bind_optional(
                cdll,
                "kb_grep_files",
                [
                    ctypes.c_char_p, sz,
                    ctypes.c_char_p, sz,
                    ctypes.c_char_p, sz,
                    ctypes.c_char_p, sz,
                    ctypes.c_int32, sz, sz, sz,
                    voidpp, sizep, sizep,
                ],
                ctypes.c_int32,
            )
            _bind_optional(
                cdll,
                "kb_csv_profile",
                [ctypes.c_char_p, sz, ctypes.c_uint8, voidpp, sizep, sizep],
                ctypes.c_int32,
            )
            _bind_optional(
                cdll,
                "kb_csv_query",
                [ctypes.c_char_p, sz, ctypes.c_uint8, ctypes.c_char_p, sz, voidpp, sizep, sizep],
                ctypes.c_int32,
            )
            _bind_optional(
                cdll,
                "kb_batch_cosine_f32",
                [f32p, f32p, sz, sz, f64p],
                ctypes.c_int32,
            )
            _bind_optional(
                cdll,
                "kb_mmr_select_f32",
                [f64p, f32p, u8p, sz, sz, sz, ctypes.c_double, sizep],
                ctypes.c_ssize_t,
            )
            _bind_optional(
                cdll,
                "kb_bm25_scores",
                [u32p, sz, sizep, u32p, sz, ctypes.c_double, ctypes.c_double, f64p],
                ctypes.c_int32,
            )
            return cdll
        except (OSError, AttributeError):
            continue
    return None


def _bind_optional(cdll: ctypes.CDLL, name: str, argtypes: list[Any], restype: Any) -> None:
    fn = getattr(cdll, name, None)
    if fn is not None:
        fn.argtypes = argtypes
        fn.restype = restype


lib = _load()


def _has(name: str) -> bool:
    return lib is not None and getattr(lib, name, None) is not None


def _take_json_buf(ptr: ctypes.c_void_p, length: ctypes.c_size_t, cap: ctypes.c_size_t) -> Any:
    try:
        if not ptr.value or length.value == 0:
            return None
        raw = ctypes.string_at(ptr.value, length.value)
        return json.loads(raw.decode("utf-8"))
    finally:
        if ptr.value and cap.value:
            lib.kb_free_buf(ptr.value, length.value, cap.value)


def _encode_utf8(text: str) -> bytes | None:
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError:
        return None


def shannon_entropy(text: str) -> float | None:
    if not _has("kb_shannon_entropy"):
        return None
    raw = _encode_utf8(text)
    if raw is None:
        return None
    return float(lib.kb_shannon_entropy(raw, len(raw)))


def guard_prefilter(text: str) -> int | None:
    if not _has("kb_guard_prefilter"):
        return None
    raw = _encode_utf8(text)
    if raw is None:
        return None
    return int(lib.kb_guard_prefilter(raw, len(raw)))


def loop_start(text: str, repeats: int = 3) -> tuple[bool, int | None]:
    """Return `(handled, offset_or_None)`. `handled=False` means fall back to Python."""
    if not _has("kb_loop_start") or repeats < 0:
        return False, None
    raw = _encode_utf8(text)
    if raw is None:
        return False, None
    res = int(lib.kb_loop_start(raw, len(raw), repeats))
    if res == -2:
        return False, None
    return True, (None if res < 0 else res)


def said_again_at(text: str, times: int = 3, lag: int = 0) -> tuple[bool, int | None]:
    """Return `(handled, offset_or_None)`. `handled=False` means fall back to Python."""
    if not _has("kb_said_again_at") or times < 0 or lag < 0:
        return False, None
    raw = _encode_utf8(text)
    if raw is None:
        return False, None
    res = int(lib.kb_said_again_at(raw, len(raw), times, lag))
    if res == -2:
        return False, None
    return True, (None if res < 0 else res)


def grep_files(
    root: str,
    search_rel: str,
    pattern: str,
    glob: str | None,
    *,
    case_sensitive: bool,
    context_lines: int,
    max_results: int,
    max_read_bytes: int,
) -> dict[str, Any] | None:
    """Return parsed JSON dict on success, or None to fall back to Python."""
    if (
        not (_has("kb_grep_files") and _has("kb_free_buf"))
        or context_lines < 0
        or max_results <= 0
        or max_read_bytes <= 0
    ):
        return None
    root_b = _encode_utf8(root)
    rel_b = _encode_utf8(search_rel)
    pat_b = _encode_utf8(pattern)
    glob_b = _encode_utf8(glob or "")
    if root_b is None or rel_b is None or pat_b is None or glob_b is None:
        return None
    out_ptr = ctypes.c_void_p()
    out_len = ctypes.c_size_t()
    out_cap = ctypes.c_size_t()
    rc = int(
        lib.kb_grep_files(
            root_b, len(root_b),
            rel_b, len(rel_b),
            pat_b, len(pat_b),
            glob_b, len(glob_b),
            1 if case_sensitive else 0,
            context_lines,
            max_results,
            max_read_bytes,
            ctypes.byref(out_ptr),
            ctypes.byref(out_len),
            ctypes.byref(out_cap),
        )
    )
    if rc != 0:
        if out_ptr.value and out_cap.value:
            lib.kb_free_buf(out_ptr.value, out_len.value, out_cap.value)
        return None
    return _take_json_buf(out_ptr, out_len, out_cap)


def csv_profile(path: str, delimiter: str) -> dict[str, Any] | None:
    """Stream-profile a CSV/TSV/TXT file in Rust, or return None to fall back to Python."""
    if not (_has("kb_csv_profile") and _has("kb_free_buf")) or len(delimiter) != 1 or ord(delimiter) > 127:
        return None
    path_b = _encode_utf8(path)
    if path_b is None:
        return None
    out_ptr = ctypes.c_void_p()
    out_len = ctypes.c_size_t()
    out_cap = ctypes.c_size_t()
    rc = int(
        lib.kb_csv_profile(
            path_b, len(path_b),
            ord(delimiter),
            ctypes.byref(out_ptr),
            ctypes.byref(out_len),
            ctypes.byref(out_cap),
        )
    )
    if rc != 0:
        if out_ptr.value and out_cap.value:
            lib.kb_free_buf(out_ptr.value, out_len.value, out_cap.value)
        return None
    return _take_json_buf(out_ptr, out_len, out_cap)


def csv_query(path: str, delimiter: str, spec: str) -> dict[str, Any] | None:
    """Stream-execute a CSV/TSV filter/sort/aggregate query in Rust, or return None for Python fallback."""
    if not (_has("kb_csv_query") and _has("kb_free_buf")) or len(delimiter) != 1 or ord(delimiter) > 127:
        return None
    path_b = _encode_utf8(path)
    spec_b = _encode_utf8(spec)
    if path_b is None or spec_b is None:
        return None
    out_ptr = ctypes.c_void_p()
    out_len = ctypes.c_size_t()
    out_cap = ctypes.c_size_t()
    rc = int(
        lib.kb_csv_query(
            path_b, len(path_b),
            ord(delimiter),
            spec_b, len(spec_b),
            ctypes.byref(out_ptr),
            ctypes.byref(out_len),
            ctypes.byref(out_cap),
        )
    )
    if rc != 0:
        if out_ptr.value and out_cap.value:
            lib.kb_free_buf(out_ptr.value, out_len.value, out_cap.value)
        return None
    return _take_json_buf(out_ptr, out_len, out_cap)


def batch_cosine_f32(query: array, vectors: list[array | None]) -> list[float] | None:
    """Batch dot product of one unit `array('f')` query against a list of unit `array('f')` vectors."""
    if not _has("kb_batch_cosine_f32") or not vectors:
        return None
    if not isinstance(query, array) or query.typecode != "f":
        return None
    dims = len(query)
    if dims == 0:
        return [0.0] * len(vectors)
    n = len(vectors)
    flat = array("f")
    valid: list[int] = []
    for idx, vec in enumerate(vectors):
        if vec is not None:
            if not isinstance(vec, array) or vec.typecode != "f":
                return None
            if len(vec) == dims:
                flat.extend(vec)
                valid.append(idx)
    if not valid:
        return [0.0] * n
    m = len(valid)
    q_buf = (ctypes.c_float * dims).from_buffer_copy(query)
    mat_buf = (ctypes.c_float * (m * dims)).from_buffer(flat)
    out = (ctypes.c_double * m)()
    rc = int(lib.kb_batch_cosine_f32(q_buf, mat_buf, m, dims, out))
    if rc != 0:
        return None
    result = [0.0] * n
    for pos, idx in enumerate(valid):
        result[idx] = out[pos]
    return result


def mmr_select_f32(
    scores: list[float],
    vectors: list[array | None],
    k: int,
    lambda_param: float,
) -> list[int] | None:
    """Run full greedy MMR selection in Rust over unit `array('f')` vectors; returns selected indices."""
    if not _has("kb_mmr_select_f32"):
        return None
    n = len(scores)
    if len(vectors) != n:
        return None
    if n == 0 or k <= 0:
        return []
    dims = 0
    for v in vectors:
        if v is not None:
            if not isinstance(v, array) or v.typecode != "f":
                return None
            dims = len(v)
            break
    if dims == 0:
        return None
    flat = array("f", [0.0]) * (n * dims)
    mask = bytearray(n)
    for i, vec in enumerate(vectors):
        if vec is not None:
            if not isinstance(vec, array) or vec.typecode != "f" or len(vec) != dims:
                return None
            start = i * dims
            flat[start : start + dims] = vec
            mask[i] = 1
    sc_buf = (ctypes.c_double * n)(*scores)
    mat_buf = (ctypes.c_float * (n * dims)).from_buffer(flat)
    mask_buf = (ctypes.c_uint8 * n).from_buffer(mask)
    take = min(n, k)
    out_idx = (ctypes.c_size_t * take)()
    written = int(lib.kb_mmr_select_f32(sc_buf, mat_buf, mask_buf, n, dims, take, lambda_param, out_idx))
    if written < 0:
        return None
    return [int(out_idx[i]) for i in range(written)]


def bm25_scores(query_tokens: list[str], docs_tokens: list[list[str]], k1: float, b: float) -> list[float] | None:
    """Batch BM25 scoring in Rust via integer token interning."""
    if not _has("kb_bm25_scores"):
        return None
    n = len(docs_tokens)
    if n == 0:
        return []
    q_unique = list(dict.fromkeys(query_tokens))
    if not q_unique:
        return [0.0] * n
    q_map = {tok: idx + 1 for idx, tok in enumerate(q_unique)}
    q_ids = array("I", range(1, len(q_unique) + 1))
    offsets = array("Q" if ctypes.sizeof(ctypes.c_size_t) == 8 else "I", [0])
    doc_ids = array("I")
    for doc in docs_tokens:
        for tok in doc:
            doc_ids.append(q_map.get(tok, 0))
        offsets.append(len(doc_ids))
    q_buf = (ctypes.c_uint32 * len(q_ids)).from_buffer(q_ids)
    off_buf = (ctypes.c_size_t * len(offsets)).from_buffer(offsets)
    tok_buf = (ctypes.c_uint32 * len(doc_ids)).from_buffer(doc_ids) if doc_ids else (ctypes.c_uint32 * 1)()
    out = (ctypes.c_double * n)()
    rc = int(lib.kb_bm25_scores(q_buf, len(q_ids), off_buf, tok_buf, n, k1, b, out))
    if rc != 0:
        return None
    return [float(out[i]) for i in range(n)]
