"""Native sense kernels (kiwibro/native.py) against the Python reference (pyengine.py).

The claim under test: while the Rust library is loaded, PyEngine.embed and the head
kernels (head_text, head_pair, head_tokens, through Head.forward) give exactly the same
numbers as the plain-Python reference on the real shipped sense data, for empty text,
Turkish, emoji, CJK and large inputs. Each parity test runs the same engine twice —
once with the library switched in, once switched out — and the loader's fallback paths
(off by env, file missing, unusable file, explicit path) are covered without assuming
whether a library happens to be built on this machine.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

# Never write into the user's own Kiwibro data, whatever else conftest picked.
os.environ["KIWIBRO_DATA_DIR"] = "/tmp/kb-native-data"
Path("/tmp/kb-native-data").mkdir(parents=True, exist_ok=True)

from kiwibro import native, sense  # noqa: E402
from kiwibro.sense import normalize  # noqa: E402
from kiwibro.sense.pyengine import KIND_PAIR, KIND_TEXT, KIND_TOKENS, PyEngine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLOB_PATH = ROOT / "static" / "sense" / "sense.bin"
INSTALLED_SO = ROOT / "kiwibro" / "libkiwibro_native.so"
CARGO_SO = ROOT / "native" / "target" / "release" / "libkiwibro_native.so"
ANY_SO = INSTALLED_SO if INSTALLED_SO.exists() else CARGO_SO

TEXTS = [
    "",                                          # empty
    "   ",                                       # whitespace only
    "?",                                         # punctuation only
    "Paris is the capital of France.",           # plain English, known words
    "Türkiye'nin başkenti Ankara'dır, İstanbul değil.",   # Turkish dotted and dotless i
    "İıIiŞşĞğÜüÖç Ğazi̇p Paşa sokak 12/A",       # Turkish casing, combining mark
    "🙂",                                        # single emoji
    "a 🙂🍺 b",                                  # emoji between words
    "👨‍👩‍👧 aile",                               # ZWJ family sequence
    "🇹🇷 bayrak",                                # regional-indicator flag pair
    "日本",                                      # CJK, no spaces
    "今天天气怎么样？",                            # CJK with full-width punctuation
    "日本語のテキストと emoji 🙂 mixed in",        # CJK + emoji + Latin
    "naïve café déjà-vu — “quoted”… end",        # accents, curly quotes, dashes
    "def reverse(items):\n    return items[::-1]  # O(n)",   # code, newlines
    "word " * 300,                               # past MAX_WORDS (256)
    "x" * 150,                                   # one long unknown word
]
PAIRS = [
    ("Paris is the capital of France.", "What is the capital of France?"),
    ("Türkiye'nin başkenti Ankara'dır.", "Başkent neresi?"),
    ("日本語のテキスト", "日本"),
    ("", "hello"),
    ("🙂🍺", "🙂"),
    ("word " * 300, "word " * 5),
]
# Both the words as typed and the form the core expects, which is what callers pass.
SAMPLES = sorted({t for t in TEXTS + [normalize(t) for t in TEXTS]}, key=lambda s: (len(s), s))


@pytest.fixture(autouse=True)
def _data_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    """Everything in this file keeps its data dir out of the user's own Kiwibro folder."""
    monkeypatch.setenv("KIWIBRO_DATA_DIR", "/tmp/kb-native-data")


def _fresh_load(monkeypatch: pytest.MonkeyPatch):
    """Load the library the way a normal start would, ignoring the ambient switches."""
    monkeypatch.delenv("KIWIBRO_NATIVE", raising=False)
    monkeypatch.delenv("KIWIBRO_NATIVE_LIB", raising=False)
    return native._load()


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch):
    """An engine built with the native library loaded, plus the library handle.

    Tests flip native.lib themselves, so every comparison really is
    native-kernel result against Python-reference result on the same data."""
    lib = _fresh_load(monkeypatch)
    if lib is None:
        pytest.skip("libkiwibro_native is not built on this machine")
    monkeypatch.setattr(native, "lib", lib)
    return PyEngine(BLOB_PATH.read_bytes()), lib


def _both(monkeypatch: pytest.MonkeyPatch, engine: PyEngine, lib, call):
    """Run call(engine) once with the native library in, once with it out."""
    monkeypatch.setattr(native, "lib", lib)
    accelerated = call(engine)
    monkeypatch.setattr(native, "lib", None)
    reference = call(engine)
    return accelerated, reference


def heads_of(engine: PyEngine, kind: int) -> list[int]:
    return [i for i, head in enumerate(engine.heads) if head.kind == kind]


def _spied(monkeypatch: pytest.MonkeyPatch, lib, name: str) -> list:
    """Wrap one exported function so a test can see that the native path really ran."""
    seen: list = []
    original = getattr(lib, name)

    def spy(*args):
        seen.append(args)
        return original(*args)

    monkeypatch.setattr(lib, name, spy)
    return seen


# ---- embed ----

def test_embed_uses_the_native_kernel(engine, monkeypatch):
    engine, lib = engine
    calls = _spied(monkeypatch, lib, "kb_embedding_sum")
    _, known = engine.embed(b"Paris is the capital of France.")
    assert known > 0, "the sample text must hit the shipped vocabulary"
    assert len(calls) == 1, "the native embedding kernel ran"
    assert calls[0][1] >= known, "one call carrying every recognised piece"


@pytest.mark.parametrize("text", [t.encode("utf-8") for t in SAMPLES], ids=[f"t{i}" for i in range(len(SAMPLES))])
def test_embed_native_equals_python(engine, monkeypatch, text):
    engine, lib = engine
    accelerated, reference = _both(monkeypatch, engine, lib, lambda e: (e.embed(text), e.last_words))
    assert accelerated == reference


def test_embed_empty_and_zero_cases(engine, monkeypatch):
    engine, lib = engine
    for raw in (b"", b"   "):
        (got_vector, got_known, got_words), (want_vector, want_known, want_words) = _both(
            monkeypatch, engine, lib, lambda e: e.embed(raw) + (e.last_words,))
        assert (got_vector, got_known, got_words) == (want_vector, want_known, want_words)
        assert got_vector == [0.0] * engine.dims and got_known == 0 and got_words == 0
    for raw in ("Türkiye'nin başkenti Ankara'dır.".encode("utf-8"), b"Paris is the capital of France."):
        got, want = _both(monkeypatch, engine, lib, lambda e: e.embed(raw))
        assert got == want
    assert abs(sum(x * x for x in got[0]) - 1.0) < 1e-9, "a text with known words embeds to a unit vector"


def test_embed_large_text_equals_python(engine, monkeypatch):
    engine, lib = engine
    big = ("Paris is the capital of France and Ankara is the capital of Türkiye. " * 800).encode("utf-8")
    assert len(big) > 50_000
    got, want = _both(monkeypatch, engine, lib, lambda e: e.embed(big))
    assert got == want
    got, want = _both(monkeypatch, engine, lib, lambda e: e.similarity(big, b"Paris France"))
    assert got == want


def test_embed_above_one_megabyte_skips_native(engine, monkeypatch):
    """The length guard: over 1 MB nothing reaches the kernel, and the answer still matches."""
    engine, lib = engine
    calls = _spied(monkeypatch, lib, "kb_embedding_sum")
    at = (b"the capital " * 90_000)[:1_000_000]    # exactly the 1_000_000-byte limit, known words inside
    over = at + b"x"                               # one byte more
    assert len(at) == 1_000_000 and len(over) == 1_000_001
    accelerated, reference = _both(monkeypatch, engine, lib, lambda e: e.embed(at))
    assert accelerated == reference
    assert len(calls) == 1, "at the limit the native kernel must run"
    got, want = _both(monkeypatch, engine, lib, lambda e: e.embed(over))
    assert got == want
    assert len(calls) == 1, "above the limit the native kernel must not run"


# ---- heads ----

def test_head_text_native_equals_python(engine, monkeypatch):
    engine, lib = engine
    for index in heads_of(engine, KIND_TEXT):
        for text in SAMPLES:
            raw = text.encode("utf-8")
            got, want = _both(monkeypatch, engine, lib, lambda e: e.head_text(index, raw))
            assert got == want, (engine.heads[index].tag, text)


def test_head_pair_native_equals_python(engine, monkeypatch):
    engine, lib = engine
    for index in heads_of(engine, KIND_PAIR):
        for a, b in PAIRS:
            ra, rb = a.encode("utf-8"), b.encode("utf-8")
            got, want = _both(monkeypatch, engine, lib, lambda e: e.head_pair(index, ra, rb))
            assert got == want, (engine.heads[index].tag, a, b)


def test_head_tokens_native_equals_python(engine, monkeypatch):
    engine, lib = engine
    for index in heads_of(engine, KIND_TOKENS):
        for text in SAMPLES:
            raw = text.encode("utf-8")
            got, want = _both(monkeypatch, engine, lib, lambda e: e.head_tokens(index, raw))
            assert got == want, (engine.heads[index].tag, text)


def test_head_kernels_are_really_used(engine, monkeypatch):
    engine, lib = engine
    calls = _spied(monkeypatch, lib, "kb_forward")
    engine.head_text(heads_of(engine, KIND_TEXT)[0], b"Paris is the capital of France.")
    engine.head_pair(heads_of(engine, KIND_PAIR)[0], b"hello there", b"hello there friend")
    engine.head_tokens(heads_of(engine, KIND_TOKENS)[0], "saat kaç".encode("utf-8"))
    assert len(calls) >= 3, "every head kind must go through kb_forward while loaded"


def test_head_kind_mismatch_returns_none(engine, monkeypatch):
    engine, lib = engine
    pair = heads_of(engine, KIND_PAIR)[0]
    text = heads_of(engine, KIND_TEXT)[0]
    tokens = heads_of(engine, KIND_TOKENS)[0]
    assert _both(monkeypatch, engine, lib, lambda e: e.head_text(pair, b"hello")) == (None, None)
    assert _both(monkeypatch, engine, lib, lambda e: e.head_pair(text, b"a", b"b")) == (None, None)
    assert _both(monkeypatch, engine, lib, lambda e: e.head_tokens(text, b"a b")) == (None, None)
    assert _both(monkeypatch, engine, lib, lambda e: e.head_pair(tokens, b"a", b"b")) == (None, None)
    assert _both(monkeypatch, engine, lib, lambda e: e.head_tokens(tokens, b"")) == ([], [])


def test_library_dropping_out_mid_use_falls_back(engine, monkeypatch):
    """An engine built with native weights still answers the same after the library goes."""
    engine, lib = engine
    index = heads_of(engine, KIND_TEXT)[0]
    sample = "İstanbul güzel bir şehir.".encode("utf-8")
    monkeypatch.setattr(native, "lib", lib)
    with_native = engine.head_text(index, sample)
    monkeypatch.setattr(native, "lib", None)
    assert engine.head_text(index, sample) == with_native
    assert engine.embed(sample) == _both(monkeypatch, engine, lib, lambda e: e.embed(sample))[0]


def test_similarity_lexsim_probe_and_repeat_agree(engine, monkeypatch):
    engine, lib = engine
    for a, b in PAIRS:
        ra, rb = a.encode("utf-8"), b.encode("utf-8")
        for call in (lambda e: e.similarity(ra, rb), lambda e: e.lexsim(ra, rb), lambda e: e.probe(rb)):
            assert _both(monkeypatch, engine, lib, call)[0] == _both(monkeypatch, engine, lib, call)[1]
    loop = b"one two three four one two three four one"
    assert _both(monkeypatch, engine, lib, lambda e: e.repeat(loop))[0] == \
        _both(monkeypatch, engine, lib, lambda e: e.repeat(loop))[1]


@pytest.mark.parametrize("text", ["", "İstanbul ı 🙂 漢字", "ordinary words and punctuation.", "large input " * 350])
def test_helper_reading_matches_python(monkeypatch, text):
    """The whole helper path (Hmsg read + Htag spans, Hrel pair) native against Python."""
    lib = _fresh_load(monkeypatch)
    if lib is None:
        pytest.skip("libkiwibro_native is not built on this machine")
    monkeypatch.setattr(native, "lib", lib)
    reader = sense.Sense(engine="python")
    raw = normalize(text).encode("utf-8")
    accelerated = (reader.helpers.read(text), reader._engine.embed(raw),
                   reader.head_pair("Hrel", text, "İstanbul 🙂 test"))
    monkeypatch.setattr(native, "lib", None)
    reference = (reader.helpers.read(text), reader._engine.embed(raw),
                 reader.head_pair("Hrel", text, "İstanbul 🙂 test"))
    assert accelerated == reference
    if text:
        assert accelerated[0] is not None, "a non-empty message must be read by the helpers"


# ---- loader fallback ----

def test_loader_disabled_by_env(monkeypatch):
    monkeypatch.setenv("KIWIBRO_NATIVE", "0")
    assert native._load() is None


def test_loader_missing_files(monkeypatch, tmp_path):
    """An uninstalled library is a clean None, even on a machine that has one built."""
    monkeypatch.delenv("KIWIBRO_NATIVE", raising=False)
    monkeypatch.delenv("KIWIBRO_NATIVE_LIB", raising=False)
    monkeypatch.setattr(native, "__file__", str(tmp_path / "nowhere" / "kiwibro" / "native.py"))
    assert native._load() is None


def test_loader_open_failure_falls_back(monkeypatch):
    """A candidate that cannot be dlopened is skipped instead of raising."""

    def missing(_path):
        raise OSError("unavailable")

    monkeypatch.delenv("KIWIBRO_NATIVE", raising=False)
    monkeypatch.delenv("KIWIBRO_NATIVE_LIB", raising=False)
    monkeypatch.setattr(native.ctypes, "CDLL", missing)
    assert native._load() is None


def test_loader_bogus_env_path_does_not_break_loading(monkeypatch):
    """A bad KIWIBRO_NATIVE_LIB is skipped, never an error; the built-in paths are still tried."""
    monkeypatch.delenv("KIWIBRO_NATIVE", raising=False)
    monkeypatch.setenv("KIWIBRO_NATIVE_LIB", "/nonexistent/dir/libkiwibro_native.so")
    lib = native._load()
    if ANY_SO.exists():
        assert lib is not None, "the default candidate paths must still be reached"
    else:
        assert lib is None
    monkeypatch.setenv("KIWIBRO_NATIVE_LIB", str(CARGO_SO.parent / "Cargo.toml"))  # a real file, not a library
    lib = native._load()  # whatever loads must at least speak the expected interface
    assert lib is None or (hasattr(lib, "kb_forward") and hasattr(lib, "kb_embedding_sum"))


def test_loader_explicit_env_path(monkeypatch, tmp_path):
    if not ANY_SO.exists():
        pytest.skip("libkiwibro_native is not built on this machine")
    copy = tmp_path / "libkiwibro_native_copy.so"
    copy.write_bytes(ANY_SO.read_bytes())
    monkeypatch.delenv("KIWIBRO_NATIVE", raising=False)
    monkeypatch.setenv("KIWIBRO_NATIVE_LIB", str(copy))
    lib = native._load()
    assert lib is not None
    assert hasattr(lib, "kb_forward") and hasattr(lib, "kb_embedding_sum")


def test_engine_from_an_explicit_library_matches_reference(monkeypatch, tmp_path):
    """Pointing KIWIBRO_NATIVE_LIB at a copy gives the same numbers as a native-off engine."""
    if not ANY_SO.exists():
        pytest.skip("libkiwibro_native is not built on this machine")
    blob = BLOB_PATH.read_bytes()
    monkeypatch.setenv("KIWIBRO_NATIVE", "0")
    monkeypatch.setattr(native, "lib", native._load())
    reference = PyEngine(blob)
    copy = tmp_path / "libkiwibro_native.so"
    copy.write_bytes(ANY_SO.read_bytes())
    monkeypatch.delenv("KIWIBRO_NATIVE")
    monkeypatch.setenv("KIWIBRO_NATIVE_LIB", str(copy))
    monkeypatch.setattr(native, "lib", native._load())
    engine = PyEngine(blob)
    for text in (b"", b"Paris is the capital of France.", "İstanbul 🙂 日本".encode("utf-8")):
        assert engine.embed(text) == reference.embed(text)
    index = heads_of(engine, KIND_TEXT)[0]
    assert engine.head_text(index, b"word word word") == reference.head_text(index, b"word word word")


def test_engine_built_without_native_is_complete(monkeypatch):
    """With the switch off, no native buffers are built and the results stand on their own."""
    monkeypatch.setenv("KIWIBRO_NATIVE", "0")
    monkeypatch.setattr(native, "lib", native._load())
    assert native.lib is None
    engine = PyEngine(BLOB_PATH.read_bytes())
    assert not hasattr(engine, "_native_rows")
    assert not hasattr(engine.heads[0], "_native_weights")
    vector, known = engine.embed(b"Paris is the capital of France.")
    assert known > 0
    index = heads_of(engine, KIND_TEXT)[0]
    plain = engine.head_text(index, b"Paris is the capital of France.")
    lib = _fresh_load(monkeypatch)
    if lib is None:
        pytest.skip("libkiwibro_native is not built on this machine")
    monkeypatch.setattr(native, "lib", lib)
    loaded = PyEngine(BLOB_PATH.read_bytes())
    assert hasattr(loaded, "_native_rows")
    assert loaded.embed(b"Paris is the capital of France.") == (vector, known)
    assert loaded.head_text(index, b"Paris is the capital of France.") == plain


def test_embedding_kernel_refuses_ids_outside_the_vocabulary(engine):
    """A token id past the table makes the kernel report it instead of reading outside the buffer."""
    import ctypes

    engine, lib = engine
    vocab = len(engine._native_scales)
    ids = (ctypes.c_uint32 * 2)(0, vocab)
    sums = (ctypes.c_int64 * engine.dims)()
    status = lib.kb_embedding_sum(ids, 2, engine._native_rows, len(engine._native_rows),
                                  engine._native_scales, vocab, engine.dims, sums)
    assert status == -1
    ok = lib.kb_embedding_sum(ids, 1, engine._native_rows, len(engine._native_rows),
                              engine._native_scales, vocab, engine.dims, sums)
    assert ok == 0
