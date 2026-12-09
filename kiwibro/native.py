"""Optional, dependency-free native kernels; Python remains the reference."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path


def _load():
    if os.environ.get("KIWIBRO_NATIVE") == "0":
        return None
    package = Path(__file__).resolve().parent
    candidates = []
    if os.environ.get("KIWIBRO_NATIVE_LIB"):
        candidates.append(Path(os.environ["KIWIBRO_NATIVE_LIB"]))
    candidates.extend((package / "libkiwibro_native.so", package.parent / "native/target/release/libkiwibro_native.so"))
    for path in candidates:
        try:
            lib = ctypes.CDLL(str(path))
            f64p = ctypes.POINTER(ctypes.c_double)
            lib.kb_forward.argtypes = [f64p, ctypes.c_size_t, f64p, f64p, ctypes.c_size_t, f64p, f64p, ctypes.c_size_t, f64p]
            lib.kb_forward.restype = None
            lib.kb_embedding_sum.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t, ctypes.POINTER(ctypes.c_int8), ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint16), ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int64)]
            lib.kb_embedding_sum.restype = ctypes.c_int32
            lib.kb_feature_sums.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t, ctypes.POINTER(ctypes.c_int8), ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int64)]
            lib.kb_feature_sums.restype = None
            return lib
        except (OSError, AttributeError):
            continue
    return None


lib = _load()
