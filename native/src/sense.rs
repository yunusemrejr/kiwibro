//! Native Kiwi Sense kernels matching `kiwibro/sense/pyengine.py` bit-for-bit.
//! Zero external dependencies; every FFI boundary is guarded with `ffi_guard`.

use std::slice;

use crate::ffi::ffi_guard;

const FNV_SEED: u32 = 2_166_136_261;
const FNV_PRIME: u32 = 16_777_619;
const MAX_WORDS: usize = 256;
const REPEAT_WORDS: usize = 1024;
const REPEAT_TABLE_SIZE: usize = 2048; // > REPEAT_WORDS - 3, power of two
const LEX_BINS: usize = 1024;

#[inline]
fn fnv(data: &[u8]) -> u32 {
    let mut h = FNV_SEED;
    for &b in data {
        h = (h ^ (b as u32)).wrapping_mul(FNV_PRIME);
    }
    h
}

#[inline]
fn mix(a: u32, b: u32) -> u32 {
    let h = a
        ^ b.wrapping_add(0x9E37_79B9)
            .wrapping_add(a.wrapping_shl(6))
            .wrapping_add(a >> 2);
    let h = h.wrapping_mul(FNV_PRIME);
    h ^ (h >> 15)
}

#[inline]
unsafe fn slice_from_raw<'a, T>(ptr: *const T, len: usize) -> Option<&'a [T]> {
    if len == 0 {
        Some(&[])
    } else if ptr.is_null() {
        None
    } else {
        Some(slice::from_raw_parts(ptr, len))
    }
}

#[inline]
unsafe fn slice_from_raw_mut<'a, T>(ptr: *mut T, len: usize) -> Option<&'a mut [T]> {
    if len == 0 {
        Some(&mut [])
    } else if ptr.is_null() {
        None
    } else {
        Some(slice::from_raw_parts_mut(ptr, len))
    }
}

/// Extract up to `MAX_WORDS` FNV-1a word hashes splitting strictly on ASCII space `b' '`.
#[inline]
fn collect_word_hashes(text: &[u8], out: &mut [u32; MAX_WORDS]) -> usize {
    let mut n = 0;
    for word in text.split(|&b| b == b' ').filter(|w| !w.is_empty()) {
        if n >= MAX_WORDS {
            break;
        }
        out[n] = fnv(word);
        n += 1;
    }
    n
}

/// Emit the exact word feature sequence produced by `word_features` / `PyEngine.feature_buckets`.
#[inline]
fn emit_word_features(hashes: &[u32], mut f: impl FnMut(u32)) {
    let n = hashes.len();
    for k in 0..n {
        f(mix(1, hashes[k]));
        if k + 1 < n {
            let bi = mix(hashes[k], hashes[k + 1]);
            f(mix(2, bi));
            if k + 2 < n {
                f(mix(3, mix(bi, hashes[k + 2])));
            }
        }
    }
    if n > 0 {
        f(mix(4, hashes[0]));
        f(mix(6, hashes[n - 1]));
    }
    if n > 1 {
        f(mix(5, mix(hashes[0], hashes[1])));
        f(mix(7, mix(hashes[n - 2], hashes[n - 1])));
    }
}

/// Two-layer ReLU MLP forward pass matching `Head.forward` in `pyengine.py`.
fn mlp_forward(
    x: &[f64],
    w1: &[f64],
    b1: &[f64],
    hidden: usize,
    w2: &[f64],
    b2: &[f64],
    classes: usize,
    out: &mut [f64],
) {
    let n = x.len();
    let mut mid = Vec::with_capacity(hidden);
    for j in 0..hidden {
        let mut sum = b1[j];
        let row = &w1[j * n..(j + 1) * n];
        for d in 0..n {
            sum += row[d] * x[d];
        }
        mid.push(if sum > 0.0 { sum } else { 0.0 });
    }
    for c in 0..classes {
        let mut sum = b2[c];
        let row = &w2[c * hidden..(c + 1) * hidden];
        for j in 0..hidden {
            sum += row[j] * mid[j];
        }
        out[c] = sum;
    }
}

/// Two-layer ReLU MLP forward pass. Caller owns all buffers.
///
/// # Safety
/// All non-empty buffers must be valid for the specified dimensions.
#[no_mangle]
pub unsafe extern "C" fn kb_forward(
    inputs: *const f64,
    n: usize,
    w1: *const f64,
    b1: *const f64,
    hidden: usize,
    w2: *const f64,
    b2: *const f64,
    classes: usize,
    output: *mut f64,
) {
    ffi_guard((), || {
        if classes == 0 {
            return;
        }
        let Some(w1_len) = hidden.checked_mul(n) else {
            return;
        };
        let Some(w2_len) = classes.checked_mul(hidden) else {
            return;
        };
        let Some(x) = slice_from_raw(inputs, n) else {
            return;
        };
        let Some(a) = slice_from_raw(w1, w1_len) else {
            return;
        };
        let Some(bias1) = slice_from_raw(b1, hidden) else {
            return;
        };
        let Some(weights2) = slice_from_raw(w2, w2_len) else {
            return;
        };
        let Some(bias2) = slice_from_raw(b2, classes) else {
            return;
        };
        let Some(out) = slice_from_raw_mut(output, classes) else {
            return;
        };
        mlp_forward(x, a, bias1, hidden, weights2, bias2, classes, out);
    });
}

/// Accumulate quantized embedding rows scaled by per-token u16 scales into `output`.
/// Returns 0 on success, -1 if any buffer is null or an id/row lies outside bounds.
///
/// # Safety
/// Non-null buffers must be valid for the specified lengths.
#[no_mangle]
pub unsafe extern "C" fn kb_embedding_sum(
    ids: *const u32,
    count: usize,
    rows: *const i8,
    rows_len: usize,
    scales: *const u16,
    vocab: usize,
    dims: usize,
    output: *mut i64,
) -> i32 {
    ffi_guard(-1, || {
        if ids.is_null() || rows.is_null() || scales.is_null() || output.is_null() {
            return -1;
        }
        let ids = slice::from_raw_parts(ids, count);
        let rows = slice::from_raw_parts(rows, rows_len);
        let scales = slice::from_raw_parts(scales, vocab);
        let out = slice::from_raw_parts_mut(output, dims);
        for &id in ids {
            let id = id as usize;
            let Some(&scale) = scales.get(id) else {
                return -1;
            };
            if scale != 0 {
                let Some(start) = id.checked_mul(dims) else {
                    return -1;
                };
                let Some(end) = start.checked_add(dims) else {
                    return -1;
                };
                let Some(row) = rows.get(start..end) else {
                    return -1;
                };
                let scale = scale as i64;
                for (o, &v) in out.iter_mut().zip(row) {
                    *o += v as i64 * scale;
                }
            }
        }
        0
    })
}

/// Accumulate hashed feature table rows into `output`.
///
/// # Safety
/// Non-null buffers must be valid for `count`, `buckets * dims`, and `dims`.
#[no_mangle]
pub unsafe extern "C" fn kb_feature_sums(
    features: *const u32,
    count: usize,
    table: *const i8,
    buckets: usize,
    dims: usize,
    output: *mut i64,
) {
    ffi_guard((), || {
        if count == 0 || dims == 0 || buckets == 0 {
            return;
        }
        let Some(table_len) = buckets.checked_mul(dims) else {
            return;
        };
        let Some(features) = slice_from_raw(features, count) else {
            return;
        };
        let Some(table) = slice_from_raw(table, table_len) else {
            return;
        };
        let Some(out) = slice_from_raw_mut(output, dims) else {
            return;
        };
        for &feature in features {
            let start = (feature as usize % buckets) * dims;
            let row = &table[start..start + dims];
            for (o, &v) in out.iter_mut().zip(row) {
                *o += v as i64;
            }
        }
    });
}

/// Exact port of `PyEngine.repeat`: fraction of repeated 4-gram word hashes in the last 1024 words.
///
/// # Safety
/// `text` must be valid for `len` bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn kb_sense_repeat(text: *const u8, len: usize) -> f64 {
    ffi_guard(0.0, || {
        let Some(bytes) = slice_from_raw(text, len) else {
            return 0.0;
        };
        if bytes.is_empty() {
            return 0.0;
        }
        // Take only the last REPEAT_WORDS non-empty space-delimited words.
        let mut hashes = [0u32; REPEAT_WORDS];
        let mut n = 0usize;
        for word in bytes.rsplit(|&b| b == b' ').filter(|w| !w.is_empty()) {
            hashes[n] = fnv(word);
            n += 1;
            if n == REPEAT_WORDS {
                break;
            }
        }
        if n < 12 {
            return 0.0;
        }
        hashes[..n].reverse();

        let runs = n - 3;
        let mut seen = [0u32; REPEAT_TABLE_SIZE];
        let mask = REPEAT_TABLE_SIZE - 1;
        let mut repeated = 0usize;
        for k in 0..runs {
            // `| 1` matches `pyengine.py:457` and `core.c` (0 is the empty hash-table sentinel).
            let h = mix(
                mix(mix(hashes[k], hashes[k + 1]), hashes[k + 2]),
                hashes[k + 3],
            ) | 1;
            let mut slot = (h as usize) & mask;
            loop {
                let cur = seen[slot];
                if cur == h {
                    repeated += 1;
                    break;
                }
                if cur == 0 {
                    seen[slot] = h;
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
        repeated as f64 / runs as f64
    })
}

/// Exact port of `PyEngine.lexsim` + `_trigrams`: 1024-bin FNV byte 3-grams + cosine similarity.
///
/// # Safety
/// `a` must be valid for `a_len` bytes when `a_len > 0`; `b` for `b_len` bytes when `b_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn kb_sense_lexsim(
    a: *const u8,
    a_len: usize,
    b: *const u8,
    b_len: usize,
) -> f64 {
    ffi_guard(0.0, || {
        let Some(sa) = slice_from_raw(a, a_len) else {
            return 0.0;
        };
        let Some(sb) = slice_from_raw(b, b_len) else {
            return 0.0;
        };
        if sa.len() < 3 || sb.len() < 3 {
            return 0.0;
        }
        let mut bins_a = [0u64; LEX_BINS];
        for w in sa.windows(3) {
            let mut h = FNV_SEED;
            h = (h ^ (w[0] as u32)).wrapping_mul(FNV_PRIME);
            h = (h ^ (w[1] as u32)).wrapping_mul(FNV_PRIME);
            h = (h ^ (w[2] as u32)).wrapping_mul(FNV_PRIME);
            bins_a[(h as usize) & (LEX_BINS - 1)] += 1;
        }
        let mut bins_b = [0u64; LEX_BINS];
        for w in sb.windows(3) {
            let mut h = FNV_SEED;
            h = (h ^ (w[0] as u32)).wrapping_mul(FNV_PRIME);
            h = (h ^ (w[1] as u32)).wrapping_mul(FNV_PRIME);
            h = (h ^ (w[2] as u32)).wrapping_mul(FNV_PRIME);
            bins_b[(h as usize) & (LEX_BINS - 1)] += 1;
        }
        let mut dot = 0u128;
        let mut na = 0u128;
        let mut nb = 0u128;
        for i in 0..LEX_BINS {
            let x = bins_a[i] as u128;
            let y = bins_b[i] as u128;
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        if na == 0 || nb == 0 {
            return 0.0;
        }
        (dot as f64) / ((na as f64).sqrt() * (nb as f64).sqrt())
    })
}

/// Exact port of `PyEngine.feature_buckets`: hashed word n-gram bucket indices.
/// Returns total feature count (writing at most `out_cap` elements so caller can resize if
/// return > `out_cap`), or -1 on invalid arguments.
///
/// # Safety
/// `text` must be valid for `len` bytes when `len > 0`; `out_buckets` for `out_cap` `u32`s when `out_cap > 0`.
#[no_mangle]
pub unsafe extern "C" fn kb_sense_feature_buckets(
    text: *const u8,
    len: usize,
    buckets: usize,
    out_buckets: *mut u32,
    out_cap: usize,
) -> isize {
    ffi_guard(-1, || {
        if buckets == 0 {
            return -1;
        }
        let Some(bytes) = slice_from_raw(text, len) else {
            return -1;
        };
        let Some(out) = slice_from_raw_mut(out_buckets, out_cap) else {
            return -1;
        };
        let mut hashes = [0u32; MAX_WORDS];
        let n = collect_word_hashes(bytes, &mut hashes);
        let mut count = 0usize;
        emit_word_features(&hashes[..n], |h| {
            let bucket = (h as usize % buckets) as u32;
            if count < out.len() {
                out[count] = bucket;
            }
            count += 1;
        });
        count as isize
    })
}

/// Fused text -> word feature hashing -> bucket mean -> 2-layer ReLU MLP forward pass.
/// Matches `head.forward(head.mean(word_features(hashes)))` in `pyengine.py` bit-for-bit,
/// including the zero-feature case (all-zero mean vector fed through `b1`/`w2`/`b2`).
/// Returns 0 on success, -1 on invalid arguments.
///
/// # Safety
/// All non-empty buffers must be valid for their specified dimensions.
#[no_mangle]
pub unsafe extern "C" fn kb_sense_text_mean_forward(
    text: *const u8,
    len: usize,
    table: *const i8,
    buckets: usize,
    dims: usize,
    scale: f64,
    w1: *const f64,
    b1: *const f64,
    hidden: usize,
    w2: *const f64,
    b2: *const f64,
    classes: usize,
    output: *mut f64,
) -> i32 {
    ffi_guard(-1, || {
        if buckets == 0 {
            return -1;
        }
        let Some(table_len) = buckets.checked_mul(dims) else {
            return -1;
        };
        let Some(w1_len) = hidden.checked_mul(dims) else {
            return -1;
        };
        let Some(w2_len) = classes.checked_mul(hidden) else {
            return -1;
        };
        let Some(bytes) = slice_from_raw(text, len) else {
            return -1;
        };
        let Some(table) = slice_from_raw(table, table_len) else {
            return -1;
        };
        let Some(w1) = slice_from_raw(w1, w1_len) else {
            return -1;
        };
        let Some(b1) = slice_from_raw(b1, hidden) else {
            return -1;
        };
        let Some(w2) = slice_from_raw(w2, w2_len) else {
            return -1;
        };
        let Some(b2) = slice_from_raw(b2, classes) else {
            return -1;
        };
        let Some(out) = slice_from_raw_mut(output, classes) else {
            return -1;
        };
        if classes == 0 {
            return 0;
        }

        let mut hashes = [0u32; MAX_WORDS];
        let n = collect_word_hashes(bytes, &mut hashes);
        let mut sums = vec![0i64; dims];
        let mut count = 0usize;
        if dims > 0 {
            emit_word_features(&hashes[..n], |h| {
                let start = (h as usize % buckets) * dims;
                let row = &table[start..start + dims];
                for (s, &v) in sums.iter_mut().zip(row) {
                    *s += v as i64;
                }
                count += 1;
            });
        }
        let mut inputs = vec![0.0_f64; dims];
        if count > 0 {
            let denom = count as f64;
            for d in 0..dims {
                inputs[d] = (sums[d] as f64) * scale / denom;
            }
        }
        mlp_forward(&inputs, w1, b1, hidden, w2, b2, classes, out);
        0
    })
}

#[cfg(test)]
mod tests {
    use super::{fnv, mix};

    #[test]
    fn test_fnv_and_mix_exact() {
        assert_eq!(fnv(b""), 0x811c_9dc5);
        assert_eq!(fnv(b"a"), 0xe40c_292c);
        assert_eq!(fnv(b"hello"), 0x4f9f_2cab);
        assert_eq!(fnv("İstanbul".as_bytes()), 0x93b7_9d90);
        assert_eq!(fnv(b"Paris"), 0x246f_9d40);

        assert_eq!(mix(1, fnv(b"hello")), 0x0de8_4e6f);
        assert_eq!(mix(0xffff_ffff, 0x1234_5678), 0x9546_8d12);
        assert_eq!(mix(0, 0), 0xca55_0a92);
    }
}
