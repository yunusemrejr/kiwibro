//! Native retrieval & vector kernels matching `kiwibro/recall.py` exactly.
//! Zero external dependencies; every FFI boundary is guarded with `ffi_guard`.

use std::collections::HashMap;
use std::slice;

use crate::ffi::ffi_guard;

#[inline]
fn dot_f32_as_f64(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += (x as f64) * (y as f64);
    }
    sum
}

/// Compute dot product in `f64` precision between `query` and each of `n_docs` contiguous
/// `f32` vectors of length `dims` in `matrix`, writing results to `out`.
/// Returns 0 on success, -1 on null or invalid arguments.
///
/// # Safety
/// `query` must be valid for `dims` floats, `matrix` for `n_docs * dims` floats,
/// and `out` for `n_docs` `f64`s when their respective counts are non-zero.
#[no_mangle]
pub unsafe extern "C" fn kb_batch_cosine_f32(
    query: *const f32,
    matrix: *const f32,
    n_docs: usize,
    dims: usize,
    out: *mut f64,
) -> i32 {
    ffi_guard(-1, || {
        let Some(total_elems) = n_docs.checked_mul(dims) else {
            return -1;
        };
        if n_docs == 0 {
            return if dims > 0 && query.is_null() { -1 } else { 0 };
        }
        if out.is_null() {
            return -1;
        }
        let out_slice = slice::from_raw_parts_mut(out, n_docs);
        if dims == 0 {
            out_slice.fill(0.0);
            return 0;
        }
        if query.is_null() || matrix.is_null() {
            return -1;
        }
        let q = slice::from_raw_parts(query, dims);
        let mat = slice::from_raw_parts(matrix, total_elems);
        for (i, slot) in out_slice.iter_mut().enumerate() {
            let row = &mat[i * dims..(i + 1) * dims];
            *slot = dot_f32_as_f64(q, row);
        }
        0
    })
}

/// Exact greedy Maximal Marginal Relevance selection matching `recall.mmr_select`.
///
/// - `valid_mask[i] == 0` means item `i` has a missing (`None`) vector (cosine = 0.0 with all items).
/// - Ties break strictly by first maximum index in remaining order.
/// - Validates `0.0 <= lambda_param <= 1.0` (rejects NaN/out-of-range with -1).
/// - Returns number of indices written (`min(n, k)`), or -1 on invalid arguments.
///
/// # Safety
/// Buffers must be valid for `n`, `n * dims`, `n`, and `min(n, k)` elements respectively.
#[no_mangle]
pub unsafe extern "C" fn kb_mmr_select_f32(
    scores: *const f64,
    matrix: *const f32,
    valid_mask: *const u8,
    n: usize,
    dims: usize,
    k: usize,
    lambda_param: f64,
    out_indices: *mut usize,
) -> isize {
    ffi_guard(-1, || {
        if !(0.0 <= lambda_param && lambda_param <= 1.0) {
            return -1;
        }
        let target = n.min(k);
        if target > isize::MAX as usize {
            return -1;
        }
        let Some(total_elems) = n.checked_mul(dims) else {
            return -1;
        };
        if target == 0 {
            return 0;
        }
        if scores.is_null() || valid_mask.is_null() || out_indices.is_null() {
            return -1;
        }
        if dims > 0 && matrix.is_null() {
            return -1;
        }
        let scores = slice::from_raw_parts(scores, n);
        let mask = slice::from_raw_parts(valid_mask, n);
        let mat = if dims == 0 {
            &[]
        } else {
            slice::from_raw_parts(matrix, total_elems)
        };
        let out = slice::from_raw_parts_mut(out_indices, target);

        let mut picked = vec![false; n];
        let mut max_sim = vec![0.0_f64; n];
        let one_minus_lambda = 1.0 - lambda_param;

        for step in 0..target {
            let mut best_idx: Option<usize> = None;
            let mut best_val = 0.0_f64;
            for i in 0..n {
                if picked[i] {
                    continue;
                }
                let val = lambda_param * scores[i] - one_minus_lambda * max_sim[i];
                match best_idx {
                    None => {
                        best_idx = Some(i);
                        best_val = val;
                    }
                    Some(_) => {
                        if val > best_val {
                            best_idx = Some(i);
                            best_val = val;
                        }
                    }
                }
            }
            let Some(chosen) = best_idx else {
                return -1;
            };
            picked[chosen] = true;
            out[step] = chosen;

            // Update max similarity to chosen for all remaining items (skip on final step).
            if step + 1 < target && dims > 0 && mask[chosen] != 0 {
                let chosen_vec = &mat[chosen * dims..(chosen + 1) * dims];
                for i in 0..n {
                    if picked[i] || mask[i] == 0 {
                        continue;
                    }
                    let sim = dot_f32_as_f64(chosen_vec, &mat[i * dims..(i + 1) * dims]);
                    if sim > max_sim[i] {
                        max_sim[i] = sim;
                    }
                }
            }
        }
        target as isize
    })
}

enum QueryLookup<'a> {
    Linear(&'a [u32]),
    Binary(&'a [u32]),
    Map(HashMap<u32, usize>),
}

impl<'a> QueryLookup<'a> {
    fn new(unique_sorted: &'a [u32]) -> Self {
        let len = unique_sorted.len();
        if len <= 16 {
            Self::Linear(unique_sorted)
        } else if len <= 128 {
            Self::Binary(unique_sorted)
        } else {
            let mut map = HashMap::with_capacity(len);
            for (i, &tok) in unique_sorted.iter().enumerate() {
                map.insert(tok, i);
            }
            Self::Map(map)
        }
    }

    #[inline]
    fn get(&self, tok: u32) -> Option<usize> {
        match self {
            Self::Linear(slice) => slice.iter().position(|&t| t == tok),
            Self::Binary(slice) => slice.binary_search(&tok).ok(),
            Self::Map(map) => map.get(&tok).copied(),
        }
    }
}

/// Exact BM25 scoring matching `recall.bm25_scores`.
///
/// - `doc_offsets` has length `n_docs + 1`, non-decreasing; doc `i` has tokens
///   `doc_token_ids[doc_offsets[i]..doc_offsets[i + 1]]`.
/// - Deduplicates `query_ids`.
/// - `avg = total_len / n_docs` (fallback `1.0` if `total_len == 0`).
/// - `idf = ((n_docs - df + 0.5) / (df + 0.5)).ln_1p()`.
/// - `norm = k1 * (1.0 - b + b * doc_len / avg)`.
/// - Returns 0 on success, -1 on invalid arguments.
///
/// # Safety
/// Buffers must be valid for `q_len`, `n_docs + 1`, `doc_offsets[n_docs]`, and `n_docs`.
#[no_mangle]
pub unsafe extern "C" fn kb_bm25_scores(
    query_ids: *const u32,
    q_len: usize,
    doc_offsets: *const usize,
    doc_token_ids: *const u32,
    n_docs: usize,
    k1: f64,
    b: f64,
    out_scores: *mut f64,
) -> i32 {
    ffi_guard(-1, || {
        if !k1.is_finite() || !b.is_finite() {
            return -1;
        }
        if q_len > 0 && query_ids.is_null() {
            return -1;
        }
        if n_docs == 0 {
            return 0;
        }
        if doc_offsets.is_null() || out_scores.is_null() {
            return -1;
        }
        let Some(offsets_len) = n_docs.checked_add(1) else {
            return -1;
        };
        let offsets = slice::from_raw_parts(doc_offsets, offsets_len);
        for i in 0..n_docs {
            if offsets[i + 1] < offsets[i] {
                return -1;
            }
        }
        let token_buf_len = offsets[n_docs];
        if token_buf_len > 0 && doc_token_ids.is_null() {
            return -1;
        }
        let out = slice::from_raw_parts_mut(out_scores, n_docs);
        if q_len == 0 {
            out.fill(0.0);
            return 0;
        }
        let tokens = if token_buf_len == 0 {
            &[]
        } else {
            slice::from_raw_parts(doc_token_ids, token_buf_len)
        };

        let q_raw = slice::from_raw_parts(query_ids, q_len);
        let mut unique_query = q_raw.to_vec();
        unique_query.sort_unstable();
        unique_query.dedup();
        let q = unique_query.len();
        let lookup = QueryLookup::new(&unique_query);

        let mut df = vec![0usize; q];
        let mut tf_scratch = vec![0usize; q];
        let mut touched = Vec::with_capacity(q.min(32));
        let mut postings: Vec<(usize, usize)> = Vec::new();
        let mut posting_ends = Vec::with_capacity(n_docs);

        for i in 0..n_docs {
            let doc = &tokens[offsets[i]..offsets[i + 1]];
            for &tok in doc {
                if let Some(q_idx) = lookup.get(tok) {
                    if tf_scratch[q_idx] == 0 {
                        touched.push(q_idx);
                        df[q_idx] += 1;
                    }
                    tf_scratch[q_idx] += 1;
                }
            }
            for &q_idx in &touched {
                postings.push((q_idx, tf_scratch[q_idx]));
                tf_scratch[q_idx] = 0;
            }
            touched.clear();
            posting_ends.push(postings.len());
        }

        let total_len = offsets[n_docs] - offsets[0];
        let avg = if total_len == 0 {
            1.0
        } else {
            total_len as f64 / n_docs as f64
        };
        let n_f = n_docs as f64;
        let idf: Vec<f64> = df
            .iter()
            .map(|&count| {
                if count == 0 {
                    0.0
                } else {
                    let c = count as f64;
                    ((n_f - c + 0.5) / (c + 0.5)).ln_1p()
                }
            })
            .collect();

        let k1_plus_1 = k1 + 1.0;
        let mut start = 0usize;
        for i in 0..n_docs {
            let end = posting_ends[i];
            if start == end {
                out[i] = 0.0;
            } else {
                let doc_len = (offsets[i + 1] - offsets[i]) as f64;
                let norm = k1 * (1.0 - b + b * doc_len / avg);
                let mut score = 0.0_f64;
                for &(q_idx, tf) in &postings[start..end] {
                    let tf_f = tf as f64;
                    score += idf[q_idx] * tf_f * k1_plus_1 / (tf_f + norm);
                }
                out[i] = score;
            }
            start = end;
        }
        0
    })
}
