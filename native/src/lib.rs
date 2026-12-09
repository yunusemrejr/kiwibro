use std::slice;

// All buffers are owned by the caller; dimensions come from the loaded model.
#[no_mangle]
pub unsafe extern "C" fn kb_forward(inputs: *const f64, n: usize, w1: *const f64, b1: *const f64, hidden: usize, w2: *const f64, b2: *const f64, classes: usize, output: *mut f64) {
    let x = slice::from_raw_parts(inputs, n);
    let a = slice::from_raw_parts(w1, hidden * n);
    let bias = slice::from_raw_parts(b1, hidden);
    let mut mid = Vec::with_capacity(hidden);
    for j in 0..hidden {
        let mut sum = bias[j];
        for d in 0..n { sum += a[j*n+d] * x[d]; }
        mid.push(if sum > 0.0 { sum } else { 0.0 });
    }
    let weights = slice::from_raw_parts(w2, classes * hidden);
    let biases = slice::from_raw_parts(b2, classes);
    let out = slice::from_raw_parts_mut(output, classes);
    for c in 0..classes {
        let mut sum = biases[c];
        for j in 0..hidden { sum += weights[c*hidden+j] * mid[j]; }
        out[c] = sum;
    }
}

#[no_mangle]
pub unsafe extern "C" fn kb_embedding_sum(ids: *const u32, count: usize, rows: *const i8, rows_len: usize, scales: *const u16, vocab: usize, dims: usize, output: *mut i64) -> i32 {
    // 0 when summed; -1 when a buffer is missing or an id or row lies outside the vocabulary (Python raises).
    if ids.is_null() || rows.is_null() || scales.is_null() || output.is_null() { return -1; }
    let ids = slice::from_raw_parts(ids, count);
    let rows = slice::from_raw_parts(rows, rows_len);
    let scales = slice::from_raw_parts(scales, vocab);
    let out = slice::from_raw_parts_mut(output, dims);
    for &id in ids {
        let id = id as usize;
        let Some(&scale) = scales.get(id) else { return -1 };
        if scale != 0 {
            let Some(row) = rows.get(id * dims..(id + 1) * dims) else { return -1 };
            for (o, &v) in out.iter_mut().zip(row) { *o += v as i64 * scale as i64; }
        }
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn kb_feature_sums(features: *const u32, count: usize, table: *const i8, buckets: usize, dims: usize, output: *mut i64) {
    let features = slice::from_raw_parts(features, count);
    let out = slice::from_raw_parts_mut(output, dims);
    for &feature in features {
        let row = table.add((feature as usize % buckets) * dims);
        for d in 0..dims { out[d] += *row.add(d) as i64; }
    }
}
