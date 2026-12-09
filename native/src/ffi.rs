//! Shared FFI buffer and JSON utilities for kiwibro_native.
//! Zero external dependencies so `cargo build --release --offline` always works.

use std::fmt::Write;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// Write a Rust-owned Vec<u8> into C out-parameters. Caller must free with `kb_free_buf`.
///
/// # Safety
/// `out_ptr`, `out_len`, and `out_cap` must be valid, non-null writable pointers.
pub unsafe fn write_out_buf(
    mut bytes: Vec<u8>,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) {
    let ptr = bytes.as_mut_ptr();
    let len = bytes.len();
    let cap = bytes.capacity();
    std::mem::forget(bytes);
    *out_ptr = ptr;
    *out_len = len;
    *out_cap = cap;
}

/// Free a buffer previously returned by a `kb_*` function via `(out_ptr, out_len, out_cap)`.
///
/// # Safety
/// Must be called at most once with the exact `(ptr, len, cap)` produced by `write_out_buf`.
#[no_mangle]
pub unsafe extern "C" fn kb_free_buf(ptr: *mut u8, len: usize, cap: usize) {
    if !ptr.is_null() && cap > 0 {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(Vec::from_raw_parts(ptr, len, cap));
        }));
    }
}

/// Run an FFI body safely, returning `err_val` if a panic ever occurs.
#[inline]
pub fn ffi_guard<T, F: FnOnce() -> T>(err_val: T, f: F) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(_) => err_val,
    }
}

/// Append a JSON-escaped string (including surrounding double quotes) to `out`.
pub fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Append a finite f64 or `null` to a JSON output string.
#[inline]
pub fn push_json_f64(out: &mut String, v: f64) {
    if v.is_finite() {
        let _ = write!(out, "{:.17e}", v);
    } else {
        out.push_str("null");
    }
}
