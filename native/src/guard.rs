//! Fast provably-sound secret prefilter and Shannon entropy for `kiwibro/guard.py`.
//! Zero external dependencies; exact parity with Python's `_SECRET_TOKENS`,
//! `_SECRET_VALUES`, and `entropy()`.

use crate::ffi::ffi_guard;
use std::collections::HashMap;

const SCAN_CHARS: usize = 400_000;

/// Exact Shannon entropy in bits per Unicode scalar value (`char`), matching `guard.entropy()`.
/// Uses an allocation-free `[u64; 128]` fast path for all ASCII buffers of any length.
///
/// # Safety
/// `ptr` must be valid for `len` bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn kb_shannon_entropy(ptr: *const u8, len: usize) -> f64 {
    ffi_guard(0.0, || {
        if len == 0 || ptr.is_null() || len > isize::MAX as usize {
            return 0.0;
        }
        let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
        if bytes.is_ascii() {
            let mut counts = [0u64; 128];
            for &b in bytes {
                counts[b as usize] += 1;
            }
            let total = bytes.len() as f64;
            let mut h = 0.0f64;
            for &c in &counts {
                if c > 0 {
                    let p = c as f64 / total;
                    h -= p * p.log2();
                }
            }
            return h;
        }
        let Ok(text) = std::str::from_utf8(bytes) else {
            return 0.0;
        };
        let mut counts: HashMap<char, u64> = HashMap::new();
        let mut total = 0u64;
        for ch in text.chars() {
            *counts.entry(ch).or_insert(0) += 1;
            total += 1;
        }
        if total == 0 {
            return 0.0;
        }
        let tf = total as f64;
        let mut h = 0.0f64;
        for &c in counts.values() {
            let p = c as f64 / tf;
            h -= p * p.log2();
        }
        h
    })
}

#[inline]
fn is_b64_tok(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

#[inline]
fn starts_ci(hay: &[u8], needle_lower: &[u8]) -> bool {
    if hay.len() < needle_lower.len() {
        return false;
    }
    for i in 0..needle_lower.len() {
        if hay[i].to_ascii_lowercase() != needle_lower[i] {
            return false;
        }
    }
    true
}

/// Cap UTF-8 slice to at most `SCAN_CHARS` Unicode scalar values (matching `text[:SCAN_CHARS]`).
fn cap_scan_bytes(bytes: &[u8]) -> &[u8] {
    if bytes.len() <= SCAN_CHARS {
        return bytes;
    }
    if bytes[..SCAN_CHARS].is_ascii() {
        return &bytes[..SCAN_CHARS];
    }
    match std::str::from_utf8(bytes) {
        Ok(s) => match s.char_indices().nth(SCAN_CHARS) {
            Some((idx, _)) => &bytes[..idx],
            None => bytes,
        },
        Err(_) => bytes,
    }
}

/// Single-pass provably-sound prefilter returning a 19-bit mask for `guard.find_secrets`:
/// - Bits 0..14: `_SECRET_TOKENS[0..15]` in exact tuple order
/// - Bits 15..18: `_SECRET_VALUES[0..4]` in exact tuple order
///
/// A bit is guaranteed to be set whenever the corresponding regex can match anywhere in
/// `text[:SCAN_CHARS]` (zero false negatives, including Python `(?i)` Unicode folding for
/// `\u{017f}` long-s and `\u{212a}` Kelvin-K, and Unicode digits in Telegram tokens).
/// Clean prose/code/logs return `0` in a single fast byte pass (~0.2-0.4 ms for 400 KB).
///
/// # Safety
/// `ptr` must be valid for `len` bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn kb_guard_prefilter(ptr: *const u8, len: usize) -> u32 {
    ffi_guard(0x7_FFFF, || {
        if len == 0 {
            return 0;
        }
        if ptr.is_null() || len > isize::MAX as usize {
            return 0x7_FFFF;
        }
        let raw = unsafe { std::slice::from_raw_parts(ptr, len) };
        let b = cap_scan_bytes(raw);
        let n = b.len();
        let mut mask: u32 = 0;
        let mut saw_scheme = false;
        let mut saw_at_after_scheme = false;
        let mut saw_eyj = false;
        let mut i = 0usize;

        while i < n {
            let c = b[i];
            match c {
                // Non-ASCII: handle Python (?i) Unicode foldings (long-s U+017F -> 's', Kelvin U+212A -> 'k')
                0xC5 => {
                    if i + 1 < n && b[i + 1] == 0xBF {
                        mask |= (1 << 15) | (1 << 16);
                    }
                }
                0xE2 => {
                    if i + 2 < n && b[i + 1] == 0x84 && b[i + 2] == 0xAA {
                        mask |= 1 << 16;
                    }
                }
                b'-' => {
                    if (mask & (1 << 0)) == 0 && b[i..].starts_with(b"-----BEGIN ") {
                        mask |= 1 << 0;
                    }
                }
                b'A' => {
                    if (mask & (1 << 1)) == 0 && i + 20 <= n {
                        let p = &b[i..i + 4];
                        if matches!(
                            p,
                            b"AKIA" | b"ASIA" | b"AGPA" | b"AIDA" | b"AROA" | b"AIPA" | b"ANPA" | b"ANVA"
                        ) {
                            mask |= 1 << 1;
                        }
                    }
                    if (mask & (1 << 5)) == 0 && i + 39 <= n && b[i..].starts_with(b"AIza") {
                        mask |= 1 << 5;
                    }
                    if (mask & (1 << 16)) == 0 {
                        let tail = &b[i..];
                        if starts_ci(tail, b"apikey")
                            || starts_ci(tail, b"api_key")
                            || starts_ci(tail, b"api-key")
                            || starts_ci(tail, b"access_key")
                            || starts_ci(tail, b"access-key")
                            || starts_ci(tail, b"accesskey")
                            || starts_ci(tail, b"auth_key")
                            || starts_ci(tail, b"auth-key")
                            || starts_ci(tail, b"authkey")
                        {
                            mask |= 1 << 16;
                        }
                    }
                }
                b'a' => {
                    if (mask & (1 << 16)) == 0 {
                        let tail = &b[i..];
                        if starts_ci(tail, b"apikey")
                            || starts_ci(tail, b"api_key")
                            || starts_ci(tail, b"api-key")
                            || starts_ci(tail, b"access_key")
                            || starts_ci(tail, b"access-key")
                            || starts_ci(tail, b"accesskey")
                            || starts_ci(tail, b"auth_key")
                            || starts_ci(tail, b"auth-key")
                            || starts_ci(tail, b"authkey")
                        {
                            mask |= 1 << 16;
                        }
                    }
                }
                b'g' => {
                    if (mask & (1 << 2)) == 0 {
                        if i + 40 <= n
                            && b[i + 1] == b'h'
                            && matches!(b[i + 2], b'p' | b'o' | b'u' | b's' | b'r')
                            && b[i + 3] == b'_'
                        {
                            mask |= 1 << 2;
                        } else if i + 33 <= n && b[i..].starts_with(b"github_pat_") {
                            mask |= 1 << 2;
                        }
                    }
                    if (mask & (1 << 3)) == 0 && i + 26 <= n && b[i..].starts_with(b"glpat-") {
                        mask |= 1 << 3;
                    }
                }
                b's' => {
                    if (mask & (1 << 4)) == 0 && i + 23 <= n && b[i..].starts_with(b"sk-") {
                        mask |= 1 << 4;
                    }
                    if (mask & (1 << 8)) == 0
                        && i + 24 <= n
                        && (b[i..].starts_with(b"sk_live_") || b[i..].starts_with(b"sk_test_"))
                    {
                        mask |= 1 << 8;
                    }
                    if (mask & (1 << 15)) == 0 && starts_ci(&b[i..], b"secret") {
                        mask |= 1 << 15;
                    }
                }
                b'S' => {
                    if (mask & (1 << 15)) == 0 && starts_ci(&b[i..], b"secret") {
                        mask |= 1 << 15;
                    }
                }
                b'r' => {
                    if (mask & (1 << 8)) == 0
                        && i + 24 <= n
                        && (b[i..].starts_with(b"rk_live_") || b[i..].starts_with(b"rk_test_"))
                    {
                        mask |= 1 << 8;
                    }
                }
                b'x' => {
                    if (mask & (1 << 6)) == 0
                        && i + 15 <= n
                        && b[i + 1] == b'o'
                        && b[i + 2] == b'x'
                        && matches!(b[i + 3], b'a' | b'b' | b'p' | b'o' | b's' | b'r')
                        && b[i + 4] == b'-'
                    {
                        mask |= 1 << 6;
                    }
                }
                b'h' => {
                    if (mask & (1 << 7)) == 0
                        && i + 53 <= n
                        && b[i..].starts_with(b"https://hooks.slack.com/services/")
                    {
                        mask |= 1 << 7;
                    }
                    if (mask & (1 << 9)) == 0 && i + 33 <= n && b[i..].starts_with(b"hf_") {
                        mask |= 1 << 9;
                    }
                }
                b'n' => {
                    if (mask & (1 << 10)) == 0 && i + 40 <= n && b[i..].starts_with(b"npm_") {
                        mask |= 1 << 10;
                    }
                }
                b'p' => {
                    if (mask & (1 << 11)) == 0
                        && i + 72 <= n
                        && b[i..].starts_with(b"pypi-AgEIcHlwaS5vcmc")
                    {
                        mask |= 1 << 11;
                    }
                    if (mask & (1 << 15)) == 0 {
                        let tail = &b[i..];
                        if starts_ci(tail, b"pwd")
                            || starts_ci(tail, b"passwd")
                            || starts_ci(tail, b"password")
                            || starts_ci(tail, b"passphrase")
                        {
                            mask |= 1 << 15;
                        }
                    }
                    if (mask & (1 << 16)) == 0 {
                        let tail = &b[i..];
                        if starts_ci(tail, b"private_key")
                            || starts_ci(tail, b"private-key")
                            || starts_ci(tail, b"privatekey")
                        {
                            mask |= 1 << 16;
                        }
                    }
                }
                b'P' => {
                    if (mask & (1 << 15)) == 0 {
                        let tail = &b[i..];
                        if starts_ci(tail, b"pwd")
                            || starts_ci(tail, b"passwd")
                            || starts_ci(tail, b"password")
                            || starts_ci(tail, b"passphrase")
                        {
                            mask |= 1 << 15;
                        }
                    }
                    if (mask & (1 << 16)) == 0 {
                        let tail = &b[i..];
                        if starts_ci(tail, b"private_key")
                            || starts_ci(tail, b"private-key")
                            || starts_ci(tail, b"privatekey")
                        {
                            mask |= 1 << 16;
                        }
                    }
                }
                b't' | b'T' => {
                    if (mask & (1 << 16)) == 0 && starts_ci(&b[i..], b"token") {
                        mask |= 1 << 16;
                    }
                }
                b'c' | b'C' => {
                    if (mask & (1 << 16)) == 0 {
                        let tail = &b[i..];
                        if starts_ci(tail, b"client_secret")
                            || starts_ci(tail, b"client-secret")
                            || starts_ci(tail, b"clientsecret")
                        {
                            mask |= 1 << 16;
                        }
                    }
                }
                b'b' | b'B' => {
                    if (mask & (1 << 17)) == 0 && starts_ci(&b[i..], b"bearer") {
                        mask |= 1 << 17;
                    }
                }
                b'e' => {
                    if (mask & (1 << 14)) == 0 && i + 3 <= n && b[i + 1] == b'y' && b[i + 2] == b'J'
                    {
                        if saw_eyj && i > 0 && b[i - 1] == b'.' {
                            mask |= 1 << 14;
                        } else {
                            saw_eyj = true;
                        }
                    }
                }
                b'.' => {
                    if (mask & (1 << 12)) == 0
                        && i >= 24
                        && i + 35 <= n
                        && b[i + 7] == b'.'
                        && is_b64_tok(b[i - 1])
                        && b[i + 1..i + 7].iter().all(|&x| is_b64_tok(x))
                        && is_b64_tok(b[i + 8])
                    {
                        let ok_start = [24usize, 25, 26]
                            .iter()
                            .any(|&d| i >= d && matches!(b[i - d], b'M' | b'N' | b'O'));
                        if ok_start {
                            mask |= 1 << 12;
                        }
                    }
                }
                b':' => {
                    if (mask & (1 << 13)) == 0
                        && i >= 8
                        && i + 36 <= n
                        && b[i + 1] == b'A'
                        && b[i + 2] == b'A'
                        && (b[i - 1].is_ascii_digit() || b[i - 1] >= 0x80)
                    {
                        mask |= 1 << 13;
                    }
                    if (mask & (1 << 18)) == 0
                        && i + 2 < n
                        && b[i + 1] == b'/'
                        && b[i + 2] == b'/'
                    {
                        saw_scheme = true;
                    }
                }
                b'@' => {
                    if saw_scheme {
                        saw_at_after_scheme = true;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        if saw_scheme && saw_at_after_scheme {
            mask |= 1 << 18;
        }
        mask
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prefilter(s: &str) -> u32 {
        unsafe { kb_guard_prefilter(s.as_ptr(), s.len()) }
    }

    fn entropy(s: &str) -> f64 {
        unsafe { kb_shannon_entropy(s.as_ptr(), s.len()) }
    }

    #[test]
    fn clean_prose_triggers_zero_bits() {
        let prose = "A big example Match: the_model-next processed request id=abc12345 status=200 latency=12ms payload=normal_text_here\n";
        assert_eq!(prefilter(prose), 0);
        let big = prose.repeat(4000);
        assert_eq!(prefilter(&big), 0);
    }

    #[test]
    fn synthetic_fixtures_trigger_exact_bits() {
        let cases: Vec<(usize, String)> = vec![
            (0, format!("{}RSA {}-----\nabc", "-----BEGIN ", "PRIVATE KEY")),
            (1, format!("{}{}", "AKIA", "0123456789ABCDEF")),
            (2, format!("{}{}", "ghp_", "a".repeat(36))),
            (2, format!("{}{}", "github_pat_", "a".repeat(22))),
            (3, format!("{}{}", "glpat-", "a".repeat(20))),
            (4, format!("{}{}", "sk-proj-", "a".repeat(20))),
            (5, format!("{}{}", "AIza", "a".repeat(35))),
            (6, format!("{}{}", "xoxb-", "a".repeat(12))),
            (7, format!("{}{}", "https://hooks.slack.com/services/", "a".repeat(24))),
            (8, format!("{}{}", "sk_live_", "a".repeat(16))),
            (9, format!("{}{}", "hf_", "a".repeat(30))),
            (10, format!("{}{}", "npm_", "a".repeat(36))),
            (11, format!("{}{}", "pypi-AgEIcHlwaS5vcmc", "a".repeat(52))),
            (12, format!("M{}.{}.{}", "a".repeat(23), "b".repeat(6), "c".repeat(27))),
            (13, format!("123456789:AA{}", "a".repeat(33))),
            (14, format!("eyJ{}.eyJ{}.{}", "a".repeat(8), "b".repeat(8), "c".repeat(8))),
            (15, "password = 'val123456'".to_string()),
            (16, "api_key: val1234567890".to_string()),
            (17, format!("Authorization: Bearer {}", "a".repeat(24))),
            (18, "postgres://usr:pw1@db.local:5432/app".to_string()),
        ];
        for (bit, sample) in &cases {
            let m = prefilter(sample);
            assert_ne!(m & (1 << bit), 0, "bit {bit} missed for sample");
        }
    }

    #[test]
    fn scan_chars_cap_ignores_tail_past_400k() {
        let mut s = "x".repeat(SCAN_CHARS + 10);
        s.push_str(&format!("{}{}", "AKIA", "0123456789ABCDEF"));
        assert_eq!(prefilter(&s), 0);
    }

    #[test]
    fn entropy_matches_exact_values() {
        assert_eq!(entropy(""), 0.0);
        assert_eq!(entropy("aaaa"), 0.0);
        assert!((entropy("ab") - 1.0).abs() < 1e-12);
        assert!((entropy("abcd") - 2.0).abs() < 1e-12);
        assert!((entropy("αβ") - 1.0).abs() < 1e-12);
    }
}
