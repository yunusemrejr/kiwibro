//! Streaming RFC-4180 CSV/TSV profiler and query engine for `kiwibro/compute.py`.
//! Zero external dependencies; exact parity with Python's `_ColumnProfile`, `_row_mode`,
//! and `_aggregate_mode` (including exact `i128` scaled decimal arithmetic with graceful
//! fallback status `1` to Python `Fraction` on exponent/overflow/unsupported edge cases).

use crate::ffi::{ffi_guard, push_json_f64, push_json_str, write_out_buf};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufRead, BufReader};

const MAX_DISTINCT: usize = 10_000;
const MEDIAN_EXACT: usize = 200_000;
const MAX_GROUPS: usize = 5_000;
const MEDIAN_GROUP_SAMPLE: usize = 2_000;

struct XorShift64(u64);
impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    fn randrange(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

/// Streaming RFC-4180 CSV reader over a buffered file.
/// Strips leading UTF-8 BOM, supports CRLF/LF/CR, quoted fields, escaped `""`,
/// and invalid UTF-8 replacement matching `open(..., encoding="utf-8-sig", errors="replace", newline="")`.
struct CsvReader {
    reader: BufReader<File>,
    delim: u8,
    first_byte: bool,
    eof: bool,
    field_buf: Vec<u8>,
}

impl CsvReader {
    fn open(path: &str, delim: u8) -> std::io::Result<Self> {
        let f = File::open(path)?;
        Ok(Self {
            reader: BufReader::with_capacity(64 * 1024, f),
            delim,
            first_byte: true,
            eof: false,
            field_buf: Vec::with_capacity(256),
        })
    }

    #[inline]
    fn next_byte(&mut self) -> std::io::Result<Option<u8>> {
        loop {
            let buf = self.reader.fill_buf()?;
            if buf.is_empty() {
                self.eof = true;
                return Ok(None);
            }
            if self.first_byte {
                self.first_byte = false;
                if buf.len() >= 3 && buf[0] == 0xEF && buf[1] == 0xBB && buf[2] == 0xBF {
                    self.reader.consume(3);
                    continue;
                }
            }
            let b = buf[0];
            self.reader.consume(1);
            return Ok(Some(b));
        }
    }

    #[inline]
    fn peek_byte(&mut self) -> std::io::Result<Option<u8>> {
        let buf = self.reader.fill_buf()?;
        if buf.is_empty() {
            Ok(None)
        } else {
            Ok(Some(buf[0]))
        }
    }

    fn finish_field(&mut self, out: &mut Vec<String>) {
        let s = match std::str::from_utf8(&self.field_buf) {
            Ok(valid) => valid.to_owned(),
            Err(_) => String::from_utf8_lossy(&self.field_buf).into_owned(),
        };
        out.push(s);
        self.field_buf.clear();
    }

    /// Reads next CSV record into `row`, returning `Ok(false)` at EOF.
    fn next_row(&mut self, row: &mut Vec<String>) -> std::io::Result<bool> {
        row.clear();
        self.field_buf.clear();
        if self.eof {
            return Ok(false);
        }
        let Some(first) = self.next_byte()? else {
            return Ok(false);
        };
        // Empty line matches Python csv.reader yielding []
        if first == b'\n' {
            return Ok(true);
        }
        if first == b'\r' {
            if self.peek_byte()? == Some(b'\n') {
                let _ = self.next_byte()?;
            }
            return Ok(true);
        }

        let mut cur = Some(first);
        let mut in_quotes = false;
        let mut at_field_start = true;

        while let Some(b) = cur {
            if in_quotes {
                if b == b'"' {
                    if self.peek_byte()? == Some(b'"') {
                        let _ = self.next_byte()?;
                        self.field_buf.push(b'"');
                    } else {
                        in_quotes = false;
                    }
                } else {
                    self.field_buf.push(b);
                }
            } else if at_field_start && b == b'"' {
                in_quotes = true;
                at_field_start = false;
            } else if b == self.delim {
                self.finish_field(row);
                at_field_start = true;
            } else if b == b'\n' {
                self.finish_field(row);
                return Ok(true);
            } else if b == b'\r' {
                if self.peek_byte()? == Some(b'\n') {
                    let _ = self.next_byte()?;
                }
                self.finish_field(row);
                return Ok(true);
            } else {
                self.field_buf.push(b);
                at_field_start = false;
            }
            cur = self.next_byte()?;
        }
        self.finish_field(row);
        Ok(true)
    }
}

/// Exact `_DECIMAL = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")` fullmatch.
#[inline]
fn is_decimal_str(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() {
        return false;
    }
    let mut i = 0;
    if b[i] == b'+' || b[i] == b'-' {
        i += 1;
        if i == b.len() {
            return false;
        }
    }
    let mut digits_before = 0usize;
    while i < b.len() && b[i].is_ascii_digit() {
        digits_before += 1;
        i += 1;
    }
    let mut digits_after = 0usize;
    if i < b.len() && b[i] == b'.' {
        i += 1;
        while i < b.len() && b[i].is_ascii_digit() {
            digits_after += 1;
            i += 1;
        }
    }
    if digits_before == 0 && digits_after == 0 {
        return false;
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        i += 1;
        if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
            i += 1;
        }
        let mut exp_digits = 0usize;
        while i < b.len() && b[i].is_ascii_digit() {
            exp_digits += 1;
            i += 1;
        }
        if exp_digits == 0 {
            return false;
        }
    }
    i == b.len()
}

/// Exact `_INTEGER_TEXT = re.compile(r"[-+]?\d+")` fullmatch.
#[inline]
fn is_integer_str(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() {
        return false;
    }
    let mut i = 0;
    if b[i] == b'+' || b[i] == b'-' {
        i += 1;
    }
    i < b.len() && b[i..].iter().all(|c| c.is_ascii_digit())
}

fn is_month_word(w: &str) -> bool {
    let l = w.to_ascii_lowercase();
    matches!(
        l.as_str(),
        "jan" | "january"
            | "feb" | "february"
            | "mar" | "march"
            | "apr" | "april"
            | "may"
            | "jun" | "june"
            | "jul" | "july"
            | "aug" | "august"
            | "sep" | "sept" | "september"
            | "oct" | "october"
            | "nov" | "november"
            | "dec" | "december"
    )
}

fn strip_ordinal(s: &str) -> &str {
    let b = s.as_bytes();
    if b.len() >= 3 {
        let tail = &b[b.len() - 2..];
        if tail.eq_ignore_ascii_case(b"st")
            || tail.eq_ignore_ascii_case(b"nd")
            || tail.eq_ignore_ascii_case(b"rd")
            || tail.eq_ignore_ascii_case(b"th")
        {
            return &s[..b.len() - 2];
        }
    }
    s
}

/// Exact `_date_parts` fullmatch check from `kiwibro/compute.py:562-590`.
fn is_date_parts(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() < 8 || b.len() > 32 {
        return false;
    }
    // 1. ISO: (\d{4})[-/](\d{1,2})[-/](\d{1,2})
    if b.len() >= 8 && b[0..4].iter().all(|c| c.is_ascii_digit()) && (b[4] == b'-' || b[4] == b'/') {
        let rest = &s[5..];
        if let Some(pos) = rest.find(|c| c == '-' || c == '/') {
            let m = &rest[..pos];
            let d = &rest[pos + 1..];
            if (1..=2).contains(&m.len())
                && (1..=2).contains(&d.len())
                && m.bytes().all(|c| c.is_ascii_digit())
                && d.bytes().all(|c| c.is_ascii_digit())
            {
                return true;
            }
        }
    }
    // 2. Dotted: (\d{1,2})\.(\d{1,2})\.(\d{4})
    if b[0].is_ascii_digit() && s.contains('.') {
        let mut it = s.split('.');
        if let (Some(d), Some(m), Some(y), None) = (it.next(), it.next(), it.next(), it.next()) {
            if (1..=2).contains(&d.len())
                && (1..=2).contains(&m.len())
                && y.len() == 4
                && d.bytes().all(|c| c.is_ascii_digit())
                && m.bytes().all(|c| c.is_ascii_digit())
                && y.bytes().all(|c| c.is_ascii_digit())
            {
                return true;
            }
        }
    }
    // 3 & 4. Month-first or Day-first (whitespace separated 3 tokens)
    let parts: Vec<&str> = s.split_whitespace().collect();
    if parts.len() == 3 {
        let year = parts[2];
        if year.len() == 4 && year.bytes().all(|c| c.is_ascii_digit()) {
            // Month first: Month[.] D[ord][,] YYYY
            let m0 = parts[0].strip_suffix('.').unwrap_or(parts[0]);
            let d1 = strip_ordinal(parts[1].strip_suffix(',').unwrap_or(parts[1]));
            if is_month_word(m0) && (1..=2).contains(&d1.len()) && d1.bytes().all(|c| c.is_ascii_digit()) {
                return true;
            }
            // Day first: D[ord] Month[.][,] YYYY
            let d0 = strip_ordinal(parts[0]);
            let m1 = parts[1].strip_suffix(',').unwrap_or(parts[1]);
            let m1 = m1.strip_suffix('.').unwrap_or(m1);
            if is_month_word(m1) && (1..=2).contains(&d0.len()) && d0.bytes().all(|c| c.is_ascii_digit()) {
                return true;
            }
        }
    }
    false
}

/// Exact fixed-point decimal (value = mantissa / 10^scale) for overflow-checked `Fraction` parity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Dec128 {
    m: i128,
    s: u8,
}

const POW10: [i128; 19] = [
    1,
    10,
    100,
    1_000,
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
    10_000_000_000,
    100_000_000_000,
    1_000_000_000_000,
    10_000_000_000_000,
    100_000_000_000_000,
    1_000_000_000_000_000,
    10_000_000_000_000_000,
    100_000_000_000_000_000,
    1_000_000_000_000_000_000,
];

impl Dec128 {
    fn zero() -> Self {
        Self { m: 0, s: 0 }
    }

    /// Parse plain decimal without exponent into `Dec128`. Returns `None` if not decimal,
    /// `Err(())` if decimal has exponent or exceeds precision/scale bounds (caller falls back to Python).
    fn parse(raw: &str) -> Result<Option<Self>, ()> {
        let s = raw.trim();
        if !is_decimal_str(s) {
            return Ok(None);
        }
        if s.contains('e') || s.contains('E') {
            return Err(());
        }
        let b = s.as_bytes();
        let mut i = 0;
        let neg = if b[0] == b'-' {
            i = 1;
            true
        } else if b[0] == b'+' {
            i = 1;
            false
        } else {
            false
        };
        let mut mant: i128 = 0;
        let mut scale: u8 = 0;
        let mut seen_dot = false;
        while i < b.len() {
            if b[i] == b'.' {
                seen_dot = true;
            } else {
                let d = (b[i] - b'0') as i128;
                mant = mant.checked_mul(10).and_then(|v| v.checked_add(d)).ok_or(())?;
                if seen_dot {
                    scale = scale.checked_add(1).ok_or(())?;
                    if scale > 12 {
                        return Err(());
                    }
                }
            }
            i += 1;
        }
        // Normalize trailing zeros
        while scale > 0 && mant % 10 == 0 {
            mant /= 10;
            scale -= 1;
        }
        if neg {
            mant = mant.checked_neg().ok_or(())?;
        }
        Ok(Some(Self { m: mant, s: scale }))
    }

    fn checked_add(self, other: Self) -> Option<Self> {
        let (a, b, s) = if self.s == other.s {
            (self.m, other.m, self.s)
        } else if self.s < other.s {
            let diff = (other.s - self.s) as usize;
            if diff >= POW10.len() {
                return None;
            }
            (self.m.checked_mul(POW10[diff])?, other.m, other.s)
        } else {
            let diff = (self.s - other.s) as usize;
            if diff >= POW10.len() {
                return None;
            }
            (self.m, other.m.checked_mul(POW10[diff])?, self.s)
        };
        Some(Self {
            m: a.checked_add(b)?,
            s,
        })
    }

    /// Total, overflow-free exact comparison for all `Dec128` values (scale <= 12).
    /// Compares Euclidean integer parts first, then scales non-negative remainders (< 10^12)
    /// so `rem * 10^diff < 10^24 << i128::MAX` can never overflow.
    fn cmp_total(self, other: Self) -> Ordering {
        if self.s == other.s {
            return self.m.cmp(&other.m);
        }
        let d_self = POW10[self.s as usize];
        let d_other = POW10[other.s as usize];
        let (int_a, frac_a) = (self.m.div_euclid(d_self), self.m.rem_euclid(d_self));
        let (int_b, frac_b) = (other.m.div_euclid(d_other), other.m.rem_euclid(d_other));
        match int_a.cmp(&int_b) {
            Ordering::Equal => {
                if self.s < other.s {
                    (frac_a * POW10[(other.s - self.s) as usize]).cmp(&frac_b)
                } else {
                    frac_a.cmp(&(frac_b * POW10[(self.s - other.s) as usize]))
                }
            }
            ord => ord,
        }
    }
}

struct ColProfile {
    filled: usize,
    numeric: usize,
    integers: usize,
    dates: usize,
    low: Option<f64>,
    high: Option<f64>,
    mean: f64,
    m2: f64,
    sample: Vec<f64>,
    counts: HashMap<String, usize>,
    capped: bool,
}

impl ColProfile {
    fn new() -> Self {
        Self {
            filled: 0,
            numeric: 0,
            integers: 0,
            dates: 0,
            low: None,
            high: None,
            mean: 0.0,
            m2: 0.0,
            sample: Vec::new(),
            counts: HashMap::new(),
            capped: false,
        }
    }

    /// Returns `Err(())` if a value hits the `abs(x) == 1e300` boundary needing exact Python Fraction.
    fn add(&mut self, value: &str, rng: &mut XorShift64) -> Result<(), ()> {
        let text = value.trim();
        if text.is_empty() {
            return Ok(());
        }
        self.filled += 1;
        if let Some(c) = self.counts.get_mut(value) {
            *c += 1;
        } else if self.counts.len() < MAX_DISTINCT {
            self.counts.insert(value.to_owned(), 1);
        } else {
            self.capped = true;
        }
        if is_decimal_str(text) {
            if let Ok(x) = text.parse::<f64>() {
                if x.abs() == 1e300 {
                    return Err(());
                }
                if x > -1e300 && x < 1e300 {
                    self.add_number(x, is_integer_str(text), rng);
                    return Ok(());
                }
            }
        }
        if is_date_parts(text) {
            self.dates += 1;
        }
        Ok(())
    }

    #[inline]
    fn add_number(&mut self, x: f64, integer: bool, rng: &mut XorShift64) {
        self.numeric += 1;
        if integer {
            self.integers += 1;
        }
        self.low = Some(match self.low {
            None => x,
            Some(l) => l.min(x),
        });
        self.high = Some(match self.high {
            None => x,
            Some(h) => h.max(x),
        });
        let delta = x - self.mean;
        self.mean += delta / self.numeric as f64;
        self.m2 += delta * (x - self.mean);
        if self.sample.len() < MEDIAN_EXACT {
            self.sample.push(x);
        } else {
            let slot = rng.randrange(self.numeric);
            if slot < MEDIAN_EXACT {
                self.sample[slot] = x;
            }
        }
    }

    fn kind(&self) -> &'static str {
        if self.filled == 0 {
            "empty"
        } else if self.numeric == self.filled {
            if self.integers == self.numeric {
                "int"
            } else {
                "float"
            }
        } else if self.dates == self.filled {
            "date"
        } else {
            "text"
        }
    }

    fn median(&mut self) -> Option<f64> {
        if self.sample.is_empty() {
            return None;
        }
        self.sample.sort_by(|a, b| a.total_cmp(b));
        let n = self.sample.len();
        if n % 2 == 1 {
            Some(self.sample[n / 2])
        } else {
            Some((self.sample[n / 2 - 1] + self.sample[n / 2]) * 0.5)
        }
    }
}

fn dedupe_columns(header: &[String]) -> Vec<String> {
    let mut names = Vec::with_capacity(header.len());
    let mut seen: HashMap<String, usize> = HashMap::new();
    for (i, raw) in header.iter().enumerate() {
        let trimmed = raw.trim();
        let base = if trimmed.is_empty() {
            format!("column_{}", i + 1)
        } else {
            trimmed.to_owned()
        };
        let count = seen.entry(base.clone()).or_insert(0);
        *count += 1;
        if *count == 1 {
            names.push(base);
        } else {
            names.push(format!("{}_{}", base, *count));
        }
    }
    names
}

/// Stream-profile a CSV/TSV/TXT file with resolved single-byte delimiter.
/// Returns `0` on success (UTF-8 JSON written to out_ptr/len/cap), `1` for Python fallback, `-1` on error.
///
/// # Safety
/// `path_ptr` must be valid for `path_len` bytes; output pointers must be non-null writable pointers.
#[no_mangle]
pub unsafe extern "C" fn kb_csv_profile(
    path_ptr: *const u8,
    path_len: usize,
    delimiter: u8,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) -> i32 {
    ffi_guard(-1, || {
        if path_ptr.is_null() || out_ptr.is_null() || out_len.is_null() || out_cap.is_null() {
            return -1;
        }
        unsafe {
            *out_ptr = std::ptr::null_mut();
            *out_len = 0;
            *out_cap = 0;
        }
        let path_bytes = unsafe { std::slice::from_raw_parts(path_ptr, path_len) };
        let Ok(path) = std::str::from_utf8(path_bytes) else {
            return -1;
        };
        let Ok(mut reader) = CsvReader::open(path, delimiter) else {
            return -1;
        };
        let mut row = Vec::new();
        match reader.next_row(&mut row) {
            Ok(true) if !row.is_empty() => {}
            _ => return 1, // empty table -> let Python raise its exact ValueError
        }
        let columns = dedupe_columns(&row);
        let width = columns.len();
        let mut profiles: Vec<ColProfile> = (0..width).map(|_| ColProfile::new()).collect();
        let mut sample_rows: Vec<Vec<String>> = Vec::with_capacity(5);
        let mut rows_count: usize = 0;
        let mut rng = XorShift64::new(0x517C_C1B7_2722_0A95);

        loop {
            match reader.next_row(&mut row) {
                Ok(true) => {
                    rows_count += 1;
                    if sample_rows.len() < 5 {
                        let mut padded = Vec::with_capacity(width);
                        for idx in 0..width {
                            padded.push(row.get(idx).cloned().unwrap_or_default());
                        }
                        sample_rows.push(padded);
                    }
                    for idx in 0..width {
                        let cell = row.get(idx).map(|s| s.as_str()).unwrap_or("");
                        if profiles[idx].add(cell, &mut rng).is_err() {
                            return 1;
                        }
                    }
                }
                Ok(false) => break,
                Err(_) => return -1,
            }
        }

        let mut json = String::with_capacity(2048);
        let _ = write!(json, "{{\"rows\":{},\"columns\":[", rows_count);
        for (i, c) in columns.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            push_json_str(&mut json, c);
        }
        json.push_str("],\"profiles\":[");
        for (i, p) in profiles.iter_mut().enumerate() {
            if i > 0 {
                json.push(',');
            }
            let kind = p.kind();
            let _ = write!(
                json,
                "{{\"kind\":\"{}\",\"filled\":{},\"distinct\":{},\"capped\":{},\"numeric\":{},\"low\":",
                kind,
                p.filled,
                p.counts.len(),
                p.capped,
                p.numeric
            );
            match p.low {
                Some(v) => push_json_f64(&mut json, v),
                None => json.push_str("null"),
            }
            json.push_str(",\"high\":");
            match p.high {
                Some(v) => push_json_f64(&mut json, v),
                None => json.push_str("null"),
            }
            json.push_str(",\"mean\":");
            if p.numeric > 0 {
                push_json_f64(&mut json, p.mean);
            } else {
                json.push_str("null");
            }
            json.push_str(",\"median\":");
            if matches!(kind, "int" | "float") {
                match p.median() {
                    Some(v) => push_json_f64(&mut json, v),
                    None => json.push_str("null"),
                }
            } else {
                json.push_str("null");
            }
            let _ = write!(json, ",\"median_approx\":{},\"stdev\":", p.numeric > MEDIAN_EXACT);
            if matches!(kind, "int" | "float") && p.numeric > 1 {
                let stdev = (p.m2 / (p.numeric - 1) as f64).sqrt();
                push_json_f64(&mut json, stdev);
            } else {
                json.push_str("null");
            }
            json.push_str(",\"top\":[");
            if !matches!(kind, "int" | "float") && !p.counts.is_empty() {
                let mut pairs: Vec<(&String, &usize)> = p.counts.iter().collect();
                pairs.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
                for (j, (val, cnt)) in pairs.into_iter().take(5).enumerate() {
                    if j > 0 {
                        json.push(',');
                    }
                    json.push('[');
                    push_json_str(&mut json, val);
                    let _ = write!(json, ",{}]", cnt);
                }
            }
            json.push_str("]}");
        }
        json.push_str("],\"sample\":[");
        for (i, r) in sample_rows.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            json.push('[');
            for (j, cell) in r.iter().enumerate() {
                if j > 0 {
                    json.push(',');
                }
                push_json_str(&mut json, cell);
            }
            json.push(']');
        }
        json.push_str("]}");

        unsafe { write_out_buf(json.into_bytes(), out_ptr, out_len, out_cap) };
        0
    })
}

// --- Query Engine (Filter + Bounded Top-K Sort + Exact Group-By Aggregate) ---

#[derive(Clone, Copy, PartialEq, Eq)]
enum Op {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Contains,
    NotContains,
    In,
    NotIn,
}

struct WhereClause {
    col: usize,
    op: Op,
    str_val: String,
    dec_val: Option<Dec128>,
    in_vals: Vec<(String, Option<Dec128>)>,
}

impl WhereClause {
    /// Returns `Ok(bool)` or `Err(())` if exact comparison needs Python Fraction fallback.
    fn matches(&self, row: &[String]) -> Result<bool, ()> {
        let cell = row.get(self.col).map(|s| s.as_str()).unwrap_or("");
        match self.op {
            Op::Contains => Ok(cell.to_lowercase().contains(&self.str_val)),
            Op::NotContains => Ok(!cell.to_lowercase().contains(&self.str_val)),
            Op::In | Op::NotIn => {
                let cell_dec = Dec128::parse(cell)?;
                let mut found = false;
                for (sv, dv) in &self.in_vals {
                    let eq = match (cell_dec, *dv) {
                        (Some(a), Some(b)) => a.cmp_total(b) == Ordering::Equal,
                        _ => cell == sv.as_str(),
                    };
                    if eq {
                        found = true;
                        break;
                    }
                }
                Ok(if self.op == Op::In { found } else { !found })
            }
            _ => {
                let ord = match (Dec128::parse(cell)?, self.dec_val) {
                    (Some(a), Some(b)) => a.cmp_total(b),
                    _ => cell.cmp(self.str_val.as_str()),
                };
                Ok(match self.op {
                    Op::Eq => ord == Ordering::Equal,
                    Op::Ne => ord != Ordering::Equal,
                    Op::Lt => ord == Ordering::Less,
                    Op::Le => ord != Ordering::Greater,
                    Op::Gt => ord == Ordering::Greater,
                    Op::Ge => ord != Ordering::Less,
                    _ => unreachable!(),
                })
            }
        }
    }
}

#[derive(Clone, Eq, PartialEq)]
enum SortVal {
    Num(Dec128),
    Str(String),
}

impl SortVal {
    fn from_cell(cell: &str) -> Result<Self, ()> {
        match Dec128::parse(cell)? {
            Some(d) => Ok(SortVal::Num(d)),
            None => Ok(SortVal::Str(cell.to_owned())),
        }
    }

    fn cmp_val(&self, other: &Self) -> Ordering {
        match (self, other) {
            (SortVal::Num(a), SortVal::Num(b)) => a.cmp_total(*b),
            (SortVal::Num(_), SortVal::Str(_)) => Ordering::Less,
            (SortVal::Str(_), SortVal::Num(_)) => Ordering::Greater,
            (SortVal::Str(a), SortVal::Str(b)) => a.cmp(b),
        }
    }
}

/// Heap entry replicating Python's `heapq` min-heap eviction:
/// Python keeps `limit` items in a min-heap where `(key if desc else Reversed(key), matched, row)`
/// pops the smallest element. In Rust's `BinaryHeap` (max-heap), we invert ordering so `pop()`
/// removes the exact same element as Python's `heapq.heappop`!
struct HeapRow {
    key: SortVal,
    desc: bool,
    matched_idx: usize,
    cells: Vec<String>,
}

impl HeapRow {
    fn cmp_py_min(&self, other: &Self) -> Ordering {
        let kord = self.key.cmp_val(&other.key);
        let eff = if self.desc { kord } else { kord.reverse() };
        eff.then_with(|| self.matched_idx.cmp(&other.matched_idx))
    }
}

impl PartialEq for HeapRow {
    fn eq(&self, other: &Self) -> bool {
        self.cmp_py_min(other) == Ordering::Equal
    }
}
impl Eq for HeapRow {}
impl PartialOrd for HeapRow {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapRow {
    fn cmp(&self, other: &Self) -> Ordering {
        // Invert so Rust max-heap pops the Python min-heap minimum!
        other.cmp_py_min(self)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AggFunc {
    Count,
    Sum,
    Mean,
    Min,
    Max,
    Median,
}

struct MetricState {
    func: AggFunc,
    col: Option<usize>,
    count: usize,
    skipped: usize,
    total: Dec128,
    low: Option<Dec128>,
    high: Option<Dec128>,
    values: Vec<Dec128>,
}

impl MetricState {
    fn new(func: AggFunc, col: Option<usize>) -> Self {
        Self {
            func,
            col,
            count: 0,
            skipped: 0,
            total: Dec128::zero(),
            low: None,
            high: None,
            values: Vec::new(),
        }
    }

    fn add(&mut self, row: &[String], rng: &mut XorShift64) -> Result<(), ()> {
        let Some(col_idx) = self.col else {
            self.count += 1;
            return Ok(());
        };
        let cell = row.get(col_idx).map(|s| s.as_str()).unwrap_or("");
        if self.func == AggFunc::Count {
            if !cell.trim().is_empty() {
                self.count += 1;
            }
            return Ok(());
        }
        let Some(num) = Dec128::parse(cell)? else {
            if !cell.trim().is_empty() {
                self.skipped += 1;
            }
            return Ok(());
        };
        self.count += 1;
        self.total = self.total.checked_add(num).ok_or(())?;
        self.low = Some(match self.low {
            None => num,
            Some(l) => if num.cmp_total(l) == Ordering::Less { num } else { l },
        });
        self.high = Some(match self.high {
            None => num,
            Some(h) => if num.cmp_total(h) == Ordering::Greater { num } else { h },
        });
        if self.func == AggFunc::Median {
            if self.values.len() < MEDIAN_GROUP_SAMPLE {
                self.values.push(num);
            } else {
                let slot = rng.randrange(self.count);
                if slot < MEDIAN_GROUP_SAMPLE {
                    self.values[slot] = num;
                }
            }
        }
        Ok(())
    }
}

/// Parse line-oriented query spec generated by Python `compute.py`:
/// Line 1: `mode\tlimit\tsort_col\tsort_desc\tgroup_col` (`-1` means None)
/// Line 2: `cols\t0,1,2` (for rows mode) OR `metrics\tfunc:col,func:col` (`-1` for count-all)
/// Lines 3+: `where\tcol\top\tval` (tabs/newlines inside val are percent-escaped `%09`, `%0A`, `%0D`, `%25`;
///           for `in`/`nin`, items separated by `\x1f`).
fn unescape_spec(s: &str) -> String {
    let mut out = Vec::with_capacity(s.len());
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(val) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(val);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_default()
}

struct QuerySpec {
    is_agg: bool,
    limit: usize,
    sort_col: Option<usize>,
    sort_desc: bool,
    group_col: Option<usize>,
    selected_cols: Vec<usize>,
    metrics: Vec<(AggFunc, Option<usize>)>,
    clauses: Vec<WhereClause>,
}

fn parse_query_spec(spec: &str) -> Result<QuerySpec, ()> {
    let mut lines = spec.lines();
    let head = lines.next().ok_or(())?;
    let hp: Vec<&str> = head.split('\t').collect();
    if hp.len() != 5 {
        return Err(());
    }
    let is_agg = match hp[0] {
        "rows" => false,
        "aggregate" => true,
        _ => return Err(()),
    };
    let limit: usize = hp[1].parse().map_err(|_| ())?;
    let sort_col: Option<usize> = match hp[2].parse::<isize>().map_err(|_| ())? {
        v if v >= 0 => Some(v as usize),
        _ => None,
    };
    let sort_desc = hp[3] == "1";
    let group_col: Option<usize> = match hp[4].parse::<isize>().map_err(|_| ())? {
        v if v >= 0 => Some(v as usize),
        _ => None,
    };

    let second = lines.next().ok_or(())?;
    let mut selected_cols = Vec::new();
    let mut metrics = Vec::new();
    if !is_agg {
        let rest = second.strip_prefix("cols\t").ok_or(())?;
        if !rest.is_empty() {
            for tok in rest.split(',') {
                selected_cols.push(tok.parse::<usize>().map_err(|_| ())?);
            }
        }
    } else {
        let rest = second.strip_prefix("metrics\t").ok_or(())?;
        for tok in rest.split(',') {
            let (f, c) = tok.split_once(':').ok_or(())?;
            let func = match f {
                "count" => AggFunc::Count,
                "sum" => AggFunc::Sum,
                "mean" => AggFunc::Mean,
                "min" => AggFunc::Min,
                "max" => AggFunc::Max,
                "median" => AggFunc::Median,
                _ => return Err(()),
            };
            let col = match c.parse::<isize>().map_err(|_| ())? {
                v if v >= 0 => Some(v as usize),
                _ => None,
            };
            metrics.push((func, col));
        }
    }

    let mut clauses = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() != 4 || parts[0] != "where" {
            return Err(());
        }
        let col: usize = parts[1].parse().map_err(|_| ())?;
        let op = match parts[2] {
            "eq" => Op::Eq,
            "ne" => Op::Ne,
            "lt" => Op::Lt,
            "le" => Op::Le,
            "gt" => Op::Gt,
            "ge" => Op::Ge,
            "contains" => Op::Contains,
            "ncontains" => Op::NotContains,
            "in" => Op::In,
            "nin" => Op::NotIn,
            _ => return Err(()),
        };
        let raw_val = unescape_spec(parts[3]);
        if matches!(op, Op::In | Op::NotIn) {
            let mut in_vals = Vec::new();
            for item in raw_val.split('\x1f') {
                let d = Dec128::parse(item)?;
                in_vals.push((item.to_owned(), d));
            }
            clauses.push(WhereClause {
                col,
                op,
                str_val: String::new(),
                dec_val: None,
                in_vals,
            });
        } else if matches!(op, Op::Contains | Op::NotContains) {
            clauses.push(WhereClause {
                col,
                op,
                str_val: raw_val.to_lowercase(),
                dec_val: None,
                in_vals: Vec::new(),
            });
        } else {
            let dec_val = Dec128::parse(&raw_val)?;
            clauses.push(WhereClause {
                col,
                op,
                str_val: raw_val,
                dec_val,
                in_vals: Vec::new(),
            });
        }
    }

    Ok(QuerySpec {
        is_agg,
        limit,
        sort_col,
        sort_desc,
        group_col,
        selected_cols,
        metrics,
        clauses,
    })
}

/// Stream-execute CSV/TSV filter + bounded top-K sort OR exact group-by aggregation.
/// Returns `0` on success (JSON written to out_ptr/len/cap), `1` for Python fallback, `-1` on error.
///
/// # Safety
/// Input pointers must address their stated byte lengths; output pointers must be writable.
#[no_mangle]
pub unsafe extern "C" fn kb_csv_query(
    path_ptr: *const u8,
    path_len: usize,
    delimiter: u8,
    spec_ptr: *const u8,
    spec_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) -> i32 {
    ffi_guard(-1, || {
        if path_ptr.is_null()
            || spec_ptr.is_null()
            || out_ptr.is_null()
            || out_len.is_null()
            || out_cap.is_null()
        {
            return -1;
        }
        unsafe {
            *out_ptr = std::ptr::null_mut();
            *out_len = 0;
            *out_cap = 0;
        }
        let Ok(path) = std::str::from_utf8(unsafe { std::slice::from_raw_parts(path_ptr, path_len) })
        else {
            return -1;
        };
        let Ok(spec_str) =
            std::str::from_utf8(unsafe { std::slice::from_raw_parts(spec_ptr, spec_len) })
        else {
            return -1;
        };
        let Ok(spec) = parse_query_spec(spec_str) else {
            return 1;
        };
        let Ok(mut reader) = CsvReader::open(path, delimiter) else {
            return -1;
        };
        let mut row = Vec::new();
        match reader.next_row(&mut row) {
            Ok(true) if !row.is_empty() => {}
            _ => return 1,
        }
        let width = row.len();
        let mut scanned = 0usize;
        let mut matched = 0usize;

        if !spec.is_agg {
            let mut kept: Vec<Vec<String>> = Vec::new();
            let mut heap: BinaryHeap<HeapRow> = BinaryHeap::new();
            loop {
                match reader.next_row(&mut row) {
                    Ok(true) => {
                        scanned += 1;
                        if row.len() < width {
                            row.resize(width, String::new());
                        }
                        let mut ok = true;
                        for clause in &spec.clauses {
                            match clause.matches(&row) {
                                Ok(true) => {}
                                Ok(false) => {
                                    ok = false;
                                    break;
                                }
                                Err(()) => return 1,
                            }
                        }
                        if !ok {
                            continue;
                        }
                        matched += 1;
                        if let Some(scol) = spec.sort_col {
                            if spec.limit == 0 {
                                continue;
                            }
                            let cell = row.get(scol).map(|s| s.as_str()).unwrap_or("");
                            let Ok(key) = SortVal::from_cell(cell) else {
                                return 1;
                            };
                            let cells: Vec<String> = spec
                                .selected_cols
                                .iter()
                                .map(|&c| row.get(c).cloned().unwrap_or_default())
                                .collect();
                            heap.push(HeapRow {
                                key,
                                desc: spec.sort_desc,
                                matched_idx: matched,
                                cells,
                            });
                            if heap.len() > spec.limit {
                                heap.pop();
                            }
                        } else if kept.len() < spec.limit {
                            let cells: Vec<String> = spec
                                .selected_cols
                                .iter()
                                .map(|&c| row.get(c).cloned().unwrap_or_default())
                                .collect();
                            kept.push(cells);
                        }
                    }
                    Ok(false) => break,
                    Err(_) => return -1,
                }
            }
            if spec.sort_col.is_some() {
                let mut items: Vec<HeapRow> = heap.into_vec();
                // Python: sorted(heap, key=lambda item: item[0], reverse=True)
                items.sort_by(|a, b| {
                    let kord = a.key.cmp_val(&b.key);
                    let eff = if a.desc { kord } else { kord.reverse() };
                    eff.reverse()
                });
                kept = items.into_iter().map(|h| h.cells).collect();
            }
            let mut json = String::with_capacity(512);
            let _ = write!(json, "{{\"scanned\":{},\"matched\":{},\"rows\":[", scanned, matched);
            for (i, r) in kept.iter().enumerate() {
                if i > 0 {
                    json.push(',');
                }
                json.push('[');
                for (j, cell) in r.iter().enumerate() {
                    if j > 0 {
                        json.push(',');
                    }
                    push_json_str(&mut json, cell);
                }
                json.push(']');
            }
            json.push_str("]}");
            unsafe { write_out_buf(json.into_bytes(), out_ptr, out_len, out_cap) };
            return 0;
        }

        // Aggregate mode
        let mut group_order: Vec<String> = Vec::new();
        let mut groups: HashMap<String, Vec<MetricState>> = HashMap::new();
        let mut rng = XorShift64::new(0x517C_C1B7_2722_0A95);
        loop {
            match reader.next_row(&mut row) {
                Ok(true) => {
                    scanned += 1;
                    if row.len() < width {
                        row.resize(width, String::new());
                    }
                    let mut ok = true;
                    for clause in &spec.clauses {
                        match clause.matches(&row) {
                            Ok(true) => {}
                            Ok(false) => {
                                ok = false;
                                break;
                            }
                            Err(()) => return 1,
                        }
                    }
                    if !ok {
                        continue;
                    }
                    matched += 1;
                    let key = match spec.group_col {
                        Some(gc) => row.get(gc).cloned().unwrap_or_default(),
                        None => String::new(),
                    };
                    if !groups.contains_key(&key) {
                        if groups.len() >= MAX_GROUPS {
                            return 1; // let Python raise exact "too many groups" ValueError
                        }
                        let ms = spec
                            .metrics
                            .iter()
                            .map(|&(f, c)| MetricState::new(f, c))
                            .collect();
                        group_order.push(key.clone());
                        groups.insert(key.clone(), ms);
                    }
                    let ms = groups.get_mut(&key).unwrap();
                    for m in ms.iter_mut() {
                        if m.add(&row, &mut rng).is_err() {
                            return 1;
                        }
                    }
                }
                Ok(false) => break,
                Err(_) => return -1,
            }
        }

        let mut json = String::with_capacity(1024);
        let _ = write!(
            json,
            "{{\"scanned\":{},\"matched\":{},\"groups\":[",
            scanned, matched
        );
        for (i, key) in group_order.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            json.push_str("{\"key\":");
            push_json_str(&mut json, key);
            json.push_str(",\"metrics\":[");
            let ms = &groups[key];
            for (j, m) in ms.iter().enumerate() {
                if j > 0 {
                    json.push(',');
                }
                let _ = write!(
                    json,
                    "{{\"count\":{},\"skipped\":{},\"sum\":[\"{}\",{}]",
                    m.count, m.skipped, m.total.m, m.total.s
                );
                json.push_str(",\"min\":");
                match m.low {
                    Some(d) => {
                        let _ = write!(json, "[\"{}\",{}]", d.m, d.s);
                    }
                    None => json.push_str("null"),
                }
                json.push_str(",\"max\":");
                match m.high {
                    Some(d) => {
                        let _ = write!(json, "[\"{}\",{}]", d.m, d.s);
                    }
                    None => json.push_str("null"),
                }
                json.push_str(",\"sample\":[");
                for (k, d) in m.values.iter().enumerate() {
                    if k > 0 {
                        json.push(',');
                    }
                    let _ = write!(json, "[\"{}\",{}]", d.m, d.s);
                }
                json.push_str("]}");
            }
            json.push_str("]}");
        }
        json.push_str("]}");
        unsafe { write_out_buf(json.into_bytes(), out_ptr, out_len, out_cap) };
        0
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::kb_free_buf;
    use std::io::Write;

    #[test]
    fn decimal_and_date_edge_cases() {
        assert!(is_decimal_str("42"));
        assert!(is_decimal_str("-3.14e+2"));
        assert!(is_decimal_str(".5"));
        assert!(!is_decimal_str("1/2"));
        assert!(!is_decimal_str("2026/10"));
        assert!(!is_decimal_str("1,234"));
        assert!(!is_decimal_str("nan"));
        assert!(is_date_parts("2026-12-10"));
        assert!(is_date_parts("10.12.2026"));
        assert!(is_date_parts("Dec 10, 2026"));
        assert!(is_date_parts("10th Dec 2026"));
        assert!(!is_date_parts("not a date"));
    }

    #[test]
    fn profile_and_query_quoted_bom_csv() {
        let p = std::env::temp_dir().join(format!("kb-compute-test-{}.csv", std::process::id()));
        {
            let mut f = File::create(&p).unwrap();
            f.write_all(b"\xEF\xBB\xBFregion,note,amount\r\nNorth,\"hello\n\"\"world\"\"\",10.50\r\nSouth,plain,20.25\r\nNorth,ok,1/2\r\n")
                .unwrap();
        }
        let ps = p.to_str().unwrap();
        let (mut ptr, mut len, mut cap) = (std::ptr::null_mut(), 0usize, 0usize);
        let rc = unsafe { kb_csv_profile(ps.as_ptr(), ps.len(), b',', &mut ptr, &mut len, &mut cap) };
        assert_eq!(rc, 0);
        let out = unsafe { std::str::from_utf8(std::slice::from_raw_parts(ptr, len)).unwrap().to_owned() };
        unsafe { kb_free_buf(ptr, len, cap) };
        assert!(out.contains("\"rows\":3"));
        assert!(out.contains("\"kind\":\"text\"")); // amount has "1/2" so stays text

        // Aggregate sum:amount grouped by region
        let spec = "aggregate\t20\t-1\t0\t0\nmetrics\tcount:-1,sum:2\n";
        let (mut qptr, mut qlen, mut qcap) = (std::ptr::null_mut(), 0usize, 0usize);
        let qrc = unsafe {
            kb_csv_query(
                ps.as_ptr(),
                ps.len(),
                b',',
                spec.as_ptr(),
                spec.len(),
                &mut qptr,
                &mut qlen,
                &mut qcap,
            )
        };
        assert_eq!(qrc, 0);
        let qout = unsafe { std::str::from_utf8(std::slice::from_raw_parts(qptr, qlen)).unwrap().to_owned() };
        unsafe { kb_free_buf(qptr, qlen, qcap) };
        assert!(qout.contains("\"matched\":3"));
        assert!(qout.contains("\"skipped\":1")); // "1/2" skipped in North
        let _ = std::fs::remove_file(&p);
    }
}
