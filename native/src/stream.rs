//! Repetition checks with conservative fallback for ambiguous Unicode.
use crate::ffi::ffi_guard;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

unsafe fn ascii_input<'a>(ptr: *const u8, len: usize) -> Option<&'a str> {
    if len == 0 {
        return Some("");
    }
    if ptr.is_null() || len > isize::MAX as usize {
        return None;
    }
    // SAFETY: the caller guarantees that this allocation is readable for `len` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    if !bytes.is_ascii()
        || bytes
            .iter()
            .any(|&b| matches!(b, 0x0b | 0x0c | 0x1c..=0x1f))
    {
        return None;
    }
    std::str::from_utf8(bytes).ok()
}
unsafe fn unicode_input<'a>(ptr: *const u8, len: usize) -> Option<&'a str> {
    if len == 0 {
        return Some("");
    }
    if ptr.is_null() || len > isize::MAX as usize {
        return None;
    }
    // SAFETY: the caller guarantees that `len` bytes are readable.
    let text = std::str::from_utf8(unsafe { std::slice::from_raw_parts(ptr, len) }).ok()?;
    for c in text.chars() {
        if matches!(
            c,
            '\u{000b}' | '\u{000c}' | '\u{001c}'
                ..='\u{001f}' | '\u{0085}' | '\u{2028}' | '\u{2029}'
        ) || c.to_lowercase().count() != 1
        {
            return None;
        }
    }
    Some(text)
}
unsafe fn said_input<'a>(ptr: *const u8, len: usize) -> Option<Cow<'a, str>> {
    if let Some(s) = unsafe { ascii_input(ptr, len) } {
        return Some(Cow::Borrowed(s));
    }
    let text = unsafe { unicode_input(ptr, len) }?;
    // For non-ASCII text without exotic line breaks or 1-to-many case mappings, handle directly
    // when non-ASCII chars are not combining marks (which Python's `\w` may classify differently).
    for c in text.chars() {
        if !c.is_ascii() && matches!(c as u32, 0x0300..=0x036f | 0x1ab0..=0x1aff | 0x1dc0..=0x1dff | 0x20d0..=0x20ff | 0xfe20..=0xfe2f) {
            return None;
        }
    }
    Some(Cow::Borrowed(text))
}
fn line_key(line: &str) -> String {
    let lower: String = line
        .trim()
        .chars()
        .filter(|c| !matches!(c, '*' | '_' | '`'))
        .flat_map(char::to_lowercase)
        .collect();
    let mut i = 0;
    for (at, c) in lower.char_indices() {
        if matches!(c, '#' | '>' | '-' | '+' | '•') {
            i = at + c.len_utf8();
        } else {
            break;
        }
    }
    if i == 0 {
        let mut digits = 0;
        for (at, c) in lower.char_indices() {
            if c.is_ascii_digit() && digits < 3 {
                digits += 1;
                i = at + 1;
            } else {
                break;
            }
        }
        if digits == 0 || !matches!(lower.as_bytes().get(i), Some(b'.' | b')')) {
            i = 0;
        } else {
            i += 1;
        }
    }
    lower[i..]
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_end_matches([' ', '.', ';', ':', ',', '!'])
        .to_owned()
}
fn loop_start(text: &str, repeats: usize) -> i64 {
    let Some(end) = text.rfind('\n') else {
        return -1;
    };
    let bytes = text.as_bytes();
    let mut lines = Vec::<(usize, String)>::new();
    let (mut pos, mut fenced) = (0, false);
    while pos <= end {
        let start = pos;
        while pos <= end && !matches!(bytes[pos], b'\r' | b'\n') {
            pos += 1;
        }
        if pos <= end && bytes[pos] == b'\r' {
            pos += 1;
            if pos <= end && bytes[pos] == b'\n' {
                pos += 1;
            }
        } else if pos <= end {
            pos += 1;
        }
        let raw = &text[start..pos];
        let trimmed = raw.trim_start_matches(char::is_whitespace);
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            fenced = !fenced;
        } else if !fenced && raw.chars().filter(|c| c.is_alphanumeric()).take(3).count() >= 3 {
            lines.push((start, line_key(raw)));
        }
    }
    let mut distinct = HashSet::new();
    let mut start = lines.len();
    for i in (0..lines.len()).rev() {
        if !distinct.contains(lines[i].1.as_str()) && distinct.len() == 3 {
            break;
        }
        distinct.insert(lines[i].1.as_str());
        start = i;
    }
    if distinct.is_empty() || lines.len() - start < repeats.saturating_mul(2) {
        return -1;
    }
    if !distinct
        .iter()
        .any(|key| lines[start..].iter().filter(|(_, k)| k == key).count() >= repeats)
    {
        return -1;
    }
    if distinct
        .iter()
        .flat_map(|s| s.chars())
        .filter(|c| c.is_alphanumeric())
        .count()
        < 12
    {
        return -1;
    }
    let mut seen = HashSet::new();
    for (offset, key) in &lines[start..] {
        if !seen.insert(key) {
            return text[..*offset].chars().count() as i64;
        }
    }
    -1
}
/// # Safety
/// `ptr` must address `len` readable bytes, unless `len` is zero.
#[no_mangle]
pub unsafe extern "C" fn kb_loop_start(ptr: *const u8, len: usize, repeats: usize) -> i64 {
    ffi_guard(-2, || match unsafe { unicode_input(ptr, len) } {
        Some(s) => loop_start(s, repeats),
        None => -2,
    })
}
fn comes_back(keys: &[u32], run: usize, times: usize, lag: usize) -> Option<usize> {
    let n = keys.len();
    if n < times.saturating_mul(run) || n < run {
        return None;
    }
    const BASE: u64 = 0x100000001b3;
    let power = (0..run).fold(1u64, |a, _| a.wrapping_mul(BASE));
    let mut hashes = Vec::with_capacity(n + 1);
    hashes.push(0u64);
    for &k in keys {
        hashes.push(
            hashes
                .last()
                .copied()
                .unwrap_or(0)
                .wrapping_mul(BASE)
                .wrapping_add(k as u64 + 1),
        );
    }
    let hash = |i: usize| hashes[i + run].wrapping_sub(hashes[i].wrapping_mul(power));
    let mut groups: HashMap<u64, Vec<(usize, usize)>> = HashMap::new();
    let mut first_repeat = None;
    let mut qualifies = false;
    for i in 0..=n - run {
        let group = groups.entry(hash(i)).or_default();
        let mut copies = 1usize;
        if let Some((_, count)) = group
            .iter_mut()
            .find(|(j, _)| keys[*j..*j + run] == keys[i..i + run])
        {
            *count += 1;
            copies = *count;
        } else {
            group.push((i, 1));
        }
        if copies >= 2 && first_repeat.is_none() {
            first_repeat = Some(i);
        }
        if i + run >= n.saturating_sub(lag)
            && copies >= times
            && keys[i..i + run].iter().collect::<HashSet<_>>().len() >= 8
        {
            qualifies = true;
        }
    }
    if qualifies {
        first_repeat
    } else {
        None
    }
}
fn said_again(text: &str, times: usize, lag: usize) -> i64 {
    let chars: Vec<char> = text.chars().collect();
    let n_chars = chars.len();
    let mut plain = chars.clone();
    let mut i = 0;
    while i + 3 <= n_chars {
        if (plain[i] == '`' && plain[i + 1] == '`' && plain[i + 2] == '`')
            || (plain[i] == '~' && plain[i + 1] == '~' && plain[i + 2] == '~')
        {
            let start = i;
            i += 3;
            while i + 3 <= n_chars
                && !(plain[i] == '`' && plain[i + 1] == '`' && plain[i + 2] == '`')
                && !(plain[i] == '~' && plain[i + 1] == '~' && plain[i + 2] == '~')
            {
                i += 1;
            }
            i = if i + 3 <= n_chars { i + 3 } else { n_chars };
            for ch in &mut plain[start..i] {
                *ch = ' ';
            }
        } else {
            i += 1;
        }
    }
    let mut intern = HashMap::<String, u32>::new();
    let mut offsets = Vec::new();
    let mut keys = Vec::new();
    let mut buf = String::new();
    i = 0;
    while i < n_chars {
        let ch = plain[i];
        if !(ch.is_alphanumeric() || ch == '_') {
            i += 1;
            continue;
        }
        let start = i;
        buf.clear();
        while i < n_chars && (plain[i].is_alphanumeric() || plain[i] == '_') {
            for lc in plain[i].to_lowercase() {
                buf.push(lc);
            }
            i += 1;
        }
        let id = if let Some(&existing) = intern.get(&buf) {
            existing
        } else {
            let next = intern.len() as u32;
            intern.insert(buf.clone(), next);
            next
        };
        offsets.push(start);
        keys.push(id);
    }
    let last_line = plain.iter().rposition(|&c| c == '\n').map_or(0, |p| p + 1);
    let first = offsets.partition_point(|&p| p < last_line);
    for (begin, run) in [(first, 24), (0, 48)] {
        if let Some(at) = comes_back(&keys[begin..], run, times, lag) {
            let cut = offsets[begin + at];
            let mut last = None;
            let mut j = 0;
            while j < cut {
                if matches!(chars[j], '.' | '!' | '?') {
                    let mut k = j + 1;
                    while k < cut && matches!(chars[k], '"' | '\'' | ')' | ']') {
                        k += 1;
                    }
                    if k < cut && chars[k].is_whitespace() {
                        while k < cut && chars[k].is_whitespace() {
                            k += 1;
                        }
                        last = Some(k);
                        j = k;
                        continue;
                    }
                }
                if chars[j] == '\n' {
                    let mut k = j + 1;
                    while k < cut && chars[k] == '\n' {
                        k += 1;
                    }
                    last = Some(k);
                    j = k;
                } else {
                    j += 1;
                }
            }
            return last.unwrap_or(cut) as i64;
        }
    }
    -1
}
/// # Safety
/// `ptr` must address `len` readable bytes, unless `len` is zero.
#[no_mangle]
pub unsafe extern "C" fn kb_said_again_at(
    ptr: *const u8,
    len: usize,
    times: usize,
    lag: usize,
) -> i64 {
    ffi_guard(-2, || match unsafe { said_input(ptr, len) } {
        Some(s) if times > 0 => said_again(&s, times, lag),
        _ => -2,
    })
}
