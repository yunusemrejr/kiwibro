//! Bounded, literal workspace search. Unsupported cases return control to Python.
use crate::ffi::{ffi_guard, write_out_buf};
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "x86", target_arch = "aarch64", target_arch = "arm")
))]
use crate::ffi::push_json_str;

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "x86", target_arch = "aarch64", target_arch = "arm")
))]
mod linux {
    use super::*;
    use std::ffi::{c_char, CString};
    use std::fs::{self, File};
    use std::io::{self, Read};
    use std::os::fd::{AsRawFd, FromRawFd, RawFd};
    use std::os::unix::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    const O_DIRECTORY: i32 = 0o200000;
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    const O_NOFOLLOW: i32 = 0o400000;
    #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
    const O_DIRECTORY: i32 = 0o40000;
    #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
    const O_NOFOLLOW: i32 = 0o100000;
    const O_CLOEXEC: i32 = 0o2000000;
    const O_NONBLOCK: i32 = 0o4000;
    const BATCH: usize = 128;
    unsafe extern "C" {
        fn openat(dirfd: i32, path: *const c_char, flags: i32, ...) -> i32;
        fn fnmatch(pattern: *const c_char, string: *const c_char, flags: i32) -> i32;
    }
    const AT_FDCWD: i32 = -100;
    const FNM_NOESCAPE: i32 = 2;

    fn open_part(parent: RawFd, name: &std::ffi::OsStr, flags: i32) -> io::Result<File> {
        let name = CString::new(name.as_bytes()).map_err(|_| io::ErrorKind::InvalidInput)?;
        let fd = unsafe { openat(parent, name.as_ptr(), flags | O_NOFOLLOW | O_CLOEXEC) };
        if fd < 0 { Err(io::Error::last_os_error()) } else { Ok(unsafe { File::from_raw_fd(fd) }) }
    }
    fn open_descendant(root: &File, relative: &Path, directory: bool) -> io::Result<File> {
        let mut current = root.try_clone()?;
        let parts: Vec<_> = relative.components().collect();
        for (i, part) in parts.iter().enumerate() {
            match part {
                std::path::Component::Normal(name) => {
                    let flags = if i + 1 < parts.len() || directory { O_DIRECTORY } else { O_NONBLOCK };
                    current = open_part(current.as_raw_fd(), name, flags)?;
                }
                std::path::Component::CurDir => {},
                _ => return Err(io::ErrorKind::InvalidInput.into()),
            }
        }
        Ok(current)
    }
    enum FastGlob {
        Any,
        Suffix(String),
        Libc(CString),
    }

    impl FastGlob {
        fn new(glob: &str) -> Result<Self, i32> {
            if glob.is_empty() {
                return Ok(Self::Any);
            }
            if let Some(rest) = glob.strip_prefix('*') {
                if !rest.is_empty() && !rest.bytes().any(|b| matches!(b, b'*' | b'?' | b'[' | b']')) {
                    return Ok(Self::Suffix(rest.to_owned()));
                }
            }
            Ok(Self::Libc(CString::new(glob).map_err(|_| -1)?))
        }

        #[inline]
        fn matches(&self, name: &str, rel: &str) -> bool {
            match self {
                Self::Any => true,
                Self::Suffix(sfx) => name.ends_with(sfx) || rel.ends_with(sfx),
                Self::Libc(p) => {
                    let Ok(n) = CString::new(name) else { return false };
                    let Ok(r) = CString::new(rel) else { return false };
                    unsafe {
                        fnmatch(p.as_ptr(), n.as_ptr(), FNM_NOESCAPE) == 0
                            || fnmatch(p.as_ptr(), r.as_ptr(), FNM_NOESCAPE) == 0
                    }
                }
            }
        }
    }
    fn pruned(name: &str) -> bool {
        name.starts_with('.') || matches!(name, "node_modules" | "__pycache__" | ".git" | ".venv" | "venv" | "dist" | "build" | ".cache" | ".idea" | ".vscode")
    }
    enum Candidate {
        Direct { dir: std::sync::Arc<File>, name: std::ffi::OsString, rel: String },
        Descendant { root: std::sync::Arc<File>, path: PathBuf, rel: String },
    }
    struct Walker<'a> {
        root_path: &'a Path, root: std::sync::Arc<File>, glob: FastGlob,
        stack: Vec<(PathBuf, Vec<PathBuf>)>, pending: std::vec::IntoIter<Candidate>,
        unsupported: bool,
    }
    impl Walker<'_> {
        fn next(&mut self) -> Option<Candidate> {
            loop {
                if let Some(cand) = self.pending.next() {
                    return Some(cand);
                }
                let (dir, ancestors) = self.stack.pop()?;
                if ancestors.contains(&dir) { continue; }
                let fd = match open_descendant(&self.root, &dir, true) { Ok(f) => std::sync::Arc::new(f), Err(_) => continue };
                let mut children: Vec<_> = match fs::read_dir(format!("/proc/self/fd/{}", fd.as_raw_fd())) {
                    Ok(it) => match it.collect::<Result<Vec<_>, _>>() { Ok(v) => v, Err(_) => { self.unsupported = true; return None; } },
                    Err(_) => { self.unsupported = true; return None; },
                };
                // Python's lower() sorting is stable; use Python for non-ASCII names.
                if children.iter().any(|e| !e.file_name().as_bytes().is_ascii()) { self.unsupported = true; return None; }
                children.sort_by_key(|e| e.file_name().as_bytes().to_ascii_lowercase());
                let mut lineage = ancestors;
                lineage.push(dir.clone());
                let mut candidates = Vec::new();
                let mut directories = Vec::new();
                for child in children {
                    let name_os = child.file_name();
                    let name = match name_os.to_str() { Some(n) => n, None => { self.unsupported = true; return None; } };
                    if pruned(name) { continue; }
                    let path = dir.join(name);
                    let ty = match child.file_type() { Ok(t) => t, Err(_) => continue };
                    let linked = ty.is_symlink();
                    let resolved = if linked {
                        match fs::canonicalize(self.root_path.join(&path)) {
                            Ok(p) => match p.strip_prefix(self.root_path) { Ok(r) => r.to_path_buf(), Err(_) => continue },
                            Err(_) => continue,
                        }
                    } else { path };
                    let rel = if resolved.as_os_str().is_empty() { ".".to_owned() } else {
                        match resolved.to_str() { Some(r) => r.to_owned(), None => { self.unsupported = true; return None; } }
                    };
                    if !rel.is_ascii() { self.unsupported = true; return None; }
                    let is_dir = if linked { self.root_path.join(&resolved).is_dir() } else { ty.is_dir() };
                    if is_dir { directories.push((resolved, lineage.clone())); continue; }
                    if !self.glob.matches(name, &rel) { continue; }
                    if linked {
                        candidates.push(Candidate::Descendant { root: self.root.clone(), path: resolved, rel });
                    } else {
                        candidates.push(Candidate::Direct { dir: fd.clone(), name: name_os, rel });
                    }
                }
                // Match Python sandbox._search_files: sorted children are pushed onto a LIFO stack.
                self.stack.extend(directories);
                self.pending = candidates.into_iter();
            }
        }
    }
    struct Found { line: usize, text: String, context: Vec<String> }
    enum Scan { Skip, Unsupported, Data(Vec<Found>) }
    fn split_lines(s: &str) -> Vec<&str> {
        let mut lines = Vec::new();
        let mut start = 0;
        let mut iter = s.char_indices().peekable();
        while let Some((i, c)) = iter.next() {
            if matches!(c, '\n' | '\r' | '\u{b}' | '\u{c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}') {
                lines.push(&s[start..i]);
                start = i + c.len_utf8();
                if c == '\r' && iter.peek().is_some_and(|(_, next)| *next == '\n') {
                    let (j, _) = iter.next().unwrap(); start = j + 1;
                }
            }
        }
        if start < s.len() { lines.push(&s[start..]); }
        lines
    }
    fn contains(hay: &[u8], needle: &[u8], fold: bool) -> bool {
        if needle.is_empty() { return true; }
        if needle.len() > hay.len() { return false; }
        let mut shifts = [needle.len(); 256];
        for (i, &b) in needle[..needle.len()-1].iter().enumerate() { shifts[if fold { b.to_ascii_lowercase() } else { b } as usize] = needle.len()-1-i; }
        let mut pos = 0;
        while pos <= hay.len()-needle.len() {
            let part = &hay[pos..pos+needle.len()];
            if part.iter().zip(needle).all(|(&a,&b)| if fold { a.eq_ignore_ascii_case(&b) } else { a == b }) { return true; }
            let last = part[needle.len()-1];
            pos += shifts[if fold { last.to_ascii_lowercase() } else { last } as usize];
        }
        false
    }
    fn scan(c: Candidate, pattern: &[u8], fold: bool, context: usize, max_bytes: usize, max_results: usize) -> (String, Scan) {
        let (rel, mut file) = match c {
            Candidate::Direct { dir, name, rel } => match open_part(dir.as_raw_fd(), &name, O_NONBLOCK) {
                Ok(f) => (rel, f),
                Err(_) => return (rel, Scan::Skip),
            },
            Candidate::Descendant { root, path, rel } => match open_descendant(&root, &path, false) {
                Ok(f) => (rel, f),
                Err(_) => return (rel, Scan::Skip),
            },
        };
        let info = match file.metadata() { Ok(m) if m.is_file() && m.len() > 0 && m.len() <= max_bytes as u64 => m, _ => return (rel, Scan::Skip) };
        let mut raw = Vec::with_capacity((info.len() as usize).min(max_bytes));
        if file.by_ref().take(max_bytes.saturating_add(1) as u64).read_to_end(&mut raw).is_err() || raw.len() > max_bytes || raw.iter().take(2048).any(|b| *b == 0) { return (rel, Scan::Skip); }
        // Python's re.IGNORECASE has additional Unicode equivalences even for ASCII patterns.
        if fold && !raw.is_ascii() { return (rel, Scan::Unsupported); }
        // Whole-file fast reject: skip UTF-8 decode and line splitting for non-matching files.
        if !contains(&raw, pattern, fold) {
            return (rel, Scan::Data(Vec::new()));
        }
        let text = String::from_utf8_lossy(&raw);
        let lines = split_lines(&text);
        let mut found = Vec::new();
        for (idx, line) in lines.iter().enumerate() {
            if contains(line.as_bytes(), pattern, fold) {
                let mut ctx = Vec::new();
                if context > 0 {
                    for (n, value) in lines.iter().enumerate().take(lines.len().min(idx.saturating_add(context).saturating_add(1))).skip(idx.saturating_sub(context)) {
                        ctx.push(format!("{}{} {}", n + 1, if n == idx { ':' } else { '-' }, value.chars().take(300).collect::<String>()));
                    }
                }
                found.push(Found { line: idx+1, text: line.chars().take(400).collect(), context: ctx });
                if found.len() >= max_results { break; }
            }
        }
        (rel, Scan::Data(found))
    }
    pub unsafe fn run(root: &str, search: &str, pattern: &str, glob: &str, sensitive: bool, context: usize, max_results: usize, max_bytes: usize) -> Result<String, i32> {
        if pattern.is_empty() || pattern.trim().is_empty() || max_results == 0 || max_bytes == 0 { return Err(-1); }
        // libc treats [^x] and POSIX character classes differently from Python fnmatch.
        if (!sensitive && !pattern.is_ascii()) || !glob.is_ascii() || (glob.contains('[') && (glob.contains('^') || glob.bytes().filter(|b| *b == b'[').count() > 1)) { return Err(1); }
        let root_path = fs::canonicalize(root).map_err(|_| -1)?;
        let root_fd = std::sync::Arc::new(open_part(AT_FDCWD, root_path.as_os_str(), O_DIRECTORY).map_err(|_| -1)?);
        let target = fs::canonicalize(root_path.join(if search.is_empty() { "." } else { search })).map_err(|_| -1)?;
        let rel = target.strip_prefix(&root_path).map_err(|_| -1)?.to_path_buf();
        let glob = FastGlob::new(glob)?;
        let mut walker = Walker { root_path: &root_path, root: root_fd.clone(), glob, stack: Vec::new(), pending: Vec::new().into_iter(), unsupported: false };
        if target.is_file() {
            let name = target.file_name().and_then(|n| n.to_str()).ok_or(1)?;
            let text = rel.to_str().ok_or(1)?;
            if !name.is_ascii() || !text.is_ascii() { return Err(1); }
            if walker.glob.matches(name, text) {
                walker.pending = vec![Candidate::Descendant { root: root_fd, path: rel.clone(), rel: text.to_owned() }].into_iter();
            }
        } else if target.is_dir() { walker.stack.push((rel, Vec::new())); } else { return Err(-1); }
        let mut files = 0usize;
        let mut matches: Vec<(String, Found)> = Vec::new();
        let mut truncated = false;
        'outer: loop {
            let batch: Vec<_> = std::iter::from_fn(|| walker.next()).take(BATCH).collect();
            if batch.is_empty() { if walker.unsupported { return Err(1); } break; }
            let jobs: Vec<_> = batch.into_iter().map(|c| std::sync::Mutex::new(Some(c))).collect();
            let results: Vec<_> = (0..jobs.len()).map(|_| std::sync::Mutex::new(None)).collect();
            let cursor = AtomicUsize::new(0);
            let count = std::thread::available_parallelism().map_or(1, |n| n.get()).min(4).min(jobs.len());
            std::thread::scope(|scope| {
                for _ in 0..count { scope.spawn(|| loop {
                    let i = cursor.fetch_add(1, Ordering::Relaxed);
                    if i >= jobs.len() { break; }
                    let c = jobs[i].lock().unwrap().take().unwrap();
                    *results[i].lock().unwrap() = Some(scan(c, pattern.as_bytes(), !sensitive, context, max_bytes, max_results));
                }); }
            });
            for result in results {
                let (rel, scanned) = result.into_inner().unwrap().unwrap();
                match scanned {
                    Scan::Skip => {}, Scan::Unsupported => return Err(1), Scan::Data(found) => {
                        files += 1;
                        for entry in found {
                            matches.push((rel.clone(), entry));
                            if matches.len() >= max_results { truncated = true; break 'outer; }
                        }
                    }
                }
            }
            if walker.unsupported { return Err(1); }
        }
        let mut json = format!("{{\"files_searched\":{},\"truncated\":{},\"matches\":[", files, truncated);
        for (i, (path, entry)) in matches.iter().enumerate() {
            if i > 0 { json.push(','); }
            json.push_str("{\"path\":"); push_json_str(&mut json, path);
            json.push_str(&format!(",\"line\":{},\"text\":", entry.line)); push_json_str(&mut json, &entry.text);
            if context > 0 {
                json.push_str(",\"context\":[");
                for (j, line) in entry.context.iter().enumerate() { if j > 0 { json.push(','); } push_json_str(&mut json, line); }
                json.push(']');
            }
            json.push('}');
        }
        json.push_str("]}");
        Ok(json)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn sibling_directories_match_python_stack_dfs_order() {
            let dir = std::env::temp_dir().join(format!("kb-grep-order-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(dir.join("b")).unwrap();
            fs::create_dir_all(dir.join("a")).unwrap();
            fs::write(dir.join("a/match.py"), "needle\n").unwrap();
            fs::write(dir.join("b/match.py"), "needle\n").unwrap();
            let result = unsafe { run(dir.to_str().unwrap(), ".", "needle", "", true, 0, 1, 1024) }.unwrap();
            fs::remove_dir_all(&dir).unwrap();
            assert_eq!(result, "{\"files_searched\":1,\"truncated\":true,\"matches\":[{\"path\":\"b/match.py\",\"line\":1,\"text\":\"needle\"}]}");
        }
    }
}

/// Search literal UTF-8 text beneath a workspace root.
///
/// # Safety
/// Input pointers must address their stated lengths; output pointers must be writable.
#[no_mangle]
pub unsafe extern "C" fn kb_grep_files(root_ptr: *const u8, root_len: usize, search_rel_ptr: *const u8, search_rel_len: usize, pattern_ptr: *const u8, pattern_len: usize, glob_ptr: *const u8, glob_len: usize, case_sensitive: i32, context_lines: usize, max_results: usize, max_read_bytes: usize, out_ptr: *mut *mut u8, out_len: *mut usize, out_cap: *mut usize) -> i32 {
    ffi_guard(-1, || {
        if out_ptr.is_null() || out_len.is_null() || out_cap.is_null() { return -1; }
        unsafe { *out_ptr = std::ptr::null_mut(); *out_len = 0; *out_cap = 0; }
        unsafe fn input<'a>(p: *const u8, n: usize) -> Result<&'a str, i32> {
            if n == 0 { return Ok(""); }
            if p.is_null() || n > isize::MAX as usize { return Err(-1); }
            let bytes = unsafe { std::slice::from_raw_parts(p, n) };
            let s = std::str::from_utf8(bytes).map_err(|_| -1)?;
            if s.contains('\0') { return Err(-1); }
            Ok(s)
        }
        let result = (|| {
            let root = unsafe { input(root_ptr, root_len)? };
            let search = unsafe { input(search_rel_ptr, search_rel_len)? };
            let pattern = unsafe { input(pattern_ptr, pattern_len)? };
            let glob = unsafe { input(glob_ptr, glob_len)? };
            #[cfg(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "x86", target_arch = "aarch64", target_arch = "arm")
            ))]
            { unsafe { linux::run(root, search, pattern, glob, case_sensitive != 0, context_lines.min(5), max_results.min(120), max_read_bytes) } }
            #[cfg(not(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "x86", target_arch = "aarch64", target_arch = "arm")
            )))]
            { let _ = (root, search, pattern, glob, case_sensitive, context_lines, max_results, max_read_bytes); Err(1) }
        })();
        match result { Ok(json) => { unsafe { write_out_buf(json.into_bytes(), out_ptr, out_len, out_cap); } 0 }, Err(status) => status }
    })
}
