//! Native-only filesystem sandbox path containment helpers (`+0 B` in WASM).

use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

const MAX_SYMLINK_DEPTH: usize = 32;

/// Canonicalize an existing directory, failing closed if missing, unresolvable, or not a directory.
pub fn canonicalize_existing_dir(raw: &str, label: &str) -> Result<PathBuf, String> {
    if raw.trim().is_empty() {
        return Err(format!("{label} path must not be empty"));
    }
    if raw.contains('\0') {
        return Err(format!("{label} path must not contain NUL bytes"));
    }
    let p = Path::new(raw);
    let meta = std::fs::metadata(p).map_err(|e| format!("{label} '{raw}' is unavailable: {e}"))?;
    if !meta.is_dir() {
        return Err(format!("{label} '{raw}' is not a directory"));
    }
    std::fs::canonicalize(p).map_err(|e| format!("{label} '{raw}' cannot be resolved: {e}"))
}

fn resolve_abs_components(
    canon_root: &Path,
    abs_path: &Path,
    raw: &str,
    depth: usize,
    on_root_spine: bool,
) -> Result<(PathBuf, bool), String> {
    if depth > MAX_SYMLINK_DEPTH {
        return Err(format!(
            "sandbox violation: symlink depth limit ({MAX_SYMLINK_DEPTH}) exceeded for '{raw}'"
        ));
    }

    let mut cur = PathBuf::new();
    let mut in_nonexistent = false;
    let mut entered_root = false;

    for comp in abs_path.components() {
        match comp {
            Component::Prefix(pref) => {
                cur.push(pref.as_os_str());
            }
            Component::RootDir => {
                cur.push(comp.as_os_str());
                if cur.starts_with(canon_root) {
                    entered_root = true;
                }
            }
            Component::CurDir => {}
            Component::ParentDir => {
                if in_nonexistent {
                    return Err(format!(
                        "sandbox violation: '..' traversal after non-existent path component in '{raw}'"
                    ));
                }
                cur.push("..");
                cur = std::fs::canonicalize(&cur).map_err(|e| {
                    format!("sandbox violation: cannot resolve '..' in '{raw}': {e}")
                })?;
                if cur.starts_with(canon_root) {
                    entered_root = true;
                } else if entered_root || (on_root_spine && !canon_root.starts_with(&cur)) {
                    let kind = if on_root_spine { "symlink in " } else { "path " };
                    return Err(format!(
                        "sandbox violation: {kind}'{raw}' escapes allowed directory '{}'",
                        canon_root.display()
                    ));
                }
            }
            Component::Normal(seg) => {
                if in_nonexistent {
                    cur.push(seg);
                    continue;
                }
                let next = cur.join(seg);
                match std::fs::symlink_metadata(&next) {
                    Ok(lmeta) if lmeta.file_type().is_symlink() => {
                        let target = std::fs::read_link(&next).map_err(|e| {
                            format!("sandbox violation: cannot read symlink in '{raw}': {e}")
                        })?;
                        let target_abs = if target.is_absolute() {
                            target
                        } else {
                            cur.join(target)
                        };
                        let child_on_spine = entered_root || on_root_spine;
                        let (resolved_target, target_missing) = resolve_abs_components(
                            canon_root,
                            &target_abs,
                            raw,
                            depth + 1,
                            child_on_spine,
                        )?;
                        let is_strict_os_ancestor = cfg!(target_os = "macos")
                            && next.parent() == Some(Path::new("/"))
                            && matches!(seg.to_str(), Some("tmp" | "var" | "etc"))
                            && canon_root.starts_with(&resolved_target)
                            && !resolved_target.starts_with(canon_root)
                            && !cur.starts_with(&resolved_target);
                        if (entered_root && !resolved_target.starts_with(canon_root))
                            || (child_on_spine
                                && !cur.starts_with(canon_root)
                                && !is_strict_os_ancestor)
                        {
                            return Err(format!(
                                "sandbox violation: symlink in '{raw}' escapes allowed directory '{}'",
                                canon_root.display()
                            ));
                        }
                        cur = resolved_target;
                        in_nonexistent = target_missing;
                        if cur.starts_with(canon_root) {
                            entered_root = true;
                        }
                    }
                    Ok(_) => {
                        cur = std::fs::canonicalize(&next).map_err(|e| {
                            format!("sandbox violation: cannot resolve path '{raw}': {e}")
                        })?;
                        if cur.starts_with(canon_root) {
                            entered_root = true;
                        } else if entered_root || (on_root_spine && !canon_root.starts_with(&cur)) {
                            let kind = if on_root_spine { "symlink in " } else { "path " };
                            return Err(format!(
                                "sandbox violation: {kind}'{raw}' escapes allowed directory '{}'",
                                canon_root.display()
                            ));
                        }
                    }
                    Err(e) if e.kind() == ErrorKind::NotFound => {
                        in_nonexistent = true;
                        cur.push(seg);
                    }
                    Err(e) => {
                        return Err(format!(
                            "sandbox violation: cannot inspect path '{raw}': {e}"
                        ));
                    }
                }
            }
        }
    }

    Ok((cur, in_nonexistent))
}

fn check_confined_candidate(
    canon_root: &Path,
    abs_path: &Path,
    raw: &str,
    allow_nonexistent: bool,
    reject_root_itself: bool,
) -> Result<(PathBuf, bool), String> {
    let (resolved, missing) = resolve_abs_components(canon_root, abs_path, raw, 0, false)?;
    if !resolved.starts_with(canon_root) {
        return Err(format!(
            "sandbox violation: path '{raw}' escapes allowed directory '{}'",
            canon_root.display()
        ));
    }
    if reject_root_itself && resolved == canon_root {
        return Err(format!(
            "sandbox violation: path '{raw}' refers to allowed root directory '{}', expected file path",
            canon_root.display()
        ));
    }
    if !allow_nonexistent && missing {
        return Err(format!("read {raw}: No such file or directory"));
    }
    Ok((resolved, missing))
}

/// Resolve `raw` and verify strict component-level containment inside `canon_root`.
///
/// - Rejects empty/whitespace paths, NUL bytes, `..` escapes (including after non-existent
///   segments), intermediate/leaf symlink escapes (including broken symlinks), and
///   string-prefix spoofing (uses `Path::starts_with`, never string prefixes).
/// - When `allow_cwd_relative` is `true` (CLI `--allow-import-dir`), relative paths are
///   checked against the current working directory first, falling back to `canon_root`.
/// - When `allow_cwd_relative` is `false` (MCP `--root`), relative paths anchor strictly
///   to `canon_root`.
pub fn resolve_confined_path(
    canon_root: &Path,
    raw: &str,
    allow_nonexistent: bool,
    allow_cwd_relative: bool,
    reject_root_itself: bool,
) -> Result<PathBuf, String> {
    if raw.trim().is_empty() {
        return Err("path must not be empty".into());
    }
    if raw.contains('\0') {
        return Err("path must not contain NUL bytes".into());
    }
    let p = Path::new(raw);
    if p.is_absolute() {
        return check_confined_candidate(
            canon_root,
            p,
            raw,
            allow_nonexistent,
            reject_root_itself,
        )
        .map(|(resolved, _)| resolved);
    }

    if allow_cwd_relative {
        let mut cwd_err: Option<String> = None;
        if let Ok(cwd) = std::env::current_dir() {
            let cwd_cand = cwd.join(p);
            match check_confined_candidate(
                canon_root,
                &cwd_cand,
                raw,
                allow_nonexistent,
                reject_root_itself,
            ) {
                Ok((resolved, _)) => return Ok(resolved),
                Err(e) => {
                    if !e.contains("No such file or directory") {
                        cwd_err = Some(e);
                    }
                }
            }
        }
        let root_cand = canon_root.join(p);
        match check_confined_candidate(
            canon_root,
            &root_cand,
            raw,
            allow_nonexistent,
            reject_root_itself,
        ) {
            Ok((resolved, _)) => return Ok(resolved),
            Err(root_err) => {
                if root_err.contains("No such file or directory") {
                    return Err(root_err);
                }
                if let Some(ce) = cwd_err {
                    return Err(ce);
                }
                return Err(root_err);
            }
        }
    }

    let root_cand = canon_root.join(p);
    check_confined_candidate(
        canon_root,
        &root_cand,
        raw,
        allow_nonexistent,
        reject_root_itself,
    )
    .map(|(resolved, _)| resolved)
}
