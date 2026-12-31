/**
 * Zero-dependency filesystem sandbox path containment helpers for mmcad CLI & MCP.
 */

import { lstatSync, readlinkSync, realpathSync, statSync } from "node:fs";
import { isAbsolute, join, parse, relative, resolve, sep } from "node:path";

const MAX_SYMLINK_DEPTH = 32;

/**
 * Canonicalize an existing directory, failing closed if missing, unresolvable, or not a directory.
 */
export function canonicalizeExistingDir(raw, label) {
  if (typeof raw !== "string" || !raw.trim()) {
    throw new Error(`${label} path must not be empty`);
  }
  if (raw.includes("\0")) {
    throw new Error(`${label} path must not contain NUL bytes`);
  }
  let st;
  try {
    st = statSync(raw);
  } catch (err) {
    throw new Error(`${label} '${raw}' is unavailable: ${err instanceof Error ? err.message : String(err)}`);
  }
  if (!st.isDirectory()) {
    throw new Error(`${label} '${raw}' is not a directory`);
  }
  try {
    return realpathSync(raw);
  } catch (err) {
    throw new Error(`${label} '${raw}' cannot be resolved: ${err instanceof Error ? err.message : String(err)}`);
  }
}

/**
 * Strict component-level containment check (never string-prefix matching).
 */
export function isInsideRoot(canonRoot, targetPath) {
  const rel = relative(canonRoot, targetPath);
  if (rel === "") return true;
  if (rel === ".." || rel.startsWith("../") || rel.startsWith("..\\") || isAbsolute(rel)) {
    return false;
  }
  return true;
}

function splitAbsComponents(absPath) {
  const parsed = parse(absPath);
  const rest = absPath.slice(parsed.root.length);
  const parts = rest.split(/[\\/]+/).filter((s) => s.length > 0);
  return { root: parsed.root || sep, parts };
}

function resolveAbsComponents(canonRoot, absPath, raw, depth, onRootSpine) {
  if (depth > MAX_SYMLINK_DEPTH) {
    throw new Error(`sandbox violation: symlink depth limit (${MAX_SYMLINK_DEPTH}) exceeded for '${raw}'`);
  }
  const { root, parts } = splitAbsComponents(absPath);
  let cur = root;
  let inNonexistent = false;
  let enteredRoot = isInsideRoot(canonRoot, cur);

  for (const seg of parts) {
    if (seg === ".") continue;
    if (seg === "..") {
      if (inNonexistent) {
        throw new Error(`sandbox violation: '..' traversal after non-existent path component in '${raw}'`);
      }
      const next = join(cur, "..");
      try {
        cur = realpathSync(next);
      } catch (err) {
        throw new Error(`sandbox violation: cannot resolve '..' in '${raw}': ${err instanceof Error ? err.message : String(err)}`);
      }
      if (isInsideRoot(canonRoot, cur)) {
        enteredRoot = true;
      } else if (enteredRoot || (onRootSpine && !isInsideRoot(cur, canonRoot))) {
        const kind = onRootSpine ? "symlink in " : "path ";
        throw new Error(`sandbox violation: ${kind}'${raw}' escapes allowed directory '${canonRoot}'`);
      }
      continue;
    }

    if (inNonexistent) {
      cur = join(cur, seg);
      continue;
    }

    const next = join(cur, seg);
    let lmeta;
    try {
      lmeta = lstatSync(next);
    } catch (err) {
      if (err && err.code === "ENOENT") {
        inNonexistent = true;
        cur = next;
        continue;
      }
      throw new Error(`sandbox violation: cannot inspect path '${raw}': ${err instanceof Error ? err.message : String(err)}`);
    }

    if (lmeta.isSymbolicLink()) {
      let target;
      try {
        target = readlinkSync(next);
      } catch (err) {
        throw new Error(`sandbox violation: cannot read symlink in '${raw}': ${err instanceof Error ? err.message : String(err)}`);
      }
      const targetAbs = isAbsolute(target) ? target : resolve(cur, target);
      const res = resolveAbsComponents(canonRoot, targetAbs, raw, depth + 1, enteredRoot || onRootSpine);
      if (enteredRoot && !isInsideRoot(canonRoot, res.resolved)) {
        throw new Error(`sandbox violation: symlink in '${raw}' escapes allowed directory '${canonRoot}'`);
      }
      cur = res.resolved;
      inNonexistent = res.missing;
      if (isInsideRoot(canonRoot, cur)) {
        enteredRoot = true;
      }
    } else {
      try {
        cur = realpathSync(next);
      } catch (err) {
        throw new Error(`sandbox violation: cannot resolve path '${raw}': ${err instanceof Error ? err.message : String(err)}`);
      }
      if (isInsideRoot(canonRoot, cur)) {
        enteredRoot = true;
      } else if (enteredRoot || (onRootSpine && !isInsideRoot(cur, canonRoot))) {
        const kind = onRootSpine ? "symlink in " : "path ";
        throw new Error(`sandbox violation: ${kind}'${raw}' escapes allowed directory '${canonRoot}'`);
      }
    }
  }

  return { resolved: cur, missing: inNonexistent };
}

function checkConfinedCandidate(canonRoot, absPath, raw, allowNonexistent, rejectRootItself) {
  const { resolved, missing } = resolveAbsComponents(canonRoot, absPath, raw, 0, false);
  if (!isInsideRoot(canonRoot, resolved)) {
    throw new Error(`sandbox violation: path '${raw}' escapes allowed directory '${canonRoot}'`);
  }
  if (rejectRootItself && relative(canonRoot, resolved) === "") {
    throw new Error(`sandbox violation: path '${raw}' refers to allowed root directory '${canonRoot}', expected file path`);
  }
  if (!allowNonexistent && missing) {
    const err = new Error(`read ${raw}: No such file or directory`);
    err.code = "ENOENT";
    throw err;
  }
  return resolved;
}

/**
 * Resolve `raw` and verify strict component-level containment inside `canonRoot`.
 */
export function resolveConfinedPath(
  canonRoot,
  raw,
  { allowNonexistent = false, allowCwdRelative = false, rejectRootItself = true } = {}
) {
  if (typeof raw !== "string" || !raw.trim()) {
    throw new Error("path must not be empty");
  }
  if (raw.includes("\0")) {
    throw new Error("path must not contain NUL bytes");
  }
  if (isAbsolute(raw)) {
    return checkConfinedCandidate(canonRoot, raw, raw, allowNonexistent, rejectRootItself);
  }
  if (allowCwdRelative) {
    let cwdErr = null;
    try {
      const cwdCand = resolve(process.cwd(), raw);
      return checkConfinedCandidate(canonRoot, cwdCand, raw, allowNonexistent, rejectRootItself);
    } catch (err) {
      if (!err || err.code !== "ENOENT") {
        cwdErr = err;
      }
    }
    const rootCand = resolve(canonRoot, raw);
    try {
      return checkConfinedCandidate(canonRoot, rootCand, raw, allowNonexistent, rejectRootItself);
    } catch (rootErr) {
      if (cwdErr) throw cwdErr;
      throw rootErr;
    }
  }
  const rootCand = resolve(canonRoot, raw);
  return checkConfinedCandidate(canonRoot, rootCand, raw, allowNonexistent, rejectRootItself);
}

/**
 * Strip `# ...` comments outside quoted string literals, then extract referenced
 * `load(...)` / `import(...)` string literal arguments in order.
 */
export function extractScriptLoadPaths(src) {
  let stripped = "";
  let quote = null;
  let escaped = false;
  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (quote) {
      stripped += ch;
      if (escaped) {
        escaped = false;
      } else if (ch === "\\") {
        escaped = true;
      } else if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      stripped += ch;
    } else if (ch === "#") {
      while (i < src.length && src[i] !== "\n") i++;
      if (i < src.length) stripped += "\n";
    } else {
      stripped += ch;
    }
  }

  const callRe = /\b(?:load|import)\s*\(([^)]*)\)/g;
  const kwRe = /\b(?:path|file)\s*=\s*(["'])((?:\\.|(?!\1)[^\\])*)\1/;
  const posRe = /^\s*(["'])((?:\\.|(?!\1)[^\\])*)\1/;
  const seen = new Set();
  const out = [];
  let m;
  while ((m = callRe.exec(stripped)) !== null) {
    const args = m[1];
    const match = kwRe.exec(args) || posRe.exec(args);
    if (!match) continue;
    const rawPath = match[2].replace(/\\(.)/g, "$1");
    if (!rawPath || seen.has(rawPath)) continue;
    seen.add(rawPath);
    out.push(rawPath);
  }
  return out;
}
