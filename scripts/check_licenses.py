#!/usr/bin/env python3
"""Permissive-only SPDX license whitelist gate for mmcad."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ALLOWED_SPDX = frozenset(
    {
        "MIT",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "Zlib",
        "Unlicense",
        "Unicode-3.0",
        "CC0-1.0",
    }
)
MAX_EXTERNAL_CRATES = 14

_TOKEN_RE = re.compile(r"\s*([()]|[A-Za-z0-9.\-+]+)")
_OPERATORS = frozenset({"OR", "AND", "WITH"})


def _tokenize_spdx(expr: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    length = len(expr)
    while pos < length:
        if expr[pos].isspace():
            pos += 1
            continue
        match = _TOKEN_RE.match(expr, pos)
        if not match:
            raise ValueError(f"unexpected character {expr[pos]!r} at offset {pos}")
        tokens.append(match.group(1))
        pos = match.end()
    return tokens


def evaluate_spdx_expression(
    expr: str | None, allowed: frozenset[str] = ALLOWED_SPDX
) -> tuple[bool, str]:
    """Parse and evaluate an SPDX expression strictly against the whitelist."""
    if not isinstance(expr, str) or not expr.strip():
        return False, "missing or empty SPDX license expression"
    try:
        tokens = _tokenize_spdx(expr)
    except ValueError as exc:
        return False, f"invalid SPDX syntax in {expr!r}: {exc}"
    if not tokens:
        return False, "empty SPDX license expression"

    idx = 0

    def peek() -> str | None:
        return tokens[idx] if idx < len(tokens) else None

    def consume() -> str:
        nonlocal idx
        tok = tokens[idx]
        idx += 1
        return tok

    def parse_or() -> tuple[bool, list[str]]:
        ok, reasons = parse_and()
        while peek() == "OR":
            consume()
            rhs_ok, rhs_reasons = parse_and()
            if ok or rhs_ok:
                ok = True
                reasons = []
            else:
                ok = False
                reasons = reasons + rhs_reasons
        return ok, reasons

    def parse_and() -> tuple[bool, list[str]]:
        ok, reasons = parse_atom()
        while peek() == "AND":
            consume()
            rhs_ok, rhs_reasons = parse_atom()
            ok = ok and rhs_ok
            reasons = reasons + rhs_reasons
        return ok, reasons

    def parse_atom() -> tuple[bool, list[str]]:
        tok = peek()
        if tok is None:
            raise ValueError("unexpected end of SPDX expression")
        if tok == "(":
            consume()
            inner = parse_or()
            if peek() != ")":
                raise ValueError("unbalanced '(' in SPDX expression")
            consume()
            return inner
        if tok == ")" or tok in _OPERATORS:
            raise ValueError(f"unexpected token {tok!r} in SPDX expression")
        lic = consume()
        if peek() == "WITH":
            consume()
            exc_tok = peek()
            if exc_tok is None or exc_tok in ("(", ")") or exc_tok in _OPERATORS:
                raise ValueError("missing exception identifier after WITH")
            exc_id = consume()
            return False, [f"disallowed SPDX WITH exception '{lic} WITH {exc_id}'"]
        if lic in allowed:
            return True, []
        return False, [f"disallowed license '{lic}'"]

    try:
        ok, reasons = parse_or()
        if idx != len(tokens):
            raise ValueError(f"unexpected trailing token {tokens[idx]!r}")
    except ValueError as exc:
        return False, f"invalid SPDX syntax in {expr!r}: {exc}"

    if ok:
        return True, "ok"
    return False, "; ".join(reasons)


def audit_metadata(
    metadata: dict,
    allowed: frozenset[str] = ALLOWED_SPDX,
    max_external: int = MAX_EXTERNAL_CRATES,
) -> list[str]:
    """Validate all workspace and resolved external crate licenses."""
    errors: list[str] = []
    workspace_ids = set(metadata.get("workspace_members", []))
    packages = metadata.get("packages", [])
    external_pkgs: list[dict] = []

    for pkg in sorted(packages, key=lambda p: (p.get("name", ""), p.get("version", ""))):
        name = pkg.get("name", "<unknown>")
        version = pkg.get("version", "<unknown>")
        lic = pkg.get("license")
        is_external = pkg.get("source") is not None
        is_workspace = pkg.get("id") in workspace_ids
        if is_external:
            external_pkgs.append(pkg)
        if not (is_external or is_workspace):
            continue
        ok, reason = evaluate_spdx_expression(lic, allowed=allowed)
        if not ok:
            kind = "external" if is_external else "workspace"
            errors.append(f"{kind} crate {name}@{version}: {reason} (license={lic!r})")

    if len(external_pkgs) > max_external:
        errors.append(
            f"external dependency count {len(external_pkgs)} exceeds max {max_external}"
        )
    return errors


def audit_package_json(pkg_json: dict) -> list[str]:
    """Ensure package.json stays zero-dependency across all dependency sections."""
    errors: list[str] = []
    for section in ("dependencies", "optionalDependencies", "peerDependencies", "devDependencies"):
        deps = pkg_json.get(section)
        if deps is None:
            continue
        if not isinstance(deps, dict):
            errors.append(f"package.json '{section}' must be an object")
        elif deps:
            errors.append(
                f"package.json '{section}' must be empty, found: {sorted(deps.keys())}"
            )
    return errors


def load_cargo_metadata(repo_root: Path) -> dict:
    proc = subprocess.run(
        ["cargo", "metadata", "--locked", "--format-version", "1"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    metadata = load_cargo_metadata(repo_root)
    errors = audit_metadata(metadata)
    pkg_path = repo_root / "package.json"
    if pkg_path.exists():
        pkg_json = json.loads(pkg_path.read_text(encoding="utf-8"))
        errors.extend(audit_package_json(pkg_json))
    external_count = sum(1 for p in metadata["packages"] if p.get("source") is not None)
    workspace_count = len(metadata.get("workspace_members", []))
    if errors:
        print("FAIL license gate:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(
        f"PASS license gate: workspace={workspace_count} external={external_count}/{MAX_EXTERNAL_CRATES} "
        f"npm_deps=0 (all match strict SPDX whitelist)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
