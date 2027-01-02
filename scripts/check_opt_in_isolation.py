#!/usr/bin/env python3
"""Issue #15 opt-in crate isolation and +0 B / +0 tok proof gate."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

EXPECTED_DEFAULT_MEMBERS = frozenset(
    {
        "mmcad-ir",
        "mmcad-core",
        "mmcad-lang",
        "mmcad-cli",
        "mmcad-mcp",
        "mmcad-wasm",
    }
)
OPT_IN_CRATES = frozenset(
    {
        "mmcad-model",
        "mmcad-mesh",
        "mmcad-rig",
        "mmcad-mech",
        "mmcad-render",
        "mmcad-server",
    }
)
OPT_IN_FEATURES = frozenset({"inflate", "compare", "shade", "mmcad-model"})
# Hyphenated names appear in opt-in crate error strings; underscored names omit
# `mmcad_mesh` because `mmcad-core` emits `"mmcad_mesh"` as its default 3MF object name.
OPT_IN_WASM_MARKERS = tuple(
    marker.encode("utf-8")
    for name in sorted(OPT_IN_CRATES)
    for marker in (
        name,
        f"crates/{name}/",
        f"{name.replace('-', '_')}::",
        *((name.replace("-", "_"),) if name != "mmcad-mesh" else ()),
    )
)

_TREE_CRATE_RE = re.compile(r"^([A-Za-z0-9_-]+)\s+v[0-9]")
_TREE_FEATURE_RE = re.compile(r'^([A-Za-z0-9_-]+)\s+feature\s+"([^"]+)"')


def check_workspace_boundaries(
    metadata: dict,
    expected_default: frozenset[str] = EXPECTED_DEFAULT_MEMBERS,
    opt_in_crates: frozenset[str] = OPT_IN_CRATES,
) -> list[str]:
    errors: list[str] = []
    pkg_by_id = {p["id"]: p for p in metadata.get("packages", [])}
    ws_members = {pkg_by_id[mid]["name"] for mid in metadata.get("workspace_members", []) if mid in pkg_by_id}
    default_members = {
        pkg_by_id[mid]["name"]
        for mid in metadata.get("workspace_default_members", [])
        if mid in pkg_by_id
    }

    if default_members != expected_default:
        errors.append(
            f"default-members mismatch: got {sorted(default_members)}, expected {sorted(expected_default)}"
        )

    missing_opt_in = sorted(opt_in_crates - ws_members)
    if missing_opt_in:
        errors.append(f"missing opt-in workspace members: {missing_opt_in}")

    leaked_defaults = sorted(opt_in_crates & default_members)
    if leaked_defaults:
        errors.append(f"opt-in crates must not be in default-members: {leaked_defaults}")

    ir_pkgs = [p for p in metadata.get("packages", []) if p.get("name") == "mmcad-ir" and p.get("source") is None]
    if len(ir_pkgs) != 1:
        errors.append(f"expected exactly 1 workspace mmcad-ir crate, found {len(ir_pkgs)}")
    else:
        ext_deps = [
            d["name"]
            for d in ir_pkgs[0].get("dependencies", [])
            if d.get("kind") in (None, "normal") and d.get("source") is not None
        ]
        # Also catch workspace-external deps that carry no source field by checking workspace names.
        for d in ir_pkgs[0].get("dependencies", []):
            if d.get("kind") in (None, "normal") and d.get("name") not in ws_members:
                if d["name"] not in ext_deps:
                    ext_deps.append(d["name"])
        if ext_deps:
            errors.append(f"mmcad-ir must have 0 external runtime deps, found: {sorted(ext_deps)}")

    return errors


def check_tree_output(
    core_pkg: str,
    tree_stdout: str,
    opt_in_crates: frozenset[str] = OPT_IN_CRATES,
) -> list[str]:
    errors: list[str] = []
    found: set[str] = set()
    for raw_line in tree_stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _TREE_CRATE_RE.match(line)
        if not match:
            continue
        crate_name = match.group(1)
        if crate_name in opt_in_crates:
            found.add(crate_name)
    if found:
        errors.append(
            f"core crate '{core_pkg}' depends on opt-in crate(s): {sorted(found)}"
        )
    return errors


def check_feature_tree_output(
    label: str,
    tree_stdout: str,
    opt_in_crates: frozenset[str] = OPT_IN_CRATES,
    opt_in_features: frozenset[str] = OPT_IN_FEATURES,
) -> list[str]:
    errors: list[str] = []
    bad_crates: set[str] = set()
    bad_features: set[str] = set()
    for raw_line in tree_stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        crate_m = _TREE_CRATE_RE.match(line)
        if crate_m and crate_m.group(1) in opt_in_crates:
            bad_crates.add(crate_m.group(1))
        feat_m = _TREE_FEATURE_RE.match(line)
        if feat_m:
            crate_name, feat_name = feat_m.group(1), feat_m.group(2)
            if crate_name in opt_in_crates:
                bad_crates.add(crate_name)
            if feat_name in opt_in_features:
                bad_features.add(f"{crate_name}/{feat_name}")
    if bad_crates:
        errors.append(
            f"feature tree '{label}' pulled opt-in crate(s): {sorted(bad_crates)}"
        )
    if bad_features:
        errors.append(
            f"feature tree '{label}' enabled opt-in feature(s): {sorted(bad_features)}"
        )
    return errors


def check_binary_markers(
    label: str, data: bytes, markers: tuple[bytes, ...] = OPT_IN_WASM_MARKERS
) -> list[str]:
    leaked = [m.decode("utf-8") for m in markers if m in data]
    if leaked:
        return [f"opt-in crate marker(s) found in {label}: {leaked}"]
    return []


def check_binary_deltas(
    default_native_stripped: int,
    core_native_stripped: int,
    default_wasm_raw: int,
    core_wasm_raw: int,
    default_wasm_gzip: int,
    core_wasm_gzip: int,
    default_mcp_wire: bytes,
    core_mcp_wire: bytes,
) -> list[str]:
    errors: list[str] = []
    if default_native_stripped != core_native_stripped:
        errors.append(
            f"native stripped delta is {default_native_stripped - core_native_stripped:+d} B "
            f"(default={default_native_stripped}, core={core_native_stripped})"
        )
    if default_wasm_raw != core_wasm_raw:
        errors.append(
            f"wasm raw delta is {default_wasm_raw - core_wasm_raw:+d} B "
            f"(default={default_wasm_raw}, core={core_wasm_raw})"
        )
    if default_wasm_gzip != core_wasm_gzip:
        errors.append(
            f"wasm gzip delta is {default_wasm_gzip - core_wasm_gzip:+d} B "
            f"(default={default_wasm_gzip}, core={core_wasm_gzip})"
        )
    if default_mcp_wire != core_mcp_wire:
        errors.append(
            f"mcp tools/list wire mismatch: default={len(default_mcp_wire)} B vs core={len(core_mcp_wire)} B"
        )
    return errors


def strip_size(binary_path: Path) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        copy_path = Path(tmp) / binary_path.name
        shutil.copy2(binary_path, copy_path)
        subprocess.run(["strip", str(copy_path)], check=True)
        return copy_path.stat().st_size


def mcp_tools_list_wire(binary_path: Path) -> bytes:
    req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}) + "\n"
    proc = subprocess.run(
        [str(binary_path)],
        input=req.encode("utf-8"),
        capture_output=True,
        check=True,
    )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        raise RuntimeError(f"expected 1 JSON-RPC line from {binary_path}, got {len(lines)}")
    return lines[0]


def _run_cargo_tree(repo_root: Path, pkg: str | None, features: bool = False) -> str:
    cmd = ["cargo", "tree", "--locked", "--prefix", "none"]
    if features:
        cmd.extend(["-e", "features"])
    else:
        cmd.extend(["--format", "{p}"])
    if pkg is not None:
        cmd.extend(["-p", pkg])
    if pkg == "mmcad-wasm":
        cmd.extend(["--target", "wasm32-unknown-unknown"])
    proc = subprocess.run(cmd, cwd=repo_root, check=True, capture_output=True, text=True)
    return proc.stdout


def _stripped_bytes(binary_path: Path) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        copy_path = Path(tmp) / binary_path.name
        shutil.copy2(binary_path, copy_path)
        subprocess.run(["strip", str(copy_path)], check=True)
        return copy_path.read_bytes()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-rebuild",
        action="store_true",
        help="Verify metadata, cargo tree edges/features, and binary markers without isolated rebuilds.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    env = os.environ.copy()
    env.setdefault("CARGO_BUILD_JOBS", "4")

    meta_proc = subprocess.run(
        ["cargo", "metadata", "--locked", "--format-version", "1"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    metadata = json.loads(meta_proc.stdout)

    errors: list[str] = []
    errors.extend(check_workspace_boundaries(metadata))

    # Default-members combined feature graph + per-core-crate graphs.
    errors.extend(
        check_feature_tree_output(
            "default-members", _run_cargo_tree(repo_root, None, features=True)
        )
    )
    for pkg in sorted(EXPECTED_DEFAULT_MEMBERS):
        errors.extend(check_tree_output(pkg, _run_cargo_tree(repo_root, pkg)))
        if pkg in ("mmcad-ir", "mmcad-cli", "mmcad-mcp", "mmcad-wasm"):
            errors.extend(
                check_feature_tree_output(
                    pkg, _run_cargo_tree(repo_root, pkg, features=True)
                )
            )

    wasm_path = repo_root / "wasm" / "mmcad.wasm"
    mmcad_bin = repo_root / "target" / "release" / "mmcad"
    mcp_bin = repo_root / "target" / "release" / "mmcad-mcp"

    wasm_raw_bytes = b""
    if not wasm_path.exists():
        errors.append(f"missing WASM bundle: {wasm_path}")
    else:
        wasm_raw_bytes = wasm_path.read_bytes()
        errors.extend(check_binary_markers("wasm/mmcad.wasm", wasm_raw_bytes))
        target_wasm = (
            repo_root / "target" / "wasm32-unknown-unknown" / "wasm-release" / "mmcad_wasm.wasm"
        )
        if target_wasm.exists() and target_wasm.read_bytes() != wasm_raw_bytes:
            errors.append(
                "wasm/mmcad.wasm differs from target/wasm32-unknown-unknown/wasm-release/mmcad_wasm.wasm"
            )

    if mmcad_bin.exists():
        errors.extend(check_binary_markers("stripped target/release/mmcad", _stripped_bytes(mmcad_bin)))
    if mcp_bin.exists():
        errors.extend(check_binary_markers("stripped target/release/mmcad-mcp", _stripped_bytes(mcp_bin)))

    delta_summary = "rebuild=skipped"
    if not args.skip_rebuild and wasm_raw_bytes:
        subprocess.run(
            ["cargo", "build", "--release", "--locked"],
            cwd=repo_root,
            env=env,
            check=True,
        )
        default_native_stripped = strip_size(mmcad_bin)
        default_mcp_wire = mcp_tools_list_wire(mcp_bin)
        default_wasm_raw = len(wasm_raw_bytes)
        default_wasm_gzip = len(gzip.compress(wasm_raw_bytes, compresslevel=9, mtime=0))

        # Genuine isolated core-only build into a fresh temporary target directory.
        with tempfile.TemporaryDirectory(prefix="mmcad_iso_") as iso_target:
            iso_target_path = Path(iso_target)
            subprocess.run(
                [
                    "cargo",
                    "build",
                    "--release",
                    "--locked",
                    "--no-default-features",
                    "-p",
                    "mmcad-cli",
                    "-p",
                    "mmcad-mcp",
                    "--target-dir",
                    iso_target,
                ],
                cwd=repo_root,
                env=env,
                check=True,
            )
            wasm_env = env.copy()
            home_dir = os.environ.get("HOME", "")
            if home_dir:
                wasm_env["RUSTFLAGS"] = f"--remap-path-prefix={home_dir}=/home"
            subprocess.run(
                [
                    "cargo",
                    "build",
                    "--locked",
                    "--profile",
                    "wasm-release",
                    "--target",
                    "wasm32-unknown-unknown",
                    "--no-default-features",
                    "-p",
                    "mmcad-wasm",
                    "--target-dir",
                    iso_target,
                ],
                cwd=repo_root,
                env=wasm_env,
                check=True,
            )
            core_mmcad_bin = iso_target_path / "release" / "mmcad"
            core_mcp_bin = iso_target_path / "release" / "mmcad-mcp"
            core_wasm_bin = (
                iso_target_path / "wasm32-unknown-unknown" / "wasm-release" / "mmcad_wasm.wasm"
            )
            core_native_stripped = strip_size(core_mmcad_bin)
            core_mcp_wire = mcp_tools_list_wire(core_mcp_bin)
            core_wasm_bytes = core_wasm_bin.read_bytes()
            core_wasm_raw = len(core_wasm_bytes)
            core_wasm_gzip = len(gzip.compress(core_wasm_bytes, compresslevel=9, mtime=0))

        errors.extend(
            check_binary_deltas(
                default_native_stripped=default_native_stripped,
                core_native_stripped=core_native_stripped,
                default_wasm_raw=default_wasm_raw,
                core_wasm_raw=core_wasm_raw,
                default_wasm_gzip=default_wasm_gzip,
                core_wasm_gzip=core_wasm_gzip,
                default_mcp_wire=default_mcp_wire,
                core_mcp_wire=core_mcp_wire,
            )
        )
        delta_summary = (
            f"native_delta={default_native_stripped - core_native_stripped:+d}B "
            f"wasm_raw_delta={default_wasm_raw - core_wasm_raw:+d}B "
            f"wasm_gz_delta={default_wasm_gzip - core_wasm_gzip:+d}B "
            f"mcp_wire_delta={len(default_mcp_wire) - len(core_mcp_wire):+d}B"
        )

    if errors:
        print("FAIL opt-in isolation gate:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"PASS opt-in isolation gate: core_edges_to_opt_in=0 opt_in_features=0 ir_ext_deps=0 "
        f"opt_in_excluded={len(OPT_IN_CRATES)} {delta_summary}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
