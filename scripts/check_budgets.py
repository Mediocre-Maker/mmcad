#!/usr/bin/env python3
"""Binary size and MCP tools/list token budget gates for mmcad."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MAX_STRIPPED_NATIVE_AARCH64_BYTES = 3_500_000
MAX_STRIPPED_NATIVE_X86_64_BYTES = 4_000_000
MAX_STRIPPED_NATIVE_FALLBACK_BYTES = 4_000_000
MAX_WASM_GZIP_BYTES = 600_000
EXPECTED_MCP_TOOLS = 4
MAX_MCP_TOKENS = 800


def default_native_ceiling(arch: str | None = None) -> int:
    norm = (arch if arch is not None else platform.machine()).strip().lower()
    if norm in ("aarch64", "arm64"):
        return MAX_STRIPPED_NATIVE_AARCH64_BYTES
    if norm in ("x86_64", "amd64"):
        return MAX_STRIPPED_NATIVE_X86_64_BYTES
    return MAX_STRIPPED_NATIVE_FALLBACK_BYTES


MAX_STRIPPED_NATIVE_BYTES = default_native_ceiling()


def ensure_tiktoken() -> None:
    """Ensure tiktoken is importable, auto-re-execing through uv if available."""
    try:
        import tiktoken  # noqa: F401
        return
    except ImportError:
        pass
    if os.environ.get("MMCAD_UV_REEXEC") == "1":
        print("FAIL: tiktoken is not installed and uv fallback failed", file=sys.stderr)
        raise SystemExit(1)
    uv = shutil.which("uv")
    if uv is None:
        print("FAIL: tiktoken is required (pip install tiktoken)", file=sys.stderr)
        raise SystemExit(1)
    env = os.environ.copy()
    env["MMCAD_UV_REEXEC"] = "1"
    for extra in (["--offline"], []):
        cmd = [uv, "run", *extra, "--with", "tiktoken", "python3", sys.argv[0], *sys.argv[1:]]
        proc = subprocess.run(cmd, env=env)
        if proc.returncode == 0:
            raise SystemExit(0)
        # If offline failed only because cache is missing, retry without --offline;
        # otherwise propagate the gate failure immediately.
        if extra == ["--offline"]:
            probe = subprocess.run(
                [uv, "run", "--offline", "--with", "tiktoken", "python3", "-c", "import tiktoken"],
                capture_output=True,
            )
            if probe.returncode == 0:
                raise SystemExit(proc.returncode)
            continue
        raise SystemExit(proc.returncode)


def strip_binary_size(binary_path: Path) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        copy_path = Path(tmp) / binary_path.name
        shutil.copy2(binary_path, copy_path)
        subprocess.run(["strip", str(copy_path)], check=True)
        return copy_path.stat().st_size


def check_native_budget(
    stripped_bytes: int,
    max_bytes: int | None = None,
    arch: str | None = None,
) -> list[str]:
    resolved_arch = arch if arch is not None else platform.machine()
    ceiling = default_native_ceiling(resolved_arch) if max_bytes is None else max_bytes
    if stripped_bytes > ceiling:
        return [
            f"stripped native mmcad binary ({resolved_arch}) {stripped_bytes} B exceeds ceiling {ceiling} B "
            f"(+{stripped_bytes - ceiling} B)"
        ]
    return []


def check_wasm_budget(
    gzip_bytes: int, max_bytes: int = MAX_WASM_GZIP_BYTES
) -> list[str]:
    if gzip_bytes > max_bytes:
        return [
            f"gzipped mmcad-wasm {gzip_bytes} B exceeds ceiling {max_bytes} B "
            f"(+{gzip_bytes - max_bytes} B)"
        ]
    return []


def _query_tools_list(cmd: list[str], cwd: Path) -> tuple[list[dict], str]:
    req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}) + "\n"
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        input=req,
        text=True,
        capture_output=True,
        check=True,
    )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        raise RuntimeError(f"expected 1 JSON-RPC line from {cmd}, got {len(lines)}")
    payload = json.loads(lines[0])
    tools = payload["result"]["tools"]
    return tools, lines[0]


def check_mcp_budget(
    rust_tools: list[dict],
    rust_wire: str,
    js_tools: list[dict],
    js_wire: str,
    encoding,
    expected_tools: int = EXPECTED_MCP_TOOLS,
    max_tokens: int = MAX_MCP_TOKENS,
) -> tuple[list[str], dict[str, int]]:
    errors: list[str] = []
    if len(rust_tools) != expected_tools:
        errors.append(f"Rust MCP tool count {len(rust_tools)} != expected {expected_tools}")
    if len(js_tools) != expected_tools:
        errors.append(f"JS MCP tool count {len(js_tools)} != expected {expected_tools}")

    rust_compact = json.dumps(rust_tools, separators=(",", ":"))
    js_compact = json.dumps(js_tools, separators=(",", ":"))
    rust_spaced = json.dumps(rust_tools)
    js_spaced = json.dumps(js_tools)

    if rust_tools != js_tools:
        errors.append("Rust and JS MCP tools/list schemas differ")
    if rust_wire != js_wire:
        errors.append("Rust and JS MCP tools/list JSON-RPC wire lines differ")

    tok_compact = len(encoding.encode(rust_compact))
    tok_wire = len(encoding.encode(rust_wire))
    tok_spaced = len(encoding.encode(rust_spaced))
    js_tok_compact = len(encoding.encode(js_compact))
    js_tok_wire = len(encoding.encode(js_wire))
    js_tok_spaced = len(encoding.encode(js_spaced))

    for label, count in (
        ("rust compact", tok_compact),
        ("rust wire", tok_wire),
        ("rust spaced", tok_spaced),
        ("js compact", js_tok_compact),
        ("js wire", js_tok_wire),
        ("js spaced", js_tok_spaced),
    ):
        if count >= max_tokens:
            errors.append(f"MCP tools/list {label} tokens {count} must be < {max_tokens}")

    metrics = {
        "rust_tools": len(rust_tools),
        "js_tools": len(js_tools),
        "compact_tokens": tok_compact,
        "compact_bytes": len(rust_compact.encode("utf-8")),
        "wire_tokens": tok_wire,
        "wire_bytes": len(rust_wire.encode("utf-8")),
        "spaced_tokens": tok_spaced,
        "spaced_bytes": len(rust_spaced.encode("utf-8")),
    }
    return errors, metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Binary size and MCP token budget gates for mmcad.")
    parser.add_argument(
        "--max-native-bytes",
        type=int,
        default=None,
        help="Explicit ceiling for stripped native mmcad binary bytes (overrides arch default).",
    )
    args = parser.parse_args()

    ensure_tiktoken()
    import tiktoken

    arch = platform.machine()
    native_ceiling = (
        args.max_native_bytes if args.max_native_bytes is not None else default_native_ceiling(arch)
    )

    repo_root = Path(__file__).resolve().parent.parent
    mmcad_bin = repo_root / "target" / "release" / "mmcad"
    mcp_bin = repo_root / "target" / "release" / "mmcad-mcp"
    wasm_path = repo_root / "wasm" / "mmcad.wasm"
    target_wasm = (
        repo_root / "target" / "wasm32-unknown-unknown" / "wasm-release" / "mmcad_wasm.wasm"
    )
    js_mcp = repo_root / "bin" / "mmcad-mcp.mjs"

    errors: list[str] = []

    if not mmcad_bin.exists():
        errors.append(f"missing native binary: {mmcad_bin}")
        unstripped_native = 0
        stripped_native = 0
    else:
        unstripped_native = mmcad_bin.stat().st_size
        stripped_native = strip_binary_size(mmcad_bin)
        errors.extend(check_native_budget(stripped_native, max_bytes=native_ceiling, arch=arch))

    if not wasm_path.exists():
        errors.append(f"missing WASM bundle: {wasm_path}")
        wasm_raw = 0
        wasm_gzip = 0
    else:
        raw_bytes = wasm_path.read_bytes()
        if target_wasm.exists() and target_wasm.read_bytes() != raw_bytes:
            errors.append(
                "wasm/mmcad.wasm differs from target/wasm32-unknown-unknown/wasm-release/mmcad_wasm.wasm"
            )
        wasm_raw = len(raw_bytes)
        wasm_gzip = len(gzip.compress(raw_bytes, compresslevel=9, mtime=0))
        errors.extend(check_wasm_budget(wasm_gzip))

    enc = tiktoken.get_encoding("o200k_base")
    mcp_metrics: dict[str, int] = {}
    if not mcp_bin.exists():
        errors.append(f"missing MCP binary: {mcp_bin}")
    else:
        rust_tools, rust_wire = _query_tools_list([str(mcp_bin)], repo_root)
        js_tools, js_wire = _query_tools_list(["node", str(js_mcp)], repo_root)
        mcp_errors, mcp_metrics = check_mcp_budget(rust_tools, rust_wire, js_tools, js_wire, enc)
        errors.extend(mcp_errors)

    if errors:
        print("FAIL budget gate:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"PASS budget gate: "
        f"arch={arch} "
        f"native_stripped={stripped_native}/{native_ceiling}B "
        f"(unstripped={unstripped_native}B) "
        f"wasm_gzip={wasm_gzip}/{MAX_WASM_GZIP_BYTES}B (raw={wasm_raw}B) "
        f"mcp_tools={mcp_metrics['rust_tools']} "
        f"mcp_o200k(compact={mcp_metrics['compact_tokens']}, "
        f"wire={mcp_metrics['wire_tokens']}, "
        f"spaced={mcp_metrics['spaced_tokens']})<{MAX_MCP_TOKENS} "
        f"parity=exact"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
