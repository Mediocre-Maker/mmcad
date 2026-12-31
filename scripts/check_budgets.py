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


DRAFT07_TYPES = frozenset({"object", "array", "string", "integer", "number", "boolean", "null"})
DRAFT07_BANNED_KEYWORDS = frozenset(
    {
        "$schema",
        "prefixItems",
        "unevaluatedProperties",
        "unevaluatedItems",
        "dependentSchemas",
        "dependentRequired",
        "minContains",
        "maxContains",
        "$defs",
        "$dynamicRef",
        "$dynamicAnchor",
        "$vocabulary",
        "contentSchema",
    }
)
DRAFT07_ALLOWED_KEYWORDS = frozenset(
    {
        "type",
        "description",
        "title",
        "default",
        "enum",
        "const",
        "properties",
        "required",
        "additionalProperties",
        "patternProperties",
        "minProperties",
        "maxProperties",
        "items",
        "additionalItems",
        "minItems",
        "maxItems",
        "uniqueItems",
        "contains",
        "anyOf",
        "oneOf",
        "allOf",
        "not",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "pattern",
        "format",
    }
)


def _matches_json_type(val: object, typ: str) -> bool:
    if typ == "null":
        return val is None
    if typ == "boolean":
        return isinstance(val, bool)
    if typ == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if typ == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if typ == "string":
        return isinstance(val, str)
    if typ == "array":
        return isinstance(val, list)
    if typ == "object":
        return isinstance(val, dict)
    return False


def _validate_draft07_node(node: object, path: str, errors: list[str]) -> None:
    if not isinstance(node, dict):
        errors.append(f"{path}: schema node must be an object")
        return

    for key in sorted(node.keys()):
        if key in DRAFT07_BANNED_KEYWORDS:
            errors.append(f"{path}: banned non-draft-07 keyword '{key}'")
        elif key not in DRAFT07_ALLOWED_KEYWORDS:
            errors.append(f"{path}: unsupported/unlisted keyword '{key}' for strict draft-07")

    node_type = node.get("type")
    if node_type is not None:
        if isinstance(node_type, str):
            if node_type not in DRAFT07_TYPES:
                errors.append(f"{path}: invalid JSON Schema type '{node_type}'")
        elif isinstance(node_type, list):
            if not node_type or not all(isinstance(t, str) and t in DRAFT07_TYPES for t in node_type):
                errors.append(f"{path}: 'type' array must contain valid draft-07 type names")
            elif len(node_type) != len(set(node_type)):
                errors.append(f"{path}: 'type' array contains duplicate entries")
        else:
            errors.append(f"{path}: 'type' must be string or array of strings")

    for num_kw in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"):
        if num_kw in node:
            val = node[num_kw]
            if not isinstance(val, (int, float)) or isinstance(val, bool) or val != val or val in (float("inf"), float("-inf")):
                errors.append(f"{path}: '{num_kw}' must be a finite number in draft-07 (got {val!r})")
            elif num_kw == "multipleOf" and val <= 0:
                errors.append(f"{path}: 'multipleOf' must be strictly positive (got {val!r})")

    for int_kw in ("minItems", "maxItems", "minLength", "maxLength", "minProperties", "maxProperties"):
        if int_kw in node:
            val = node[int_kw]
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                errors.append(f"{path}: '{int_kw}' must be a non-negative integer (got {val!r})")

    if "uniqueItems" in node and not isinstance(node["uniqueItems"], bool):
        errors.append(f"{path}: 'uniqueItems' must be a boolean")

    for str_kw in ("pattern", "format", "title", "description"):
        if str_kw in node and not isinstance(node[str_kw], str):
            errors.append(f"{path}: '{str_kw}' must be a string")

    if "additionalProperties" in node:
        ap = node["additionalProperties"]
        if isinstance(ap, dict):
            _validate_draft07_node(ap, f"{path}.additionalProperties", errors)
        elif not isinstance(ap, bool):
            errors.append(f"{path}: 'additionalProperties' must be a boolean or schema object")

    if "additionalItems" in node:
        ai = node["additionalItems"]
        if isinstance(ai, dict):
            _validate_draft07_node(ai, f"{path}.additionalItems", errors)
        elif not isinstance(ai, bool):
            errors.append(f"{path}: 'additionalItems' must be a boolean or schema object")

    if "not" in node:
        if isinstance(node["not"], dict):
            _validate_draft07_node(node["not"], f"{path}.not", errors)
        else:
            errors.append(f"{path}: 'not' must be a schema object")

    if "contains" in node:
        if node_type != "array":
            errors.append(f"{path}: 'contains' requires 'type': 'array' on the same schema node")
        if isinstance(node["contains"], dict):
            _validate_draft07_node(node["contains"], f"{path}.contains", errors)
        else:
            errors.append(f"{path}: 'contains' must be a schema object")

    if "patternProperties" in node:
        if node_type != "object":
            errors.append(f"{path}: 'patternProperties' requires 'type': 'object' on the same schema node")
        pp = node["patternProperties"]
        if not isinstance(pp, dict):
            errors.append(f"{path}: 'patternProperties' must be an object")
        else:
            for pat, pschema in sorted(pp.items()):
                if not isinstance(pat, str):
                    errors.append(f"{path}: 'patternProperties' keys must be strings")
                _validate_draft07_node(pschema, f"{path}.patternProperties.{pat}", errors)

    if "items" in node:
        items = node["items"]
        if isinstance(items, bool):
            errors.append(f"{path}: boolean 'items' (e.g. items: false) is not allowed for Ajv draft-07")
        elif node_type != "array":
            errors.append(f"{path}: 'items' requires 'type': 'array' on the same schema node")
        if isinstance(items, dict):
            _validate_draft07_node(items, f"{path}.items", errors)
        elif isinstance(items, list):
            for idx, sub in enumerate(items):
                _validate_draft07_node(sub, f"{path}.items[{idx}]", errors)
        elif not isinstance(items, bool):
            errors.append(f"{path}: 'items' must be a schema object or array of schemas")

    if "properties" in node:
        if node_type != "object":
            errors.append(f"{path}: 'properties' requires 'type': 'object' on the same schema node")
        props = node["properties"]
        if not isinstance(props, dict):
            errors.append(f"{path}: 'properties' must be an object")
        else:
            for pname, pschema in sorted(props.items()):
                _validate_draft07_node(pschema, f"{path}.properties.{pname}", errors)

    if "required" in node:
        if node_type != "object":
            errors.append(f"{path}: 'required' requires 'type': 'object' on the same schema node")
        req = node["required"]
        props = node.get("properties") if isinstance(node.get("properties"), dict) else {}
        if not isinstance(req, list) or not all(isinstance(r, str) for r in req):
            errors.append(f"{path}: 'required' must be an array of strings")
        else:
            if len(req) != len(set(req)):
                errors.append(f"{path}: 'required' contains duplicate entries")
            for r in req:
                if r not in props:
                    errors.append(f"{path}: required property '{r}' missing from 'properties'")

    if "enum" in node:
        enum_vals = node["enum"]
        if not isinstance(enum_vals, list) or len(enum_vals) == 0:
            errors.append(f"{path}: 'enum' must be a non-empty array")
        else:
            seen_enum = [json.dumps(v, sort_keys=True) for v in enum_vals]
            if len(seen_enum) != len(set(seen_enum)):
                errors.append(f"{path}: 'enum' contains duplicate entries")
            if isinstance(node_type, str):
                for v in enum_vals:
                    if not _matches_json_type(v, node_type):
                        errors.append(f"{path}: enum value {v!r} does not match type '{node_type}'")

    for comb in ("anyOf", "oneOf", "allOf"):
        if comb in node:
            subs = node[comb]
            if not isinstance(subs, list) or len(subs) == 0:
                errors.append(f"{path}: '{comb}' must be a non-empty array")
            else:
                for idx, sub in enumerate(subs):
                    _validate_draft07_node(sub, f"{path}.{comb}[{idx}]", errors)


def validate_draft07_input_schema(tool_name: str, schema: object) -> list[str]:
    errors: list[str] = []
    if not isinstance(schema, dict):
        return [f"{tool_name}: inputSchema must be an object"]
    if schema.get("type") != "object":
        errors.append(f"{tool_name}: root inputSchema 'type' must be 'object'")
    if not isinstance(schema.get("properties"), dict):
        errors.append(f"{tool_name}: root inputSchema 'properties' must be an object")
    _validate_draft07_node(schema, f"{tool_name}.inputSchema", errors)
    return errors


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

    for tool in rust_tools:
        tname = tool.get("name", "<unknown>") if isinstance(tool, dict) else "<invalid>"
        errors.extend(validate_draft07_input_schema(tname, tool.get("inputSchema") if isinstance(tool, dict) else None))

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
