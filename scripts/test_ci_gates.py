#!/usr/bin/env python3
"""Positive and negative self-tests for mmcad CI gate scripts."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_budgets  # noqa: E402
import check_licenses  # noqa: E402
import check_opt_in_isolation  # noqa: E402


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _test_license_gate() -> None:
    valid_exprs = [
        "MIT",
        "Apache-2.0",
        "MIT OR Apache-2.0",
        "(MIT OR Apache-2.0) AND Unicode-3.0",
        "Unlicense OR MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "Zlib",
        "CC0-1.0",
        "MIT OR GPL-3.0-only",
    ]
    for expr in valid_exprs:
        ok, reason = check_licenses.evaluate_spdx_expression(expr)
        _assert(ok, f"expected valid SPDX {expr!r}, got failure: {reason}")

    invalid_exprs = [
        "GPL-3.0-only",
        "LGPL-2.1-only",
        "AGPL-3.0-or-later",
        "MPL-2.0",
        "MIT AND GPL-2.0-only",
        "Apache-2.0 WITH LLVM-exception",
        "BSL-1.0",
        "",
        None,
        "MIT / Apache-2.0",
        "(MIT OR Apache-2.0",
        "MIT OR",
        "MIT Apache-2.0",
    ]
    for expr in invalid_exprs:
        ok, _ = check_licenses.evaluate_spdx_expression(expr)
        _assert(not ok, f"expected SPDX {expr!r} to FAIL, but it passed")

    base_meta = {
        "workspace_members": ["ws-a"],
        "packages": [
            {"id": "ws-a", "name": "mmcad-ir", "version": "0.4.1", "source": None, "license": "MIT"},
            *[
                {
                    "id": f"ext-{i}",
                    "name": f"dep-{i}",
                    "version": "1.0.0",
                    "source": "registry+https://example.invalid",
                    "license": "MIT",
                }
                for i in range(check_licenses.MAX_EXTERNAL_CRATES)
            ],
        ],
    }
    _assert(not check_licenses.audit_metadata(base_meta), "expected baseline metadata to pass")

    too_many = copy.deepcopy(base_meta)
    too_many["packages"].append(
        {
            "id": "ext-extra",
            "name": "dep-extra",
            "version": "1.0.0",
            "source": "registry+https://example.invalid",
            "license": "MIT",
        }
    )
    errs = check_licenses.audit_metadata(too_many)
    _assert(any("exceeds max" in e for e in errs), f"expected external count error, got {errs}")

    bad_lic = copy.deepcopy(base_meta)
    bad_lic["packages"][1]["license"] = "MIT AND GPL-2.0-only"
    errs = check_licenses.audit_metadata(bad_lic)
    _assert(any("dep-0@1.0.0" in e for e in errs), f"expected license violation, got {errs}")

    missing_lic = copy.deepcopy(base_meta)
    missing_lic["packages"][2]["license"] = None
    errs = check_licenses.audit_metadata(missing_lic)
    _assert(any("dep-1@1.0.0" in e for e in errs), f"expected missing license error, got {errs}")

    _assert(not check_licenses.audit_package_json({"dependencies": {}}), "expected empty npm deps to pass")
    errs = check_licenses.audit_package_json({"dependencies": {"foo": "1.0.0"}})
    _assert(any("dependencies" in e and "foo" in e for e in errs), f"expected npm dep rejection, got {errs}")
    errs = check_licenses.audit_package_json({"optionalDependencies": {"bar": "2.0.0"}})
    _assert(any("optionalDependencies" in e and "bar" in e for e in errs), f"expected optionalDep rejection, got {errs}")


def _test_isolation_gate() -> None:
    defaults = sorted(check_opt_in_isolation.EXPECTED_DEFAULT_MEMBERS)
    opt_ins = sorted(check_opt_in_isolation.OPT_IN_CRATES)
    packages = [
        {"id": n, "name": n, "source": None, "dependencies": []}
        for n in defaults + opt_ins
    ]
    meta = {
        "packages": packages,
        "workspace_members": defaults + opt_ins,
        "workspace_default_members": defaults,
    }
    _assert(
        not check_opt_in_isolation.check_workspace_boundaries(meta),
        "expected clean isolation metadata to pass",
    )

    leaked = copy.deepcopy(meta)
    leaked["workspace_default_members"].append("mmcad-render")
    errs = check_opt_in_isolation.check_workspace_boundaries(leaked)
    _assert(
        any("mmcad-render" in e for e in errs),
        f"expected default-members leak error, got {errs}",
    )

    ir_ext = copy.deepcopy(meta)
    ir_pkg = next(p for p in ir_ext["packages"] if p["name"] == "mmcad-ir")
    ir_pkg["dependencies"].append({"name": "serde", "kind": None})
    errs = check_opt_in_isolation.check_workspace_boundaries(ir_ext)
    _assert(
        any("0 external runtime deps" in e for e in errs),
        f"expected mmcad-ir external dep error, got {errs}",
    )

    _assert(
        not check_opt_in_isolation.check_tree_output(
            "mmcad-cli", "mmcad-cli v0.4.1\nmmcad-core v0.4.1\nmmcad-ir v0.4.1\n"
        ),
        "expected clean cargo tree output to pass",
    )
    errs = check_opt_in_isolation.check_tree_output(
        "mmcad-cli", "mmcad-cli v0.4.1\nmmcad-model v0.4.1\n"
    )
    _assert(
        any("mmcad-model" in e for e in errs),
        f"expected opt-in edge detection, got {errs}",
    )

    _assert(
        not check_opt_in_isolation.check_binary_deltas(100, 100, 50, 50, 20, 20, b"a", b"a"),
        "expected zero deltas to pass",
    )
    errs = check_opt_in_isolation.check_binary_deltas(101, 100, 50, 50, 20, 20, b"a", b"a")
    _assert(any("+1 B" in e for e in errs), f"expected native +1 B error, got {errs}")
    errs = check_opt_in_isolation.check_binary_deltas(100, 100, 50, 50, 21, 20, b"a", b"a")
    _assert(any("wasm gzip" in e for e in errs), f"expected wasm gzip delta error, got {errs}")
    errs = check_opt_in_isolation.check_binary_deltas(100, 100, 50, 50, 20, 20, b"ab", b"a")
    _assert(any("wire mismatch" in e for e in errs), f"expected mcp wire mismatch, got {errs}")

    _assert(
        not check_opt_in_isolation.check_feature_tree_output(
            "mmcad-cli", 'mmcad-cli v0.4.1\nmmcad-core feature "default"\nmmcad-ir v0.4.1\n'
        ),
        "expected clean feature tree to pass",
    )
    errs = check_opt_in_isolation.check_feature_tree_output(
        "mmcad-cli", 'mmcad-core feature "inflate"\nmmcad-cli feature "compare"\n'
    )
    _assert(
        any("mmcad-core/inflate" in e for e in errs) and any("mmcad-cli/compare" in e for e in errs),
        f"expected opt-in feature detection, got {errs}",
    )
    _assert(
        not check_opt_in_isolation.check_binary_markers("clean", b"mmcad_mesh default"),
        "expected 3MF default mmcad_mesh name not to trigger false positive",
    )
    errs = check_opt_in_isolation.check_binary_markers("dirty", b"error from mmcad-model here")
    _assert(any("mmcad-model" in e for e in errs), f"expected hyphenated marker detection, got {errs}")
    errs = check_opt_in_isolation.check_binary_markers("dirty2", b"mmcad-server error")
    _assert(any("mmcad-server" in e for e in errs), f"expected mmcad-server marker detection, got {errs}")


def _test_budget_gate(encoding) -> None:
    _assert(
        check_budgets.default_native_ceiling("aarch64") == 3_500_000,
        "expected aarch64 native ceiling 3500000",
    )
    _assert(
        check_budgets.default_native_ceiling("arm64") == 3_500_000,
        "expected arm64 native ceiling 3500000",
    )
    _assert(
        check_budgets.default_native_ceiling("x86_64") == 4_000_000,
        "expected x86_64 native ceiling 4000000",
    )
    _assert(
        check_budgets.default_native_ceiling("amd64") == 4_000_000,
        "expected amd64 native ceiling 4000000",
    )
    _assert(
        check_budgets.default_native_ceiling("riscv64") == 4_000_000,
        "expected fallback native ceiling 4000000",
    )
    _assert(
        not check_budgets.check_native_budget(3_500_000, arch="aarch64"),
        "expected exact aarch64 ceiling to pass",
    )
    errs = check_budgets.check_native_budget(3_500_001, arch="aarch64")
    _assert(
        any("aarch64" in e and "3500000" in e for e in errs),
        f"expected aarch64 ceiling failure, got {errs}",
    )
    _assert(
        not check_budgets.check_native_budget(4_000_000, arch="x86_64"),
        "expected exact x86_64 ceiling to pass",
    )
    errs = check_budgets.check_native_budget(4_000_001, arch="x86_64")
    _assert(
        any("x86_64" in e and "4000000" in e for e in errs),
        f"expected x86_64 ceiling failure, got {errs}",
    )
    _assert(
        not check_budgets.check_native_budget(3_600_000, max_bytes=3_600_000, arch="aarch64"),
        "expected explicit max_bytes override to pass",
    )
    _assert(
        bool(check_budgets.check_native_budget(3_600_001, max_bytes=3_600_000, arch="aarch64")),
        "expected explicit max_bytes override + 1 to fail",
    )
    _assert(
        not check_budgets.check_wasm_budget(check_budgets.MAX_WASM_GZIP_BYTES),
        "expected exact wasm ceiling to pass",
    )
    _assert(
        bool(check_budgets.check_wasm_budget(check_budgets.MAX_WASM_GZIP_BYTES + 1)),
        "expected wasm ceiling + 1 to fail",
    )

    ok_tools = [
        {"name": f"t{i}", "description": "d", "inputSchema": {"type": "object", "properties": {}}}
        for i in range(check_budgets.EXPECTED_MCP_TOOLS)
    ]
    ok_wire = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"tools": ok_tools}}, separators=(",", ":"))
    errs, _ = check_budgets.check_mcp_budget(ok_tools, ok_wire, ok_tools, ok_wire, encoding)
    _assert(not errs, f"expected clean MCP schema to pass, got {errs}")

    # Draft-07 strict negative checks (2020-12 keywords, items: false, missing type on items/properties)
    bad_cases = [
        ("$schema", {"type": "object", "$schema": "https://json-schema.org/draft/2020-12/schema", "properties": {}}),
        ("items: false", {"type": "object", "properties": {"a": {"type": "array", "items": False}}}),
        ("prefixItems", {"type": "object", "properties": {"a": {"type": "array", "prefixItems": [{"type": "string"}]}}}),
        ("unevaluatedProperties", {"type": "object", "properties": {}, "unevaluatedProperties": False}),
        ("unevaluatedItems", {"type": "object", "properties": {"a": {"type": "array", "unevaluatedItems": False}}}),
        ("dependentSchemas", {"type": "object", "properties": {}, "dependentSchemas": {}}),
        ("minContains", {"type": "object", "properties": {"a": {"type": "array", "minContains": 1}}}),
        ("maxContains", {"type": "object", "properties": {"a": {"type": "array", "maxContains": 2}}}),
        ("$defs", {"type": "object", "properties": {}, "$defs": {}}),
        ("items_without_array_type", {"type": "object", "properties": {"a": {"items": {"type": "string"}}}}),
        ("required_missing_prop", {"type": "object", "properties": {}, "required": ["ghost"]}),
        ("enum_type_mismatch", {"type": "object", "properties": {"a": {"type": "string", "enum": [1]}}}),
        ("draft04_bool_exclusiveMinimum", {"type": "object", "properties": {"n": {"type": "number", "exclusiveMinimum": True}}}),
        ("draft04_bool_exclusiveMaximum", {"type": "object", "properties": {"n": {"type": "number", "exclusiveMaximum": False}}}),
        ("nested_additionalProperties_prefixItems", {"type": "object", "properties": {}, "additionalProperties": {"type": "array", "prefixItems": [{"type": "string"}]}}),
        ("nested_additionalItems_banned", {"type": "object", "properties": {"a": {"type": "array", "items": [{"type": "string"}], "additionalItems": {"type": "array", "items": False}}}}),
        ("nested_not_banned", {"type": "object", "properties": {}, "not": {"unevaluatedProperties": False}}),
        ("nested_contains_banned", {"type": "object", "properties": {"a": {"type": "array", "contains": {"type": "array", "prefixItems": []}}}}),
        ("nested_patternProperties_banned", {"type": "object", "properties": {}, "patternProperties": {"^x-": {"type": "array", "items": False}}}),
        ("duplicate_type_array", {"type": "object", "properties": {"a": {"type": ["string", "string"]}}}),
        ("bad_minItems_negative", {"type": "object", "properties": {"a": {"type": "array", "minItems": -1}}}),
        ("bad_minLength_string", {"type": "object", "properties": {"a": {"type": "string", "minLength": "3"}}}),
        ("bad_minimum_string", {"type": "object", "properties": {"a": {"type": "number", "minimum": "0"}}}),
        ("bad_multipleOf_zero", {"type": "object", "properties": {"a": {"type": "number", "multipleOf": 0}}}),
    ]
    for label, bad_schema in bad_cases:
        derrs = check_budgets.validate_draft07_input_schema("t0", bad_schema)
        _assert(bool(derrs), f"expected Draft-07 validator to reject {label}")

    # Positive check for anyOf array/string/object schema used by fused eval.export
    fused_ok = {
        "type": "object",
        "properties": {
            "export": {
                "anyOf": [
                    {"type": "string"},
                    {"type": "object"},
                    {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "object"}]}},
                ]
            }
        },
    }
    _assert(
        not check_budgets.validate_draft07_input_schema("eval", fused_ok),
        "expected fused eval.export Draft-07 schema to pass",
    )

    # 5th tool must fail.
    five_tools = ok_tools + [{"name": "extra", "description": "d", "inputSchema": {"type": "object", "properties": {}}}]
    five_wire = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"tools": five_tools}}, separators=(",", ":"))
    errs, _ = check_budgets.check_mcp_budget(five_tools, five_wire, five_tools, five_wire, encoding)
    _assert(any("tool count" in e for e in errs), f"expected 5th tool error, got {errs}")

    # Rust/JS mismatch must fail.
    diff_tools = copy.deepcopy(ok_tools)
    diff_tools[0]["description"] = "changed"
    diff_wire = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"tools": diff_tools}}, separators=(",", ":"))
    errs, _ = check_budgets.check_mcp_budget(ok_tools, ok_wire, diff_tools, diff_wire, encoding)
    _assert(any("differ" in e for e in errs), f"expected parity mismatch error, got {errs}")

    # >= 800 tokens must fail.
    bloated_tools = copy.deepcopy(ok_tools)
    bloated_tools[0]["description"] = " word" * 900
    bloated_wire = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "result": {"tools": bloated_tools}}, separators=(",", ":")
    )
    errs, _ = check_budgets.check_mcp_budget(
        bloated_tools, bloated_wire, bloated_tools, bloated_wire, encoding
    )
    _assert(any("must be < 800" in e for e in errs), f"expected token budget error, got {errs}")


def main() -> int:
    check_budgets.ensure_tiktoken()
    import tiktoken

    enc = tiktoken.get_encoding("o200k_base")
    _test_license_gate()
    _test_isolation_gate()
    _test_budget_gate(enc)
    print("PASS ci gate self-tests: license, isolation, and budget negative/positive checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
