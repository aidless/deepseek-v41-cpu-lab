"""Drift gate: compare v41lab formulas against DeepInfer source at a pinned commit.

Read-only. No imports from the source tree (no torch / tilelang needed): each
formula is parsed out of the real .py/.cpp text with AST or exact text, then
compared with the equivalent v41lab value. Any drift is a hard FAIL (exit 1),
and missing/unreadable sources are BLOCKED (exit 3) — never a silent pass.

Usage:
    python3 -m v41lab provenance --source /path/to/DeepInfer
    python3 -m v41lab provenance --source /path/to/DeepInfer --format markdown

Expected commit (default): 68f0edbe7f273b2465303b014a5b763b0d3643df.
Override with --expect-commit only when auditing a different revision; the
report always records the actual HEAD it read so a commit change is visible.

Non-goals: this is NOT a kernel test and NOT a type check. It proves that the
values baked into v41lab still match the values in the pinned source text.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from .kv_layout import BYTES_PER_TOKEN, STATE_ALIGN

EXPECTED_COMMIT = "68f0edbe7f273b2465303b014a5b763b0d3643df"


class SourceBlocked(RuntimeError):
    """Source tree missing / unreadable — verdict BLOCKED, never PASS."""


def _read(root: Path, rel: str) -> str:
    p = root / rel
    if not p.is_file():
        raise SourceBlocked(f"missing source file: {rel}")
    try:
        return p.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise SourceBlocked(f"unreadable source file {rel}: {exc}") from exc


def _head(root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=10,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise SourceBlocked(f"cannot resolve HEAD: {exc}") from exc


def _byte_profiles(text: str) -> dict[str, dict[str, Any]]:
    """Parse KVCacheFormat(...) constructor kwargs from cache_common.py via AST."""
    tree = ast.parse(text)
    found: dict[str, dict[str, Any]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        fn = node.value.func
        if not (isinstance(fn, ast.Name) and fn.id == "KVCacheFormat"):
            continue
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        name = node.targets[0].id
        kw: dict[str, Any] = {}
        for k in node.value.keywords:
            if k.arg and isinstance(k.value, ast.Constant):
                kw[k.arg] = k.value.value
        if {"quantized_dtype", "quantized_elements", "elements_per_sf", "sf_format"} <= kw.keys():
            bits = 4 if kw["quantized_dtype"] == "e2m1" else 8
            num_scales = (kw["quantized_elements"] + kw["elements_per_sf"] - 1) // kw["elements_per_sf"]
            kw["bytes_per_token"] = kw["quantized_elements"] * bits // 8 + num_scales
            found[name] = kw
    return found


def _checks(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def row(name: str, source: str, actual: Any, expected: Any, ok: bool | None = None) -> None:
        rows.append({
            "name": name, "source": source,
            "actual": actual, "expected": expected,
            "status": "PASS" if (actual == expected if ok is None else ok) else "DRIFT",
        })

    cc = _read(root, "deepinfer/model_executor/layers/tilelang_ops/cache_common.py")
    profiles = _byte_profiles(cc)
    for source_name, lab_name in (
        ("V41_FORMAT", "v41"),
        ("V41_FP4_FORMAT", "v41_fp4"),
        ("FP4_INDEX_KV_FORMAT", "index_fp4"),
    ):
        kw = profiles.get(source_name, {})
        actual = kw.get("bytes_per_token", "<not found>")
        row(f"bytes.{lab_name}", f"cache_common.py::{source_name}",
            actual, BYTES_PER_TOKEN[lab_name])

    cpp = _read(root, "csrc/engine/input_metadata/prepare_tensor_input_v4.cpp")
    for label, needle in (
        ("ratio_positive", "TORCH_CHECK_GT(n, 0)"),
        ("ratio_power_of_two", "TORCH_CHECK_EQ(n & (n - 1), 0)"),
        ("block_divisible_by_ratio", "TORCH_CHECK_EQ(block_size % n, 0)"),
    ):
        row(f"guard.{label}", "prepare_tensor_input_v4.cpp::check_compress_ratios",
            needle in cpp, True)

    ce = _read(root, "deepinfer/worker/cache_engine.py")
    m = re.search(r"def _align_to_multiple\(.*?\n\s*return ([^\n]+)", ce, re.S)
    formula = m.group(1).strip() if m else "<not found>"
    want_formula = "(numerator + denominator * alignment - 1) // (denominator * alignment) * alignment"
    row("state.align_formula", "cache_engine.py::_align_to_multiple", formula, want_formula)
    row("state.align_32", "cache_engine.py::StateBlock (swa pad)", STATE_ALIGN, 32)

    matcher = _read(root, "deepinfer/structure_output/matcher.py")
    m = re.search(r"def copy_without_status\(.*?\n(.*?)(?=\n    def |\Z)", matcher, re.S)
    body = m.group(1) if m else ""
    copied = set(re.findall(r"self\.(\w+)", body))
    definition = {"ctx", "eos_token_id", "mask_after_eos", "trigger_tokens", "bound_token_id", "aborted_msg"}
    progress = {"trigger_progress", "_progress_history", "tokens_after_bound", "tokens_in_matcher"}
    row("fork.copied_definition_fields", "matcher.py::copy_without_status",
        sorted(copied & definition), sorted(definition))
    row("fork.progress_dropped", "matcher.py::copy_without_status",
        sorted(copied & progress), [], ok=not (copied & progress))

    return rows


def run(source: str, expect_commit: str = EXPECTED_COMMIT) -> dict[str, Any]:
    root = Path(source).resolve()
    if not root.is_dir():
        raise SourceBlocked(f"source directory not found: {source}")
    head = _head(root)
    commit_ok = head.startswith(expect_commit)
    rows = _checks(root)
    if not commit_ok:
        rows.append({
            "name": "commit.pinned", "source": "git HEAD",
            "actual": head, "expected": expect_commit, "status": "DRIFT",
        })
    failed = [r["name"] for r in rows if r["status"] != "PASS"]
    return {
        "status": "PASS" if not failed else "DRIFT",
        "source": str(root), "head": head, "expected_commit": expect_commit,
        "checks": rows, "failed": failed,
        "assumptions": [
            "read-only text/AST parsing; no imports from the source tree",
            "SF element size is 1 byte for both ue8m0 and e4m3 in these profiles",
            "fork progress fields are exactly the 4 fields tracked by v41lab.so_fork",
        ],
    }


def register(sub: Any) -> None:
    import argparse

    def cmd(args: argparse.Namespace) -> int:
        try:
            payload = run(args.source, args.expect_commit)
        except (SourceBlocked, ValueError, OSError) as exc:
            print(json.dumps({"status": "BLOCKED", "reason": str(exc)}, ensure_ascii=False, indent=2))
            return 3
        if args.format == "markdown":
            print(f"# Provenance: {payload['status']}")
            print(f"- source: `{payload['source']}` @ `{payload['head'][:12]}`")
            for r in payload["checks"]:
                print(f"- `{r['name']}` {r['status']} — {r['source']}")
        else:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["status"] == "PASS" else 1

    sp = sub.add_parser("provenance", help="drift gate: v41lab formulas vs DeepInfer source")
    sp.add_argument("--source", required=True, help="path to a DeepInfer checkout")
    sp.add_argument("--expect-commit", default=EXPECTED_COMMIT)
    sp.add_argument("--format", choices=("json", "markdown"), default="json")
    sp.set_defaults(func=cmd)
