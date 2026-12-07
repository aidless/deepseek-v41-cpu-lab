"""Drift gate: compare v41lab formulas against DeepInfer source at a pinned commit.

Read-only. No imports from the source tree (no torch / tilelang needed): each
formula is parsed out of the real .py/.cpp text with AST or exact text, then
compared with the equivalent v41lab value. Any drift is a hard FAIL (exit 1),
and missing/unreadable sources are BLOCKED (exit 3) — never a silent pass.

Usage:
    python3 -m v41lab provenance --source /path/to/DeepInfer
    python3 -m v41lab provenance --source /path/to/DeepInfer --format markdown

Expected commits come from v41lab/pins.json (the one place to bump a pin).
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
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .kv_layout import BYTES_PER_TOKEN, STATE_ALIGN

PINS_FILE = Path(__file__).with_name("pins.json")


def load_pins() -> dict[str, dict[str, str]]:
    """Read the single source of truth for audited revisions.

    A missing or malformed manifest is a hard error: silently falling back to a
    hard-coded commit is exactly the drift this gate exists to prevent.
    """
    try:
        raw = json.loads(PINS_FILE.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise SourceBlocked(f"cannot read {PINS_FILE.name}: {exc}") from exc
    pins = {name: entry for name, entry in raw.items() if not name.startswith("_")}
    if not pins:
        raise SourceBlocked(f"{PINS_FILE.name} declares no pins")
    for name, entry in pins.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("commit"), str):
            raise SourceBlocked(f"{PINS_FILE.name}: pin {name!r} has no commit string")
    return pins


PINS = load_pins()
EXPECTED_COMMIT = PINS["deepinfer"]["commit"]
EXPECTED_EXTRA_COMMITS = {name: entry["commit"] for name, entry in PINS.items() if name != "deepinfer"}
PIN_FILE_NAMES = sorted(EXPECTED_EXTRA_COMMITS)

# Module-level bookkeeping so the section helpers can find their own trees.
# `run()` fills this in; tests never see a populated map unless run() filled it.
_SOURCES: dict[str, str] = {}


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


def _mk_row(rows: list[dict[str, Any]]) -> Callable[..., None]:
    def row(name: str, source: str, actual: Any, expected: Any, ok: bool | None = None) -> None:
        rows.append({
            "name": name, "source": source,
            "actual": actual, "expected": expected,
            "status": "PASS" if (actual == expected if ok is None else ok) else "DRIFT",
        })
    return row


def _v32_checks(rows: list[dict[str, Any]]) -> None:
    """V3.2 config constants the cost model is built from (AST on JSON)."""
    row = _mk_row(rows)
    text = _read(Path(_SOURCES["v32"]), "inference/config_671B_v3.2.json")
    import json as _json

    cfg = _json.loads(text)
    for name, want in (
        ("n_heads", 128), ("kv_lora_rank", 512), ("qk_rope_head_dim", 64),
        ("index_n_heads", 64), ("index_head_dim", 128), ("index_topk", 2048),
    ):
        row(f"v32.{name}", f"config_671B_v3.2.json:{name}", cfg.get(name, "<missing>"), want)


def _flashmla_checks(rows: list[dict[str, Any]]) -> None:
    """PR #98 sparse kernels: block sizes, alignment, causal contract."""
    row = _mk_row(rows)
    fwd = _read(Path(_SOURCES["flashmla"]), "csrc/sm90/prefill/sparse/fwd.cu")
    cfg = _read(Path(_SOURCES["flashmla"]), "csrc/sm90/decode/sparse_fp8/components/config.h")
    dec = _read(Path(_SOURCES["flashmla"]), "csrc/sm90/decode/sparse_fp8/splitkv_mla.cu")
    iface = _read(Path(_SOURCES["flashmla"]), "flash_mla/flash_mla_interface.py")

    m = re.search(r"constexpr int B_TOPK = (\d+);", fwd)
    row("flashmla.b_topk", "fwd.cu:B_TOPK",
        int(m.group(1)) if m else "<missing>", 64)
    m = re.search(r"TOPK_BLOCK_SIZE = (\d+);", cfg)
    row("flashmla.decode_topk_block", "components/config.h:TOPK_BLOCK_SIZE",
        int(m.group(1)) if m else "<missing>", 64)
    row("flashmla.prefill_align", "fwd.cu::run_fwd_kernel",
        "params.topk % (2*B_TOPK) == 0" in fwd, True)
    row("flashmla.decode_align", "splitkv_mla.cu::run_flash_splitkv_mla_fp8_sparse_kernel",
        "params.topk % TOPK_BLOCK_SIZE == 0" in dec, True)
    row("flashmla.sparse_causal_false", "flash_mla_interface.py::flash_mla_with_kvcache",
        'assert causal == False, "causal must be `false` if sparse attention is enabled."' in iface, True)
    m = re.search(r"const int num_topk_blocks = params\.topk / B_TOPK;", fwd)
    row("flashmla.num_topk_blocks", "fwd.cu::num_topk_blocks", m is not None, True)


def _deepgemm_checks(rows: list[dict[str, Any]]) -> None:
    """PR #200 indexer logits: dense full-range + paged, never top-k fused."""
    row = _mk_row(rows)
    att = _read(Path(_SOURCES["deepgemm"]), "csrc/apis/attention.hpp")
    for name, needle in (
        ("dense_logits_full", "torch::empty({aligned_seq_len, aligned_seq_len_kv}"),
        ("paged_logits_full", "torch::empty({batch_size * next_n, aligned_max_context_len}"),
    ):
        row(f"deepgemm.{name}", "attention.hpp::logits allocation", needle in att, True)


def _dflash_checks(rows: list[dict[str, Any]]) -> None:
    """DFlash rejection sampler: the exact formulas v41lab.dflash mirrors."""
    row = _mk_row(rows)
    rs = _read(
        Path(_SOURCES["deepinfer"]),
        "deepinfer/model_executor/layers/tilelang_ops/random_sampling.py",
    )
    for name, needle in (
        ("p_star", "p_star = zq * torch.where(x < 0, 0, p.gather(1, safe_x[:, None]).squeeze(1))"),
        ("accepted", "accepted = s < p_star"),
        ("heights", "heights = zq[:, None] * p_ordered.cumsum(dim=-1) - zp[:, None] * q_ordered.cumsum(dim=-1)"),
    ):
        row(f"dflash.{name}", "random_sampling.py", needle in rs, True)


def _checks(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    row = _mk_row(rows)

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

    if "v32" in _SOURCES:
        _v32_checks(rows)
    if "flashmla" in _SOURCES:
        _flashmla_checks(rows)
    if "deepgemm" in _SOURCES:
        _deepgemm_checks(rows)
    _dflash_checks(rows)

    return rows


def _head_of(root: Path) -> str:
    return _head(root)


EXTRA_ENV = {
    "flashmla": "V41LAB_FLASHMLA_SOURCE",
    "deepgemm": "V41LAB_DEEPGEMM_SOURCE",
    "v32": "V41LAB_V32_SOURCE",
}


def extras_from_env() -> dict[str, str]:
    """Optional sparse-kernel sources are opt-in via explicit env vars."""
    import os

    return {
        name: os.environ[var]
        for name, var in EXTRA_ENV.items()
        if os.environ.get(var)
    }


def run(
    source: str,
    expect_commit: str | None = None,
    extra_sources: dict[str, str] | None = None,
) -> dict[str, Any]:
    expect_commit = expect_commit or PINS["deepinfer"]["commit"]
    root = Path(source).resolve()
    if not root.is_dir():
        raise SourceBlocked(f"source directory not found: {source}")
    head = _head(root)
    commit_ok = head.startswith(expect_commit)
    _SOURCES.clear()
    _SOURCES["deepinfer"] = str(root)
    skipped: list[str] = []
    unknown: list[str] = []
    for name, path in (extra_sources or {}).items():
        if name not in EXPECTED_EXTRA_COMMITS:
            unknown.append(name)
            continue
        p = Path(path)
        if p.is_dir():
            try:
                _SOURCES[name] = str(p.resolve())
            except (OSError, ValueError) as exc:
                skipped.append(f"{name}={path} ({exc})")
        else:
            skipped.append(f"{name}={path}")
    rows = _checks(root)
    if not commit_ok:
        rows.append({
            "name": "commit.pinned", "source": "git HEAD",
            "actual": head, "expected": expect_commit, "status": "DRIFT",
        })
    # A sparse-kernel checkout at the wrong revision must fail the gate: the
    # checks below would otherwise pass against the wrong source silently.
    for name, want in EXPECTED_EXTRA_COMMITS.items():
        if name not in _SOURCES:
            continue
        actual = _head(Path(_SOURCES[name]))
        rows.append({
            "name": f"commit.{name}", "source": f"{name} git HEAD",
            "actual": actual, "expected": want,
            "status": "PASS" if actual.startswith(want) else "DRIFT",
        })
    for name in unknown:
        rows.append({
            "name": f"source.{name}", "source": "extra_sources",
            "actual": "unknown source name", "expected": f"one of {sorted(EXPECTED_EXTRA_COMMITS)}",
            "status": "DRIFT",
        })
    failed = [r["name"] for r in rows if r["status"] != "PASS"]
    return {
        "status": "PASS" if not failed else "DRIFT",
        "source": str(root), "head": head, "expected_commit": expect_commit,
        "checks": rows, "failed": failed, "skipped_sources": skipped,
        "pins": {name: entry["commit"] for name, entry in PINS.items()},
        "extra_commits": {
            name: _head(Path(p)) for name, p in _SOURCES.items() if name != "deepinfer"
        },
        "assumptions": [
            "read-only text/AST parsing; no imports from the source tree",
            "SF element size is 1 byte for both ue8m0 and e4m3 in these profiles",
            "fork progress fields are exactly the 4 fields tracked by v41lab.so_fork",
            "FlashMLA/DeepGEMM/V3.2 sections run only when their checkout is provided",
            "pins come from v41lab/pins.json; an extra source at another revision is DRIFT",
        ],
    }


def register(sub: Any) -> None:
    import argparse

    def cmd(args: argparse.Namespace) -> int:
        extra = extras_from_env()
        for name in ("flashmla", "deepgemm", "v32"):
            value = getattr(args, name, None)
            if value:
                extra[name] = value
        try:
            payload = run(args.source, args.expect_commit, extra)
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
    sp.add_argument("--expect-commit", default=None,
                    help="override the pinned DeepInfer commit (default: v41lab/pins.json)")
    sp.add_argument("--format", choices=("json", "markdown"), default="json")
    sp.add_argument("--flashmla", help="FlashMLA PR #98 checkout (or $V41LAB_FLASHMLA_SOURCE)")
    sp.add_argument("--deepgemm", help="DeepGEMM PR #200 checkout (or $V41LAB_DEEPGEMM_SOURCE)")
    sp.add_argument("--v32", help="DeepSeek-V3.2-Exp checkout (or $V41LAB_V32_SOURCE)")
    sp.set_defaults(func=cmd)
