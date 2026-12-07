"""Golden-file comparison framework for production-vs-reference checks.

Design: a golden file is JSON produced by the REAL implementation (e.g.
DeepInfer on an SM100 box).  This module never fabricates golden data — if no
golden file exists, or the hardware probe says the producer cannot run here,
the verdict is BLOCKED with the concrete missing prerequisite, not PASS.

Usage:
    v41lab golden --case kv_layout --golden path/to/golden.json
    v41lab golden --list

A case declares:
  * producer: what must run to (re)generate the golden file
  * requires: capability probes that must all pass before comparing
  * reference(): the CPU reference payload
  * compare(golden, reference): list of (field, ok) checks

Adding a case = adding one entry to CASES; the CLI and selftest pick it up.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


@dataclass
class Probe:
    name: str
    check: Callable[[], bool]
    hint: str  # what to do when the probe fails


def _has_sm100() -> bool:
    """True only if a CUDA device with compute capability 10.x is present."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode != 0:
            return False
        return any(line.strip().startswith("10.") for line in out.stdout.splitlines())
    except (OSError, subprocess.TimeoutExpired):
        return False


def _has_nvcc() -> bool:
    return shutil.which("nvcc") is not None


SM100_PROBES = [
    Probe("sm100_gpu", _has_sm100, "need an SM100 (Blackwell) GPU; this box has none"),
    Probe("nvcc", _has_nvcc, "need CUDA toolkit (nvcc) to build DeepInfer kernels"),
]


@dataclass
class GoldenCase:
    name: str
    producer: str
    requires: list[Probe]
    reference: Callable[[], dict[str, object]]
    compare: Callable[[dict[str, object], dict[str, object]], list[tuple[str, bool]]]
    notes: str = ""


def _compare_kv_layout(golden: dict[str, object], ref: dict[str, object]) -> list[tuple[str, bool]]:
    checks = []
    for key in ("ring_tokens", "state_slot_bytes", "paged_block_bytes"):
        checks.append((key, golden.get(key) == ref.get(key)))
    return checks


def _ref_kv_layout() -> dict[str, object]:
    from .kv_layout import build_layout

    return build_layout(backtracking=7).to_dict()


CASES: dict[str, GoldenCase] = {
    "kv_layout": GoldenCase(
        name="kv_layout",
        producer=(
            "DeepInfer @ 68f0edbe on SM100: instantiate CacheEngine with "
            "window=128, backtracking=7, 3 SWA layers, block=128, ratio=2; "
            "dump get_state_shape/get_cache_block_size to JSON"
        ),
        requires=SM100_PROBES,
        reference=_ref_kv_layout,
        compare=_compare_kv_layout,
        notes="CPU reference covers SWA slot + uniform-ratio paged block only",
    ),
}


@dataclass
class Verdict:
    case: str
    status: str  # PASS | FAIL | BLOCKED
    checks: list[tuple[str, bool]] = field(default_factory=list)
    blocked_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "case": self.case,
            "status": self.status,
            "checks": [{"name": n, "ok": ok} for n, ok in self.checks],
            "blocked_reasons": self.blocked_reasons,
        }


def run_case(name: str, golden_path: str | Path | None) -> Verdict:
    case = CASES[name]
    # Call the module-level probe functions at run time so tests (and future
    # environments) can substitute them; the Probe dataclass holds names only.
    probe_fns = {"sm100_gpu": _has_sm100, "nvcc": _has_nvcc}
    failed_probes = [
        p for p in case.requires if not probe_fns[p.name]()
    ]
    if failed_probes:
        return Verdict(
            case=name,
            status="BLOCKED",
            blocked_reasons=[f"{p.name}: {p.hint}" for p in failed_probes],
        )
    if golden_path is None:
        return Verdict(
            case=name,
            status="BLOCKED",
            blocked_reasons=["no golden file provided; generate it with: " + case.producer],
        )
    path = Path(golden_path)
    if not path.is_file():
        return Verdict(
            case=name, status="BLOCKED",
            blocked_reasons=[f"golden file not found: {path}"],
        )
    golden = json.loads(path.read_text(encoding="utf-8"))
    checks = case.compare(golden, case.reference())
    status = "PASS" if all(ok for _, ok in checks) else "FAIL"
    return Verdict(case=name, status=status, checks=checks)
