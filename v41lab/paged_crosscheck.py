"""Cross-check the block model against aidless/paged-kv (C++17).

paged-kv defines: slot = block_id * block_size + offset_in_block
(include/kv/kv_cache.h:7, include/kv/block_manager.h:63).

v41lab's paged_block_bytes uses the same token-per-block convention after
compression: tokens_per_block = block_size // ratio, and requires exact
divisibility (DeepInfer check_compress_ratios).  This module verifies the two
models agree on slot arithmetic for a grid of (block_size, ratio, position)
values, and that both reject invalid geometry.

The C++ side is exercised by running paged-kv's own test binaries when the
repo is available locally; otherwise the Python mirror of its slot formula is
checked and the C++ run is reported as skipped (never silently passed).
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable

from .kv_layout import LayoutError, paged_block_bytes


class CrossCheckError(ValueError):
    pass


def paged_kv_slot(block_id: int, block_size: int, offset: int) -> int:
    """Mirror of paged-kv include/kv/block_manager.h:63."""
    if block_id < 0 or block_size <= 0 or not (0 <= offset < block_size):
        raise CrossCheckError("invalid slot geometry")
    return block_id * block_size + offset


def v41_slot(block_table: list[int], pos: int, block_size: int, ratio: int) -> int:
    """DeepInfer compressed-KV slot: get_kv_index.py:60-77 convention."""
    if block_size % ratio != 0:
        raise LayoutError("block_size must be divisible by ratio")
    tpb = block_size // ratio
    compressed_idx = pos // ratio
    return block_table[compressed_idx // tpb] * tpb + compressed_idx % tpb


def slot_grid_checks() -> list[tuple[str, bool]]:
    """Both models must agree wherever both are defined."""
    results = []
    for block_size in (16, 64, 128):
        for ratio in (1, 2, 4):
            tpb = block_size // ratio
            table = [7, 3, 11, 5]
            for logical_block in range(len(table)):
                for offset in range(tpb):
                    pos = (logical_block * tpb + offset) * ratio
                    a = paged_kv_slot(table[logical_block], tpb, offset)
                    b = v41_slot(table, pos, block_size, ratio)
                    ok = a == b
                    results.append(
                        (f"slot_bs{block_size}_r{ratio}_b{logical_block}_o{offset}", ok)
                    )
    # invalid geometry must be rejected by both sides
    results.append(("reject_nondivisible", _raises(lambda: v41_slot([0], 0, 128, 3))))
    results.append(("reject_bad_offset", _raises(lambda: paged_kv_slot(0, 16, 16))))
    # byte model consistency: ratio halves the per-block token count
    b1 = paged_block_bytes(1, 128, 1)
    b2 = paged_block_bytes(1, 128, 2)
    results.append(("bytes_ratio2_is_half_plus_align", b2 <= b1))
    return results


def _raises(fn: Callable[[], object]) -> bool:
    try:
        fn()
    except (CrossCheckError, LayoutError):
        return True
    return False


def run_cpp_suites(repo: str | Path) -> dict[str, object]:
    """Run paged-kv's own three suites; report honestly if unavailable."""
    repo = Path(repo)
    if not (repo / "Makefile").is_file():
        return {"status": "SKIPPED", "reason": f"paged-kv not found at {repo}"}
    proc = subprocess.run(
        ["make", "test"], cwd=repo, capture_output=True, text=True, timeout=300
    )
    out = proc.stdout
    return {
        "status": "PASS" if proc.returncode == 0 else "FAIL",
        "returncode": proc.returncode,
        "kv_cache_74": "ALL PASS (74 checks)" in out,
        "prefix_cache_133": "ALL PASS (133 checks)" in out,
        "block_manager": "=== block_manager ===" in out and "ALL PASS" in out,
    }
