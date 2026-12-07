"""Self-tests for the CPU reference formulas.

Every check prints one PASS line, so the reported count equals the number of
checks that actually ran.  A changed formula must either keep its check or
fail loudly; there is no silent skip.
"""
from __future__ import annotations

from .golden import CASES, run_case
from .paged_crosscheck import slot_grid_checks
from .kv_layout import (
    BYTES_PER_TOKEN,
    LayoutError,
    align_up,
    build_layout,
    paged_block_bytes,
    state_slot_bytes,
    swa_ring_tokens,
)
from .sparse_cost import CostError, ModelShape, check_against_report, cost_table
from .yoco import YocoError, compact_cp_rows, compact_plan, mask_visibility


def _raises(fn, exc=Exception) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


CHECKS = [
    ("align_up_71280_to_71296", lambda: align_up(71280, 32) == 71296),
    ("v41_bytes_528", lambda: BYTES_PER_TOKEN["v41"] == 528),
    ("v41_fp4_bytes_288", lambda: BYTES_PER_TOKEN["v41_fp4"] == 288),
    ("index_fp4_bytes_68", lambda: BYTES_PER_TOKEN["index_fp4"] == 68),
    ("ring_128_plus_7", lambda: swa_ring_tokens(128, 7) == 135),
    ("state_3_layers_213888", lambda: state_slot_bytes(3, 128, 7) == 213888),
    ("block_4_layers_ratio2_135168", lambda: paged_block_bytes(4, 128, 2) == 135168),
    ("block_4_layers_ratio1_270336", lambda: paged_block_bytes(4, 128, 1) == 270336),
    ("block_rejects_non_divisible", lambda: _raises(lambda: paged_block_bytes(1, 128, 3), LayoutError)),
    ("mask_head_empty", lambda: mask_visibility(16, 4, 6, 0) is None),
    ("mask_tail_12_16", lambda: mask_visibility(16, 4, 6, 15) == (12, 16)),
    ("mask_full_keep_tail_12_16", lambda: mask_visibility(16, 4, 16, 15) == (12, 16)),
    ("mask_rejects_bad_position", lambda: _raises(lambda: mask_visibility(16, 4, 6, 16), YocoError)),
    ("compact_final_11_15", lambda: compact_plan(16, 5).kept_positions == tuple(range(11, 16))),
    ("compact_chunk_guard_19", lambda: compact_plan(40, 5, 16, 4).kept_positions == (19,)),
    ("compact_final_chunk_35_39", lambda: compact_plan(40, 5, 24, 16).kept_positions == tuple(range(35, 40))),
    ("compact_rejects_bad_chunk", lambda: _raises(lambda: compact_plan(16, 5, 10, 10), YocoError)),
    ("cp2_keep5_rows4", lambda: compact_cp_rows(5, 2)["padded_per_rank"] == 4),
    ("cp1_keep5_rows6", lambda: compact_cp_rows(5, 1)["padded_per_rank"] == 6),
    ("layout_defaults", lambda: build_layout(backtracking=7).state_slot_bytes == 213888),
    # sparse-cost: golden values from the audit report §6 (1.5% tolerance)
    *[(name, (lambda ok=ok: ok)) for name, ok in check_against_report()],
    ("sparse_short_seq_clamps_topk", lambda: cost_table(1024)["keys_per_query_sparse"] == 1024),
    ("sparse_indexer_dominates_131k", lambda: cost_table(131072)["indexer_dominates"]),
    ("sparse_rejects_zero_length", lambda: _raises(lambda: cost_table(0), CostError)),
    ("sparse_rejects_bad_shape", lambda: _raises(lambda: cost_table(8192, ModelShape(n_heads=0)), CostError)),
    # golden framework: honest BLOCKED on this box (no SM100), never fake PASS
    ("golden_blocked_on_this_box", lambda: run_case("kv_layout", None).status == "BLOCKED"),
    ("golden_case_registered", lambda: "kv_layout" in CASES),
    # paged-kv cross-check: slot arithmetic must agree on the whole grid
    ("paged_slot_grid_all_agree", lambda: all(ok for _, ok in slot_grid_checks())),
]


def run() -> int:
    failed = 0
    for name, check in CHECKS:
        try:
            ok = bool(check())
        except Exception as exc:  # report the exact failing check
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
            failed += 1
            continue
        if ok:
            print(f"PASS {name}")
        else:
            print(f"FAIL {name}")
            failed += 1
    if failed:
        print(f"selftest FAILED ({failed}/{len(CHECKS)})")
        return 1
    print(f"selftest OK ({len(CHECKS)} checks)")
    return 0
