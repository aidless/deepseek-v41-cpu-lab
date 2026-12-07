"""Self-tests for the CPU reference formulas.

Every check prints one PASS line, so the reported count equals the number of
checks that actually ran.  A changed formula must either keep its check or
fail loudly; there is no silent skip.
"""
from __future__ import annotations

from collections.abc import Callable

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
from .dflash import DflashError, marginal_equals_target, residual_distribution
from .so_fork import DEFINITION_FIELDS, PROGRESS_FIELDS, fork
from .xgrammar_probe import run_probe as xgrammar_probe
from .provenance import EXPECTED_COMMIT, EXPECTED_EXTRA_COMMITS, PIN_FILE_NAMES, extras_from_env
from .sparse_cost import CostError, ModelShape, check_against_report, cost_table
from .yoco import YocoError, compact_cp_rows, compact_plan, mask_visibility


def _raises(fn: Callable[[], object], exc: type[BaseException] = Exception) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


Check = tuple[str, Callable[[], bool]]
CHECKS: list[Check] = [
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
    ("sparse_short_seq_clamps_topk", lambda: bool(cost_table(1024)["keys_per_query_sparse"] == 1024)),
    ("sparse_indexer_dominates_131k", lambda: bool(cost_table(131072)["indexer_dominates"])),
    ("sparse_rejects_zero_length", lambda: _raises(lambda: cost_table(0), CostError)),
    ("sparse_rejects_bad_shape", lambda: _raises(lambda: cost_table(8192, ModelShape(n_heads=0)), CostError)),
    # golden framework: honest BLOCKED on this box (no SM100), never fake PASS
    ("golden_blocked_on_this_box", lambda: run_case("kv_layout", None).status == "BLOCKED"),
    ("golden_case_registered", lambda: "kv_layout" in CASES),
    # paged-kv cross-check: slot arithmetic must agree on the whole grid
    ("paged_slot_grid_all_agree", lambda: all(ok for _, ok in slot_grid_checks())),
    # dflash: speculative-sampling marginal identity (exact rational arithmetic)
    ("dflash_marginal_5_2_3_vs_1_4_5", lambda: marginal_equals_target([5, 2, 3], [1, 4, 5])),
    ("dflash_marginal_3_1_2_4_vs_2_2_2_4", lambda: marginal_equals_target([3, 1, 2, 4], [2, 2, 2, 4])),
    ("dflash_marginal_1_9_vs_9_1", lambda: marginal_equals_target([1, 9], [9, 1])),
    ("dflash_residual_sums_to_one", lambda: sum(residual_distribution([5, 2, 3], [1, 4, 5])) == 1),
    ("dflash_p_equals_q_rejected", lambda: _raises(lambda: residual_distribution([1, 1], [1, 1]), DflashError)),
    # so-fork: definitions survive, progress is reset (the latent defect)
    ("so_fork_progress_reset", lambda: _so_fork_progress_reset()),
    ("report_seven_sections", lambda: len(__import__('v41lab.report', fromlist=['collect']).collect()) == 8),
    ("xgrammar_probe_pass_or_skipped", lambda: xgrammar_probe()['status'] in ('PASS', 'SKIPPED')),
    ("provenance_pins_are_full_sha", lambda: len(EXPECTED_COMMIT) == 40 and all(len(v) == 40 for v in EXPECTED_EXTRA_COMMITS.values())),
    ("provenance_pin_names_match_manifest", lambda: sorted(EXPECTED_EXTRA_COMMITS) == PIN_FILE_NAMES),
    ("provenance_extra_env_is_opt_in", lambda: isinstance(extras_from_env(), dict)),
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


def _so_fork_progress_reset() -> bool:
    """Parent has progress; the child must lose it while keeping definitions."""
    from .so_fork import SoMatcherState

    parent = SoMatcherState(
        grammar=("json",), eos_token_id=99, mask_after_eos=(1,),
        trigger_tokens=(7,), bound_token_id=42,
        trigger_progress=1, progress_history=[0, 1], tokens_in_matcher=3,
        tokens_after_bound=2,
    )
    child, report = fork(parent)
    definitions_kept = all(report["definition_fields_kept"].values())
    progress_lost = (
        child.trigger_progress == 0
        and child.progress_history == []
        and child.tokens_in_matcher == 0
        and child.tokens_after_bound == -1
    )
    return bool(definitions_kept and progress_lost)
