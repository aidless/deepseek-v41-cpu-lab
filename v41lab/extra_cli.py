"""CLI + tests for the two new commands (dflash, so-fork)."""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from fractions import Fraction
from typing import Any

from .dflash import (
    DflashError,
    acceptance_probability,
    expected_acceptance,
    marginal_equals_target,
    rejection_token,
    residual_distribution,
    sweep_rejection,
)
from .so_fork import SoMatcherState, copy_without_status, fork, rollback_exceeds_history


def _parse_list(text: str, name: str) -> list[int]:
    try:
        values = [int(v) for v in text.split(",")]
    except ValueError as exc:
        raise DflashError(f"{name} must be comma-separated integers") from exc
    if not values:
        raise DflashError(f"{name} must be non-empty")
    return values


def _dflash(args: argparse.Namespace) -> int:
    p = _parse_list(args.p, "--p")
    q = _parse_list(args.q, "--q")
    outside = args.outside
    rows = []
    for x in list(range(len(p))) + ([-1] if outside > 0 else []):
        row: dict[str, Any] = {"token": x, "p": 0 if x == -1 else p[x], "q": outside if x == -1 else q[x]}
        try:
            row["accept_probability"] = str(acceptance_probability(p, q, x, outside))
            row["residual_output"] = rejection_token(p, q, x, args.s if x != -1 else 0, outside)
        except DflashError as exc:
            row["note"] = str(exc)
        rows.append(row)
    payload = {
        "p": p,
        "q": q,
        "outside": outside,
        "expected_acceptance": str(expected_acceptance(p, q, outside)),
        "residual_distribution": [str(r) for r in residual_distribution(p, q, outside)],
        "marginal_equals_target": marginal_equals_target(p, q, outside),
        "rows": rows,
        "assumptions": [
            "accept iff s < Zq*p[x], s uniform in [0, Zp*q[x]) (kernel :249-260)",
            "rejection draws from heights CDF Zq*cumsum(p) - Zp*cumsum(q) (:254-258)",
            "exact integer arithmetic; CUDA kernel uses fixed-point + tree search",
            "x=-1 outside mass extends p with 0 and q with outside (kernel :238)",
        ],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _so_fork(args: argparse.Namespace) -> int:
    parent = SoMatcherState(
        grammar=("json",),
        eos_token_id=args.eos,
        mask_after_eos=(1, 1, 1),
        trigger_tokens=tuple(args.trigger),
        bound_token_id=args.bound,
        trigger_progress=args.trigger_progress,
        progress_history=list(range(args.trigger_progress + 1)),
        tokens_in_matcher=args.tokens_in_matcher,
        tokens_after_bound=args.tokens_after_bound,
    )
    child, report = fork(parent)
    payload = {
        "parent": {
            "trigger_progress": parent.trigger_progress,
            "tokens_in_matcher": parent.tokens_in_matcher,
            "tokens_after_bound": parent.tokens_after_bound,
            "history_len": len(parent.progress_history),
        },
        "child": {
            "trigger_progress": child.trigger_progress,
            "tokens_in_matcher": child.tokens_in_matcher,
            "tokens_after_bound": child.tokens_after_bound,
            "history_len": len(child.progress_history),
        },
        **report,
        "rollback_exceeds_history": rollback_exceeds_history(child, args.rollback_steps),
        "conclusion": (
            "child silently restarts the grammar at the fork point; "
            "deep rollback fails; fix = copy_with_state (see README)"
        ),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _raises(fn: Callable[[], object], exc: type[BaseException] = Exception) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    df = sub.add_parser(
        "dflash", help="DFlash p/q acceptance + residual rejection (exact math)"
    )
    df.add_argument("--p", type=str, required=True, help="target weights, comma sep")
    df.add_argument("--q", type=str, required=True, help="draft weights, comma sep")
    df.add_argument("--s", type=int, default=0, help="draw value for rejection_token")
    df.add_argument("--outside", type=int, default=0, help="draft mass outside vocab (x=-1 path)")
    df.set_defaults(func=_dflash)

    sf = sub.add_parser(
        "so-fork", help="structured-output fork state-loss probe"
    )
    sf.add_argument("--trigger", type=int, nargs="+", default=[7, 8])
    sf.add_argument("--bound", type=int, default=42)
    sf.add_argument("--eos", type=int, default=99)
    sf.add_argument("--trigger-progress", type=int, default=2)
    sf.add_argument("--tokens-in-matcher", type=int, default=5)
    sf.add_argument("--tokens-after-bound", type=int, default=3)
    sf.add_argument("--rollback-steps", type=int, default=2)
    sf.set_defaults(func=_so_fork)

    from .report import register as register_report
    register_report(sub)

    from .xgrammar_probe import register as register_xgrammar
    register_xgrammar(sub)

    from .provenance import register as register_provenance
    register_provenance(sub)
