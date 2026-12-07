"""Command-line interface for the CPU reference lab."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .golden import CASES, run_case
from .kv_layout import BYTES_PER_TOKEN, build_layout
from .paged_crosscheck import run_cpp_suites, slot_grid_checks
from .selftest import run as run_selftest
from .sparse_cost import ModelShape, cost_table
from .yoco import compact_cp_rows, compact_plan, mask_visibility


def _print(payload: dict[str, Any], fmt: str) -> None:
    if fmt == "json":
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    lines = ["| key | value |", "|---|---|"]
    for key, value in payload.items():
        lines.append(f"| {key} | {value} |")
    print("\n".join(lines))


def _kv(args: argparse.Namespace) -> int:
    payload = build_layout(
        window=args.window,
        backtracking=args.backtracking,
        swa_layers=args.swa_layers,
        compress_layers=args.compress_layers,
        block_size=args.block_size,
        compress_ratio=args.compress_ratio,
    ).to_dict()
    _print(payload, args.format)
    return 0


def _yoco(args: argparse.Namespace) -> int:
    positions = list(range(args.length)) if args.position is None else [args.position]
    vis = {
        str(pos): mask_visibility(args.length, args.window, args.keep, pos)
        for pos in positions
    }
    plan = compact_plan(
        args.length, args.keep, args.chunk_start, args.chunk_len
    ).to_dict()
    keep_len = len(plan["kept_positions"])
    payload = {
        "mode": args.mode,
        "length": args.length,
        "window": args.window,
        "keep_tokens": args.keep,
        "mask_visibility": vis,
        "compact": plan,
        "cp": compact_cp_rows(keep_len, args.cp_size) if args.cp_size > 1 else None,
        "assumptions": [
            "mask keeps every query row and only narrows visibility",
            "compact removes query rows before the keep rectangle",
            "full hidden still writes the complete KV cache",
        ],
    }
    _print(payload, args.format)
    return 0


def _sparse(args: argparse.Namespace) -> int:
    shape = ModelShape(
        n_heads=args.heads,
        kv_lora_rank=args.kv_lora_rank,
        qk_rope_head_dim=args.qk_rope,
        index_n_heads=args.index_heads,
        index_head_dim=args.index_dim,
        index_topk=args.topk,
    )
    rows = [cost_table(n, shape) for n in args.lengths]
    payload = {
        "shape": {
            "n_heads": shape.n_heads,
            "head_dim_k": shape.head_dim_k,
            "head_dim_v": shape.head_dim_v,
            "index_n_heads": shape.index_n_heads,
            "index_head_dim": shape.index_head_dim,
            "index_topk": shape.index_topk,
        },
        "rows": rows,
    }
    if args.format == "json":
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        lines = [
            "| n | dense TFLOP | sparse TFLOP | indexer TFLOP | sparse+indexer | speedup |",
            "|---|---|---|---|---|---|",
        ]
        for r in rows:
            lines.append(
                f"| {r['n']} | {r['dense_tflop']} | {r['sparse_tflop']} "
                f"| {r['indexer_tflop']} | {r['sparse_plus_indexer_tflop']} "
                f"| {r['speedup_vs_dense']}× |"
            )
        print("\n".join(lines))
    return 0


def _golden(args: argparse.Namespace) -> int:
    if args.list:
        payload = {
            name: {"producer": c.producer, "notes": c.notes}
            for name, c in CASES.items()
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    verdict = run_case(args.case, args.golden)
    print(json.dumps(verdict.to_dict(), ensure_ascii=False, indent=2))
    # BLOCKED is a distinct, honest outcome: exit 3 (not 0, not 1).
    return {"PASS": 0, "FAIL": 1, "BLOCKED": 3}[verdict.status]


def _crosscheck(args: argparse.Namespace) -> int:
    checks = slot_grid_checks()
    failed = [name for name, ok in checks if not ok]
    payload: dict[str, Any] = {
        "slot_checks": len(checks),
        "slot_failed": failed,
        "cpp_suites": (
            run_cpp_suites(args.paged_kv_repo) if args.paged_kv_repo else
            {"status": "SKIPPED", "reason": "no --paged-kv-repo given"}
        ),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if failed:
        return 1
    cpp = payload["cpp_suites"]["status"]
    return 0 if cpp in ("PASS", "SKIPPED") else 1


def build_parser() -> argparse.ArgumentParser:
    from . import extra_cli

    parser = argparse.ArgumentParser(prog="v41lab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    extra_cli.register(sub)

    kv = sub.add_parser("kv-layout", help="V4.1 SWA ring and paged block bytes")
    kv.add_argument("--window", type=int, default=128)
    kv.add_argument("--backtracking", type=int, default=0)
    kv.add_argument("--swa-layers", type=int, default=3)
    kv.add_argument("--compress-layers", type=int, default=1)
    kv.add_argument("--block-size", type=int, default=128)
    kv.add_argument("--compress-ratio", type=int, default=2)
    kv.add_argument("--format", choices=("json", "markdown"), default="json")
    kv.set_defaults(func=_kv)

    yoco = sub.add_parser("yoco", help="mask vs compact prefill truncation")
    yoco.add_argument("--length", type=int, default=16)
    yoco.add_argument("--window", type=int, default=4)
    yoco.add_argument("--keep", type=int, default=5)
    yoco.add_argument("--position", type=int, default=None)
    yoco.add_argument("--chunk-start", type=int, default=0)
    yoco.add_argument("--chunk-len", type=int, default=None)
    yoco.add_argument("--cp-size", type=int, default=1)
    yoco.add_argument("--mode", choices=("mask", "compact"), default="compact")
    yoco.add_argument("--format", choices=("json", "markdown"), default="json")
    yoco.set_defaults(func=_yoco)

    sp = sub.add_parser(
        "sparse-cost", help="dense vs top-k attention + indexer FLOPs (V3.2 DSA)"
    )
    sp.add_argument("--lengths", type=int, nargs="+", default=[8192, 32768, 131072])
    sp.add_argument("--heads", type=int, default=128)
    sp.add_argument("--kv-lora-rank", type=int, default=512)
    sp.add_argument("--qk-rope", type=int, default=64)
    sp.add_argument("--index-heads", type=int, default=64)
    sp.add_argument("--index-dim", type=int, default=128)
    sp.add_argument("--topk", type=int, default=2048)
    sp.add_argument("--format", choices=("json", "markdown"), default="json")
    sp.set_defaults(func=_sparse)

    gd = sub.add_parser(
        "golden", help="compare CPU reference against a production golden file"
    )
    gd.add_argument("--case", choices=sorted(CASES), default="kv_layout")
    gd.add_argument("--golden", type=str, default=None, help="path to golden JSON")
    gd.add_argument("--list", action="store_true", help="list cases and producers")
    gd.set_defaults(func=_golden)

    cc = sub.add_parser(
        "crosscheck", help="align block/slot model with aidless/paged-kv"
    )
    cc.add_argument(
        "--paged-kv-repo", type=str, default=None,
        help="local checkout of aidless/paged-kv; runs its C++ suites too",
    )
    cc.set_defaults(func=_crosscheck)

    st = sub.add_parser("selftest", help="run the built-in CPU checks")
    st.set_defaults(func=lambda _args: run_selftest())
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, ZeroDivisionError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
