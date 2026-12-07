"""Command-line interface for the CPU reference lab."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .kv_layout import BYTES_PER_TOKEN, build_layout
from .selftest import run as run_selftest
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="v41lab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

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

    st = sub.add_parser("selftest", help="run the built-in CPU checks")
    st.set_defaults(func=lambda _args: run_selftest())
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, ZeroDivisionError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
