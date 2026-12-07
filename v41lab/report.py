"""Single-page evidence report: every command's result, assumptions, and gates.

Collects the outputs of every CLI command and renders one self-contained
HTML page (no external CSS/JS) so a reviewer can audit every claim in one
place.  `--format markdown` produces the same content as a flat Markdown
document.  BLOCKED results are kept and explained — never silently dropped.
"""
from __future__ import annotations

import argparse
import html
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .dflash import expected_acceptance, marginal_equals_target, residual_distribution
from .golden import CASES, run_case
from .kv_layout import build_layout
from .paged_crosscheck import slot_grid_checks
from .so_fork import SoMatcherState, fork
from .sparse_cost import check_against_report, cost_table
from .yoco import compact_plan, mask_visibility

# The checkouts live in the research workspace, which is either this repo's
# parent (sibling layout) or the working directory.  Probing both keeps the page
# reproducible from a clone without hard-coding one developer's absolute path.
def _first_existing(rels: tuple[str, ...]) -> Path | None:
    for rel in rels:
        p = Path(rel)
        if p.is_dir():
            return p.resolve()
    return None


DEFAULT_SOURCE = _first_existing((
    "../notes/deepseek-ai-deep/repos/DeepInfer",
    "notes/deepseek-ai-deep/repos/DeepInfer",
)) or Path("notes/deepseek-ai-deep/repos/DeepInfer").resolve()

# Optional sparse-kernel sources; report degrades to the DeepInfer section only
# when they are absent (never fails the report).  CI sets the same env vars.
_EXTRA_CANDIDATES = {
    "flashmla": ("../notes/deepseek-ai-deep/pr-audit/FlashMLA-pr98",
                 "notes/deepseek-ai-deep/pr-audit/FlashMLA-pr98",
                 "../.agent-memory/assets/notes/deepseek-ai-deep/pr-audit/FlashMLA-pr98",
                 ".agent-memory/assets/notes/deepseek-ai-deep/pr-audit/FlashMLA-pr98"),
    "deepgemm": ("../notes/deepseek-ai-deep/pr-audit/DeepGEMM-pr200",
                 "notes/deepseek-ai-deep/pr-audit/DeepGEMM-pr200",
                 "../.agent-memory/assets/notes/deepseek-ai-deep/pr-audit/DeepGEMM-pr200",
                 ".agent-memory/assets/notes/deepseek-ai-deep/pr-audit/DeepGEMM-pr200"),
    "v32": ("../notes/deepseek-ai-deep/repos/DeepSeek-V3.2-Exp",
            "notes/deepseek-ai-deep/repos/DeepSeek-V3.2-Exp"),
}


def _default_extras() -> dict[str, str]:
    import os

    from .provenance import EXTRA_ENV

    found: dict[str, str] = {}
    for name, candidates in _EXTRA_CANDIDATES.items():
        env = os.environ.get(EXTRA_ENV[name])
        if env and Path(env).is_dir():
            found[name] = env
            continue
        for rel in candidates:
            p = Path(rel)
            if p.is_dir():
                found[name] = str(p.resolve())
                break
    return found


_HOME_PATH = re.compile(r"/home/[A-Za-z0-9._-]+")


def _redact(text: str) -> str:
    """The evidence page is published: never print a developer's home path."""
    return _HOME_PATH.sub("~", text)


@dataclass
class Section:
    id: str
    title: str
    command: str
    result: dict[str, Any]
    notes: str = ""


def collect() -> list[Section]:
    """Run all reference commands locally (no GPU, no checkpoint)."""
    sections: list[Section] = []

    layout = build_layout(backtracking=7).to_dict()
    sections.append(Section(
        "kv-layout", "KV cache layout", "v41lab kv-layout --backtracking 7",
        {"result": layout, "assumptions": layout.get("assumptions", [])},
        "SWA state slot + uniform-ratio paged block only",
    ))

    compact = compact_plan(16, 5).to_dict()
    vis = mask_visibility(16, 4, 6, 15)
    sections.append(Section(
        "yoco", "YOCO prefill truncation", "v41lab yoco --length 16 --keep 5",
        {
            "mask_visibility_pos15": list(vis) if vis else None,
            "compact": compact,
            "assumptions": [
                "mask narrows visibility without removing query rows",
                "compact removes rows older than the keep rectangle",
                "old chunks keep at least one placeholder row",
            ],
        },
    ))

    sparse_rows = [cost_table(n) for n in (8192, 32768, 131072)]
    sections.append(Section(
        "sparse-cost", "DSA sparse-attention cost", "v41lab sparse-cost",
        {
            "rows": sparse_rows,
            "report_crosscheck": check_against_report(),
            "assumptions": sparse_rows[0].get("assumptions", []),
        },
    ))

    golden_results = {name: run_case(name, None).to_dict() for name in CASES}
    sections.append(Section(
        "golden", "Golden-file probe", "v41lab golden",
        {"cases": golden_results},
        "BLOCKED on this box: no SM100 / no golden file (exit 3)",
    ))

    slots = slot_grid_checks()
    sections.append(Section(
        "crosscheck", "paged-kv slot crosscheck", "v41lab crosscheck",
        {
            "checks": len(slots),
            "all_agree": all(ok for _, ok in slots),
            "paged_kv_repo_suites": "opt-in via --paged-kv-repo",
        },
    ))

    dflash_result = {
        "p": [5, 2, 3], "q": [1, 4, 5], "outside": 2,
        "expected_acceptance": str(expected_acceptance([5, 2, 3], [1, 4, 5], 2)),
        "residual_distribution": [str(r) for r in residual_distribution([5, 2, 3], [1, 4, 5], 2)],
        "marginal_equals_target": marginal_equals_target([5, 2, 3], [1, 4, 5], 2),
        "assumptions": [
            "exact rational arithmetic; CUDA kernel uses fixed-point tree search",
            "x=-1 outside mass extends p with 0 and q with outside",
        ],
    }
    sections.append(Section(
        "dflash", "DFlash speculative sampling", "v41lab dflash --p 5,2,3 --q 1,4,5 --outside 2",
        dflash_result,
    ))

    parent = SoMatcherState(
        grammar=("json",), eos_token_id=99, mask_after_eos=(1,),
        trigger_tokens=(7,), bound_token_id=42,
        trigger_progress=2, progress_history=[0, 1, 2],
        tokens_in_matcher=5, tokens_after_bound=3,
    )
    child, report = fork(parent)
    sections.append(Section(
        "so-fork", "SO fork state-loss probe", "v41lab so-fork",
        {
            "parent": {"trigger_progress": parent.trigger_progress, "history": parent.progress_history},
            "child": {"trigger_progress": child.trigger_progress, "history": child.progress_history},
            **report,
            "assumptions": ["state-record reproduction, not a live xgrammar run"],
        },
    ))
    try:
        from .provenance import PINS, run as provenance_run

        prov = provenance_run(str(DEFAULT_SOURCE), extra_sources=_default_extras()) if DEFAULT_SOURCE.is_dir() else {
            "status": "BLOCKED", "reason": "source tree not present",
            "head": "<none>", "expected_commit": PINS["deepinfer"]["commit"],
            "pins": {name: entry["commit"] for name, entry in PINS.items()},
            "checks": [], "failed": [],
        }
        prov_command = f"v41lab provenance --source {DEFAULT_SOURCE}"
        sections.append(Section(
            "provenance", "Source drift gate (v41lab vs DeepInfer)", prov_command, prov,
        ))
    except Exception as exc:  # never drop the section — report the failure
        sections.append(Section(
            "provenance", "Source drift gate (v41lab vs DeepInfer)", "v41lab provenance",
            {"status": "BLOCKED", "reason": f"{type(exc).__name__}: {exc}"},
        ))
    return sections


def render_markdown(sections: list[Section]) -> str:
    out = [
        "# deepseek-v41-cpu-lab — evidence report",
        "",
        "Single-page, reproducible evidence. Every number below is produced by",
        "the bundled CPU reference code; no GPU and no checkpoint required.",
        "",
    ]
    for s in sections:
        out += [
            f"## {s.title} (`{s.id}`)",
            "",
            f"Command: `{s.command}`",
            "",
        ]
        if s.notes:
            out += [s.notes, ""]
        out += ["```json", json.dumps(s.result, ensure_ascii=False, indent=2), "```", ""]
    return _redact("\n".join(out))


def render_html(sections: list[Section]) -> str:
    parts = [
        "<!DOCTYPE html><html lang='zh'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>v41lab evidence</title><style>",
        "body{background:#0d1117;color:#e6edf3;font:14px/1.6 ui-monospace,monospace;margin:0}",
        "header{padding:20px 24px;border-bottom:1px solid #30363d}",
        "main{max-width:960px;margin:0 auto;padding:20px}",
        "details{background:#161b22;border:1px solid #30363d;border-radius:8px;margin:12px 0}",
        "summary{padding:12px 16px;cursor:pointer;font-weight:700}",
        "pre{padding:12px 16px;overflow:auto;margin:0;border-top:1px solid #30363d}",
        "code{color:#8b949e}</style></head><body>",
        "<header><h1>deepseek-v41-cpu-lab · evidence</h1>",
        "<p>One page. Eight sections. All claims reproducible on CPU.</p></header><main>",
    ]
    for s in sections:
        e = html.escape
        parts.append(
            f"<details {'open' if s.id == 'golden' else ''}><summary>{e(s.title)} "
            f"<code>{e(s.command)}</code></summary><pre>{e(json.dumps(s.result, ensure_ascii=False, indent=2))}</pre>"
        )
        if s.notes:
            parts.append(f"<pre>{e(s.notes)}</pre>")
        parts.append("</details>")
    parts.append("</main></body></html>")
    return _redact("\n".join(parts))


def run(args: argparse.Namespace) -> int:
    sections = collect()
    text = render_html(sections) if args.format == "html" else render_markdown(sections)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path} ({len(sections)} sections, {len(text)} bytes)")
    else:
        print(text)
    return 0


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    rp = sub.add_parser("report", help="one-page evidence for all commands")
    rp.add_argument("--format", choices=("html", "markdown"), default="html")
    rp.add_argument("--out", type=str, default=None, help="output path (default: stdout)")
    rp.set_defaults(func=run)
