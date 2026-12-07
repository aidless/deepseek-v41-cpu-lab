"""Real xgrammar CPU probe for the SO fork boundary (optional dependency).

v41lab stays zero-dependency, but when xgrammar is installed this probe runs
the *real* matcher and demonstrates the fork semantics observed in DeepInfer:

* parent matcher accepted token 'a' — now only 'b'/EOS allowed;
* `copy_without_status()` builds a fresh matcher from the same compiled ctx —
  the child's next-token mask is back to [a], i.e. grammar restarted;
* xgrammar's native `fork()` preserves the state (child allows 'b'/EOS) —
  proving the loss is in DeepInfer's copy method, not in xgrammar itself.

When xgrammar is absent, the probe reports `available=false` and exits 0 with
status SKIPPED — never a silent pass of a check that did not run.
"""
from __future__ import annotations

from typing import Any


def run_probe() -> dict[str, Any]:
    try:
        import numpy as np  # type: ignore[import-not-found]
        import xgrammar as xg  # type: ignore[import-not-found]
    except ImportError as exc:
        return {
            "available": False,
            "status": "SKIPPED",
            "reason": f"optional dependency missing: {exc.name}",
            "checks": [],
        }

    vocab = [b"a", b"b", b"c", b"</s>"]
    info = xg.TokenizerInfo(vocab, vocab_size=len(vocab))
    compiled = xg.GrammarCompiler(info).compile_grammar(
        xg.Grammar.from_ebnf('root ::= "a" "b"?')
    )

    def allowed(matcher: Any) -> list[int]:
        mask = np.full((1, 1), -1, dtype=np.int32)
        matcher.fill_next_token_bitmask(mask, 0)
        return [t for t in range(len(vocab)) if (mask[0, 0] >> t) & 1]

    parent = xg.GrammarMatcher(compiled)
    initial = allowed(parent)
    parent.accept_token(0)  # 'a'
    after_a = allowed(parent)
    fresh = allowed(xg.GrammarMatcher(compiled))  # copy_without_status analogue
    native_fork = allowed(parent.fork())          # xgrammar's real fork

    checks: list[tuple[str, bool]] = [
        ("initial_only_a", initial == [0]),
        ("after_a_allows_b_and_eos", after_a == [1, 3]),
        ("copy_without_status_restarts_grammar", fresh == [0]),
        ("native_fork_preserves_state", native_fork == [1, 3]),
        ("loss_is_in_deepinfer_copy_not_xgrammar", fresh != native_fork),
    ]
    return {
        "available": True,
        "status": "PASS" if all(ok for _, ok in checks) else "FAIL",
        "compiled_grammar": 'root ::= "a" "b"?',
        "vocab": [v.decode() for v in vocab],
        "initial_allowed": initial,
        "parent_after_a": after_a,
        "child_copy_without_status": fresh,
        "child_native_fork": native_fork,
        "checks": [{"name": n, "ok": ok} for n, ok in checks],
        "assumptions": [
            "xgrammar native fork() is the ground truth for state preservation",
            "DeepInfer copy_without_status creates a fresh InnerMatcher(ctx, ...) (:234-243)",
            "this probe exercises xgrammar only — no CUDA bitmask kernel, no engine loop",
        ],
    }


def register(sub: Any) -> None:
    import argparse

    def cmd(args: argparse.Namespace) -> int:
        import json

        payload = run_probe()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["status"] != "FAIL" else 1

    sp = sub.add_parser("xgrammar-probe", help="real xgrammar SO fork probe (optional dep)")
    sp.set_defaults(func=cmd)
