"""so-fork: structured-output fork state-loss probe (CPU reference).

DeepInfer's scheduler forks requests via `fork_seq` (csrc/engine/scheduler.hpp
@ 68f0edbe :1191-1193), which takes the parent's SO matcher and calls
`copy_without_status()` (deepinfer/structure_output/matcher.py:234-243).
That copy keeps the grammar/EOS/trigger/bound *definitions* but resets all
*progress* state: trigger_progress=0, _progress_history=[], tokens_in_matcher=0,
tokens_after_eos=-1, tokens_after_bound=-1.

Because the child starts with so_status=1 and never replays the parent's
prefix (deepinfer/structure_output/mask.py:121-128 only promotes status 1→2),
the grammar constraint silently restarts from the fork point — the child can
accept tokens the parent's grammar would reject, and rollback requests exceed
the (now empty) trigger history.

This module reproduces that loss with an explicit state record and checks
which fields survive a "copy_without_status" — so the defect is executable,
not anecdotal.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import TypedDict


@dataclass
class SoMatcherState:
    # definition plane (survives copy_without_status)
    grammar: tuple[str, ...]      # stand-in for the compiled xgrammar context
    eos_token_id: int
    mask_after_eos: tuple[int, ...]
    trigger_tokens: tuple[int, ...]
    bound_token_id: int | None
    aborted_msg: str | None = None
    # progress plane (RESET by copy_without_status)
    trigger_progress: int = 0
    progress_history: list[int] = field(default_factory=list)
    tokens_in_matcher: int = 0
    tokens_after_eos: int = -1
    tokens_after_bound: int = -1


DEFINITION_FIELDS = ("grammar", "eos_token_id", "mask_after_eos",
                     "trigger_tokens", "bound_token_id", "aborted_msg")
PROGRESS_FIELDS = tuple(
    f.name for f in fields(SoMatcherState) if f.name not in DEFINITION_FIELDS
)


class ForkReport(TypedDict):
    child_so_status: int
    prefix_replayed: bool
    progress_fields_reset: dict[str, bool]
    definition_fields_kept: dict[str, bool]


def copy_without_status(st: SoMatcherState) -> SoMatcherState:
    """Mirror of matcher.py:234-243: definitions kept, progress reset."""
    return SoMatcherState(
        grammar=st.grammar,
        eos_token_id=st.eos_token_id,
        mask_after_eos=st.mask_after_eos,
        trigger_tokens=st.trigger_tokens,
        bound_token_id=st.bound_token_id,
        aborted_msg=st.aborted_msg,
    )


def copy_with_state(st: SoMatcherState) -> SoMatcherState:
    """The fix direction: also carry the progress plane."""
    return replace(st)


def fork(parent: SoMatcherState, child_so_status: int = 1) -> tuple[SoMatcherState, ForkReport]:
    """scheduler.hpp:1191-1193 semantics, plus an observability report."""
    child = copy_without_status(parent)
    report: ForkReport = {
        "child_so_status": child_so_status,
        "prefix_replayed": False,  # mask.py:121-128: status 1 only promotes to 2
        "progress_fields_reset": {
            f: getattr(parent, f) != getattr(child, f)
            for f in PROGRESS_FIELDS
        },
        "definition_fields_kept": {
            f: getattr(parent, f) == getattr(child, f)
            for f in DEFINITION_FIELDS
        },
    }
    return child, report


def rollback_exceeds_history(child: SoMatcherState, steps: int) -> bool:
    """matcher.py:223-232 — empty history makes rollback fail."""
    return steps > len(child.progress_history)
