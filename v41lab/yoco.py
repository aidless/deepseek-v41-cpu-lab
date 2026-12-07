"""YOCO prefill truncation formulas, independent of CUDA/C++.

Two modes are modelled:

* ``mask`` keeps every query row and only narrows the sliding-window visibility.
* ``compact`` removes query rows that are older than the keep rectangle.

The formulas are a CPU reference for DeepInfer's
``prepare_tensor_input_v4.cpp`` and ``yoco.py``; they are not a reimplementation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class YocoError(ValueError):
    """Raised when a truncation request cannot be represented."""


def mask_visibility(
    length: int, window: int, keep_tokens: int, position: int
) -> tuple[int, int] | None:
    """Return ``[lo, hi)`` absolute key positions visible to ``position``.

    The lower bound is ``max(position-window+1, length-keep_tokens, 0)``.
    ``None`` means the row attends to no key.
    """
    if length <= 0 or window <= 0 or keep_tokens < 0:
        raise YocoError("invalid length/window/keep_tokens")
    if not 0 <= position < length:
        raise YocoError("position out of range")
    rect_start = max(0, length - keep_tokens)
    lo = max(position - window + 1, rect_start, 0)
    hi = position + 1
    if lo >= hi:
        return None
    return lo, hi


@dataclass(frozen=True)
class CompactPlan:
    length: int
    chunk_start: int
    chunk_len: int
    keep_tokens: int
    clip: int
    kept_positions: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "length": self.length,
            "chunk_start": self.chunk_start,
            "chunk_len": self.chunk_len,
            "keep_tokens": self.keep_tokens,
            "clip": self.clip,
            "kept_positions": list(self.kept_positions),
            "kept_count": len(self.kept_positions),
        }


def compact_plan(
    length: int, keep_tokens: int, chunk_start: int = 0, chunk_len: int | None = None
) -> CompactPlan:
    """Return the compact query rows for one chunk.

    ``clip = clamp(length - keep_tokens - chunk_start, 0, chunk_len - 1)``.
    The upper clamp is why a chunk entirely before the keep rectangle still
    retains its last token as a placeholder.
    """
    if length <= 0 or keep_tokens < 0:
        raise YocoError("invalid length/keep_tokens")
    if chunk_len is None:
        chunk_len = length - chunk_start
    if chunk_start < 0 or chunk_len <= 0 or chunk_start + chunk_len > length:
        raise YocoError("chunk out of range")
    clip = min(max(length - keep_tokens - chunk_start, 0), chunk_len - 1)
    start = chunk_start + clip
    stop = chunk_start + chunk_len
    return CompactPlan(
        length=length,
        chunk_start=chunk_start,
        chunk_len=chunk_len,
        keep_tokens=keep_tokens,
        clip=clip,
        kept_positions=tuple(range(start, stop)),
    )


def compact_cp_rows(keep_len: int, cp_size: int) -> dict[str, int]:
    """Rows per rank after the 2*rank zigzag mirror for a compact segment."""
    if keep_len <= 0:
        raise YocoError("keep_len must be positive")
    if cp_size <= 0:
        raise YocoError("cp_size must be positive")
    padded_per_rank = 2 * ((keep_len + 2 * cp_size - 1) // (2 * cp_size))
    return {
        "keep_len": keep_len,
        "cp_size": cp_size,
        "padded_per_rank": padded_per_rank,
        "total_rows": padded_per_rank * cp_size,
    }
