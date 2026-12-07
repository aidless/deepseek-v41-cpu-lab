"""Byte-level KV-cache layout formulas used by DeepInfer V4.1.

The constants below are read from DeepInfer's ``cache_common.py`` at the pinned
commit.  This module deliberately works on formulas and metadata only: it does
not import torch, CUDA, or any DeepSeek checkpoint.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# token-interleaved [data | scale] bytes, copied from DeepInfer cache_common.py
BYTES_PER_TOKEN = {
    "v41": 528,       # E4M3, 512 elements, 32-byte scale
    "v41_fp4": 288,   # E2M1, 512 elements, 16-byte scale
    "index_fp4": 68,  # E2M1, 128 elements, 32-byte scale
}
STATE_ALIGN = 32
KVSTORE_GRAIN = 128


class LayoutError(ValueError):
    """Raised when a layout cannot be represented by the kernel contract."""


def align_up(value: int, alignment: int) -> int:
    """Round ``value`` up to a positive multiple of ``alignment``."""
    if value < 0:
        raise LayoutError("value must be non-negative")
    if alignment <= 0:
        raise LayoutError("alignment must be positive")
    return ((value + alignment - 1) // alignment) * alignment


def swa_ring_tokens(window: int, backtracking: int) -> int:
    """Number of token slots in a sliding-window ring per state sequence."""
    if window <= 0:
        raise LayoutError("window must be positive")
    if backtracking < 0:
        raise LayoutError("backtracking must be non-negative")
    return window + backtracking


def state_slot_bytes(
    swa_layers: int,
    window: int,
    backtracking: int,
    bytes_per_token: int = BYTES_PER_TOKEN["v41"],
) -> int:
    """Bytes for one state slot: SWA layers, each padded to 32 bytes."""
    if swa_layers <= 0:
        raise LayoutError("swa_layers must be positive")
    ring = swa_ring_tokens(window, backtracking)
    per_layer = align_up(ring * bytes_per_token, STATE_ALIGN)
    return per_layer * swa_layers


def paged_block_bytes(
    layers: int,
    block_size: int,
    compress_ratio: int,
    bytes_per_token: int = BYTES_PER_TOKEN["v41"],
) -> int:
    """Bytes for one paged KV block when every layer has the same ratio.

    ``block_size`` is measured in uncompressed tokens.  The kernel stores
    ``block_size // ratio`` compressed tokens per page; a non-divisible ratio
    is rejected by DeepInfer's startup guard.
    """
    if layers <= 0:
        raise LayoutError("layers must be positive")
    if block_size <= 0:
        raise LayoutError("block_size must be positive")
    if compress_ratio <= 0 or compress_ratio & (compress_ratio - 1):
        raise LayoutError("compress_ratio must be a positive power of two")
    if block_size % compress_ratio:
        raise LayoutError("block_size must be divisible by compress_ratio")
    token_per_block = block_size // compress_ratio
    return token_per_block * bytes_per_token * layers


@dataclass(frozen=True)
class KvLayout:
    window: int
    backtracking: int
    swa_layers: int
    compress_layers: int
    block_size: int
    compress_ratio: int
    ring_tokens: int
    state_slot_bytes: int
    paged_block_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "window": self.window,
            "backtracking": self.backtracking,
            "swa_layers": self.swa_layers,
            "compress_layers": self.compress_layers,
            "block_size": self.block_size,
            "compress_ratio": self.compress_ratio,
            "bytes_per_token": BYTES_PER_TOKEN["v41"],
            "state_align": STATE_ALIGN,
            "kvstore_grain": KVSTORE_GRAIN,
            "ring_tokens": self.ring_tokens,
            "state_slot_bytes": self.state_slot_bytes,
            "paged_block_bytes": self.paged_block_bytes,
            "assumptions": [
                "SWA state slot only; compressed state tensors are not included",
                "paged block uses V41 528 B/token and no index KV",
                "all paged layers share compress_ratio",
            ],
        }


def build_layout(
    window: int = 128,
    backtracking: int = 0,
    swa_layers: int = 3,
    compress_layers: int = 1,
    block_size: int = 128,
    compress_ratio: int = 2,
) -> KvLayout:
    ring = swa_ring_tokens(window, backtracking)
    return KvLayout(
        window=window,
        backtracking=backtracking,
        swa_layers=swa_layers,
        compress_layers=compress_layers,
        block_size=block_size,
        compress_ratio=compress_ratio,
        ring_tokens=ring,
        state_slot_bytes=state_slot_bytes(swa_layers, window, backtracking),
        paged_block_bytes=paged_block_bytes(
            compress_layers, block_size, compress_ratio
        ),
    )
