"""Dense vs sparse attention cost model for DeepSeek V3.2 (DSA).

Reference formulas, not measured throughput.  Convention (same as the audit
report `notes/2026-12-04-deepseek-v3.2-稀疏注意力真实kernel审计.md` §6):

* every matmul counts 2 FLOPs per output element;
* causal halving is IGNORED (upper bound);
* main attention uses the MQA-absorbed shape actually run by FlashMLA sparse
  prefill: head_dim_k = kv_lora_rank + qk_rope_head_dim = 576,
  head_dim_v = kv_lora_rank = 512 (PR #98 README "MQA … 576 with 512");
* indexer logits are computed for EVERY query against EVERY key
  (DeepGEMM PR #200 accelerates them but does not skip any), so the indexer
  term stays O(n^2) even when the main attention is top-k sparse.

Source anchors (DeepSeek-V3.2-Exp @ 87e509a2):
  inference/config_671B_v3.2.json:8   n_heads = 128
  inference/config_671B_v3.2.json:17  kv_lora_rank = 512
  inference/config_671B_v3.2.json:19  qk_rope_head_dim = 64
  inference/config_671B_v3.2.json:23  index_n_heads = 64
  inference/config_671B_v3.2.json:24  index_head_dim = 128
  inference/config_671B_v3.2.json:25  index_topk = 2048
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict


class CostError(ValueError):
    """Invalid cost-model input."""


class CostRow(TypedDict):
    n: int
    keys_per_query_sparse: int
    dense_tflop: float
    sparse_tflop: float
    indexer_tflop: float
    sparse_plus_indexer_tflop: float
    speedup_vs_dense: float
    indexer_dominates: bool
    assumptions: list[str]


@dataclass(frozen=True)
class ModelShape:
    n_heads: int = 128
    kv_lora_rank: int = 512
    qk_rope_head_dim: int = 64
    index_n_heads: int = 64
    index_head_dim: int = 128
    index_topk: int = 2048

    @property
    def head_dim_k(self) -> int:
        return self.kv_lora_rank + self.qk_rope_head_dim

    @property
    def head_dim_v(self) -> int:
        return self.kv_lora_rank

    def validate(self) -> None:
        for name in (
            "n_heads",
            "kv_lora_rank",
            "qk_rope_head_dim",
            "index_n_heads",
            "index_head_dim",
            "index_topk",
        ):
            if getattr(self, name) <= 0:
                raise CostError(f"{name} must be positive")


def attention_flops(n: int, heads: int, dim_k: int, dim_v: int, keys: int) -> int:
    """2 FLOPs per element for QK^T and for AV, over `heads` heads."""
    return 2 * heads * n * keys * (dim_k + dim_v)


def cost_table(n: int, shape: ModelShape | None = None) -> CostRow:
    """Upper-bound FLOPs for one layer at sequence length n.

    dense   : every query attends to all n keys
    sparse  : every query attends to min(n, index_topk) keys
    indexer : every query scores all n keys (never skipped today)
    """
    shape = shape or ModelShape()
    shape.validate()
    if n <= 0:
        raise CostError("sequence length must be positive")
    keys_sparse = min(n, shape.index_topk)
    dense = attention_flops(n, shape.n_heads, shape.head_dim_k, shape.head_dim_v, n)
    sparse = attention_flops(
        n, shape.n_heads, shape.head_dim_k, shape.head_dim_v, keys_sparse
    )
    # Indexer is MQA logits only: q·k scoring, no AV term (one score per
    # query-key pair per index head).  Same formula as the audit verifier:
    # index = 2 * n * n * index_n_heads * index_head_dim.
    indexer = 2 * n * n * shape.index_n_heads * shape.index_head_dim
    total = sparse + indexer
    tf = 1e12
    return {
        "n": n,
        "keys_per_query_sparse": keys_sparse,
        "dense_tflop": round(dense / tf, 1),
        "sparse_tflop": round(sparse / tf, 1),
        "indexer_tflop": round(indexer / tf, 1),
        "sparse_plus_indexer_tflop": round(total / tf, 1),
        "speedup_vs_dense": round(dense / total, 1),
        "indexer_dominates": indexer > sparse,
        "assumptions": [
            "2 FLOPs per matmul element, causal halving ignored (upper bound)",
            "MQA-absorbed head dims 576/512, not MHA 192/128",
            "indexer scores all n keys; top-k selection happens afterwards",
            "one layer; multiply by n_layers for the full model",
        ],
    }


# Report table (§6 of the sparse-kernel audit), used as golden values.
REPORT_TABLE = {
    8192: {"dense": 18.7, "sparse": 4.7, "indexer": 1.1, "total": 5.8, "speedup": 3.2},
    32768: {"dense": 299.0, "sparse": 18.7, "indexer": 17.6, "total": 36.3, "speedup": 8.2},
    131072: {"dense": 4785.0, "sparse": 74.8, "indexer": 281.0, "total": 356.0, "speedup": 13.4},
}


def check_against_report(tolerance: float = 0.015) -> list[tuple[str, bool]]:
    """Compare cost_table() with the published report within tolerance."""
    results = []
    for n, expected in REPORT_TABLE.items():
        row = cost_table(n)
        pairs: list[tuple[str, float, float]] = [
            ("dense", row["dense_tflop"], expected["dense"]),
            ("sparse", row["sparse_tflop"], expected["sparse"]),
            ("indexer", row["indexer_tflop"], expected["indexer"]),
            ("total", row["sparse_plus_indexer_tflop"], expected["total"]),
            ("speedup", row["speedup_vs_dense"], expected["speedup"]),
        ]
        for name, got, want in pairs:
            ok = abs(got - want) <= tolerance * max(abs(want), 1e-9)
            results.append((f"report_{n}_{name}", ok))
    return results
