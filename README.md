# deepseek-v41-cpu-lab

CPU-verifiable reference formulas for DeepSeek V4.1 runtime mechanisms — no GPU, no checkpoint, no torch. Zero third-party dependencies (Python ≥ 3.10 stdlib only).

Companion to the source-level review at [aidless/deepseek-ai-source-review](https://github.com/aidless/deepseek-ai-source-review): that repo audits what DeepInfer *does*; this repo turns its key formulas into small, testable functions you can run anywhere.

## What it computes (Day 1 slice)

| command | mechanism | key facts |
|---|---|---|
| `v41lab kv-layout` | KV cache byte layout | 528 / 288 / 68 B per token (E4M3 / FP4 / index-FP4); SWA ring = window + backtracking; state slot padded to 32 B; paged block requires `block_size % ratio == 0` |
| `v41lab yoco` | YOCO prefill truncation | `mask` keeps every query row and narrows visibility; `compact` removes rows older than the keep rectangle but always keeps ≥1 placeholder per chunk; CP mirror pads to `2·ceil(keep/(2·cp))` rows per rank |
| `v41lab selftest` | built-in checks | 20 named checks, one PASS line each, non-zero exit on any failure |

Every command prints JSON (or `--format markdown`) and exits non-zero on invalid input — fail-closed by default.

## Quick start

```bash
git clone https://github.com/aidless/deepseek-v41-cpu-lab.git
cd deepseek-v41-cpu-lab

python3 -m v41lab selftest                       # 20 checks
python3 -m unittest discover -s tests            # 21 unit tests
python3 -m v41lab kv-layout --backtracking 7     # ring=135, state slot=213,888 B
python3 -m v41lab yoco --length 16 --keep 5      # compact keeps [11..15]
python3 -m v41lab yoco --length 40 --keep 5 --chunk-start 16 --chunk-len 4
                                                 # old chunk still keeps 1 placeholder
```

No install step needed; `pip install -e .` is optional (adds the `v41lab` console script).

## Provenance

Formulas are transcribed from `deepseek-ai/DeepInfer` @ `68f0edbe7f273b2465303b014a5b763b0d3643df`:

- byte profiles: `deepinfer/model_executor/layers/tilelang_ops/cache_common.py` (`V41_FORMAT` 528 B, `V41_FP4_FORMAT` 288 B, `FP4_INDEX_KV_FORMAT` 68 B)
- state alignment / SWA ring: `deepinfer/worker/cache_engine.py` (`StateBlock`, `_align_to_multiple`, `get_inference_swa_block_size`)
- ratio guard: `csrc/engine/input_metadata/prepare_tensor_input_v4.cpp:3-9` (`check_compress_ratios`)
- YOCO mask lower bound & compact clip: same file, `yoco_swa_visibility` (`:161-180`) and compact plan (`:244-256`)
- CP mirror padding: same file (`:185-227`)

Full audit reports (with `path:line` anchors and CPU evidence) live in the companion site:
[KV layout](https://aidless.github.io/deepseek-ai-source-review/reports/kv-cache-layout.html) ·
[YOCO](https://aidless.github.io/deepseek-ai-source-review/reports/yoco-prefill.html).

## Scope & honesty

- These are **reference formulas**, not a reimplementation of DeepInfer kernels. The production C++/CUDA paths were not executed here.
- `kv-layout` covers the SWA state slot and a uniform-ratio paged block; compressed-state tensors and mixed-ratio/index layouts are explicitly listed as assumptions in the JSON output.
- No performance numbers are claimed. Structural bounds only.

## Roadmap (not yet implemented)

`sparse-cost` (dense vs top-k vs indexer FLOPs), `dflash` (p/q acceptance + residual rejection), `so-fork` (structured-output fork state-loss probe). Each will ship with its own named checks before landing.

## License

MIT
