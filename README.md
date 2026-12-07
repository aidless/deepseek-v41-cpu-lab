# deepseek-v41-cpu-lab

CPU-verifiable reference formulas for DeepSeek V4.1 runtime mechanisms — no GPU, no checkpoint, no torch. Zero third-party dependencies (Python ≥ 3.10 stdlib only).

Companion to the source-level review at [aidless/deepseek-ai-source-review](https://github.com/aidless/deepseek-ai-source-review): that repo audits what DeepInfer *does*; this repo turns its key formulas into small, testable functions you can run anywhere.

## What it computes

| command | mechanism | key facts |
|---|---|---|
| `v41lab kv-layout` | KV cache byte layout | 528 / 288 / 68 B per token (E4M3 / FP4 / index-FP4); SWA ring = window + backtracking; state slot padded to 32 B; paged block requires `block_size % ratio == 0` |
| `v41lab yoco` | YOCO prefill truncation | `mask` keeps every query row and narrows visibility; `compact` removes rows older than the keep rectangle but always keeps ≥1 placeholder per chunk; CP mirror pads to `2·ceil(keep/(2·cp))` rows per rank |
| `v41lab sparse-cost` | V3.2 DSA attention cost | dense vs top-k sparse vs indexer FLOPs at 8K/32K/128K; matches the audit report table within 1.5%; indexer stays O(n²) and dominates at 131K |
| `v41lab golden` | production-vs-reference framework | compares a real DeepInfer golden JSON against the CPU reference; **BLOCKED (exit 3)** when SM100/nvcc/golden file is missing — never a fake PASS |
| `v41lab crosscheck` | block-model alignment with [paged-kv](https://github.com/aidless/paged-kv) | 1,459 slot-arithmetic checks across (block_size, ratio, position); optionally runs paged-kv's own C++ suites (74 + 133 checks) |
| `v41lab dflash` | DFlash speculative sampling | exact `min(1,p/q)` acceptance, residual `norm(max(0,p−q))` rejection, heights CDF, and the marginal-equals-target identity (rational arithmetic, no float tolerance) |
| `v41lab so-fork` | structured-output fork probe | reproduces `copy_without_status()` losing trigger progress / matcher count / history; shows the child silently restarts the grammar and deep rollback fails |
| `v41lab report` | one-page evidence | self-contained HTML (or Markdown) with all 8 commands, assumptions, commands, and BLOCKED reasons |
| `v41lab xgrammar-probe` | real xgrammar SO fork probe | optional dependency: shows `copy_without_status` child mask `[0]` vs native `fork()` `[1,3]`; SKIPPED if xgrammar absent |
| `v41lab provenance` | source drift gate | reads pinned DeepInfer source (10 checks) and, when `--v32/--flashmla/--deepgemm` are given, the V3.2 config + PR #98 sparse kernels + PR #200 logits + DFlash sampler (27 formula checks + one revision check per optional source = 30); revisions come from [`v41lab/pins.json`](v41lab/pins.json), a wrong extra-source HEAD or an unknown source name is DRIFT; DRIFT exit 1, missing source BLOCKED exit 3 |
| `v41lab selftest` | built-in checks | 53 named checks, one PASS line each, non-zero exit on any failure |

## Continuous drift detection

`.github/workflows/ci.yml` runs a dedicated `provenance` job on every push/PR
and daily at 03:17 UTC (plus manual `workflow_dispatch`). Every revision it
fetches is read out of [`v41lab/pins.json`](v41lab/pins.json) at run time — the
workflow restates no SHA, so bumping a pin is a one-line change in one file,
and the manifest ships inside the wheel (`package-data`) so an installed copy
still knows what it audits. The job checks out the four pinned trees, asserts
each `git rev-parse HEAD` against the manifest, runs `v41lab provenance` (PASS
only), then proves the gate is load-bearing: a copied package with the pin
rewritten to `000…0` must exit 1 with `commit.pinned` in `failed`. The tamper
suites (`tests/test_provenance.py`, `tests/test_provenance_extra.py`) then
mutate `index_topk`, the `topk % (2*B_TOPK)` alignment, a `torch::empty`
logits allocation, and the `p_star` line — each must produce DRIFT — and check
that a wrong optional-source HEAD or a misspelled source name reddens the gate
instead of silently dropping checks. If a future formula change lands upstream,
flip the pin in a deliberate commit rather than letting the daily job go red
unexplained.

```bash
W=$PWD/..   # sibling research workspace
v41lab provenance --source $W/notes/deepseek-ai-deep/repos/DeepInfer \
  --v32 $W/notes/deepseek-ai-deep/repos/DeepSeek-V3.2-Exp \
  --flashmla $W/.agent-memory/assets/notes/deepseek-ai-deep/pr-audit/FlashMLA-pr98 \
  --deepgemm $W/.agent-memory/assets/notes/deepseek-ai-deep/pr-audit/DeepGEMM-pr200
# => PASS, 30 checks
```

Every command prints JSON (or `--format markdown`) and exits non-zero on invalid input — fail-closed by default.

## Quick start

```bash
git clone https://github.com/aidless/deepseek-v41-cpu-lab.git
cd deepseek-v41-cpu-lab

python3 -m v41lab selftest                       # 53 checks
python3 -m unittest discover -s tests            # 95 unit tests
python3 -m v41lab kv-layout --backtracking 7     # ring=135, state slot=213,888 B
python3 -m v41lab yoco --length 16 --keep 5      # compact keeps [11..15]
python3 -m v41lab yoco --length 40 --keep 5 --chunk-start 16 --chunk-len 4
                                                 # old chunk still keeps 1 placeholder
python3 -m v41lab sparse-cost                    # 8K/32K/128K FLOPs table
python3 -m v41lab golden --list                  # cases + how to produce goldens
python3 -m v41lab crosscheck --paged-kv-repo ../paged-kv   # + C++ suites
python3 -m v41lab dflash --p 5,2,3 --q 1,4,5     # 3/5 expected acceptance
python3 -m v41lab so-fork                        # child_progress=0, rollback fails
python3 -m v41lab dflash --p 5,2,3 --q 1,4,5 --outside 2   # x=-1 outside mass
python3 -m v41lab report --out docs/evidence.html         # one-page evidence
python3 -m v41lab xgrammar-probe                          # real matcher fork (optional)
python3 -m v41lab provenance --source /path/to/DeepInfer   # drift gate (0=PASS/1=DRIFT/3=BLOCKED)
```

No install step needed; `pip install -e .` is optional (adds the `v41lab` console script).

## Provenance

Formulas are transcribed from `deepseek-ai/DeepInfer` @ `68f0edbe7f273b2465303b014a5b763b0d3643df`:

- byte profiles: `deepinfer/model_executor/layers/tilelang_ops/cache_common.py` (`V41_FORMAT` 528 B, `V41_FP4_FORMAT` 288 B, `FP4_INDEX_KV_FORMAT` 68 B)
- state alignment / SWA ring: `deepinfer/worker/cache_engine.py` (`StateBlock`, `_align_to_multiple`, `get_inference_swa_block_size`)
- ratio guard: `csrc/engine/input_metadata/prepare_tensor_input_v4.cpp:3-9` (`check_compress_ratios`)
- YOCO mask lower bound & compact clip: same file, `yoco_swa_visibility` (`:161-180`) and compact plan (`:244-256`)
- CP mirror padding: same file (`:185-227`)
- sparse-cost shape: `DeepSeek-V3.2-Exp/inference/config_671B_v3.2.json:8,17,19,23-25`; MQA-absorbed dims 576/512 per FlashMLA PR #98 README; golden table from the [sparse-kernel audit](https://aidless.github.io/deepseek-ai-source-review/reports/sparse-kernel.html) §6
- slot convention: `paged-kv/include/kv/block_manager.h:63` vs DeepInfer `get_kv_index.py:60-77`

Full audit reports (with `path:line` anchors and CPU evidence) live in the companion site:
[KV layout](https://aidless.github.io/deepseek-ai-source-review/reports/kv-cache-layout.html) ·
[YOCO](https://aidless.github.io/deepseek-ai-source-review/reports/yoco-prefill.html).

## Optional dependency

`xgrammar-probe` is the only command that uses a third-party library. When
`xgrammar` is not installed it reports `SKIPPED` (exit 0) — never a silent pass.
All seven other commands remain zero-dependency stdlib-only.

## Scope & honesty

- These are **reference formulas**, not a reimplementation of DeepInfer kernels. The production C++/CUDA paths were not executed here.
- `kv-layout` covers the SWA state slot and a uniform-ratio paged block; compressed-state tensors and mixed-ratio/index layouts are explicitly listed as assumptions in the JSON output.
- No performance numbers are claimed. Structural bounds only.

## Roadmap (not yet implemented)

SM100 golden files remain BLOCKED until real hardware is available — the framework reports that honestly (exit 3). Next candidates: a golden-file producer for SM100, and extending `xgrammar-probe` to DeepInfer's trigger/bound wrapper (needs `deepinfer` on PYTHONPATH).

## License

MIT
