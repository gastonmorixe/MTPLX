# Qwen4-35B-A3B decode speed experiment

> **Old document, 2026-12-09.** The three decode paths are now in the default branch `qwen4` and on by default on M1 and M2 Macs. For the current settings, see the [serving guide](qwen4-35b-a3b-serving.md).

Branch `exp/qwen4-decode-speed`. It adds three experimental decode paths for `Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16` and one MLX setting. Each path is off by default. With no environment variables set, this branch runs the same code as `feat/qwen4-moe` at `c98ce25a`.

This is an experiment. It is not a release. Only one Mac was tested: M1 Ultra, 64 GB, MLX 0.32.2.

## How to use it

Set five environment variables on the `mtplx serve` process:

```sh
MLX_MAX_OPS_PER_BUFFER=400 \
MLX_MAX_MB_PER_BUFFER=400 \
MTPLX_R05_ATTN_SPLIT=1 \
MTPLX_R09_HC=1 \
MTPLX_R10_VERIFY=1 \
uv run mtplx serve --model ~/.mtplx/models/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16 \
  --profile sustained --depth 3 --no-stats-footer
```

| Variable | What it does |
|---|---|
| `MLX_MAX_OPS_PER_BUFFER=400`, `MLX_MAX_MB_PER_BUFFER=400` | MLX settings, no code. MLX puts more work in each Metal command buffer, so the CPU encodes the next part while the GPU runs. Set both. It also works on `feat/qwen4-moe` |
| `MTPLX_R05_ATTN_SPLIT=1` | Decode with one row: the hyper-connection and MoE parts of the 10 attention layers join the compiled layer runs. Only `self_attn` stays eager |
| `MTPLX_R09_HC=1` | Decode with one row: a new hyper-connection read kernel (`mtplx/kernels/r09_hc.py`). It removes a normalization step that the v3 kernel repeated in each threadgroup |
| `MTPLX_R10_VERIFY=1` | MTP verify with 2 to 4 rows: the same kernel for more rows (`mtplx/kernels/r10_hc_rows.py`). It reads the weights once for all rows |

The two MLX variables alone give most of the plain-decode gain and do not change any output.

## Measured speed

`mtplx serve`, M1 Ultra 64 GB, 24 coding prompts (`calibration_coding.jsonl`), 256 tokens, thinking off, profile `sustained`, 2026-12-09. Base: `c98ce25a` with no variables.

| Mode | Base tok/s | All five variables | Gain | Faster prompts |
|---|---|---|---|---|
| Depth 3, temperature 0 | 81.5 (79.9 in a second run) | 88.7 | +8.9% to +11.1% | 23 of 24 |
| No MTP, temperature 0 | 43.6 | 54.6 | +25.2% | 24 of 24 |
| Depth 3, temperature 1.0 (6 prompts) | 88.0 | 101.9 | +15.8% | 6 of 6 |

Only the two MLX variables (same method): no MTP 42.8 to 47.9 (+11.8%), depth 3 81.1 to 85.0 (+4.9%), text equal on 24 of 24 prompts.

Peak memory is 0.6 GiB higher. Draft acceptance does not change, so the gain comes from a shorter step.

## What changes in the output

- No MTP: the output is equal to base on 24 of 24 prompts. R05 and R09 were equal to base in all tests.
- Depth 3: the output text differs from base on 20 of 24 prompts at temperature 0. The cause is R10. The verify read now uses the 8-bit hyper-connection weights that plain decode already uses, not the fp16 weights. In one verify forward on 4 prompts, the logits moved by 0.95 to 1.39, and the most likely token was the same in 16 of 16 rows. The accept rule does not change, so the output still comes from the verify forward.
- One side effect: with R10, the depth-3 text equals the no-MTP text on 16 of 24 prompts (64 tokens), against 11 of 24 at base.

To keep the depth-3 output of base, leave out `MTPLX_R10_VERIFY`. The depth-3 gain is then about 5%.

## Not tested

- Other Macs. On M3 and later the v3 kernel uses other thread counts, so the R09 and R10 gates may select another path.
- Long context with the new kernels.
- More than one request at a time.
- Prefill. These paths change only decode. Prefill was measured at 1,018 to 1,249 tok/s for 1K to 32K prompts, with or without the MLX variables.
