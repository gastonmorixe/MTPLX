# Fork changes

This repository is a fork of [MTPLX](https://github.com/youssofal/mtplx) by
Youssof Altoukhi, licensed under Apache 2.0. The `NOTICE` file and its
attribution requirement apply to this fork.

As required by Apache 2.0 section 4(b), this file states that the files below
were modified in this fork, starting from upstream commit `b16e30ee`
(MTPLX 2.13.3).

Fork: https://github.com/gastonmorixe/MTPLX, branch `feat/qwen4-moe` (the current version). Upstream pull request: https://github.com/youssofal/MTPLX/pull/744, branch `qwen4-moe-upstream`, with the same code without the fork's version number and start banner.

Problems with this fork or this pack: please do not report them to upstream MTPLX, which does not support it. The Community tab of the model page (https://huggingface.co/gastonmorixe/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16/discussions) is open for them. No support is promised.

## Purpose

Run the Qwen4 open series (`model_type: qwen4_moe`, first `Qwen/Qwen4-35B-A3B`)
on MTPLX with its native MTP head, including on M1 and M2 Macs.

## Summary of changes

- **Family alias.** `qwen4_moe` / `qwen4_moe_text` load on the existing
  `qwen4_exp` (Qwen 3.8 Flash Next) model code through one predicate in
  `mtplx/qwen4_family.py`. Registry, signature, runtime loader, server and
  CLI checks use it.
- **Shape-generic kernels.** Metal kernels that assumed Flash Next sizes
  (hidden 2560, 512 experts, top-10) now take the model geometry, and use
  threadgroups of at most 256 threads so they run on M1 and M2 GPUs:
  `hyper_connection_v3`, `gdn_step_fused`, `gdn_conv_norm`,
  `gdn_prefill_prework`, `hc_prefill`, the stage-3 MoE kernels
  (`qwen4_m4_*`), the fused QSA KV gather and the verify RoPE glue.
- **Dual-width compiled verify.** The fixed verify lane compiles width 3
  (depth 2) and width 4 (depth 3).
- **MTP.** `mtp_depth` is forwarded to the draft head. Optional:
  `MTPLX_QWEN4_MTP_INDEX_SHARE` (off by default).
- **Forge.** Tokenizer and chat template promotion from `tokenizer-compat/`,
  `auto_map` stripped from JSON side files, `LICENSE`/`NOTICE` copied,
  publish order fix, acceptance reporting from serve stats, metadata stamps
  for `qwen4_moe` packs.
- **Reasoning effort.** A codec for `qwen4_moe` that matches its chat
  template (levels xhigh, high, low).
- **Catalog.** Local preview entries for Qwen4-35B-A3B packs.
- **Tests.** New `tests/test_qwen4_moe_*.py` and related files. Some
  existing tests were updated for the dual-width verify behaviour (each
  change has a comment).
- **Fork identity.** Version 2.13.3.1, a "Powered by MTPLX" line in the
  `mtplx serve` start banner, and a fork notice at the top of the README.

`git diff b16e30ee..feat/qwen4-moe` lists every modified file.
