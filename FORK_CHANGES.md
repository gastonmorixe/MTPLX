# Fork changes

This repository is a fork of [MTPLX](https://github.com/youssofal/mtplx) by
Youssof Altoukhi, licensed under Apache 2.0. The `NOTICE` file and its
attribution requirement apply to this fork.

As required by Apache 2.0 section 4(b), this file states that the files in
[Modified upstream files](#modified-upstream-files) were changed in this fork.
The base is upstream commit `b16e30ee` (MTPLX 2.13.3).

- Fork: https://github.com/gastonmorixe/MTPLX, default branch `qwen4`.
- State of this file: 2026-12-25.
- All changes: `git diff b16e30ee..qwen4`
- All commits: `git log b16e30ee..qwen4`

The code up to version 2.13.3.1 was also offered upstream, without the version
number and the start banner, as
[PR 744](https://github.com/youssofal/MTPLX/pull/744) (branch
`qwen4-moe-upstream`). It was closed on 2026-12-10 without a merge, because
upstream MTPLX 3.0.0 has its own support for this model. The later changes in this
file are not in that PR.

Upstream does not support this fork or its model pack. Please do not report
problems with them to upstream. Use the
[Community tab of the model page](https://huggingface.co/gastonmorixe/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16/discussions).
No support is promised.

## Purpose

Run the Qwen4 open series (`model_type: qwen4_moe`, first `Qwen/Qwen4-35B-A3B`)
on MTPLX with its native MTP head, with a focus on M1 and M2 Macs. Only one Mac
was tested: a Mac Studio with M1 Ultra (20-core CPU, 48-core GPU, 64 GB).

## Changes up to 2026-12-07 (version 2.13.3.1)

- **Model family.** `qwen4_moe` and `qwen4_moe_text` load on the existing
  `qwen4_exp` (Qwen 3.8 Flash Next) model code. One check in
  `mtplx/qwen4_family.py` decides this for the loader, registry, server and CLI.
- **Kernel sizes.** Metal kernels that assumed the Flash Next sizes now take the
  sizes of the model. On M1 and M2 they use at most 256 threads in each
  threadgroup. This covers `hyper_connection_v3`, `gdn_step_fused`,
  `gdn_conv_norm`, `gdn_prefill_prework`, `hc_prefill`, the stage-3 MoE kernels
  (`qwen4_m4_*`), the QSA KV gather and the RoPE step of the verify pass.
- **Compiled verify.** For `qwen4_moe`, the verify pass is compiled for 3 rows
  (depth 2) and 4 rows (depth 3). Flash Next keeps its one width of 4.
- **MTP.** The draft depth is passed to the draft head. The optional
  `MTPLX_QWEN4_MTP_INDEX_SHARE` is off by default.
- **Forge.** It takes the tokenizer and chat template from `tokenizer-compat/`,
  removes `auto_map` from JSON side files, and copies `LICENSE` and `NOTICE`.
  The publish order, the acceptance report and the metadata of `qwen4_moe`
  packs were also changed.
- **Reasoning effort.** The levels for `qwen4_moe` are `xhigh`, `high` and
  `low`, as in its chat template.
- **Catalog.** Preview entries for the Qwen4-35B-A3B packs.
- **Serving guide.** [docs/qwen4-35b-a3b-serving.md](docs/qwen4-35b-a3b-serving.md)
  has the settings, the measurements and the known issues.
- **Fork identity.** Version 2.13.3.1, a "Powered by MTPLX" line in the start
  banner of `mtplx serve`, and a fork notice at the top of the README.

## Changes since 2026-12-07

The version number is still 2.13.3.1.

### Faster decode paths: R05, R09 and R10

Commits `24cbdafc`, `a916fc25`, `cc8b17b5`. These three paths are on by default
on M1 and M2, and off on M3 and newer. Set a variable to `0` or `1` to override
the default.

| Variable | What it changes |
|---|---|
| `MTPLX_R05_ATTN_SPLIT` | One-row decode: only the attention itself stays outside the compiled layer runs |
| `MTPLX_R09_HC` | One-row decode: a new kernel for the hyper-connection read (`mtplx/kernels/r09_hc.py`) |
| `MTPLX_R10_VERIFY` | MTP verify with 2 to 4 rows: the same method for more rows (`mtplx/kernels/r10_hc_rows.py`) |

R10 can change the text at temperature 0. It reads the 8-bit hyper-connection
weights that one-row decode already uses, not the FP16 weights. In the test of
2026-12-09, the depth 3 text was different on 20 of 24 prompts. Without MTP, the
text was equal on 24 of 24. Details:
[docs/qwen4-decode-speed-exp.md](docs/qwen4-decode-speed-exp.md). That guide was
written before the paths became the default on M1 and M2.

### Threadgroup limit for M1 and M2

Commit `4a868c66`, a port of the fix for upstream issue #758. Some Metal kernels
that use many registers cannot run with 512 threads in a threadgroup on M1 and
M2. The R09 and R10 kernels now use at most 256 there. The QSA block selector
that needs 512 threads is off on these Macs, and the eager selector does the
work. M3 and newer keep the same launches.

### Faster prefill for long prompts: QSA with GQA=8

Commit `42adec8a`. The native QSA prefill kernel accepted only 24 query heads
over 2 KV heads (GQA=12, Flash Next). It now also accepts 16 over 2 (GQA=8),
which Qwen4-35B-A3B has.

- `uv sync` does not build this kernel. Build it by hand:
  [native_extensions/qsa_kernels/README.md](native_extensions/qsa_kernels/README.md).
  Without it, the server uses a slower path.
- By default it starts at 32,768 tokens of context.
  `MTPLX_QSA_PREFILL_DIRECT_MIN_CONTEXT` and
  `MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT` change that.

### Experiment: buffer size limit by phase

Off by default. `MTPLX_DECODE_BUFFER_RULE=dynamic` keeps the command-buffer size
limit of MLX during prefill and lifts it during decode, only for `qwen4_moe`
models (`mtplx/engine/buffer_limits.py`). Numbers and limits:
[docs/qwen4-35b-a3b-serving.md](docs/qwen4-35b-a3b-serving.md).

### Strict tool-call grammar

Commits `e14197df`, `b73f4b8f`, `cc8b17b5`. `MTPLX_TOOL_CALL_STRICT=1` makes the
model write only valid tool calls. It is off by default and needs `llguidance`,
which `uv sync --extra server` installs.

- Before, strict mode forced JSON calls on every model. Now it uses the native
  XML form (`<function=...>`, `<parameter=...>`) when the tokenizer or the chat
  template of the model has it. `MTPLX_TOOL_CALL_STRICT_FORMAT=json|qwen_xml`
  overrides the choice.
- The XML grammar allows only declared tools and forces required parameters.
- `tool_choice: "required"` works in strict mode.
- The server refuses to start when strict mode is on and `llguidance` is missing.
- The limit for lexer states is now 2,000,000. `MTPLX_MAX_LEXER_STATES` changes it.

Plan and results: [research/qwen4-xml-strict-tools](research/qwen4-xml-strict-tools).

### New reader for native tool calls

Commits `f73c4a27` to `6e05597d`. The code is in
`mtplx/server/omlx_bridge/native_turn.py` and `chat_markers.py`. Before, a reply
with several calls could lose some of them with no error, and an example call
inside a file could be sent as a real call.

- The server holds the text from the first native `<tool_call>` to the end of
  the turn, reads it once as a whole, and then sends the calls. Streams and
  non-stream replies use the same reader.
- If a call is not clean, that call and the calls behind it are not sent. In
  some cases the calls in front of it are not sent either, because a value was
  possibly cut. In most cases the reply says how many calls were not run and why.
- A call with prose behind it is not sent, because it can be an example. This
  also refuses a real call that has a sentence behind it.
- If the token limit or a stop string ends the reply, no call is sent from the
  first call with a parameter on.
- A draft call in the thinking is not sent when an answer or a call follows the
  thinking.
- Chat markers such as `<|im_start|>` stay in the values of a call.
- The stats have new fields, for example `tool_calls_dropped` and
  `tool_calls_dropped_reason`.

Known limits: an example call at the very end of an answer is still sent. Some
files that contain tool-call examples are refused. A few losses have no notice.
The full list is in [CHANGELOG.md](CHANGELOG.md).

### One date for each conversation

Commit `14ef5014`. MTPLX writes the date of today near the start of the prompt
when a request has tools. Before, a new date made the server read a long
conversation again. Now a conversation keeps its first date until it has not
been used for 48 hours. With the SSD session cache on, the date is also saved in
`render-days.json` beside the cache. That file has a hash, a date and a time for
each conversation, and no prompt text.

### SSD session cache

Commit `cbfae9b4`.

- The cleanup could delete the files of a session that was saved while the
  cleanup ran. This is fixed.
- New optional age limit, `MTPLX_SSD_SESSION_CACHE_MAX_AGE_S`, in seconds. It is
  off by default. It runs at the start and every 10 minutes.
- Servers hold a lock on the cache folder. `mtplx gc --apply` refuses to run
  while a server uses that folder, on any port. `--force` overrides this.
- `/health` shows `live_file_bytes` and `shared_live_file_bytes`.
- With one server for each folder, the size count is exact after an eviction,
  also when sessions share data. No session is removed while the saved sessions
  fit in the limit. A
  delete checks the manifest under its write lock, so two servers on one folder
  do not delete data of a saved session.

### Memory guard

Commit `6c8b5591`. When memory is short during prefill, the server frees cached
data. macOS can report old values for about one second after that, and the server
could stop a request with no need. It now reads the values again for up to
1.25 s. The memory limits did not change.

### Logs

Commits `b73f4b8f`, `d5cf2775`, `d8ef0b13`.

- In a terminal, the request log is now short readable text. In a file or a pipe
  it stays JSON. `MTPLX_LOG_FORMAT=pretty|json|auto` sets the format.
- There is a new `mtplx_tool_calls` log event. Requests with a grammar have more
  fields in the log.
- `mtplx serve --log-io` or `MTPLX_LOG_IO=1` prints full requests and replies on
  the screen. It is off by default. The modes are `pretty`, `verbose`, `json`
  and `off`. Keys and cookies in the HTTP headers are hidden. Message text is
  not, so the output can contain private data.

### Documents and rules for agents

Commits `090a58c2`, `49c60872`, `e0e57936`, `f19e0917`. The new [AGENTS.md](AGENTS.md) tells coding
agents to run Python only through `uv`. The setup, test, build and install
commands in the documents now use `uv` and `uvx`. The serving guide has new
measurements of 2026-12-08 and recommends MTP depth 3.

### Tests

There are new tests for most of these changes. Some upstream tests were also
changed, and the list below names them.

### Repairs found by the test suite

- **Inkling on M1.** The sampler uses the precise `log`, and the MXFP8 scale is
  an exact power of two. Qwen4 does not use this code.
- **Cache memory.** With `MTPLX_ONE_COPY=0`, the old cache bucket of a layer is
  released before the next layer is copied. The default does not use this step.
- **Python 3.14.** An MLX header folder that cannot be read is reported.

## Measured speed

All values are from one Mac Studio (Mac13,2) with M1 Ultra, 20-core CPU (16P + 4E),
48-core GPU and 64 GB of memory, and the pack
`gastonmorixe/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16`.

| Date | Test | Result |
|---|---|---|
| 2026-12-25 | Decode, depth 3, temperature 0, thinking off, 12 coding prompts, 256 tokens | 91 to 97 tok/s (3 server starts, 2 runs each, commits `49c60872` and `6e05597d`) |
| 2026-12-09 | Decode, depth 3, temperature 0, thinking off, 24 coding prompts, 256 tokens | 81.5 to 88.7 tok/s with R05, R09, R10 and the MLX buffer settings |
| 2026-12-09 | Same test without MTP | 43.6 to 54.6 tok/s |
| December 2026 | Prefill of a prompt of about 102K tokens | 472 to 1,003 tok/s with the GQA=8 kernel |

Do not compare rows of different dates. The speed changes from one server start
to the next, with a standard deviation of about 8% with MTP.

The test of 2026-12-25 used these settings:

- The QSA kernel was built by hand.
- Environment: `MLX_MAX_OPS_PER_BUFFER=400`, `MLX_MAX_MB_PER_BUFFER=400`,
  `MTPLX_QSA_PREFILL_DIRECT_MIN_CONTEXT=16384`,
  `MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT=16384`, `MTPLX_FIXED_M4_COPY_WINDOWS=1`,
  `MTPLX_SSD_SESSION_CACHE_MAX_AGE_S=172800`.
- Options: `--profile sustained --depth 3 --reasoning on --reasoning-effort low
  --temperature 1.0 --top-p 0.95 --top-k 20 --memory-limit 52G
  --no-stats-footer`. Each test request set temperature 0 and thinking off.

The memory limit is for a Mac with 64 GB. The two MLX buffer settings use more
memory: 4 to 7 GiB more at the peak of a 135K-token prefill. They are faster with
thinking on and slower with thinking off, see the serving guide.

## Modified upstream files

Files that exist in `b16e30ee` and are different on `qwen4`. New files are
not in this list. To see them, run
`git diff --diff-filter=A --name-only b16e30ee..qwen4`.

```text
.gitignore
CHANGELOG.md
CONTRIBUTING.md
INSTALL.md
README.md
apps/MTPLXApp/Sources/MTPLXAppCore/Models/MTPLXModelOption.swift
docs/PYPI_RELEASE.md
docs/concurrency/qwen35b-mtp-batch.md
docs/dashboard.md
docs/development.md
docs/diagnostics/agent-session-traces.md
docs/diagnostics/ngram-row-cache.md
docs/install.md
docs/quickstart.md
docs/server.md
docs/troubleshooting.md
mtplx/artifacts.py
mtplx/attention_context.py
mtplx/backends/descriptors.py
mtplx/backends/family_settings.py
mtplx/backends/registry.py
mtplx/backends/signature.py
mtplx/batched_decode.py
mtplx/benchmarks/README.md
mtplx/benchmarks/runners/mtp_depth_sweep.py
mtplx/cache_bank/cold_tier.py
mtplx/cache_bank/reconcile.py
mtplx/cli.py
mtplx/commands/forge.py
mtplx/commands/forge_census.py
mtplx/commands/forge_qwen4_exp.py
mtplx/commands/public.py
mtplx/constrained.py
mtplx/default_models.py
mtplx/engine/buffer_limits.py
mtplx/engine/switches.py
mtplx/generation.py
mtplx/graphbank.py
mtplx/kernel_selfcheck.py
mtplx/kernels/gdn_conv_norm.py
mtplx/kernels/gdn_prefill_prework.py
mtplx/kernels/gdn_step_fused.py
mtplx/kernels/hc_prefill.py
mtplx/kernels/hyper_connection_v3.py
mtplx/kernels/moe_sorted_gather_nax.py
mtplx/kernels/qsa_indexer_select.py
mtplx/kernels/qsa_prefill_direct.py
mtplx/kernels/qsa_verify_select.py
mtplx/kernels/qwen4_m4_rope.py
mtplx/kernels/qwen4_m4_route.py
mtplx/kernels/qwen4_m4_routed_down.py
mtplx/kernels/qwen4_m4_routed_glu.py
mtplx/kernels/qwen4_m4_stage3.py
mtplx/kernels/qwen4_qsa_m4_fused_kv_gather.py
mtplx/memory_plan.py
mtplx/model_catalog.py
mtplx/models/inkling/activations.py
mtplx/models/inkling/expert_fusion.py
mtplx/models/inkling/fast/round.py
mtplx/models/qwen4_exp.py
mtplx/profiles.py
mtplx/qwen4_fixed_verify.py
mtplx/qwen4_m4_stage3.py
mtplx/runtime.py
mtplx/runtime_options.py
mtplx/server/omlx_bridge/tool_calling.py
mtplx/server/openai.py
mtplx/version.py
native_extensions/qsa_kernels/README.md
native_extensions/qsa_kernels/qwen4_qsa_sparse_gqa.cpp
native_extensions/qsa_kernels/qwen4_qsa_sparse_gqa.metal
pyproject.toml
scripts/quality_fp16_parent_logitdiff_20260707.py
tests/test_cold_tier_reconcile.py
tests/test_cold_tier_transactional_replace.py
tests/test_death_signature_macos27.py
tests/test_health_qwen4_install_reports.py
tests/test_hyper_v3.py
tests/test_inkling_expert_fusion.py
tests/test_inkling_memory_pricing.py
tests/test_kernel_selfcheck_qwen4_prefill.py
tests/test_moe_sorted_gather_nax.py
tests/test_promoted_paged_capacity_526.py
tests/test_qsa_prefill_direct.py
tests/test_qsa_prefill_direct_greedy.py
tests/test_qsa_prefill_direct_numeric.py
tests/test_qsa_prefill_direct_static.py
tests/test_retrieval.py
tests/test_server_openai.py
uv.lock
```
