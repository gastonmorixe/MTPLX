# Serving Qwen4-35B-A3B Optimized Speed FP16

How to serve `Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16` with `mtplx serve` on an M1 or M2 Mac.

Status on 2026-12-25. "Not measured" means that a setting was read from the code only.

All speeds come from this Mac:

| Test Mac | Value |
|---|---|
| Model | Mac Studio (Mac13,2) |
| Chip | Apple M1 Ultra |
| CPU | 20 cores: 16 performance, 4 efficiency |
| GPU | 48 cores |
| Memory | 64 GB |

The M1 Ultra also exists with a 64-core GPU. That version was not tested.

## Quick start

You need an Apple Silicon Mac, [uv](https://docs.astral.sh/uv/), git and about 40 GB of free disk space. The session cache uses more disk space later.

```sh
git clone https://github.com/gastonmorixe/MTPLX.git
cd MTPLX
uv sync
uv run mtplx serve \
  --model gastonmorixe/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16 \
  --download --no-stats-footer
```

The first start downloads the pack (37.44 GB) to `~/.mtplx/models`. The server then listens on `http://127.0.0.1:8000`.

Send a test request from a second terminal:

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mtplx-qwen4-35b-a3b-optimized-speed-fp16",
       "messages":[{"role":"user","content":"Write a Python LRU cache class."}],
       "max_tokens":4000}'
```

The model thinks before it answers. Give the client a limit of 2,000 output tokens or more. With a small limit, the reply can end before the answer starts.

The pack file `mtplx_runtime.json` sets these defaults, so you do not need flags for them:

| Setting | Value | Flag to change it |
|---|---|---|
| Profile | `sustained` | `--profile` |
| MTP depth | 3 (also the maximum) | `--depth` |
| Temperature, top-p, top-k | 1.0, 0.95, 20 | `--temperature`, `--top-p`, `--top-k` |

This setup does not have the fast prefill for long prompts. For that, do the [fast setup](#fast-setup-for-m1-and-m2).

### Requirements

- **Code.** Use the default branch of this fork. Do not use the old tag `qwen4-moe-preview-3`.
- **Mac.** FP16 is the build for M1 and M2. It was tested only on the Mac Studio M1 Ultra above. It was not tested on M3 or newer.
- **Memory.** The weights use 22.9 GiB. The n-gram table (11.9 GiB) stays on the SSD and is read during each reply, so keep the pack on the internal disk. The catalog offers the pack from 36 GB of RAM. Only 64 GB was tested.

### If you downloaded the pack before 2026-12-08

The pack got a new MTP head on 2026-12-07. With it, depth 3 is the fastest setting. Check your copy:

```sh
find ~/.mtplx/models -path '*Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16*' \
  -name mtp.safetensors -exec shasum -a 256 {} +
```

The hash of the current head starts with `4194f2e3`. The old file has the same size, and `mtplx pull` does not replace a file of the same size. If your hash is different:

1. Delete `mtp.safetensors` and `mtplx_runtime.json` from the pack folder.
2. Run `uv run --no-sync mtplx pull gastonmorixe/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16`.
3. Check the hash again. If the file is missing, delete the pack folder and pull again.

## Fast setup for M1 and M2

This adds a native kernel for long prompts and larger MLX command buffers.

### 1. Build the QSA kernel

You need full Xcode (`xcrun -sdk macosx metal --version` must work) and CMake 3.27 or newer. Start in the `MTPLX` folder:

```sh
uv sync
uv pip install --python .venv/bin/python "nanobind==2.15.0" setuptools wheel
cd native_extensions/qsa_kernels
uv run --no-sync --project ../.. python setup.py build_ext --inplace
cd ../..
```

Check the build:

```sh
uv run --no-sync python -c '
from mtplx.kernels.qsa_prefill_direct import qsa_prefill_direct_ready, qsa_prefill_direct_preflight
from mtplx.models.qwen4_exp import qsa_prefill_lane_auto_supported
print("ready", qsa_prefill_direct_ready())
print("preflight", qsa_prefill_direct_preflight())
print("auto support", qsa_prefill_lane_auto_supported())'
```

All three must print `True`. This was checked in a clean clone on 2026-12-25.

**From now on, use `uv run --no-sync` in this folder.** A plain `uv run` or `uv sync` can remove the build tools or change their version. After an update of the code or of MLX, do step 1 again.

### 2. Start the server

These are the settings for a coding agent on a 64 GB Mac:

```sh
env MLX_MAX_OPS_PER_BUFFER=400 MLX_MAX_MB_PER_BUFFER=400 \
  MTPLX_QSA_PREFILL_DIRECT_MIN_CONTEXT=16384 \
  MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT=16384 \
  MTPLX_FIXED_M4_COPY_WINDOWS=1 \
  MTPLX_SSD_SESSION_CACHE_MAX_AGE_S=172800 \
  uv run --no-sync mtplx serve \
  --model gastonmorixe/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16 --download \
  --profile sustained --depth 3 \
  --reasoning on --reasoning-effort low \
  --temperature 1.0 --top-p 0.95 --top-k 20 \
  --memory-limit 52G \
  --host 127.0.0.1 --port 8000 --no-stats-footer
```

On a Mac with less than 64 GB, remove `--memory-limit 52G`. If memory is short, also remove the two `MLX_MAX_*` variables.

Start the server from a normal terminal. macOS can give a background process a low priority. In a test on 2026-12-15 with MTPLX v3.0.1, a normal start was about 11% faster than a limited one.

### What each setting does

| Setting | Default | Effect |
|---|---|---|
| `MLX_MAX_OPS_PER_BUFFER=400`, `MLX_MAX_MB_PER_BUFFER=400` | 50 and 50, set by MLX | With thinking on: about 7% faster decode on short prompts. With thinking off: about 2% slower. More peak memory on long prompts. See [MLX buffer limits](#mlx-buffer-limits-2026-12-25) |
| `MTPLX_QSA_PREFILL_DIRECT_MIN_CONTEXT=16384`, `MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT=16384` | 32768, and off | The fast prefill starts at 16K tokens, not at 32K. One prompt of 28K tokens was read 5.7% faster. At 20K the difference was too small for a claim. Set both. They need the QSA kernel |
| `MTPLX_FIXED_M4_COPY_WINDOWS=1` | off | Compiles the rounds that copy text from the prompt. For file edits, decode was about 13% faster at 32K and 10% at 128K, with no gain at 8K (2 runs on, 2 runs off, 2026-12-24) |
| `MTPLX_SSD_SESSION_CACHE_MAX_AGE_S=172800` | off | Removes saved sessions that were not used for 48 hours |
| `--memory-limit 52G` | 75% of RAM, 48 GiB on a 64 GB Mac | More room for saved sessions. Tested up to 128K tokens: same speed, no swap growth |

`--memory-limit max` gives 56 GiB on a 64 GB Mac and leaves little memory for macOS. The engine can go over its limit for a short time. With the default limit of 48 GiB (51.5 GB), a peak of 54.9 GB was seen.

## Settings for each job

Add these to the quick start command, or change them in the fast setup command.

| Job | Settings | Status |
|---|---|---|
| Coding agent | `--reasoning on --reasoning-effort low` | In daily use. Answer quality at `low` was not measured |
| Harder tasks | `--reasoning on --reasoning-effort high` | `high` is also the default of the model |
| Short chat, no thinking | `--reasoning off` | Measured. The answer starts at the first token |
| No thinking, sampler of the model card | `--reasoning off --temperature 0.7 --top-p 0.80 --top-k 20 --default-presence-penalty 1.5` | Not measured |
| Output equal to plain decode | `--no-mtp --temperature 0` | Measured. About half the speed. See [Known issues](#known-issues) |
| Long context | Fast setup, one reasoning effort for the whole session | Measured. See [Long context](#long-context) |
| File edits | `MTPLX_FIXED_M4_COPY_WINDOWS=1` | Measured |
| Depth chosen each round | `--depth 3 --adaptive-policy cost --adaptive-min-depth 2 --adaptive-start-depth 2` | Not measured with the current MTP head |
| Other devices on your network | `--host 0.0.0.0 --api-key-file ~/.mtplx/api-key` | A missing key file is created, and the key is printed once |
| Less disk use | `--ssd-session-cache-max-size 20GB`, or `--ssd-session-cache off` | With `off`, a restart loses all saved sessions |
| Less memory for the context | `--kv-quant q8` or `--kv-quant q4` | Speed and quality were not measured |
| Fans at maximum | `--fan-mode max` | Speed was not measured |

- Leave the context copy on. It is the default. `MTPLX_CONTEXT_COPY=0` turns it off for benchmarks.
- Leave `MTPLX_QWEN4_MTP_INDEX_SHARE` off. It gave no measurable gain at 32K and 128K (1 run on, 1 run off, 2026-12-24).
- `--profile turbo` gave no difference in speed or peak memory on this model (2026-12-08).

### Reasoning effort

The levels are `low`, `high` and `xhigh`. The server changes `medium` to `high`. If you set nothing, the model uses `high`.

The flag sets only the default. A client can send `reasoning_effort` in each request. To turn thinking off for one request, send `"chat_template_kwargs": {"enable_thinking": false}` and no effort.

**Keep one effort for the whole session.** The chat template writes the effort at the start of the prompt. After a change, the server must read the full prompt again. Thinking off is written in the same place, so do not switch it inside a session.

## Connect a client

| Setting | Value |
|---|---|
| Base URL | `http://127.0.0.1:8000/v1` (OpenAI API) |
| Model id | `mtplx-qwen4-35b-a3b-optimized-speed-fp16` |
| API key | None on localhost. Necessary for `--host 0.0.0.0` |
| Max output tokens | 2,000 or more with thinking on |
| Chat page | `http://127.0.0.1:8000/` |

Image input and tool calls passed a live check on this pack.

### When a tool call is refused

The server sends a tool call to the client only if the call is complete and clear. If not, the reply usually has a notice in square brackets that says why. Common reasons:

- There is text behind the call. The call could be an example, so it is not sent.
- The reply was cut, for example by the token limit.
- The call has a parameter that the tool does not have.
- A value holds tool-call tags, for example in a file about the tool-call format. Write such a file in parts.

**A refused call can stop an agent.** If no call of the reply is sent, a client can see a normal text reply and end the turn. The task then waits for you. Send a message such as "continue". In a replay of 1,647 saved replies, this occurred in 2 replies that an earlier version handled.

The response stats count refused calls in `tool_calls_dropped`, with the reason in `tool_calls_dropped_reason`. A draft call in the thinking is not sent and gives no notice. It is counted in `tool_calls_left_in_reasoning`.

An example call at the very end of an answer is still sent, because nothing shows that it is an example. The full list of rules and limits is in the [changelog](../CHANGELOG.md).

## Measured speed

All rows are for the current MTP head on the M1 Ultra 64 GB, profile `sustained`, through `mtplx serve`.

### Fast setup

Measured on 2026-12-25 with the fast setup: 12 coding prompts, 256 tokens each, temperature 0, thinking off, depth 3.

| Server start | Commit | Run 1 | Run 2 |
|---|---|---:|---:|
| 1 | `49c60872` | 90.8 | 93.6 |
| 2 | `6e05597d` | 91.3 | 93.8 |
| 3, after a clean rebuild of the native kernels | `6e05597d` | 96.6 | 96.2 |

Decode in tok/s, mean of the 12 prompts. The text was equal on 12 of 12 prompts in all starts. The differences are inside the normal change between server starts, so they do not show that one commit or the rebuild is faster. After `6e05597d`, the default branch adds only the screen log (`--log-io`) and documentation.

Speed changes from one server start to the next, with a standard deviation of about 8% with MTP. A small difference between two single runs is not proof of a gain.

### MLX buffer limits (2026-12-25)

The two variables `MLX_MAX_OPS_PER_BUFFER` and `MLX_MAX_MB_PER_BUFFER`, default of MLX (50 and 50) against 400 and 400. The code was `f17b723e` plus a test switch that was off in these runs. With thinking off, the text was equal with both settings. With thinking on, the answers that could be compared were equal, but 14 of 36 replies for each setting reached the limit of 256 tokens before the answer started.

| Test | MLX default | 400 and 400 |
|---|---:|---:|
| Thinking on (`low`), temperature 1.0, 12 short prompts, 3 server starts each | 82.1 tok/s | **88.2 tok/s** |
| Thinking off, temperature 0, the same 12 prompts, 2 server starts each | **92.4 tok/s** | 90.7 tok/s |
| Decode after a 135K-token prompt, thinking off, 2 requests each | **75.1 tok/s** | 70.7 tok/s |
| Prefill of 135K tokens, 2 requests each | 1,034 tok/s | **1,054 tok/s** |
| Peak memory at 135K tokens | **30.5 GiB** | 37.3 GiB |

- Use 400 and 400 for an agent that works with thinking on. An older test (24 prompts, thinking on, one start each) gave 6.5%.
- Leave the two variables out if you use thinking off, or if memory is short.
- Decode after a long prompt with thinking on was not measured.

**Experiment: a size limit that changes with the phase.** `MTPLX_DECODE_BUFFER_RULE=dynamic` keeps the size limit of MLX during prefill and lifts it during decode. It is off by default. The same tests, on the same day:

| Test | MLX default | 400 and 400 | `dynamic` |
|---|---:|---:|---:|
| Thinking on, 12 short prompts, 3 server starts each | 82.1 tok/s | **88.2 tok/s** | 86.4 tok/s |
| Thinking off, the same 12 prompts, 2 server starts each | 92.4 tok/s | 90.7 tok/s | 93.1 tok/s |
| Decode after a 135K-token prompt, thinking off, 2 requests each | **75.1 tok/s** | 70.7 tok/s | 73.3 tok/s |
| Peak memory at 135K tokens | 30.5 GiB | 37.3 GiB | 30.5 GiB |

- With thinking on, `dynamic` was 2.0% slower than 400 and 400. Its peak memory at 135K tokens was the same as with the default of MLX.
- With thinking off, the difference between `dynamic` and the default is too small for a claim.
- Not measured: long answers, images, other Macs. The numbers are from the first version of this change. The limit of MLX now also comes back at the end of each generation, and images, embeddings and rerank always run with it. That was not measured again.
- To try it, remove `MLX_MAX_MB_PER_BUFFER` and `MLX_MAX_OPS_PER_BUFFER` from the start command and set `MTPLX_DECODE_BUFFER_RULE=dynamic`. It needs the compiled module `mtplx/_engine`. Look at `buffer_rule` in `/health`: `lifted_outside_prefill` must be `true`. If it is not, `reason` says why.

### Depth 2 against depth 3 (2026-12-08)

Commit `c98ce25a`, without the fast setup, 256 tokens per request, SSD session cache off. This code did not have the newer M1 and M2 decode paths, so compare the two depths and not the absolute speed.

| Row | Depth 2 | Depth 3 | Result |
|---|---:|---:|---|
| Temperature 1.0, thinking on (mean) | 69.7 | 71.6 | Depth 3 faster by a small margin: +1.9 tok/s (SE 0.9), 5 of 6 pairs of server starts |
| Temperature 1.0, thinking off (mean) | 77.7 | 84.2 | Depth 3 faster: +6.5 tok/s (SE 0.8), 6 of 6 pairs |
| Temperature 0, thinking off, 24 prompts (mean) | 77.0 | 82.9 | Depth 3 faster: +5.9 tok/s (SE 1.3), on 20 of 24 prompts |
| Peak memory at 16K and at 64K prompt tokens | 26.3 and 31.2 GiB | 26.3 and 31.2 GiB | No difference measured |

### Current MTP head against the first head (2026-12-07)

Same commit and settings, 24 prompts (18 coding, 6 other), temperature 0, thinking off:

| Row | First head | Current head |
|---|---:|---:|
| `--no-mtp` | 43.0 | 43.1 |
| Depth 2 (median) | 71.6 | 77.9 |
| Depth 3 (median) | 68.9 | 84.1 |

The current head is better at the third draft token. Acceptance by position at depth 3 went from 0.88, 0.56, 0.20 to 0.86, 0.71, 0.58.

### Long context

Decode becomes slower as the context grows. These are medians of real agent requests from 2026-12-21 to 2026-12-23, with 64 or more output tokens. Most used `low` effort. The tasks were not controlled.

| Context (tokens) | Decode tok/s | Requests |
|---|---:|---:|
| 0 to 16K | 84.2 | 233 |
| 32K to 64K | 73.5 | 201 |
| 128K to 256K | 64.2 | 269 |
| 320K to 384K | 56.7 | 38 |

Prefill with the QSA kernel. The first row is the median of 10 requests on 2026-12-24. The other rows are one request each on 2026-12-21, commit `42adec8a`:

| New prompt tokens | MLX buffers | Prefill tok/s | Time |
|---|---|---:|---:|
| About 1K | 400/400 | 1,113 | 1 s |
| 102K | MLX default | 1,003 (472 without the kernel, with 400/400) | 1.7 min |
| 135K | MLX default | 1,013 | 2.2 min |
| 135K | 400/400 | 1,037 | 2.2 min |
| 266K | MLX default | 868 | 5.1 min |

The server keeps the state of a conversation, so the next turn reads only the new text. This works only while the start of the prompt stays the same. These things cause a long read again:

- A change of reasoning effort, or thinking switched on or off.
- A change in the system prompt or in the tools, for example a time or a random id near the start.
- A client that removes old reasoning from the history.
- A saved state that is gone, for example after a restart with the SSD cache off.

Compact a long session before about 200K tokens. To check the reuse, look at `usage.prompt_tokens_details.cached_tokens` in the response. From the second turn on it must be large.

### Not measured

- Any Mac other than the M1 Ultra 64 GB.
- More than one request at a time.
- Speed on prose.

## SSD session cache

The cache is on by default, in `~/.mtplx/session-bank`. It can restore a conversation after a restart.

- **Size.** On a 64 GB Mac the limit is 100 GiB if 150 GiB of disk is free, and 32 GiB if not. The engine uses less when free disk space is small.
- **Age.** `MTPLX_SSD_SESSION_CACHE_MAX_AGE_S` is off by default. The value is in seconds since the last use, and `0` means off. Of 71 SSD restores with a known age, a limit of 48 hours would lose 2, and a limit of 24 hours 6.
- **Cleanup.** `mtplx gc` finds files that belong to no saved session.

```sh
uv run --no-sync mtplx gc            # shows the files, deletes nothing
uv run --no-sync mtplx gc --apply    # deletes them. Stop the server first
```

`gc --apply` refuses to run while a server has the store open. To delete all saved sessions, stop the server and delete `~/.mtplx/session-bank`.

## Logs and privacy

| Data | Default | How to change it |
|---|---|---|
| Requests and replies on the screen | off | `--log-io` prints the full text of both. `--log-io verbose` adds the tool schemas and the HTTP headers. `--log-io json` prints JSON lines |
| `~/.mtplx/logs/request-log-<port>.jsonl` | on: numbers and hashes, no prompt text | `MTPLX_REQUEST_LOG_CONTENT=1` adds the first 180 characters of the last user message. `MTPLX_REQUEST_LOG_JSONL=off` turns the log off |
| `~/.mtplx/metrics/gen/` | on: the generated text of cancelled and failed requests | `MTPLX_FLIGHT_TEXT=always` saves all replies. `MTPLX_FLIGHT_TEXT=off` saves none |
| SSD session cache | on: the token ids of each saved session | `--ssd-session-cache off` |

- **`--log-io` shows private text.** It hides API keys and cookies in the HTTP headers, but it prints prompts, files and tool results. If you send the output of the server to a file, that text is in the file. The variable `MTPLX_LOG_IO` does the same and has priority over the flag.
- Token ids can be turned back into text. Treat the SSD cache as private data.
- Old logs stay on the disk after you turn a log off. Delete them by hand.

## Check that the fast path is on

```sh
curl -s http://127.0.0.1:8000/health | jq '{profile: .profile.name, depth, qwen4_install_reports}'
```

- `profile` is `sustained` and `depth` is `3`.
- `qwen4_install_reports.fixed_verify.installed` is `true`, with `rows: [3, 4]`.
- `qwen4_install_reports.m4_stage3.installed` is `true`, with `max_abs_diff: 0.0`.
- `qwen4_install_reports.verify_glue.items.qsa_rope.installed` is `true`.

In each response, `mtplx_stats.graphbank.compiled_verify.fallback_calls` should be `0`. A higher number means that some rounds ran on the slow path.

`degradation.demotions` in `/health` lists fast paths that were not used, with the reason. `qsa_prefill_lane_off` there means that a long prompt ran without the fast prefill.

On M1 and M2 the server also turns on three decode paths: `MTPLX_R05_ATTN_SPLIT`, `MTPLX_R09_HC` and `MTPLX_R10_VERIFY`. You do not need to set them. The value `0` turns one off.

## Known issues

### Output with MTP at temperature 0 can differ from plain decode

The text is valid, but after the first different token it takes another path. If you need output that is equal to plain decode, use `--no-mtp`.

Equal text against `--no-mtp`, 24 prompts (18 coding, 6 other), 256 tokens, current head: 4 of 24 at depth 2 and 5 of 24 at depth 3. These tests ran on commit `c98ce25a`, before the three M1 and M2 decode paths became the default. They were not repeated with those paths.

- **Cause, as far as it is measured.** A forward over one token and a forward over several tokens do not give bit-equal results in float16. The first difference is about one rounding step in layer 0. It grows to as much as 0.85 at the logits. This also occurs with all MTPLX kernel switches off.
- **The loop itself.** A replay of the verify windows through the same compiled path gave the same token at every replayed position, at depth 2 and 3 (24 prompts, context copy off). Context-copy rounds were not examined.
- **The compiled path.** It is not bit-equal to the eager path. In a test of 21 rows from one prompt text, the largest difference was 2.6 logits, and the most likely token was the same on all 21 rows.
- **Repeated runs.** Output with MTP was the same on 24 of 24 prompts in two sessions. Plain decode also repeats with the same settings, but its text can change with other kernel settings.

### The FP16 and BF16 packs do not give the same logits

The quality gate of upstream uses the BF16 pack as its reference. The FP16 pack passed one rule and failed the other:

| Rule | Result | Limit |
|---|---:|---:|
| Argmax agreement | 93.75% | 90% |
| Top-20 overlap | 86.56% (failed) | 90% |

Against a float32 reference, the FP16 pack was closer than the BF16 pack on 22 of 24 prompts (mean KL 0.0058 against 0.0104). The reference was built from the FP16 pack, on text that the FP16 pack generated. That is one run on a plain forward with the kernel switches off, not through the server. The cause of the gap was not traced to one operation.

### A refused tool call can stop an agent

See [When a tool call is refused](#when-a-tool-call-is-refused).

## If something is wrong

| Symptom | What to do |
|---|---|
| Decode is much slower than the tables | Check `depth` and `profile` in `/health`, then `fallback_calls`. Check that no other large model is loaded |
| Prompts of about 100K tokens are read at about 470 tok/s | The QSA kernel is possibly not in use. Do the check in [Build the QSA kernel](#1-build-the-qsa-kernel) again |
| The kernel worked before and is now off | A plain `uv run` or `uv sync` possibly changed the environment. Do step 1 of the fast setup again |
| Only reasoning, no answer | Set the client to 2,000 output tokens or more, or use `--reasoning off` |
| One turn takes minutes | The server reads the full prompt again. See [Long context](#long-context) |
| An agent stops, and the reply has a notice in square brackets | A tool call was refused. Send "continue" |
| `--host 0.0.0.0` does not start | Add `--api-key-file ~/.mtplx/api-key` |

## Older measurements

These numbers are for the first MTP head, which the pack had until 2026-12-07. Do not use them to choose a depth.

Commit `b75bdda0`, `mtplx serve` on the M1 Ultra 64 GB, temperature 0, thinking off, 4 coding prompts of 256 tokens:

| Mode | Decode tok/s |
|---|---:|
| `--no-mtp` | 43.1 |
| `--depth 2` | 78.5 |
| `--depth 3` | 72.7 |

With the first head, depth 2 was faster because the third draft token was kept in only 10% to 19% of the rounds.
