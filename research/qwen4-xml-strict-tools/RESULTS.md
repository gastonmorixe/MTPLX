# Qwen4 XML strict tool calls: RESULTS

Status: code, tests and the review fixes are done (phases 1 to 3 below). A live
server check is still open (see the phase 2 risks).

## Baseline

`uv run --no-sync --with 'pytest>=8' python -m pytest tests/test_constrained.py tests/test_llguidance_availability.py -W ignore`
gives 64 passed, 1 skipped (before any change).

Note: pytest is not in `.venv` (dev extra not synced). `uv run --no-sync pytest` fails with
"Failed to spawn: pytest". `uv run --no-sync --with 'pytest>=8'` uses an ephemeral overlay and
does not change `.venv`, pyproject.toml or uv.lock.

## Files changed

`mtplx/constrained.py` only:

- `tool_call_strict_startup_error()`: returns a message when MTPLX_TOOL_CALL_STRICT is on and
  llguidance cannot load. `mtplx/server/openai.py` `main()` calls it before it loads the model
  (other worker, `tests/test_tool_call_strict_startup.py`).
- `TOOL_CALL_FORMAT_JSON` / `TOOL_CALL_FORMAT_QWEN_XML`, `tool_call_format(tokenizer)`:
  env override `MTPLX_TOOL_CALL_STRICT_FORMAT=json|qwen_xml` (anything else = auto). Auto:
  `tool_parser.__module__` ends with `qwen3_coder` (wrapper and unwrapped tokenizer), or
  chat_template contains `<tool_call>\n<function=` (literal or escaped `\\n`, as mlx-lm).
- `tool_call_constraint_spec`: cache key now has `format` and `pmax`, and picks the XML builder for
  `qwen_xml`. `_tool_call_lark_grammar` is unchanged (JSON path, same signature).
- `_tool_call_xml_lark_grammar(functions, *, include_think)`, `_xml_value_expr`,
  `_xml_schema_types`, `_XML_STRVAL_TERMINAL`.

## Grammar design (2-tool example, first draft, see phase 3 for the current text)

```
%llguidance {}
start: prelude? (seg)* tail
prelude: PRELUDE_TEXT </think>
tail: TAG_TEXT
TAG_TEXT: /(.|\n)*/
PRELUDE_TEXT: /(.|\n){0,4000}/
XML_STRVAL: /(?s:.*)\n<\/parameter>\n/ & ~/(?s:.*)\n<\/parameter>(?s:.){2,}/
seg: TAG_TEXT <tool_call> c0 </tool_call>
   | TAG_TEXT <tool_call> c1 </tool_call>
   | TAG_TEXT <think> TAG_TEXT </think>
c0_p0: "<parameter=command>\n" XML_STRVAL
c0_p1: "<parameter=timeout>\n" %json {"type":"integer","x-guidance":{...}} "\n</parameter>\n"
c0: "\n<function=bash>\n" c0_p0 c0_p1? "</function>\n"
c1: "\n<function=noop>\n" "</function>\n"
```

## Deviations from PLAN.md / task

- String value lexeme includes the closing `\n</parameter>\n`. Reason: a greedy STRVAL that
  only excludes `\n</parameter>` can absorb `\n</parameter` and then dead-end at `>` (the
  lexer does not backtrack). The delimiter-inclusive form ends at the first `\n</parameter>`.
  This must be checked by test. The lazy alternative `sval[lazy]: /(?s:.*)\n<\/parameter>\n/`
  was not benchmarked.
- Types that admit a string (`["string","null"]`, anyOf with a string branch) use raw
  XML_STRVAL, not `%json`. Reason: the server decoder (`_decode_tool_parameter_value`,
  openai.py:10810) returns a JSON-quoted value as-is for string-only types, and the template
  writes strings raw. (Phase 3: a missing type now also uses raw XML_STRVAL.)
- String `const` is a literal like a one-value enum.
- Keys in `required` but not in `properties` are added after the properties (phase 3: raw
  XML_STRVAL, was `%json {}`).

## Tokenizer facts (Qwen4 pack)

Real tokenizer facts collected: `<tool_call>`=248058, `</tool_call>`=248059,
   `<think>`=248068, `</think>`=248069, vocab len 248077, AutoTokenizer gives
   `TokenizersBackend` (passes `PreTrainedTokenizerFast` isinstance). Rendered sample:
   `ok<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</param\n</parameter>\n<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=noop>\n</function>\n</tool_call>`
Items 2 to 5 of the first worker's open list (validate, tests, timing, ruff) are done in
phase 2. The startup call is done by the other worker.

## Open risks

- Parameter order is forced to schema order for declared keys.
- Extra (undeclared) keys can also spell a declared key (phase 3, B1).
- Detection also moves Qwen3.x `qwen3_coder` templates to the XML grammar (phase 3, N2).

## Phase 2 (tests)

### Grammar fixes

None were necessary. The XML grammar from the previous worker compiles as written:
`LLMatcher.validate_grammar` returns `""` and an `LLMatcher` built with the real Qwen4 tokenizer
(248077 tokens) has no error. The JSON path (`_tool_call_lark_grammar`) is unchanged.
`mtplx/constrained.py` was not edited in this phase.

### Generated grammar (2 tools, include_think=True, printed from code)

```
%llguidance {}
start: prelude? (seg)* tail
prelude: PRELUDE_TEXT </think>
tail: TAG_TEXT
TAG_TEXT: /(.|\n)*/
PRELUDE_TEXT: /(.|\n){0,4000}/
XML_STRVAL: /(?s:.*)\n<\/parameter>\n/ & ~/(?s:.*)\n<\/parameter>(?s:.){2,}/
seg: TAG_TEXT <tool_call> c0 </tool_call>
   | TAG_TEXT <tool_call> c1 </tool_call>
   | TAG_TEXT <think> TAG_TEXT </think>
c0_p0: "<parameter=command>\n" XML_STRVAL
c0_p1: "<parameter=timeout>\n" %json {"type":"integer","x-guidance":{"whitespace_pattern":"\\x20|\\x0A{1,2}[\\x20\\x09]{0,20}"}} "\n</parameter>\n"
c0: "\n<function=bash>\n" c0_p0 c0_p1? "</function>\n"
c1: "\n<function=noop>\n" "</function>\n"
```

### Tests

New file `tests/test_constrained_qwen_xml.py` (41 tests). It copies only `tokenizer.json`,
`tokenizer_config.json` and `chat_template.jinja` from the Qwen4 pack to a tmp dir and loads them with
`AutoTokenizer` (module-scope fixture). The module skips if the files or llguidance are missing.
Calls are rendered by the tokenizer's own `apply_chat_template` and cut from the last
`<|im_start|>assistant` (the system prompt has a `<tool_call>` format example with placeholders).

- Detection: Qwen4 tokenizer gives `qwen_xml`. `MTPLX_TOOL_CALL_STRICT_FORMAT=json` gives the JSON
  grammar, which accepts a Hermes JSON call.
- Accepted (each with 3 prefixes: none, free text, `plan...\n</think>\n\n`): string only, integer,
  enum + boolean, array + object, optional omitted, no-props tool, two parallel calls back to back
  (`</tool_call><tool_call>`), string value with inner newlines and `<`/`>` (heredoc HTML), string value
  with an inline `'</parameter>'` (no newline before it). Also: free text after a call and
  `completed`, mid-value is not `completed`, free text with `<function=x>` before a call, think
  prelude then `<think>...</think>` segment then call.
- Rejected (each checks that the good prefix is legal and that the text dies inside the bad part):
  wrong name (`rm_rf`, prefix `bas`), wrong key (`cmd`), schema order violated, missing required
  (bash with no params, edit closed after `path`), `\n</parameter>\n` then `junk`, a second
  `</parameter>\n`, `</parameter>x`, enum `delete` and `appended`, integer `thirty` / `3.5` / `"30"`,
  boolean `True`.

Commands and results:

```
uv run --no-sync --with 'pytest>=8' python -m pytest tests/test_constrained_qwen_xml.py -W ignore
  -> 41 passed
uv run --no-sync --with 'pytest>=8' python -m pytest tests/test_constrained_qwen_xml.py \
  tests/test_constrained.py tests/test_llguidance_availability.py \
  tests/test_tool_call_strict_startup.py -W ignore
  -> 113 passed, 1 skipped
uv run --no-sync --with ruff ruff check mtplx/constrained.py tests/test_constrained_qwen_xml.py
  -> All checks passed (no [tool.ruff] section in pyproject, so ruff defaults)
```

`tests/test_tool_call_strict_startup.py` is from the other worker (openai.py startup check). It is
the only `tests/test_tool_*.py` that imports `mtplx.constrained`.

### Timing (compute mask per step, Qwen4 tokenizer, 3 tools)

Script `/tmp/q4x/timing.py` (not committed). Tools: bash, write (path, content, enum mode), noop.
Text: think prelude + free text + one rendered `write` call with ~716 tokens of Python code in the
`content` value + `\nDone.` = 772 tokens. `fill_next_token_bitmask` timed per step, M-series Mac.

| form | region | steps | mean ms | p95 ms | max ms |
|---|---|---|---|---|---|
| `&~` (current) | all | 772 | 0.42 | 2.70 | 4.07 |
| `&~` (current) | in value | 716 | 0.415 | 2.64 | 2.78 |
| lazy `xml_strval[lazy]` | all | 772 | 0.43 | 2.70 | 4.06 |
| lazy `xml_strval[lazy]` | in value | 716 | 0.421 | 2.64 | 3.49 |

The distribution is bimodal (p50 0.003 ms, slow steps ~2.7 ms) for both forms. The two forms
have the same speed and both pass the accept and `junk` reject checks. Kept the current `&~` form
(it is the one the 41 tests cover).

### Deviations

- Tests are in a new file, not in `tests/test_constrained.py` (task allowlist).
- No startup-check wiring here (other worker owns openai.py).

### Risks

- Parameter order is forced to schema order (test `test_parameter_order_is_schema_order`). A model
  that writes params in another order gets masked into schema order.
- (Corrected in phase 3.) A raw string value that ends with `\n` is accepted: the template writes
  `line\n` + `\n</parameter>\n`, and XML_STRVAL ends at the first `\n</parameter>`, which comes
  after both newlines. The reviewer probe case "string value ending with newline" passes 23/23.
- Timing is from a single run on one host with a 3-tool schema. The MTP verify path
  (`mask_window_logits`) was not timed. A live check is still needed (phase 6).

## Phase 3 (review fixes)

Only `mtplx/constrained.py` and tests changed. The JSON path (`_tool_call_lark_grammar`) is not
changed. Reviewer probes copied to `/tmp/q4fix/` (temp dir path only changed).

### Findings, fixes, evidence

- **B1 (blocker)**: a tool with no `parameters`, `{"type":"object"}`, or no properties got an
  empty body, so no argument was possible. Fix: unless `additionalProperties` is `false`, each
  call rule ends with `cN_x*`, where `cN_x: "<parameter=" XML_KEY ">\n" XML_STRVAL` and
  `XML_KEY: /[^>\s]+/` (same class as the server parser, `tool_calling.py:276`). Declared keys
  stay in schema order before the extras. Known overlap (documented in the builder docstring):
  an extra key can also spell a declared key, so a declared key after its schema position is
  accepted as a raw extra. `additionalProperties: false` stays strict (no `cN_x`). Evidence:
  probe "addlProps only" and "no parameters" 8/23 -> 23/23. Grammar tests
  `test_open_schema_takes_generic_parameters` (5 schemas), `test_extra_parameters_follow_declared_ones`,
  `test_additional_properties_false_stays_strict`, `test_generic_key_matches_parser_key_class`.
- **S1**: untyped values, `$ref` strings, Optional[Enum] and enum with null were forced to JSON.
  Fix: `_xml_schema_types` now resolves local `$ref` (`#`, `#/...`, JSON pointer with `~0`/`~1`)
  against the tool's parameters schema with a `seen` guard against cycles, unions
  `type`/`enum`/`const`/`anyOf`/`oneOf`/`allOf`, and returns None for "unknown" (no type, `{}`,
  `true`, unresolvable or cyclic ref). `_xml_value_expr` uses raw XML_STRVAL when the types are
  unknown or contain `string`. An enum/const with only strings (also through a `$ref` chain) stays
  a literal set. A required key with no properties entry is raw. Evidence: probe "$ref string
  enum", "anyOf $ref|null (pydantic Optional[Enum])", "untyped str", "required w/o properties",
  "enum mixed with null" 12/23 -> 23/23. Grammar tests: 9 raw cases, ref enum literal set,
  Optional[Enum] (`a` and `null`), integer/object refs stay `%json`.
- **S2**: `anyOf: 5` raised TypeError (500). Fix: `_xml_schema_types` raises ResponseFormatError
  (the same 400 class `tool_call_constraint_spec` raises for a bad JSON-path schema) for a
  non-list `anyOf`/`oneOf`/`allOf`/`enum`, a `type` that is not a string or list of strings, and
  a non-string `$ref`. Root `x-guidance` that is not an object gives the same message as the JSON
  path. Evidence: probe "anyOf not list (int)" TypeError -> ResponseFormatError. jsonpath.py:
  json path "anyOf must be an array", XML path "unsupported tool schema: 'anyOf' must be an
  array". Test `test_malformed_keyword_raises_response_format_error` (7 cases) also checks that
  the JSON grammar for the same schema fails `validate_grammar`.
- **S3**: a `%json` subschema lost the root context. Fix: `_xml_json_subschema` copies root
  `$defs`/`definitions` and merges root `x-guidance` (subschema keys win). A ref into the root
  outside `$defs`/`definitions` (for example `#/properties/a`) is rewritten to
  `#/$defs/__mtplx_tool_root/...`, and a copy of the root (refs rewritten the same way) is put
  there. `const`/`enum`/`default`/`examples` values are data and are not rewritten. Evidence:
  probe "$ref via #/properties" ERR (Pointer '/properties/a' does not exist) -> 28/28. Tests
  `test_ref_into_root_properties_resolves` (also rejects a bad inner type),
  `test_recursive_root_ref_compiles`, `test_root_x_guidance_reaches_subschema`,
  `test_ref_to_root_defs_in_subschema`.
- **N1**: a tool name or declared key with `>` or whitespace (or empty) is now refused with
  ResponseFormatError ("... has '>' or whitespace, which the Qwen XML tool-call format cannot
  carry"). Evidence: probe "key with >", "key newline", "name injection" OK -> ERR (clean 400).
  Keys with quotes/backslash, unicode, emoji and `mcp.server-tool_1` names still pass.
- **N2 (doc)**: `tool_call_format` auto mode picks `qwen_xml` for any tokenizer whose mlx-lm tool
  parser is `qwen3_coder` or whose template renders `<tool_call>\n<function=`. So Qwen3.x
  `qwen3_coder` templates (for example Qwen3.8 Coder) also move from the JSON grammar to the XML
  grammar. This matches what those templates render. Use `MTPLX_TOOL_CALL_STRICT_FORMAT=json` to
  force the old grammar.
- **N3**: stale INCOMPLETE / "NOT yet called" text removed. The "value ending in `\n`" risk is
  corrected above (accepted, probe 23/23).
- **N4**: `tool_call_format` lost the `try/except Exception` around `getattr` and
  `_unwrap_hf_tokenizer` (both are plain attribute reads). `_xml_schema_types` has a docstring.

### Current grammar (bash + open `noop`, printed from code)

```
XML_KEY: /[^>\s]+/
c0_p0: "<parameter=" "command>\n" XML_STRVAL
c0_p1: "<parameter=" "timeout>\n" %json {"type":"integer","x-guidance":{...}} "\n</parameter>\n"
c0_x: "<parameter=" XML_KEY ">\n" XML_STRVAL
c0: "\n<function=bash>\n" c0_p0 c0_p1? c0_x* "</function>\n"
c1_x: "<parameter=" XML_KEY ">\n" XML_STRVAL
c1: "\n<function=noop>\n" c1_x* "</function>\n"
```

The declared-key literal is split into `"<parameter="` + `"KEY>\n"` so declared and generic
keys share the same first lexeme.

### Reviewer probe counts (44 cases, Qwen4 tokenizer)

| run | OK | REJ | ERR |
|---|---|---|---|
| before | 30 | 11 | 3 (1 TypeError, 2 ResponseFormatError) |
| after | 34 | 4 | 6 (all ResponseFormatError) |

The 4 REJ left are by design: integer with leading/trailing whitespace or an extra newline (the
template writes `tojson` with no padding), and object keys out of schema order (llguidance
`%json` fixes property order, same as the JSON path). The 6 ERR: 3 N1 refusals, `anyOf: 5`,
`type: ["integer", 5]` (both also refused by the JSON path), root `x-guidance: 5` (the JSON path
gives the same error in `_grammar_schema_json`). `window.py` (MTP `mask_window_logits` vs
step-by-step masks): 0 mismatches before and after, `completed True`.

### Tests

New `tests/test_constrained_qwen_xml_grammar.py` (47 tests). It does not need the Qwen4 pack: a
byte-level stand-in tokenizer (`llguidance.TokenizerWrapper`, one token per byte plus the 5
special tokens) runs the grammar from `_tool_call_xml_lark_grammar`, and every grammar goes
through `LLMatcher.validate_grammar`. It skips only without llguidance.
`tests/test_constrained_qwen_xml.py` (local-only, needs the pack, note in the module docstring)
gets 7 tests: template-rendered calls for a tool with no `parameters`, `{"type":"object"}`
(with and without args), untyped + `$ref` enum + required key with no property, Optional[Enum]
value and `null`, enum with null, an extra key, and a rejected `$ref` enum value.
`test_xml_grammar_shape` is updated for the split key literal.

```
uv run --no-sync --with 'pytest>=8' python -m pytest tests/test_constrained_qwen_xml.py \
  tests/test_constrained_qwen_xml_grammar.py tests/test_constrained.py \
  tests/test_llguidance_availability.py tests/test_tool_call_strict_startup.py -W ignore
  -> 167 passed, 1 skipped (was 113 passed, 1 skipped)
uv run --no-sync --with ruff ruff check mtplx/constrained.py tests/test_constrained_qwen_xml.py \
  tests/test_constrained_qwen_xml_grammar.py
  -> All checks passed!
```

## Phase 4 (log proof)

Goal: the server stdout proves that the strict tool-call grammar is on and
that it worked for each request. Before this phase, grammar masking was
silent and `mtplx_openai_generation` had no constraint fields.

Changes:

- `mtplx/constrained.py`: `ConstraintSpec.tool_call_format` (new optional
  field, `None` for response_format specs). `tool_call_constraint_spec` sets
  it on the cache-hit and cache-miss returns.
- `mtplx/server/openai.py`:
  - `_emit_request_event(payload)`: the one print point for per-request
    events (today `json.dumps(..., ensure_ascii=False)`), so a renderer can
    change the format in one place.
  - `_tool_call_strict_startup_line(tokenizer)`: startup line after
    "Chat template profile". `None` (no line) when MTPLX_TOOL_CALL_STRICT is
    off, so default logs do not change.
  - `request_observability["tool_call_format"]` is set next to
    `constrained_decoding`.
  - `_constraint_log_fields(stats, request_observability)`: `{}` when no
    constraint is active. Merged before `text_preview` into all four
    `mtplx_openai_generation` events (solo/serial, ar_batch, mtp_batch, and
    the stream-error envelope).
  - New `mtplx_tool_calls` event after tool parsing, in the non-stream and
    the streaming paths. Printed only when the request had tools. Same guard
    as the others (not warmup, not server console).

Example lines (made with the helpers and a stand-in tokenizer, not from a
live server):

```
[5/6] Strict tool calls: on (llguidance@1.8.0 derivre@0.3.12, format qwen_xml)
{"event": "mtplx_openai_generation", "prompt_tokens": 812, "completion_tokens": 64, "finish_reason": "tool_calls", "seed": 7, "constrained": "tool_call_strict", "tool_call_format": "qwen_xml", "constraint_masked_steps": 64, "constraint_mask_ms": 41.2, "constraint_completed": true, "text_preview": "<tool_call>\n<function=get_weather>"}
{"event": "mtplx_tool_calls", "parser_source": "qwen3_coder", "status": "success", "calls": 1, "names": ["get_weather"], "constrained": "tool_call_strict", "tool_call_format": "qwen_xml"}
```

Validation:

```
uv run --no-sync --with 'pytest>=8' python -m pytest tests/test_tool_call_strict_logging.py \
  tests/test_constrained_qwen_xml.py tests/test_constrained_qwen_xml_grammar.py \
  tests/test_constrained.py tests/test_llguidance_availability.py \
  tests/test_tool_call_strict_startup.py -q -W ignore
  -> 180 passed, 1 skipped (was 167 passed, 1 skipped; 13 new tests)
tests that read mtplx_openai_generation stdout (test_stream_error_receipt.py and
the 4 postcommit test files) -> 58 passed
ruff check mtplx/constrained.py tests/test_tool_call_strict_logging.py -> All checks passed!
ruff check --select F mtplx/server/openai.py -> All checks passed!
```

A live-server check of these lines is still open. This phase did not start a
server.

## Phase 5 (pretty logs)

The server terminal log printed one long JSON object per request. It now has
a readable format for a person at a terminal. The JSON lines stay byte for
byte the same for every machine reader.

Switch: `MTPLX_LOG_FORMAT=pretty|json|auto` (default `auto`).

- `auto`: pretty only when stdout is a TTY, else json.
- `json`: the old lines, byte for byte.
- Colors (ANSI) only in pretty mode, when stdout is a TTY and `NO_COLOR` is
  unset.
- Resolved once per process (`log_render.reset_log_format_cache()` for
  tests).

Code:

- New `mtplx/server/log_render.py`: `render_event(payload, *, color)`
  returns the text, or `None` for an unknown event (the caller then prints
  JSON). Also `log_format()`, `pretty_enabled()`, `color_enabled()`.
- `openai._emit_request_event` uses the renderer in pretty mode. The
  `mtplx_ssd_session_cache_reconcile` print goes through it too (with
  `ensure_ascii=True`, which keeps its old bytes). The
  `[mtplx] chat turn segmentation {json}` line is a dim one-liner in pretty
  mode and unchanged in json mode.
- Blank lines: each request block and each housekeeping line starts with one
  empty line. The `mtplx_tool_calls` event comes after its generation event,
  so it prints with no blank line and sits under its request block. The
  renderer has no state and never doubles a blank line.

Preview (plain, from `/tmp/q4log/preview.py`, made with the renderer, not
from a live server. The color version is `/tmp/q4log/preview.ansi`):

```

MTPLX is ready.
Listening: 127.0.0.1:8000
[qwen4-fixed-M4-verify] replay installed: aux=staged_sidecar inputs=host_ledger boundary=both donate=True kv_gather=stock positions=text

  ✓ 6630 → 93 tok  73.8 tok/s  1.53 s  stop
    "<tool_call>⏎<function=Bash>⏎<parameter=command>⏎rex session rename search-latest-news 2>&1 | head -5⏎</parameter>…"

  · session cache 70 entries · 34.9 GB / 34.4 GB · 0 deleted · 16.9 s

  ✓ 6630 → 93 tok  73.8 tok/s  1.53 s  tool_calls
    grammar tool_call_strict qwen_xml · 93 masked steps · 0.4 ms · completed
    "<tool_call>⏎<function=Bash>⏎<parameter=command>⏎rex session rename search-latest-news 2>&1 | head -5⏎</parameter>…"
    tool Bash, WebSearch · qwen3_coder · success · strict qwen_xml

  ↻ 812 → 211 tok  68.2 tok/s  3.10 s  stop  attempt 2, 1 blank retry
    "Here are the latest headlines:⏎1. "

  ✓ mtp_batch  6630 → 16384 tok  67.8 tok/s  4m 02s  length (max 16384)
    "Let me think about this step by step."

  ✗ mtp  123 → 4 tok  100 ms  error
    error engine_error · 500 · midstream failure
```

Consumers of the stdout JSON lines (all keep working, because a pipe or a
file is not a TTY, so `auto` gives json):

- The native app daemon log (`apps/MTPLXApp`) keeps stdout. No Swift code
  parses `mtplx_openai_generation` or `mtplx_ssd_session_cache_reconcile`
  (grep finds no match in `apps/`).
- Scripts that start `mtplx serve` with `> server.log 2>&1` (for example
  `scripts/build_flash_next_quality_pack.py`, `scripts/midform_gate.py`,
  `scripts/kvcache_soak_20260703.py`): not a TTY, so json.
- Tests that read the lines from `capsys` (not a TTY):
  `tests/test_stream_error_receipt.py` (`mtplx_openai_generation`),
  `tests/test_chat_turn_segments.py` (`[mtplx] chat turn segmentation`),
  `tests/test_tool_call_strict_logging.py`.
- Docs that name the events: `docs/server.md:232`, `CHANGELOG.md`,
  `docs/releases/v2.11.3.md`.

Not changed (outside the allowed files): the
`[qwen4-fixed-M4-verify] replay installed` line is printed in
`mtplx/graphbank.py:3179-3189`. It is already capped at 3 prints per process
(`_FIXED_M4_INSTALL_RECEIPTS < 3`), not every request. A pretty-mode dedupe
must go there. The startup lines and the banner did not change. There is
already an empty line before "MTPLX is ready.".

Validation:

```
uv run --no-sync --with 'pytest>=8' python -m pytest tests/test_log_render.py \
  tests/test_tool_call_strict_logging.py tests/test_constrained_qwen_xml.py \
  tests/test_constrained_qwen_xml_grammar.py tests/test_constrained.py \
  tests/test_llguidance_availability.py tests/test_tool_call_strict_startup.py \
  tests/test_stream_error_receipt.py tests/test_chat_turn_segments.py -W ignore
  -> 260 passed, 5 skipped (27 new tests in test_log_render.py)
tests/test_blank_retry_greedy.py tests/test_first_token_logprobs_api.py
tests/test_dashboard_endpoints.py tests/test_server_openai.py
tests/test_cold_tier_reconcile.py -> 593 passed, 2 skipped
uv run --no-sync python -c "import mtplx.server.openai" -> ok
uvx ruff check mtplx/server/log_render.py tests/test_log_render.py -> All checks passed!
uvx ruff check --select F mtplx/server/openai.py -> All checks passed!
```

A live-server check of the pretty format is still open. This phase did not
start a server. The running server keeps the old code until it restarts.

## Phase 6 (log polish)

Pretty mode only. JSON lines keep their bytes, plus two new keys (below).

1. No-call tool turns: the `mtplx_tool_calls` event with `calls == 0` and a
   no-tool status (`no_tool`, `none`, `no_tool_calls`, empty) prints nothing.
   `render_event` returns `""` and `_emit_request_event` skips it. The real
   statuses in `omlx_bridge/tool_calling.py` are `parsed`, `no_tool` and
   `malformed_as_content`, and the streaming lane writes `success`. Any
   other status on a no-call turn is a failed parse and stays visible, in
   red, for example `→ stop no call · qwen3_coder · malformed_as_content`.
2. Repeated names collapse in first-seen order: `WebSearch ×8`,
   `Fetch, WebSearch ×4`. When the line is too wide, the renderer first
   drops trailing names into `+N more`, then cuts only the final segment.
   A name is never cut in the middle. `streaming_translator` shows as
   `streaming`.
3. Finish word on tool turns. New key `has_tools` (bool) on
   `mtplx_openai_generation` in the ar_batch, mtp_batch and solo lanes, from
   `request_observability["request_has_tools"] = bool(tools_active)` at the
   chat call site. The error lane has no request observability and gets no
   key. New key `finish_reason` on `mtplx_tool_calls`: `tool_calls` when
   calls parsed, `length` stays `length` (#196/#197), else the generated
   finish. Pretty mode drops `stop` from the first line when `has_tools` is
   true, and the tool line starts with the final finish:
   `→ tool_calls WebSearch ×8 · streaming · success · strict qwen_xml`.
   `length` and `error` always show on the first line. Known gap: a tools
   turn with no call shows no finish word at all, because its tool line is
   hidden.
4. `[mtplx] background warmup {json}` goes through
   `_print_background_warmup_summary`. Pretty mode prints one dim line with
   a blank line before:
   `· warmup done 4.3 s · ladder 512 48.3 tok/s · 2560 72.9 tok/s · 1 skipped`.
   A state other than `done` is yellow.
5. The replay receipt moved to `graphbank._print_fixed_m4_install_receipt`.
   Pretty mode prints only the first install, as
   `· qwen4 verify replay installed (staged_sidecar, host_ledger, kv_gather=stock)`.
   Other formats keep the bracketed line and the cap of 3. The import of
   `log_render` is lazy. `log_render` imports nothing from `mtplx` and
   `mtplx/server/__init__.py` imports nothing, so there is no cycle.

Preview: `/tmp/q4log/preview.py` renders the live example events to
`/tmp/q4log/preview.txt` and `/tmp/q4log/preview.ansi`.

Validation:

```
target set (test_log_render.py ... test_chat_turn_segments.py) -> 292 passed, 5 skipped
  (baseline 260 passed, 5 skipped, 32 new tests)
test_qwen4_fixed_m4_copy_windows.py test_background_warmup.py
test_fixed_m4_dispatch_guard.py test_demotions_graphbank_sites.py -> 53 passed
test_graphbank_compiled_verify.py test_canon_policy_smalls.py
test_stream_error_receipt.py -> 123 passed
test_blank_retry_greedy.py test_first_token_logprobs_api.py
test_dashboard_endpoints.py test_server_openai.py
test_cold_tier_reconcile.py -> 593 passed, 2 skipped
uv run --no-sync python -c "import mtplx.server.openai, mtplx.graphbank" -> ok
uvx --offline ruff check log_render.py and the two test files -> All checks passed!
uvx --offline ruff check --select F openai.py graphbank.py -> All checks passed!
```

The running server keeps the old code until it restarts. No live check yet.
