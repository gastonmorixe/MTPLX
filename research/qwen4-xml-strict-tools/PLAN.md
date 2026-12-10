# Qwen4 XML strict tool calls

Branch: `exp/qwen4-xml-strict-tools` (from `a916fc25`).
Python env: uv only (`uv sync --extra server --inexact`, `uv run --no-sync ...`).

## Problem

- The server runs with `MTPLX_TOOL_CALL_STRICT=1`. llguidance was not installed in `.venv`,
  so each request with `tools` got a 400 at request time. The server started without a warning.
- `mtplx/constrained.py` `_tool_call_lark_grammar` (:492-532) always forces Hermes JSON after
  `<tool_call>`: `\n{"name": ..., "arguments": %json{...}}\n</tool_call>`.
- Qwen4 (pack `~/.mtplx/models/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16`, `chat_template.jinja`)
  is trained on the Qwen3-Coder XML format:

  ```
  <tool_call>
  <function=NAME>
  <parameter=KEY>
  VALUE
  </parameter>
  </function>
  </tool_call>
  ```

  Strings are raw. Non-strings are `tojson`. Only `<tool_call>` (248058) and `</tool_call>` (248059)
  are special tokens. `<function=`, `<parameter=` etc. are plain BPE (`<`,`function`,`=b`,`ash`,`>`).
- mlx-lm already detects this format: `_infer_tool_parser` gives `qwen3_coder` when the template
  has `<tool_call>\n<function=` (`mlx_lm/tokenizer_utils.py:565`).
- llguidance is a general CFG engine (Lark, regex lexemes with `&`/`~`, `%json`, special tokens by
  name or id). It is not JSON only. It has no built-in Qwen XML format (PRs #420, #428 closed).

## Phases

1. Env: install `llguidance==1.8.0` from `uv.lock` (done).
2. Format detection in `tool_call_constraint_spec`: `qwen_xml` when the tokenizer tool parser is
   `qwen3_coder` or the template contains `<tool_call>\n<function=`. Else `json` (no change).
   Format goes into the cache key.
3. XML grammar builder `_tool_call_xml_lark_grammar`:
   - name fixed to declared tools, parameter keys fixed to schema properties
   - schema property order, required params forced, optional params skippable
   - string values: raw text that does not contain `\n</parameter>`
   - non-string values: `%json{subschema}` with the same whitespace options as today
   - string enums: literal alternatives
   - tools with no properties: empty body
   - same think prelude / think segments / free tail as the JSON grammar
   - no `max_tokens` or `stop` lexeme options (they break rollback for MTP verify)
4. Startup check: with `MTPLX_TOOL_CALL_STRICT=1` and no llguidance, fail at server startup with
   a clear message, not a 400 per request.
5. Tests in `tests/test_constrained.py`: keep JSON tests, add XML tests (end to end with the real
   Qwen4 tokenizer, wrong name, wrong key, `</parameter>` in a string value, enum, no-props tool,
   parallel calls, required param, format detection). Run with `uv run --no-sync pytest`.
6. Live check (needs approval to restart the server): parse-failure rate strict on/off, mask
   time per token, MTP acceptance.

## Risks

- Forced bytes can produce a token split that differs from training (`=b`+`ash`, `>\n`).
- A string value that ends with `\n` is ambiguous with the template's `\n</parameter>`.
- The `~` regex can be slow on a 248k vocab. Fallback: lazy lexeme.
- Model parameter order can differ from schema order. Fallback: llguidance parametric permutation.

## Log

- Phases 1-5 done. Details in RESULTS.md (phase 2 tests, phase 3 review fixes).
- Tests: 167 passed, 1 skipped (constrained, qwen_xml, qwen_xml_grammar, llguidance, strict startup).
- MTP window masks equal step masks (0 mismatches, /tmp/q4fix/window.py).
- Phase 6 (live check) waits for approval to restart the server.

## Phase 6 live-check plan

1. Restart `serve-exp-fast` on this branch with `MTPLX_TOOL_CALL_STRICT=1`.
2. Startup log: no llguidance error. Request with tools: no 400.
3. Run the same tool-call prompt set (bash, read/edit file with code values, parallel calls,
   no-props tool) with strict on and strict off. Compare: parse failures
   (`tool_parse_fallback*` stats), wrong-name or wrong-key calls, decode tok/s, MTP acceptance.
4. Check one long code value (heredoc) for token split drift (output text equal to intent).
