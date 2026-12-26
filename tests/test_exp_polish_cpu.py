"""CPU-only unit tests for strict tool calls, lexer limits and the M1/M2 decode defaults.

Covers:
1. Strict tool calls with tool_choice="required" (both Qwen XML and Hermes JSON,
   with and without thinking) and distinct cache keys vs tool_choice="auto".
2. _DEFAULT_MAX_LEXER_STATES >= 2_000_000 and LLParserLimits wiring.
3. Apple M1/M2 default-on policy for MTPLX_R05_ATTN_SPLIT, MTPLX_R09_HC, and
   MTPLX_R10_VERIFY with explicit opt-out and M3+/M5 default-off behavior.
"""

from __future__ import annotations

import json

import pytest

from mtplx import constrained
from mtplx import hardware
from mtplx.constrained import (
    ResponseFormatError,
    _DEFAULT_MAX_LEXER_STATES,
    _llguidance_parser_limits,
    _max_lexer_states,
    _tool_call_lark_grammar,
    _tool_call_xml_lark_grammar,
    tool_call_constraint_spec,
)
from mtplx.models import qwen4_exp

llg = pytest.importorskip("llguidance")

_SPECIAL = ("<tool_call>", "</tool_call>", "<think>", "</think>", "<eos>")
_EOS_ID = 256 + _SPECIAL.index("<eos>")


class _ByteTokenizer:
    """Pure-CPU byte-level tokenizer for llguidance grammar validation."""

    eos_token_id = _EOS_ID
    bos_token_id = None
    tokens = [bytes([i]) for i in range(256)] + [b"\xff" + s.encode() for s in _SPECIAL]
    special_token_ids = list(range(256, 256 + len(_SPECIAL)))

    def __call__(self, text):
        return list(text) if isinstance(text, bytes) else list(text.encode())


_LLTOK = llg.LLTokenizer(llg.TokenizerWrapper(_ByteTokenizer()))


def _ids(text: str) -> list[int]:
    out: list[int] = []
    i = 0
    while i < len(text):
        for k, special in enumerate(_SPECIAL):
            if text.startswith(special, i):
                out.append(256 + k)
                i += len(special)
                break
        else:
            out.extend(text[i].encode())
            i += 1
    return out


def _accepts_full(grammar: str, text: str) -> bool:
    """True when ``text`` is a complete legal generation (accepts EOS)."""
    matcher = llg.LLMatcher(_LLTOK, grammar, limits=_llguidance_parser_limits())
    assert not matcher.is_error(), matcher.get_error()
    ids = _ids(text)
    if matcher.validate_tokens(ids) != len(ids):
        return False
    assert matcher.consume_tokens(ids)
    return bool(matcher.is_accepting()) and matcher.validate_tokens([_EOS_ID]) == 1


class _StubTokenizer:
    """Lightweight tokenizer stub for tool_call_constraint_spec (no GPU/HF load)."""

    def __init__(self, *, qwen_xml: bool, with_think: bool = True):
        self.chat_template = (
            "<tool_call>\n<function=x>" if qwen_xml else "<tool_call>\n{\"name\": \"x\"}"
        )
        self._vocab = {
            "<tool_call>": 1,
            "</tool_call>": 2,
        }
        if with_think:
            self._vocab["<think>"] = 3
            self._vocab["</think>"] = 4

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._vocab:
            return [self._vocab[text]]
        return [10, 11]


_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }
]

_XML_CALL = (
    "<tool_call>\n"
    "<function=get_weather>\n"
    "<parameter=city>\n"
    "Boston\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>"
)

_JSON_CALL = (
    "<tool_call>\n"
    + json.dumps({"name": "get_weather", "arguments": {"city": "Boston"}})
    + "\n</tool_call>"
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in (
        "MTPLX_TOOL_CALL_STRICT_FORMAT",
        "MTPLX_THINK_PRELUDE_MAX_CHARS",
        "MTPLX_MAX_LEXER_STATES",
        "MTPLX_R05_ATTN_SPLIT",
        "MTPLX_R09_HC",
        "MTPLX_R10_VERIFY",
    ):
        monkeypatch.delenv(var, raising=False)
    qwen4_exp._is_apple_m1_or_m2.cache_clear()
    yield
    qwen4_exp._is_apple_m1_or_m2.cache_clear()


# --- 1. tool_choice="required" grammar + cache key tests -------------------


@pytest.mark.parametrize("include_think", [True, False])
def test_xml_required_grammar_enforces_at_least_one_tool_call(include_think):
    functions = [("get_weather", _TOOLS[0]["function"]["parameters"])]
    grammar = _tool_call_xml_lark_grammar(
        functions, include_think=include_think, require_call=True
    )
    assert llg.LLMatcher.validate_grammar(grammar) == "", grammar

    # Plain-text-only output without a tool call must not be accepted.
    assert not _accepts_full(grammar, "It is sunny in Boston.")
    assert not _accepts_full(grammar, "")

    # Direct tool call without think is accepted.
    assert _accepts_full(grammar, _XML_CALL)
    assert _accepts_full(grammar, "Checking now.\n" + _XML_CALL + "\n")

    if include_think:
        # Think-only output without a tool call must be rejected.
        assert not _accepts_full(grammar, "thinking...</think>\nNo call needed.")
        assert not _accepts_full(grammar, "<think>thinking...</think>")
        # Think prelude or full think block followed by a tool call is accepted.
        assert _accepts_full(grammar, "need weather</think>\n\n" + _XML_CALL)
        assert _accepts_full(grammar, "<think>need weather</think>\n\n" + _XML_CALL)


@pytest.mark.parametrize("include_think", [True, False])
def test_json_required_grammar_enforces_at_least_one_tool_call(include_think):
    functions = [("get_weather", _TOOLS[0]["function"]["parameters"])]
    grammar = _tool_call_lark_grammar(
        functions, include_think=include_think, require_call=True
    )
    assert llg.LLMatcher.validate_grammar(grammar) == "", grammar

    # Plain-text-only output without a tool call must not be accepted.
    assert not _accepts_full(grammar, "It is sunny in Boston.")
    assert not _accepts_full(grammar, "")

    # Direct tool call without think is accepted.
    assert _accepts_full(grammar, _JSON_CALL)
    assert _accepts_full(grammar, "Checking now.\n" + _JSON_CALL + "\n")

    if include_think:
        # Think-only output without a tool call must be rejected.
        assert not _accepts_full(grammar, "thinking...</think>\nNo call needed.")
        assert not _accepts_full(grammar, "<think>thinking...</think>")
        # Think prelude or full think block followed by a tool call is accepted.
        assert _accepts_full(grammar, "need weather</think>\n\n" + _JSON_CALL)
        assert _accepts_full(grammar, "<think>need weather</think>\n\n" + _JSON_CALL)


@pytest.mark.parametrize("qwen_xml", [True, False])
def test_tool_choice_auto_and_required_have_distinct_cache_keys(qwen_xml):
    tok = _StubTokenizer(qwen_xml=qwen_xml, with_think=True)
    with constrained._CACHE_LOCK:
        constrained._GRAMMAR_CACHE.clear()

    auto_spec = tool_call_constraint_spec(_TOOLS, "auto", tok)
    req_spec = tool_call_constraint_spec(_TOOLS, "required", tok)
    auto_spec_again = tool_call_constraint_spec(_TOOLS, None, tok)
    req_spec_again = tool_call_constraint_spec(_TOOLS, "required", tok)

    assert auto_spec is not None and req_spec is not None
    assert auto_spec.grammar != req_spec.grammar
    assert auto_spec_again is not None and auto_spec_again.grammar == auto_spec.grammar
    assert req_spec_again is not None and req_spec_again.grammar == req_spec.grammar

    # Confirm cache holds two separate entries (one for auto, one for required).
    with constrained._CACHE_LOCK:
        assert len(constrained._GRAMMAR_CACHE) == 2

    # Confirm runtime semantics match: auto accepts plain text, required rejects it.
    assert _accepts_full(auto_spec.grammar, "plain reply")
    assert not _accepts_full(req_spec.grammar, "plain reply")
    sample_call = _XML_CALL if qwen_xml else _JSON_CALL
    assert _accepts_full(req_spec.grammar, sample_call)


def test_tool_choice_none_and_unsupported_values():
    tok = _StubTokenizer(qwen_xml=True)
    assert tool_call_constraint_spec(_TOOLS, "none", tok) is None
    with pytest.raises(ResponseFormatError):
        tool_call_constraint_spec(_TOOLS, "unsupported_mode", tok)


# --- 2. _DEFAULT_MAX_LEXER_STATES tests ------------------------------------


def test_default_max_lexer_states_is_at_least_two_million(monkeypatch):
    assert _DEFAULT_MAX_LEXER_STATES >= 2_000_000
    assert _max_lexer_states() == _DEFAULT_MAX_LEXER_STATES

    limits = _llguidance_parser_limits()
    assert limits is not None
    assert limits.max_lexer_states == _DEFAULT_MAX_LEXER_STATES

    monkeypatch.setenv("MTPLX_MAX_LEXER_STATES", "3500000")
    assert _max_lexer_states() == 3_500_000
    assert _llguidance_parser_limits().max_lexer_states == 3_500_000

    monkeypatch.setenv("MTPLX_MAX_LEXER_STATES", "not-a-number")
    assert _max_lexer_states() == _DEFAULT_MAX_LEXER_STATES


# --- 3. R05 / R09 / R10 Apple M1/M2 default-on tests -----------------------


def _mock_chip(monkeypatch, chip_name: str) -> None:
    qwen4_exp._is_apple_m1_or_m2.cache_clear()
    monkeypatch.setattr(
        hardware,
        "detect_apple_silicon",
        lambda: {"chip": chip_name, "is_apple_silicon": "Apple M" in chip_name},
    )


@pytest.mark.parametrize("chip", ["Apple M1", "Apple M1 Ultra", "Apple M2", "Apple M2 Max"])
def test_r05_r09_r10_default_on_for_m1_and_m2(monkeypatch, chip):
    _mock_chip(monkeypatch, chip)
    assert qwen4_exp._r05_attn_split_enabled() is True
    assert qwen4_exp._r09_hc_enabled() is True
    assert qwen4_exp._r10_verify_enabled() is True


@pytest.mark.parametrize("off_val", ["0", "false", "off", "no", "FALSE"])
def test_r05_r09_r10_explicit_off_overrides_m1_m2_default(monkeypatch, off_val):
    _mock_chip(monkeypatch, "Apple M1 Ultra")
    monkeypatch.setenv("MTPLX_R05_ATTN_SPLIT", off_val)
    monkeypatch.setenv("MTPLX_R09_HC", off_val)
    monkeypatch.setenv("MTPLX_R10_VERIFY", off_val)
    assert qwen4_exp._r05_attn_split_enabled() is False
    assert qwen4_exp._r09_hc_enabled() is False
    assert qwen4_exp._r10_verify_enabled() is False


@pytest.mark.parametrize("chip", ["Apple M3 Max", "Apple M4 Max", "Apple M5 Max", "Intel Core i9"])
def test_r05_r09_r10_default_off_for_m3_plus_and_non_apple(monkeypatch, chip):
    _mock_chip(monkeypatch, chip)
    assert qwen4_exp._r05_attn_split_enabled() is False
    assert qwen4_exp._r09_hc_enabled() is False
    assert qwen4_exp._r10_verify_enabled() is False


def test_r05_r09_r10_explicit_on_overrides_m5_default(monkeypatch):
    _mock_chip(monkeypatch, "Apple M5 Max")
    monkeypatch.setenv("MTPLX_R05_ATTN_SPLIT", "1")
    monkeypatch.setenv("MTPLX_R09_HC", "true")
    monkeypatch.setenv("MTPLX_R10_VERIFY", "on")
    assert qwen4_exp._r05_attn_split_enabled() is True
    assert qwen4_exp._r09_hc_enabled() is True
    assert qwen4_exp._r10_verify_enabled() is True
