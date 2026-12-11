"""Log proof for strict tool calls.

The server stdout must show that the strict tool-call grammar is on (startup
line) and that it worked for each request (constraint fields on
``mtplx_openai_generation`` and the ``mtplx_tool_calls`` event). These tests
need no model: the tokenizer is a small stand-in.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from mtplx import constrained
from mtplx.server import openai as server

_SPECIAL = {"<tool_call>": 1, "</tool_call>": 2, "<think>": 3, "</think>": 4}

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


class _Tokenizer:
    """Encodes the tool-call and think markers as one token each."""

    def __init__(self, chat_template: str | None = None):
        self.chat_template = chat_template

    def encode(self, text, add_special_tokens=False):
        if text in _SPECIAL:
            return [_SPECIAL[text]]
        return [100 + b for b in text.encode()]


_XML_TEMPLATE = "{{ '<tool_call>\\n<function=' + name }}"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("MTPLX_TOOL_CALL_STRICT", raising=False)
    monkeypatch.delenv("MTPLX_TOOL_CALL_STRICT_FORMAT", raising=False)


# _constraint_log_fields


def test_constraint_log_fields_empty_without_constraint():
    assert server._constraint_log_fields({}, {}) == {}
    assert server._constraint_log_fields(None, None) == {}
    assert (
        server._constraint_log_fields(
            {"constraint_active": False, "constraint_masked_steps": 0},
            {"request_id": "x"},
        )
        == {}
    )


def test_constraint_log_fields_active():
    fields = server._constraint_log_fields(
        {
            "constraint_active": True,
            "constraint_completed": True,
            "constraint_masked_steps": 42,
            "constraint_mask_time_s": 0.0123456,
        },
        {"constrained_decoding": "tool_call_strict", "tool_call_format": "qwen_xml"},
    )
    assert fields == {
        "constrained": "tool_call_strict",
        "tool_call_format": "qwen_xml",
        "constraint_masked_steps": 42,
        "constraint_mask_ms": 12.346,
        "constraint_completed": True,
    }


def test_constraint_log_fields_response_format_has_no_tool_call_format():
    fields = server._constraint_log_fields(
        {"constraint_active": True, "constraint_masked_steps": 3},
        {"constrained_decoding": "json_schema"},
    )
    assert fields["constrained"] == "json_schema"
    assert "tool_call_format" not in fields
    assert fields["constraint_mask_ms"] == 0.0


def test_generation_event_keeps_text_preview_last(capsys):
    server._emit_request_event(
        {
            "event": "mtplx_openai_generation",
            "prompt_tokens": 5,
            **server._constraint_log_fields(
                {"constraint_active": True, "constraint_masked_steps": 7},
                {"constrained_decoding": "tool_call_strict"},
            ),
            "text_preview": "hi",
        }
    )
    line = capsys.readouterr().out.strip()
    event = json.loads(line)
    assert list(event)[-1] == "text_preview"
    assert event["constrained"] == "tool_call_strict"
    assert event["constraint_masked_steps"] == 7


# mtplx_tool_calls event


def test_tool_calls_log_line(capsys):
    extraction = SimpleNamespace(
        parser_source="qwen3_coder",
        status="success",
        tool_calls=[
            {"id": "a", "type": "function", "function": {"name": "get_weather"}},
            {"id": "b", "type": "function", "function": {"name": "read_file"}},
        ],
    )
    payload = server._tool_calls_log_line(
        extraction,
        {"constrained_decoding": "tool_call_strict", "tool_call_format": "qwen_xml"},
    )
    assert payload == {
        "event": "mtplx_tool_calls",
        "parser_source": "qwen3_coder",
        "status": "success",
        "calls": 2,
        "names": ["get_weather", "read_file"],
        "constrained": "tool_call_strict",
        "tool_call_format": "qwen_xml",
    }
    server._emit_request_event(payload)
    assert json.loads(capsys.readouterr().out.strip()) == payload


def test_tool_calls_log_line_unconstrained():
    extraction = SimpleNamespace(parser_source="none", status="no_tool_calls", tool_calls=[])
    payload = server._tool_calls_log_line(extraction, None)
    assert payload["calls"] == 0
    assert payload["names"] == []
    assert payload["constrained"] is None
    assert payload["tool_call_format"] is None


# ConstraintSpec.tool_call_format


@pytest.mark.skipif(
    not constrained.LLGUIDANCE_AVAILABLE, reason="llguidance is not installed"
)
@pytest.mark.parametrize(
    ("template", "expected"),
    [(None, "json"), (_XML_TEMPLATE, "qwen_xml")],
)
def test_tool_call_constraint_spec_records_format(template, expected):
    tokenizer = _Tokenizer(template)
    first = constrained.tool_call_constraint_spec(_TOOLS, "auto", tokenizer)
    assert first is not None
    assert first.source_type == "tool_call_strict"
    assert first.tool_call_format == expected
    # The second call is a grammar cache hit and must carry the format too.
    second = constrained.tool_call_constraint_spec(_TOOLS, "auto", tokenizer)
    assert second.grammar == first.grammar
    assert second.tool_call_format == expected


def test_response_format_spec_has_no_tool_call_format():
    assert constrained.ConstraintSpec(grammar="g", source_type="json_object").tool_call_format is None


# startup line


def test_startup_line_off_by_default():
    assert server._tool_call_strict_startup_line(_Tokenizer()) is None


def test_startup_line_none_without_tokenizer(monkeypatch):
    monkeypatch.setenv("MTPLX_TOOL_CALL_STRICT", "1")
    assert server._tool_call_strict_startup_line(None) is None


def test_startup_line_on(monkeypatch, capsys):
    monkeypatch.setenv("MTPLX_TOOL_CALL_STRICT", "1")
    line = server._tool_call_strict_startup_line(_Tokenizer(_XML_TEMPLATE))
    assert line.startswith("[5/6] Strict tool calls: on (llguidance")
    assert str(constrained.LLGUIDANCE_VERSION) in line
    assert "llguidance llguidance" not in line
    assert line.endswith(", format qwen_xml)")
    server._startup_line(line)
    assert capsys.readouterr().out.strip() == line


def test_startup_line_shows_format_override(monkeypatch):
    monkeypatch.setenv("MTPLX_TOOL_CALL_STRICT", "on")
    monkeypatch.setenv("MTPLX_TOOL_CALL_STRICT_FORMAT", "json")
    line = server._tool_call_strict_startup_line(_Tokenizer(_XML_TEMPLATE))
    assert line is not None
    assert line.endswith("format json)")


# has_tools and the final finish_reason (pretty logs hold "stop" for tools)


def test_has_tools_log_field():
    assert server._has_tools_log_field(None) == {}
    assert server._has_tools_log_field({"warmup": True}) == {}
    assert server._has_tools_log_field({"request_has_tools": True}) == {"has_tools": True}
    assert server._has_tools_log_field({"request_has_tools": False}) == {"has_tools": False}


@pytest.mark.parametrize(
    ("finish", "calls", "expected"),
    [
        ("stop", 3, "tool_calls"),
        ("tool_calls", 1, "tool_calls"),
        ("length", 2, "length"),
        ("stop", 0, "stop"),
        ("length", 0, "length"),
        (None, 0, None),
    ],
)
def test_tool_event_finish_reason(finish, calls, expected):
    assert server._tool_event_finish_reason(finish, calls) == expected
