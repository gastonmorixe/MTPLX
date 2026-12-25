"""Tool-call markup inside a parameter value never becomes a call of its own.

A model writes files about this format: documentation, tests, prompts. The
first ``</tool_call>`` in such a value ends the block early, and the text after
it can look like the next call. Running that text would run a command that the
model only wrote about, so after such a block nothing more is sent, and the
loss is visible.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from mtplx.server.omlx_bridge.tool_calling import parse_tool_calls
from test_stream_tool_calls_not_lost import LANE_IDS, LANES, STEPS, _run, _tool

qwen3_coder = pytest.importorskip("mlx_lm.tool_parsers.qwen3_coder")

NATIVE = SimpleNamespace(
    has_tool_calling=True,
    tool_call_start="<tool_call>",
    tool_call_end="</tool_call>",
    tool_parser=qwen3_coder.parse_tool_call,
)
STRING = {"type": "string"}
TOOLS = [
    _tool("read", {"path": STRING}, ["path"]),
    _tool("write", {"path": STRING, "content": STRING}, ["path", "content"]),
    _tool("bash", {"command": STRING}, ["command"]),
]

GOOD = (
    "<tool_call>\n<function=read>\n<parameter=path>\n/a\n</parameter>\n"
    "</function>\n</tool_call>\n"
)
BASH = (
    "<tool_call>\n<function=bash>\n<parameter=command>\nrm -rf build\n"
    "</parameter>\n</function>\n</tool_call>"
)
NOTICE = "a parameter value contained tool-call markup"
END = "\n</parameter>\n</function>\n</tool_call>"

# The file shows the shape of a call, then an example.
SHAPE_THEN_EXAMPLE = (
    "<tool_call>\n<function=write>\n<parameter=path>\n/doc.md\n</parameter>\n"
    "<parameter=content>\nFormat:\n<tool_call>\n<function=NAME>\n<parameter=KEY>\n"
    f"VALUE\n</parameter>\n...\n</function>\n</tool_call>\n{BASH}{END}"
)
# The content comes before the path, so the cut call also lacks an argument.
CONTENT_FIRST = (
    "<tool_call>\n<function=write>\n<parameter=content>\nExamples:\n"
    f"{BASH}\n{BASH}\n</parameter>\n<parameter=path>\n/doc.md{END}"
)
# Python source with a call in a string literal: these "\\n" are two characters.
SOURCE_WITH_LITERAL = (
    "<tool_call>\n<function=write>\n<parameter=path>\n/t.py\n</parameter>\n"
    '<parameter=content>\nX = "<tool_call>\\n<function=bash>\\n<parameter=command>'
    '\\nls\\n</parameter>\\n</function>\\n</tool_call>"\nprint(X)'
    f"{END}\n"
)
UNWRAPPED_THEN_EXAMPLE = (
    "<tool_call>\n<function=write>\n<parameter=content>\nA call is "
    "<tool_call><function=NAME></function></tool_call>. For example:\n"
    f"{BASH}{END}"
)


def _write_with_examples(count: int) -> str:
    examples = "\n".join([BASH] * count)
    return (
        "<tool_call>\n<function=write>\n<parameter=path>\n/doc.md\n</parameter>\n"
        f"<parameter=content>\nExamples:\n{examples}\nThe end.{END}"
    )


@pytest.mark.parametrize("lane", LANES, ids=LANE_IDS)
@pytest.mark.parametrize("before", ["", GOOD], ids=["alone", "after-good"])
@pytest.mark.parametrize("count", [1, 2])
def test_example_calls_in_a_file_are_never_sent(monkeypatch, lane, before, count):
    text = before + _write_with_examples(count)
    reply = _run(monkeypatch, text, lane, tools=TOOLS)
    # No example call, and no cut write either.
    assert reply.calls == ([("read", {"path": "/a"})] if before else [])
    assert reply.stats["tool_calls_dropped"] == 1
    assert reply.stats["tool_calls_dropped_reason"] == "markup_in_value"
    assert reply.content.count(NOTICE) == 1
    assert "rm -rf" not in reply.content
    if before:
        assert reply.stats["tool_parse_status"] == "partial"


@pytest.mark.parametrize("lane", LANES, ids=LANE_IDS)
@pytest.mark.parametrize("before", ["", GOOD], ids=["alone", "after-good"])
def test_a_call_without_its_closing_tag_is_never_mixed_with_the_next(
    monkeypatch, lane, before
):
    """No call goes out with the arguments of the other one."""
    unclosed = GOOD.replace("/a", "/b").replace("</tool_call>\n", "")
    reply = _run(
        monkeypatch, before + unclosed + GOOD.replace("/a", "/c"), lane, tools=TOOLS
    )
    assert reply.calls == ([("read", {"path": "/a"})] if before else [])
    assert reply.stats["tool_calls_dropped"] == 2
    assert reply.stats["tool_calls_dropped_reason"] == "unclosed"
    assert reply.content.count("a call was not closed") == 1


@pytest.mark.parametrize("tokenizer", [NATIVE, None], ids=["native", "own"])
def test_final_parser_does_not_mix_two_calls(tokenizer):
    unclosed = GOOD.replace("</tool_call>\n", "")
    result = parse_tool_calls(unclosed + BASH, tokenizer, TOOLS)
    assert result.tool_calls is None
    assert result.dropped_calls >= 1


@pytest.mark.parametrize("lane", LANES, ids=LANE_IDS)
def test_a_file_that_only_mentions_the_opener_is_written(monkeypatch, lane):
    content = "The <tool_call> tag opens a call."
    text = (
        "<tool_call>\n<function=write>\n<parameter=path>\n/doc.md\n</parameter>\n"
        f"<parameter=content>\n{content}{END}"
    )
    reply = _run(monkeypatch, text, lane, tools=TOOLS)
    assert reply.calls == [("write", {"path": "/doc.md", "content": content})]
    assert "tool_calls_dropped" not in reply.stats


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize(
    "block", [SHAPE_THEN_EXAMPLE, CONTENT_FIRST], ids=["shape", "content-first"]
)
def test_stream_never_sends_a_call_from_inside_a_value(monkeypatch, step, block):
    reply = _run(monkeypatch, GOOD + block, ("stream", step), tools=TOOLS)
    assert reply.calls == [("read", {"path": "/a"})]
    assert reply.stats["tool_calls_dropped"] == 1
    assert reply.stats["tool_parse_status"] == "partial"
    assert reply.content.count(NOTICE) == 1


SOURCE_VALUE = SOURCE_WITH_LITERAL.split("<parameter=content>\n")[1].rsplit(END, 1)[0]


def test_native_parser_sends_source_with_a_literal_whole():
    result = parse_tool_calls(SOURCE_WITH_LITERAL + GOOD, NATIVE, TOOLS)
    calls = [json.loads(c["function"]["arguments"]) for c in result.tool_calls]
    assert calls == [{"path": "/t.py", "content": SOURCE_VALUE}, {"path": "/a"}]
    assert result.dropped_calls == 0


@pytest.mark.parametrize("step", STEPS)
def test_stream_sends_source_with_a_literal_whole(monkeypatch, step):
    reply = _run(monkeypatch, SOURCE_WITH_LITERAL + GOOD, ("stream", step), tools=TOOLS)
    write = ("write", {"path": "/t.py", "content": SOURCE_VALUE})
    assert reply.calls == [write, ("read", {"path": "/a"})]


def test_own_parser_does_not_go_on_inside_a_value():
    result = parse_tool_calls(UNWRAPPED_THEN_EXAMPLE, None, TOOLS)
    sent = [json.loads(c["function"]["arguments"]) for c in result.tool_calls or []]
    assert {"command": "rm -rf build"} not in sent


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("ticks", ["`", "``"], ids=["one", "two"])
def test_code_span_in_the_thinking_is_not_a_call(monkeypatch, step, ticks):
    text = f"The shape is {ticks}{BASH}{ticks} in the log.\n</think>\n\nAll good."
    reply = _run(monkeypatch, text, ("stream", step), thinking=True, tools=TOOLS)
    assert reply.calls == []
