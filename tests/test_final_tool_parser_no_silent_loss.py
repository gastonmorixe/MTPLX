"""The final tool-call parser sends every readable call and reports the others.

On 2026-12-23 a reply with two correct calls reached the client with one:
mlx-lm's qwen3_coder parser evaluates a value whose schema type is a union
(``["string", "integer"]``) as a Python literal, so the id ``1d`` raised, the
error was swallowed, and the turn still counted as parsed.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from mtplx.server.omlx_bridge.tool_calling import (
    extract_tool_calls_with_thinking,
    parse_tool_calls,
)

qwen3_coder = pytest.importorskip("mlx_lm.tool_parsers.qwen3_coder")

NATIVE = SimpleNamespace(
    has_tool_calling=True,
    tool_call_start="<tool_call>",
    tool_call_end="</tool_call>",
    tool_parser=qwen3_coder.parse_tool_call,
)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "task",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string"},
                    "id": {"type": ["string", "integer"]},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
]


def call(name: str, **params: str) -> str:
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


UNREADABLE = "<tool_call>\n<function=read>\nno parameter tags here\n</function>\n</tool_call>"


def sent(result) -> list[tuple[str, dict]]:
    return [
        (c["function"]["name"], json.loads(c["function"]["arguments"]))
        for c in result.tool_calls or []
    ]


@pytest.mark.parametrize("tokenizer", [NATIVE, None], ids=["native", "own"])
@pytest.mark.parametrize("first", [True, False], ids=["1a-first", "1a-last"])
def test_union_typed_id_does_not_lose_the_call(tokenizer, first) -> None:
    odd, good = call("task", action="done", id="1a"), call("read", path="/a")
    text = "\n".join([odd, good] if first else [good, odd])
    want = [("task", {"action": "done", "id": "1a"}), ("read", {"path": "/a"})]

    result = parse_tool_calls(text, tokenizer, TOOLS)

    assert sent(result) == (want if first else want[::-1])
    assert (result.status, result.dropped_calls, result.dropped_reason) == ("parsed", 0, None)


def test_every_call_with_a_union_typed_id_arrives_in_order() -> None:
    text = "\n".join(call("task", action="done", id=i) for i in ("1a", "2", "1c"))
    result = parse_tool_calls(text, NATIVE, TOOLS)
    assert [args["id"] for _, args in sent(result)] == ["1a", 2, "1c"]
    assert result.status == "parsed"


@pytest.mark.parametrize("tokenizer", [NATIVE, None], ids=["native", "own"])
def test_nothing_is_sent_from_an_unreadable_call_on(tokenizer) -> None:
    text = "\n".join([call("read", path="/a"), UNREADABLE, call("read", path="/b")])
    result = parse_tool_calls(text, tokenizer, TOOLS)
    assert sent(result) == [("read", {"path": "/a"})]
    assert result.status == "partial"
    assert result.dropped_calls == 2
    assert result.dropped_reason == "unreadable_arguments"


@pytest.mark.parametrize("tokenizer", [NATIVE, None], ids=["native", "own"])
def test_unreadable_call_alone_never_becomes_an_empty_call(tokenizer) -> None:
    result = parse_tool_calls(UNREADABLE, tokenizer, TOOLS)
    assert result.tool_calls is None
    assert result.status == "malformed_as_content"


@pytest.mark.parametrize("tokenizer", [NATIVE, None], ids=["native", "own"])
def test_undeclared_name_beside_a_declared_one_reaches_the_client(tokenizer) -> None:
    text = call("unknown_tool", x="1") + "\n" + call("read", path="/a")
    result = parse_tool_calls(text, tokenizer, TOOLS)
    assert [name for name, _ in sent(result)] == ["unknown_tool", "read"]
    assert result.dropped_calls == 0
    # Behind a value, it can be an example that this value holds.
    text = call("read", path="/a") + "\n" + call("unknown_tool", x="1")
    result = parse_tool_calls(text, tokenizer, TOOLS)
    assert (sent(result), result.dropped_calls) == ([], 1)
    assert (result.dropped_reason, result.dropped_at_least) == ("markup_in_value", True)


@pytest.mark.parametrize("tokenizer", [NATIVE, None], ids=["native", "own"])
def test_cut_off_call_after_a_good_one_is_reported(tokenizer) -> None:
    text = call("read", path="/a") + "\n<tool_call>\n<function=read>\n<parameter=path>\n/b"
    result = parse_tool_calls(text, tokenizer, TOOLS)
    assert sent(result) == [("read", {"path": "/a"})]
    assert (result.status, result.dropped_reason) == ("partial", "unclosed")


def test_the_report_survives_the_thinking_wrapper() -> None:
    text = call("read", path="/a") + "\n" + UNREADABLE
    for thinking, content in (("", text), (text, "")):
        result = extract_tool_calls_with_thinking(thinking, content, NATIVE, TOOLS)
        assert (result.status, result.dropped_calls) == ("partial", 1)
