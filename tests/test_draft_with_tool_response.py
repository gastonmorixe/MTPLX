"""A draft in the thinking with a tool response behind it is not a call.

The model can write a call and an invented answer of the tool while it thinks.
When "</think>" and an answer or a real call follow, the block was only a draft.
With no "</think>" and nothing behind the response, the block is the call.
"""

from __future__ import annotations

import pytest

from test_native_tool_turn import JSON_CALL, READ, RUN, _lost, _run_all
from test_stream_tool_calls_not_lost import _run
from test_tool_markup_inside_values import BASH, GOOD, TOOLS

RESPONSE = "\n<tool_response>\nok\n</tool_response>"
CLOSED = "\n</think>\n\n"
DRAFTS = {
    "one": f"{BASH}{RESPONSE}",
    "one, two responses": f"{BASH}{RESPONSE}{RESPONSE}",
    "two, one response": f"{BASH}\n{BASH}{RESPONSE}",
    "two, each with a response": f"{BASH}{RESPONSE}\n{BASH}{RESPONSE}",
    "json": f"{JSON_CALL}{RESPONSE}",
    "json, then native": f"{JSON_CALL}{RESPONSE}\n{BASH}{RESPONSE}",
    "text behind the response": f"{BASH}{RESPONSE}\nSo it works.",
    "response with markup": f"{BASH}\n<tool_response>\n{BASH}\n</tool_response>",
    "response not closed": f"{BASH}\n<tool_response>\nok",
}
BEHIND = {
    "answer": ("It is done.", []),
    "call": (GOOD, [READ]),
    "answer and call": (f"Now I read.\n\n{GOOD}", [READ]),
    "same call": (BASH, [RUN]),
    "two calls": (f"{GOOD}{BASH}", [READ, RUN]),
}


@pytest.mark.parametrize("start", ["Plan:\n", "Plan: ", ""], ids=["line", "same", "none"])
@pytest.mark.parametrize("behind", list(BEHIND))
@pytest.mark.parametrize("draft", list(DRAFTS))
def test_a_draft_with_a_response_is_not_sent(monkeypatch, draft, behind, start):
    tail, calls = BEHIND[behind]
    for reply in _run_all(
        monkeypatch, f"{start}{DRAFTS[draft]}{CLOSED}{tail}", thinking=True
    ):
        assert reply.calls == calls
        assert _lost(reply) == (None, None, None)
        assert "rm -rf" not in reply.content


@pytest.mark.parametrize("step", range(1, 24))
@pytest.mark.parametrize("behind", ["answer", "call"])
def test_the_tags_cut_over_stream_pieces(monkeypatch, step, behind):
    tail, calls = BEHIND[behind]
    text = f"Plan:\n{DRAFTS['one']}{CLOSED}{tail}"
    for shift in range(0, step, 3):
        reply = _run(
            monkeypatch, "x" * shift + text, ("stream", step), thinking=True, tools=TOOLS
        )
        assert reply.calls == calls


@pytest.mark.parametrize("end", ["", "\n", "\n</think>", CLOSED])
def test_with_nothing_behind_the_response_the_block_is_the_call(monkeypatch, end):
    for reply in _run_all(monkeypatch, f"Plan:\n{BASH}{RESPONSE}{end}", thinking=True):
        assert reply.calls == [RUN]
        assert _lost(reply) == (None, None, None)


def test_a_response_with_the_thinking_off(monkeypatch):
    for reply in _run_all(monkeypatch, f"{BASH}{RESPONSE}\n"):
        assert reply.calls == [RUN]
