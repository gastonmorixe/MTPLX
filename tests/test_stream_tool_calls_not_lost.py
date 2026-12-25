"""A tool call the model wrote reaches the client, or its loss is visible.

Each reply here is synthetic. The shapes come from real replies that lost
calls while the server reported success:

* the model ended a sentence and opened ``<tool_call>`` on the same line, still
  in its thinking, so the call lost its envelope;
* a call that does not agree with the tool schema followed a good call, and the
  stream dropped it;
* a block nobody can read stood between two good calls, and the calls from
  there on were lost with no sign.

The tests drive the server with a scripted generation, so no model loads.
"""

from __future__ import annotations

import asyncio
import json
import logging

import pytest
from fastapi.testclient import TestClient

from mtplx.server import openai as oa
from test_server_openai import _fake_state, _stream_payloads

STEPS = (1, 4, 17, None)
LANES = [("stream", step) for step in STEPS] + [("nonstream", None)]
LANE_IDS = [f"{kind}-{step or 'all'}" for kind, step in LANES]


def _tool(name, properties, required=()):
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(required),
            },
        },
    }


TOOLS = [
    _tool("Read", {"file_path": {"type": "string"}}, ["file_path"]),
    _tool(
        "Task",
        {
            "action": {"type": "string", "enum": ["start", "done"]},
            "id": {"type": ["string", "integer"]},
        },
        ["action"],
    ),
]


def _call(name, body_newline="\n", **params):
    body = "".join(
        f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in params.items()
    )
    return (
        f"<tool_call>\n<function={name}>{body_newline}{body}</function>\n</tool_call>"
    )


READ_A = _call("Read", file_path="/a.py")
READ_B = _call("Read", file_path="/b.py")
READ_C = _call("Read", file_path="/c.py")
BAD_ENUM = _call("Task", action="finished", id="7x")
UNREADABLE = "<tool_call>\n<function=Read>\nthe file /secret.py\n</function>\n</tool_call>"

A = ("Read", {"file_path": "/a.py"})
B = ("Read", {"file_path": "/b.py"})
C = ("Read", {"file_path": "/c.py"})
FINISHED = ("Task", {"action": "finished", "id": "7x"})
def _notice(count, why):
    many = count > 1
    return (
        f"[{count} tool call{'s' if many else ''} in this reply "
        f"{'were' if many else 'was'} not run: {why}. "
        f"Send {'them' if many else 'it'} again.]"
    )


NOTICE = _notice(2, "a call could not be read")


class _Reply:
    def __init__(self, calls, content, reasoning, finish, stats):
        self.calls = calls
        self.content = content
        self.reasoning = reasoning
        self.finish = finish
        self.stats = stats


def _run(monkeypatch, text, lane, *, thinking=False, headers=None, **request):
    kind, step = lane
    size = step or max(1, len(text))
    pieces = [text[i : i + size] for i in range(0, len(text), size)]
    state = _fake_state()
    state.args.stats_footer = False
    state.args.stream_interval = 1
    state.runtime.tokenizer.decode = lambda tokens, **_kwargs: "".join(
        pieces[token] for token in tokens
    )
    monkeypatch.setattr(oa, "_encode_messages", lambda *_a, **_k: [1, 2, 3])

    def generate(_state, _prompt, **kwargs):
        callback = kwargs.get("token_callback")
        if callback is not None:
            for index in range(len(pieces)):
                callback([index])
        return {
            "text": text,
            "tokens": list(range(len(pieces))),
            "stats": {
                "generation_mode": kwargs["generation_mode"],
                "mtp_depth": kwargs["depth"],
                "completion_tokens": len(pieces),
            },
            "prompt_tokens": 3,
            "completion_tokens": len(pieces),
            "finish_reason": "stop",
        }

    monkeypatch.setattr(oa, "_run_generation", generate)
    response = TestClient(oa.create_app(state)).post(
        "/v1/chat/completions",
        headers={"x-mtplx-cache-mode": "bypass", **(headers or {})},
        json={
            "messages": [{"role": "user", "content": "go"}],
            "tools": TOOLS,
            "stream": kind == "stream",
            "max_tokens": 4096,
            "enable_thinking": thinking,
            **request,
        },
    )
    assert response.status_code == 200, response.text
    if kind == "nonstream":
        body = response.json()
        message = body["choices"][0]["message"]
        return _Reply(
            [
                (c["function"]["name"], json.loads(c["function"]["arguments"]))
                for c in message.get("tool_calls") or []
            ],
            message.get("content") or "",
            message.get("reasoning_content") or "",
            body["choices"][0]["finish_reason"],
            body["mtplx_stats"],
        )
    calls: dict[int, list] = {}
    order: list[int] = []
    ids: set[str] = set()
    content = reasoning = ""
    finish, stats = None, {}
    for payload in _stream_payloads(response.text):
        choice = payload["choices"][0]
        delta = choice["delta"]
        if delta:
            assert finish is None, "a delta after the finish frame"
        content += delta.get("content") or ""
        reasoning += delta.get("reasoning_content") or ""
        for item in delta.get("tool_calls") or []:
            index = item["index"]
            if index not in calls:
                calls[index] = ["", ""]
                order.append(index)
                ids.add(item["id"])
            function = item.get("function") or {}
            calls[index][0] += function.get("name") or ""
            calls[index][1] += function.get("arguments") or ""
        if choice["finish_reason"]:
            finish, stats = choice["finish_reason"], payload["mtplx_stats"]
    assert order == list(range(len(order)))
    assert len(ids) == len(order)
    return _Reply(
        [(calls[i][0], json.loads(calls[i][1])) for i in order],
        content,
        reasoning,
        finish,
        stats,
    )


def _assert_no_markup(text):
    for marker in ("<tool_call", "</tool_call", "<function", "</function", "parameter"):
        assert marker not in text


def _assert_nothing_dropped(reply):
    assert "tool_calls_dropped" not in reply.stats
    assert "tool_calls_dropped_reason" not in reply.stats
    assert "not run" not in reply.content
    assert reply.stats["tool_parse_status"] in {"success", "parsed"}


@pytest.fixture(params=LANES, ids=LANE_IDS)
def lane(request):
    return request.param


# ---------- a, b: the call opens on the line of the sentence before it


@pytest.mark.parametrize("body_newline", ["\n", ""], ids=["newline", "no-newline"])
def test_call_opened_after_text_on_the_same_line(monkeypatch, lane, body_newline):
    first = _call("Read", body_newline, file_path="/a.py")
    second = _call("Read", body_newline, file_path="/b.py")
    reply = _run(
        monkeypatch,
        f"I need both files. Let me read them.{first}\n{second}",
        lane,
        thinking=True,
    )
    assert reply.calls == [A, B]
    assert reply.finish == "tool_calls"
    _assert_no_markup(reply.content)
    _assert_no_markup(reply.reasoning)
    _assert_nothing_dropped(reply)


# ---------- the accepted cost of a and b


def test_an_unquoted_native_call_of_a_declared_tool_is_a_call(monkeypatch, lane):
    """A decision, not an accident: thinking that shows the exact native shape
    with a declared name, outside backticks and fences, cannot be told from a
    call the model opened after its sentence. It is sent as a call."""
    reply = _run(monkeypatch, f"The log shows {READ_A}", lane, thinking=True)
    assert reply.calls == [A]
    _assert_no_markup(reply.content)


# ---------- c: text about the markup stays text


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize(
    "thinking",
    [
        "The parser wants a <tool_call> tag in front of each call.",
        "The tag `<tool_call>` opens a call, `<function=Read>` names it.",
        "The shape is:\n```\nx <tool_call>\n<function=Read>\n```\nand no more.",
        "The log shows <tool_call>\n<function=Nothing>\nand then it stops.",
        'An old model wrote <tool_call>{"name": "Read"}</tool_call> here.',
        "A bare <function=Read> in a sentence is not a call.",
    ],
    ids=["prose", "backticks", "fence", "undeclared", "json", "bare-function"],
)
def test_markup_in_the_middle_of_a_line_stays_text(monkeypatch, step, thinking):
    reply = _run(
        monkeypatch,
        f"{thinking}</think>\n\nAll good.",
        ("stream", step),
        thinking=True,
    )
    assert reply.calls == []
    assert reply.reasoning == thinking
    assert reply.content == "All good."
    assert reply.finish == "stop"


def test_midline_call_needs_known_tool_names():
    splitter = oa._ThinkingContentStreamSplitter(
        thinking_enabled=True, recover_unclosed_reasoning_as_content=False
    )
    chunks = splitter.feed("Read it.<tool_call>\n") + splitter.finish()
    assert {field for field, _text in chunks} == {"reasoning_content"}


# ---------- d, e: a readable call that does not agree with the schema


def test_schema_mismatch_after_a_good_call_is_sent(monkeypatch, lane):
    reply = _run(monkeypatch, f"{READ_A}\n{BAD_ENUM}", lane)
    assert reply.calls == [A, FINISHED]
    _assert_nothing_dropped(reply)


def test_schema_mismatch_between_good_calls_keeps_the_order(monkeypatch, lane):
    reply = _run(monkeypatch, f"{READ_A}\n{BAD_ENUM}\n{READ_B}", lane)
    assert reply.calls == [A, FINISHED, B]
    _assert_nothing_dropped(reply)


def test_schema_mismatch_before_a_good_call_is_sent(monkeypatch, lane):
    reply = _run(monkeypatch, f"{BAD_ENUM}\n{READ_A}", lane)
    assert reply.calls == [FINISHED, A]
    _assert_nothing_dropped(reply)


# ---------- f: a block nobody can read


@pytest.mark.parametrize(
    "block, reason",
    [
        (UNREADABLE, "unreadable_arguments"),
        ("<tool_call>\n???\n</tool_call>", "unrecognized_payload"),
    ],
    ids=["unwrapped-text", "no-function"],
)
def test_nothing_is_sent_from_an_unreadable_block_on(monkeypatch, caplog, lane, block, reason):
    with caplog.at_level(logging.WARNING, logger="mtplx.server.openai"):
        reply = _run(monkeypatch, f"{READ_A}\n{block}\n{READ_B}", lane)
    assert reply.calls == [A]
    assert reply.finish == "tool_calls"
    assert reply.stats["tool_calls_dropped"] == 2
    assert reply.stats["tool_calls_dropped_reason"] == reason
    assert reply.stats["tool_parse_status"] == "partial"
    assert reply.stats["tool_calls_emitted"] == 1
    assert reply.content == NOTICE
    lines = [r.getMessage() for r in caplog.records if "dropped" in r.getMessage()]
    assert len(lines) == 1
    assert "count=2" in lines[0] and reason in lines[0]
    assert "secret" not in lines[0]


def test_every_call_behind_an_unreadable_block_is_counted(monkeypatch, lane):
    reply = _run(monkeypatch, "\n".join([READ_A, UNREADABLE, UNREADABLE, READ_B]), lane)
    assert reply.calls == [A]
    assert reply.stats["tool_calls_dropped"] == 3
    assert reply.content == _notice(3, "a call could not be read")


def test_notice_follows_the_text_of_the_reply(monkeypatch, lane):
    reply = _run(monkeypatch, f"Two files.\n\n{READ_A}\n{UNREADABLE}\n{READ_B}", lane)
    assert reply.calls == [A]
    assert reply.content == f"Two files.\n\n{NOTICE}"


def test_client_without_tool_turn_content_gets_only_the_stats(monkeypatch):
    monkeypatch.setattr(oa, "_is_hermes_client", lambda **_kwargs: True)
    reply = _run(
        monkeypatch, f"Two files.\n{READ_A}\n{UNREADABLE}\n{READ_B}", ("stream", 4)
    )
    assert reply.calls == [A]
    assert reply.content == ""
    assert reply.stats["tool_calls_dropped"] == 2
    assert reply.stats["tool_parse_status"] == "partial"


# ---------- g, h, i


def test_union_typed_id_stays_the_string_the_model_wrote(monkeypatch, lane):
    first = _call("Task", action="done", id="1a")
    second = _call("Task", action="start", id="2")
    reply = _run(monkeypatch, f"{first}\n{second}", lane)
    assert [args["id"] for _name, args in reply.calls][0] == "1a"
    assert [args["action"] for _name, args in reply.calls] == ["done", "start"]
    _assert_nothing_dropped(reply)


@pytest.mark.parametrize("second", [READ_B, UNREADABLE], ids=["good", "unreadable"])
def test_parallel_disabled_does_not_count_the_other_calls(monkeypatch, lane, second):
    reply = _run(
        monkeypatch, f"{READ_A}\n{second}", lane, parallel_tool_calls=False
    )
    assert reply.calls == [A]
    _assert_nothing_dropped(reply)


def test_three_good_calls(monkeypatch, lane):
    reply = _run(monkeypatch, f"{READ_A}\n{READ_B}\n{READ_C}", lane)
    assert reply.calls == [A, B, C]
    assert reply.finish == "tool_calls"
    assert reply.stats["tool_calls_emitted"] == 3
    assert reply.content == ""
    _assert_nothing_dropped(reply)


# ---------- other shapes behind a good call


def test_json_block_with_a_schema_mismatch_after_a_good_call(monkeypatch, lane):
    block = json.dumps(
        {"name": "Task", "arguments": {"action": "finished", "id": "7x"}}
    )
    reply = _run(
        monkeypatch, f"{READ_A}\n<tool_call>\n{block}\n</tool_call>\n{READ_B}", lane
    )
    assert reply.calls == [A, FINISHED, B]
    _assert_nothing_dropped(reply)


def test_last_call_cut_in_a_value_is_counted(monkeypatch, lane):
    cut = "<tool_call>\n<function=Read>\n<parameter=file_path>\n/b"
    reply = _run(monkeypatch, f"{READ_A}\n{cut}", lane)
    assert reply.calls == [A]
    assert reply.stats["tool_calls_dropped"] == 1
    assert reply.stats["tool_calls_dropped_reason"] == "unclosed"
    assert reply.stats["tool_parse_status"] == "partial"
    assert reply.content == _notice(1, "a call was not closed")


def test_a_turn_with_only_an_unreadable_call_says_so(monkeypatch, lane):
    reply = _run(monkeypatch, UNREADABLE, lane)
    assert reply.calls == []
    assert reply.stats["tool_parse_status"] == "malformed_as_content"
    assert reply.stats["tool_calls_dropped"] == 1
    assert reply.content == _notice(1, "a call could not be read")


@pytest.mark.parametrize("step", STEPS)
def test_messages_client_sees_the_notice_and_the_good_call(monkeypatch, step):
    text = f"{READ_A}\n{UNREADABLE}\n{READ_B}"
    size = step or len(text)

    async def upstream():
        translator = oa._ToolAwareContentStreamTranslator(
            tools=TOOLS, argument_chunk_chars=64
        )
        deltas = []
        for start in range(0, len(text), size):
            deltas += translator.feed("content", text[start : start + size])
        deltas += translator.finish()
        assert translator.dropped_calls == 2
        deltas.append({"content": oa._dropped_tool_calls_notice(2)})
        for delta in deltas:
            chunk = {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
            yield f"data: {json.dumps(chunk)}\n\n"
        end = {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}
        yield f"data: {json.dumps(end)}\n\n"
        yield "data: [DONE]\n\n"

    async def collect():
        return [
            json.loads(line.removeprefix("data: "))
            async for frame in oa._anthropic_stream_from_openai_sse(
                upstream(), model="m"
            )
            for line in frame.splitlines()
            if line.startswith("data: ")
        ]

    events = asyncio.run(collect())
    blocks = {
        event["index"]: dict(event["content_block"], out="")
        for event in events
        if event["type"] == "content_block_start"
    }
    for event in events:
        if event["type"] == "content_block_delta":
            delta = event["delta"]
            blocks[event["index"]]["out"] += delta.get("text") or delta.get(
                "partial_json", ""
            )
    stopped = [e["index"] for e in events if e["type"] == "content_block_stop"]
    assert sorted(stopped) == sorted(blocks)
    uses = [json.loads(b["out"]) for b in blocks.values() if b["type"] == "tool_use"]
    assert uses == [A[1]]
    assert [b["out"] for b in blocks.values() if b["type"] == "text"] == [NOTICE]
