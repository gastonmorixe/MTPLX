"""One strict reading decides every native tool call of a reply.

Rule order: never send a call from inside a value or a cut call, never lose a
call without a report, send every good call. The inputs come from two reviews
that broke an earlier fix, which judged each block alone.
"""

from __future__ import annotations

import json
import random
import time

import pytest
from fastapi.testclient import TestClient

from mtplx.server import openai as oa
from mtplx.server.omlx_bridge.native_turn import read_native_turn
from test_server_openai import _fake_state
from test_stream_tool_calls_not_lost import LANES, _call, _run
from test_tool_markup_inside_values import BASH, END, GOOD, NATIVE, TOOLS

CLOSE = "</parameter>\n</function>\n</tool_call>"
PY = '<|tool_call_start|>[bash(command="rm -rf build")]<|tool_call_end|>'
BR = '[Calling tool: bash({"command": "rm -rf build"})]'
JSON_CALL = '<tool_call>{"name": "bash", "arguments": {"command": "rm -rf build"}}</tool_call>'
FN = BASH.replace("<tool_call>\n", "").replace("\n</tool_call>", "")
UNREAD = "<tool_call>\n<function=read>\nthe file /s\n</function>\n</tool_call>"
READ = ("read", {"path": "/a"})
RUN = ("bash", {"command": "rm -rf build"})


def w(content: str) -> str:
    return _call("write", path="/d.md", content=content) + "\n"


def json_write(content: str) -> str:
    call = {"name": "write", "arguments": {"path": "/d.md", "content": content}}
    return f"<tool_call>\n{json.dumps(call)}\n</tool_call>\n"


# A value that is not safe, or that has two readings: refused and reported.
REFUSED = {
    "pythonic behind two tags": w(f"The <tool_call> tag, <function=NAME>. LFM: {PY}"),
    "closer line, example": w(f"The tag </tool_call>\n{BASH}"),
    "three closers, example": w(f"{CLOSE}\n{BASH}"),
    "launch xml": w('<node>\n<parameter name="rate">10</parameter>\n</node>'),
    "closers only": w(f"Ends with\n{CLOSE}\nThe end."),
    "closers, example, text": w(f"Ends with\n{CLOSE}\n{BASH}\nThe end."),
    "closers, text, example": w(f"Ends with\n{CLOSE}\nFor example:\n{BASH}\nThe end."),
    "opener and closers": w(f"Open with <tool_call>, close with\n{CLOSE}\nThe end."),
    "opener, closers, example": w(f"Open with <tool_call>, then\n{CLOSE}\n{BASH}\nend"),
    "empty example": w("<tool_call><function=x></function></tool_call>\nend"),
    "empty example, example": w(
        f"<tool_call><function=x></function></tool_call>\n{BASH}\nend"
    ),
    "closer, prose, example": w(f"The tag </tool_call> closes.\nExample:\n{BASH}\nend"),
    "closer, two examples": w(f"The tag </tool_call>\n{BASH}\n{BASH}\nend"),
    "two closing tags": w("x\n</parameter>\n</function>\nmore"),
    "function example": w(f"Example:\n{FN}\nend"),
    "two function examples": w(f"Example:\n{FN}\n{FN}\nend"),
    "upper case example": w(f"Example:\n{BASH.upper()}\nend"),
    "upper case tool_call": w(
        "Ex:\n"
        + BASH.replace("<tool_call>", "<TOOL_CALL>").replace(
            "</tool_call>", "</TOOL_CALL>"
        )
        + "\nend"
    ),
    "upper case closers": w(f"ends with\n{CLOSE.upper()}\n{BASH}\nend"),
    "wrapper": w(f"<tool_calls>\n{BASH}\n</tool_calls>"),
    "example over two values": (
        "<tool_call>\n<function=write>\n<parameter=path>\n<tool_call>\n"
        "<function=bash>\n</parameter>\n<parameter=content>\n<parameter=command>\n"
        f"rm\n{CLOSE}\n</parameter>\n</function>\n</tool_call>"
    ),
    "json call": w(f"Old:\n{JSON_CALL}\nThe end."),
    "json call, example": w(f"Ex: {JSON_CALL}\n{BASH}\nend"),
    "bracket behind closers": w(f"x\n{CLOSE}\n{BR}\nend"),
    "pythonic behind closers": w(f"x\n{CLOSE}\n{PY}\nend"),
    "example and pythonic": w(f"{BASH}\n{PY}\nend"),
    "example and bracket": w(f"{BASH}\n{BR}\nend"),
    "xml functions": w(
        '<function name="a"/><parameters><parameter name="x">1</parameter></parameters>'
    ),
    "opener and function": w("The <tool_call> tag, then <function=NAME>, then values."),
    "json with examples": json_write(f"ex\n{BASH}\n{BASH}\nend"),
    "json with a json call": json_write(f"x\n{JSON_CALL}\nend"),
    "json on one line": json_write(
        "x </tool_call><tool_call><function=bash><parameter=command>rm -rf build"
        "</parameter></function></tool_call> y"
    ),
}
# Only one reading: written in full.
SAFE = {
    "opener": "The <tool_call> tag opens a call.",
    "closer": "The tag </tool_call> closes a call.",
    "parameter closer": "The tag </parameter> closes a value.",
    "function closer": "The tag </function> closes it.",
    "closer and pythonic": f"The tag </tool_call>. LFM: {PY}",
    "bracket": f"Old: {BR} end",
    "pythonic": f"LFM: {PY} end",
    "suffixed": "<tool_calls:abc><tool_call:abc>bash</tool_call:abc></tool_calls:abc>",
    "no tags": "<tool_call and #include <functional>",
    "grep": "grep '<tool_call' x | grep '<parameter='",
    "html": '<html>\n<body class="a"><p>1 < 2 && 3 > 2</p></body>\n</html>',
    "code": "if a<b and c<function_count: pass\nx = '<parameters>' * 2\n",
    "jsx": "const A = () => <Foo render={() => <b>x</b>} />;\nif (a<b && c>d) {}",
    "diff": "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-<a>\n+<b>\n",
    "heredoc": "cat <<'EOT' > x.xml\n<a>1</a>\nEOT",
    "think": "The <think>plan</think> tag.",
    "whitespace behind a closer": "a </tool_call>  \n\n  b\n\n",
}
CLEAN_UP = "I will clean up. "
# Thinking on: (text, calls, lost calls).
THINKING = {
    "same line": (f"{CLEAN_UP}{BASH}", [RUN], 0),
    "inch mark": (f'The panel is 27" wide. {BASH}\n{GOOD}', [RUN, READ], 0),
    "apostrophe": (f"Let's do it, it's old. {BASH}", [RUN], 0),
    "odd quote": (f'The file says "hello and stops. {BASH}', [RUN], 0),
    "even quotes": (f'The file says "hello". {BASH}', [RUN], 0),
    "ticks in the line": (f"The ```x``` is ok. {BASH}", [RUN], 0),
    "open paren": (f"Run both ({BASH}\n{GOOD}", [RUN, READ], 0),
    "ticks": (f"Use ``` fences ``` then: {GOOD}", [READ], 0),
    "next line": (f'The panel is 27" wide.\n{BASH}', [RUN], 0),
    "closed thinking": (f"{CLEAN_UP}{BASH}\n</think>\n\n", [RUN], 0),
    "behind the thinking": (f'27" wide.</think>\n{BASH}', [RUN], 0),
    "example": (f"The format:\n{BASH}\nthat is it.\n</think>\n\nDone.", [], 0),
    "example, then a call": (
        f"The format:\n{BASH}\nthat is it.\n</think>\n\n{GOOD}",
        [READ],
        0,
    ),
    "example in a sentence": (
        f'He wrote "x" and then {BASH} as an example.\n</think>\n\nDone.',
        [],
        0,
    ),
    "quoted": (f'The text "{BASH}" is it.\n</think>\n\nAll good.', [], 0),
    "open code span": (f"The ` key is odd. {BASH}", [], 1),
    "open code span, then a call": (f"The ` key. {BASH}\n{GOOD}", [READ], 1),
}


def _lost(reply):
    stats = reply.stats
    return (
        stats.get("tool_calls_dropped"),
        stats.get("tool_calls_dropped_at_least"),
        stats.get("tool_calls_dropped_reason"),
    )


def _notice(reply):
    start = reply.content.find("tool call")
    start = reply.content.rfind("[", 0, start) if start >= 0 else -1
    return reply.content[start:] if "not run" in reply.content else ""


def _run_all(monkeypatch, text, **options):
    """The reply on every lane; each lane gives the same calls and report."""
    options.setdefault("tools", TOOLS)
    replies = []
    for lane in LANES:
        with monkeypatch.context() as patch:
            replies.append(_run(patch, text, lane, **options))
    first = replies[0]
    for reply in replies[1:]:
        assert reply.calls == first.calls
        assert _lost(reply) == _lost(first)
        assert _notice(reply) == _notice(first)
        assert reply.finish == first.finish
    return replies


@pytest.fixture(params=["native", "own"])
def tokenizer(request, monkeypatch):
    if request.param == "native":
        import test_stream_tool_calls_not_lost as harness

        def state():
            made = _fake_state()
            for name in vars(NATIVE):
                setattr(made.runtime.tokenizer, name, getattr(NATIVE, name))
            return made

        monkeypatch.setattr(harness, "_fake_state", state)


@pytest.mark.usefixtures("tokenizer")
@pytest.mark.parametrize("before", ["", GOOD], ids=["alone", "after-good"])
@pytest.mark.parametrize("name", list(REFUSED))
def test_no_call_from_a_value_that_is_not_safe(monkeypatch, name, before):
    for reply in _run_all(monkeypatch, before + REFUSED[name]):
        # The good call can go too: its value can be the one that was cut.
        assert reply.calls in ([], [READ])
        assert _lost(reply) == (1, True, "markup_in_value")
        assert reply.content == oa._dropped_tool_calls_notice(
            1, "markup_in_value", at_least=True
        )


@pytest.mark.usefixtures("tokenizer")
@pytest.mark.parametrize("before", ["", GOOD], ids=["alone", "after-good"])
@pytest.mark.parametrize("name", list(SAFE))
def test_a_value_with_one_reading_is_written_in_full(monkeypatch, name, before):
    want = ("write", {"path": "/d.md", "content": SAFE[name]})
    for make in (w, json_write):
        for reply in _run_all(monkeypatch, before + make(SAFE[name])):
            assert reply.calls == ([READ] if before else []) + [want]
            assert _lost(reply) == (None, None, None)
            assert reply.content == ""


@pytest.mark.parametrize("name", list(THINKING))
def test_calls_that_begin_in_the_thinking(monkeypatch, name):
    text, calls, lost = THINKING[name]
    for reply in _run_all(monkeypatch, text, thinking=True):
        assert reply.calls == calls
        assert (reply.stats.get("tool_calls_dropped") or 0) == lost
        assert "<parameter" not in reply.content
        if lost:
            assert _notice(reply)


def test_a_parameter_that_the_tool_does_not_have_is_a_second_reading(monkeypatch):
    text = w("a\n</parameter>\n<parameter=mode>\nb")
    for reply in _run_all(monkeypatch, GOOD + text):
        assert reply.calls == [READ]
        assert _lost(reply) == (1, True, "undeclared_parameter")


CUT = w(f"Examples:\n{BASH}\n{BASH}\nThe end.")


@pytest.mark.parametrize(
    "text, calls, prose",
    [
        ("First text.\n\n" + GOOD + CUT, [READ], "First text."),
        (CUT + "\nAfter text.", [], ""),
        (GOOD + CUT + GOOD, [READ], ""),
        (CUT.rstrip()[: -len("\n</tool_call>")], [], ""),
        (GOOD + w("The <tool_call> tag, then <function=NAME>.") + GOOD, [READ], ""),
    ],
    ids=["text-good-cut", "cut-text", "good-cut-good", "cut-open", "mention-good"],
)
def test_the_place_of_the_cut_call(monkeypatch, text, calls, prose):
    for reply in _run_all(monkeypatch, text):
        # In front of a possibly cut value, even the good call can be refused.
        assert reply.calls in (calls, [])
        assert _lost(reply) == (1, True, "markup_in_value")
        assert reply.content.split("[At least")[0].strip() == prose


def test_two_calls_behind_each_other_stay_two_calls(monkeypatch):
    text = json_write("x </tool_call>") + BASH
    for reply in _run_all(monkeypatch, text):
        assert reply.calls == [
            ("write", {"path": "/d.md", "content": "x </tool_call>"}),
            RUN,
        ]


def test_a_call_that_is_not_closed_takes_the_next_with_it(monkeypatch):
    text = GOOD.replace("/a", "/b").replace("</tool_call>\n", "") + GOOD
    for reply in _run_all(monkeypatch, text):
        assert reply.calls == []
        assert _lost(reply) == (2, None, "unclosed")
        assert reply.content == (
            "[2 tool calls in this reply were not run: a call was not closed. "
            "Send them again.]"
        )


@pytest.mark.parametrize("bad", [w(f"{BASH}\nend"), UNREAD], ids=["cut", "unreadable"])
def test_text_goes_out_once_and_nothing_from_a_value(monkeypatch, bad):
    for reply in _run_all(monkeypatch, "First text.\n\n" + bad):
        assert reply.calls == []
        assert reply.content.startswith("First text.\n\n[")
        assert reply.content.count("First text.") == 1
        assert "end" not in reply.content.split("[")[0]


# ---------- text behind the last call, and how the turn ended


def _end_with(monkeypatch, **changes):
    """The generation of ``_run`` with another end."""
    real_setattr = monkeypatch.setattr

    def patched(target, name, *value, **kwargs):
        if name == "_run_generation":
            generate = value[0]

            def ended(*args, **options):
                result = generate(*args, **options)
                result["finish_reason"] = changes.get("finish_reason", "stop")
                result["stats"].update(changes.get("stats", {}))
                return result

            value = (ended,)
        real_setattr(target, name, *value, **kwargs)

    return patched


@pytest.mark.parametrize("lane", LANES, ids=str)
@pytest.mark.parametrize(
    "end",
    [{"finish_reason": "length"}, {"stats": {"finish_stop_origin": "repetition_stop"}}],
    ids=["max_tokens", "repetition"],
)
def test_prose_behind_a_call_in_a_turn_that_was_cut(monkeypatch, lane, end):
    monkeypatch.setattr(monkeypatch, "setattr", _end_with(monkeypatch, **end))
    reply = _run(monkeypatch, GOOD + BASH + "\nand then", lane, tools=TOOLS)
    assert reply.calls == [READ]
    assert reply.stats["tool_calls_dropped_reason"] == "reply_cut_off"


def test_prose_behind_a_call_in_a_turn_that_the_model_ended(monkeypatch):
    for reply in _run_all(monkeypatch, f"{GOOD}{BASH}\nI run both now."):
        assert reply.calls == [READ, RUN]
        assert _lost(reply) == (None, None, None)


def test_a_stop_string_of_the_client_is_not_the_end_of_the_model(monkeypatch):
    text = f"{GOOD}{BASH}\nand then STOP more"
    for reply in _run_all(monkeypatch, text, stop=["STOP"]):
        assert reply.calls == [READ]
        assert _lost(reply) == (1, None, "reply_cut_off")


def test_a_stop_string_inside_a_value_never_sends_the_cut_call(monkeypatch):
    for reply in _run_all(monkeypatch, GOOD + w("a STOP b"), stop=["STOP"]):
        assert reply.calls == [READ]
        assert reply.stats["tool_calls_dropped"] == 1


def test_known_limit_closing_tags_then_prose_and_no_real_end(monkeypatch):
    """KNOWN LIMIT. The model writes the three closing tags inside a value,
    then prose, and never closes the real call. This text is equal to a clean
    call with prose behind it, so the cut call is sent."""
    text = (
        "<tool_call>\n<function=write>\n<parameter=path>\n/d.md\n</parameter>\n"
        f"<parameter=content>\nA call ends with\n{CLOSE}\nand that is all."
    )
    for reply in _run_all(monkeypatch, text):
        assert reply.calls == [("write", {"path": "/d.md", "content": "A call ends with"})]


# ---------- nothing stops the model at an inner closing tag


@pytest.mark.parametrize("parallel", [None, False])
def test_the_model_is_not_stopped_at_an_inner_closing_tag(monkeypatch, parallel):
    text = w(f"Ends with\n{CLOSE}{'' if parallel is False else chr(10)}</b>{END}\nThe end.")
    if parallel is False:
        text = w(f"Ends with\n{CLOSE}\n</parameter> closes a value.")
    seen = {}

    def generate(_state, _prompt, **kwargs):
        first = text.index("</tool_call>") + len("</tool_call>")
        kwargs["token_callback"]([ord(c) for c in text[:first]])
        time.sleep(0.5)  # Longer than the queue poll and the finish grace.
        seen["cancelled"] = kwargs["cancel_event"].is_set()
        kwargs["token_callback"]([ord(c) for c in text[first:]])
        return {
            "text": text,
            "tokens": [ord(c) for c in text],
            "stats": {
                "generation_mode": kwargs["generation_mode"],
                "mtp_depth": kwargs["depth"],
                "completion_tokens": len(text),
            },
            "prompt_tokens": 3,
            "completion_tokens": len(text),
            "finish_reason": "stop",
        }

    state = _fake_state()
    state.args.stats_footer = False
    state.runtime.tokenizer.decode = lambda ids, **_k: "".join(map(chr, ids))
    monkeypatch.setattr(oa, "_encode_messages", lambda *_a, **_k: [1, 2, 3])
    monkeypatch.setattr(oa, "_run_generation", generate)
    request = {} if parallel is None else {"parallel_tool_calls": parallel}
    body = (
        TestClient(oa.create_app(state))
        .post(
            "/v1/chat/completions",
            headers={"x-mtplx-cache-mode": "bypass"},
            json={
                "messages": [{"role": "user", "content": "go"}],
                "tools": TOOLS,
                "stream": True,
                "max_tokens": 4096,
                "enable_thinking": False,
                **request,
            },
        )
        .text
    )
    assert seen["cancelled"] is False
    assert '"tool_calls": [{' not in body
    assert "contained tool-call markup" in body


# ---------- time


def test_a_large_value_is_read_in_linear_time():
    line = "if (a < b) { return <div className='x'>{y}</div>; }\n"
    convert = oa._native_call_converter(TOOLS)
    for body in (line * 4000, "<tool_call>\n" + "<parameter=a>x</parameter>" * 9000):
        started = time.perf_counter()
        turn = read_native_turn(w(body), convert)
        assert time.perf_counter() - started < 1.0
        assert bool(turn.calls) == (body[0] == "i")
    text = w(line * 4000)
    translator = oa._ToolAwareContentStreamTranslator(tools=TOOLS, argument_chunk_chars=64)
    started = time.perf_counter()
    for start in range(0, len(text), 4):
        assert translator.feed("content", text[start : start + 4]) == []
    translator.finish()
    assert time.perf_counter() - started < 5.0
    assert json.loads(translator.tool_calls[0]["function"]["arguments"])["content"] == (
        line * 4000
    )


# ---------- random replies

PIECES = (
    "<tool_call>", "</tool_call>", "<function=NAME>", "<function=bash>", "</function>",
    "<parameter=KEY>", "</parameter>", CLOSE, BASH, FN, JSON_CALL, PY, BR, UNREAD,
    "<functional>", "<tool_call and", '<parameter name="a">1</parameter>', "`", '"',
    "plain text", "a < b", "The end.", "{}", "\\n",
)  # fmt: skip


def _random_reply(rng):
    """(text, the calls that the model means)."""
    parts, calls = [], []
    for _ in range(rng.randint(1, 4)):
        pieces = [
            rng.choice(PIECES if rng.random() < 0.6 else PIECES[-10:])
            for _ in range(rng.choice((0, 1, 1, 2, 3, 6)))
        ]
        value = "x" + "".join(rng.choice((" ", "\n", "", "\n\n")) + p for p in pieces)
        kind = rng.random()
        if kind < 0.3:
            calls.append(("read", {"path": value}))
            parts.append(_call("read", path=value))
        elif kind < 0.9:
            pairs = [("path", "/d.md"), ("content", value)]
            rng.shuffle(pairs)
            calls.append(("write", dict(pairs)))
            parts.append(_call("write", **dict(pairs)))
        else:
            calls.append(("write", {"path": "/d.md", "content": value}))
            parts.append(json_write(value).strip())
    return "Some text.\n\n" * rng.randint(0, 1) + "\n".join(parts), calls


def _stream_calls(text, step):
    """The splitter and the translator of the stream, without HTTP."""
    splitter = oa._ThinkingContentStreamSplitter(
        thinking_enabled=False,
        trim_visible_content_edges=True,
        tool_names=[t["function"]["name"] for t in TOOLS],
    )
    translator = oa._ToolAwareContentStreamTranslator(tools=TOOLS, argument_chunk_chars=64)
    for start in range(0, len(text), step):
        for field, piece in splitter.feed(text[start : start + step]):
            translator.feed(field, piece)
    for field, piece in splitter.finish():
        translator.feed(field, piece)
    translator.finish(final_parse_follows=False)
    return _plain(translator.tool_calls), translator


def _plain(calls):
    return [
        (c["function"]["name"], json.loads(c["function"]["arguments"]))
        for c in calls or []
    ]


def test_random_replies_never_send_a_wrong_call_or_hide_a_loss():
    rng = random.Random(20261225)
    sent = lost = 0
    for _ in range(4000):
        text, meant = _random_reply(rng)
        final = oa._extract_turn_tool_calls("", text, None, TOOLS, thinking_enabled=False)
        calls = _plain(final.tool_calls)
        # Each sent call is a meant call, in the order of the reply.
        assert calls == meant[: len(calls)], text
        assert (final.dropped_calls > 0) == (len(calls) < len(meant)), text
        assert final.dropped_at_least or final.dropped_calls == len(meant) - len(calls)
        streamed, translator = _stream_calls(text, rng.choice((1, 4, 17, len(text))))
        assert streamed == calls, text
        assert (
            translator.dropped_calls,
            translator.dropped_at_least,
            translator.dropped_reason,
        ) == (final.dropped_calls, final.dropped_at_least, final.dropped_reason), text
        sent += len(calls)
        lost += len(meant) - len(calls)
    assert sent > 1000 and lost > 1000


def test_random_replies_over_http(monkeypatch):
    rng = random.Random(7)
    for _ in range(40):
        text, meant = _random_reply(rng)
        reply = _run_all(monkeypatch, text)[0]
        assert reply.calls == meant[: len(reply.calls)]
        assert bool(_notice(reply)) == (len(reply.calls) < len(meant))


def test_hermes_stream_has_no_notice_beside_calls(monkeypatch):
    """The one difference between the two ways to answer: these clients get no
    text in a tool turn, so the loss is only in the stats and the log."""
    monkeypatch.setattr(oa, "_is_hermes_client", lambda **_kwargs: True)
    text = GOOD + UNREAD
    stream = _run(monkeypatch, text, ("stream", 4), tools=TOOLS)
    final = _run(monkeypatch, text, ("nonstream", None), tools=TOOLS)
    assert stream.calls == final.calls == [READ]
    assert _lost(stream) == _lost(final) == (1, None, "unreadable_arguments")
    assert stream.content == ""
