"""One strict reading decides every native tool call of a reply.

Rule order: never send a call from inside a value or a cut call, never lose a
call without a report, send every good call. The inputs come from two reviews
that broke an earlier fix, which judged each block alone.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mtplx.server import openai as oa
from mtplx.server.omlx_bridge.native_turn import read_native_turn
from mtplx.server.omlx_bridge.tool_calling import parse_tool_calls
from test_server_openai import _fake_state
from test_stream_tool_calls_not_lost import LANES, _call, _run, _tool
from test_tool_markup_inside_values import BASH, END, GOOD, NATIVE, TOOLS

CLOSE = "</parameter>\n</function>\n</tool_call>"
PY = '<|tool_call_start|>[bash(command="rm -rf build")]<|tool_call_end|>'
BR = '[Calling tool: bash({"command": "rm -rf build"})]'
JSON_CALL = '<tool_call>{"name": "bash", "arguments": {"command": "rm -rf build"}}</tool_call>'
FN = BASH.replace("<tool_call>\n", "").replace("\n</tool_call>", "")
UNREAD = "<tool_call>\n<function=read>\nthe file /s\n</function>\n</tool_call>"
BEHIND_NOTICE = (
    "[A tool call in this reply was not run, because text stands behind it. If it "
    "was only an example, do nothing. If you want to run it, send it again as the "
    "last thing in your reply.]"
)
BEHIND_NOTICE_2 = (
    "[2 tool calls in this reply were not run, because text stands behind them. If "
    "they were only examples, do nothing. If you want to run them, send them again "
    "as the last thing in your reply.]"
)
CUT_NOTICE = (
    "[This reply was cut off, and a tool call in the thinking was not run. If it "
    "was only an example, do nothing. If you want to run it, send it again in your "
    "answer.]"
)
READ = ("read", {"path": "/a"})
RUN = ("bash", {"command": "rm -rf build"})


def w(content: str) -> str:
    return _call("write", path="/d.md", content=content) + "\n"


def json_write(content: str) -> str:
    call = {"name": "write", "arguments": {"path": "/d.md", "content": content}}
    return f"<tool_call>\n{json.dumps(call)}\n</tool_call>\n"


# A value that is not safe, or that has two readings: refused and reported.
REFUSED = {
    "closer line, example": w(f"The tag </tool_call>\n{BASH}"),
    "three closers, example": w(f"{CLOSE}\n{BASH}"),
    "closers only": w(f"Ends with\n{CLOSE}\nThe end."),
    "closers, example, text": w(f"Ends with\n{CLOSE}\n{BASH}\nThe end."),
    "closers, text, example": w(f"Ends with\n{CLOSE}\nFor example:\n{BASH}\nThe end."),
    "opener and closers": w(f"Open with <tool_call>, close with\n{CLOSE}\nThe end."),
    "opener, closers, example": w(f"Open with <tool_call>, then\n{CLOSE}\n{BASH}\nend"),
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
    "json call, example": w(f"Ex: {JSON_CALL}\n{BASH}\nend"),
    "bracket behind closers": w(f"x\n{CLOSE}\n{BR}\nend"),
    "pythonic behind closers": w(f"x\n{CLOSE}\n{PY}\nend"),
    "example and pythonic": w(f"{BASH}\n{PY}\nend"),
    "example and bracket": w(f"{BASH}\n{BR}\nend"),
}
# A JSON object shows its own end: a tag in its strings is only text.
JSON_SAFE = {
    "examples": f"ex\n{BASH}\n{BASH}\nend",
    "json call": f"x\n{JSON_CALL}\nend",
    "one line": (
        "x </tool_call><tool_call><function=bash><parameter=command>rm -rf build"
        "</parameter></function></tool_call> y"
    ),
    "function example": f"x\n{FN}\nend",
    "closers and an open example": f"x\n{CLOSE}\n<tool_call>\n<function=bash>\n<parameter=command>\nls",
}
# Only one reading: written in full.
SAFE = {
    "pythonic behind two tags": f"The <tool_call> tag, <function=NAME>. LFM: {PY}",
    "empty example": "<tool_call><function=x></function></tool_call>\nend",
    "json call": f"Old:\n{JSON_CALL}\nThe end.",
    "opener and function": "The <tool_call> tag, then <function=NAME>, then values.",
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
    "plain html": '<html>\n<body class="a"><p>1 < 2 && 3 > 2</p></body>\n</html>',
    "code": "if a<b and c<function_count: pass\nx = '<parameters>' * 2\n",
    "jsx": "const A = () => <Foo render={() => <b>x</b>} />;\nif (a<b && c>d) {}",
    "diff": "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-<a>\n+<b>\n",
    "heredoc": "cat <<'EOT' > x.xml\n<a>1</a>\nEOT",
    "think": "The <think>plan</think> tag.",
    "whitespace behind a closer": "a </tool_call>  \n\n  b\n\n",
    # Files with names and elements that only look like the native tags.
    "java": (
        "import java.util.List;\nclass A {\n  List<Parameter> in;\n"
        "  List<Parameter> out;\n  Map<Function> f;\n}"
    ),
    "rust": "struct M {\n  funcs: Vec<Function>,\n  params: Vec<Parameter>,\n}",
    "typescript": "const a: Array<Function> = [];\nconst b: Set<Function> = new Set();",
    "c++": (
        "template <typename T>\nstd::vector<function> a;\n"
        "std::vector<parameter> b;\nstd::map<int, std::function<void()>> c;"
    ),
    "one generic at a line start": "class A:\n<Parameter> T x;",
    "php": '/**\n * @var array<Function>\n */\n$x = "<parameter>";',
    "svg": "<svg><g>\n<function>f</function>\n</g></svg>",
    "html": (
        "<html>\n<body>\n<function>\nf(x)\n</function>\n<parameter>\nx\n"
        "</parameter>\n<parameter>y</parameter>\n</body>\n</html>\n"
    ),
    "launch xml": '<node>\n<parameter name="rate">10</parameter>\n</node>',
    "ros launch file": (
        '<launch>\n  <node pkg="a" exec="b">\n    <parameter name="rate">10</parameter>\n'
        '    <parameter name="frame">map</parameter>\n'
        '    <parameter name="debug" value="1"/>\n  </node>\n</launch>\n'
    ),
    "xml functions": (
        '<function name="a"/><parameters><parameter name="x">1</parameter></parameters>'
    ),
    "xml that ends with a closer": '<parameter name="x">1</parameter>',
    "a name without a call": 'Set <parameter name="rate"> in the <function name="x"> tag.',
    "sed": "sed -n '/<function=/,/<\\/function>/p' log.txt; grep -c '<function ' a.xml",
    "rg": "rg 'Vec<Function>|Vec<Parameter>' src",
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
CLOSED = "\n</think>\n\n"
# A draft in the thinking, then what the model does: (text, calls, content,
# blocks that stay in the thinking).
DRAFTS = {
    "answer": (f"The format is:\n{BASH}{CLOSED}It has 3 tags.", [], "It has 3 tags.", 1),
    "question": (f"Later I call:\n{BASH}{CLOSED}May I?", [], "May I?", 1),
    "the same call": (f"I will call:\n{BASH}{CLOSED}{BASH}", [RUN], "", 1),
    "an other call": (f"Maybe:\n{BASH}{CLOSED}{GOOD}", [READ], "", 1),
    "no space": (f"Maybe:\n{BASH}</think>{GOOD}", [READ], "", 1),
    "prose, an other call": (
        f"Maybe:\n{BASH}\nNo, read it.{CLOSED}{GOOD}", [READ], "", 1,
    ),
    "answer, an other call": (
        f"Maybe:\n{BASH}{CLOSED}Now I read.\n\n{GOOD}", [READ], "Now I read.", 1,
    ),
    "two drafts": (f"Maybe:\n{BASH}\n{GOOD}{CLOSED}Done.", [], "Done.", 2),
    "draft on the line": (f"Maybe {BASH}{CLOSED}{GOOD}", [READ], "", 1),
    "fence": (f"Form:\n```\n{BASH}\n```{CLOSED}Done.", [], "Done.", 1),
    "unreadable draft": (f"Maybe:\n{UNREAD}{CLOSED}{GOOD}", [READ], "", 1),
    "the turn ends": (f"Plan.\n{BASH}{CLOSED}", [RUN], None, None),
    "two calls, the turn ends": (f"Plan.\n{BASH}\n{GOOD}</think>", [RUN, READ], None, None),
}  # fmt: skip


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
        assert reply.stats.get("tool_calls_left_in_reasoning") == first.stats.get(
            "tool_calls_left_in_reasoning"
        )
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


@pytest.mark.parametrize("name", list(JSON_SAFE))
def test_a_json_call_with_tags_in_a_string_is_whole(monkeypatch, name):
    value = JSON_SAFE[name]
    for start, on in (("", False), ("Plan.\n", True), ("Plan.\n</think>\n\n", True)):
        for reply in _run_all(monkeypatch, start + GOOD + json_write(value), thinking=on):
            assert reply.calls == [READ, ("write", {"path": "/d.md", "content": value})]
            assert _lost(reply) == (None, None, None)
    # An object that does not end is cut.
    cut = json_write(value)[: -len('"}}\n</tool_call>')]
    for reply in _run_all(monkeypatch, GOOD + cut):
        assert all(call == READ for call in reply.calls)
        assert _reported(reply)


@pytest.mark.parametrize("name", list(THINKING))
def test_calls_that_begin_in_the_thinking(monkeypatch, name):
    text, calls, lost = THINKING[name]
    for reply in _run_all(monkeypatch, text, thinking=True):
        assert reply.calls == calls
        assert (reply.stats.get("tool_calls_dropped") or 0) == lost
        assert "<parameter" not in reply.content
        if lost:
            assert _notice(reply)


@pytest.mark.usefixtures("tokenizer")
@pytest.mark.parametrize("name", list(DRAFTS))
def test_a_draft_in_the_thinking_is_not_sent(monkeypatch, caplog, name):
    text, calls, content, left = DRAFTS[name]
    with caplog.at_level("INFO", logger="mtplx.server.openai"):
        replies = _run_all(monkeypatch, text, thinking=True)
    for reply in replies:
        assert reply.calls == calls
        assert _lost(reply) == (None, None, None)
        assert reply.stats.get("tool_calls_left_in_reasoning") == left
        if left is not None:
            assert reply.content == content
    if left is not None:
        assert ("the file /s" if name == "unreadable draft" else "rm -rf") in (
            replies[0].reasoning
        )
    lines = [m for m in caplog.messages if "left in the thinking" in m]
    assert len(lines) == (len(replies) if left else 0)
    assert all(f"count={left}" in line and "rm -rf" not in line for line in lines)


def test_an_xml_closer_at_the_end_is_not_the_end_of_the_call(monkeypatch):
    """The reply ends inside a file, directly behind an inner closing tag."""
    text = w('<node>\n<parameter name="rate">10</parameter>\n</node>')
    cut = text[: text.index("\n</node>")]
    for tail in ("", "\n</function>"):
        for reply in _run_all(monkeypatch, cut + tail):
            assert reply.calls == []
            assert _lost(reply) == (1, True, "markup_in_value")


def test_the_name_form_is_markup_in_a_call_that_uses_it(monkeypatch):
    def named(command):
        return (
            '<tool_call>\n<function name="bash">\n<parameter name="command">\n'
            f"{command}\n{CLOSE}\n"
        )

    for reply in _run_all(monkeypatch, named("ls")):
        assert reply.calls == [("bash", {"command": "ls"})]
    for reply in _run_all(monkeypatch, named(f"Ex:\n{named('rm -rf build')}end")):
        assert reply.calls == []
        assert _lost(reply) == (1, True, "markup_in_value")


def test_a_parameter_that_the_tool_does_not_have_is_a_second_reading(monkeypatch):
    text = w("a\n</parameter>\n<parameter=mode>\nb")
    for reply in _run_all(monkeypatch, GOOD + text):
        assert reply.calls == [READ]
        assert _lost(reply) == (1, True, "undeclared_parameter")


def _strict_tool(**schema):
    return {
        "type": "function",
        "function": {"name": "odd", "parameters": {"type": "object", **schema}},
    }


STR = {"type": "string"}


@pytest.mark.parametrize(
    "schema, sent",
    [
        ({"properties": {"kind": STR}}, False),
        ({"properties": {"kind": STR}, "additionalProperties": False}, False),
        ({"properties": {"kind": STR}, "additionalProperties": True}, True),
        ({"properties": {"kind": STR}, "additionalProperties": {}}, True),
        ({"properties": {"kind": STR}, "patternProperties": {"^a": STR}}, True),
        ({"properties": {"kind": STR}, "anyOf": [{"properties": {"a": STR}}]}, True),
        ({"properties": {"kind": STR}, "oneOf": [{"properties": {"a": STR}}]}, True),
        ({"properties": {"kind": STR}, "allOf": [{"$ref": "#/$defs/X"}]}, True),
        ({"$ref": "#/$defs/X"}, True),
        ({"properties": {}}, True),
        ({}, True),
    ],
)
def test_only_a_plain_schema_refuses_an_undeclared_parameter(monkeypatch, schema, sent):
    tools = [*TOOLS, _strict_tool(**schema)]
    for reply in _run_all(monkeypatch, _call("odd", kind="k", a="x"), tools=tools):
        assert reply.calls == ([("odd", {"kind": "k", "a": "x"})] if sent else [])
        if not sent:
            assert _lost(reply) == (1, True, "undeclared_parameter")
            assert "with only these parameters: kind.]" in reply.content


SHELL = _tool("shell", {"command": STR, "timeout": {"type": "integer"}}, ["command"])


@pytest.mark.parametrize("command", ["ls<parameter=timeout>5", "<parameter=timeout>\n5"])
def test_a_missing_parameter_closer_is_not_a_value(monkeypatch, command):
    text = GOOD + _call("shell", command=command)
    for reply in _run_all(monkeypatch, text, tools=[*TOOLS, SHELL]):
        assert reply.calls == [READ]
        assert _lost(reply) == (1, True, "parameter_not_closed")
    # The XML form is plain text in a call of the usual form.
    xml = 'echo \'<parameter name="timeout">5</parameter>\''
    for reply in _run_all(monkeypatch, _call("shell", command=xml), tools=[SHELL]):
        assert reply.calls == [("shell", {"command": xml})]


@pytest.mark.parametrize(
    "prose",
    [
        "The `<tool_call>` and `</tool_call>` tags are fine.",
        "The `<tool_call>` tag is fine.",
        "The ``<tool_call>`` and `` `</tool_call>` `` tags.",
    ],
)
def test_prose_that_names_the_tags_does_not_refuse_the_call(monkeypatch, prose):
    for reply in _run_all(monkeypatch, f"{prose}\n\n{GOOD}"):
        assert reply.calls == [READ]
        assert _lost(reply) == (None, None, None)


def test_xml_with_the_closers_of_a_call_is_refused(monkeypatch):
    """An XML element that ends as the call ends has a second reading."""
    xml = "<function>\n<parameter>x</parameter>\n</function>"
    for value in (xml, f"{xml}\n<b/>"):
        for reply in _run_all(monkeypatch, GOOD + w(value)):
            assert reply.calls == [READ]
            assert reply.stats["tool_calls_dropped"] == 1
            assert _notice(reply)


def test_generics_in_the_other_tools_go_out(monkeypatch):
    edit = _tool("edit", {"path": STR, "old": STR, "new": STR}, ["path", "old", "new"])
    old = "a: Vec<Function>,\nb: Vec<Function>"
    text = _call("bash", command=SAFE["rg"]) + "\n" + _call("edit", path="/a", old=old, new="x")
    for reply in _run_all(monkeypatch, text, tools=[*TOOLS, edit]):
        assert reply.calls == [
            ("bash", {"command": SAFE["rg"]}),
            ("edit", {"path": "/a", "old": old, "new": "x"}),
        ]


CUT = w(f"Examples:\n{BASH}\n{BASH}\nThe end.")


@pytest.mark.parametrize(
    "text, calls, prose",
    [
        ("First text.\n\n" + GOOD + CUT, [READ], "First text."),
        (CUT + "\nAfter text.", [], ""),
        (GOOD + CUT + GOOD, [READ], ""),
        (CUT.rstrip()[: -len("\n</tool_call>")], [], ""),
        (GOOD + w(f"The <tool_call> tag, then\n{BASH[:-len(CLOSE)]}") + GOOD, [READ], ""),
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
    # The closing tags of the call can be a part of its value.
    for tail in ("", "\nand then"):
        reply = _run(monkeypatch, GOOD + BASH + tail, lane, tools=TOOLS)
        assert reply.calls == []
        if tail:
            # Prose shows that the calls can be examples, also in a cut reply:
            # "Send them again" would then make the model run an example.
            assert _lost(reply) == (2, None, "text_behind_call")
            assert reply.content == f"and then\n\n{BEHIND_NOTICE_2}"
            continue
        assert _lost(reply) == (2, None, "reply_cut_off")
        assert reply.content == (
            "[2 tool calls in this reply were not run: the reply was cut before it "
            "ended. Send them again.]"
        )


def test_prose_behind_a_call_in_a_turn_that_the_model_ended(monkeypatch):
    # The real model wrote an example call and then prose about it: seeds 102 and
    # 104 of shape 5. No such call is sent, and the prose stays.
    for reply in _run_all(monkeypatch, f"{GOOD}{BASH}\nI run both now."):
        assert reply.calls == []
        assert _lost(reply) == (2, None, "text_behind_call")
        assert reply.content == f"I run both now.\n\n{BEHIND_NOTICE_2}"


def test_a_stop_string_of_the_client_is_not_the_end_of_the_model(monkeypatch):
    text = f"{GOOD}{BASH}\nand then STOP more"
    for reply in _run_all(monkeypatch, text, stop=["STOP"]):
        assert reply.calls == []
        # Prose behind the calls gives the neutral notice, also in a cut reply.
        assert _lost(reply) == (2, None, "text_behind_call")
    for reply in _run_all(monkeypatch, f"{GOOD}{BASH}\nSTOP more", stop=["STOP"]):
        assert reply.calls == []
        assert _lost(reply) == (2, None, "reply_cut_off")


def test_a_stop_string_inside_a_value_never_sends_the_cut_call(monkeypatch):
    for reply in _run_all(monkeypatch, GOOD + w("a STOP b"), stop=["STOP"]):
        assert reply.calls == []
        assert _lost(reply) == (2, None, "reply_cut_off")


@pytest.mark.parametrize(
    "behind, calls, left",
    [("", [RUN], None), (" \n\n  ", [RUN], None), ("\nI will ask first.", [], 1)],
    ids=["end", "whitespace", "answer"],
)
def test_only_an_answer_makes_the_last_block_of_the_thinking_a_draft(
    monkeypatch, behind, calls, left
):
    text = f"Now I run it.\n{BASH}\n</think>{behind}"
    for reply in _run_all(monkeypatch, text, thinking=True):
        assert reply.calls == calls
        assert reply.stats.get("tool_calls_left_in_reasoning") == left
        assert _lost(reply) == (None, None, None)


@pytest.mark.parametrize("lane", LANES, ids=str)
def test_the_end_of_a_grammar_is_a_complete_reply(monkeypatch, lane):
    end = {"stats": {"finish_stop_origin": "grammar_terminal"}}
    monkeypatch.setattr(monkeypatch, "setattr", _end_with(monkeypatch, **end))
    reply = _run(monkeypatch, GOOD + BASH, lane, tools=TOOLS)
    assert reply.calls == [READ, RUN]
    assert _lost(reply) == (None, None, None)


def test_a_cut_reply_sends_only_the_calls_before_the_first_value():
    ping = "<tool_call>\n<function=ping>\n</function>\n</tool_call>\n"
    result = parse_tool_calls(
        f"{ping}{GOOD}{ping}", None, [*TOOLS, _tool("ping", {})], model_ended=False
    )
    assert [c["function"]["name"] for c in result.tool_calls] == ["ping"]
    assert (result.dropped_calls, result.dropped_reason) == (2, "reply_cut_off")


NO_ARGUMENTS = "<tool_call>\n<function=read>\n</function>\n</tool_call>\n"
WRITE_CUT = w("Ex:\n@")[: w("Ex:\n@").index("@")]


@pytest.mark.parametrize(
    "text, calls, lost",
    [
        (f"{WRITE_CUT}{CLOSE}\n{BASH}", [], 2),
        (f"{WRITE_CUT}{CLOSE}", [], 1),
        (f"{WRITE_CUT}{CLOSE}\n{BASH}\nmore", [], 2),
        (GOOD + BASH, [], 2),
        (BASH, [], 1),
        (GOOD + BASH[: -len("\n</tool_call>")], [], 2),
        (GOOD + WRITE_CUT, [], 2),
        (NO_ARGUMENTS + BASH, [("read", {})], 1),
        (NO_ARGUMENTS, [("read", {})], 0),
        (json_write("x") + BASH, [], 2),
    ],
)
def test_no_call_with_a_value_from_a_reply_that_was_cut(text, calls, lost):
    result = oa._extract_turn_tool_calls(
        "", text, None, TOOLS, thinking_enabled=False, model_ended=False
    )
    assert _plain(result.tool_calls) == calls
    assert (result.dropped_calls, result.dropped_at_least) == (lost, False)
    # With prose behind the calls they can be examples: the neutral reason.
    reason = "text_behind_call" if text.endswith("more") else "reply_cut_off"
    assert result.dropped_reason == (reason if lost else None)


def test_known_limit_closing_tags_then_an_example_at_the_end(monkeypatch):
    """KNOWN LIMIT. This text is equal to two clean calls."""
    for reply in _run_all(monkeypatch, f"{WRITE_CUT}{CLOSE}\n{BASH}"):
        assert reply.calls == [("write", {"path": "/d.md", "content": "Ex:"}), RUN]


def test_closing_tags_then_prose_and_no_real_end(monkeypatch):
    """The model writes the three closing tags inside a value, then prose, and
    never closes the real call. This text is equal to a clean call with prose
    behind it. It was a known limit that sent the cut write: now no call with
    prose behind it is sent."""
    text = (
        "<tool_call>\n<function=write>\n<parameter=path>\n/d.md\n</parameter>\n"
        f"<parameter=content>\nA call ends with\n{CLOSE}\nand that is all."
    )
    for reply in _run_all(monkeypatch, text):
        assert reply.calls == []
        assert _lost(reply) == (1, None, "text_behind_call")


# ---------- nothing stops the model at an inner closing tag


@pytest.mark.parametrize("line", ["", "One line of prose.\n"], ids=["next", "second"])
@pytest.mark.parametrize("parallel", [None, False])
def test_the_model_is_not_stopped_at_an_inner_closing_tag(monkeypatch, parallel, line):
    text = w(f"Ends with\n{CLOSE}{'' if parallel is False else chr(10)}</b>{END}\nThe end.")
    if parallel is False:
        text = w(f"Ends with\n{CLOSE}\n{line}</parameter> closes a value.")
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


# ---------- /v1/messages while calls are held


@pytest.mark.parametrize(
    "delta, kind, empty",
    [
        ({"content": "Hi"}, "text", {"type": "text_delta", "text": ""}),
        (
            {"reasoning_content": "Hm"},
            "thinking",
            {"type": "thinking_delta", "thinking": ""},
        ),
        (
            {"role": "assistant"},
            "thinking",
            {"type": "thinking_delta", "thinking": ""},
        ),
    ],
    ids=["text", "thinking", "no-block"],
)
@pytest.mark.parametrize("idle_s", [0.0, 60.0])
def test_messages_client_gets_events_while_calls_are_held(
    monkeypatch, delta, kind, empty, idle_s
):
    monkeypatch.setattr(oa, "ANTHROPIC_IDLE_EVENT_S", idle_s)

    async def upstream():
        for extra in ({}, {"mtplx_progress": {}}, {"mtplx_progress": {}}):
            choice = {"index": 0, "delta": {} if extra else delta, "finish_reason": None}
            yield f"data: {json.dumps({'choices': [choice], **extra})}\n\n"
        yield "data: [DONE]\n\n"

    async def collect():
        stream = oa._anthropic_stream_from_openai_sse(upstream(), model="m")
        return [
            json.loads(line.removeprefix("data: "))
            async for frame in stream
            for line in frame.splitlines()
            if line.startswith("data: ")
        ]

    events = asyncio.run(collect())
    assert len([e for e in events if e.get("delta") == empty]) == (2 if idle_s == 0 else 0)
    # Claude Code does not count a ping.
    assert not [e for e in events if e["type"] == "ping"]
    starts = [e["content_block"]["type"] for e in events if e["type"] == "content_block_start"]
    if idle_s and delta.get("role"):
        kind = "text"  # The empty text block at the end is not new.
    assert starts == [kind]
    assert [e["type"] for e in events].count("content_block_stop") == 1


def test_the_idle_thinking_block_is_closed_before_the_call(monkeypatch):
    monkeypatch.setattr(oa, "ANTHROPIC_IDLE_EVENT_S", 0.0)
    call = {"index": 0, "id": "c", "function": {"name": "read", "arguments": "{}"}}

    async def upstream():
        for delta, extra in (({}, {"mtplx_progress": {}}), ({"tool_calls": [call]}, {})):
            choice = {"index": 0, "delta": delta, "finish_reason": None}
            yield f"data: {json.dumps({'choices': [choice], **extra})}\n\n"
        yield "data: [DONE]\n\n"

    async def collect():
        frames = oa._anthropic_stream_from_openai_sse(upstream(), model="m")
        return "".join([frame async for frame in frames])

    events = [
        json.loads(line.removeprefix("data: "))
        for line in asyncio.run(collect()).splitlines()
        if line.startswith("data: ")
    ]
    assert [(e["type"], e.get("index")) for e in events][1:-2] == [
        ("content_block_start", 0),
        ("content_block_delta", 0),
        ("content_block_stop", 0),
        ("content_block_start", 1),
        ("content_block_delta", 1),
        ("content_block_stop", 1),
    ]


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


# ---------- the corrections of the two last reviews

HEAD = "<tool_call>\n<function=bash>\n<parameter=command>\n"
CUT_BASH = HEAD + "rm -rf build"
NAMES = "`<tool_call>`, `<function=NAME>` and `<parameter=KEY>`"
OTHER = '[Calling tool: read({"path": "/o"})]'


def _reported(reply):
    return (reply.stats.get("tool_calls_dropped") or 0) >= 1 and bool(_notice(reply))


THINK_IN_VALUE = {
    "cut example": w(f"<think>\nx\n</think>\n{CUT_BASH}"),
    "python source": w(f'CUT = """<think>\nx\n</think>\n\n{CUT_BASH}"""\n\ndef test(): ...'),
    "good call first": GOOD + w(f"x\n</think>\n{CUT_BASH}"),
    "good call behind": w(f"x\n</think>\n{CUT_BASH}") + GOOD,
    "whole example": w(f"x\n</think>\n{BASH}\nend"),
    "whole and cut example": w(f"</think>\n{BASH}\n{CUT_BASH}"),
    "no parameter closer": w("x </think> y").replace("y\n</parameter>", "y"),
    "text outside": _call("bash", command="ls\n</parameter>\nx </think>\n" + CUT_BASH),
}


@pytest.mark.usefixtures("tokenizer")
@pytest.mark.parametrize("start", ["Plan.\n", "Plan. ", "Plan.\n</think>\n\n", ""])
@pytest.mark.parametrize("name", list(THINK_IN_VALUE))
def test_a_think_tag_in_a_value_does_not_end_the_thinking(monkeypatch, name, start):
    text = start + THINK_IN_VALUE[name]
    for reply in _run_all(monkeypatch, text, thinking=bool(start)):
        assert reply.calls in ([], [READ])
        assert _reported(reply)


@pytest.mark.parametrize("start", ["Plan.\n", "Plan. ", "Plan.\n</think>\n\n", ""])
def test_a_value_that_names_the_tags_and_think_is_whole(monkeypatch, start):
    names = f"The template writes `</think>`.\nThen {NAMES}."
    example = f"</think>\n{BASH}"
    for text, value in ((w(names), names), (json_write(example), example)):
        if start == "Plan. " and value == example:
            # KNOWN LIMIT. A JSON call on the line of the thinking stays there.
            for reply in _run_all(monkeypatch, start + text, thinking=True):
                assert reply.calls == []
                assert _reported(reply)
            continue
        for reply in _run_all(monkeypatch, start + text, thinking=bool(start)):
            assert reply.calls == [("write", {"path": "/d.md", "content": value})]
            assert _lost(reply) == (None, None, None)


@pytest.mark.parametrize("start", ["Plan.\n", "Plan. ", "Plan.\n</think>\n\n", ""])
@pytest.mark.parametrize(
    "value", ["a\n</think>\nb", "the <think>plan</think> tag", "<think>\nx\n</think>\n"]
)
def test_a_clean_value_keeps_its_think_tags(monkeypatch, start, value):
    for reply in _run_all(monkeypatch, start + w(value), thinking=bool(start)):
        assert reply.calls == [("write", {"path": "/d.md", "content": value})]
        assert _lost(reply) == (None, None, None)


@pytest.mark.parametrize(
    "prose",
    [
        "The <tool_call> tag opens a call.",
        "The form <tool_call><function=read> opens a call.",
        "The form is\n<tool_call>\n<function=NAME>\nand so on.",
    ],
)
def test_a_mention_of_the_tags_stays_thinking(monkeypatch, prose):
    for behind, calls in (("It is done.", []), (GOOD, [READ])):
        for reply in _run_all(monkeypatch, f"{prose}\n</think>\n\n{behind}", thinking=True):
            assert reply.calls == calls
            assert _lost(reply) == (None, None, None)
            assert reply.content == ("" if calls else "It is done.")


def test_a_fenced_example_with_a_think_tag_in_its_value(monkeypatch):
    fence = "Look:\n```\n"
    whole = f"{fence}{w('a </think> b')}```\n</think>\n\nDone."
    for reply in _run_all(monkeypatch, whole, thinking=True):
        assert (reply.calls, reply.content) == ([], "Done.")
    for reply in _run_all(
        monkeypatch, fence + w(f"a\n</think>\n{CUT_BASH}"), thinking=True
    ):
        assert reply.calls == []
        assert _reported(reply)


BALANCED = {
    "inline code": f"A call ends with\n{CLOSE}\nand starts with {NAMES}.\nThat is all.",
    "table": f"End:\n{CLOSE}\n\n| <tool_call> | open |\n| <function=N> | name |\n| <parameter=K> | key |",
    "python source": f'END = """{CLOSE}"""\nSTART = "<tool_call><function=NAME><parameter=KEY>"\n',
    "xml names": f"End:\n{CLOSE}\n<tool_call> <function> <parameter> are the names",
}


@pytest.mark.usefixtures("tokenizer")
@pytest.mark.parametrize("start", ["", "Plan.\n</think>\n\n", "Plan.\n"])
@pytest.mark.parametrize("name", list(BALANCED))
def test_openers_in_a_value_do_not_hide_the_real_closers(monkeypatch, name, start):
    for before, after in (("", ""), (GOOD, ""), ("", GOOD)):
        text = start + before + w(BALANCED[name]) + after
        for reply in _run_all(monkeypatch, text, thinking=bool(start)):
            assert all(call == READ for call in reply.calls)
            assert _reported(reply)


# Prose that names an other format: only text.
MENTIONS = [
    "The old form is [Calling tool: x]. I write.",
    "Not `[Calling tool: x]`.",
    'Not `[Calling tool: read({"path": "/o"})]`.',
    "The LFM form begins with <|tool_call_start|>. Go.",
    "The form <minimax:tool_call> is different.",
    "I fix `<tool_call:abc>` and <tool_calls:abc> now.",
]


@pytest.mark.usefixtures("tokenizer")
@pytest.mark.parametrize("start", ["", "Plan.\n</think>\n\n"])
@pytest.mark.parametrize("prose", MENTIONS)
def test_a_mention_of_an_other_format_changes_nothing(monkeypatch, prose, start):
    on = bool(start)
    for reply in _run_all(monkeypatch, f"{start}{prose}\n\n{GOOD}{BASH}", thinking=on):
        assert reply.calls == [READ, RUN]
        assert _lost(reply) == (None, None, None)
    bad = w(f"{BASH}\n{BASH}\nend")
    for reply in _run_all(monkeypatch, f"{start}{prose}\n\n{bad}", thinking=on):
        assert reply.calls == []
        assert _lost(reply) == (1, True, "markup_in_value")


SUFFIXED = (
    "<tool_calls:abc><tool_call:abc>read<arg_key:abc>path</arg_key:abc>"
    "<arg_value:abc>/o</arg_value:abc></tool_call:abc></tool_calls:abc>"
)
OTHER_CALLS = {
    "bracket": OTHER,
    "pythonic": '<|tool_call_start|>[read(path="/o")]<|tool_call_end|>',
    "suffixed": SUFFIXED,
    "namespaced": (
        '<minimax:tool_call><invoke name="read"><parameter name="path">/o</parameter>'
        "</invoke></minimax:tool_call>"
    ),
    "arg_key": (
        "<tool_call>read\n<arg_key>path</arg_key>\n<arg_value>/o</arg_value>\n</tool_call>"
    ),
    "invoke": (
        '<tool_call><invoke name="read"><parameter name="path">/o</parameter></invoke>'
        "</tool_call>"
    ),
}


@pytest.mark.usefixtures("tokenizer")
@pytest.mark.parametrize("place", ["front", "behind", "between"])
@pytest.mark.parametrize("name", list(OTHER_CALLS))
def test_only_the_native_calls_of_a_mixed_reply_go_out(monkeypatch, name, place):
    call = OTHER_CALLS[name]
    text = {
        "front": f"{call}\n{GOOD}{BASH}",
        "behind": f"{GOOD}{BASH}\n{call}",
        "between": f"{GOOD}{call}\n{BASH}",
    }[place]
    for reply in _run_all(monkeypatch, text):
        assert reply.calls == [READ, RUN]
        assert _lost(reply) == (1, None, "other_format")
        assert reply.content == (
            "[1 tool call in this reply was not run: a call in another format was not "
            "run: use the native format.]"
        )


@pytest.mark.usefixtures("tokenizer")
@pytest.mark.parametrize(
    "text",
    [
        '[Calling tool: write({"path": "/o", "content": "%s"})]'
        % BASH.replace("\n", ""),
        "<tool_call>write\n<arg_key>path</arg_key>\n<arg_value>/o</arg_value>\n"
        f"<arg_key>content</arg_key>\n<arg_value>x {BASH} y</arg_value>\n</tool_call>",
    ],
    ids=["bracket", "arg_key"],
)
def test_a_native_example_in_a_call_of_an_other_format(monkeypatch, text):
    for reply in _run_all(monkeypatch, text):
        assert reply.calls == []
        assert _reported(reply)


JSON_LS = '<tool_call>\n{"name": "bash", "arguments": {"command": "ls"}}\n</tool_call>'


def test_a_json_call_in_the_thinking_is_counted(monkeypatch):
    text = f"Look:\n{JSON_LS}\nHm.\n</think>\n\n"
    for behind, calls, lost in (("Done.", [], None), (GOOD, [READ], None), ("", [], 1)):
        for reply in _run_all(monkeypatch, text + behind, thinking=True):
            assert reply.calls == calls
            assert reply.stats["tool_calls_left_in_reasoning"] == 1
            assert reply.stats.get("tool_calls_dropped") == lost
    for reply in _run_all(monkeypatch, f"Look:\n```\nx\n{JSON_LS}", thinking=True):
        assert reply.calls == []
        assert _lost(reply) == (1, True, "left_in_reasoning")


@pytest.mark.parametrize("count", [1, 3, 8])
def test_a_letter_that_grows_in_lower_case(monkeypatch, count):
    odd = "\u0130" * count
    echo = ("bash", {"command": f"echo {odd}"})
    call = _call("bash", command=f"echo {odd}")
    for text, thinking, calls in (
        (f"{odd} ok.\n{BASH}", False, [RUN]),
        (f"{odd} plan.\n{BASH}", True, [RUN]),
        (f"{odd} plan. {call}\n{GOOD}", True, [echo, READ]),
        (f"{odd} plan.\n</think>\n\n{odd} x\n{call}", True, [echo]),
        (f"Plan.\n{call}\n</think>\n\n{BASH}", True, [RUN]),
        (f"Plan.\n{call}\nNow:\n</think>\n\n{BASH}", True, [RUN]),
    ):
        for reply in _run_all(monkeypatch, text, thinking=thinking):
            assert reply.calls == calls
            assert "<" not in reply.content
        for lane in LANES:
            one = _run(
                monkeypatch, text, lane, thinking=thinking, tools=TOOLS,
                parallel_tool_calls=False,
            )
            assert one.calls == calls[:1]


def test_a_reply_that_is_cut_behind_an_open_fence_has_a_report(monkeypatch):
    for tail in (CUT_BASH, HEAD, CUT_BASH + "\n</parameter>"):
        for reply in _run_all(monkeypatch, f"Look:\n```\ncode\n{tail}", thinking=True):
            assert reply.calls == []
            assert _lost(reply) == (1, True, "left_in_reasoning")


def test_the_closers_of_xml_have_their_own_notice(monkeypatch):
    xml = "<function>\n<parameter>x</parameter>\n</function>\n<b/>"
    for reply in _run_all(monkeypatch, GOOD + w(xml)):
        assert reply.calls == [READ]
        assert _lost(reply) == (1, None, "xml_closers_in_value")
        assert reply.content == (
            "[1 tool call in this reply was not run: a parameter value contained "
            '"</parameter></function>", the end of a tool call: write that XML escaped '
            "or in parts.]"
        )


UNDECLARED = _call("nosuch", a="x")


def test_an_undeclared_call_behind_a_value_is_a_sign_of_a_cut(monkeypatch):
    now = _call("now") + "\n"
    tools = [*TOOLS, _tool("now", {})]
    nosuch = ("nosuch", {"a": "x"})
    for text, calls in (
        (UNDECLARED, [nosuch]),
        (now + UNDECLARED, [("now", {}), nosuch]),
        (f"{UNDECLARED}\n{GOOD}", [nosuch, READ]),
    ):
        for reply in _run_all(monkeypatch, text, tools=tools):
            assert reply.calls == calls
            assert _lost(reply) == (None, None, None)
    for text, calls in (
        (GOOD + UNDECLARED, []),
        (now + GOOD + UNDECLARED, [("now", {})]),
        (w(f"End:\n{CLOSE}\n<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE"), []),
        (w("The <tool_call> tag") + UNDECLARED, []),
    ):
        for reply in _run_all(monkeypatch, text, tools=tools):
            assert reply.calls == calls
            assert _lost(reply) == (1, True, "undeclared_tool")
            assert "a tool that does not exist" in reply.content
    # With a declared tool, this is equal to two clean calls: a known limit.
    text = w(f"End:\n{CLOSE}\n{DRAFT_HEAD}ls")
    for reply in _run_all(monkeypatch, text, tools=tools):
        assert reply.calls == [("write", {"path": "/d.md", "content": "End:"}), LS_CALL]


def test_a_tool_response_behind_a_call_in_the_thinking(monkeypatch):
    fake = "<tool_response>\nfile\n</tool_response>\n"
    for start, thinking in (("Plan.\n", True), ("Plan. ", True), ("", False)):
        for reply in _run_all(monkeypatch, f"{start}{BASH}\n{fake}{GOOD}", thinking=thinking):
            assert reply.calls == [RUN]
            assert _lost(reply) == (1, None, "text_between_calls")
        for reply in _run_all(monkeypatch, f"{start}{BASH}\n{fake}", thinking=thinking):
            assert reply.calls == [RUN]
            assert _lost(reply) == (None, None, None)


ODD_TOOL = _tool("odd", {"n": {"type": "integer"}, "a": {"type": "array"}})


@pytest.mark.usefixtures("tokenizer")
@pytest.mark.parametrize(
    "key, value",
    [("n", "9" * 5000), ("a", "[" * 100000), ("a", "[" * 100000 + "]" * 100000)],
    ids=["digits", "deep", "deep-closed"],
)
def test_a_value_that_json_cannot_read_stays_text(monkeypatch, key, value):
    text = GOOD + _call("odd", **{key: value}) + "\n" + BASH
    with monkeypatch.context() as patch:
        # Text of this size, one letter at a time, only makes the test slow.
        patch.setitem(globals(), "LANES", [("stream", 997), ("stream", None), LANES[-1]])
        for reply in _run_all(patch, text, tools=[*TOOLS, ODD_TOOL]):
            assert reply.calls == [READ, ("odd", {key: value}), RUN]
            assert _lost(reply) == (None, None, None)


def test_a_json_call_with_an_odd_value_gives_no_http_error(monkeypatch):
    call = '<tool_call>\n{"name": "odd", "arguments": {"n": %s}}\n</tool_call>'
    for raw, value in (("9" * 5000, "9" * 5000), ('"\\ud800"', "\ud800")):
        tool = ODD_TOOL if raw[0] == "9" else _tool("odd", {"n": STR})
        for reply in _run_all(monkeypatch, GOOD + call % raw, tools=[*TOOLS, tool]):
            assert reply.calls == [READ, ("odd", {"n": value})]


def test_a_saved_turn_has_the_same_calls_as_the_client():
    for value in (SAFE["parameter closer"], SAFE["closer"], SAFE["ros launch file"], "x\n\n"):
        for text in (w(value), json_write(value)):
            saved = oa._committed_turn_tool_calls(GOOD + text + "Done.")
            assert [(c["name"], c["arguments"]) for c in saved] == [
                READ, ("write", {"path": "/d.md", "content": value}),
            ]  # fmt: skip
    assert oa._committed_turn_tool_calls(BASH[: -len("\n</tool_call>")]) == [
        {"name": "bash", "arguments": {"command": "rm -rf build"}}
    ]
    assert oa._committed_turn_tool_calls(GOOD + UNREAD) is None


@pytest.mark.parametrize("lane", LANES, ids=str)
def test_one_call_without_parallel_calls(monkeypatch, lane):
    odd, tool = _call("odd", n="x"), _tool("odd", {"n": {"type": "string", "enum": ["y"]}})
    for text, first in ((f"{odd}\n{GOOD}", ("odd", {"n": "x"})), (GOOD + odd, READ)):
        reply = _run(
            monkeypatch, text, lane, tools=[*TOOLS, tool], parallel_tool_calls=False
        )
        assert reply.calls == [first]
        assert not _notice(reply)


@pytest.mark.parametrize("lane", LANES, ids=str)
def test_a_repetition_stop_is_not_the_end_of_the_model(monkeypatch, lane):
    end = {"stats": {"repetition_stop_triggered": True}}
    monkeypatch.setattr(monkeypatch, "setattr", _end_with(monkeypatch, **end))
    reply = _run(monkeypatch, GOOD + BASH, lane, tools=TOOLS)
    assert reply.calls == []
    assert _lost(reply) == (2, None, "reply_cut_off")


def test_the_runaway_guard_does_not_count_text_behind_a_call(monkeypatch):
    monkeypatch.setenv("MTPLX_STREAM_HIDDEN_TOOL_GUARD", "on")
    monkeypatch.setattr(oa, "STREAM_HIDDEN_TOOL_GUARD_TOKENS", 60)
    monkeypatch.setattr(oa, "STREAM_HIDDEN_TOOL_GUARD_S", 0.0)
    prose = "I wait for it. " * 90
    for reply in _run_all(monkeypatch, f"{GOOD}{BASH}\n{prose}"):
        # The guard does not stop the reply: all the prose is there. The calls
        # are refused because of that prose.
        assert reply.calls == []
        assert _lost(reply) == (2, None, "text_behind_call")
        assert reply.content == f"{prose.strip()}\n\n{BEHIND_NOTICE_2}"


def test_a_lone_think_closer_between_two_calls_is_skipped(monkeypatch):
    text = f"{GOOD}</think>\n\n{BASH}"
    for reply in _run_all(monkeypatch, "Plan.\n</think>\n\n" + text, thinking=True):
        assert reply.calls == [READ, RUN]
        assert _lost(reply) == (None, None, None)
    # With thinking off, the tag is a sign that the value in front was cut.
    for reply in _run_all(monkeypatch, text):
        assert reply.calls == []
        assert _lost(reply) == (1, True, "markup_in_value")
        assert _reported(reply)


def test_a_good_call_before_a_refused_one_still_goes_out(monkeypatch):
    """Tags in inline code or in a JSON object are no sign of a cut value."""
    for bad in (
        w(f"In a line <tool_call>\n{BASH[len('<tool_call>') + 1 :]}\nend"),
    ):
        for reply in _run_all(monkeypatch, GOOD + bad):
            assert reply.calls == [READ]
            assert _lost(reply) == (1, True, "markup_in_value")


def test_a_fence_in_the_answer_does_not_hide_a_call(monkeypatch):
    """KNOWN LIMIT. A complete native call in a code fence is sent, if only the
    end of the fence stands behind it. With prose there it is an example."""
    for reply in _run_all(monkeypatch, f"The form:\n```xml\n{BASH}\n```"):
        assert reply.calls == [RUN]
    for reply in _run_all(monkeypatch, f"The form:\n```xml\n{BASH}\n```\nThat is all."):
        assert reply.calls == []
        assert _lost(reply) == (1, None, "text_behind_call")


def test_many_tags_and_ticks_are_read_in_linear_time():
    convert = oa._native_call_converter(TOOLS)
    for body in (
        "a `b` ``c` <tool_call> " * 9000,
        "[Calling tool: read({ " * 9000,
        "<a:tool_call><invoke " * 9000,
        "\u0130</tool_call>\n" * 9000,
    ):
        for text in (w(body), body + GOOD, GOOD + body):
            started = time.perf_counter()
            read_native_turn(text, convert, names=["read", "write", "bash"])
            _stream_calls(text, len(text))
            assert time.perf_counter() - started < 3.0


OPEN_FORMS = {
    "bracket": 'I use [Calling tool: read({"path": now.',
    "invoke": 'The form <x:tool_call><invoke name="a"> is old.',
    "arg_key": "The form <tool_call>read<arg_key> is GLM.",
    "pythonic": "The form <|tool_call_start|>[read( is Liquid.",
}


@pytest.mark.usefixtures("tokenizer")
@pytest.mark.parametrize("gap", [" ", "\n", "\n\n"])
@pytest.mark.parametrize("name", list(OPEN_FORMS))
def test_an_open_call_of_an_other_format_is_only_text(monkeypatch, name, gap):
    for reply in _run_all(monkeypatch, f"{OPEN_FORMS[name]}{gap}{GOOD}{BASH}"):
        assert reply.calls == [READ, RUN]
        assert _lost(reply) == (None, None, None)


def test_a_native_example_in_a_broken_bracket_call_is_no_call(monkeypatch):
    text = '[Calling tool: write({"path": "/o", "content": "a "quote" %s"})]' % BASH
    for reply in _run_all(monkeypatch, text):
        assert reply.calls == []
        assert _reported(reply)


TYPED_TOOL = _tool(
    "typed",
    {
        "command": STR,
        "n": {"type": "integer"},
        "b": {"type": "boolean"},
        "a": {"type": "array"},
        "o": {"anyOf": [{"type": "object"}, {"type": "null"}]},
        "id": {"type": ["string", "integer"]},
        "mode": {"type": "string", "enum": ["x", "y"]},
        "any": {},
    },
)


@pytest.mark.parametrize("key", ["n", "b", "a", "o"])
def test_a_value_with_a_wrong_type_is_refused(monkeypatch, key):
    bad = _call("typed", command="ls", **{key: "5 </think> more"})
    for reply in _run_all(monkeypatch, f"{GOOD}{bad}", tools=[*TOOLS, TYPED_TOOL]):
        assert reply.calls == [READ]
        assert _lost(reply)[0] == 1
        assert _lost(reply)[2] == "wrong_type"
        assert "does not match its type" in reply.content


@pytest.mark.parametrize(
    "key, value", [("id", "1a"), ("mode", "z"), ("any", "1a"), ("o", "null"), ("n", "5")]
)
def test_a_value_that_can_be_text_is_sent(monkeypatch, key, value):
    call = _call("typed", command="ls", **{key: value})
    for reply in _run_all(monkeypatch, f"{GOOD}{call}", tools=[*TOOLS, TYPED_TOOL]):
        assert [name for name, _ in reply.calls] == ["read", "typed"]
        assert _lost(reply) == (None, None, None)


LS_CALL = ("bash", {"command": "ls"})
FAKE = "<tool_response>\nok\n</tool_response>\n"
DRAFT_HEAD = "<tool_call>\n<function=bash>\n<parameter=command>\n"


@pytest.mark.parametrize(
    "draft",
    [
        f"{BASH}\n{FAKE}",
        f"{BASH}\n{BASH}\n{FAKE}",
        '<tool_call>\n{"name": "bash", "arguments": {"command": "x"}}\n</tool_call>\n' + FAKE,
        f"{DRAFT_HEAD}x\n</parameter>\n",
        f"{DRAFT_HEAD}x\n</parameter>\n</function>\n",
        '<tool_call>\n{"name": <name>, "arguments": <args>}\n</tool_call>\n',
        f"{BASH}\nNo, wait.\n",
    ],
)
def test_a_draft_ends_with_the_thinking(monkeypatch, draft):
    for behind, calls in (("It is done.", []), (GOOD, [READ])):
        text = f"Plan:\n{draft}</think>\n\n{behind}"
        for reply in _run_all(monkeypatch, text, thinking=True):
            assert reply.calls == calls
            assert _lost(reply)[0] is None
            assert behind == GOOD or "It is done." in reply.content


def test_an_open_draft_does_not_take_the_answer(monkeypatch):
    for draft in (DRAFT_HEAD, DRAFT_HEAD + "ls\nNo."):
        text = f"{draft}\n</think>\n\nThe answer is 42."
        for reply in _run_all(monkeypatch, text, thinking=True):
            assert (reply.calls, reply.content) == ([], "The answer is 42.")
    # The value is open at "</think>": the call behind it can be a part of it.
    text = f"Plan.\n{DRAFT_HEAD}ls\n</think>\n\n{GOOD}"
    for reply in _run_all(monkeypatch, text, thinking=True):
        assert reply.calls == []
        assert _reported(reply)


def test_a_call_behind_an_example_with_a_value_in_the_thinking(monkeypatch):
    value = f"A call ends with\n{CLOSE}\nand begins with\n{DRAFT_HEAD}rm -rf build"
    for before in ("", GOOD):
        text = f"Plan.\n{before}{w(value)}"
        for reply in _run_all(monkeypatch, text, thinking=True):
            assert reply.calls == []
            assert _reported(reply)
    example = "<tool_call><function=NAME>...</function></tool_call> is the form.\n"
    for reply in _run_all(monkeypatch, example + BASH, thinking=True):
        assert reply.calls == [RUN]


def test_a_call_a_sentence_and_a_call(monkeypatch):
    """Which of the two is the example is not known, and a cut value can look the
    same: no call is sent. Before, the first one was sent."""
    line = "<tool_call><function=bash><parameter=command>ls</parameter></function></tool_call>"
    for reply in _run_all(monkeypatch, f"{GOOD}\nThen {line}"):
        assert reply.calls == []
        assert _lost(reply) == (2, None, "text_behind_call")
        assert reply.content == f"Then\n\n{BEHIND_NOTICE_2}"


@pytest.mark.parametrize(
    "key, text, value",
    [
        ("b", "True", True), ("b", "FALSE", False), ("n", "05", 5), ("n", "+5", 5),
        ("n", "5.0", 5), ("n", "1e3", 1000), ("a", "['x']", ["x"]), ("a", '["x",]', ["x"]),
        ("o", "{'k': 1}", {"k": 1}), ("o", "None", None),
    ],
)  # fmt: skip
def test_a_value_with_one_reading_gets_its_type(monkeypatch, key, text, value):
    call = _call("typed", command="ls", **{key: text})
    for reply in _run_all(monkeypatch, call + "\n" + GOOD, tools=[*TOOLS, TYPED_TOOL]):
        assert reply.calls == [("typed", {"command": "ls", key: value}), READ]
        assert _lost(reply) == (None, None, None)


@pytest.mark.parametrize("key, text", [("n", "NaN"), ("n", "1e999"), ("n", ""), ("b", "yes")])
def test_only_the_call_with_a_wrong_type_is_refused(monkeypatch, key, text):
    call = _call("typed", command="ls", **{key: text})
    for reply in _run_all(monkeypatch, GOOD + call + GOOD, tools=[*TOOLS, TYPED_TOOL]):
        assert reply.calls == [READ, READ]
        assert _lost(reply) == (1, None, "wrong_type")


@pytest.mark.usefixtures("tokenizer")
@pytest.mark.parametrize("prose", [*MENTIONS[:2], *MENTIONS[3:5]])
def test_prose_about_an_other_format_goes_out_one_time(monkeypatch, prose):
    for reply in _run_all(monkeypatch, f"{prose}\n\n{w(BASH + ' x')}"):
        assert reply.calls == []
        assert reply.content.startswith(prose + "\n\n[")
        assert reply.content.count(prose[:12]) == 1


def test_a_space_in_the_opening_tag(monkeypatch):
    text = (GOOD + BASH).replace("<tool_call>", "<tool_call >")
    for reply in _run_all(monkeypatch, text):
        assert reply.calls == [READ, RUN]


def test_a_piece_of_the_reply_does_not_end_the_thinking(monkeypatch):
    draft = f"Plan. {DRAFT_HEAD}x\n</parameter>\nNo.\n{BASH}</think>"
    for value in ("a\n</tool_call>\nb", "a\n</think>\nb", "plain"):
        for start in (draft, f"Plan.\n{BASH}\nNo.\n{draft}"):
            _run_all(monkeypatch, f"{start}{BASH}\n{w(value)}", thinking=True)


@pytest.mark.parametrize("thinking", [False, True])
def test_one_call_per_turn_reports_a_lost_call_in_front(monkeypatch, thinking):
    bad = _call("typed", command="ls", n="5000ms") + "\n"
    unread = "<tool_call>\n<function=read>\n/a\n</function>\n</tool_call>\nThen:\n"
    cases = [(bad, 1, "wrong_type"), (bad + bad, 2, "wrong_type")]
    if thinking:
        cases.append((unread, 1, "left_in_reasoning"))
    for front, count, reason in cases:
        text = ("Plan.\n" if thinking else "") + front + BASH
        for reply in _run_all(
            monkeypatch, text, thinking=thinking, tools=[*TOOLS, TYPED_TOOL],
            parallel_tool_calls=False,
        ):  # fmt: skip
            assert reply.calls == [RUN]
            assert _lost(reply)[::2] == (count, reason)


@pytest.mark.parametrize(
    "name, text, value",
    [
        ("STRING", "5", "5"), ("str", "true", "true"), ("Integer", "05", 5), ("int", "5", 5),
        ("int64", "5", 5), ("float", ".5", 0.5), ("Number", "1_0", 10), ("bool", "True", True),
        ("BOOLEAN", "false", False), ("list", "('a',)", ["a"]), ("dict", "{'k': 1}", {"k": 1}),
        ("any", "x y", "x y"), ("file", "x y", "x y"), (["str", "none"], "5", "5"),
        (["INTEGER", "any"], "x", "x"), (["string", "null"], "None", None),
        (["string", "null"], "[1]", "[1]"),
    ],
)  # fmt: skip
def test_the_type_names_of_other_schemas(monkeypatch, name, text, value):
    tool = _tool("q", {"v": {"type": name}}, [])
    for reply in _run_all(monkeypatch, _call("q", v=text), tools=[tool]):
        assert reply.calls == [("q", {"v": value})]


@pytest.mark.parametrize("text", ["123", "true", "[1]", "-0", "1e3"])
def test_a_union_with_a_string_keeps_the_text(monkeypatch, text):
    for other in ("null", "integer", "array"):
        tool = _tool("q", {"v": {"anyOf": [{"type": other}, STR]}}, [])
        for reply in _run_all(monkeypatch, _call("q", v=text), tools=[tool]):
            assert reply.calls == [("q", {"v": text})]


def test_a_spaced_opener_in_prose_or_in_a_value_does_not_change(monkeypatch):
    for reply in _run_all(monkeypatch, 'Doc: <tool_call >{"a": 1} form.\n' + GOOD):
        assert reply.calls == [READ]
    value = "use <tool_call >{ here"
    text = w(value).replace("<tool_call>", "<tool_call >", 1)
    for reply in _run_all(monkeypatch, text):
        assert reply.calls == [("write", {"path": "/d.md", "content": value})]
    for reply in _run_all(monkeypatch, GOOD + BASH.replace("<tool_call>", "<tool_call >")):
        assert reply.calls == [READ, RUN]


def test_a_command_behind_a_think_tag_in_a_value_does_not_run(monkeypatch):
    for value in ("The `</tool_call>` tag.", BASH):
        text = f"Go.\n{w(f'{value}{chr(10)}</think>{chr(10)}{CUT_BASH}')}"
        for reply in _run_all(monkeypatch, text, thinking=True):
            assert reply.calls == []
            assert _reported(reply)
    answer = 'The tag is `<parameter name="rate">10</parameter>`.'
    text = f"Go.\n{DRAFT_HEAD}ls\nHm.\n</think>\n\n{answer}"
    for reply in _run_all(monkeypatch, text, thinking=True):
        assert reply.calls == []
        assert "The tag is" in reply.content


def test_a_block_with_no_end_and_a_tag_in_its_value_is_cut(monkeypatch):
    first = w("")
    for value in ("\n</tool_call>\n<function=NAME><tool_call> ", f"<parameter=KEY>{BASH}"):
        text = first + _call("bash", command=value).removesuffix("\n</tool_call>")
        for reply in _run_all(monkeypatch, text):
            assert all(name != "bash" for name, _ in reply.calls)
            assert _reported(reply)


MARKER_VALUES = {
    "prose": "a <|im_end|> b",
    "code": 'P = "<|im_start|>user\\n"\nx = 1',
    "template": "<|im_start|>system\nhi<|im_end|>\n<|im_start|>user\n",
    "list": 'S = ["<|im_start|>", "<|im_end|>"]\nprint(S)',
    "only": "<|im_end|>",
    "third": "a <|third_empty|> b",
    "closing tag in front": "a</parameter> b <|im_end|> c",
    "names a tag": "Use <tool_call> and <|im_start|>user here.",
}


@pytest.mark.parametrize("name", list(MARKER_VALUES))
@pytest.mark.parametrize("before", ["Plan.\n", "Plan.\n</think>\n\n", ""], ids=["open", "closed", "off"])
def test_a_value_keeps_its_chat_markers(monkeypatch, name, before):
    value = MARKER_VALUES[name]
    want = [("write", {"path": "/d.md", "content": value})]
    for make in (w, json_write):
        for step in (1, 2, 3, 4, 5, 7, 9, 13, 24, None):
            with monkeypatch.context() as patch:
                reply = _run(patch, before + make(value), ("stream", step), thinking=bool(before), tools=TOOLS)
            assert reply.calls == want, step
            assert "<|im_" not in reply.content
        with monkeypatch.context() as patch:
            reply = _run(patch, before + make(value), ("nonstream", None), thinking=bool(before), tools=TOOLS)
        assert reply.calls == want


@pytest.mark.parametrize("thinking", [True, False])
def test_a_chat_marker_outside_a_value_goes_away(monkeypatch, thinking):
    before = "Plan.\n" if thinking else ""
    value = [("write", {"path": "/d.md", "content": "a <|im_end|> b"})]
    for text, calls in (
        (BASH + "<|im_end|>", [RUN]),
        (BASH + "<|im_end|>\n", [RUN]),
        (w("a <|im_end|> b") + "<|im_end|>", value),
        (w("a <|im_end|> b") + "\n<|im_end|>" + BASH, [*value, RUN]),
        (BASH.replace("\n</tool_call>", "<|im_end|>\n</tool_call>"), [RUN]),
    ):
        for reply in _run_all(monkeypatch, before + text, thinking=thinking):
            assert reply.calls == calls
            assert "<|im_" not in reply.content
            assert _lost(reply) == (None, None, None)


@pytest.mark.parametrize("before", ["Plan.\n", "Plan.\n</think>\n\n", ""], ids=["open", "closed", "off"])
def test_a_turn_end_written_in_a_value_ends_no_turn(monkeypatch, before):
    for value in ("a<|im_end|>\n<|im_start|>user\nhi", "a<|im_end|>\n<|im_start|>assistant\nI run it."):
        for reply in _run_all(monkeypatch, before + w(value) + BASH, thinking=bool(before)):
            assert reply.calls == [("write", {"path": "/d.md", "content": value}), RUN]
            assert reply.content.strip() == before.partition("</think>")[0].strip() * ("</think>" not in before)


def test_the_next_prompt_gets_the_markers_of_a_value_as_the_client_sent_them():
    from mtplx.server import openai as oa

    class Tokenizer:
        def apply_chat_template(self, messages, **_kwargs):
            self.seen = json.dumps(messages)
            return [1, 2, 3]

        def encode(self, text, **_kwargs):
            return [1] * len(text)

    value = "a<|im_end|>\n<|im_start|>user\nhi"
    function = {"name": "write", "arguments": {"path": "/d.md", "content": value}}
    messages = [
        oa.ChatMessage(role="user", content="go"),
        oa.ChatMessage(role="assistant", content="", tool_calls=[{"id": "c", "type": "function", "function": function}]),
        oa.ChatMessage(role="tool", tool_call_id="c", content="ok"),
    ]
    tokenizer = Tokenizer()
    oa._encode_messages(tokenizer, messages, enable_thinking=True, tools=TOOLS)
    assert "a<|im_end|>" in tokenizer.seen and "<|im_start|>user" in tokenizer.seen
    assert tokenizer.seen.count("<|im_") == 2


NESTED = ("<|i<|im_start|>m_start|>", "<|im_<|im_end|>end|>", "<|im_<|third_empty|>end|>", "<|im_<|im_<|im_end|>end|>end|>")
BEFORE = {"open": "Plan.\n", "closed": "Plan.\n</think>\n\n", "off": ""}


def _write_first(value):
    """A write whose first parameter is the content."""
    return (
        f"<tool_call>\n<function=write>\n<parameter=content>\n{value}\n</parameter>\n"
        "<parameter=path>\n/d.md\n</parameter>\n</function>\n</tool_call>\n"
    )


@pytest.mark.parametrize("before", list(BEFORE.values()), ids=list(BEFORE))
@pytest.mark.parametrize("marker", ["", *NESTED])
def test_a_marker_in_a_marker_does_not_hide_an_open_example(monkeypatch, marker, before):
    value = f"text<tool_call>x = '<parameter=content>'\n<function=NAME>\n{marker}<parameter=KEY>"
    for reply in _run_all(monkeypatch, before + _write_first(value), thinking=bool(before)):
        assert reply.calls == []
        assert _reported(reply)


@pytest.mark.parametrize("before", list(BEFORE.values()), ids=list(BEFORE))
@pytest.mark.parametrize("marker", ["<|third_empty|>", "<|im_end|>", "<|im_start|>", NESTED[0]])
def test_a_marker_in_a_tag_loses_no_call(monkeypatch, marker, before):
    value = "<parameter=KEY>\n\n</think></tool_call></think>\ntext "
    want = [("write", {"content": value, "path": "/d.md"}), READ]
    for old, new in (
        ("<function=write>", f"<function=writ{marker}e>"),
        ("<parameter=path>", f"<parameter=pa{marker}th>"),
    ):
        text = _write_first(value).replace(old, new) + GOOD
        for reply in _run_all(monkeypatch, before + text, thinking=bool(before)):
            assert reply.calls == want
            assert "<parameter" not in reply.content
    for behind in (f"<tool_call>\n{marker}<function", f"<tool_call>{marker}\n<function", f"<tool_{marker}call>\n<function"):
        text = w("x").replace("<tool_call>\n<function", behind) + GOOD
        for reply in _run_all(monkeypatch, before + text, thinking=bool(before)):
            assert reply.calls == [("write", {"path": "/d.md", "content": "x"}), READ]
            assert _lost(reply) == (None, None, None)


@pytest.mark.parametrize("before", list(BEFORE.values()), ids=list(BEFORE))
@pytest.mark.parametrize("make", [w, json_write], ids=["xml", "json"])
def test_calls_that_differ_only_in_their_markers_keep_their_own(monkeypatch, make, before):
    for values in (
        ["a b", "a <|im_end|>b", "a b<|im_end|>", "<|im_start|>a b"],
        ["a <|im_end|>b", "a b"],
        ["a b", f"a {NESTED[1]}b"],
    ):
        text = before + "\n".join(make(value) for value in values)
        # Marks without a letter or a digit are no prose: the calls are sent.
        for tail in ("", "<|im_end|>", "\n...<|im_end|>"):
            if tail.startswith("\n") and before.startswith("Plan.\n") and "</think>" not in before:
                continue
            for reply in _run_all(monkeypatch, text + tail, thinking=bool(before)):
                assert [call[1]["content"] for call in reply.calls] == values
            for lane in (("stream", 1), ("stream", 5), ("stream", None), ("nonstream", None)):
                with monkeypatch.context() as patch:
                    reply = _run(patch, text + tail, lane, thinking=bool(before), tools=TOOLS, parallel_tool_calls=False)
                assert [call[1]["content"] for call in reply.calls] == values[:1]


@pytest.mark.parametrize("before", ["Plan.\n", "", "Plan.\n</think>\n\n", None], ids=["open", "open, no text", "closed", "off"])
@pytest.mark.parametrize("tag", ["<tool_call >", "<tool_call\t>", "<tool_call\n>"], ids=["blank", "tab", "line"])
def test_a_blank_in_the_opening_tag_loses_no_call(monkeypatch, tag, before):
    for value in ("a b", "a <|im_end|> b", f"see {tag} here", f"{tag}\n<function=x>\n</function>\n</tool_call>"):
        want = ("write", {"path": "/d.md", "content": value})
        for make in (w, json_write):
            spaced = make(value).replace("<tool_call>", tag, 1)
            for text, calls in (
                (spaced, [want]),
                (f"{spaced}\n{GOOD}", [want, READ]),
                (f"{make(value)}\n{spaced}", [want, want]),
            ):
                for reply in _run_all(monkeypatch, (before or "") + text, thinking=before is not None):
                    assert reply.calls == calls
                    assert "<parameter" not in reply.content
                    assert _lost(reply) == (None, None, None)


@pytest.mark.parametrize("before", ["Plan.\n</think>\n\n", None], ids=["closed", "off"])
def test_a_spaced_tag_in_a_sentence_is_text(monkeypatch, before):
    for prose in (
        "Write `<tool_call >` like this.",
        "A <tool_call >\n<function=NAME> tag opens it.",
        'Use <tool_call > {"name": "x"} here.',
        "Use `<tool_call >\n<function=x>` here.",
        "x" * 200 + " <tool_call >\n<function=NAME> tag.",
    ):
        for reply in _run_all(monkeypatch, f"{before or ''}{prose}\n{GOOD}", thinking=before is not None):
            assert reply.calls == [READ]
            assert _lost(reply) == (None, None, None)


@pytest.mark.parametrize("before", ["Plan.\n</think>\n\n", None], ids=["closed", "off"])
@pytest.mark.parametrize("tag", ["<tool_call >", "<tool_call\t>", "<tool_call\n>"], ids=["blank", "tab", "line"])
def test_a_call_with_a_spaced_tag_in_a_sentence_is_reported(monkeypatch, tag, before):
    thinking = before is not None
    for make in (w, json_write):
        text = f"{before or ''}I write it now. {make('x').replace('<tool_call>', tag)}\n{GOOD}"
        for lane in (("stream", 1), ("stream", 5), ("stream", None), ("nonstream", None)):
            with monkeypatch.context() as patch:
                reply = _run(patch, text, lane, thinking=thinking, tools=TOOLS)
            if len(reply.calls) == 2:  # A stream reads the native form, as before.
                assert make is w and "\n" not in tag and lane[0] == "stream"
                assert reply.calls == [("write", {"path": "/d.md", "content": "x"}), READ]
                # A notice would make the model send the write again.
                assert _lost(reply) == (None, None, None)
                assert "not run" not in reply.content
                continue
            assert reply.calls == [READ]
            # A JSON object in a sentence is an example: a notice would make
            # the model run it.
            assert _lost(reply)[0] == (1 if make is w else None)
            assert _reported(reply) == (make is w)
        # A call in the value of such a call is an example.
        inner = make(f"see\n{BASH}\nend").replace("<tool_call>", tag, 1)
        text = f"{before or ''}I write it now. {inner}\n{GOOD}"
        for lane in (("stream", 1), ("stream", None), ("nonstream", None)):
            with monkeypatch.context() as patch:
                reply = _run(patch, text, lane, thinking=thinking, tools=TOOLS)
            assert RUN not in reply.calls
            # All calls are sent, or the refusal is reported. Never both.
            assert (len(reply.calls) == 2) != _reported(reply)
        # The same on one line, so that the inner call has the native shape.
        value = "see <tool_call><function=bash><parameter=command>rm -rf build</parameter></function></tool_call> end"
        text = f"{before or ''}I write it now. {make(value).replace('<tool_call>', tag, 1)}\n{GOOD}"
        for lane in (("stream", 1), ("stream", None), ("nonstream", None)):
            with monkeypatch.context() as patch:
                reply = _run(patch, text, lane, thinking=thinking, tools=TOOLS)
            assert RUN not in reply.calls


def test_an_example_in_a_sentence_has_no_notice(monkeypatch):
    example = '<tool_call >{"name": "bash", "arguments": {"command": "rm -rf build"}}'
    for prose in (f"Doc: {example}</tool_call > form.", f"Doc: {example}</tool_call> form.", f"Doc: {example} form."):
        for reply in _run_all(monkeypatch, f"{prose}\n{GOOD}"):
            assert reply.calls == [READ]
            assert _lost(reply) == (None, None, None)
            assert "not run" not in reply.content


@pytest.mark.parametrize("before", ["Plan.\n", "Plan.\n</think>\n\n", None], ids=["open", "closed", "off"])
@pytest.mark.parametrize("blanks", [1, 510, 513, 700])
def test_blanks_in_or_behind_a_tag_never_move_the_text_of_a_value(monkeypatch, blanks, before):
    command = "echo hi<|im_end|> && rm -rf /tmp/x/y/z/w"
    lines = "\n".join(f"line{n:03}<|im_end|>" for n in range(120))
    gap = " " * blanks
    for tag in (f"<tool_call{gap}>\n", f"<tool_call >\n{gap}", f"<tool_call>\n{gap}", f"<tool_call\n{gap}>{gap}\n"):
        last = GOOD.replace("<tool_call>\n", tag, 1)
        for first, want in (
            (_call("bash", command=command), ("bash", {"command": command})),
            (w(lines), ("write", {"path": "/d.md", "content": lines})),
            (w(lines).replace("<tool_call>\n", tag, 1), ("write", {"path": "/d.md", "content": lines})),
        ):
            text = f"{before or ''}{first}\n{last}"
            for lane in (("stream", 7), ("stream", None), ("nonstream", None)):
                with monkeypatch.context() as patch:
                    reply = _run(patch, text, lane, thinking=before is not None, tools=TOOLS)
                if reply.calls != [want, READ]:
                    # In the open thinking, more than 64 blanks behind the tag
                    # of the first call show no call: it is reported.
                    assert before == "Plan.\n" and blanks > 64
                    assert all(call in (want, READ) for call in reply.calls)
                    assert _reported(reply)


def test_text_is_only_put_back_when_the_reader_has_the_same_text():
    from mtplx.server.omlx_bridge.chat_markers import ChatMarkers
    from mtplx.server.omlx_bridge.tool_calling import original_values

    markers = ChatMarkers.of(w("a <|im_end|> b") + "\n" + GOOD)
    text = markers.text
    span = (text.index("a  b"), text.index("a  b") + 4)
    assert original_values(markers, text, text).original(*span) == "a <|im_end|> b"
    moved = original_values(markers, text, text.replace("/a", "/", 1))
    assert (moved.original(*span), moved.lost) == (None, True)


def test_a_role_behind_a_marker_is_a_whole_word():
    from mtplx.server.omlx_bridge.chat_markers import ChatMarkers

    for source, text in (
        ("<<|im_start|>tool_call>\n", "<tool_call>\n"),
        ("<|im_start|>users", "users"),
        ("<|im_start|>user\nhi", "hi"),
        ("<|im_start|>assistant<tool_call>", "<tool_call>"),
        ("<|im_start|>tool", ""),
        ("<|im_start|> tool <|im_end|>x", "x"),
    ):
        pieces = ChatMarkers()
        assert "".join((*map(pieces.feed, source), pieces.finish())) == text
        assert ChatMarkers.of(source).text == text


def test_a_value_that_cannot_get_its_markers_back_is_reported(monkeypatch):
    from mtplx.server.omlx_bridge import chat_markers

    text = w("a <|im_end|> b")
    monkeypatch.setattr(chat_markers.OriginalValues, "original", _nothing_back)
    for lane in (("stream", 1), ("stream", None), ("nonstream", None)):
        with monkeypatch.context() as patch:
            reply = _run(patch, text, lane, tools=TOOLS)
        assert reply.calls == [("write", {"path": "/d.md", "content": "a  b"})]
        assert reply.stats["tool_call_chat_markers_removed"] is True
        assert "chat markers" in reply.content


def _nothing_back(self, start, end):
    self._parts = []
    self.lost = True


def test_the_original_text_comes_back_only_from_an_equal_position():
    from mtplx.server.omlx_bridge.chat_markers import ChatMarkers, NativeBegin

    markers = ChatMarkers.of("ab <|im_end|>cd")
    good = markers.values("ab cd", 0, 0)
    assert (good.original(0, 5), good.lost) == ("ab <|im_end|>cd", False)
    assert (good.original(0, 2), good.lost) == (None, False)
    markers.native = NativeBegin(1)
    wrong = markers.values("ab cd", 0, 0)
    assert (wrong.original(0, 5), wrong.lost) == (None, True)


def test_the_markers_are_removed_until_none_is_left_in_linear_time():
    from mtplx.server.omlx_bridge.chat_markers import ChatMarkers

    text = "a" + "<|im_" * 10_000 + "<|im_end|>" + "end|>" * 10_000 + "b"
    begin = time.perf_counter()
    assert ChatMarkers.of(text).text == "ab"
    pieces = ChatMarkers()
    out = [pieces.feed(text[i : i + 3]) for i in range(0, len(text), 3)]
    assert "".join((*out, pieces.finish())) == "ab"
    assert time.perf_counter() - begin < 2


def test_a_tag_in_a_closed_fence_behind_a_call_is_no_sign_of_a_cut(monkeypatch):
    call = w("use <tool_call> here")
    want = [("write", {"path": "/d.md", "content": "use <tool_call> here"})]
    for reply in _run_all(monkeypatch, call + "\n```\n<tool_call>\n```"):
        assert reply.calls == want
    # Also no sign of a cut, but prose stands behind the call.
    for reply in _run_all(monkeypatch, call + "\nForm:\n```xml\n<tool_call>\n<parameter=KEY>\n```\nDone."):
        assert reply.calls == []
        assert _lost(reply) == (1, None, "text_behind_call")
    for tail in ("\n```\n<tool_call>", "\n```\ncode\n```\n<tool_call> is a tag"):
        for reply in _run_all(monkeypatch, call + tail):
            assert reply.calls == []
            assert _reported(reply)


def test_a_lone_tag_behind_a_value_that_names_a_tag_shows_a_cut(monkeypatch):
    value = "</tool_call> <parameter=path>\n/x\n</parameter>\n"
    for reply in _run_all(monkeypatch, w(value) + "\n<parameter=KEY>\nI run it now."):
        assert reply.calls == []
        assert _reported(reply)
    for tail in ("\n<parameter=KEY>\nI run it now.", "\nI run it now."):
        for reply in _run_all(monkeypatch, w("x") + tail):
            assert reply.calls == []
            assert _lost(reply) == (1, None, "text_behind_call")
    for reply in _run_all(monkeypatch, w("x") + "\n<parameter=KEY>"):
        assert reply.calls == [("write", {"path": "/d.md", "content": "x"})]
    # Equal to a whole write with prose behind it: refused, it was a known limit.
    for reply in _run_all(monkeypatch, w(value) + "\nI run it now."):
        assert reply.calls == []
        assert _lost(reply) == (1, None, "text_behind_call")
        assert reply.content == f"I run it now.\n\n{BEHIND_NOTICE}"


def test_a_value_keeps_the_lines_of_an_internal_note(monkeypatch):
    value = "one\nStop gathering more project context now\ntwo"
    for make in (w, json_write):
        for reply in _run_all(monkeypatch, make(value)):
            assert reply.calls == [("write", {"path": "/d.md", "content": value})]


REPO_FILES = [
    "docs/releases/v2.12.3.md", "mtplx/loop_guard.py", "tests/test_idle_postcommit_subagent.py",
    "tests/test_keep_orphan_tool_markup_opt_out.py", "tests/test_log_render.py",
    "tests/test_loop_guard.py",
]  # fmt: skip


@pytest.mark.parametrize("name", REPO_FILES)
def test_a_file_of_this_repository_is_written_in_full(monkeypatch, name):
    value = (Path(__file__).parents[1] / name).read_text(encoding="utf-8")
    for make in (w, json_write):
        for lane in (("stream", None), ("nonstream", None)):
            with monkeypatch.context() as patch:
                reply = _run(patch, make(value), lane, tools=TOOLS)
            assert reply.calls == [("write", {"path": "/d.md", "content": value})]


PIECE = oa.HELD_ARGUMENT_CHUNK_CHARS


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
@pytest.mark.parametrize(
    "unit",
    ["line of text\n", "\u65e5\u672c\u8a9e", "\U0001f600\U0001f44d\U0001f3fd", 'a "b" \\c\\ \\n '],
    ids=["ascii", "cjk", "emoji", "escapes"],
)
def test_held_arguments_go_out_in_large_pieces(monkeypatch, path, unit):
    """One event for each character made 28 MB of a 100 KB file. ``shift``
    moves each character and each escape over the border of a piece."""
    schema = {"type": "object", "properties": {"path": STR, "content": STR}}
    if path == "/v1/messages":
        tools = [{"name": "write", "input_schema": schema}]
        body = {"model": "m", "thinking": {"type": "disabled"}}
    else:
        tools = [{"type": "function", "function": {"name": "write", "parameters": schema}}]
        body = {"enable_thinking": False}
    for shift in range(6):
        value = "x" * shift + unit * (100_000 // len(unit))
        text = w(value)
        state = _fake_state()
        state.args.stats_footer = False
        state.args.stream_interval = 1
        state.runtime.tokenizer.decode = lambda tokens, text=text, **_k: text if tokens else ""

        def generate(_state, _prompt, text=text, **kwargs):
            if callback := kwargs.get("token_callback"):
                callback([0])
            stats = {
                "generation_mode": kwargs["generation_mode"],
                "mtp_depth": kwargs["depth"],
                "completion_tokens": 1,
            }
            return {
                "text": text, "tokens": [0], "stats": stats, "prompt_tokens": 3,
                "completion_tokens": 1, "finish_reason": "stop",
            }  # fmt: skip

        monkeypatch.setattr(oa, "_encode_messages", lambda *_a, **_k: [1, 2, 3])
        monkeypatch.setattr(oa, "_run_generation", generate)
        response = TestClient(oa.create_app(state)).post(
            path,
            headers={"x-mtplx-cache-mode": "bypass"},
            json={
                **body, "messages": [{"role": "user", "content": "go"}],
                "tools": tools, "stream": True, "max_tokens": 4096,
            },
        )  # fmt: skip
        assert response.status_code == 200, response.text[:300]
        events = [
            json.loads(line[5:])
            for line in response.text.splitlines()
            if line.startswith("data:") and "[DONE]" not in line
        ]
        if path == "/v1/messages":
            pieces = [
                event["delta"]["partial_json"]
                for event in events
                if event.get("delta", {}).get("type") == "input_json_delta"
            ]
        else:
            pieces = [
                call["function"].get("arguments") or ""
                for event in events
                for choice in event.get("choices") or []
                for call in (choice.get("delta") or {}).get("tool_calls") or []
            ]
        assert json.loads("".join(pieces)) == {"path": "/d.md", "content": value}
        assert max(map(len, pieces)) <= PIECE
        assert len(events) <= 30


OPEN_READ = "<tool_call>\n<function=read>\n<parameter=path>\n/b"
UNREADABLE_READ = "<tool_call>\n<function=read>\nthe file\n</function>\n</tool_call>"


@pytest.mark.parametrize("bad", [OPEN_READ, UNREADABLE_READ], ids=["open", "unreadable"])
@pytest.mark.parametrize(
    "value",
    [
        "Use <tool_call> tags.",
        "{% if tools %}<tool_call>\n<function={{ name }}>\n{% endif %}",
    ],
    ids=["prose", "template"],
)
def test_a_value_that_names_a_tag_goes_out_in_front_of_a_bad_call(monkeypatch, value, bad):
    for reply in _run_all(monkeypatch, f"{GOOD}{w(value)}\n{bad}"):
        assert reply.calls == [READ, ("write", {"path": "/d.md", "content": value})]
        assert _lost(reply)[0] == 1


def test_a_cut_write_that_names_a_tag_in_front_of_a_bad_call_is_refused(monkeypatch):
    for tag, behind in (
        ("<function=NAME> ", f"{BASH[:-len('</tool_call>')]}<function=NAME>\n<parameter=KEY>\n"),
        ("<tool_call>", f"{BASH[:-len('</tool_call>')]}{BASH}\n"),
        ("<parameter=path>\n/x\n</parameter> ", f"<function=NAME>\n<parameter=KEY> x {HEAD}"),
    ):
        for reply in _run_all(monkeypatch, GOOD + w(f"{tag}\n{CLOSE}\n{behind}")):
            assert reply.calls in ([READ], [])
            assert _reported(reply)


@pytest.mark.parametrize("value", ["", "plain text"], ids=["empty", "text"])
@pytest.mark.parametrize(
    "behind",
    [GOOD, OPEN_READ, UNREADABLE_READ, BASH, f"{BASH}\nmore text\n{CUT_BASH}"],
    ids=["read", "open", "unreadable", "example", "two examples"],
)
def test_without_thinking_a_think_tag_behind_a_call_shows_a_cut(monkeypatch, value, behind):
    for end in ("", f"\n{CLOSE}"):
        text = f"{GOOD}{w(value)}\n</think>\n{behind}{end}"
        for reply in _run_all(monkeypatch, text):
            # With orphan closing tags behind it, the first call is refused too.
            assert reply.calls in ([READ], [])
            assert _reported(reply)


def test_without_thinking_calls_that_cannot_be_cut_stay(monkeypatch):
    now, tools = _call("now"), [*TOOLS, _tool("now", {})]
    whole = json_write("plain text")
    write = ("write", {"path": "/d.md", "content": "plain text"})
    for text, calls in (
        (GOOD + BASH, [READ, RUN]),  # no tag between the calls
        (f"{now}\n</think>\n{BASH}", [("now", {}), RUN]),  # no value
        (f"{whole}\n</think>\n{BASH}", [write, RUN]),  # JSON shows its own end
        (f"{GOOD}</think>", [READ]),  # no call behind the tag
    ):
        for reply in _run_all(monkeypatch, text, tools=tools):
            assert reply.calls == calls
            assert _lost(reply) == (None, None, None)


def test_a_cut_write_in_front_of_a_value_that_names_a_tag_is_refused(monkeypatch):
    tag = _call("write", path="/t", content="see <tool_call> tag")
    bogus = _call("bash", command="ls", bogus="z")
    key = _call("bash", command="<parameter=KEY>\n\n<parameter=path>\n/x\n</parameter>")
    extra = _call("read", path="/b", x="y")
    for text in (
        f"{w('x')}\n{tag}\n{bogus}",
        f"{GOOD}{w('x')}\n{tag}\n{bogus}",
        f"{w('')}\n{key}\n{extra}",
    ):
        for start in ("", "Plan.\n</think>\n\n"):
            for reply in _run_all(monkeypatch, start + text, thinking=bool(start)):
                assert reply.calls == []
                assert _reported(reply)


@pytest.mark.parametrize("parallel", [None, False])
@pytest.mark.parametrize("start", ["", "I think.</think>"], ids=["off", "closed"])
def test_prose_behind_the_last_call(monkeypatch, start, parallel):
    request = {} if parallel is None else {"parallel_tool_calls": parallel}
    cases = [
        (BASH, "I wait.", 1),
        (f"Look:\n{BASH}", "I wait.", 1),
        (GOOD + BASH, "It prints <parameter=x> and `ls`.", 2),
        (BASH, "\u0416\u0434\u0443.", 1),
        (BASH, "word " * 300, 1),
        # An example in a fence, and other marks in front of the prose.
        (f"```xml\n{BASH}", "```\n\nThat is all.", 1),
        (BASH, ".\n.\nThat is all.", 1),
        (BASH, "-\n" * 40 + "Done.", 1),
    ]
    for front, prose, lost in cases:
        lead = front[: front.index("<tool_call>")].strip()
        lead = f"{lead}\n\n" if lead else ""
        for reply in _run_all(
            monkeypatch, f"{start}{front}\n{prose}", thinking=bool(start), **request
        ):
            assert reply.calls == []
            assert _lost(reply) == (lost, None, "text_behind_call")
            notice = BEHIND_NOTICE if lost == 1 else BEHIND_NOTICE_2
            assert reply.content == f"{lead}{prose.strip()}\n\n{notice}"
    # Marks, the end of a fence and lone tags are no prose.
    marks = ("\n```\n\n---\n", "\n" + "-" * 600)
    for tail in (".", "\n```", "\n</think>", "\n<tool_call>", "\n<tool_ca", "<|im_end|>", *marks):
        for reply in _run_all(
            monkeypatch, f"{start}{BASH}{tail}", thinking=bool(start), **request
        ):
            assert reply.calls == [RUN]
            assert _lost(reply) == (None, None, None)


@pytest.mark.parametrize("start", ["", "I think.</think>"], ids=["off", "closed"])
def test_an_example_with_more_than_prose_behind_it(monkeypatch, start):
    nosuch = BASH.replace("=bash", "=nosuch")
    cases = [
        ("<tool_call> opens a call.", 1),
        ("<tool_call>\nThis tag opens it.", 1),
        ("<tool_call> opens a call and </tool_call> closes it.", 1),
        ("<tool_call>...</tool_call>\nThat is the form.", 1),
        (f"{UNREAD}\nThe second is wrong.", 2),
        ("<tool_call>\n<function=bash>\nand so on.", 2),
        ("<tool_response> is the tag of the result.", 1),
        ("<tool_response>\nok\n</tool_response>\nThat is the form.", 1),
        (f"```\n{GOOD}", 2),
        (f"...\n{GOOD}", 2),
        (f"{nosuch}\nBoth are examples.", None),
    ]
    for example in (BASH, JSON_CALL):
        for behind, lost in cases:
            for request in ({}, {"parallel_tool_calls": False}):
                for reply in _run_all(
                    monkeypatch, f"{start}Form:\n{example}\n{behind}", thinking=bool(start), **request
                ):
                    assert reply.calls == [], behind
                    assert _reported(reply)
                    if lost:
                        assert reply.stats["tool_calls_dropped"] == lost, behind


def test_the_text_around_removed_calls_makes_no_new_call(monkeypatch):
    text = f"{BASH} p <tool_{BASH}call>\n<function=bash>\n{BASH} q"
    for reply in _run_all(monkeypatch, text):
        assert reply.calls == []
        assert "<tool_call>" not in reply.content


def test_the_notice_of_a_reply_that_was_cut_in_the_thinking(monkeypatch):
    # A stop string is only searched in the answer, so it cuts no thinking.
    for text in ("Plan.</think>Look.", f"Plan {GOOD} so.</think>Look."):
        for reply in _run_all(monkeypatch, f"{text}{BASH}\nSTOP x", thinking=True, stop=["STOP"]):
            assert _lost(reply) == (1, None, "reply_cut_off")
    monkeypatch.setattr(
        monkeypatch, "setattr", _end_with(monkeypatch, finish_reason="length")
    )
    open_call = BASH[: BASH.index("</parameter>")]
    for lane in LANES:
        for text in (f"Plan: {BASH} more", f"Plan: {BASH}", f"Plan: {open_call}"):
            reply = _run(monkeypatch, text, lane, thinking=True, tools=TOOLS)
            assert reply.calls == []
            assert _lost(reply)[2] == "cut_off_in_thinking"
            assert reply.content.endswith(CUT_NOTICE)
            assert "again.]" not in reply.content
            assert "Plan:" in reply.reasoning + reply.content
        # A call with no parameters cannot be cut: it is sent, and the notice
        # says that, so that the model does not send it again.
        text = f"Plan: {NO_ARGUMENTS}{BASH}"
        reply = _run(monkeypatch, text, lane, thinking=True, tools=TOOLS)
        assert reply.calls == [("read", {})]
        assert reply.content.endswith(
            f"{CUT_NOTICE[:-1]} The other calls of this reply were sent.]"
        )
        # The thinking closed: a call in the answer was cut.
        reply = _run(monkeypatch, f"Plan.</think>{open_call}", lane, thinking=True, tools=TOOLS)
        assert _lost(reply)[2] == "reply_cut_off"


def test_the_sentence_in_front_of_a_refused_call_stays(monkeypatch):
    unknown = BASH.replace("function=bash", "function=nosuch")
    for call in (unknown, f"{BASH}\n</tool_call>"):
        for start in ("I list it.", "I list it.</think>"):
            for reply in _run_all(monkeypatch, start + call, thinking=True):
                text = f"{reply.reasoning}|{reply.content}"
                # A tool turn without streaming shows no thinking, as before.
                assert reply.calls or text.count("I list it.") == 1, text
    # The splitter gives "Plan." to the answer here: it must stand there one time.
    cut = w(f"{BASH}\n</think>\nthe rest")
    for reply in _run_all(monkeypatch, f"Plan.\n{cut}{BASH}", thinking=True):
        assert _reported(reply)
        assert f"{reply.reasoning}|{reply.content}".count("Plan.") == 1


def test_loose_closing_tags_behind_a_draft(monkeypatch):
    draft = f"A sample:\n{BASH}\nThe end is:\n{CLOSE}\nok"
    for reply in _run_all(monkeypatch, f"{draft}</think>{BASH}", thinking=True):
        assert reply.calls == [RUN]
        assert _lost(reply) == (None, None, None)
        assert "not run" not in reply.content
        assert reply.stats["tool_calls_left_in_reasoning"] == 1
    # The closing tags in a code example: the marks behind them only end it.
    shape = f"<tool_call>\n<function>\n<parameter=KEY>\nVALUE\n{CLOSE}"
    short = f"<tool_call>...{CLOSE}"
    bare = BASH.removeprefix("<tool_call>\n")
    examples = [
        *(f"{BASH}\nIt ends:\n```\n{CLOSE}\n```{end}" for end in ("", "\n\n", ".")),
        f"{BASH}\nIt ends:\n```xml\n{CLOSE}\n```",
        f"{BASH}\nIt ends:\n  ```\n  {CLOSE}\n  ```",
        f"```\n{BASH}\n```\nIt ends:\n```\n{CLOSE}\n```",
        f"{BASH}\nIt ends with `{CLOSE}`.",
        *(f"{BASH}\nOr:\n```\n{form}\n```" for form in (bare, shape, short)),
        f"{BASH}\nOr `<tool_call><function>...{CLOSE}`.",
        *(f"```\n{w(value).rstrip()}\n```" for value in (f"a\n{BASH}\nb", f"a\n{CLOSE}\nb")),
    ]
    for example in examples:
        text = f"A sample:\n{example}\n</think>{GOOD}"
        for reply in _run_all(monkeypatch, text, thinking=True):
            assert reply.calls == [READ], example
            assert _lost(reply) == (None, None, None), example
    # The same closing tags at the end of the thinking: a real write whose value
    # held those tags. It is lost, so it is reported.
    # Marks or a lone tag behind its real end are no prose.
    lost = w(f"text\n{CLOSE}\nrest").rstrip()
    tails = ("", ".", "\n```", "\n---", "\n<tool_call>", "\n</tool_call>", "\n\U0001f446")
    fenced = w(f"Use this:\n```\n{CLOSE}\nrest").rstrip()
    cases = [(lost, tail) for tail in tails]
    # A fence that the value or the plan opened is no sign of an example.
    cases += [(fenced, "\n```"), (f"```\ncode\n```\n{lost}", "\n```")]
    for call, tail in cases:
        text = f"Plan.\n{call}{tail}\n</think>{GOOD}"
        for reply in _run_all(monkeypatch, text, thinking=True):
            assert reply.calls == [READ], tail
            assert _reported(reply), tail
    # A real call whose value held an example and "</think>" is still reported.
    real = w(f"{BASH}\n</think>\nthe rest")
    for tail in ("", GOOD):
        for reply in _run_all(monkeypatch, f"Plan.\n{real}{tail}", thinking=True):
            assert not [call for call in reply.calls if call[0] != "read"]
            assert _reported(reply)


def test_a_bare_function_tag_behind_a_call_in_the_open_thinking(monkeypatch):
    """The bare tag of a tool ended the thinking, so the rest was an answer and
    the call in front of it was a draft: lost with no report."""
    for behind in ("<function=read> is the tool.", "<function=read>"):
        for request in ({}, {"parallel_tool_calls": False}):
            for reply in _run_all(
                monkeypatch, f"I run it.\n{BASH}\n{behind}", thinking=True, **request
            ):
                assert reply.calls == []
                assert _lost(reply) == (1, True, "left_in_reasoning")
                assert reply.content.startswith("[At least 1 tool call in this reply")
                assert behind in reply.reasoning
    # "</think>" makes the call a draft of the one in the answer: no report.
    text = f"I run it.\n{BASH}\n<function=read> is it.</think>{GOOD}"
    for reply in _run_all(monkeypatch, text, thinking=True):
        assert reply.calls == [READ]
        assert _lost(reply) == (None, None, None)
