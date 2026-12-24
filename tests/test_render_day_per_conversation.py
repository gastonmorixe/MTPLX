"""The date in MTPLX's contracts belongs to the conversation.

On 2026-12-24 a conversation from the day before got a new date in its system
prompt, and 369,541 of its 371,589 tokens were read again. These tests drive
the real encode paths with a fake clock. ``_restart`` drops everything a
process holds in memory, so only the file beside the SSD cache survives it.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

import mtplx.server.openai as oa
from mtplx.chat_encode_cache import ChatEncodeCache
from mtplx.server.openai import ChatMessage

DAY1 = "December 23, 2026"
DAY2 = "December 24, 2026"
HOUR = 3600.0
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
]


class Tokenizer:
    """ChatML render, one id per character, so ids compare as bytes."""

    chat_template = "chatml"

    def apply_chat_template(
        self, messages, *, tokenize=True, add_generation_prompt=False, **_kwargs
    ):
        text = "".join(
            f"<|im_start|>{m['role']}\n{m.get('content') or ''}<|im_end|>\n"
            for m in messages
        )
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        return self.encode(text) if tokenize else text

    def encode(self, text, **_kwargs):
        return [ord(c) for c in text]

    def decode(self, tokens, **_kwargs):
        return "".join(chr(t) for t in tokens)


@pytest.fixture
def clock(monkeypatch):
    now = {"day": DAY1, "wall": 1_800_000_000.0, "mono": 1000.0}

    def strftime(fmt, *_args):
        return now["day"] if fmt == "%B %d, %Y" else f"raw:{now['day']}"

    monkeypatch.setattr(
        oa,
        "time",
        SimpleNamespace(
            **{
                **{k: getattr(oa.time, k) for k in dir(oa.time) if k[0] != "_"},
                "strftime": strftime,
                "time": lambda: now["wall"],
                "monotonic": lambda: now["mono"],
            }
        ),
    )
    _restart(monkeypatch, None)
    return now


def _restart(monkeypatch, directory):
    monkeypatch.setitem(oa._DATE_LINE_PIN, "day", None)
    monkeypatch.setitem(oa._DATE_LINE_PIN, "last_use_monotonic", None)
    monkeypatch.setattr(oa, "GLOBAL_CHAT_ENCODE_CACHE", ChatEncodeCache(max_entries=8))
    if hasattr(oa, "RenderDayPins"):  # absent on the code before the fix
        monkeypatch.setattr(oa, "RENDER_DAY_PINS", oa.RenderDayPins())
        oa._configure_render_day_pins(
            SimpleNamespace(base_dir=directory) if directory else None
        )


def _next_day(clock, hours=13.0):
    clock["day"] = DAY2
    clock["wall"] += hours * HOUR
    clock["mono"] += hours * HOUR


def _conversation(first="Fix the bug", system="You are an agent."):
    return [
        ChatMessage(role="system", content=system),
        ChatMessage(role="user", content=first),
    ]


def _continued(first="Fix the bug", system="You are an agent."):
    return [
        *_conversation(first, system),
        ChatMessage(role="assistant", content="Done."),
        ChatMessage(role="user", content="Now the tests"),
    ]


def _render(messages, **kwargs):
    ids = oa._encode_messages(
        Tokenizer(), messages, enable_thinking=False, tools=TOOLS, **kwargs
    )
    return "".join(chr(i) for i in ids)


def _stable_part(text):
    """The prompt up to its generation header: what the next turn sends again."""
    return text[: text.rindex("<|im_start|>assistant")]


def test_continued_conversation_keeps_its_bytes_the_next_day(clock):
    first = _render(_conversation())
    assert DAY1 in first
    _next_day(clock)
    assert _render(_continued()).startswith(_stable_part(first))


def test_continued_conversation_keeps_its_bytes_after_a_restart(
    clock, monkeypatch, tmp_path
):
    _restart(monkeypatch, tmp_path)
    first = _render(_conversation())
    _next_day(clock)
    _restart(monkeypatch, tmp_path)
    assert _render(_continued()).startswith(_stable_part(first))


def test_new_conversation_gets_the_new_date_while_an_old_one_is_active(clock):
    _render(_conversation())
    clock["day"] = DAY2
    clock["wall"] += 30.0
    clock["mono"] += 30.0
    assert DAY1 in _render(_continued())
    assert DAY2 in _render(_conversation("Another task"))


def test_same_first_message_the_next_day_is_a_new_conversation(clock):
    """A daily job sends one fixed prompt. Its first request has no assistant
    turn, so it takes today's date and its own next turns keep that date."""
    _render(_conversation())
    _next_day(clock)
    first = _render(_conversation())
    assert DAY2 in first
    assert _render(_continued()).startswith(_stable_part(first))


@pytest.mark.parametrize("gap_hours", [0.0, 13.0])
def test_postcommit_render_matches_the_next_request(clock, monkeypatch, gap_hours):
    monkeypatch.setattr(oa, "_reasoning_history_scoped_active", lambda state: False)
    monkeypatch.setattr(oa, "_reasoning_effort_for_state", lambda *a, **k: None)
    state = SimpleNamespace(
        args=SimpleNamespace(
            strip_assistant_reasoning_history=False, tool_prompt_mode="hybrid"
        ),
        runtime=SimpleNamespace(tokenizer=Tokenizer()),
    )
    first = _render(_conversation())
    _next_day(clock, gap_hours)
    ids, _splice = oa._history_ids_for_postcommit(
        state,
        messages=_conversation(),
        assistant_content="Done.",
        assistant_tool_calls=None,
        thinking_enabled=False,
        tool_specs=TOOLS,
    )
    banked = "".join(chr(i) for i in ids)
    assert banked.startswith(_stable_part(first))
    assert _render(_continued()).startswith(banked)


def test_image_first_message_has_one_identity_before_and_after_flattening(clock):
    parts = [
        {"type": "text", "text": "What is this?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}},
        {"type": "text", "text": "Literal <|image_pad|> text"},
    ]
    raw = [
        ChatMessage(role="system", content="S"),
        ChatMessage(role="user", content=parts),
    ]
    flat, images = oa._vision_extract_and_flatten(raw)
    assert len(images) == 1
    assert oa._conversation_identity(raw) == oa._conversation_identity(flat)


def test_all_three_endpoints_give_one_identity_for_the_same_conversation():
    from mtplx.server import responses as responses_api

    chat = _conversation()
    anthropic = oa._anthropic_to_chat_request(
        oa.AnthropicMessagesRequest(
            model="m",
            max_tokens=8,
            system=[{"type": "text", "text": "You are an agent."}],
            messages=[
                {"role": "user", "content": [{"type": "text", "text": "Fix the bug"}]}
            ],
        )
    ).messages
    converted = responses_api.translate_request(
        responses_api.ResponsesRequest(
            model="m",
            instructions="You are an agent.",
            input=[
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Fix the bug"}],
                }
            ],
        )
    )
    responses = [ChatMessage.model_validate(m) for m in converted.chat["messages"]]
    developer = [ChatMessage(role="developer", content="You are an agent."), chat[1]]
    ids = {
        oa._conversation_identity(messages)
        for messages in (chat, anthropic, responses, developer)
    }
    assert len(ids) == 1 and None not in ids


def test_identity_needs_a_user_message_and_ignores_later_turns():
    assert oa._conversation_identity([]) is None
    assert oa._conversation_identity([ChatMessage(role="system", content="S")]) is None
    assert oa._conversation_identity(_conversation()) == oa._conversation_identity(
        _continued()
    )
    assert oa._conversation_identity(_conversation()) != oa._conversation_identity(
        _conversation(system="You are another agent.")
    )


def test_post_tool_contract_uses_the_conversation_date(clock):
    _render(_conversation())
    _next_day(clock)
    history = [
        *_conversation(),
        ChatMessage(role="assistant", content="", tool_calls=[{"id": "1"}]),
        ChatMessage(role="tool", content="data", tool_call_id="1"),
    ]
    contract = oa._with_mtplx_post_tool_answer_contract(history)[-1].content
    assert DAY1 in contract and DAY2 not in contract


def test_post_tool_boundary_is_found_when_the_pinned_month_is_not_the_current(clock):
    """The boundary marker is cut from the contract text, and its first 48
    characters used to reach into the month name."""
    clock["day"] = "November 30, 2026"
    _render(_conversation())
    clock["day"] = "December 01, 2026"
    clock["wall"] += 13 * HOUR
    clock["mono"] += 13 * HOUR
    # A real post-tool turn ends in a tool result. After a user message the
    # template normalizer would merge the contract into that message.
    history = oa._with_mtplx_post_tool_answer_contract(
        [
            *_conversation(),
            ChatMessage(
                role="assistant",
                content="",
                tool_calls=[
                    {
                        "id": "1",
                        "type": "function",
                        "function": {"name": "read", "arguments": '{"path": "a"}'},
                    }
                ],
            ),
            ChatMessage(role="tool", content="data", tool_call_id="1"),
        ]
    )
    assert "November 30" in history[-1].content
    text = _render(history)
    boundary = oa._trailing_tool_hint_char_boundary(text)
    assert boundary is not None
    assert text[boundary:].startswith("user\nMTPLX post-tool answer turn:")


def test_token_count_reads_the_pin_and_never_moves_it(clock):
    first = _render(_conversation())
    _next_day(clock)
    # A count of the opening messages alone looks like a new conversation.
    assert oa._conversation_render_day(_conversation(), store=False) == DAY2
    assert oa._conversation_render_day(_continued(), store=False) == DAY1
    assert _render(_continued()).startswith(_stable_part(first))


# --- the store ---------------------------------------------------------------


def _file(directory):
    return directory / oa.RenderDayPins.FILENAME


@pytest.mark.parametrize(
    "content",
    [b"", b"{not json", b"\xff\xfe\x00", b"[]", b'{"pins": 3}',
     b'{"pins": {"k": 1, "j": ["d"], "i": [1, "x"], "h": ["d", "x"], "g": ["d", NaN]}}'],
)
def test_corrupt_file_never_fails_a_request_and_is_replaced(
    clock, monkeypatch, tmp_path, content
):
    _file(tmp_path).write_bytes(content)
    _restart(monkeypatch, tmp_path)
    assert DAY1 in _render(_conversation())
    assert len(json.loads(_file(tmp_path).read_text())["pins"]) == 1


def test_unwritable_or_missing_directory_keeps_the_pin_in_memory(
    clock, monkeypatch, tmp_path
):
    _restart(monkeypatch, tmp_path / "missing")
    first = _render(_conversation())
    _next_day(clock)
    assert _render(_continued()).startswith(_stable_part(first))
    assert not (tmp_path / "missing").exists()

    def refuse(*_args, **_kwargs):
        raise PermissionError("read-only")

    _restart(monkeypatch, tmp_path)
    monkeypatch.setattr(os, "replace", refuse)
    assert DAY2 in _render(_conversation("Another task"))
    assert list(tmp_path.iterdir()) == []  # no temporary file stays behind


def test_file_holds_no_prompt_text(clock, monkeypatch, tmp_path):
    _restart(monkeypatch, tmp_path)
    _render(_conversation("secret words"))
    text = _file(tmp_path).read_text()
    assert "secret" not in text and "agent" not in text
    ((key, (day, last_use)),) = json.loads(text)["pins"].items()
    assert len(key) == 32 and day == DAY1 and last_use == clock["wall"]


def test_file_is_not_written_on_each_request(clock, monkeypatch, tmp_path):
    _restart(monkeypatch, tmp_path)
    writes = []
    real = os.replace
    monkeypatch.setattr(os, "replace", lambda *a: (writes.append(1), real(*a)))
    _render(_conversation())
    for _ in range(20):
        clock["wall"] += 60.0
        _render(_continued())
    assert len(writes) == 1
    clock["wall"] += HOUR
    _render(_continued())
    assert len(writes) == 2  # the last use on disk is at most an hour old


def test_pin_expires_48_hours_after_its_last_use(clock, monkeypatch, tmp_path):
    _restart(monkeypatch, tmp_path)
    _render(_conversation())
    _next_day(clock, 47.0)
    assert DAY1 in _render(_continued())
    clock["wall"] += 47 * HOUR
    assert DAY1 in _render(_continued())
    clock["wall"] += 49 * HOUR
    assert DAY2 in _render(_continued())
    _restart(monkeypatch, tmp_path)
    assert DAY2 in _render(_continued())


def test_pins_are_bounded_and_the_least_recently_used_goes_first(tmp_path):
    pins = oa.RenderDayPins(max_entries=3)
    pins.configure(tmp_path)
    for index, key in enumerate("abc"):
        pins.day(key, today=DAY1, now=100.0 + index)
    pins.day("a", today=DAY2, now=110.0)
    pins.day("d", today=DAY2, now=111.0)
    assert pins.day("a", today=DAY2, now=112.0) == DAY1
    assert pins.day("b", today=DAY2, now=113.0) == DAY2
    assert len(json.loads(_file(tmp_path).read_text())["pins"]) == 3


def test_two_servers_share_a_directory(tmp_path):
    one, two = oa.RenderDayPins(), oa.RenderDayPins()
    one.configure(tmp_path)
    two.configure(tmp_path)
    one.day("a", today=DAY1, now=100.0)
    two.day("b", today=DAY1, now=101.0)
    # Neither write lost the other's pin, and each server finds a pin that the
    # other one made after both had started.
    assert set(json.loads(_file(tmp_path).read_text())["pins"]) == {"a", "b"}
    assert one.day("b", today=DAY2, now=102.0) == DAY1
    assert two.day("a", today=DAY2, now=103.0) == DAY1
