"""Pretty server log rendering (mtplx/server/log_render.py).

JSON mode must keep the old stdout lines byte for byte: the app's daemon log,
scripts and tests read them. Pretty mode is for a person at a terminal.
"""

from __future__ import annotations

import io
import json
import re

import pytest

from mtplx.server import log_render
from mtplx.server import openai as server

_ANSI = re.compile(r"\x1b\[[0-9;]*m")

GEN_OK = {
    "event": "mtplx_openai_generation",
    "prompt_tokens": 6630,
    "completion_tokens": 93,
    "max_tokens": 16384,
    "effective_max_tokens": 16384,
    "finish_reason": "stop",
    "elapsed_s": 1.52914,
    "tok_s": 73.753772,
    "end_to_end_tok_s": 60.818488,
    "seed": 1734624127,
    "attempts": 1,
    "blank_retries": 0,
    "text_preview": "<tool_call>\n<function=Bash>\n<parameter=command>\nrex session "
    "rename search-latest-news 2>&1 | head -5\n</parameter>\n<param",
}

GEN_CONSTRAINED = {
    **GEN_OK,
    "finish_reason": "tool_calls",
    "constrained": "tool_call_strict",
    "tool_call_format": "qwen_xml",
    "constraint_masked_steps": 93,
    "constraint_mask_ms": 0.412,
    "constraint_completed": True,
}

TOOL = {
    "event": "mtplx_tool_calls",
    "parser_source": "qwen3_coder",
    "status": "success",
    "calls": 2,
    "names": ["Bash", "WebSearch"],
    "constrained": "tool_call_strict",
    "tool_call_format": "qwen_xml",
}

GEN_ERROR = {
    "event": "mtplx_openai_generation",
    "request_id": "chatcmpl-1",
    "mode": "mtp",
    "prompt_tokens": 123,
    "completion_tokens": 4,
    "finish_reason": "error",
    "error_kind": "engine_error",
    "error_status": 500,
    "error_detail": "midstream failure\nsecond line",
    "elapsed_s": 0.1,
}

GEN_RETRY = {**GEN_OK, "attempts": 2, "blank_retries": 1, "text_preview": "Hello"}

CACHE = {
    "event": "mtplx_ssd_session_cache_reconcile",
    "dir": "/Users/tommy/.mtplx/session-bank",
    "files_deleted": 0,
    "dirs_deleted": 0,
    "disk_bytes_deleted": 0,
    "elapsed_s": 16.906,
    "entries": 70,
    "disk_bytes": 34888220672,
    "max_bytes": 34359738368,
    "interrupted": False,
}


class _Stream(io.StringIO):
    def __init__(self, tty: bool):
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch):
    monkeypatch.delenv(log_render.LOG_FORMAT_ENV, raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(log_render.shutil, "get_terminal_size", lambda *_: _Size())
    log_render.reset_log_format_cache()
    yield
    log_render.reset_log_format_cache()


class _Size:
    columns = 120
    lines = 24


def _plain(payload):
    return log_render.render_event(payload, color=False)


# render_event: layout


def test_ok_block_first_line_and_preview():
    text = _plain(GEN_OK)
    lines = text.split("\n")
    assert lines[0] == ""
    assert lines[1] == "  ✓ 6630 → 93 tok  73.8 tok/s  1.53 s  stop"
    assert lines[2].startswith('    "<tool_call>⏎<function=Bash>⏎')
    assert lines[2].endswith('…"')
    assert len(lines) == 3


def test_constrained_block_has_grammar_line():
    lines = _plain(GEN_CONSTRAINED).split("\n")
    assert lines[1].endswith("tool_calls")
    assert lines[2] == (
        "    grammar tool_call_strict qwen_xml · 93 masked steps · 0.4 ms · completed"
    )


def test_no_grammar_line_without_constraint():
    assert "grammar" not in _plain(GEN_OK)


def test_tool_event_is_one_line_under_the_block():
    text = _plain(TOOL)
    assert text == (
        "    tool Bash, WebSearch · qwen3_coder · success · strict qwen_xml"
    )


def test_error_block():
    lines = _plain(GEN_ERROR).split("\n")
    assert lines[1].startswith("  ✗ mtp  123 → 4 tok")
    assert lines[1].endswith("error")
    assert "tok/s" not in lines[1]
    assert lines[2] == (
        "    error engine_error · 500 · midstream failure⏎second line"
    )


def test_retry_block():
    lines = _plain(GEN_RETRY).split("\n")
    assert lines[1].startswith("  ↻ ")
    assert lines[1].endswith("attempt 2, 1 blank retry")
    assert lines[2] == '    "Hello"'


def test_length_finish_shows_cap():
    text = _plain({**GEN_OK, "finish_reason": "length"})
    assert "length (max 16384)" in text


def test_lane_hint():
    text = _plain({**GEN_OK, "scheduler_lane": "mtp_batch"})
    assert text.split("\n")[1].startswith("  ✓ mtp_batch  6630 → 93 tok")


def test_session_cache_line():
    assert _plain(CACHE) == (
        "\n  · session cache 70 entries · 34.9 GB / 34.4 GB · 0 deleted · 16.9 s"
    )


def test_preview_cut_to_terminal_width(monkeypatch):
    class _Narrow:
        columns = 50
        lines = 24

    monkeypatch.setattr(log_render.shutil, "get_terminal_size", lambda *_: _Narrow())
    for line in _plain(GEN_OK).split("\n"):
        assert len(line) <= 50


def test_preview_escapes_control_chars():
    text = _plain({**GEN_OK, "text_preview": "a\x1b[31mb"})
    assert "\x1b" not in text
    assert "\\x1b" in text


def test_unknown_event_is_none():
    assert log_render.render_event({"event": "other"}, color=False) is None
    assert log_render.render_event({"no": "event"}, color=True) is None


# blank-line rules


def test_blank_line_rules():
    for payload in (GEN_OK, GEN_CONSTRAINED, GEN_ERROR, GEN_RETRY, CACHE):
        text = _plain(payload)
        assert text.startswith("\n")
        assert not text.startswith("\n\n")
        assert not text.endswith("\n")
        assert "\n\n" not in text
    # the tool line follows its request block with no blank line
    assert not _plain(TOOL).startswith("\n")


# colors


def test_no_ansi_without_color():
    for payload in (GEN_OK, GEN_CONSTRAINED, TOOL, GEN_ERROR, GEN_RETRY, CACHE):
        assert not _ANSI.search(_plain(payload))


def test_ansi_with_color():
    ok = log_render.render_event(GEN_OK, color=True)
    assert "\x1b[32m✓\x1b[0m" in ok
    assert "\x1b[31m✗\x1b[0m" in log_render.render_event(GEN_ERROR, color=True)
    assert "\x1b[33m↻\x1b[0m" in log_render.render_event(GEN_RETRY, color=True)
    # stripping colors gives the plain text
    for payload in (GEN_OK, GEN_CONSTRAINED, TOOL, GEN_ERROR, GEN_RETRY, CACHE):
        colored = log_render.render_event(payload, color=True)
        assert _ANSI.sub("", colored) == _plain(payload)


# format resolution


def test_auto_is_json_when_not_a_tty(monkeypatch):
    monkeypatch.setattr(log_render.sys, "stdout", _Stream(tty=False))
    assert log_render.log_format() == "json"
    assert log_render.color_enabled() is False


def test_auto_is_pretty_with_color_on_a_tty(monkeypatch):
    monkeypatch.setattr(log_render.sys, "stdout", _Stream(tty=True))
    assert log_render.log_format() == "pretty"
    assert log_render.color_enabled() is True


def test_no_color_on_a_tty(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr(log_render.sys, "stdout", _Stream(tty=True))
    assert log_render.log_format() == "pretty"
    assert log_render.color_enabled() is False


def test_explicit_json_on_a_tty(monkeypatch):
    monkeypatch.setenv(log_render.LOG_FORMAT_ENV, "json")
    monkeypatch.setattr(log_render.sys, "stdout", _Stream(tty=True))
    assert log_render.log_format() == "json"


def test_explicit_pretty_off_a_tty_has_no_color(monkeypatch):
    monkeypatch.setenv(log_render.LOG_FORMAT_ENV, "pretty")
    monkeypatch.setattr(log_render.sys, "stdout", _Stream(tty=False))
    assert log_render.log_format() == "pretty"
    assert log_render.color_enabled() is False


def test_format_is_cached_until_reset(monkeypatch):
    monkeypatch.setattr(log_render.sys, "stdout", _Stream(tty=False))
    assert log_render.log_format() == "json"
    monkeypatch.setenv(log_render.LOG_FORMAT_ENV, "pretty")
    assert log_render.log_format() == "json"
    log_render.reset_log_format_cache()
    assert log_render.log_format() == "pretty"


# openai._emit_request_event


def _emit(monkeypatch, capsys, fmt, payload, **kwargs):
    monkeypatch.setenv(log_render.LOG_FORMAT_ENV, fmt)
    log_render.reset_log_format_cache()
    server._emit_request_event(payload, **kwargs)
    return capsys.readouterr().out


def test_json_mode_is_byte_identical(monkeypatch, capsys):
    for payload in (GEN_OK, GEN_CONSTRAINED, TOOL, GEN_ERROR):
        out = _emit(monkeypatch, capsys, "json", payload)
        assert out == json.dumps(payload, ensure_ascii=False) + "\n"


def test_session_cache_json_keeps_ascii_escape(monkeypatch, capsys):
    payload = {**CACHE, "dir": "/Users/tömmy/cache"}
    out = _emit(monkeypatch, capsys, "json", payload, ensure_ascii=True)
    assert out == json.dumps(payload) + "\n"
    assert "\\u00f6" in out


def test_auto_mode_under_capture_is_json(monkeypatch, capsys):
    out = _emit(monkeypatch, capsys, "auto", GEN_OK)
    assert out == json.dumps(GEN_OK, ensure_ascii=False) + "\n"


def test_pretty_mode_prints_rendered_block(monkeypatch, capsys):
    out = _emit(monkeypatch, capsys, "pretty", GEN_OK)
    assert out == _plain(GEN_OK) + "\n"


def test_pretty_mode_unknown_event_falls_back_to_json(monkeypatch, capsys):
    payload = {"event": "mtplx_something_new", "x": 1}
    out = _emit(monkeypatch, capsys, "pretty", payload)
    assert out == json.dumps(payload, ensure_ascii=False) + "\n"


def test_pretty_request_sequence_has_single_blank_lines(monkeypatch, capsys):
    monkeypatch.setenv(log_render.LOG_FORMAT_ENV, "pretty")
    log_render.reset_log_format_cache()
    for payload in (GEN_CONSTRAINED, TOOL, GEN_OK, CACHE):
        server._emit_request_event(payload)
    out = capsys.readouterr().out
    assert "\n\n\n" not in out
    blocks = out.strip("\n").split("\n\n")
    assert len(blocks) == 3
    assert blocks[0].split("\n")[-1].startswith("    tool ")
