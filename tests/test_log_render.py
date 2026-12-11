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


# Phase 6 (log polish): tool line, finish word, warmup and replay lines

TOOL_LIVE = {
    "event": "mtplx_tool_calls",
    "parser_source": "streaming_translator",
    "status": "success",
    "calls": 8,
    "names": ["WebSearch"] * 8,
    "constrained": "tool_call_strict",
    "tool_call_format": "qwen_xml",
    "finish_reason": "tool_calls",
}

TOOL_NONE = {
    "event": "mtplx_tool_calls",
    "parser_source": "none",
    "status": "no_tool",
    "calls": 0,
    "names": [],
    "constrained": "tool_call_strict",
    "tool_call_format": "qwen_xml",
    "finish_reason": "stop",
}

WARMUP = {
    "state": "done",
    "elapsed_s": 4.267,
    "resubmits": 0,
    "steps": [
        {"kind": "gqa_packed_pipelines", "state": "skipped", "elapsed_s": 0.0},
        {"kind": "ladder", "context": 512, "state": "ok", "elapsed_s": 0.848, "tok_s": 48.28},
        {"kind": "ladder", "context": 2560, "state": "ok", "elapsed_s": 2.61, "tok_s": 72.86},
    ],
}


@pytest.mark.parametrize("status", ["no_tool", "none", "no_tool_calls", None])
def test_no_call_tool_line_is_hidden(status):
    assert _plain({**TOOL_NONE, "status": status}) == ""


def test_no_call_tool_event_prints_nothing_in_pretty(monkeypatch, capsys):
    assert _emit(monkeypatch, capsys, "pretty", TOOL_NONE) == ""


def test_no_call_tool_event_json_unchanged(monkeypatch, capsys):
    out = _emit(monkeypatch, capsys, "json", TOOL_NONE)
    assert out == json.dumps(TOOL_NONE, ensure_ascii=False) + "\n"


def test_failed_parse_stays_visible_in_red():
    payload = {
        **TOOL_NONE,
        "parser_source": "qwen3_coder",
        "status": "malformed_as_content",
    }
    assert _plain(payload) == (
        "    → stop no call · qwen3_coder · malformed_as_content · strict qwen_xml"
    )
    colored = log_render.render_event(payload, color=True)
    assert "\x1b[31mmalformed_as_content\x1b[0m" in colored
    assert "\x1b[33mno call\x1b[0m" in colored


def test_repeated_names_collapse_in_first_seen_order():
    assert _plain(TOOL_LIVE) == (
        "    → tool_calls WebSearch ×8 · streaming · success · strict qwen_xml"
    )
    mixed = {**TOOL_LIVE, "calls": 6, "names": ["Fetch", "WebSearch", "Fetch"] + ["WebSearch"] * 3}
    assert _plain(mixed).startswith("    → tool_calls Fetch ×2, WebSearch ×4 · ")
    order = {**TOOL_LIVE, "calls": 5, "names": ["Fetch"] + ["WebSearch"] * 4}
    assert "Fetch, WebSearch ×4 ·" in _plain(order)


def test_parser_source_short_name():
    assert "streaming_translator" not in _plain(TOOL_LIVE)
    assert " · streaming · " in _plain(TOOL_LIVE)


def _narrow(monkeypatch, columns):
    class _Cols:
        lines = 24

    _Cols.columns = columns
    monkeypatch.setattr(log_render.shutil, "get_terminal_size", lambda *_: _Cols())


def test_tool_line_never_cuts_a_name_mid_word(monkeypatch):
    names = [f"Tool{i}Name" for i in range(12)]
    payload = {**TOOL_LIVE, "calls": 12, "names": names}
    for columns in (40, 50, 60, 80, 100):
        _narrow(monkeypatch, columns)
        line = _plain(payload)
        assert len(line) <= columns
        segments = line.removeprefix("    → tool_calls ").split(" · ")
        listed = segments[0].split(" +")[0].split(", ")
        # every listed name is whole, and the rest is counted
        assert all(name in names for name in listed)
        assert segments[0] == ", ".join(names) or segments[0].endswith(
            f" +{len(names) - len(listed)} more"
        )
        # only the final segment may carry a cut mark
        assert all("…" not in seg for seg in segments[:-1])


def test_tool_line_cuts_only_the_final_segment(monkeypatch):
    _narrow(monkeypatch, 60)
    payload = {**TOOL_LIVE, "calls": 1, "names": ["WebSearch"]}
    line = _plain(payload)
    assert len(line) <= 60
    assert line.startswith("    → tool_calls WebSearch · streaming · success")


def test_tool_line_without_finish_keeps_old_head():
    assert _plain(TOOL).startswith("    tool Bash, WebSearch · ")


def test_finish_word_held_on_a_tool_turn():
    line = _plain({**GEN_OK, "has_tools": True}).split("\n")[1]
    assert line == "  ✓ 6630 → 93 tok  73.8 tok/s  1.53 s"


def test_finish_word_shown_without_tools():
    line = _plain({**GEN_OK, "has_tools": False}).split("\n")[1]
    assert line.endswith("  stop")


@pytest.mark.parametrize(
    ("finish", "shown"),
    [("length", "length (max 16384)"), ("error", "error"), ("tool_calls", "tool_calls")],
)
def test_non_stop_finish_always_shown_on_tool_turn(finish, shown):
    line = _plain({**GEN_OK, "has_tools": True, "finish_reason": finish}).split("\n")[1]
    assert line.endswith(shown)


def test_generation_json_keeps_has_tools_key(monkeypatch, capsys):
    payload = {**GEN_OK, "has_tools": True}
    out = _emit(monkeypatch, capsys, "json", payload)
    assert out == json.dumps(payload, ensure_ascii=False) + "\n"


def test_tool_turn_sequence(monkeypatch, capsys):
    monkeypatch.setenv(log_render.LOG_FORMAT_ENV, "pretty")
    log_render.reset_log_format_cache()
    gen = {**GEN_CONSTRAINED, "finish_reason": "stop", "has_tools": True}
    for payload in (gen, TOOL_LIVE, {**gen, "text_preview": "Hi"}, TOOL_NONE):
        server._emit_request_event(payload)
    out = capsys.readouterr().out
    assert "\n\n\n" not in out
    first, second = out.strip("\n").split("\n\n")
    assert first.split("\n")[-1] == (
        "    → tool_calls WebSearch ×8 · streaming · success · strict qwen_xml"
    )
    assert second.split("\n")[-1] == '    "Hi"'
    assert "stop" not in out


def test_background_warmup_line():
    assert log_render.render_background_warmup(WARMUP, color=False) == (
        "\n  · warmup done 4.3 s · ladder 512 48.3 tok/s · 2560 72.9 tok/s · 1 skipped"
    )
    colored = log_render.render_background_warmup(WARMUP, color=True)
    assert _ANSI.sub("", colored) == log_render.render_background_warmup(WARMUP, color=False)
    assert "\x1b[2m" in colored


def test_background_warmup_abandoned_is_yellow():
    summary = {**WARMUP, "state": "abandoned_busy", "resubmits": 2}
    text = log_render.render_background_warmup(summary, color=True)
    assert "\x1b[33mwarmup abandoned_busy 4.3 s" in text
    assert "2 resubmits" in text


def test_background_warmup_print(monkeypatch, capsys):
    for fmt in ("json", "auto"):
        monkeypatch.setenv(log_render.LOG_FORMAT_ENV, fmt)
        log_render.reset_log_format_cache()
        server._print_background_warmup_summary(WARMUP)
        assert capsys.readouterr().out == (
            "[mtplx] background warmup " + json.dumps(WARMUP, ensure_ascii=False) + "\n"
        )
    monkeypatch.setenv(log_render.LOG_FORMAT_ENV, "pretty")
    log_render.reset_log_format_cache()
    server._print_background_warmup_summary(WARMUP)
    assert capsys.readouterr().out == (
        log_render.render_background_warmup(WARMUP, color=False) + "\n"
    )


def test_replay_installed_line():
    assert log_render.render_replay_installed(
        "staged_sidecar", "host_ledger", "stock", color=False
    ) == "\n  · qwen4 verify replay installed (staged_sidecar, host_ledger, kv_gather=stock)"


_RECEIPT = {
    "aux_route": "staged_sidecar",
    "aux_inputs": "host_ledger",
    "boundary": "both",
    "donate": True,
    "kv_gather": "stock",
    "positions": "text",
}


def test_replay_receipt_pretty_prints_once(monkeypatch, capsys):
    from mtplx import graphbank

    monkeypatch.setattr(graphbank, "_FIXED_M4_INSTALL_RECEIPTS", 0)
    monkeypatch.setenv(log_render.LOG_FORMAT_ENV, "pretty")
    log_render.reset_log_format_cache()
    for _ in range(5):
        graphbank._print_fixed_m4_install_receipt(**_RECEIPT)
    assert capsys.readouterr().out == (
        "\n  · qwen4 verify replay installed (staged_sidecar, host_ledger, kv_gather=stock)\n"
    )


def test_replay_receipt_json_unchanged(monkeypatch, capsys):
    from mtplx import graphbank

    monkeypatch.setattr(graphbank, "_FIXED_M4_INSTALL_RECEIPTS", 0)
    monkeypatch.setenv(log_render.LOG_FORMAT_ENV, "json")
    log_render.reset_log_format_cache()
    for _ in range(5):
        graphbank._print_fixed_m4_install_receipt(**_RECEIPT)
    line = (
        "[qwen4-fixed-M4-verify] replay installed: aux=staged_sidecar "
        "inputs=host_ledger boundary=both donate=True kv_gather=stock positions=text\n"
    )
    assert capsys.readouterr().out == line * 3
