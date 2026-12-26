"""Tests for full opt-in request/response screen logging (mtplx/server/log_io.py)."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from mtplx import cli as mtplx_cli
from mtplx.server import log_io, log_render
from mtplx.server import openai as server

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(log_io.LOG_IO_ENV, raising=False)
    monkeypatch.delenv(log_render.LOG_FORMAT_ENV, raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    log_io.reset_log_io_cache()
    log_render.reset_log_format_cache()
    yield
    log_io.reset_log_io_cache()
    log_render.reset_log_format_cache()


def _fake_request(
    *,
    method: str = "POST",
    path: str = "/v1/chat/completions",
    peer_ip: str = "127.0.0.1",
    headers: dict[str, str] | None = None,
):
    return SimpleNamespace(
        method=method,
        url=SimpleNamespace(path=path, query=""),
        client=SimpleNamespace(host=peer_ip, port=54321),
        headers=headers or {},
    )


def test_default_is_off_and_emits_nothing():
    assert log_io.log_io_mode() == "off"
    assert not log_io.log_io_enabled()
    seen: list[str] = []
    log_io.emit_request(request_id="chatcmpl-1", messages=[], printer=seen.append)
    log_io.emit_response(request_id="chatcmpl-1", content="hi", printer=seen.append)
    assert seen == []


def test_env_and_programmatic_modes(monkeypatch):
    monkeypatch.setenv(log_io.LOG_IO_ENV, "1")
    assert log_io.log_io_mode() == "pretty"
    assert log_io.pretty_enabled()

    monkeypatch.setenv(log_io.LOG_IO_ENV, "verbose")
    assert log_io.log_io_mode() == "verbose"
    assert log_io.verbose_enabled()

    monkeypatch.setenv(log_io.LOG_IO_ENV, "json")
    assert log_io.log_io_mode() == "json"
    assert log_io.json_enabled()
    assert not log_io.pretty_enabled()

    monkeypatch.delenv(log_io.LOG_IO_ENV)
    log_io.enable_log_io("pretty")
    assert log_io.log_io_mode() == "pretty"


def test_http_meta_extracts_source_and_redacts_secrets():
    req = _fake_request(
        path="/v1/responses",
        peer_ip="127.0.0.1",
        headers={
            "host": "llm.example.com",
            "cf-connecting-ip": "203.0.113.42",
            "cf-ipcountry": "US",
            "user-agent": "OpenAI/Python 1.65.0",
            "x-title": "Desktop Agent",
            "origin": "https://app.example.com",
            "authorization": "Bearer sk-super-secret-value-999",
            "x-api-key": "another-secret-token",
            "cookie": "session=secret-cookie",
            "content-length": "253952",
        },
    )
    meta = log_io.extract_http_meta(req)
    assert meta["client_ip"] == "203.0.113.42"
    assert meta["peer_ip"] == "127.0.0.1"
    assert meta["country"] == "US"
    assert meta["host"] == "llm.example.com"
    assert meta["auth"] == "bearer"
    assert "authorization" not in meta["headers"]
    assert "x-api-key" not in meta["headers"]
    assert "cookie" not in meta["headers"]

    rendered = log_io.render_request(
        request_id="chatcmpl-abcdef1234567890",
        http_meta=meta,
        session_id="ses_42",
        requested_model="qwen4",
        served_model="mtplx-qwen4",
        stream=True,
        prompt_tokens=2325,
        params={"temp": 1.0, "top_p": 0.95, "thinking": True},
        messages=[{"role": "user", "content": "Hello"}],
        verbose=True,
        color=False,
    )
    assert "203.0.113.42 (via 127.0.0.1) [US]" in rendered
    assert "host llm.example.com" in rendered
    assert "Desktop Agent" in rendered
    assert "auth bearer" in rendered
    assert "sk-super-secret-value-999" not in rendered
    assert "another-secret-token" not in rendered
    assert "secret-cookie" not in rendered
    assert "POST /v1/responses" in rendered
    assert "model qwen4 → mtplx-qwen4" in rendered
    assert "248.0 KB" in rendered


def test_vision_base64_images_are_summarized_not_dumped():
    fake_b64 = "A" * 40000
    messages = [
        {"role": "system", "content": "Be brief."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is on my screen?"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{fake_b64}",
                        "detail": "high",
                    },
                },
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": fake_b64,
                    },
                },
            ],
        },
    ]
    rendered = log_io.render_request(
        request_id="chatcmpl-vis1",
        messages=messages,
        color=False,
    )
    assert "What is on my screen?" in rendered
    assert "[image · image/png · 29.3 KB · detail high]" in rendered
    assert "[image · image/jpeg · 29.3 KB]" in rendered
    assert "AAAAAAAAAA" not in rendered


def test_render_response_with_reasoning_answer_and_tool_calls():
    rendered = log_io.render_response(
        request_id="chatcmpl-1234567890abcdef",
        finish_reason="tool_calls",
        prompt_tokens=2504,
        completion_tokens=382,
        cached_tokens=2100,
        tok_s=73.6,
        ttft_s=0.42,
        elapsed_s=8.01,
        lane="solo",
        parser_source="qwen_xml",
        parser_status="parsed",
        constrained="qwen_xml",
        reasoning="Line one of thinking.\nLine two of thinking.",
        content="Running desktop action now.",
        tool_calls=[
            {
                "id": "call_01",
                "type": "function",
                "function": {
                    "name": "desktop",
                    "arguments": '{"steps":[{"action":"click","x":100}]}',
                },
            }
        ],
        color=False,
    )
    assert "✓ resp" in rendered
    assert "2504 → 382 tok (2100 cached)" in rendered
    assert "73.6 tok/s" in rendered
    assert "ttft 420 ms" in rendered
    assert "8.01 s" in rendered
    assert "Line one of thinking." in rendered
    assert "Line two of thinking." in rendered
    assert "Running desktop action now." in rendered
    assert "desktop · call_01" in rendered
    assert '"action": "click"' in rendered


def test_terminal_escape_sequences_are_neutralized():
    rendered = log_io.render_response(
        request_id="chatcmpl-esc",
        content="safe \x1b[31minjected\x1b[0m line\nsecond",
        color=False,
    )
    assert "\x1b[" not in rendered
    assert "\\x1b[31minjected" in rendered
    assert "second" in rendered


def test_json_mode_emits_valid_redacted_jsonl(monkeypatch):
    monkeypatch.setenv(log_io.LOG_IO_ENV, "json")
    out: list[str] = []
    req = _fake_request(
        headers={"authorization": "Bearer top-secret", "user-agent": "curl/8.7"}
    )
    log_io.emit_request(
        request_id="chatcmpl-json1",
        http_meta=log_io.extract_http_meta(req),
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "ping"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + "B" * 4000},
                    },
                ],
            }
        ],
        printer=out.append,
    )
    log_io.emit_response(
        request_id="chatcmpl-json1",
        finish_reason="stop",
        prompt_tokens=10,
        completion_tokens=4,
        content="pong",
        printer=out.append,
    )
    assert len(out) == 2
    req_obj = json.loads(out[0])
    resp_obj = json.loads(out[1])
    assert req_obj["event"] == "mtplx_io_request"
    assert "top-secret" not in out[0]
    assert "BBBBBBBBBB" not in out[0]
    assert resp_obj["event"] == "mtplx_io_response"
    assert resp_obj["content"] == "pong"


def test_pretty_log_io_suppresses_redundant_short_summary_only_in_pretty_mode(
    monkeypatch,
):
    printed: list[str] = []
    monkeypatch.setattr(server, "_safe_stdout_print", lambda *a, **kw: printed.append(" ".join(map(str, a))) or True)
    monkeypatch.setenv(log_render.LOG_FORMAT_ENV, "pretty")
    monkeypatch.setenv(log_io.LOG_IO_ENV, "1")
    log_render.reset_log_format_cache()

    server._emit_request_event({"event": "mtplx_openai_generation", "prompt_tokens": 10, "completion_tokens": 5})
    server._emit_request_event({"event": "mtplx_tool_calls", "calls": 1, "names": ["bash"]})
    assert printed == []

    # JSON log format must NEVER be suppressed (daemon/app parsers rely on it).
    monkeypatch.setenv(log_render.LOG_FORMAT_ENV, "json")
    log_render.reset_log_format_cache()
    server._emit_request_event({"event": "mtplx_openai_generation", "prompt_tokens": 10, "completion_tokens": 5})
    assert len(printed) == 1
    assert json.loads(printed[0])["event"] == "mtplx_openai_generation"


def test_cli_parses_log_io_flag():
    ns_bare = server.parse_args(["--log-io"])
    assert ns_bare.log_io == "pretty"

    ns_verbose = server.parse_args(["--log-io", "verbose"])
    assert ns_verbose.log_io == "verbose"

    parser = mtplx_cli.build_parser()
    cli_bare = parser.parse_args(["serve", "--log-io"])
    assert cli_bare.log_io == "pretty"

    cli_json = parser.parse_args(["serve", "--log-io", "json"])
    assert cli_json.log_io == "json"


@pytest.mark.parametrize("parallel", [None, False])
def test_logged_reply_is_the_sent_reply(monkeypatch, parallel):
    import test_native_tool_turn as turn
    from test_stream_tool_calls_not_lost import LANES, _run

    cases = [
        (turn.GOOD + turn.BASH, {}),
        (turn.GOOD + turn.UNREAD, {}),
        (f"Text.\n\n{turn.UNREAD}", {}),
        (f"{turn.NO_ARGUMENTS}{turn.BASH}\nSTOP x", {"stop": ["STOP"]}),
    ]
    monkeypatch.setenv(log_io.LOG_IO_ENV, "json")
    for text, options in cases:
        if parallel is False:
            options = {**options, "parallel_tool_calls": False}
        for lane in LANES:
            rows: list[dict] = []

            def capture(*values, **_kwargs):
                if str(values[0]).startswith('{"event": "mtplx_io_response"'):
                    rows.append(json.loads(values[0]))
                return True

            with monkeypatch.context() as patch:
                patch.setattr(server, "_safe_stdout_print", capture)
                reply = _run(patch, text, lane, tools=turn.TOOLS, **options)
            assert len(rows) == 1
            logged = [
                (c["function"]["name"], json.loads(c["function"]["arguments"]))
                for c in rows[0]["tool_calls"] or []
            ]
            assert logged == reply.calls, (lane, text)
            assert (rows[0]["content"] or "") == reply.content
            assert rows[0]["finish_reason"] == reply.finish


def test_secrets_in_a_url_or_a_jwt_header_are_not_printed():
    request = _fake_request(
        headers={
            "referer": "http://h/x?mtplx_api_key=sk-one",
            "cf-access-jwt-assertion": "jwt-two",
        }
    )
    request.url.query = "a=1&mtplx_api_key=sk-three"
    text = log_io.render_request(
        request_id="x",
        http_meta=log_io.extract_http_meta(request),
        messages=[],
        verbose=True,
    )
    assert "a=1" in text
    for secret in ("sk-one", "jwt-two", "sk-three"):
        assert secret not in text
