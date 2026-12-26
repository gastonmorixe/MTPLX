"""Full, human-readable request and response screen logger (opt-in).

Off by default so normal daemon stdout stays unchanged. Turn on with
``--log-io`` or ``MTPLX_LOG_IO``:

* ``off`` / ``0`` / unset (default): inert.
* ``1`` / ``on`` / ``pretty``: minimalistic full request + response blocks on
  stdout, matching ``mtplx/server/log_render.py``'s typography and color rules.
* ``verbose`` / ``all``: same layout plus full tool JSON schemas and all
  non-secret HTTP headers.
* ``json``: structured JSON lines (``mtplx_io_request`` / ``mtplx_io_response``)
  with secrets redacted and inline base64 blobs summarized.

Secrets (``Authorization``, ``x-api-key``, cookies, tokens) are never printed.
Inline base64 images/audio are replaced with compact size placeholders so
vision turns stay readable in a terminal.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from collections.abc import Mapping
from typing import Any

__all__ = [
    "LOG_IO_ENV",
    "color_enabled",
    "emit_request",
    "emit_response",
    "enable_log_io",
    "extract_http_meta",
    "json_enabled",
    "log_io_enabled",
    "log_io_mode",
    "pretty_enabled",
    "render_request",
    "render_response",
    "reset_log_io_cache",
]

LOG_IO_ENV = "MTPLX_LOG_IO"

_OVERRIDE_MODE: str | None = None
_PRINT_LOCK = threading.Lock()

_INDENT = "  "
_DETAIL = "    "
_SEP = " · "
_LABEL_WIDTH = 8

_BOLD = "1"
_DIM = "2"
_RED = "31"
_GREEN = "32"
_YELLOW = "33"
_BLUE = "34"
_MAGENTA = "35"
_CYAN = "36"

_DATA_URI_RE = re.compile(
    r"^data:(?P<mime>[a-zA-Z0-9.+_-]+/[a-zA-Z0-9.+_-]+)(?:;[^,]*)?;base64,(?P<b64>.+)$",
    re.DOTALL,
)
_INLINE_DATA_URI_RE = re.compile(
    r"data:(?P<mime>[a-zA-Z0-9.+_-]+/[a-zA-Z0-9.+_-]+)(?:;[^,\s\"']*)?;base64,(?P<b64>[A-Za-z0-9+/=\s]{256,})"
)

_SECRET_HEADER_PARTS = (
    "authorization",
    "api-key",
    "apikey",
    "cookie",
    "token",
    "secret",
    "password",
    "passwd",
    "credential",
    "jwt",
    "assertion",
)
_SECRET_QUERY_RE = re.compile(
    r"([?&][^=&#\s]*(?:key|token|secret|passw|credential|ticket|auth|sig)[^=&#\s]*=)"
    r"[^&#\s]*",
    re.IGNORECASE,
)

_OFF_VALUES = frozenset({"", "0", "off", "false", "no", "none"})
_PRETTY_VALUES = frozenset({"1", "on", "true", "yes", "pretty"})
_VERBOSE_VALUES = frozenset({"verbose", "full", "all", "2"})


# --------------------------------------------------------------------------
# Mode & color resolution
# --------------------------------------------------------------------------


def enable_log_io(mode: str = "pretty") -> None:
    """Programmatically enable IO logging (used by ``--log-io``)."""
    global _OVERRIDE_MODE
    normalized = _normalize_mode(mode)
    _OVERRIDE_MODE = None if normalized == "off" else normalized


def reset_log_io_cache() -> None:
    """Clear programmatic override (for tests)."""
    global _OVERRIDE_MODE
    _OVERRIDE_MODE = None


def _normalize_mode(raw: str | None) -> str:
    choice = str(raw or "").strip().lower()
    if choice in _OFF_VALUES:
        return "off"
    if choice == "json":
        return "json"
    if choice in _VERBOSE_VALUES:
        return "verbose"
    if choice in _PRETTY_VALUES:
        return "pretty"
    return "pretty"


def log_io_mode() -> str:
    """Return ``'off'``, ``'pretty'``, ``'verbose'``, or ``'json'``."""
    env_raw = os.environ.get(LOG_IO_ENV)
    if env_raw is not None and str(env_raw).strip() != "":
        return _normalize_mode(env_raw)
    if _OVERRIDE_MODE is not None:
        return _OVERRIDE_MODE
    return "off"


def log_io_enabled() -> bool:
    return log_io_mode() != "off"


def pretty_enabled() -> bool:
    return log_io_mode() in {"pretty", "verbose"}


def verbose_enabled() -> bool:
    return log_io_mode() == "verbose"


def json_enabled() -> bool:
    return log_io_mode() == "json"


def _stream_isatty(stream: Any) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, OSError, ValueError):
        return False


def color_enabled(stream: Any = None) -> bool:
    if "NO_COLOR" in os.environ:
        return False
    if str(os.environ.get("FORCE_COLOR", "")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return True
    target = sys.stdout if stream is None else stream
    return _stream_isatty(target)


# --------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------


def _paint(text: str, code: str | None, *, color: bool) -> str:
    if not color or not code or not text:
        return text
    return f"\x1b[{code}m{text}\x1b[0m"


def _sanitize_terminal_text(text: str) -> str:
    """Escape raw ESC and C0 control chars while keeping newlines readable."""
    if not text:
        return ""
    out: list[str] = []
    for ch in text:
        if ch == "\n":
            out.append("\n")
        elif ch == "\r":
            continue
        elif ch == "\t":
            out.append("  ")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\x{ord(ch):02x}")
        else:
            out.append(ch)
    return "".join(out)


def _fmt_bytes(size: int | float | None) -> str | None:
    if size is None or isinstance(size, bool):
        return None
    val = float(size)
    if val < 0:
        return None
    for unit, scale in (("GB", 1024**3), ("MB", 1024**2), ("KB", 1024)):
        if val >= scale:
            return f"{val / scale:.1f} {unit}"
    return f"{int(val)} B"


def _fmt_seconds(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    if seconds < 0:
        return None
    if seconds < 1.0:
        return f"{seconds * 1000.0:.0f} ms"
    if seconds < 10.0:
        return f"{seconds:.2f} s"
    if seconds < 60.0:
        return f"{seconds:.1f} s"
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes}m {rest:02d}s"


def _fmt_clock(timestamp_s: float | None = None) -> str:
    ts = time.time() if timestamp_s is None else float(timestamp_s)
    return time.strftime("%H:%M:%S", time.localtime(ts))


def _short_id(request_id: str | None) -> str:
    text = str(request_id or "").strip()
    if not text:
        return "-"
    for prefix in ("chatcmpl-", "cmpl-", "resp_", "msg_"):
        if text.startswith(prefix) and len(text) > len(prefix) + 10:
            return f"{prefix}{text[len(prefix):len(prefix) + 8]}"
    if len(text) > 16:
        return text[:14] + "…"
    return text


def _b64_byte_size(b64_text: str) -> int:
    compact = len(b64_text.strip())
    return max(0, (compact * 3) // 4)


def _describe_data_uri(uri: str, *, default_kind: str = "data") -> str | None:
    match = _DATA_URI_RE.match(uri.strip())
    if not match:
        return None
    mime = match.group("mime")
    size_label = _fmt_bytes(_b64_byte_size(match.group("b64"))) or "0 B"
    kind = mime.split("/", 1)[0] if "/" in mime else default_kind
    if kind not in {"image", "audio", "video"}:
        kind = default_kind
    return f"[{kind} · {mime} · {size_label}]"


def _scrub_inline_data_uris(text: str) -> str:
    if "base64," not in text:
        return text

    def _replace(match: re.Match[str]) -> str:
        mime = match.group("mime")
        size_label = _fmt_bytes(_b64_byte_size(match.group("b64"))) or "0 B"
        kind = mime.split("/", 1)[0] if "/" in mime else "data"
        if kind not in {"image", "audio", "video"}:
            kind = "data"
        return f"[{kind} · {mime} · {size_label}]"

    return _INLINE_DATA_URI_RE.sub(_replace, text)


def _is_secret_header(name: str) -> bool:
    low = str(name).strip().lower()
    return any(part in low for part in _SECRET_HEADER_PARTS)


def _redact_url(text: str) -> str:
    """Hide the values of secret query parameters."""
    return _SECRET_QUERY_RE.sub(r"\1<redacted>", text)


def _auth_kind(headers: Mapping[str, str]) -> str:
    lowered = {str(k).lower(): str(v) for k, v in headers.items()}
    auth = lowered.get("authorization", "").strip()
    if auth:
        scheme = auth.split(None, 1)[0].lower()
        return scheme if scheme in {"bearer", "basic"} else "auth"
    if lowered.get("x-api-key", "").strip():
        return "x-api-key"
    if lowered.get("api-key", "").strip():
        return "api-key"
    return "none"


def extract_http_meta(raw_request: Any) -> dict[str, Any]:
    """Extract safe client/source metadata from a Starlette/FastAPI Request."""
    if raw_request is None:
        return {}
    headers_obj = getattr(raw_request, "headers", None) or {}
    headers: dict[str, str] = {
        str(k).lower(): _redact_url(str(v)) for k, v in dict(headers_obj).items()
    }
    client = getattr(raw_request, "client", None)
    peer_ip = getattr(client, "host", None) if client is not None else None
    peer_port = getattr(client, "port", None) if client is not None else None

    forwarded_for = headers.get("x-forwarded-for", "").strip()
    forwarded_first = (
        forwarded_for.split(",", 1)[0].strip() if forwarded_for else None
    )
    real_ip = (
        headers.get("cf-connecting-ip", "").strip()
        or headers.get("x-real-ip", "").strip()
        or forwarded_first
        or peer_ip
    )

    url = getattr(raw_request, "url", None)
    path = getattr(url, "path", None) or ""
    query = getattr(url, "query", None) or ""
    method = str(getattr(raw_request, "method", None) or "POST").upper()

    content_length: int | None = None
    raw_len = headers.get("content-length")
    if raw_len:
        try:
            content_length = int(raw_len)
        except ValueError:
            content_length = None

    sdk_bits: list[str] = []
    if headers.get("x-stainless-lang"):
        lang = headers["x-stainless-lang"]
        ver = headers.get("x-stainless-package-version")
        sdk_bits.append(f"{lang}/{ver}" if ver else lang)
    if headers.get("x-stainless-os"):
        sdk_bits.append(headers["x-stainless-os"])

    safe_headers = {
        k: v for k, v in headers.items() if not _is_secret_header(k)
    }

    return {
        "method": method,
        "path": _redact_url(f"{path}?{query}") if query else path,
        "client_ip": real_ip,
        "peer_ip": peer_ip,
        "peer_port": peer_port,
        "forwarded_for": forwarded_for or None,
        "country": headers.get("cf-ipcountry") or None,
        "host": headers.get("host") or None,
        "user_agent": headers.get("user-agent") or None,
        "origin": headers.get("origin") or None,
        "referer": headers.get("http-referer") or headers.get("referer") or None,
        "client_title": headers.get("x-title") or headers.get("x-client") or None,
        "sdk": " ".join(sdk_bits) if sdk_bits else None,
        "anthropic_version": headers.get("anthropic-version") or None,
        "auth": _auth_kind(headers),
        "content_length": content_length,
        "headers": safe_headers,
    }


# --------------------------------------------------------------------------
# Payload sanitization & extraction
# --------------------------------------------------------------------------


def _format_content_part(part: Any) -> str:
    if isinstance(part, str):
        return _scrub_inline_data_uris(part)
    if not isinstance(part, Mapping):
        return _scrub_inline_data_uris(str(part))
    ptype = str(part.get("type") or "").strip().lower()
    if ptype in {"text", "input_text", "output_text"}:
        return _scrub_inline_data_uris(str(part.get("text") or ""))
    if ptype == "thinking":
        return "[thinking] " + _scrub_inline_data_uris(
            str(part.get("thinking") or part.get("text") or "")
        )
    if ptype in {"image_url", "input_image"}:
        image_obj = part.get("image_url")
        url = (
            image_obj.get("url")
            if isinstance(image_obj, Mapping)
            else (image_obj or part.get("url") or "")
        )
        url_str = str(url or "")
        described = _describe_data_uri(url_str, default_kind="image")
        if described:
            detail = (
                image_obj.get("detail")
                if isinstance(image_obj, Mapping)
                else part.get("detail")
            )
            if detail:
                return described[:-1] + f" · detail {detail}]"
            return described
        if len(url_str) > 120:
            url_str = url_str[:117] + "…"
        return f"[image · {url_str}]" if url_str else "[image]"
    if ptype == "image":
        source = part.get("source")
        if isinstance(source, Mapping) and source.get("type") == "base64":
            mime = str(source.get("media_type") or "image/*")
            size_label = (
                _fmt_bytes(_b64_byte_size(str(source.get("data") or ""))) or "0 B"
            )
            return f"[image · {mime} · {size_label}]"
        if isinstance(source, Mapping) and source.get("url"):
            return f"[image · {source['url']}]"
        return "[image]"
    if ptype in {"input_audio", "audio"}:
        audio = part.get("input_audio") or part.get("audio") or {}
        if isinstance(audio, Mapping):
            fmt = str(audio.get("format") or "audio")
            size_label = (
                _fmt_bytes(_b64_byte_size(str(audio.get("data") or ""))) or "0 B"
            )
            return f"[audio · {fmt} · {size_label}]"
        return "[audio]"
    if ptype == "tool_use":
        name = part.get("name") or "tool"
        call_id = part.get("id")
        header = f"[tool_use {name}" + (f" ({call_id})" if call_id else "") + "]"
        inp = part.get("input")
        if inp is not None:
            return header + "\n" + _pretty_json_value(inp)
        return header
    if ptype == "tool_result":
        call_id = part.get("tool_use_id") or ""
        inner = _extract_content_text(part.get("content"))
        prefix = f"[tool_result {call_id}]" if call_id else "[tool_result]"
        return f"{prefix}\n{inner}" if inner else prefix
    return _scrub_inline_data_uris(_pretty_json_value(part))


def _extract_content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return _scrub_inline_data_uris(content)
    if isinstance(content, (list, tuple)):
        parts = [_format_content_part(item) for item in content]
        return "\n".join(part for part in parts if part != "")
    if isinstance(content, Mapping):
        return _format_content_part(content)
    return _scrub_inline_data_uris(str(content))


def _pretty_json_value(value: Any) -> str:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                return json.dumps(parsed, indent=2, ensure_ascii=False)
            except Exception:
                return _scrub_inline_data_uris(value)
        return _scrub_inline_data_uris(value)
    try:
        return _scrub_inline_data_uris(
            json.dumps(value, indent=2, ensure_ascii=False, default=str)
        )
    except Exception:
        return _scrub_inline_data_uris(str(value))


def _summarize_tool_spec(spec: Any) -> str:
    if not isinstance(spec, Mapping):
        return str(spec)
    fn = spec.get("function") if isinstance(spec.get("function"), Mapping) else spec
    name = str(fn.get("name") or spec.get("name") or "?")
    params = fn.get("parameters") or fn.get("input_schema")
    if isinstance(params, Mapping):
        props = params.get("properties")
        if isinstance(props, Mapping) and props:
            keys = list(props.keys())
            if len(keys) > 6:
                sig = ", ".join(keys[:6]) + f", +{len(keys) - 6}"
            else:
                sig = ", ".join(keys)
            return f"{name}({sig})"
    return name


def _normalize_message(msg: Any) -> dict[str, Any]:
    if isinstance(msg, Mapping):
        data = dict(msg)
    elif hasattr(msg, "model_dump"):
        data = dict(msg.model_dump(exclude_none=False))
    else:
        data = {
            "role": getattr(msg, "role", "unknown"),
            "content": getattr(msg, "content", ""),
            "name": getattr(msg, "name", None),
            "tool_call_id": getattr(msg, "tool_call_id", None),
            "tool_calls": getattr(msg, "tool_calls", None),
        }
    role = str(data.get("role") or "unknown")
    reasoning = (
        data.get("reasoning_content")
        or data.get("reasoning")
        or data.get("thinking")
        or None
    )
    return {
        "role": role,
        "name": data.get("name"),
        "tool_call_id": data.get("tool_call_id"),
        "reasoning": _scrub_inline_data_uris(str(reasoning))
        if isinstance(reasoning, str) and reasoning
        else None,
        "content": _extract_content_text(data.get("content")),
        "tool_calls": data.get("tool_calls") or None,
    }


def _sanitize_for_json(value: Any) -> Any:
    if isinstance(value, str):
        described = _describe_data_uri(value)
        if described:
            return described
        return _scrub_inline_data_uris(value)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            key = str(k)
            if _is_secret_header(key):
                out[key] = "<redacted>"
            elif (
                key == "data"
                and isinstance(v, str)
                and len(v) >= 256
                and str(value.get("type") or "").lower() == "base64"
            ):
                mime = str(value.get("media_type") or "application/octet-stream")
                out[key] = f"[base64 · {mime} · {_fmt_bytes(_b64_byte_size(v))}]"
            else:
                out[key] = _sanitize_for_json(v)
        return out
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(item) for item in value]
    return value


# --------------------------------------------------------------------------
# Pretty rendering
# --------------------------------------------------------------------------


def _role_style(role: str) -> tuple[str, str | None]:
    low = role.strip().lower()
    if low == "system":
        return "system", _DIM
    if low == "developer":
        return "dev", _DIM
    if low == "user":
        return "user", f"{_BOLD};{_CYAN}"
    if low == "assistant":
        return "asst", f"{_BOLD};{_GREEN}"
    if low == "tool":
        return "tool", _YELLOW
    return low[:6] or "msg", _MAGENTA


def _render_kv(
    label: str,
    value: str,
    *,
    color: bool,
    label_code: str | None = _DIM,
    value_code: str | None = None,
) -> str:
    padded = label.ljust(_LABEL_WIDTH)
    lhs = _paint(padded, label_code, color=color)
    rhs = _paint(value, value_code, color=color)
    return f"{_DETAIL}{lhs}{rhs}"


def _render_block(
    label: str,
    text: str,
    *,
    color: bool,
    label_code: str | None = _DIM,
    text_code: str | None = None,
    sub_header: str | None = None,
) -> list[str]:
    safe_text = _sanitize_terminal_text(text)
    content_lines = safe_text.split("\n") if safe_text != "" else [""]
    guide = _paint("│", _DIM, color=color)
    blank_label = " " * _LABEL_WIDTH
    out: list[str] = []

    if sub_header:
        lhs = _paint(label.ljust(_LABEL_WIDTH), label_code, color=color)
        out.append(f"{_DETAIL}{lhs}{guide} {sub_header}")
        for line in content_lines:
            styled = _paint(line, text_code, color=color) if line else ""
            out.append(f"{_DETAIL}{blank_label}{guide} {styled}".rstrip())
        return out

    for idx, line in enumerate(content_lines):
        lhs = (
            _paint(label.ljust(_LABEL_WIDTH), label_code, color=color)
            if idx == 0
            else blank_label
        )
        styled = _paint(line, text_code, color=color) if line else ""
        out.append(f"{_DETAIL}{lhs}{guide} {styled}".rstrip())
    return out


def _render_tool_call_blocks(
    tool_calls: list[Any],
    *,
    color: bool,
    label: str = "tool",
    parser_meta: str | None = None,
) -> list[str]:
    lines: list[str] = []
    for idx, call in enumerate(tool_calls):
        if not isinstance(call, Mapping):
            lines.extend(
                _render_block(
                    label if idx == 0 else "",
                    str(call),
                    color=color,
                    label_code=_YELLOW,
                )
            )
            continue
        fn = call.get("function") if isinstance(call.get("function"), Mapping) else call
        name = str(fn.get("name") or call.get("name") or "?")
        call_id = str(call.get("id") or "")
        args_raw = fn.get("arguments")
        if args_raw is None:
            args_raw = call.get("input")

        head_parts = [_paint(name, f"{_BOLD};{_YELLOW}", color=color)]
        if call_id:
            head_parts.append(_paint(call_id, _DIM, color=color))
        if parser_meta and idx == 0:
            head_parts.append(_paint(parser_meta, _DIM, color=color))
        header = _SEP.join(head_parts)
        args_text = _pretty_json_value(args_raw) if args_raw not in (None, "") else "{}"
        lines.extend(
            _render_block(
                label if idx == 0 else "",
                args_text,
                color=color,
                label_code=_YELLOW,
                sub_header=header,
            )
        )
    return lines


def render_request(
    *,
    request_id: str,
    http_meta: Mapping[str, Any] | None = None,
    session_id: str | None = None,
    requested_model: str | None = None,
    served_model: str | None = None,
    stream: bool = False,
    prompt_tokens: int | None = None,
    params: Mapping[str, Any] | None = None,
    tools: list[Any] | None = None,
    messages: list[Any] | None = None,
    prompt_text: str | None = None,
    user: str | None = None,
    timestamp_s: float | None = None,
    color: bool = False,
    verbose: bool = False,
) -> str:
    """Render a full incoming request block in MTPLX's minimalistic style."""
    meta = dict(http_meta or {})
    method = str(meta.get("method") or "POST")
    path = str(meta.get("path") or "/v1/chat/completions")
    clock = _fmt_clock(timestamp_s)

    glyph = _paint("→", _CYAN, color=color)
    tag = _paint("req ", f"{_BOLD};{_CYAN}", color=color)
    tail = _SEP.join(
        [
            f"{_paint(method, _BOLD, color=color)} {path}",
            _paint(_short_id(request_id), _DIM, color=color),
        ]
    )
    lines = ["", f"{_INDENT}{glyph} {tag}  {_paint(clock, _DIM, color=color)}  {tail}"]

    # Source / client origin line
    from_bits: list[str] = []
    client_ip = meta.get("client_ip")
    peer_ip = meta.get("peer_ip")
    if client_ip:
        ip_text = str(client_ip)
        if peer_ip and peer_ip != client_ip:
            ip_text += f" (via {peer_ip})"
        if meta.get("country"):
            ip_text += f" [{meta['country']}]"
        from_bits.append(ip_text)
    if meta.get("host"):
        from_bits.append(f"host {meta['host']}")
    if meta.get("client_title"):
        from_bits.append(str(meta["client_title"]))
    if meta.get("user_agent"):
        from_bits.append(str(meta["user_agent"]))
    if meta.get("sdk"):
        from_bits.append(f"sdk {meta['sdk']}")
    if meta.get("origin"):
        from_bits.append(f"origin {meta['origin']}")
    elif meta.get("referer"):
        from_bits.append(f"referer {meta['referer']}")
    if meta.get("auth"):
        from_bits.append(f"auth {meta['auth']}")
    if user:
        from_bits.append(f"user {user}")
    if from_bits:
        lines.append(_render_kv("from", _SEP.join(from_bits), color=color))

    # Route / session / model line
    route_bits: list[str] = []
    if session_id:
        route_bits.append(f"session {session_id}")
    if requested_model and served_model and requested_model != served_model:
        route_bits.append(f"model {requested_model} → {served_model}")
    elif served_model or requested_model:
        route_bits.append(f"model {served_model or requested_model}")
    route_bits.append("stream" if stream else "non-stream")
    if prompt_tokens is not None:
        route_bits.append(f"{int(prompt_tokens)} tok")
    size_label = _fmt_bytes(meta.get("content_length"))
    if size_label:
        route_bits.append(size_label)
    if route_bits:
        lines.append(_render_kv("route", _SEP.join(route_bits), color=color))

    # Sampling & policy params line
    if params:
        param_bits: list[str] = []
        for key, val in params.items():
            if val is None or val == "":
                continue
            if isinstance(val, bool):
                param_bits.append(f"{key} {'on' if val else 'off'}")
            elif isinstance(val, (dict, list)):
                param_bits.append(f"{key} {json.dumps(val, ensure_ascii=False)}")
            else:
                param_bits.append(f"{key} {val}")
        if param_bits:
            lines.append(_render_kv("params", _SEP.join(param_bits), color=color))

    # Tools summary (and full schemas in verbose mode)
    if tools:
        summaries = [_summarize_tool_spec(spec) for spec in tools]
        lines.append(
            _render_kv(
                "tools",
                f"{len(tools)}{_SEP}" + ", ".join(summaries),
                color=color,
            )
        )
        if verbose:
            lines.extend(
                _render_block(
                    "schemas",
                    _pretty_json_value(tools),
                    color=color,
                    label_code=_DIM,
                    text_code=_DIM,
                )
            )

    # Extra headers in verbose mode
    if verbose and isinstance(meta.get("headers"), Mapping) and meta["headers"]:
        hdr_lines = [
            f"{k}: {v}" for k, v in sorted(meta["headers"].items())
        ]
        lines.extend(
            _render_block(
                "headers",
                "\n".join(hdr_lines),
                color=color,
                label_code=_DIM,
                text_code=_DIM,
            )
        )

    # Messages (chat/responses/messages) or raw prompt (/v1/completions)
    if messages is not None:
        for raw_msg in messages:
            msg = _normalize_message(raw_msg)
            role_label, role_code = _role_style(msg["role"])
            sub_bits: list[str] = []
            if msg.get("name"):
                sub_bits.append(str(msg["name"]))
            if msg.get("tool_call_id"):
                sub_bits.append(str(msg["tool_call_id"]))
            sub_header = (
                _paint(_SEP.join(sub_bits), _DIM, color=color) if sub_bits else None
            )

            if msg.get("reasoning"):
                lines.extend(
                    _render_block(
                        "think",
                        msg["reasoning"],
                        color=color,
                        label_code=_DIM,
                        text_code=_DIM,
                    )
                )

            content_text = msg.get("content") or ""
            has_calls = bool(msg.get("tool_calls"))
            if content_text or not has_calls:
                lines.extend(
                    _render_block(
                        role_label,
                        content_text,
                        color=color,
                        label_code=role_code,
                        text_code=_DIM if role_label in {"system", "dev"} else None,
                        sub_header=sub_header,
                    )
                )
            if has_calls:
                lines.extend(
                    _render_tool_call_blocks(
                        list(msg["tool_calls"]),
                        color=color,
                        label=role_label if not content_text else "call",
                    )
                )
    elif prompt_text is not None:
        lines.extend(
            _render_block(
                "prompt",
                _scrub_inline_data_uris(prompt_text),
                color=color,
                label_code=f"{_BOLD};{_CYAN}",
            )
        )

    return "\n".join(lines)


def render_response(
    *,
    request_id: str,
    finish_reason: str | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    cached_tokens: int | None = None,
    tok_s: float | None = None,
    ttft_s: float | None = None,
    elapsed_s: float | None = None,
    lane: str | None = None,
    parser_source: str | None = None,
    parser_status: str | None = None,
    constrained: str | None = None,
    reasoning: str | None = None,
    content: str | None = None,
    tool_calls: list[Any] | None = None,
    error: str | None = None,
    status_code: int | None = None,
    cancelled: bool = False,
    timestamp_s: float | None = None,
    color: bool = False,
) -> str:
    """Render a full response block in MTPLX's minimalistic style."""
    is_error = bool(error) or str(finish_reason or "") == "error" or (
        status_code is not None and int(status_code) >= 400
    )
    if is_error:
        glyph = _paint("✗", _RED, color=color)
        tag = _paint("resp", f"{_BOLD};{_RED}", color=color)
    elif cancelled:
        glyph = _paint("⊘", _YELLOW, color=color)
        tag = _paint("resp", f"{_BOLD};{_YELLOW}", color=color)
    else:
        glyph = _paint("✓", _GREEN, color=color)
        tag = _paint("resp", f"{_BOLD};{_GREEN}", color=color)

    clock = _fmt_clock(timestamp_s)
    metrics: list[str] = [_paint(_short_id(request_id), _DIM, color=color)]

    if prompt_tokens is not None or completion_tokens is not None:
        left = "?" if prompt_tokens is None else str(int(prompt_tokens))
        right = "?" if completion_tokens is None else str(int(completion_tokens))
        tok_str = (
            f"{_paint(left, _BOLD, color=color)} → {_paint(right, _BOLD, color=color)} tok"
        )
        if cached_tokens and int(cached_tokens) > 0:
            tok_str += _paint(f" ({int(cached_tokens)} cached)", _DIM, color=color)
        metrics.append(tok_str)

    if tok_s is not None and not is_error:
        try:
            rate = float(tok_s)
            if rate > 0:
                metrics.append(f"{rate:.1f} tok/s")
        except (TypeError, ValueError):
            pass

    ttft_label = _fmt_seconds(ttft_s)
    if ttft_label:
        metrics.append(f"ttft {ttft_label}")

    elapsed_label = _fmt_seconds(elapsed_s)
    if elapsed_label:
        metrics.append(elapsed_label)

    if finish_reason:
        fin_code = _RED if finish_reason in {"error", "length"} else _DIM
        metrics.append(_paint(str(finish_reason), fin_code, color=color))
    elif cancelled:
        metrics.append(_paint("cancelled", _YELLOW, color=color))

    lines = [
        "",
        f"{_INDENT}{glyph} {tag}  {_paint(clock, _DIM, color=color)}  "
        + _SEP.join(metrics),
    ]

    meta_bits: list[str] = []
    if lane:
        meta_bits.append(f"lane {lane}")
    if constrained:
        meta_bits.append(f"strict {constrained}")
    if parser_source or parser_status:
        p_text = str(parser_source or "parser")
        if parser_status:
            p_text += f" ({parser_status})"
        meta_bits.append(p_text)
    if status_code is not None and int(status_code) >= 400:
        meta_bits.append(f"http {int(status_code)}")
    if meta_bits:
        lines.append(_render_kv("meta", _SEP.join(meta_bits), color=color))

    if error:
        lines.extend(
            _render_block(
                "error",
                str(error),
                color=color,
                label_code=_RED,
                text_code=_RED,
            )
        )

    if reasoning:
        lines.extend(
            _render_block(
                "think",
                str(reasoning),
                color=color,
                label_code=_DIM,
                text_code=_DIM,
            )
        )

    if content:
        lines.extend(
            _render_block(
                "answer",
                str(content),
                color=color,
                label_code=f"{_BOLD};{_GREEN}",
            )
        )

    if tool_calls:
        parser_meta = None
        if parser_source or parser_status:
            parser_meta = " · ".join(
                bit for bit in (parser_source, parser_status) if bit
            )
        lines.extend(
            _render_tool_call_blocks(
                list(tool_calls),
                color=color,
                label="tool",
                parser_meta=parser_meta,
            )
        )

    if not error and not reasoning and not content and not tool_calls:
        lines.append(_render_kv("answer", _paint("(empty)", _DIM, color=color), color=color))

    return "\n".join(lines)


# --------------------------------------------------------------------------
# Emitters
# --------------------------------------------------------------------------


def _default_printer(text: str) -> None:
    print(text, flush=True)


def emit_request(
    *,
    request_id: str,
    http_meta: Mapping[str, Any] | None = None,
    session_id: str | None = None,
    requested_model: str | None = None,
    served_model: str | None = None,
    stream: bool = False,
    prompt_tokens: int | None = None,
    params: Mapping[str, Any] | None = None,
    tools: list[Any] | None = None,
    messages: list[Any] | None = None,
    prompt_text: str | None = None,
    user: str | None = None,
    printer: Any = None,
) -> None:
    """Emit the incoming request block if IO logging is enabled."""
    mode = log_io_mode()
    if mode == "off":
        return
    emit_fn = printer or _default_printer
    try:
        if mode == "json":
            payload = {
                "event": "mtplx_io_request",
                "timestamp_s": round(time.time(), 3),
                "request_id": request_id,
                "session_id": session_id,
                "http": _sanitize_for_json(http_meta or {}),
                "requested_model": requested_model,
                "served_model": served_model,
                "stream": bool(stream),
                "prompt_tokens": prompt_tokens,
                "params": _sanitize_for_json(params or {}),
                "tools": _sanitize_for_json(tools) if tools else None,
                "messages": (
                    [_normalize_message(m) for m in messages]
                    if messages is not None
                    else None
                ),
                "prompt": (
                    _scrub_inline_data_uris(prompt_text)
                    if prompt_text is not None
                    else None
                ),
                "user": user,
            }
            rendered = json.dumps(payload, ensure_ascii=False, default=str)
        else:
            rendered = render_request(
                request_id=request_id,
                http_meta=http_meta,
                session_id=session_id,
                requested_model=requested_model,
                served_model=served_model,
                stream=stream,
                prompt_tokens=prompt_tokens,
                params=params,
                tools=tools,
                messages=messages,
                prompt_text=prompt_text,
                user=user,
                color=color_enabled(),
                verbose=(mode == "verbose"),
            )
        with _PRINT_LOCK:
            emit_fn(rendered)
    except Exception:
        # Observability must never break serving.
        pass


def emit_response(
    *,
    request_id: str,
    finish_reason: str | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    cached_tokens: int | None = None,
    tok_s: float | None = None,
    ttft_s: float | None = None,
    elapsed_s: float | None = None,
    lane: str | None = None,
    parser_source: str | None = None,
    parser_status: str | None = None,
    constrained: str | None = None,
    reasoning: str | None = None,
    content: str | None = None,
    tool_calls: list[Any] | None = None,
    error: str | None = None,
    status_code: int | None = None,
    cancelled: bool = False,
    printer: Any = None,
) -> None:
    """Emit the completed/failed response block if IO logging is enabled."""
    mode = log_io_mode()
    if mode == "off":
        return
    emit_fn = printer or _default_printer
    try:
        if mode == "json":
            payload = {
                "event": "mtplx_io_response",
                "timestamp_s": round(time.time(), 3),
                "request_id": request_id,
                "finish_reason": finish_reason,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cached_tokens": cached_tokens,
                "tok_s": round(float(tok_s), 3) if tok_s is not None else None,
                "ttft_s": round(float(ttft_s), 4) if ttft_s is not None else None,
                "elapsed_s": (
                    round(float(elapsed_s), 4) if elapsed_s is not None else None
                ),
                "lane": lane,
                "parser_source": parser_source,
                "parser_status": parser_status,
                "constrained": constrained,
                "reasoning": reasoning or None,
                "content": content or None,
                "tool_calls": _sanitize_for_json(tool_calls) if tool_calls else None,
                "error": str(error) if error else None,
                "status_code": status_code,
                "cancelled": bool(cancelled),
            }
            rendered = json.dumps(payload, ensure_ascii=False, default=str)
        else:
            rendered = render_response(
                request_id=request_id,
                finish_reason=finish_reason,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
                tok_s=tok_s,
                ttft_s=ttft_s,
                elapsed_s=elapsed_s,
                lane=lane,
                parser_source=parser_source,
                parser_status=parser_status,
                constrained=constrained,
                reasoning=reasoning,
                content=content,
                tool_calls=tool_calls,
                error=error,
                status_code=status_code,
                cancelled=cancelled,
                color=color_enabled(),
            )
        with _PRINT_LOCK:
            emit_fn(rendered)
    except Exception:
        pass
