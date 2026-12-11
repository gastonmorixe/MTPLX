"""Human-readable rendering of the server's stdout log events.

The server prints per-request events (``mtplx_openai_generation``,
``mtplx_tool_calls``) and a few housekeeping events as one JSON object per
line. That machine format is what the app's daemon log, tests and scripts
read, so it stays the default whenever stdout is not a terminal.

``MTPLX_LOG_FORMAT`` picks the format:

* ``json``: the JSON lines, byte for byte as before.
* ``pretty``: short indented blocks for a person at a terminal.
* ``auto`` (default, also any other value): ``pretty`` only when stdout is a
  TTY, else ``json``.

Colors (ANSI) are used only in pretty mode, when stdout is a TTY and
``NO_COLOR`` is unset.

Blank lines: each request block and each housekeeping line STARTS with one
blank line. The ``mtplx_tool_calls`` event comes after its generation event,
so it prints with no blank line and sits directly under its request block.
This keeps the renderer stateless and never doubles a blank line.

All functions here are pure except :func:`log_format` / :func:`color_enabled`,
which read the environment and stdout once and cache the result
(:func:`reset_log_format_cache` clears it, for tests).
"""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Callable
from typing import Any

__all__ = [
    "LOG_FORMAT_ENV",
    "color_enabled",
    "log_format",
    "pretty_enabled",
    "render_background_warmup",
    "render_event",
    "render_replay_installed",
    "reset_log_format_cache",
]

LOG_FORMAT_ENV = "MTPLX_LOG_FORMAT"

_INDENT = "  "
_DETAIL = _INDENT * 2
_SEP = " · "
_PREVIEW_SOURCE_CAP = 120  # the call sites cut text_preview at 120 chars

_GREEN = "32"
_RED = "31"
_YELLOW = "33"
_DIM = "2"
_BOLD = "1"

_CACHE: tuple[str, bool] | None = None


# --------------------------------------------------------------------------
# Format resolution
# --------------------------------------------------------------------------


def _stream_isatty(stream: Any) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, OSError, ValueError):
        return False


def _resolve(stream: Any = None) -> tuple[str, bool]:
    stream = sys.stdout if stream is None else stream
    tty = _stream_isatty(stream)
    choice = str(os.environ.get(LOG_FORMAT_ENV, "auto") or "auto").strip().lower()
    if choice == "json":
        fmt = "json"
    elif choice == "pretty":
        fmt = "pretty"
    else:
        fmt = "pretty" if tty else "json"
    color = fmt == "pretty" and tty and "NO_COLOR" not in os.environ
    return fmt, color


def _cached() -> tuple[str, bool]:
    global _CACHE
    if _CACHE is None:
        _CACHE = _resolve()
    return _CACHE


def reset_log_format_cache() -> None:
    """Forget the cached format, so the next call reads env and stdout."""
    global _CACHE
    _CACHE = None


def log_format() -> str:
    """``"pretty"`` or ``"json"``, resolved once per process."""
    return _cached()[0]


def pretty_enabled() -> bool:
    return log_format() == "pretty"


def color_enabled() -> bool:
    return _cached()[1]


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def _paint(color: bool) -> Callable[[str, str], str]:
    def paint(text: str, code: str) -> str:
        if not color or not text:
            return text
        return f"\x1b[{code}m{text}\x1b[0m"

    return paint


def _width() -> int:
    try:
        return max(40, int(shutil.get_terminal_size((120, 24)).columns))
    except (OSError, ValueError):
        return 120


def _num(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value: Any) -> int | None:
    number = _num(value)
    return None if number is None else int(number)


def _fmt_seconds(value: Any) -> str | None:
    seconds = _num(value)
    if seconds is None:
        return None
    if seconds < 1.0:
        return f"{seconds * 1000.0:.0f} ms"
    if seconds < 10.0:
        return f"{seconds:.2f} s"
    if seconds < 60.0:
        return f"{seconds:.1f} s"
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes}m {rest:02d}s"


def _fmt_ms(value: Any) -> str | None:
    ms = _num(value)
    if ms is None:
        return None
    if ms < 10.0:
        return f"{ms:.1f} ms"
    if ms < 1000.0:
        return f"{ms:.0f} ms"
    return _fmt_seconds(ms / 1000.0)


def _fmt_bytes(value: Any) -> str | None:
    size = _num(value)
    if size is None:
        return None
    for unit, scale in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if size >= scale:
            return f"{size / scale:.1f} {unit}"
    return f"{int(size)} B"


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def _visible(text: str) -> str:
    """One line: newlines as ⏎, other control chars escaped (no raw ESC)."""
    out: list[str] = []
    for ch in text:
        if ch == "\n":
            out.append("⏎")
        elif ch == "\t":
            out.append("→")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\x{ord(ch):02x}")
        else:
            out.append(ch)
    return "".join(out)


def _clip(text: str, room: int, *, more: bool = False) -> str:
    room = max(8, room)
    if len(text) > room:
        return text[: room - 1] + "…"
    if more:
        return text + "…"
    return text


# --------------------------------------------------------------------------
# Event renderers
# --------------------------------------------------------------------------


def _render_generation(payload: dict[str, Any], color: bool) -> str:
    paint = _paint(color)
    finish = str(payload.get("finish_reason") or "")
    is_error = finish == "error" or bool(payload.get("error_kind"))
    attempts = _int(payload.get("attempts")) or 0
    blank_retries = _int(payload.get("blank_retries")) or 0
    retried = attempts > 1 or blank_retries > 0

    if is_error:
        glyph = paint("✗", _RED)
    elif retried:
        glyph = paint("↻", _YELLOW)
    else:
        glyph = paint("✓", _GREEN)

    parts: list[str] = []
    lane = payload.get("scheduler_lane") or (payload.get("mode") if is_error else None)
    if lane:
        parts.append(paint(str(lane), _DIM))
    prompt = _int(payload.get("prompt_tokens"))
    completion = _int(payload.get("completion_tokens"))
    if prompt is not None or completion is not None:
        left = "?" if prompt is None else str(prompt)
        right = "?" if completion is None else str(completion)
        parts.append(f"{paint(left, _BOLD)} → {paint(right, _BOLD)} tok")
    tok_s = _num(payload.get("tok_s"))
    if tok_s is not None and not is_error:
        parts.append(f"{tok_s:.1f} tok/s")
    elapsed = _fmt_seconds(payload.get("elapsed_s"))
    if elapsed:
        parts.append(elapsed)
    # On a turn with tools the generation event prints BEFORE tool parsing,
    # so its "stop" is not final yet: the tool line carries the final finish.
    # length and error always show here.
    pending = bool(payload.get("has_tools")) and finish == "stop"
    if finish and not pending:
        label = finish
        if finish == "length":
            cap = _int(payload.get("effective_max_tokens") or payload.get("max_tokens"))
            if cap is not None:
                label = f"length (max {cap})"
        parts.append(paint(label, _RED if finish in ("error", "length") else _DIM))
    if retried:
        notes = []
        if attempts > 1:
            notes.append(f"attempt {attempts}")
        if blank_retries > 0:
            notes.append(
                f"{blank_retries} blank retr{'y' if blank_retries == 1 else 'ies'}"
            )
        parts.append(paint(", ".join(notes), _YELLOW))

    lines = ["", f"{_INDENT}{glyph} " + "  ".join(parts)]

    if is_error:
        detail_bits = [
            str(bit)
            for bit in (payload.get("error_kind"), payload.get("error_status"))
            if bit not in (None, "")
        ]
        detail = payload.get("error_detail")
        if detail:
            detail_bits.append(_visible(str(detail)))
        if detail_bits:
            text = _clip(_SEP.join(detail_bits), _width() - len(_DETAIL) - 6)
            lines.append(f"{_DETAIL}{paint('error', _RED)} {text}")

    if payload.get("constrained"):
        bits = [str(payload.get("constrained"))]
        if payload.get("tool_call_format"):
            bits[0] += f" {payload.get('tool_call_format')}"
        steps = _int(payload.get("constraint_masked_steps"))
        if steps is not None:
            bits.append(f"{_plural(steps, 'masked step')}")
        mask_ms = _fmt_ms(payload.get("constraint_mask_ms"))
        if mask_ms:
            bits.append(mask_ms)
        completed = payload.get("constraint_completed")
        if completed is True:
            bits.append("completed")
        elif completed is False:
            bits.append(paint("not completed", _YELLOW))
        lines.append(f"{_DETAIL}{paint('grammar', _DIM)} " + _SEP.join(bits))

    if payload.get("mtp_disabled_reason"):
        lines.append(
            f"{_DETAIL}{paint('mtp off', _DIM)} "
            + paint(_visible(str(payload.get("mtp_disabled_reason"))), _DIM)
        )

    preview = payload.get("text_preview")
    if isinstance(preview, str) and preview.strip():
        shown = _visible(preview)
        clipped = _clip(
            f'"{shown}',
            _width() - len(_DETAIL) - 1,
            more=len(preview) >= _PREVIEW_SOURCE_CAP,
        )
        lines.append(f"{_DETAIL}{paint(clipped + chr(34), _DIM)}")

    return "\n".join(lines)


_TOOL_OK_STATUSES = frozenset({"success", "parsed", "ok"})
_TOOL_NONE_STATUSES = frozenset({"", "none", "no_tool", "no_tools", "no_tool_calls"})
_PARSER_SOURCE_SHORT = {"streaming_translator": "streaming"}


def _collapse_names(names: list[str]) -> list[str]:
    """``["A", "B", "A"]`` -> ``["A ×2", "B"]``, first-seen order."""
    counts: dict[str, int] = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    return [name if n == 1 else f"{name} ×{n}" for name, n in counts.items()]


def _fit_segments(
    head: str, names: list[str], rest: list[tuple[str, str | None]], room: int
) -> tuple[str, list[tuple[str, str | None]]]:
    """Fit the tool line in ``room`` chars without a cut inside a word.

    First drop trailing names into "+N more". Then, if still too long, cut
    only the final segment. Returns the names text and the segments.
    """
    sep = len(_SEP)

    def size(names_text: str, segs: list[tuple[str, str | None]]) -> int:
        parts = [names_text] if names_text else []
        parts += [text for text, _ in segs]
        return len(head) + sep * max(0, len(parts) - 1) + sum(map(len, parts))

    names_text = ", ".join(names)
    keep = len(names)
    while keep > 1 and size(names_text, rest) > room:
        keep -= 1
        names_text = ", ".join(names[:keep]) + f" +{len(names) - keep} more"
    segs = list(rest)
    while segs and size(names_text, segs) > room:
        last_text, last_code = segs[-1]
        spare = room - size(names_text, segs[:-1]) - sep
        if spare >= 6:
            segs[-1] = (last_text[: spare - 1] + "…", last_code)
            break
        segs.pop()
    return names_text, segs


def _render_tool_calls(payload: dict[str, Any], color: bool) -> str:
    """The tool line under its request block, or "" for a plain no-call turn.

    A turn with no call and a no-tool status prints nothing (the JSON event
    is unchanged). A failed parse (any other status) stays visible.
    """
    paint = _paint(color)
    calls = _int(payload.get("calls")) or 0
    status = str(payload.get("status") or "")
    if calls == 0 and status in _TOOL_NONE_STATUSES:
        return ""
    names = _collapse_names([str(name) for name in list(payload.get("names") or [])])
    failed = calls == 0 and status not in _TOOL_OK_STATUSES
    if not names:
        names = [_plural(calls, "call") if calls else "no call"]
    names_code = _YELLOW if not calls else None

    rest: list[tuple[str, str | None]] = []
    source = payload.get("parser_source")
    if source:
        rest.append((_PARSER_SOURCE_SHORT.get(str(source), str(source)), None))
    if status:
        if status in _TOOL_OK_STATUSES:
            rest.append((status, None))
        else:
            rest.append((status, _RED if failed else _YELLOW))
    if payload.get("constrained"):
        strict = "strict"
        if payload.get("tool_call_format"):
            strict += f" {payload.get('tool_call_format')}"
        rest.append((strict, None))

    finish = str(payload.get("finish_reason") or "")
    if finish:
        finish_code = _RED if finish in ("error", "length") else None
        head_plain = f"→ {finish} "
        head = f"{paint('→', _DIM)} " + (
            paint(finish, finish_code) if finish_code else finish
        ) + " "
    else:
        head_plain = "tool "
        head = f"{paint('tool', _DIM)} "

    room = _width() - len(_DETAIL) - 6
    names_text, segs = _fit_segments(head_plain, names, rest, room)
    parts = [paint(names_text, names_code) if names_code else names_text]
    parts += [paint(text, code) if code else text for text, code in segs]
    return f"{_DETAIL}{head}" + _SEP.join(parts)


def _render_session_cache(payload: dict[str, Any], color: bool) -> str:
    paint = _paint(color)
    bits = ["session cache"]
    entries = _int(payload.get("entries"))
    if entries is not None:
        bits[0] += f" {entries} entr{'y' if entries == 1 else 'ies'}"
    disk = _num(payload.get("disk_bytes"))
    cap = _num(payload.get("max_bytes"))
    if disk is not None:
        size = _fmt_bytes(disk) or ""
        if cap is not None:
            size += f" / {_fmt_bytes(cap)}"
        over = cap is not None and disk > cap
        bits.append(paint(size, _YELLOW) if over and color else size)
    files = _int(payload.get("files_deleted")) or 0
    freed = _num(payload.get("disk_bytes_deleted")) or 0.0
    deleted = f"{files} deleted"
    if freed > 0:
        deleted += f" ({_fmt_bytes(freed)})"
    bits.append(deleted)
    elapsed = _fmt_seconds(payload.get("elapsed_s"))
    if elapsed:
        bits.append(elapsed)
    if payload.get("interrupted"):
        bits.append("interrupted")
    body = _SEP.join(bits)
    return "\n".join(["", f"{_INDENT}{paint('·', _DIM)} {paint(body, _DIM)}"])


def _render_chat_turn_segmentation(payload: dict[str, Any], color: bool) -> str:
    paint = _paint(color)
    state = "on" if payload.get("enabled") else "off"
    body = f"chat turn segmentation {state}"
    reason = payload.get("reason")
    if reason:
        body += f" ({_visible(str(reason))})"
    body = _clip(body, _width() - len(_INDENT) - 4)
    return "\n".join(["", f"{_INDENT}{paint('·', _DIM)} {paint(body, _DIM)}"])


def render_background_warmup(summary: dict[str, Any], *, color: bool) -> str:
    """One dim line for the "[mtplx] background warmup" summary.

    ``summary`` is the dict that JSON mode prints after the prefix.
    """
    paint = _paint(color)
    state = str(summary.get("state") or "?")
    head = "warmup " + ("done" if state == "done" else state)
    elapsed = _num(summary.get("elapsed_s"))
    if elapsed is not None:
        head += f" {elapsed:.1f} s"
    bits = [head]
    ladder: list[str] = []
    other_ok: list[str] = []
    counts: dict[str, int] = {}
    for step in list(summary.get("steps") or []):
        if not isinstance(step, dict):
            continue
        step_state = str(step.get("state") or "?")
        kind = str(step.get("kind") or "?")
        if step_state == "ok":
            if kind == "ladder":
                rung = str(step.get("context") or "?")
                tok_s = _num(step.get("tok_s"))
                if tok_s is not None:
                    rung += f" {tok_s:.1f} tok/s"
                ladder.append(rung)
            else:
                other_ok.append(kind)
        else:
            counts[step_state] = counts.get(step_state, 0) + 1
    if ladder:
        bits.append("ladder " + ladder[0])
        bits.extend(ladder[1:])
    bits.extend(other_ok)
    for step_state, count in counts.items():
        bits.append(f"{count} {step_state}")
    resubmits = _int(summary.get("resubmits")) or 0
    if resubmits:
        bits.append(_plural(resubmits, "resubmit"))
    body = _clip(_SEP.join(bits), _width() - len(_INDENT) - 4)
    code = _DIM if state == "done" else _YELLOW
    return "\n".join(["", f"{_INDENT}{paint('·', _DIM)} {paint(body, code)}"])


def render_replay_installed(
    aux_route: Any, aux_inputs: Any, kv_gather: Any, *, color: bool
) -> str:
    """One dim line for the first qwen4 fixed-M4 verify replay install."""
    paint = _paint(color)
    body = (
        f"qwen4 verify replay installed ({aux_route}, {aux_inputs}, "
        f"kv_gather={kv_gather})"
    )
    return "\n".join(["", f"{_INDENT}{paint('·', _DIM)} {paint(body, _DIM)}"])


_RENDERERS: dict[str, Callable[[dict[str, Any], bool], str]] = {
    "mtplx_openai_generation": _render_generation,
    "mtplx_tool_calls": _render_tool_calls,
    "mtplx_ssd_session_cache_reconcile": _render_session_cache,
    "mtplx_chat_turn_segmentation": _render_chat_turn_segmentation,
}


def render_event(payload: dict[str, Any], *, color: bool) -> str | None:
    """The pretty text for one log event, or None for an unknown event.

    The text has no trailing newline (``print`` adds it). A block that
    starts a new part starts with an empty line. An empty string means
    "print nothing" (a tool event for a turn with no call).
    """
    if not isinstance(payload, dict):
        return None
    renderer = _RENDERERS.get(str(payload.get("event") or ""))
    if renderer is None:
        return None
    try:
        return renderer(payload, bool(color))
    except Exception:  # noqa: BLE001
        # Logging must never break a request: fall back to JSON.
        return None
