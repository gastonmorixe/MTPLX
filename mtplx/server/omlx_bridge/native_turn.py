# SPDX-License-Identifier: Apache-2.0
"""One strict reading of the native tool calls of a whole reply.

The native format has no escape: a value is raw text between
``<parameter=KEY>`` and ``</parameter>``. A file about this format can thus
hold text that ends its own call, and the text behind it can look like the
next call. One block alone never shows this. The rest of the reply does,
because the real closing tags of the cut call are then left over.

Rules, in this order: never send a call from inside a value or a cut call,
never lose a call without a report, send every good call.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from typing import Any

MARKUP_IN_VALUE = "markup_in_value"
UNCLOSED = "unclosed"
UNREADABLE = "unreadable_arguments"
UNRECOGNIZED = "unrecognized_payload"
TEXT_BETWEEN = "text_between_calls"
CUT_REPLY = "reply_cut_off"
UNDECLARED = "undeclared_parameter"
OPEN_PARAMETER = "parameter_not_closed"

# The exact shapes of a call in the usual form. All other text is plain, also
# "<functional>", "List<Parameter>" and "<parameter name="rate">".
_NATIVE_TAGS = (
    r"<tool_call>|</tool_call>|<function=\s*[^<>\s]+\s*>|</function>"
    r"|<parameter=\s*[^<>\s]+\s*>|</parameter>"
)
_NAMED_TAGS = r"<(?:function|parameter)\s+name\s*=[^<>]*(?<!/)>"
_NATIVE_TAG_RE = re.compile(_NATIVE_TAGS, re.IGNORECASE)
_NAMED_TAG_RE = re.compile(f"{_NATIVE_TAGS}|{_NAMED_TAGS}", re.IGNORECASE)
# Each tag that opens or closes an element, in all forms. Two lower-case XML
# elements belong to it, because their closing tags are the native ones.
TAG_RE = re.compile(
    f"{_NATIVE_TAGS}|{_NAMED_TAGS}|(?-i:<function>|<parameter>)", re.IGNORECASE
)
_PARAMETER_NAME_RE = re.compile(r"<parameter=\s*([^<>\s]+)\s*>", re.IGNORECASE)
_INLINE_CODE_RE = re.compile(r"(?<!`)(`+)(?!`)[^\n]*?(?<!`)\1(?!`)")
_TAG_KIND_RE = re.compile(r"tool_call|function|parameter")
# An XML element that "</parameter>" can close.
_XML_PARAMETER_RE = re.compile(r"<parameter(?:\s[^<>]*)?(?<!/)>")
NATIVE_OPENER_RE = re.compile(
    r"<tool_call>\s*(?:<function[=\s>]|\{)", re.IGNORECASE
)
_OPEN_RE = re.compile(r"<tool_call>\s*", re.IGNORECASE)
_CLOSE_RE = re.compile(r"\s*</tool_call>", re.IGNORECASE)
_CLOSE_TAG_RE = re.compile(r"</tool_call>", re.IGNORECASE)
_FUNCTION_RE = re.compile(
    r'<function(?:=\s*([^<>\s]+)|\s+name="([^"<>]+)")\s*>\s*', re.IGNORECASE
)
_FUNCTION_CLOSE_RE = re.compile(r"\s*</function>", re.IGNORECASE)
_PARAMETER_RE = re.compile(r"\s*<parameter=\s*([^<>\s]+)\s*>", re.IGNORECASE)
_NAMED_PARAMETER_RE = re.compile(
    r'\s*<parameter\s+name="([^"<>]+)"\s*>', re.IGNORECASE
)
_PARAMETER_CLOSE_RE = re.compile(r"</parameter>", re.IGNORECASE)
_BLOCK_IN_TEXT_RE = re.compile(
    r"<tool_call>\s*<function(?:=\s*([^<>\s]+)|\s+name=\"([^\"<>]+)\")\s*>.*?"
    r"</tool_call>",
    re.IGNORECASE | re.DOTALL,
)
_XML_CLOSERS = {"</parameter>", "</function>"}
_CLOSING_TAGS_RE = re.compile(
    r"</parameter>\s*</function>\s*</tool_call>", re.IGNORECASE
)
_END_RE = re.compile(r"\s*\Z")
_TEXT_RE = re.compile(r"\S")
_JSON = json.JSONDecoder()

# (name, [(key, raw text)] or a JSON object) -> (name, arguments, why the
# arguments do not agree with the schema, or None).
Convert = Callable[[str, Any], tuple[str, dict[str, Any], str | None]]


# With one of these, "properties" does not name every parameter of a tool.
_OPEN_SCHEMA_KEYS = ("anyOf", "oneOf", "allOf", "$ref", "patternProperties")


class TwoReadings(ValueError):
    """Raised by a ``Convert``: the parameters of the call have two readings."""

    def __init__(self, code: str, detail: str, declared: tuple[str, ...] = ()):
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.declared = declared


def check_parameters(
    name: str, arguments: dict[str, Any], raw: list[tuple[str, str]], schema: Any
) -> None:
    """Raise ``TwoReadings`` when the tool schema shows a cut or a joined value.

    ``</parameter>`` and ``<parameter=KEY>`` inside a value cut that value and
    make a new parameter: an undeclared name behind the first one is the only
    sign of it. A missing ``</parameter>`` puts the next parameter into the
    value: that value then names a declared parameter that the call lacks."""
    declared = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(declared, dict) or not declared:
        return
    used = {key.lower() for key in (*arguments, *(key for key, _ in raw))}
    missing = {key.lower() for key in declared} - used
    for _key, value in raw:
        for tag in _PARAMETER_NAME_RE.finditer(value):
            if tag.group(1).lower() in missing:
                raise TwoReadings(
                    OPEN_PARAMETER, f"tool '{name}' has a parameter without its end"
                )
    if schema.get("additionalProperties", False) is not False or any(
        key in schema for key in _OPEN_SCHEMA_KEYS
    ):
        return
    if any(key not in declared for key in list(arguments)[1:]):
        raise TwoReadings(
            UNDECLARED,
            f"tool '{name}' has an undeclared parameter",
            tuple(map(str, declared)),
        )


@dataclass
class _Block:
    start: int
    end: int
    name: str
    raw: Any
    can_be_cut: bool = False
    repaired: bool = False


@dataclass
class _Refusal:
    start: int
    code: str
    detail: str
    at_end: bool = False
    declared: tuple[str, ...] = ()


@dataclass
class NativeTurn:
    before: str = ""
    # (name, arguments), in the order of the reply.
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    after: str = ""
    lost: int = 0
    # The exact number of lost calls is not known.
    at_least: bool = False
    reason: str | None = None
    # With UNDECLARED: the parameters that the tool has.
    declared: tuple[str, ...] = ()
    # For the log and the counters: never text of the model but a tool name.
    detail: str | None = None
    # The first sent call that does not agree with its schema, if any.
    mismatch: str | None = None


def _has_one_reading(value: str, tag_re: re.Pattern[str] = _NATIVE_TAG_RE) -> bool:
    """True when a value has no tool tags but closing tags of XML elements, or
    only mentions one tag.

    ``</parameter>`` and ``</function>`` alone are safe: the reader ends a
    value at the first ``</parameter>`` that stands before the next element
    of the call, so none of them stands there inside the value."""
    first = None
    count = 0
    for tag in tag_re.finditer(value):
        count += 1
        if first is None and tag.group().lower() not in _XML_CLOSERS:
            first = tag
        if first is not None and count > 1:
            return False
    if first is None:
        return True
    if "tool_call" in first.group().lower():
        return True
    # A parameter or function tag that begins a line looks like structure.
    line = value[value.rfind("\n", 0, first.start()) + 1 : first.start()]
    return bool(line.strip()) or not value[: first.start()].strip()


def _read_json(text: str, start: int) -> tuple[Any, int] | None:
    try:
        value, end = _JSON.raw_decode(text, start)
    except (ValueError, RecursionError):
        return None
    return (value, end) if isinstance(value, dict) else None


def _json_call(value: dict[str, Any]) -> tuple[str, Any] | None:
    function = value.get("function")
    if isinstance(function, dict):
        value = function
    name = next(
        (value[k] for k in ("name", "tool", "function", "call") if value.get(k)), None
    )
    arguments = next(
        (value[k] for k in ("arguments", "args", "parameters") if k in value), {}
    )
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return None
    if not isinstance(name, str) or not isinstance(arguments or {}, dict):
        return None
    return name, arguments or {}


def _close_block(
    text: str, block: _Block, *, needs_function: bool
) -> _Block | _Refusal:
    """Read the closing tags behind the arguments of ``block``."""
    position = block.end
    if needs_function:
        match = _FUNCTION_CLOSE_RE.match(text, position)
        if match is None:
            if _END_RE.match(text, position) and block.raw:
                block.repaired, block.end = True, len(text)
                return block
            return _Refusal(
                block.start,
                UNCLOSED if _END_RE.match(text, position) else UNREADABLE,
                "unclosed <tool_call> block"
                if _END_RE.match(text, position)
                else f"tool '{block.name}' contains text outside parameters",
                at_end=_END_RE.match(text, position) is not None,
            )
        position = match.end()
    match = _CLOSE_RE.match(text, position)
    if match is not None:
        block.end = match.end()
        return block
    if _END_RE.match(text, position):
        block.repaired, block.end = True, len(text)
        return block
    rest = text[position : position + 256].lstrip()
    if rest.lower().startswith("<tool_call>"):
        return _Refusal(block.start, UNCLOSED, "unclosed <tool_call> block")
    return _Refusal(
        block.start,
        UNREADABLE,
        f"tool '{block.name}' contains text outside parameters",
    )


def read_block(text: str, start: int) -> _Block | _Refusal:
    """Read the block whose ``<tool_call>`` is at ``start``."""
    opener = _OPEN_RE.match(text, start)
    assert opener is not None
    position = opener.end()
    if text.startswith("{", position):
        read = _read_json(text, position)
        if read is None:
            closed = _CLOSE_TAG_RE.search(text, position) is not None
            return _Refusal(
                start,
                UNREADABLE if closed else UNCLOSED,
                "unsupported tool_call payload format"
                if closed
                else "unclosed <tool_call> block",
                at_end=not closed,
            )
        value, end = read
        if not _has_one_reading(text[position:end]):
            return _Refusal(start, MARKUP_IN_VALUE, "tool-call markup in a value")
        call = _json_call(value)
        if call is None:
            return _Refusal(
                start, UNRECOGNIZED, "unsupported tool_call payload format"
            )
        block = _Block(start, end, *call)
        return _close_block(text, block, needs_function=False)

    function = _FUNCTION_RE.match(text, position)
    if function is None:
        closed = _CLOSE_TAG_RE.search(text, position) is not None
        return _Refusal(
            start,
            UNRECOGNIZED if closed else UNCLOSED,
            "unrecognized <tool_call> payload"
            if closed
            else "unclosed <tool_call> block",
            at_end=not closed,
        )
    name = function.group(1) or function.group(2)
    position = function.end()
    if text.startswith("{", position):
        read = _read_json(text, position)
        if read is None:
            closed = _CLOSE_TAG_RE.search(text, position) is not None
            return _Refusal(
                start,
                UNREADABLE if closed else UNCLOSED,
                f"tool '{name}' contains unwrapped parameter text"
                if closed
                else "unclosed <tool_call> block",
                at_end=not closed,
            )
        value, end = read
        if not _has_one_reading(text[position:end]):
            return _Refusal(start, MARKUP_IN_VALUE, "tool-call markup in a value")
        return _close_block(
            text, _Block(start, end, name, value), needs_function=True
        )

    if function.group(1):
        parameter_re, tag_re = _PARAMETER_RE, _NATIVE_TAG_RE
    else:
        parameter_re, tag_re = _NAMED_PARAMETER_RE, _NAMED_TAG_RE
    pairs: list[tuple[str, str]] = []
    while (parameter := parameter_re.match(text, position)) is not None:
        key, value_start = parameter.group(1), parameter.end()
        value_end = -1
        closer = None
        for closer in _PARAMETER_CLOSE_RE.finditer(text, value_start):
            # The end of a value stands before the next element of the call.
            if (
                _FUNCTION_CLOSE_RE.match(text, closer.end())
                or parameter_re.match(text, closer.end())
                or _END_RE.match(text, closer.end())
            ):
                value_end = closer.start()
                break
        if value_end < 0:
            if closer is None:
                markup = not _has_one_reading(text[value_start:], tag_re)
                return _Refusal(
                    start,
                    MARKUP_IN_VALUE if markup else UNCLOSED,
                    "unclosed <tool_call> block",
                    at_end=True,
                )
            return _Refusal(
                start, UNREADABLE, f"tool '{name}' contains text outside parameters"
            )
        value = text[value_start:value_end]
        if not _has_one_reading(value, tag_re):
            return _Refusal(start, MARKUP_IN_VALUE, "tool-call markup in a value")
        # Exactly the one newline that the template writes on each side (#691).
        value = value[:-1] if value.endswith("\n") else value
        value = value[1:] if value.startswith("\n") else value
        if any(key == other for other, _ in pairs):
            return _Refusal(start, MARKUP_IN_VALUE, "a parameter is written twice")
        pairs.append((key, value))
        position = closer.end()
    if not pairs and not _FUNCTION_CLOSE_RE.match(text, position):
        at_end = _CLOSE_TAG_RE.search(text, position) is None
        return _Refusal(
            start,
            UNCLOSED if at_end else UNREADABLE,
            "unclosed <tool_call> block"
            if at_end
            else f"tool '{name}' contains unwrapped parameter text",
            at_end=at_end,
        )
    block = _close_block(
        text,
        _Block(start, position, name, pairs, can_be_cut=bool(pairs)),
        needs_function=True,
    )
    if isinstance(block, _Block) and block.repaired and pairs:
        # The reply ends at the last closing tag that was read. That tag can
        # belong to an XML element inside the value.
        value = pairs[-1][1]
        if len(_XML_PARAMETER_RE.findall(value)) > value.count("</parameter>"):
            return _Refusal(start, MARKUP_IN_VALUE, "tool-call markup in a value")
    return block


def native_block_end(text: str, start: int) -> tuple[int | None, bool]:
    """(the end of a complete, clean block at ``start`` or None, and whether
    more text cannot change that)."""
    block = read_block(text, start)
    if isinstance(block, _Refusal):
        return None, not block.at_end
    return (None, False) if block.repaired else (block.end, True)


def _has_orphan_closer(text: str) -> bool:
    """True when ``text`` closes an element that it did not open."""
    depth = {"tool_call": 0, "function": 0, "parameter": 0}
    for tag in TAG_RE.finditer(text):
        name = tag.group().lower()
        kind = _TAG_KIND_RE.search(name).group()
        depth[kind] += -1 if name.startswith("</") else 1
        if depth[kind] < 0:
            return True
    return False


def _count_calls(text: str, position: int) -> tuple[int, bool]:
    """(calls begun from ``position`` on, whether that is only a minimum)."""
    count = 0
    at_least = False
    while (opener := _OPEN_RE.search(text, position)) is not None:
        block = read_block(text, opener.start())
        if isinstance(block, _Block):
            count += 1
            position = block.end
            continue
        if block.code != UNCLOSED or NATIVE_OPENER_RE.match(text, opener.start()):
            count += 1
        if block.code == MARKUP_IN_VALUE:
            return count, True
        if block.at_end:
            return count, (
                at_least or _OPEN_RE.search(text, opener.end()) is not None
            )
        position = opener.end()
        close = _CLOSE_TAG_RE.search(text, position)
        if block.code != UNCLOSED and close is not None:
            # An opener inside this block can be a call or a part of a value.
            inner = NATIVE_OPENER_RE.search(text, position, close.start())
            at_least = at_least or inner is not None
            position = close.end()
    return count, at_least


def read_native_turn(
    text: str,
    convert: Convert,
    *,
    model_ended: bool = True,
    repair_unclosed: bool = True,
) -> NativeTurn:
    """Read ``text`` from its first native opener to the end of the turn.

    ``model_ended`` is False when something else than the end token of the
    model ended the turn (a stop string, the token limit, a cancel): no call
    from the first one with a value on is then sent.
    """
    first = NATIVE_OPENER_RE.search(text)
    if first is None:
        return NativeTurn(before=text)
    turn = NativeTurn(before=text[: first.start()])
    blocks: list[_Block] = []
    refusal: _Refusal | None = None
    # Prose can name the tags in inline code.
    prose = _INLINE_CODE_RE.sub(lambda code: " " * len(code.group()), turn.before)
    if (broken := _OPEN_RE.search(prose)) and _CLOSE_TAG_RE.search(
        prose, broken.end()
    ):
        # A whole block in front of the first call that is no call.
        turn.before = text[: broken.start()]
        refusal = _Refusal(
            broken.start(), UNRECOGNIZED, "unrecognized <tool_call> payload"
        )
    position = first.start()
    while refusal is None:
        if (found := _TEXT_RE.search(text, position)) is None:
            break
        start = found.start()
        if _OPEN_RE.match(text, start) is None:
            if NATIVE_OPENER_RE.search(text, start):
                refusal = _Refusal(start, TEXT_BETWEEN, "text between tool calls")
            elif _has_orphan_closer(text[start:]):
                refusal = _Refusal(start, MARKUP_IN_VALUE, "orphan closing tags")
            else:
                turn.after = text[start:]
            break
        if _END_RE.match(text, start + len("<tool_call>")):
            break  # A lone opener at the end: no call was begun.
        block = read_block(text, start)
        if isinstance(block, _Refusal):
            refusal = block
            break
        try:
            name, arguments, mismatch = convert(block.name, block.raw)
        except TwoReadings as exc:
            refusal = _Refusal(start, exc.code, exc.detail, declared=exc.declared)
            break
        if block.repaired and (not repair_unclosed or mismatch):
            refusal = _Refusal(start, UNCLOSED, mismatch or "unclosed <tool_call> block")
            break
        blocks.append(block)
        turn.calls.append((name, arguments))
        turn.mismatch = turn.mismatch or mismatch
        position = block.end

    if not model_ended:
        # The closing tags that show a cut value can be missing, so no call
        # from the first one with a value on is safe.
        for index, block in enumerate(blocks):
            if block.raw:
                refusal = refusal or _Refusal(block.start, CUT_REPLY, "")
                refusal.start = block.start
                turn.after = ""
                del blocks[index:]
                break
        if refusal is not None:
            refusal.code = CUT_REPLY
            refusal.detail = refusal.detail or "the reply was cut off"
            refusal.declared = ()
    if refusal is None:
        return turn
    start = refusal.start
    turn.reason, turn.detail = refusal.code, refusal.detail
    turn.declared = refusal.declared
    orphan = _has_orphan_closer(text[refusal.start :])
    if orphan and model_ended:
        # Some value before this point was cut. The first block with a value
        # can be that block, so no block from there on is safe.
        turn.reason, turn.declared = MARKUP_IN_VALUE, ()
        for index, block in enumerate(blocks):
            if block.can_be_cut:
                start = block.start
                del blocks[index:]
                break
    del turn.calls[len(blocks) :]
    if not turn.calls:
        turn.mismatch = None
    if turn.reason == MARKUP_IN_VALUE or orphan:
        # All the text from there on can be one call.
        turn.lost, turn.at_least = 1, True
    else:
        turn.lost, turn.at_least = _count_calls(text, start)
        turn.lost = max(1, turn.lost)
        turn.at_least = turn.at_least or turn.reason in (
            UNDECLARED,
            OPEN_PARAMETER,
        )
    return turn


def calls_left_in_reasoning(text: str, names: Collection[str]) -> int:
    """How many whole blocks of a declared tool stand in the reasoning."""
    declared = {name.lower() for name in names}
    return sum(
        (block.group(1) or block.group(2)).lower() in declared
        for block in _BLOCK_IN_TEXT_RE.finditer(text)
    )


def lost_calls_in_reasoning(
    text: str, *, answered: bool, closed: bool = False
) -> int:
    """Whole blocks that stayed in the reasoning, but were possibly calls.

    A block with text behind it is an example. It counts only when the turn
    then gave no answer and no call. With ``closed``, "</think>" ended the
    reasoning, so a block at its end is a draft of what followed.
    """
    blocks = list(_BLOCK_IN_TEXT_RE.finditer(text))
    if not blocks:
        return 0
    lost = 0
    for block in blocks:
        rest = text[block.end() : block.end() + 256].lstrip()
        if (not rest or _OPEN_RE.match(rest)) and not (closed and answered):
            lost += 1
    if not lost and (
        not answered
        # The rest of a real call whose value held an example.
        or len(_CLOSING_TAGS_RE.findall(text)) > len(blocks)
    ):
        lost = 1
    return lost
