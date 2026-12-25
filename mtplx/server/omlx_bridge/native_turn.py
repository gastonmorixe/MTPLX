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
from functools import lru_cache
from typing import Any

from mtplx.server.omlx_bridge.chat_markers import (
    SPACED_OPENER_RE,
    OriginalValues,
    begins_line,
)

MARKUP_IN_VALUE = "markup_in_value"
UNCLOSED = "unclosed"
UNREADABLE = "unreadable_arguments"
UNRECOGNIZED = "unrecognized_payload"
TEXT_BETWEEN = "text_between_calls"
TEXT_BEHIND = "text_behind_call"
CUT_REPLY = "reply_cut_off"
CUT_IN_THINKING = "cut_off_in_thinking"
UNDECLARED = "undeclared_parameter"
OPEN_PARAMETER = "parameter_not_closed"
XML_CLOSERS = "xml_closers_in_value"
OTHER_FORMAT = "other_format"
WRONG_TYPE = "wrong_type"
UNDECLARED_TOOL = "undeclared_tool"

# The exact shapes of a call in the usual form. All other text is plain, also
# "<functional>", "List<Parameter>" and "<parameter name="rate">".
_NATIVE_TAGS = (
    r"<tool_call>|</tool_call>|<function=\s*[^<>\s]+\s*>|</function>"
    r"|<parameter=\s*[^<>\s]+\s*>|</parameter>"
)
_NAMED_TAGS = r"<(?:function|parameter)\s+name\s*=[^<>]*(?<!/)>"
_NATIVE_TAG_RE = re.compile(_NATIVE_TAGS, re.IGNORECASE)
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
_JSON_NAME_RE = re.compile(r'"(?:name|tool|function|call)"\s*:\s*"([^"]+)"')
_JSON_KEY_RE = re.compile(r'\{\s*"')
# A string, and the ":" behind it when it is a key.
_JSON_STRING_RE = re.compile(r'"(?:[^"\\]|\\.)*"(\s*:)?', re.DOTALL)
_PARAMETER_BEGIN_RE = re.compile(r"<parameter(?:=|\s+name=)", re.IGNORECASE)
_FUNCTION_JSON_RE = re.compile(r'<function[^<>]*>\s*\{\s*"', re.IGNORECASE)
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
_EXAMPLE_CALL_RE = re.compile(
    r"<function(?:=\s*[^<>\s]+|\s+name=[^<>]*)\s*>\s*"
    r"<parameter(?:=\s*[^<>\s]+|\s+name=[^<>]*)\s*>",
    re.IGNORECASE,
)
_CLOSING_TAGS_RE = re.compile(
    r"</parameter>\s*</function>\s*</tool_call>", re.IGNORECASE
)
_REST_OF_CALL_RE = re.compile(r"</parameter>\s*</function>", re.IGNORECASE)
_FENCE_RE = re.compile(r"^[ \t]*```", re.MULTILINE)
_END_RE = re.compile(r"\s*\Z")
_TEXT_RE = re.compile(r"\S")
_THINK_CLOSE_RE = re.compile(r"</think\s*>", re.IGNORECASE)
_THINK_THEN_CALL_RE = re.compile(r"(?:</think\s*>\s*)+<tool_call>", re.IGNORECASE)
_CALL_LAYOUT_RE = re.compile(
    r"<tool_call>[ \t]*\n\s*<function=[^<>\s]+>[ \t]*\n", re.IGNORECASE
)
_CLOSER_RE = re.compile(r"</(?:parameter|function|tool_call)>", re.IGNORECASE)
_ANY_OPENER_RE = re.compile(
    r"<tool_call(\s+)?>\s*(?:<function[=\s>]|\{)", re.IGNORECASE
)
# What a stream holds can begin with a tag from the middle of a sentence.
_SPACED_FIRST_RE = re.compile(
    r"<tool_call[ \t]+>(?=[ \t]*\n\s*<function=[^<>\s]+\s*>)", re.IGNORECASE
)
# The tag with blanks in it, in front of a call.
_SPACED_OPEN_RE = re.compile(r"<tool_call\s+>\s*(?=<function[=\s]|\{)", re.IGNORECASE)
_NAMELESS_RE = re.compile(r"<tool_call>\s*<function>", re.IGNORECASE)
# Protocol tags, also one that the end of the text cuts: they are no prose.
# So is a tool result that the model made up behind its own call: its tag then
# stands alone on a line. In a sentence, the tag hides nothing.
_PROTOCOL_TAG_RE = re.compile(
    r"^[ \t]*<tool_response>[ \t]*$(?:.*?</tool_response>|.*\Z)"
    rf"|{_NATIVE_TAGS}|</?(?:think|tool_response)\s*>|</?[a-z_]+\Z",
    re.IGNORECASE | re.DOTALL | re.MULTILINE,
)

# The begin of a real call in an other format: a name and its first argument,
# not only the marker. The strict reader never sends one, it only reports it.
_OTHER_CALL_RE = re.compile(
    r"\[(?:Calling tool|Tool call):\s*[A-Za-z_][\w.-]*\(\s*(?P<json>)(?=\{)"
    r"|<\|tool_call_start\|>\s*\[?\s*(?P<python>)[A-Za-z_][\w.]*\("
    r"|<(?P<space>[A-Za-z_][\w.-]*):tool_call>\s*<invoke\s"
    r"|<tool_calls(?P<calls>:[A-Za-z_][\w.-]*)>\s*<tool_call:"
    r"|<tool_call(?P<call>:[A-Za-z_][\w.-]*)>\s*[A-Za-z_][\w.-]*\s*<(?:tool_sep|arg_key)"
    r"|<tool_call>\s*[A-Za-z_][\w.-]*\s*(?P<pairs><arg_key>)"
    r"|<tool_call>\s*(?P<invoke><invoke\s)",
    re.IGNORECASE,
)
_OTHER_ENDS = {
    "json": r"\s*\)\s*\]",
    "python": r"<\|tool_call_end\|>",
    "space": r"</{}:tool_call>",
    "calls": r"</tool_calls{}>",
    "call": r"</tool_call{}>",
    "pairs": r"</arg_value>\s*</tool_call>",
    "invoke": r"</invoke>\s*</tool_call>",
}


_BRACKET_END_RE = re.compile(r"\}\s*\)\s*\]")


def _parse_int(digits: str) -> Any:
    try:
        return int(digits)
    except ValueError:  # More digits than Python converts: keep the text.
        return digits


_JSON = json.JSONDecoder(parse_int=_parse_int)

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
    # Where the values stand in the text, in order, or the one JSON object.
    spans: list[tuple[int, int]] = field(default_factory=list)
    # The JSON object is the call, not only its arguments.
    json_call: bool = False
    # The call for the client. None: only this call is refused.
    call: tuple[str, dict[str, Any]] | None = None

    def names_a_tag(self) -> bool:
        return self.can_be_cut and any(TAG_RE.search(text) for _, text in self.raw)

    def may_be_cut(self) -> bool:
        """True when a value has an open example call or an orphan closing tag.
        A value that only names a tag is no sign of a cut."""
        return self.can_be_cut and any(
            not _has_one_reading(text) or _has_orphan_closer(text)
            for _, text in self.raw
        )


@dataclass
class _Refusal:
    start: int
    code: str
    detail: str
    at_end: bool = False
    declared: tuple[str, ...] = ()
    # This shows that a value before ``start`` was cut.
    cut: bool = False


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
    # The calls lost in front of the first sent one, and the reason. A client
    # that takes one call per turn must know that this was not the first.
    lost_first: int = 0
    first_reason: str | None = None
    # A sent value possibly lost its chat markers.
    markers_lost: bool = False


def _count_lost_first(
    turn: NativeTurn, blocks: list[_Block], others: list[tuple[int, int]]
) -> None:
    sent = next((block for block in blocks if block.call), None)
    if sent is None:
        return
    refused = sum(block.start < sent.start for block in blocks)
    other = sum(start < sent.start for start, _ in others)
    turn.lost_first = refused + other
    turn.first_reason = WRONG_TYPE if refused else OTHER_FORMAT if other else None


def _has_one_reading(value: str) -> bool:
    """False when an example call is still open at the end of ``value``.

    The reader ends a value at the first ``</parameter>`` that stands before
    the next element of the call. When the value opened a call of its own,
    that tag can belong to the example, and the real value goes on. All other
    tags are text of the value: a cut value without its opener leaves closing
    tags behind the call, and ``_has_orphan_closer`` finds them."""
    example = None
    for example in _EXAMPLE_CALL_RE.finditer(value):
        pass
    if example is None:
        return True
    closer = _PARAMETER_CLOSE_RE.search(value, example.end())
    return closer is not None and "</function>" in value[closer.end() :].lower()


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


def _inner(value: str) -> str:
    """Without the one newline that the template writes on each side (#691)."""
    value = value[:-1] if value.endswith("\n") else value
    return value[1:] if value.startswith("\n") else value


def read_block(
    text: str, start: int, position: int | None = None
) -> _Block | _Refusal:
    """Read the block whose ``<tool_call>`` is at ``start``. ``position`` is
    the end of an opener that is not exactly this tag."""
    if position is None:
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
        # The object shows its own end: a tag in its strings is only text.
        value, end = read
        call = _json_call(value)
        if call is None:
            return _Refusal(
                start, UNRECOGNIZED, "unsupported tool_call payload format"
            )
        block = _Block(start, end, *call, spans=[(position, end)], json_call=True)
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
        block = _Block(start, end, name, value, spans=[(position, end)])
        return _close_block(text, block, needs_function=True)

    if function.group(1):
        parameter_re = _PARAMETER_RE
    else:
        parameter_re = _NAMED_PARAMETER_RE
    pairs: list[tuple[str, str]] = []
    spans: list[tuple[int, int]] = []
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
                markup = not _has_one_reading(text[value_start:])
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
        if not _has_one_reading(value):
            return _Refusal(start, MARKUP_IN_VALUE, "tool-call markup in a value")
        value = _inner(value)
        if any(key == other for other, _ in pairs):
            return _Refusal(start, MARKUP_IN_VALUE, "a parameter is written twice")
        pairs.append((key, value))
        spans.append((value_start, value_end))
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
        _Block(start, position, name, pairs, can_be_cut=bool(pairs), spans=spans),
        needs_function=True,
    )
    if isinstance(block, _Refusal):
        function_end = _FUNCTION_CLOSE_RE.match(text, position)
        if block.code == UNREADABLE and pairs and function_end is not None:
            following = NATIVE_OPENER_RE.search(text, function_end.end())
            if _PARAMETER_CLOSE_RE.search(
                text, function_end.end(), following.start() if following else len(text)
            ):
                # XML in the value ended it. The same call again fails again.
                block.code = XML_CLOSERS
        return block
    if block.repaired and pairs:
        # A call with no end of its own: a tag in a value shows a cut.
        if any(_NATIVE_TAG_RE.search(value) for _, value in pairs):
            return _Refusal(
                start, MARKUP_IN_VALUE, "tool-call markup in a value", cut=True
            )
        # The reply ends at the last closing tag that was read. That tag can
        # belong to an XML element inside the value.
        value = pairs[-1][1]
        if len(_XML_PARAMETER_RE.findall(value)) > value.count("</parameter>"):
            return _Refusal(start, MARKUP_IN_VALUE, "tool-call markup in a value")
    return block


def _original_json(
    block: _Block, text: str, values: OriginalValues
) -> dict[str, Any] | None:
    """The JSON object of ``block`` with the markers back in its strings."""
    start, end = block.spans[0]
    parts, position, changed = [], start, False
    for string in _JSON_STRING_RE.finditer(text, start, end):
        original = None if string[1] else values.original(
            string.start() + 1, string.end() - 1
        )
        if original is not None:
            parts.extend((text[position : string.start() + 1], original))
            position, changed = string.end() - 1, True
    if not changed:
        return None
    read = _read_json("".join((*parts, text[position:end])), 0)
    if read is None:
        values.lost = True
        return None
    if not block.json_call:
        return read[0]
    call = _json_call(read[0])
    return None if call is None else call[1]


def _original_arguments(
    block: _Block,
    text: str,
    convert: Convert,
    values: OriginalValues,
    arguments: dict[str, Any],
    mismatch: str | None,
) -> dict[str, Any]:
    """``arguments`` with the chat markers that the values had.

    The call was accepted without them. A value that agrees with its type only
    without its markers stays without them."""

    def read(raw: Any) -> dict[str, Any] | None:
        try:
            _, found, problem = convert(block.name, raw)
        except TwoReadings:
            return None
        same = problem == mismatch and found.keys() == arguments.keys()
        return found if same else None

    if isinstance(block.raw, dict):
        raw = _original_json(block, text, values)
        if raw is None:
            return arguments
        found = read(raw)
        values.lost = values.lost or found is None
        return arguments if found is None else found
    marked = {
        index: _inner(original)
        for index, span in enumerate(block.spans)
        if (original := values.original(*span)) is not None
    }
    if not marked:
        return arguments
    pairs = list(block.raw)
    for index, value in marked.items():
        pairs[index] = (pairs[index][0], value)
    if (found := read(pairs)) is not None:
        return found
    pairs = list(block.raw)
    for index, value in marked.items():
        plain, pairs[index] = pairs[index], (pairs[index][0], value)
        if (found := read(pairs)) is None:
            pairs[index] = plain
            values.lost = True
        else:
            arguments = found
    return arguments


def native_block_end(text: str, start: int) -> tuple[int | None, bool]:
    """(the end of a complete, clean block at ``start`` or None, and whether
    more text cannot change that)."""
    block = read_block(text, start)
    if isinstance(block, _Refusal):
        return None, not block.at_end
    return (None, False) if block.repaired else (block.end, True)


def _has_orphan_closer(text: str) -> bool:
    """True when ``text`` closes an element that it did not open.

    Only a native opener that stands where a call has it counts: at the start
    of a line, directly behind an other tag, or with its function on the next
    line. One in a sentence is prose, and must not hide the closing tag of a
    call that was cut. Inline code is prose too: a real tag never has it. A
    JSON object shows its own end, so the tags in it are only text."""
    parts, position = [], 0
    while (opener := NATIVE_OPENER_RE.search(text, position)) is not None:
        end = opener.end()
        if opener.group().endswith("{"):
            read = _read_json(text, end - 1)
            if read is not None:
                parts.append(text[position:end])
                position = read[1]
                continue
        parts.append(text[position:end])
        position = end
    text = _without_inline_code("".join((*parts, text[position:])))
    depth = {"tool_call": 0, "function": 0, "parameter": 0}
    end, structure = 0, True
    position = 0
    while (tag := TAG_RE.search(text, position)) is not None:
        position = tag.end()
        name = tag.group().lower()
        kind = _TAG_KIND_RE.search(name).group()
        start = tag.start()
        between = text[end:start]
        behind_tag = structure and not between.strip()
        # A tag before ``between`` on the same line is text in this line.
        in_line = end > 0 and "\n" not in between
        in_line = in_line or bool(between.rpartition("\n")[2].strip())
        end, structure = tag.end(), True
        if name.startswith("</"):
            depth[kind] -= 1
            if depth[kind] < 0:
                return True
            continue
        if name == "<tool_call>" or "=" in name.split(" ")[0]:
            if (
                in_line and not behind_tag and not _CALL_LAYOUT_RE.match(text, start)
            ) or _NAMELESS_RE.match(text, start):
                structure = False
                if NATIVE_OPENER_RE.match(text, start):
                    block = read_block(text, start)
                    if isinstance(block, _Block) and not block.repaired:
                        # A whole call in a sentence has its own closing tags.
                        position = end = block.end
                        structure = True
                continue
        depth[kind] += 1
    return False


def _without_inline_code(text: str) -> str:
    """``text`` with spaces for its inline code: each index stays the same."""
    return _INLINE_CODE_RE.sub(lambda code: " " * len(code.group()), text)


def _without_code(text: str) -> str:
    """``text`` without its inline code and its closed code fences. A fence
    that does not close hides nothing."""
    lines = text.splitlines(keepends=True)
    opened = None
    for index, line in enumerate(lines):
        mark = line.strip()
        if opened is None:
            if mark.startswith("```") and "`" not in mark.lstrip("`"):
                opened = index
        elif mark.startswith("```") and not mark.strip("`"):
            lines[opened : index + 1] = [""] * (index + 1 - opened)
            opened = None
    return _without_inline_code("".join(lines))


def _other_call_end(text: str, call: re.Match[str]) -> int | None:
    """The end of a complete call in an other format, or None."""
    position = call.end()
    form = next(name for name in _OTHER_ENDS if call.group(name) is not None)
    if form == "json":
        read = _read_json(text, position)
        if read is None:
            return None
        end = re.compile(_OTHER_ENDS[form]).match(text, read[1])
    else:
        closer = _OTHER_ENDS[form].format(re.escape(call.group(form)))
        end = re.compile(closer, re.IGNORECASE).search(text, position)
    return None if end is None else end.end()


def _other_calls(text: str) -> list[tuple[int, int]]:
    """Where the complete calls in an other format stand in prose."""
    prose = _without_inline_code(text)
    found = []
    position = 0
    while (call := _OTHER_CALL_RE.search(prose, position)) is not None:
        end = _other_call_end(text, call)
        if end is not None:
            found.append((call.start(), end))
        position = end or call.end()
    return found


def _cut_out(text: str, spans: list[tuple[int, int]], end: int) -> str:
    """``text`` up to ``end`` without ``spans``."""
    parts, position = [], 0
    for start, stop in spans:
        if start < end:
            parts.append(text[position:start])
            position = stop
    return "".join((*parts, text[position:end]))


def _ends_behind_native_calls(text: str, call: re.Match[str], start: int) -> bool:
    """True when the end of the bracket ``call`` stands behind the native
    blocks at ``start``: they are then an example inside a broken value."""
    if call["json"] is None:
        return False  # The end of the other forms is searched in all the text.
    while NATIVE_OPENER_RE.match(text, start):
        block = read_block(text, start)
        if isinstance(block, _Refusal):
            break
        start = _TEXT_RE.search(text + "x", block.end).start()
    return _BRACKET_END_RE.search(text, start) is not None


def other_call_start(text: str, end: int) -> int:
    """Where a call in an other format begins in the prose in front of
    ``end``, or -1. The strict reader must see it with the native call."""
    call = _OTHER_CALL_RE.search(_without_inline_code(text[:end]))
    return -1 if call is None else call.start()


def _find_first_call(
    text: str,
) -> tuple[int | None, list[tuple[int, int]], _Refusal | None]:
    """(the first native opener that is not inside a call of an other format,
    the complete calls of other formats in front of it, a refusal)."""
    others: list[tuple[int, int]] = []
    position = 0
    first = NATIVE_OPENER_RE.search(text)
    prose = _without_inline_code(text[: first.start()]) if first else ""
    checked, ends_behind = -1, False
    while first is not None:
        call = _OTHER_CALL_RE.search(prose, position)
        if call is None:
            break
        end = _other_call_end(text, call)
        if end is None:
            # A call that never ends is only text. All the brackets in front
            # of one native call have the same answer.
            if call["json"] is not None and checked != first.start():
                checked = first.start()
                ends_behind = _ends_behind_native_calls(text, call, checked)
            if call["json"] is not None and ends_behind:
                return first.start(), others, _Refusal(
                    call.start(), OTHER_FORMAT, "unclosed call in another format"
                )
            position = call.end()
            continue
        others.append((call.start(), end))
        position = end
        if end > first.start():
            first = NATIVE_OPENER_RE.search(text, end)
            prose = " " * end + _without_inline_code(
                text[end : first.start() if first else len(text)]
            )
    return (None if first is None else first.start()), others, None


def _spaced_calls(prose: str, text: str, end: int) -> list[tuple[int, int]]:
    """Where the complete calls behind a ``<tool_call >`` in a sentence stand,
    from the begin of the text to ``end``. Such a call is not sent.

    A JSON object there is an example in prose. It counts only when it goes on
    behind ``end``: the first opener is then a part of it."""
    found: list[tuple[int, int]] = []
    position = 0
    while (tag := _SPACED_OPEN_RE.search(prose, position, end)) is not None:
        block = read_block(text, tag.start(), tag.end())
        position = tag.end()
        if isinstance(block, _Block) and not block.repaired:
            if not text.startswith("{", tag.end()) or block.end > end:
                found.append((tag.start(), block.end))
            position = block.end
    return found


def is_prose(text: str) -> bool:
    """True when ``text`` has a letter or a digit outside the protocol tags.
    A full stop or the end of a code fence behind a call is no prose."""
    return any(char.isalnum() for char in _PROTOCOL_TAG_RE.sub(" ", text))


@lru_cache(maxsize=1)
def _last_call_end(text: str) -> int:
    """The end of the last "</tool_call>", or -1. One reading asks this for each
    refused block of the same text."""
    ends = [end.end() for end in _CLOSE_TAG_RE.finditer(text)]
    return ends[-1] if ends else -1


def _behind_refused_block(text: str, start: int, code: str) -> int | None:
    """Where the text behind the refused block at ``start`` begins, or None."""
    opener = NATIVE_OPENER_RE.match(text, start)
    if opener is None:
        return start  # Only the tag, in prose: it began no call.
    last = _last_call_end(text)
    if last > opener.end():
        # Markup in a value: the first end tags can stand in that value.
        if code == MARKUP_IN_VALUE:
            return last
        return _CLOSE_TAG_RE.search(text, opener.end()).end()
    function = _FUNCTION_RE.match(text, _OPEN_RE.match(text, start).end())
    if function and text[function.end() : function.end() + 1] not in ("", "<", "{"):
        return function.end()  # "<function=NAME> and so on" is a sentence.
    return None


def _prose_and_calls(text: str, position: int) -> tuple[str, int]:
    """(the prose from ``position`` on, the calls that stand in it)."""
    parts, count = [], 0
    while (opener := NATIVE_OPENER_RE.search(text, position)) is not None:
        parts.append(text[position : opener.start()])
        count += 1
        block = read_block(text, opener.start())
        end = (
            _behind_refused_block(text, opener.start(), block.code)
            if isinstance(block, _Refusal)
            else block.end
        )
        if end is None:
            break  # The rest can be the inside of a value.
        position = end
    else:
        parts.append(text[position:])
    # Joined on one line, the parts could make a new call.
    prose = "\n".join(part.strip() for part in parts if part.strip())
    return _cut_out(prose, _other_calls(prose), len(prose)), count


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
    names: Collection[str] = (),
    thinking: bool = True,
    values: OriginalValues | None = None,
) -> NativeTurn:
    """Read ``text`` from its first native opener to the end of the turn.

    ``model_ended`` is False when something else than the end token of the
    model ended the turn (a stop string, the token limit, a cancel): no call
    from the first one with a value on is then sent. ``names``: the tools of
    the request. A call in an other format is never sent, only reported.
    ``values`` gives the chat markers back that ``text`` does not have: they
    change no decision, only the arguments of a sent call.
    """
    if NATIVE_OPENER_RE.search(text) is None:
        return NativeTurn(before=text)
    first, others, refusal = _find_first_call(text)
    begin = len(text) if first is None else first
    if refusal is not None:
        begin = refusal.start
    blocks: list[_Block] = []
    # Prose can name the tags in inline code.
    prose = _without_inline_code(text[:begin])
    for start, end in others:
        prose = prose[:start] + " " * (end - start) + prose[end:]
    for start, end in _spaced_calls(prose, text, begin):
        if end > begin:
            # The first opener stands in a value of this call.
            begin, prose = start, prose[:start]
            refusal = _Refusal(start, OTHER_FORMAT, "a call with a blank in its tag")
            break
        others.append((start, end))
        prose = prose[:start] + " " * (end - start) + prose[end:]
    others.sort()
    if (broken := _OPEN_RE.search(prose)) and _CLOSE_TAG_RE.search(
        prose, broken.end()
    ):
        # A whole block in front of the first call that is no call.
        begin = broken.start()
        refusal = _Refusal(begin, UNRECOGNIZED, "unrecognized <tool_call> payload")
    turn = NativeTurn(before=_cut_out(text, others, begin))
    # The chat template has prose only in front of the calls. With prose behind
    # a call, that call can be an example: no call of the turn is then sent.
    prose_behind = False
    position = begin
    while refusal is None:
        if (found := _TEXT_RE.search(text, position)) is None:
            break
        start = found.start()
        if (other := _OTHER_CALL_RE.match(text, start)) is not None:
            end = _other_call_end(text, other)
            if end is not None:
                others.append((start, end))
                position = end
                continue
        if (think := _THINK_CLOSE_RE.match(text, start)) is not None:
            if (
                not thinking
                and blocks
                and blocks[-1].can_be_cut
                and _THINK_THEN_CALL_RE.match(text, start)
            ):
                # Without thinking, the model does not close it. The tag is
                # then text of a value, and that value was cut.
                refusal = _Refusal(
                    blocks.pop().start, MARKUP_IN_VALUE, "think tag behind a value"
                )
                break
            position = think.end()  # A lone tag between two calls is no text.
            continue
        if _OPEN_RE.match(text, start) is None:
            following = NATIVE_OPENER_RE.search(text, start)
            gap = text[start : following.start() if following else len(text)]
            spans = _other_calls(gap)
            behind = _cut_out(gap, spans, len(gap))
            # In front of a next call, marks such as the end of a fence count too.
            prose_behind = bool(blocks) and (
                is_prose(behind)
                or following is not None
                and bool(_PROTOCOL_TAG_RE.sub("", behind).strip())
            )
            if _CLOSING_TAGS_RE.search(gap):
                # A clean call has its own closing tags: a value was cut.
                refusal = _Refusal(
                    start, MARKUP_IN_VALUE, "orphan closing tags", cut=True
                )
            elif following and not prose_behind:
                refusal = _Refusal(start, TEXT_BETWEEN, "text between tool calls")
            elif _has_orphan_closer(gap):
                refusal = _Refusal(start, MARKUP_IN_VALUE, "orphan closing tags")
            elif (
                blocks
                and blocks[-1].names_a_tag()
                and _NATIVE_TAG_RE.search(_without_code(gap))
            ):
                # The value names a tag and a lone tag stands behind the call:
                # the three closing tags were possibly text of that value.
                refusal = _Refusal(
                    start, MARKUP_IN_VALUE, "tool-call tag behind a call", cut=True
                )
            else:
                others.extend((start + a, start + b) for a, b in spans)
                turn.after = behind
                if prose_behind:
                    refusal = _Refusal(start, TEXT_BEHIND, "text behind a tool call")
            break
        if _END_RE.match(text, start + len("<tool_call>")):
            break  # A lone opener at the end: no call was begun.
        block = read_block(text, start)
        if isinstance(block, _Refusal):
            refusal = block
            break
        wrong_type = False
        try:
            name, arguments, mismatch = convert(block.name, block.raw)
        except TwoReadings as exc:
            if exc.code != WRONG_TYPE:
                refusal = _Refusal(start, exc.code, exc.detail, declared=exc.declared)
                break
            wrong_type = True
            name, arguments, mismatch = block.name, {}, exc.detail
        if names and name not in names and any(b.can_be_cut for b in blocks):
            # An example with an invented name behind a cut value has the same
            # text as a good call with an invented call behind it.
            refusal = _Refusal(start, UNDECLARED_TOOL, f"no tool '{name}'", cut=True)
            break
        if block.repaired and (not repair_unclosed or mismatch):
            refusal = _Refusal(start, UNCLOSED, mismatch or "unclosed <tool_call> block")
            break
        blocks.append(block)
        position = block.end
        if wrong_type:
            # Only this call is refused: its end is clear.
            turn.reason, turn.detail = WRONG_TYPE, mismatch
            continue
        if values is not None:
            arguments = _original_arguments(
                block, text, convert, values, arguments, mismatch
            )
            turn.markers_lost = values.lost
        block.call = (name, arguments)
        turn.mismatch = turn.mismatch or mismatch

    if refusal is not None and blocks and not prose_behind and not refusal.cut:
        # A refused block, and prose behind it: also the calls in front of it can
        # be examples.
        behind_at = _behind_refused_block(text, refusal.start, refusal.code)
        prose_behind = behind_at is not None and is_prose(
            _prose_and_calls(text, behind_at)[0]
        )
        if prose_behind:
            refusal = _Refusal(behind_at, TEXT_BEHIND, refusal.detail)
    if not model_ended and not prose_behind:
        # The closing tags that show a cut value can be missing, so no call
        # from the first one with a value on is safe.
        at = None if refusal is None else refusal.start
        for index, block in enumerate(blocks):
            if block.raw:
                at = block.start
                turn.after = ""
                del blocks[index:]
                break
        if at is not None:
            detail = refusal.detail if refusal else "the reply was cut off"
            refusal = _Refusal(at, CUT_REPLY, detail)
    if refusal is None:
        turn.calls = [block.call for block in blocks if block.call]
        turn.lost = len(blocks) - len(turn.calls) + len(others)
        if others and turn.reason is None:
            turn.reason, turn.detail = OTHER_FORMAT, "a call in another format"
        _count_lost_first(turn, blocks, others)
        return turn
    start = refusal.start
    turn.reason, turn.detail = refusal.code, refusal.detail
    turn.declared = refusal.declared
    # An example with an invented name also shows that a value was cut.
    following = NATIVE_OPENER_RE.search(text, refusal.start)
    name = following and block_tool_name(text, following.start())
    orphan = (
        refusal.cut
        or _has_orphan_closer(text[refusal.start :])
        or bool(names and name and convert(name, {})[0] not in names)
        # Such a value in front of a refusal can be the cut one.
        or any(block.may_be_cut() for block in blocks)
        # The real end of a cut call can stand behind the refusal. With a tag in
        # any value, the cut one can also be a value in front that names none.
        or (
            any(block.names_a_tag() for block in blocks)
            and _PARAMETER_CLOSE_RE.search(text, refusal.start) is not None
        )
    )
    if prose_behind:
        # Each call in front of the prose is refused, also a clean one. Only a
        # loose closing tag behind the prose shows that it is text of a value.
        orphan = _has_orphan_closer(text[refusal.start :])
        start = blocks[0].start
        blocks.clear()
        turn.after, count = _prose_and_calls(text, start)
        if orphan:
            turn.reason, turn.declared, turn.after = MARKUP_IN_VALUE, (), ""
    elif orphan and model_ended:
        # Some value before this point was cut. The first block with a value
        # can be that block, so no block from there on is safe.
        if turn.reason != UNDECLARED_TOOL:
            turn.reason, turn.declared = MARKUP_IN_VALUE, ()
        for index, block in enumerate(blocks):
            if block.can_be_cut:
                start = block.start
                del blocks[index:]
                break
    turn.calls = [block.call for block in blocks if block.call]
    if not turn.calls:
        turn.mismatch = None
    if turn.reason in (MARKUP_IN_VALUE, OTHER_FORMAT) or orphan:
        # All the text from there on can be one call.
        turn.lost, turn.at_least = 1, True
    elif prose_behind:
        turn.lost = count
    else:
        turn.lost, turn.at_least = _count_calls(text, start)
        turn.lost = max(1, turn.lost)
        turn.at_least = turn.at_least or turn.reason in (
            UNDECLARED,
            OPEN_PARAMETER,
        )
    turn.lost += sum(
        other < start or turn.reason == TEXT_BEHIND for other, _ in others
    )
    turn.lost += len(blocks) - len(turn.calls)
    _count_lost_first(turn, blocks, others)
    return turn


def block_tool_name(text: str, start: int) -> str | None:
    """The tool name of the block whose ``<tool_call>`` is at ``start``.

    None when the text only names the tags: a call has a tag, a JSON object
    or a new line behind its function tag, and not a sentence."""
    position = _OPEN_RE.match(text, start).end()
    if text.startswith("{", position):
        name = _JSON_NAME_RE.search(text, position, position + 512)
        return name and name.group(1)
    function = _FUNCTION_RE.match(text, position)
    if function is None:
        return None
    rest = text[function.end() : function.end() + 1]
    if rest and rest not in "<{" and "\n" not in function.group():
        return None
    return function.group(1) or function.group(2)


def _blocks_in_reasoning(
    text: str, names: Collection[str] = ()
) -> tuple[list[tuple[str, int, int]], int]:
    """((name, start, end) of each whole block, where the scan ended). With
    ``names``, a real call behind the open header of an example counts."""
    declared = {name.lower() for name in names}
    blocks: list[tuple[str, int, int]] = []
    position = 0
    while (opener := NATIVE_OPENER_RE.search(text, position)) is not None:
        start, position = opener.start(), opener.end()
        if opener.group().endswith("{"):
            block = read_block(text, start)
            if isinstance(block, _Block) and not block.repaired:
                position = block.end
                blocks.append((block.name, start, position))
            continue
        whole = _BLOCK_IN_TEXT_RE.match(text, start)
        if whole is not None:
            name = whole.group(1) or whole.group(2)
            if (
                declared
                and name.lower() not in declared
                and NATIVE_OPENER_RE.search(text, position, whole.end())
            ):
                continue
            position = whole.end()
            blocks.append((name, start, position))
        elif _CLOSE_TAG_RE.search(text, position) is None:
            return blocks, start
    return blocks, position


def calls_left_in_reasoning(text: str, names: Collection[str]) -> int:
    """How many whole blocks of a declared tool stand in the reasoning."""
    declared = {name.lower() for name in names}
    return sum(
        name.lower() in declared for name, _, _ in _blocks_in_reasoning(text, names)[0]
    )


def ends_a_call(text: str) -> bool:
    """True when ``text`` has a closing tag of a native call."""
    return _CLOSER_RE.search(text) is not None


def has_orphan_closer(text: str) -> bool:
    return _has_orphan_closer(text)


def begins_a_call(text: str, names: Collection[str]) -> bool:
    """True when ``text`` begins a native call of a declared tool."""
    declared = {name.lower() for name in names}
    return any(
        (block_tool_name(text, opener.start()) or "").lower() in declared
        for opener in NATIVE_OPENER_RE.finditer(text)
    )


def has_rest_of_a_call(text: str) -> bool:
    """True when an answer has the closing tags of a call that it did not
    open: a "</think>" in a value then ended the thinking."""
    first = _OPEN_RE.search(text)
    rest = text[: first.start()] if first else text
    return _REST_OF_CALL_RE.search(_without_inline_code(rest)) is not None


def _ends_a_code_example(
    text: str, end: int, blocks: Collection[tuple[str, int, int]]
) -> bool:
    """True when the marks at ``end`` close a code fence or inline code that was
    opened in front of them. What a value in ``blocks`` opens does not count."""
    front, position = "", 0
    for _name, start, stop in blocks:
        front += text[position:start] + "\n"
        position = stop
    front += text[position:end]
    behind = text[end:]
    if behind.startswith("`") and not behind.startswith("```"):
        return "`" in front
    return bool(_FENCE_RE.search(behind)) and len(_FENCE_RE.findall(front)) % 2 == 1


def lost_calls_in_reasoning(
    text: str, *, answered: bool, closed: bool = False, names: Collection[str] = ()
) -> int:
    """Whole blocks that stayed in the reasoning, but were possibly calls.

    A block with text behind it is an example. It counts only when the turn
    then gave no answer and no call. With ``closed``, "</think>" ended the
    reasoning, so a block at its end is a draft of what followed. Without it,
    a call of a declared tool that the reply does not end was cut.
    """
    blocks, scanned = _blocks_in_reasoning(text, names)
    declared = {name.lower() for name in names}
    lost = 0
    if answered and not closed:
        # A call that cannot be read, and then the turn went on with a call.
        lost = sum(
            name.lower() in declared and isinstance(read_block(text, start), _Refusal)
            for name, start, _ in blocks
        )
    opener = NATIVE_OPENER_RE.match(text, scanned)
    if opener is not None and not closed and "\n```" not in text[scanned:]:
        name = block_tool_name(text, scanned)
        lost += (name or "").lower() in {known.lower() for known in names}
    if not blocks:
        return lost
    for _name, _start, end in blocks:
        rest = text[end : end + 256].lstrip()
        if (not rest or _OPEN_RE.match(rest)) and not (closed and answered):
            lost += 1
    # More closing tags than blocks: the rest of a real call whose value held an
    # example. In a closed thinking, only marks or lone tags can stand behind
    # them. With prose behind them, or in a code example, they are only text
    # about the format.
    closers = [found.end() for found in _CLOSING_TAGS_RE.finditer(text)]
    rest = len(closers) > len(blocks) and (
        not closed
        or not is_prose(text[closers[-1] :])
        and closers[-1] not in {end for _, _, end in blocks}
        and not _ends_a_code_example(text, closers[-1], blocks)
    )
    return lost or int(not answered or rest)


def value_closed(text: str, start: int, end: int) -> bool:
    """True when the last value of the block at ``start`` is closed in front of
    ``end``, with only closing tags behind it."""
    begin = None
    for begin in _PARAMETER_BEGIN_RE.finditer(text, start, end):
        pass
    if begin is None:
        return False
    closer = _PARAMETER_CLOSE_RE.search(text, begin.end(), end)
    return closer is not None and not (
        _CLOSER_RE.sub("", text[closer.end() : end]).strip()
    )


def no_open_value(text: str, start: int, end: int) -> bool:
    """True when a closing tag stands behind the last ``<parameter=KEY>`` of
    the block at ``start``, in front of ``end``."""
    begin = None
    for begin in _PARAMETER_BEGIN_RE.finditer(text, start, end):
        pass
    return begin is None or (
        _PARAMETER_CLOSE_RE.search(text, begin.end(), end) is not None
    )


def without_spaced_openers(text: str) -> str:
    """``<tool_call >`` as ``<tool_call>``, only where it begins a line and a
    call that can be read. A tag in a value or in prose does not change."""
    if _SPACED_OPEN_RE.search(text) is None:
        return text
    position = 0
    while (opener := _ANY_OPENER_RE.search(text, position)) is not None:
        start = opener.start()
        spaced = opener.group(1) is not None
        if spaced and not (
            begins_line(text, start) and SPACED_OPENER_RE.match(text, start)
            if start
            else _SPACED_FIRST_RE.match(text)
        ):
            position = start + len("<tool_call")
            continue
        plain = text[: opener.start(1)] + text[opener.end(1) :] if spaced else text
        block = read_block(plain, start)
        if isinstance(block, _Block):
            text, position = plain, block.end
        elif spaced:
            position = start + len("<tool_call")
        else:
            break  # The rest can be the inside of a value.
    return text


def value_begins(text: str, start: int, end: int) -> bool:
    """True when the block at ``start`` begins a value in front of ``end``, so
    that the text at ``end`` can be a part of that value."""
    position = _OPEN_RE.match(text, start).end()
    if text.startswith("{", position):
        return _JSON_KEY_RE.match(text, position) is not None
    return (
        _PARAMETER_BEGIN_RE.search(text, position, end) is not None
        or _FUNCTION_JSON_RE.match(text, position) is not None
    )
