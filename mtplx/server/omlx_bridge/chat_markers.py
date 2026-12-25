# SPDX-License-Identifier: Apache-2.0
"""Chat markers in the text of a reply.

``<|im_start|>`` and its like are control text outside a tool-call value, and
text of a file inside one. Only the strict reader knows where the values are,
and a marker must never change what it decides. So the markers go out of the
text first, every decision uses the text without them, and the original text
comes back only in the values of a call that is sent.

The blanks in ``<tool_call >`` go the same way where that tag begins a line and
a call, so that it is read as ``<tool_call>``. In a sentence it is only text.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import accumulate

_START = "<|im_start|>"
_THIRD = "<|third_empty|>"
_MARKERS = (_START, "<|im_end|>", _THIRD)
_PREFIXES = frozenset(m[:n] for m in _MARKERS for n in range(1, len(m)))
# The role and the blanks behind the start marker belong to it.
_ROLES = ("system", "user", "assistant", "tool")
_ROLE_PREFIXES = frozenset(r[:n] for r in _ROLES for n in range(1, len(r)))
_ROLE_READ = "read"
_OPENER = "<tool_call"
# The one rule for a tag with blanks, also for the strict reader.
SPACED_OPENER_RE = re.compile(
    r"<tool_call(\s+)>(?=\s*(?:<function[=\s>]"
    r"|\{\s*\"(?:name|tool|function|call|arguments|args|parameters|id|type)\"\s*:))",
    re.IGNORECASE,
)
# The same, when more text must decide it.
_SPACED_BEGIN_RE = re.compile(
    r"<tool_call(\s+(?:>\s*(?:<[a-z]{0,8}|\{\s*(?:\"[a-z]{0,10}(?:\"\s*)?)?)?)?)\Z",
    re.IGNORECASE,
)
# Behind one of these, a call can begin on the same line.
_CLOSER_RE = re.compile(r"(?:</tool_call>|</think>)\s{0,32}\Z", re.IGNORECASE)
# Room for the text of _CLOSER_RE and the "<tool_call" behind it.
_SEEN = 64


def begins_line(text: str, start: int, *, in_line: bool = False) -> bool:
    """True when a call can begin at ``start``: only blanks stand in front of
    it on its line, or a closing tag. ``in_line``: ``text`` begins in a line."""
    at = start
    while at and text[at - 1].isspace() and text[at - 1] != "\n":
        at -= 1
    if text[at - 1] == "\n" if at else not in_line:
        return True
    return _CLOSER_RE.search(text[max(0, start - _SEEN) : start]) is not None


class ChatMarkers:
    """Removes the markers from text that arrives in pieces, until none is
    left: a marker inside a marker goes too. Each character is read once."""

    def __init__(self, *, calls: bool = False) -> None:
        # Read "<tool_call >" as "<tool_call>".
        self._calls = calls
        # The last text that went out, and blanks that wait for the next text.
        self._seen = ""
        self._waiting: list[str] = []
        # The line has text in front of ``_seen``.
        self._in_line = False
        self._length = 0
        # [position in the text, length] of the blanks that were taken out
        self.blanks: list[tuple[int, int]] = []
        self._source: list[str] = []
        self._source_length = 0
        self._plain: list[str] = []
        self._plain_length = 0
        # Text that can still become a marker, and where each begin of one
        # stands: [the part that was read, its start in the source].
        self._held: list[str] = []
        self._open: list[list] = []
        # None, or how much of a role was read behind a start marker.
        self._role: str | None = None
        self._role_text = ""
        # [position in the plain text, start and end in the source, whether
        # it is a turn marker]
        self.removed: list[list] = []
        # Where the reader's text begins, set by the splitter.
        self.native: NativeBegin | None = None

    @classmethod
    def of(cls, text: str, *, calls: bool = False) -> ChatMarkers:
        markers = cls(calls=calls)
        markers.feed(text)
        markers.finish()
        return markers

    @property
    def text(self) -> str:
        if len(self._plain) > 1:
            self._plain = ["".join(self._plain)]
        return self._plain[0] if self._plain else ""

    @property
    def length(self) -> int:
        return self._length

    def feed(self, piece: str) -> str:
        base = self._source_length
        self._source.append(piece)
        self._source_length += len(piece)
        out: list[str] = []
        index = 0
        while index < len(piece):
            if self._role is not None:
                if self._read_role(piece[index], base + index, out):
                    index += 1
                continue
            if not self._open:
                begin = piece.find("<", index)
                begin = len(piece) if begin < 0 else begin
                if begin > index:
                    self._release(piece[index:begin], out)
                    index = begin
                    continue
            self._read(piece[index], base + index, out)
            index += 1
        return self._keep(out, final=False)

    def finish(self) -> str:
        out: list[str] = []
        if self._role in _ROLES:
            self._role, self._role_text = None, ""
            self.removed[-1][2] = self._source_length
        if self._role is not None:
            self._end_role(self._source_length, out)
        self._release("", out)
        return self._keep(out, final=True)

    def _keep(self, out: list[str], *, final: bool) -> str:
        text = "".join(out)
        if self._calls:
            text = self._close_up(text, final=final)
        self._length += len(text)
        if text:
            self._plain.append(text)
        return text

    def _close_up(self, piece: str, *, final: bool) -> str:
        """``piece`` without the blanks in the tag that opens a call."""
        if not final and not piece:
            return ""
        if self._waiting and piece.isspace() and self._waiting[-1][-1].isspace():
            self._waiting.append(piece)  # More blanks decide nothing.
            return ""
        begin = len(self._seen)
        text = "".join((self._seen, *self._waiting, piece))
        self._waiting = []
        parts, position, length = [], begin, self._length
        if _OPENER in text.lower():
            for tag in SPACED_OPENER_RE.finditer(text):
                if tag.start(1) < begin or not begins_line(
                    text, tag.start(), in_line=self._in_line
                ):
                    continue
                parts.append(text[position : tag.start(1)])
                length += tag.start(1) - position
                self.blanks.append((length, tag.end(1) - tag.start(1)))
                position = tag.end(1)
            wait = None if final else _SPACED_BEGIN_RE.search(text)
            if (
                wait is not None
                and wait.start(1) >= begin
                and begins_line(text, wait.start(), in_line=self._in_line)
            ):
                self._waiting = [text[wait.start(1) :]]
                text = text[: wait.start(1)]
        out = "".join((*parts, text[position:]))
        seen = f"{self._seen}{out}"
        gone, self._seen = seen[:-_SEEN], seen[-_SEEN:]
        _, newline, line = gone.rpartition("\n")
        self._in_line = bool(line.strip()) or (self._in_line and not newline)
        return out

    def _with_blanks(self, position: int) -> int:
        """``position`` in the text that still had the blanks."""
        return position + sum(n for at, n in self.blanks if at < position)

    def _release(self, text: str, out: list[str]) -> None:
        out.extend(self._held)
        out.append(text)
        self._plain_length += len(self._held) + len(text)
        self._held.clear()
        self._open.clear()

    def _read(self, char: str, at: int, out: list[str]) -> None:
        if self._open:
            read, start = self._open[-1]
            read_now = read + char.lower()
            if read_now in _MARKERS:
                self._open.pop()
                del self._held[len(self._held) - len(read) :]
                turn = read_now != _THIRD
                while self.removed and self.removed[-1][1] >= start:
                    turn = self.removed.pop()[3] or turn
                position = self._plain_length + len(self._held)
                self.removed.append([position, start, at + 1, turn])
                if read_now == _START:
                    self._role = ""
                return
            if read_now in _PREFIXES:
                self._open[-1][0] = read_now
                self._held.append(char)
                return
        if char == "<":
            self._open.append([char, at])
            self._held.append(char)
            return
        self._release(char, out)

    def _read_role(self, char: str, at: int, out: list[str]) -> bool:
        """False when ``char`` does not belong to the start marker."""
        if self._role in _ROLES and not (char.isalnum() or char == "_"):
            self._role, self._role_text = _ROLE_READ, ""
            self.removed[-1][2] = at
        if char.isspace() and self._role in ("", _ROLE_READ):
            self.removed[-1][2] = at + 1
            return True
        if self._role != _ROLE_READ:
            role = self._role + char.lower()
            if role in _ROLES or role in _ROLE_PREFIXES:
                self._role = role
                self._role_text += char
                return True
        self._end_role(at, out)
        return False

    def _end_role(self, at: int, out: list[str]) -> None:
        """What was read is no role: it is text."""
        text, self._role, self._role_text = self._role_text, None, ""
        for index, char in enumerate(text):
            self._read(char, at - len(text) + index, out)

    def turn_marker_before(self, position: int | None) -> bool:
        if position is not None:
            position = self._with_blanks(position)
        return any(
            turn and (position is None or at <= position)
            for at, _, _, turn in self.removed
        )

    def values(
        self, text: str, first: int, front: int | None, *, complete: bool = True
    ) -> OriginalValues | None:
        """The way back to the source, or None when nothing was removed.

        ``text`` is what came out of the splitter, ``first`` its first native
        opener, and ``front`` how much the reader took out in front of its
        first value. None: its values do not stand in ``text`` as they are.
        ``complete`` is False when more text can have passed the splitter."""
        if not self.removed and not self.blanks:
            return None
        return OriginalValues(self, text, first, front, complete)

    def source(self) -> str:
        if len(self._source) > 1:
            self._source = ["".join(self._source)]
        return self._source[0] if self._source else ""


@dataclass
class NativeBegin:
    """The splitter passes the text from ``start`` on as it is, but at
    ``gap`` characters behind it, it writes one new line for ``skipped``
    characters (a "</think>" with its blanks)."""

    start: int
    gap: int | None = None
    skipped: int = 0


def _same_end(a: str, i: int, b: str, j: int) -> int:
    """How many characters in front of ``a[i]`` and ``b[j]`` are equal."""
    low, high = 0, min(i, j)
    while low < high:
        size = (low + high + 1) // 2
        if a[i - size : i - low] == b[j - size : j - low]:
            low = size
        else:
            high = size - 1
    return low


class OriginalValues:
    """Exact positions, no search: the text is compared from one position that
    is known in both texts. Where it is not equal, nothing is given back."""

    def __init__(
        self,
        markers: ChatMarkers,
        text: str,
        first: int,
        front: int | None,
        complete: bool,
    ) -> None:
        # A value went out that is possibly not the text of the source.
        self.lost = False
        self._source = markers.source()
        self._front = front or 0
        self._blank_at = [position for position, _ in markers.blanks]
        self._blanks = [0, *accumulate(length for _, length in markers.blanks)]
        self._at = [position for position, *_ in markers.removed]
        self._length = [
            0,
            *accumulate(stop - start for _, start, stop, _ in markers.removed),
        ]
        plain, native = markers.text, markers.native
        # (start, end, distance to the plain text) of each equal part
        self._parts: list[tuple[int, int, int]] = []
        if front is None or (native is None and not complete):
            return  # No position is known in both texts.
        if native is None:
            i, j = len(text.rstrip()), len(plain.rstrip())
        else:
            i, j = first, native.start
            end = len(text)
            gap = end if native.gap is None else min(end, first + native.gap)
            if plain.startswith(text[first:gap], j):
                self._parts.append((first, gap, j - first))
                behind = gap + 1
                resumed = j + (gap - first) + native.skipped
                if gap < end and plain.startswith(text[behind:], resumed):
                    self._parts.append((behind, end, resumed - behind))
        # A call that the splitter did not see as one, in front of the first.
        same = _same_end(text, i, plain, j)
        self._parts.append((i - same, i, j - i))

    def original(self, start: int, end: int) -> str | None:
        """The source of a value, or None when nothing was taken out of it."""
        start, end = start + self._front, end + self._front
        for first, last, distance in self._parts:
            if first <= start and end <= last:
                start, end = start + distance, end + distance
                left = bisect_left(self._blank_at, start)
                right = bisect_left(self._blank_at, end)
                start, end = start + self._blanks[left], end + self._blanks[right]
                low = bisect_left(self._at, start)
                high = bisect_right(self._at, end)
                if low == high and left == right:
                    return None
                return self._source[
                    start + self._length[low] : end + self._length[high]
                ]
        self.lost = True
        return None
