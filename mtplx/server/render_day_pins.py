"""Which date each conversation's prompt carries.

MTPLX writes "Today's date is ..." into its tool contract, near the start of
the prompt. A conversation that gets another date there loses its saved prompt
from that point on (2026-12-24: 369,541 of 371,589 tokens were read again). So
the date a conversation started with stays with it, in this map.

The file sits beside the SSD session cache, because it is of use only as long
as that cache is. It holds a hash, a date and a last-use time per
conversation, and no prompt text. Every file error is ignored: the pins then
live in memory only, and a request never fails because of them.
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)


@dataclass
class _Pin:
    day: str
    last_use: float
    saved_use: float  # the last use the file knows, or was last offered


class RenderDayPins:
    FILENAME = "render-days.json"
    #: A saved prompt this old is of no use, so neither is its date.
    TTL_S = 48 * 3600.0
    #: How old the last-use time in the file may get.
    SAVE_INTERVAL_S = 3600.0
    MAX_ENTRIES = 2048

    def __init__(self, max_entries: int = MAX_ENTRIES) -> None:
        self._max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._pins: dict[str, _Pin] = {}
        self._path: Path | None = None
        self._seen: tuple[int, int, int] | None = None
        self._warned = False

    def configure(self, directory: str | Path | None) -> None:
        """Keep the pins in ``directory`` too, or in memory only with None."""
        with self._lock:
            self._path = Path(directory) / self.FILENAME if directory else None
            self._seen = None

    def day(
        self,
        key: str,
        *,
        today: str,
        now: float,
        restart_after_s: float | None = None,
        store: bool = True,
    ) -> str:
        """The date of conversation ``key``: its pin, or ``today``, which then
        becomes its pin.

        ``restart_after_s`` is given for a request that opens a conversation:
        a pin unused for longer belongs to an earlier one that began with the
        same words. ``store=False`` only looks.
        """
        with self._lock:
            pin = self._live(key, now)
            if pin is None and self._merge_file(now):
                # Another server on this directory, or this one before a
                # restart, may have pinned it.
                pin = self._live(key, now)
            if (
                pin is not None
                and restart_after_s is not None
                and now - pin.last_use > restart_after_s
            ):
                pin = None
            if not store:
                return today if pin is None else pin.day
            if pin is None:
                self._pins[key] = _Pin(today, now, now)
                self._save(now)
                return today
            pin.last_use = now
            if now - pin.saved_use > self.SAVE_INTERVAL_S:
                self._save(now)
            return pin.day

    def _live(self, key: str, now: float) -> _Pin | None:
        pin = self._pins.get(key)
        return pin if pin is not None and self._fresh(pin.last_use, now) else None

    def _fresh(self, last_use: float, now: float) -> bool:
        # abs(): a time far in the future (a clock that was set back) must
        # not keep a pin forever.
        return abs(now - last_use) <= self.TTL_S

    def _signature(self) -> tuple[int, int, int] | None:
        if self._path is None:
            return None
        try:
            stat = self._path.stat()
        except OSError:
            return None
        return stat.st_mtime_ns, stat.st_size, stat.st_ino

    def _merge_file(self, now: float) -> bool:
        """Take in the file's pins if it changed since the last look."""
        signature = self._signature()
        if signature is None or signature == self._seen:
            return False
        self._seen = signature
        try:
            payload: Any = json.loads(self._path.read_bytes())  # type: ignore[union-attr]
        except (OSError, ValueError, RecursionError):
            return False
        items = payload.get("pins") if isinstance(payload, dict) else None
        if not isinstance(items, dict):
            return False
        for key, value in items.items():
            if not (isinstance(value, list) and len(value) == 2):
                continue
            day, last_use = value
            if (
                not isinstance(day, str)
                or isinstance(last_use, bool)
                or not isinstance(last_use, (int, float))
                or not math.isfinite(last_use)
                or not self._fresh(last_use, now)
            ):
                continue
            known = self._pins.get(key)
            if known is None or known.last_use < last_use:
                self._pins[key] = _Pin(day, float(last_use), float(last_use))
        return True

    def _save(self, now: float) -> None:
        self._merge_file(now)  # a write must not drop another server's pins
        newest = sorted(
            (item for item in self._pins.items() if self._fresh(item[1].last_use, now)),
            key=lambda item: item[1].last_use,
            reverse=True,
        )
        self._pins = dict(newest[: self._max_entries])
        if self._path is None:
            return
        for pin in self._pins.values():
            # Set even when the write fails, so that a read-only directory is
            # not tried again on each request.
            pin.saved_use = pin.last_use
        payload = {"pins": {key: [p.day, p.last_use] for key, p in self._pins.items()}}
        temporary: str | None = None
        try:
            handle, temporary = tempfile.mkstemp(
                prefix=f".{self.FILENAME}.", dir=self._path.parent
            )
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                json.dump(payload, file)
            os.replace(temporary, self._path)
            self._seen = self._signature()
        except OSError as exc:
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass
            if not self._warned:
                self._warned = True
                LOGGER.warning(
                    "conversation dates are kept in memory only, %s is not writable: %s",
                    self._path,
                    exc,
                )
