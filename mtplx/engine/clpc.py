"""F3 (opt-in): CLPC arms around the qwen4 verify round on the decode thread.

On this fork the qwen4 verify is an MLX compiled replay
(graphbank.CompiledVerifyBank.forward_fixed_m4), not a native engine site.
So the bracket is here in Python: ``verify_begin`` just before the verify
forward and ``verify_end`` after the verify outputs are evaluated, both on the
owner thread (generation.generate_mtpk).  The native executor scope stays for
any native site that sets ``clpc_track``.

``MTPLX_CLPC_ARM`` selects the arm, read once at import (and once in the
native init):

- unset: stock.  Every function here returns at once, no native call.
- ``off``: no workgroup and no policy call, but the decode thread is bound,
  named and sampled at request start and end, so the stock arm also gets
  per-request stamps.  The verify loop stays stock (no tracked encode).
- ``wg``: AudioWorkIntervalCreate workgroup, join plus one interval per verify
  round.
- ``wg_iv``: the same sequence on an os_workgroup_interval_create workgroup
  (SPI, dlsym).  A missing symbol or a null workgroup runs stock and is
  stamped (``clpc_create_status``).
- ``pri55``: no workgroup.  One THREAD_PRECEDENCE_POLICY call on the decode
  thread after the stock QoS pin, importance ``MTPLX_CLPC_PRI_IMPORTANCE``
  (default 24).

An unknown value is logged once and is ``off``.  The module-level functions of
``mtplx._engine`` are used: they never create or touch an ``Engine`` (the
state is a process singleton in the module).  A module without the bindings is
an error at import, never a silent fallback.
"""

from __future__ import annotations

import os
import sys
from typing import Any

from . import runtime as _runtime

ARMS = ("off", "wg", "wg_iv", "pri55")
_PRI_IMPORTANCE_DEFAULT = 24


def _read_arm() -> str | None:
    raw = os.environ.get("MTPLX_CLPC_ARM")
    if raw is None or raw == "":
        return None
    if raw in ARMS:
        return raw
    print(f"[clpc] unknown MTPLX_CLPC_ARM={raw!r}, off", file=sys.stderr)
    return "off"


def _read_importance() -> int:
    raw = os.environ.get("MTPLX_CLPC_PRI_IMPORTANCE")
    if raw is None or raw.strip() == "":
        return _PRI_IMPORTANCE_DEFAULT
    try:
        return int(raw.strip())
    except ValueError:
        print(
            f"[clpc] bad MTPLX_CLPC_PRI_IMPORTANCE={raw!r}, using {_PRI_IMPORTANCE_DEFAULT}",
            file=sys.stderr,
        )
        return _PRI_IMPORTANCE_DEFAULT


# runtime.mode() is the engine switch with all its off spellings (off, false,
# no, none, disable...). Importing runtime is cheap: mlx loads lazily.
ARM: str | None = _read_arm() if sys.platform == "darwin" and _runtime.mode() != "0" else None
# Armed: any arm value, also "off".  Unset is the stock path.
ENABLED: bool = ARM is not None
# Tracked verify encodes (the native interval scope and its per-verify sample).
# Not "off": the control arm keeps a stock verify loop and gets its decode
# thread stamps from the request start and end samples only.
TRACK: bool = ARM in ("wg", "wg_iv", "pri55")
# The workgroup arms.
WORKGROUP: bool = ARM in ("wg", "wg_iv")
PRI_IMPORTANCE: int = _read_importance() if ARM == "pri55" else _PRI_IMPORTANCE_DEFAULT

_native: Any = None

if ENABLED:
    try:
        _native = _runtime.native_module()
    except Exception as exc:  # EngineUnavailable: no module, no fallback
        raise ImportError(f"MTPLX_CLPC_ARM={ARM} but mtplx._engine is unavailable: {exc}") from exc
    if not hasattr(_native, "clpc_status"):
        raise ImportError(
            f"MTPLX_CLPC_ARM={ARM} but mtplx._engine has no clpc_status "
            f"(module {getattr(_native, '__file__', '?')}): build the native engine with the CLPC arm selector"
        )


def arm_label() -> str:
    """The effective arm for the stamp: ``unset`` or one of ``ARMS``."""
    return ARM if ARM is not None else "unset"


def bind_owner_thread() -> None:
    """Make the calling thread the decode thread (first bind wins): it is
    named, sampled and, for the workgroup arms, the one that joins."""
    if not ENABLED:
        return
    _native.clpc_bind_owner_thread()


def apply_priority() -> int | None:
    """pri55 only: one THREAD_PRECEDENCE_POLICY call on the calling thread.
    Returns the kern_return_t (later calls return the first rc), else None."""
    if ARM != "pri55":
        return None
    return int(_native.clpc_pri_apply(PRI_IMPORTANCE))


def verify_begin() -> int:
    """Open one interval for a verify round (the tracked arms only).

    The caller checks ``TRACK`` first, so unset and off make no call.  The
    native call joins lazily, samples the decode thread and starts one
    interval with the deadline now plus MTPLX_CLPC_DEADLINE_US.  Returns the
    deadline in mach ticks, or 0 when no interval opened (pri55, battery, off
    the owner thread, latched off).  The caller passes it to ``verify_end``."""
    return int(_native.clpc_interval_begin())


def verify_end(deadline: int) -> None:
    """Finish the interval of ``verify_begin``.  0 is a no-op."""
    if deadline:
        _native.clpc_interval_end(deadline)


def leave() -> None:
    """Finish any open interval and leave the workgroup.  Idempotent, owner thread only."""
    if not WORKGROUP:
        return
    _native.clpc_leave()


def window_reset() -> None:
    """Start a new decode-thread priority window (request start)."""
    if not ENABLED:
        return
    _native.clpc_window_reset()


def counters(sample: bool = True) -> dict[str, Any] | None:
    """Process totals and the decode thread state, or None when unset.

    Keys: ``clpc_joins, interval_starts, interval_misses, native_enabled`` and
    the ``clpc_status`` fields.  With ``sample`` it takes one thread_info
    sample of the decode thread first.  ``native_enabled`` is the C++ decision
    (arm, AC power, timebase), which can be 0 while a workgroup arm is set."""
    if not ENABLED:
        return None
    if sample:
        _native.clpc_decode_sample()
    out = dict(_native.clpc_counters())
    out.update(dict(_native.clpc_status()))
    return out


def audio_helpers() -> dict[str, int] | None:
    """Threads of this process named caulk* or AudioToolbox*, and unnamed
    real-time band threads.  One task_threads walk.  None when unset."""
    if not ENABLED:
        return None
    named, unnamed_rt = _native.clpc_audio_helpers()
    return {"named": int(named), "unnamed_rt": int(unnamed_rt)}
