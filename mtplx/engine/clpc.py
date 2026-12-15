"""F3 (opt-in): one CLPC workgroup interval around the qwen4.verify encode.

``MTPLX_CLPC_WORKGROUP=1`` turns it on, read once at import.  Off, every
function here returns at once and no native function is called.  On, the
module-level functions of ``mtplx._engine`` are used: they never create or
touch an ``Engine`` (the workgroup is a process singleton in the module).
A module without the bindings is an error at import, never a silent fallback.
"""

from __future__ import annotations

import os
import sys
from typing import Any

ENABLED: bool = (
    sys.platform == "darwin"
    and os.environ.get("MTPLX_CLPC_WORKGROUP") == "1"
    and os.environ.get("MTPLX_NATIVE_ENGINE", "1") != "0"
)

_bind: Any = None
_leave: Any = None
_counters: Any = None

if ENABLED:
    from . import runtime as _runtime

    try:
        _native = _runtime.native_module()
    except Exception as exc:  # EngineUnavailable: no module, no fallback
        raise ImportError(f"MTPLX_CLPC_WORKGROUP=1 but mtplx._engine is unavailable: {exc}") from exc
    if not hasattr(_native, "clpc_counters"):
        raise ImportError(
            "MTPLX_CLPC_WORKGROUP=1 but mtplx._engine has no clpc_counters "
            f"(module {getattr(_native, '__file__', '?')}): build the F3 engine"
        )
    _bind = _native.clpc_bind_owner_thread
    _leave = _native.clpc_leave
    _counters = _native.clpc_counters


def bind_owner_thread() -> None:
    """Make the calling thread the one that joins the workgroup (first bind wins)."""
    if not ENABLED:
        return
    _bind()


def leave() -> None:
    """Finish any open interval and leave the workgroup.  Idempotent, owner thread only."""
    if not ENABLED:
        return
    _leave()


def counters() -> dict[str, int] | None:
    """``{clpc_joins, interval_starts, interval_misses}`` process totals, or None when off."""
    if not ENABLED:
        return None
    return dict(_counters())
