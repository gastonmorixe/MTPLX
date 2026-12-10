"""MTPLX_TOOL_CALL_STRICT without a usable llguidance stops the server at startup.

Before this check the server started and then refused every request with
``tools`` with a 400. The per-request 400 stays as a second guard.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mtplx import constrained
from mtplx.server import openai as srv

_REASON = "llguidance is not installed"


def _llguidance_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(constrained, "LLGUIDANCE_AVAILABLE", False)
    monkeypatch.setattr(constrained, "LLGUIDANCE_VERSION", None)
    monkeypatch.setattr(constrained, "LLGUIDANCE_UNAVAILABLE_REASON", _REASON)


def _llguidance_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(constrained, "LLGUIDANCE_AVAILABLE", True)
    monkeypatch.setattr(constrained, "LLGUIDANCE_VERSION", "1.9.1")
    monkeypatch.setattr(constrained, "LLGUIDANCE_UNAVAILABLE_REASON", None)


def test_strict_on_without_llguidance_exits_2_with_the_reason(monkeypatch, capsys):
    monkeypatch.setenv("MTPLX_TOOL_CALL_STRICT", "1")
    _llguidance_missing(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        srv._enforce_tool_call_strict_startup()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("error: MTPLX_TOOL_CALL_STRICT is on, but ")
    assert _REASON in err
    assert constrained.llguidance_install_command() in err
    assert "unset MTPLX_TOOL_CALL_STRICT" in err


def test_main_refuses_before_the_model_loads(monkeypatch, capsys):
    monkeypatch.setenv("MTPLX_TOOL_CALL_STRICT", "true")
    _llguidance_missing(monkeypatch)
    monkeypatch.setattr(srv, "parse_args", lambda argv: SimpleNamespace())

    def _no_model(*_args, **_kwargs):
        raise AssertionError("ServerState must not be built")

    monkeypatch.setattr(srv, "ServerState", _no_model)
    monkeypatch.setattr(srv, "validate_server_security_args", _no_model)
    with pytest.raises(SystemExit) as exc:
        srv.main([])
    assert exc.value.code == 2
    assert "MTPLX_TOOL_CALL_STRICT is on" in capsys.readouterr().err


@pytest.mark.parametrize("value", [None, "", "0", "off", "false"])
def test_strict_off_starts_without_llguidance(monkeypatch, capsys, value):
    if value is None:
        monkeypatch.delenv("MTPLX_TOOL_CALL_STRICT", raising=False)
    else:
        monkeypatch.setenv("MTPLX_TOOL_CALL_STRICT", value)
    _llguidance_missing(monkeypatch)
    srv._enforce_tool_call_strict_startup()
    assert capsys.readouterr().err == ""


def test_strict_on_with_llguidance_starts(monkeypatch, capsys):
    monkeypatch.setenv("MTPLX_TOOL_CALL_STRICT", "on")
    _llguidance_present(monkeypatch)
    srv._enforce_tool_call_strict_startup()
    assert capsys.readouterr().err == ""
