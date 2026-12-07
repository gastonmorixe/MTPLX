"""The serve start banner shows the upstream attribution line."""

from __future__ import annotations

from types import SimpleNamespace

from mtplx.commands import public

ATTRIBUTION = "Powered by MTPLX · https://github.com/youssofal/mtplx"


def test_serve_start_banner_prints_powered_by_mtplx(capsys, monkeypatch):
    monkeypatch.delenv("MTPLX_SHELL_BANNER_SHOWN", raising=False)
    monkeypatch.delenv("MTPLX_NO_BANNER", raising=False)
    args = SimpleNamespace(
        host="127.0.0.1",
        port=8000,
        profile="sustained",
        warmup_tokens=16,
        model_id="example/model",
        model="/tmp/example-model",
        api_key=None,
    )

    public._print_serve_start_banner(args)

    lines = capsys.readouterr().out.splitlines()
    assert ATTRIBUTION in lines
