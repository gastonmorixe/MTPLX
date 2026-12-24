"""``mtplx gc --apply`` never runs beside a live server, whatever its port.

The guard used to be a probe of four default ports: a server on 8001 was not
found, and one that wants an API key answers /health with 401 and was not
counted. The tier now holds a shared advisory lock on ``store.lock`` in the
store directory for as long as its process lives, and ``gc --apply`` needs the
exclusive one. Servers share it, so two of them still start on one store.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx import daemon_client
from mtplx.cache_bank.cold_tier import SessionBankColdTier
from mtplx.cache_bank.reconcile import collect_garbage, lock_store
from mtplx.commands.public import cmd_gc_public
from mtplx.session_bank import SessionBank

REPO = Path(__file__).resolve().parents[1]


class _Runtime:
    model_path = Path("models/example")
    mtp_enabled = True

    def make_cache(self):
        return []

    def make_mtp_cache(self):
        return []


class _KV:
    """A trimmable leaf whose rows depend on position alone, so a longer copy
    of a conversation repeats the blocks of the shorter one."""

    def __init__(self, rows: int, width: int = 64) -> None:
        self.state = mx.arange(rows * width, dtype=mx.int32).reshape(1, 1, rows, width)
        self.meta_state = ("kv", str(rows))

    def is_trimmable(self) -> bool:
        return True


def _entry(tokens: int, rows: int):
    entry = SessionBank().put(
        runtime=_Runtime(),
        token_ids=list(range(1, tokens + 1)),
        cache=[_KV(rows)],
        logits=mx.array([[float(tokens), 1.0]], dtype=mx.float32),
        hidden=mx.array([[[float(tokens), 2.0]]], dtype=mx.float32),
        session_id="pi",
        template_hash="template-a",
        policy_fingerprint="policy-a",
        snapshot_epoch=tokens,
    )
    assert entry is not None
    return entry


@pytest.fixture(autouse=True)
def _no_ports(monkeypatch):
    """No test here may reach a server that really runs on this Mac."""
    monkeypatch.setattr(daemon_client, "default_probe_ports", lambda: ())


def _open(base: Path) -> SessionBankColdTier:
    return SessionBankColdTier(base_dir=base, mode="on", min_prefix_tokens=2)


def _orphan(base: Path) -> Path:
    path = base / "blobs" / "cc" / ("c" * 64 + ".bin")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"z" * 4096)
    return path


def _gc(base: Path, capsys, **overrides) -> tuple[int, dict]:
    args = {"dir": str(base), "apply": True, "force": False, "host": "127.0.0.1"}
    args.update(overrides, json=True)
    capsys.readouterr()
    rc = cmd_gc_public(SimpleNamespace(**args))
    return rc, json.loads(capsys.readouterr().out)


def test_apply_refuses_while_any_server_has_the_store_open(tmp_path, capsys):
    base = tmp_path / "bank"
    first, second = _open(base), _open(base)
    orphan = _orphan(base)
    try:
        rc, payload = _gc(base, capsys)
        assert (rc, payload["reason"], payload["store_locked"]) == (
            1,
            "server_running",
            True,
        )
        assert orphan.exists()
        rc, payload = _gc(base, capsys, apply=False)
        assert rc == 0 and payload["orphan_blob_files"] == 1, "a report needs no lock"
        first.close()
        assert _gc(base, capsys)[0] == 1, "the second server still runs"
        assert orphan.exists()
    finally:
        first.close()
        second.close()
    assert _gc(base, capsys)[0] == 0
    assert not orphan.exists()


def test_force_still_overrides_the_lock(tmp_path, capsys):
    base = tmp_path / "bank"
    tier = _open(base)
    orphan = _orphan(base)
    try:
        assert _gc(base, capsys, force=True)[0] == 0
        assert not orphan.exists()
    finally:
        tier.close()


def test_the_lock_ends_with_a_killed_process(tmp_path, capsys):
    base = tmp_path / "bank"
    _open(base).close()
    orphan = _orphan(base)
    server = subprocess.Popen(
        [
            sys.executable,
            "-c",
            ("import sys, time\n"
            "from mtplx.cache_bank.reconcile import lock_store\n"
            "fd = lock_store(sys.argv[1], exclusive=False)\n"
            "print('held', flush=True)\n"
            "time.sleep(60)\n"),
            str(base),
        ],
        cwd=REPO,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert server.stdout.readline().strip() == "held"
        assert _gc(base, capsys)[0] == 1
        assert orphan.exists()
    finally:
        server.send_signal(signal.SIGKILL)
        server.wait(10)
        server.stdout.close()
    assert _gc(base, capsys)[0] == 0
    assert not orphan.exists()


def test_a_server_that_wants_an_api_key_counts_as_running(
    tmp_path, capsys, monkeypatch
):
    """A server from before the lock, found by the port probe alone."""

    class Unauthorized(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(401)
            self.end_headers()

        def log_message(self, *_args):
            pass

    base = tmp_path / "bank"
    _open(base).close()
    orphan = _orphan(base)
    server = HTTPServer(("127.0.0.1", 0), Unauthorized)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(daemon_client, "default_probe_ports", lambda: (port,))
    try:
        rc, payload = _gc(base, capsys)
        assert (rc, payload["reason"], payload["ports"]) == (1, "server_running", [port])
        assert orphan.exists()
    finally:
        server.shutdown()
        server.server_close()


def test_the_lock_file_is_not_garbage(tmp_path):
    base = tmp_path / "bank"
    _open(base).close()
    lock = base / "store.lock"
    assert lock.exists()
    report = collect_garbage(base, dry_run=False)
    assert report["files_deleted"] == 0 and report["orphan_file_count"] == 0
    assert lock.exists()


def test_a_server_that_starts_during_gc_opens_but_saves_nothing_until_it_ends(tmp_path):
    base = tmp_path / "bank"
    _open(base).close()
    gc_lock = lock_store(base, exclusive=True)
    assert gc_lock is not None
    started = time.monotonic()
    tier = _open(base)
    try:
        assert time.monotonic() - started < 5, "the start waited for gc"
        entry = _entry(40, 256)
        assert tier.put_entry(entry) and tier.flush()
        assert tier.spill_entry(entry) is False
        assert not tier.is_published(entry)
        assert tier.stats()["skipped_store_locked"] == 2
        assert tier.stats()["last_write_skip"]["reason"] == "store_locked"
        os.close(gc_lock)
        assert tier.put_entry(entry) and tier.flush()
        assert tier.is_published(entry)
        with pytest.raises(BlockingIOError):
            lock_store(base, exclusive=True)
    finally:
        tier.close()


def test_archiving_the_store_locks_the_new_directory(tmp_path, capsys):
    base = tmp_path / "bank"
    tier = _open(base)
    try:
        tier.archive()
        assert _gc(base, capsys)[0] == 1
    finally:
        tier.close()


def test_a_tier_that_is_off_holds_no_lock(tmp_path, capsys):
    base = tmp_path / "bank"
    tier = SessionBankColdTier(base_dir=base, mode="off")
    try:
        assert _gc(base, capsys)[0] == 0
    finally:
        tier.close()
