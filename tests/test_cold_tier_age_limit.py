"""SSD cold tier: the optional age limit, and what stats() reads as garbage.

MTPLX_SSD_SESSION_CACHE_MAX_AGE_S is off by default. With a limit, an entry
not used for longer is retired at open, then at a low rate on the writer
thread whether or not anything is written. Blobs another entry shares stay,
and so does an entry a write in flight owns or that was used after the pass
listed it. No failure of the pass ends the writer thread.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections import namedtuple
from pathlib import Path

import pytest
from test_cold_tier_store_lock import _entry

from mtplx.cache_bank import cold_tier as cold_tier_module
from mtplx.cache_bank import reconcile as reconcile_module
from mtplx.cache_bank.cold_tier import SessionBankColdTier

ENV = "MTPLX_SSD_SESSION_CACHE_MAX_AGE_S"
HOUR = 3600.0
TOKENS = list(range(1, 41))
KB = 1000
IDENTITY = {
    "model_path": "models/example",
    "mtp_enabled": True,
    "template_hash": "template-a",
    "policy_fingerprint": "policy-a",
}


def _blob(label: str, size: int) -> tuple[str, bytes]:
    raw = (label.encode() * (size // len(label) + 1))[:size]
    return hashlib.sha256(raw).hexdigest(), raw


def _seed(tier, name, blobs, *, age_s=0.0, booked=None):
    """Install an entry as a write does: its row books the bytes it added."""
    added = sum(len(raw) for digest, raw in blobs if tier._write_blob(digest, raw))
    entry_id = hashlib.sha256(name.encode()).hexdigest()[:32]
    rel = f"entries/{entry_id[:2]}/{entry_id}"
    directory = tier.base_dir / rel
    directory.mkdir(parents=True)
    text = json.dumps(
        {"tensor_blobs": {d: {"sha256": d, "nbytes": len(raw)} for d, raw in blobs}}
    )
    (directory / "payload.json").write_text(text, encoding="utf-8")
    logical = sum(len(raw) for _, raw in blobs)
    tier._insert_manifest(
        {
            "entry_id": entry_id,
            "format_version": cold_tier_module.COLD_TIER_FORMAT_VERSION,
            "token_hash": entry_id * 2,
            "prefix_len": 3,
            "token_ids": [1, 2, 3],
            **IDENTITY,
            "snapshot_epoch": 0,
            "capabilities": [],
            "block_size": 256,
            "block_hashes": [],
            "nbytes": logical,
            "logical_nbytes": logical,
            "physical_nbytes": added + len(text) if booked is None else booked,
            "deduped_nbytes": logical - added,
            "entry_dir": rel,
            "created_at_s": time.time(),
        }
    )
    with tier._connect() as conn:
        conn.execute(
            "UPDATE entries SET last_access_s = ? WHERE entry_id = ?",
            (time.time() - age_s, entry_id),
        )
    tier._invalidate_disk_usage_cache()
    return entry_id


def _entry_ids(tier) -> set[str]:
    with tier._connect() as conn:
        return {row[0] for row in conn.execute("SELECT entry_id FROM entries")}


def _assert_live_blobs_whole(tier) -> None:
    for digest in reconcile_module.manifest_blob_hashes(tier.base_dir):
        assert tier._blob_path(digest).exists(), digest


def _open(tmp_path) -> SessionBankColdTier:
    return SessionBankColdTier(
        base_dir=tmp_path / "bank", mode="on", min_prefix_tokens=2, max_bytes=10**9
    )


def _wait(condition, timeout_s: float = 10.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return bool(condition())


def _set_age(tier, entry_id: str, age_s: float) -> None:
    with tier._connect() as conn:
        conn.execute(
            "UPDATE entries SET last_access_s = ? WHERE entry_id = ?",
            (time.time() - age_s, entry_id),
        )


def _last_access(tier, entry_id: str) -> float:
    with tier._connect() as conn:
        return float(
            conn.execute(
                "SELECT last_access_s FROM entries WHERE entry_id = ?", (entry_id,)
            ).fetchone()[0]
        )


@pytest.mark.parametrize("value", (None, "0", "", "garbage", "-5"))
def test_the_limit_is_off_by_default(tmp_path, monkeypatch, value):
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)
    monkeypatch.setattr(cold_tier_module, "AGE_EXPIRY_INTERVAL_S", 0.02)
    tier = _open(tmp_path)
    try:
        entry = _entry(40, 256)
        assert tier.put_entry(entry) and tier.flush()
        _set_age(tier, tier.entry_id_for(entry), 10_000 * HOUR)
        time.sleep(0.1)
        assert tier.lookup(TOKENS, **IDENTITY) is not None
        stats = tier.stats()
        assert stats["max_age_s"] == 0
        assert stats["entries_expired"] == 0
    finally:
        tier.close()


def test_opening_a_store_retires_expired_entries_and_keeps_shared_blobs(
    tmp_path, monkeypatch
):
    shared, alone = _blob("shared", 50 * KB), _blob("alone", 30 * KB)
    tier = _open(tmp_path)
    _seed(tier, "old", [shared, alone], age_s=2 * HOUR)
    fresh = _seed(tier, "fresh", [shared], age_s=60)
    tier.close()

    monkeypatch.setenv(ENV, "3600")
    tier = _open(tmp_path)
    try:
        assert _wait(lambda: "startup_reconcile" in tier._stats)
        assert _entry_ids(tier) == {fresh}
        assert not tier._blob_path(alone[0]).exists()
        _assert_live_blobs_whole(tier)
        stats = tier.stats()
        assert stats["max_age_s"] == 3600
        assert stats["entries_expired"] == 1
        assert stats["entries_evicted"] == 0
    finally:
        tier.close()


def test_entries_expire_with_no_writes_and_wait_for_the_foreground(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(ENV, "3600")
    monkeypatch.setattr(cold_tier_module, "AGE_EXPIRY_INTERVAL_S", 0.02)
    tier = _open(tmp_path)
    busy = [True]
    tier.foreground_busy = lambda: busy[0]
    try:
        blob = _blob("old", 10 * KB)
        old = _seed(tier, "old", [blob], age_s=2 * HOUR)
        time.sleep(0.2)
        assert _entry_ids(tier) == {old}, "expiry ran under a live request"
        busy[0] = False
        assert _wait(lambda: not _entry_ids(tier))
        assert _wait(lambda: not tier._blob_path(blob[0]).exists())
    finally:
        busy[0] = False
        tier.close()


def test_expiry_keeps_entries_in_flight_and_entries_used_since(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV, "3600")
    tier = _open(tmp_path)
    try:
        inflight = _seed(tier, "inflight", [_blob("a", KB)], age_s=3 * HOUR)
        used = _seed(tier, "used", [_blob("b", KB)], age_s=2 * HOUR)
        rel = f"entries/{inflight[:2]}/{inflight}"
        tier._claim_inflight(entry_dirs=(rel,))
        # A restore touches the entry after the pass has listed it.
        monkeypatch.setattr(tier, "_pause_for_foreground", lambda: tier._touch_entry(used))
        tier._expire_old_entries()
        assert _entry_ids(tier) == {inflight, used}
        tier._release_inflight(entry_dirs=(rel,))
        tier._expire_old_entries()
        assert _entry_ids(tier) == {used}
        _assert_live_blobs_whole(tier)
    finally:
        tier.close()


def test_a_restore_renews_the_entry(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV, "3600")
    tier = _open(tmp_path)
    try:
        entry = _entry(40, 256)
        entry_id = tier.entry_id_for(entry)
        assert tier.put_entry(entry) and tier.flush()
        _set_age(tier, entry_id, HOUR - 60)
        before = time.time()
        assert tier.lookup(TOKENS, **IDENTITY) is not None
        assert _last_access(tier, entry_id) >= before
        tier._expire_old_entries()
        assert _entry_ids(tier) == {entry_id}
    finally:
        tier.close()


@pytest.mark.parametrize("error", (RuntimeError, MemoryError, SystemExit))
def test_the_writer_survives_any_exception_in_the_pass(tmp_path, monkeypatch, error):
    monkeypatch.setenv(ENV, "3600")
    monkeypatch.setattr(cold_tier_module, "AGE_EXPIRY_INTERVAL_S", 0.02)
    calls = []

    def fail(_self):
        calls.append(1)
        raise error("boom")

    monkeypatch.setattr(SessionBankColdTier, "_expire_old_entries", fail)
    tier = _open(tmp_path)
    try:
        assert _wait(lambda: len(calls) >= 2), "the pass did not run again"
        entry = _entry(40, 256)
        assert tier.put_entry(entry) and tier.flush()
        assert tier.is_published(entry)
        assert tier._writer.is_alive()
    finally:
        tier.close()


def _payload(tier, entry_id: str) -> Path:
    return tier.base_dir / "entries" / entry_id[:2] / entry_id / "payload.json"


def _seed_shared(tmp_path):
    """An expired and a live entry that share a blob, in a closed store."""
    shared, alone = _blob("shared", 5 * KB), _blob("alone", 3 * KB)
    tier = _open(tmp_path)
    old = _seed(tier, "old", [shared, alone], age_s=3 * HOUR)
    live = _seed(tier, "live", [shared], age_s=60)
    tier.close()
    return tier, old, live, tier._blob_path(shared[0]), tier._blob_path(alone[0])


def _on_read(monkeypatch, path: Path, action) -> None:
    """Call ``action(n)`` before the n-th read of ``path``."""
    read_text, reads = Path.read_text, []

    def patched(self, *args, **kwargs):
        if self == path:
            reads.append(1)
            action(len(reads))
        return read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", patched)


@pytest.mark.parametrize("payload", (None, "{", "[]", "{}", '{"tensor_blobs": {"a": {}}}'))
@pytest.mark.parametrize("broken", ("live", "expired"))
def test_an_unreadable_payload_stops_the_start_pass_until_it_is_repaired(
    tmp_path, monkeypatch, caplog, broken, payload
):
    tier, old, live, shared, alone = _seed_shared(tmp_path)
    path = _payload(tier, live if broken == "live" else old)
    good = path.read_text(encoding="utf-8")
    if payload is None:
        path.unlink()
    else:
        path.write_text(payload, encoding="utf-8")

    monkeypatch.setenv(ENV, "3600")
    tier = _open(tmp_path)
    try:
        assert _wait(lambda: not tier._orphan_cleanup_is_running())
        assert _entry_ids(tier) == {old, live}
        assert shared.exists(), "also after the orphan cleanup"
        assert tier.stats()["entries_expired"] == 0
        warnings = [r for r in caplog.messages if "age limit pass removed nothing" in r]
        assert len(warnings) == 1 and path.parent.name in warnings[0]

        path.write_text(good, encoding="utf-8")
        tier._expire_old_entries()
        assert _entry_ids(tier) == {live}
        assert shared.exists() and not alone.exists()
    finally:
        tier.close()


def test_one_failed_read_in_the_delete_scan_deletes_no_blob(tmp_path, monkeypatch):
    tier, _old, live, shared, alone = _seed_shared(tmp_path)

    def fail_second(n):
        if n == 2:
            raise OSError(24, "Too many open files")

    # No threads: the pass runs here, on the closed tier.
    tier._max_age_s = 3600.0
    tier._stop.clear()
    _on_read(monkeypatch, _payload(tier, live), fail_second)
    may_clean_up = tier._run_expiry_pass()
    assert _entry_ids(tier) == {live}
    assert shared.exists(), "a blob of a live entry was deleted"
    assert alone.exists()
    assert may_clean_up is False


def test_no_orphan_cleanup_follows_a_start_pass_that_stopped_in_the_delete(
    tmp_path, monkeypatch
):
    tier, _old, live, shared, alone = _seed_shared(tmp_path)
    monkeypatch.setenv(ENV, "3600")

    def fail_from_second(n):
        if n >= 2:
            raise OSError(24, "Too many open files")

    _on_read(monkeypatch, _payload(tier, live), fail_from_second)
    tier = _open(tmp_path)
    try:
        assert _wait(lambda: not tier._orphan_cleanup_is_running())
        assert _entry_ids(tier) == {live}
        assert shared.exists() and alone.exists()
        assert tier._stats["orphan_cleanup_runs"] == 0
    finally:
        tier.close()


@pytest.mark.parametrize("fault", ["rmtree", "locked"])
def test_no_orphan_cleanup_follows_a_start_pass_that_failed_after_a_retire(
    tmp_path, monkeypatch, fault
):
    """The expired row is gone and the live payload cannot be read any more:
    a cleanup now would take the shared blob for garbage."""
    tier, _old, live, shared, _alone = _seed_shared(tmp_path)
    monkeypatch.setenv(ENV, "3600")
    failed = []

    def fail_after_retire(n):
        if failed:
            raise OSError(24, "Too many open files")

    _on_read(monkeypatch, _payload(tier, live), fail_after_retire)
    retire = SessionBankColdTier._retire_entry_row

    def retire_then_fail(self, row, *args):
        failed.append(row["entry_id"])
        if fault == "rmtree":

            def no_rmtree(*_args, **_kwargs):
                raise OSError(66, "Directory not empty")

            with monkeypatch.context() as patch:
                patch.setattr(cold_tier_module.shutil, "rmtree", no_rmtree)
                return retire(self, row, *args)
        retire(self, row, *args)
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(SessionBankColdTier, "_retire_entry_row", retire_then_fail)
    tier = _open(tmp_path)
    try:
        assert _wait(lambda: failed and not tier._orphan_cleanup_is_running())
        assert _entry_ids(tier) == {live}
        assert shared.exists()
        assert tier._stats["orphan_cleanup_runs"] == 0
    finally:
        tier.close()


def test_an_entry_that_goes_during_the_check_does_not_stop_the_pass(
    tmp_path, monkeypatch
):
    tier, _old, live, _shared, alone = _seed_shared(tmp_path)

    def evict(_n):
        with tier._connect() as conn:
            conn.execute("DELETE FROM entries WHERE entry_id = ?", (live,))
        raise FileNotFoundError

    tier._max_age_s = 3600.0
    tier._stop.clear()
    _on_read(monkeypatch, _payload(tier, live), evict)
    tier._expire_old_entries()
    assert _entry_ids(tier) == set()
    assert not alone.exists()


_Usage = namedtuple("_Usage", "total used free")


def test_stats_reclaims_orphans_against_the_effective_cap(tmp_path, monkeypatch):
    """The configured cap (1 GB) is far away; the disk allows much less."""
    monkeypatch.setattr(cold_tier_module, "LOW_DISK_FLOOR_BYTES", 10 * KB)
    monkeypatch.setattr(
        cold_tier_module.shutil,
        "disk_usage",
        lambda _path: _Usage(10**9, 10**9 - 100 * KB, 100 * KB),
    )
    tier = _open(tmp_path)
    live = _seed(tier, "live", [_blob("live", 20 * KB)])
    orphan, raw = _blob("orphan", 200 * KB)
    tier._write_blob(orphan, raw)
    tier._managed_disk_usage(force=True)

    stats = tier.stats()
    assert stats["orphan_file_bytes"] == 200 * KB
    assert stats["shared_live_file_bytes"] == 0
    assert stats["effective_max_bytes"] < stats["managed_disk_bytes"] < tier.max_bytes
    deadline = time.time() + 5
    while tier._blob_path(orphan).exists() and time.time() < deadline:
        time.sleep(0.01)
    assert not tier._blob_path(orphan).exists()
    assert _entry_ids(tier) == {live}
    _assert_live_blobs_whole(tier)
    tier.close()


def test_shared_data_in_use_is_not_shown_as_garbage(tmp_path):
    tier = _open(tmp_path)
    try:
        shared = _blob("shared", 100 * KB)
        _seed(tier, "older", [shared], age_s=60)
        newer = _seed(tier, "newer", [shared])
        tier._evict_until_room(0, cap_bytes=50 * KB, protect=frozenset({newer}))
        tier._managed_disk_usage(force=True)
        stats = tier.stats()
        assert stats["shared_live_file_bytes"] == 100 * KB
        assert stats["live_file_bytes"] == 100 * KB + stats["live_physical_bytes"]
        assert stats["orphan_file_bytes"] == 0
    finally:
        tier.close()
