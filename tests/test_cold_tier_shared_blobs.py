"""SSD cold tier: a session in use never loses a blob to a delete.

Sessions share blobs, so an eviction or a cleanup deletes files another entry
may need. Pinned here, with the entries checked blob by blob on disk:

- a save during a cleanup, and a save that reuses a blob on its way out;
- two processes on one store: neither sees the other's writes in flight, so a
  delete reads the rows and unlinks inside the manifest's write lock, and a
  save looks for its blobs once its row is in;
- a process killed at any point of an eviction;
- a store written before the count was exact opens with every entry.
"""

from __future__ import annotations

import json
import os
import random
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import mlx.core as mx
import pytest
from test_cold_tier_accounting import _on_disk
from test_cold_tier_age_limit import (
    IDENTITY,
    KB,
    _assert_live_blobs_whole,
    _blob,
    _entry_ids,
    _payload,
    _seed,
    _wait,
)
from test_cold_tier_store_lock import _KV, _entry

from mtplx.cache_bank import cold_tier as cold_tier_module
from mtplx.cache_bank import reconcile as reconcile_module
from mtplx.cache_bank.cold_tier import SessionBankColdTier

REPO = Path(__file__).resolve().parents[1]


def _open(base: Path) -> SessionBankColdTier:
    tier = SessionBankColdTier(
        base_dir=base, mode="on", min_prefix_tokens=2, max_bytes=10**9
    )
    assert _wait(lambda: not tier._orphan_cleanup_is_running())
    return tier


def _save(tier, name: str, blobs) -> str:
    """The locked steps of a real save: claim, write, install, release."""
    entry_id = cold_tier_module.token_hash(tuple(name.encode()))[:32]
    final_dir = tier.base_dir / "entries" / entry_id[:2] / entry_id
    rel = str(final_dir.relative_to(tier.base_dir))
    digests = {digest for digest, _raw in blobs}
    payload = {"tensor_blobs": {d: {"sha256": d, "nbytes": len(r)} for d, r in blobs}}
    text = json.dumps(payload)
    logical = sum(len(raw) for _digest, raw in blobs)
    tier._claim_inflight(entry_dirs=(rel,), digests=digests)
    try:
        added = sum(len(raw) for digest, raw in blobs if tier._write_blob(digest, raw))
        return tier._install_entry(
            entry_id=entry_id,
            entry_hash_prefix=entry_id[:2],
            final_dir=final_dir,
            payload_text=text,
            blobs={digest: len(raw) for digest, raw in blobs},
            metadata={
                "entry_id": entry_id,
                "token_hash": entry_id * 2,
                "prefix_len": 3,
                "token_ids": [1, 2, 3],
                **IDENTITY,
                "snapshot_epoch": 0,
                "capabilities": [],
                "block_size": 256,
                "block_hashes": [],
                "nbytes": logical,
                "physical_nbytes": added + len(text),
                "created_at_s": time.time(),
            },
            prefix_len=3,
        )
    finally:
        tier._release_inflight(entry_dirs=(rel,), digests=digests)


def _pool() -> list[tuple[str, bytes]]:
    return [_blob(f"pool{i}-", 500 + 37 * i) for i in range(40)]


def _save_and_evict(base: str, seed: str, seconds: str, mode: str) -> None:
    """A second process: saves entries that share blobs, evicts, cleans up."""
    tier = SessionBankColdTier(base_dir=Path(base), mode="on", min_prefix_tokens=2)
    rng, pool = random.Random(int(seed)), _pool()
    print("ready", flush=True)
    deadline, index = time.time() + float(seconds), 0
    while time.time() < deadline:
        if mode != "evict":
            _save(tier, f"p{seed}-{index}", rng.sample(pool, rng.randrange(1, 9)))
        index += 1
        if mode != "save":
            tier._evict_until_room(0, cap_bytes=20 * KB)
        if index % 7 == 0:
            tier._cleanup_untracked_cache_once()
    tier.close()
    print(json.dumps({"rounds": index, "failed": tier._stats["write_failures"]}))


def _process(base: Path, seed: int, seconds: float, mode: str = "both"):
    code = (
        "import sys; sys.path[:0] = sys.argv[1:3]; import test_cold_tier_shared_blobs as t; "
        "t._save_and_evict(*sys.argv[3:])"
    )
    return subprocess.Popen(
        [sys.executable, "-c", code, str(REPO), str(REPO / "tests"),
         str(base), str(seed), str(seconds), mode],
        stdout=subprocess.PIPE,
        text=True,
    )


# --- one process ---------------------------------------------------------------


def test_saves_during_evictions_and_cleanups_keep_every_blob(tmp_path):
    tier = _open(tmp_path / "bank")
    pool, stop, errors = _pool(), threading.Event(), []

    def run(action):
        try:
            while not stop.is_set():
                action()
        except Exception as exc:  # reported by the assert below
            errors.append(exc)

    count = iter(range(10**6))
    rng = random.Random(3)

    def save():
        blobs = rng.sample(pool, rng.randrange(1, 9))
        assert _save(tier, f"t{next(count)}", blobs) == cold_tier_module._INSTALL_INSTALLED

    actions = (
        save,
        lambda: tier._evict_until_room(0, cap_bytes=20 * KB),
        tier._cleanup_untracked_cache_once,
    )
    threads = [threading.Thread(target=run, args=(action,)) for action in actions]
    try:
        for thread in threads:
            thread.start()
        time.sleep(2)
        stop.set()
        for thread in threads:
            thread.join(30)
        assert not errors
        assert next(count) > 20 and tier._stats["entries_evicted"] > 20
        assert tier._stats["write_failures"] == 0
        _assert_live_blobs_whole(tier)
        assert not tier._pending_free
        tier._managed_disk_usage(force=True)
        assert tier._current_bytes_for_cap() == _on_disk(tier)
    finally:
        stop.set()
        tier.close()


def test_a_save_that_reuses_a_blob_on_its_way_out_keeps_it(tmp_path):
    tier = _open(tmp_path / "bank")
    shared = _blob("shared", 100 * KB)
    _seed(tier, "victim", [shared], age_s=60)
    tier._managed_disk_usage(force=True)
    saved = []

    def arrival():
        if not saved and not _entry_ids(tier):
            saved.append(_save(tier, "new", [shared]))

    try:
        tier._evict_until_room(0, cap_bytes=1, on_yield=arrival)
        assert saved == [cold_tier_module._INSTALL_INSTALLED]
        assert tier._blob_path(shared[0]).read_bytes() == shared[1]
        assert tier._current_bytes_for_cap() == _on_disk(tier) > 100 * KB
    finally:
        tier.close()


# --- two processes ---------------------------------------------------------------


@pytest.mark.parametrize("deleter", ("eviction", "cleanup"))
def test_a_row_of_another_process_protects_its_blobs(tmp_path, monkeypatch, deleter):
    """The other row lands after this process read the manifest, at the last
    moment before the delete takes the manifest's write lock."""
    tier, other = _open(tmp_path / "bank"), _open(tmp_path / "bank")
    shared = _blob("shared", 10 * KB)
    frozen, saved = reconcile_module.manifest_frozen, []

    def save_first(base_dir):
        if not saved:
            saved.append(_save(other, "theirs", [shared]))
        return frozen(base_dir)

    try:
        if deleter == "eviction":
            _seed(tier, "victim", [shared], age_s=60)
            tier._managed_disk_usage(force=True)
            monkeypatch.setattr(cold_tier_module, "manifest_frozen", save_first)
            tier._evict_until_room(0, cap_bytes=1)
        else:
            tier._write_blob(*shared)
            monkeypatch.setattr(reconcile_module, "manifest_frozen", save_first)
            tier._cleanup_untracked_cache_once()
        assert saved == [cold_tier_module._INSTALL_INSTALLED]
        assert len(_entry_ids(other)) == 1
        assert tier._blob_path(shared[0]).read_bytes() == shared[1]
    finally:
        tier.close()
        other.close()


@pytest.mark.parametrize("deleter", ("eviction", "cleanup"))
def test_no_process_can_commit_a_row_between_the_check_and_the_delete(
    tmp_path, monkeypatch, deleter
):
    tier = _open(tmp_path / "bank")
    _seed(tier, "live", [_blob("live", KB)])
    if deleter == "eviction":
        _seed(tier, "victim", [_blob("victim", 10 * KB)], age_s=60)
    else:
        tier._write_blob(*_blob("victim", 10 * KB))
    tier._managed_disk_usage(force=True)
    unlink, refused = Path.unlink, []

    def commit_first(path, *args, **kwargs):
        if path.suffix == ".bin":
            conn = sqlite3.connect(tier._manifest_path, timeout=0)
            try:
                conn.execute("UPDATE entries SET hits = hits + 1")
            except sqlite3.OperationalError as exc:
                refused.append(str(exc))
            finally:
                conn.close()
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", commit_first)
    try:
        if deleter == "eviction":
            assert tier._evict_until_room(0, cap_bytes=5 * KB) is True
        else:
            assert tier._cleanup_untracked_cache_once()["files_deleted"] == 1
        assert refused == ["database is locked"]
    finally:
        tier.close()


def test_a_cleanup_keeps_everything_while_another_process_has_the_manifest(
    tmp_path, monkeypatch
):
    tier = _open(tmp_path / "bank")
    orphan = _blob("orphan", 10 * KB)
    _seed(tier, "live", [_blob("live", KB)])
    tier._write_blob(*orphan)
    connect = reconcile_module._connect

    def impatient(path):
        conn = connect(path)
        conn.execute("PRAGMA busy_timeout = 20")
        return conn

    monkeypatch.setattr(reconcile_module, "_connect", impatient)
    try:
        with reconcile_module.manifest_frozen(tier.base_dir):
            assert tier._cleanup_untracked_cache_once()["files_deleted"] == 0
        assert tier._blob_path(orphan[0]).exists()
        assert tier._current_bytes_for_cap() == _on_disk(tier)
        assert tier._cleanup_untracked_cache_once()["files_deleted"] == 1
        assert tier._current_bytes_for_cap() == _on_disk(tier)
    finally:
        tier.close()


@pytest.mark.parametrize("lost", ("blob", "payload"))
def test_a_save_whose_file_another_process_deleted_is_not_kept(
    tmp_path, monkeypatch, lost
):
    tier = _open(tmp_path / "bank")
    shared, own = _blob("shared", 10 * KB), _blob("own", KB)
    tier._write_blob(*shared)
    insert = tier._insert_manifest

    def delete_first(metadata):
        if lost == "blob":
            tier._blob_path(shared[0]).unlink()
        else:
            (tier.base_dir / metadata["entry_dir"] / "payload.json").unlink()
        insert(metadata)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(tier, "_insert_manifest", delete_first)
            assert _save(tier, "new", [shared, own]) == cold_tier_module._INSTALL_FAILED
        assert _entry_ids(tier) == set()
        assert tier._stats["write_failures"] == 1
        assert _save(tier, "new", [shared, own]) == cold_tier_module._INSTALL_INSTALLED
        _assert_live_blobs_whole(tier)
    finally:
        tier.close()


def _sessions_after_an_eviction(tier, monkeypatch, *, cap_bytes, expect):
    """Evict with a count that is too high, then see the count corrected."""
    monkeypatch.setattr(cold_tier_module, "DISK_USAGE_CACHE_TTL_S", 0.0)
    monkeypatch.setattr(cold_tier_module, "DISK_USAGE_SCAN_DUTY_DIVISOR", 0)
    assert tier._current_bytes_for_cap() > cap_bytes
    tier._evict_until_room(0, cap_bytes=cap_bytes)
    assert _entry_ids(tier) == expect, "a session was lost with no need"
    assert _wait(lambda: not tier._orphan_cleanup_is_running())
    assert tier._current_bytes_for_cap() == _on_disk(tier) <= cap_bytes
    _assert_live_blobs_whole(tier)


def test_a_blob_another_server_deleted_costs_no_session(tmp_path, monkeypatch):
    """This server keeps a shared blob on its count with no row. The other one
    deletes it. The count then stayed 100 KB too high, and each eviction took
    every session but the one just saved."""
    tier, other = _open(tmp_path / "bank"), _open(tmp_path / "bank")
    try:
        shared = _blob("shared", 100 * KB)
        _seed(tier, "older", [shared], age_s=90)
        newer = _seed(tier, "newer", [shared], age_s=80)
        for server in (tier, other):
            server._managed_disk_usage(force=True)
        tier._evict_until_room(0, cap_bytes=50 * KB, protect=frozenset({newer}))
        other._evict_until_room(0, cap_bytes=1)
        mine = {
            _seed(tier, f"mine{i}", [_blob(f"mine{i}-", 10 * KB)], age_s=50 - i)
            for i in range(5)
        }
        _sessions_after_an_eviction(tier, monkeypatch, cap_bytes=60 * KB, expect=mine)
    finally:
        tier.close()
        other.close()


def test_orphans_of_a_failed_save_cost_no_session(tmp_path, monkeypatch):
    """One server: garbage on disk is not paid for with live entries."""
    tier = _open(tmp_path / "bank")
    try:
        live = {
            _seed(tier, f"s{i}", [_blob(f"s{i}-", 10 * KB)], age_s=50 - i) for i in range(5)
        }
        tier._managed_disk_usage(force=True)
        orphan = _blob("orphan", 100 * KB)
        tier._write_blob(*orphan)
        tier._note_left_behind(100 * KB)
        _sessions_after_an_eviction(tier, monkeypatch, cap_bytes=60 * KB, expect=live)
    finally:
        tier.close()


def _live_bytes(tier) -> int:
    with tier._connect() as conn:
        dirs = [tier.base_dir / row[0] for row in conn.execute("SELECT entry_dir FROM entries")]
    blobs: dict[str, int] = {}
    for entry_dir in dirs:
        blobs.update(reconcile_module.read_entry_blob_sizes(entry_dir))
    return sum(blobs.values()) + sum((d / "payload.json").stat().st_size for d in dirs)


def test_no_eviction_of_two_servers_goes_further_than_the_limit(tmp_path, monkeypatch):
    """Two tiers with their own locks and counts, as two servers have. At each
    retired row, with the manifest frozen, the store was over the limit."""
    tiers = [_open(tmp_path / "bank") for _ in range(2)]
    pool, stop, errors, needless, retired = _pool(), threading.Event(), [], [], []
    retire = SessionBankColdTier._retire_entry_row

    def checked(self, row, blobs=None, conn=None):
        if conn is not None:
            retired.append(1)
            if _live_bytes(self) <= 20 * KB:
                needless.append(row["entry_id"])
        return retire(self, row, blobs, conn)

    monkeypatch.setattr(SessionBankColdTier, "_retire_entry_row", checked)

    def serve(number):
        rng, tier, index = random.Random(number), tiers[number], 0
        try:
            while not stop.is_set():
                _save(tier, f"v{number}-{index}", rng.sample(pool, rng.randrange(1, 9)))
                tier._evict_until_room(0, cap_bytes=20 * KB)
                index += 1
        except Exception as exc:  # reported by the assert below
            errors.append(exc)

    threads = [threading.Thread(target=serve, args=(number,)) for number in range(2)]
    try:
        for thread in threads:
            thread.start()
        time.sleep(3)
        stop.set()
        for thread in threads:
            thread.join(60)
        assert not errors
        assert len(retired) > 20 and not needless
        assert _entry_ids(tiers[0])
        _assert_live_blobs_whole(tiers[0])
    finally:
        stop.set()
        for tier in tiers:
            tier.close()


def test_two_processes_on_one_store_lose_no_blob_of_a_live_entry(tmp_path):
    base = tmp_path / "bank"
    workers = [_process(base, 1, 4, "save"), _process(base, 2, 4, "both")]
    results = [json.loads(w.communicate(timeout=90)[0].splitlines()[-1]) for w in workers]
    assert all(worker.returncode == 0 for worker in workers)
    assert all(result["rounds"] > 10 for result in results), results
    tier = SessionBankColdTier(base_dir=base, mode="off")
    try:
        assert _entry_ids(tier)
        _assert_live_blobs_whole(tier)
    finally:
        tier.close()


# --- a crash -----------------------------------------------------------------------


@pytest.mark.parametrize("delay_s", (0.05, 0.2, 0.45, 0.8))
def test_a_kill_during_saves_and_evictions_loses_no_blob(tmp_path, delay_s):
    base = tmp_path / "bank"
    worker = _process(base, 5, 60)
    assert worker.stdout.readline().strip() == "ready"
    time.sleep(delay_s)
    os.kill(worker.pid, signal.SIGKILL)
    worker.communicate(timeout=30)

    tier = _open(base)
    try:
        _assert_live_blobs_whole(tier)
        for entry_id in _entry_ids(tier):
            assert _payload(tier, entry_id).exists()
        tier._managed_disk_usage(force=True)
        assert tier._current_bytes_for_cap() == _on_disk(tier)
    finally:
        tier.close()


@pytest.mark.parametrize("deletes", (0, 1, 3))
def test_an_eviction_that_dies_between_two_deletes_keeps_shared_blobs(
    tmp_path, monkeypatch, deletes
):
    """BaseException, as nothing in the tier may catch it: the pass ends there."""
    tier = _open(tmp_path / "bank")
    shared = _blob("shared", 20 * KB)
    _seed(tier, "old", [shared, *(_blob(f"o{i}-", KB) for i in range(5))], age_s=60)
    live = _seed(tier, "live", [shared])
    tier._managed_disk_usage(force=True)
    unlink, done = Path.unlink, []

    class Killed(BaseException):
        pass

    def dying(path, *args, **kwargs):
        if path.suffix == ".bin":
            if len(done) == deletes:
                raise Killed
            done.append(path)
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(tier, "_start_orphan_cleanup", lambda **_kwargs: None)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", dying)
        with pytest.raises(Killed):
            tier._evict_until_room(0, cap_bytes=1, protect=frozenset({live}))
    tier.close()

    reopened = _open(tmp_path / "bank")
    try:
        assert _entry_ids(reopened) == {live}
        assert reopened._blob_path(shared[0]).read_bytes() == shared[1]
        assert reopened._current_bytes_for_cap() == _on_disk(reopened)
        assert reopened.stats()["orphan_file_bytes"] == 0
    finally:
        reopened.close()


# --- a store from before ---------------------------------------------------------------


def test_a_store_of_the_version_before_opens_with_every_entry(tmp_path):
    """That version booked a spill without its payload.json, booked the whole
    logical size when every blob was shared, and has no store.lock."""
    base = tmp_path / "bank"
    old = _open(base)
    entries = [_entry(40, 1024), _entry(56, 1280), _entry(72, 1536)]
    for entry in entries:
        assert old.spill_entry(entry)
    with old._connect() as conn:
        for row in conn.execute("SELECT entry_id, physical_nbytes FROM entries").fetchall():
            size = _payload(old, row["entry_id"]).stat().st_size
            conn.execute(
                "UPDATE entries SET physical_nbytes = ? WHERE entry_id = ?",
                (row["physical_nbytes"] - size, row["entry_id"]),
            )
        conn.execute(
            "UPDATE entries SET physical_nbytes = 0 WHERE entry_id = ?",
            (old.entry_id_for(entries[1]),),
        )
    old.close()
    (base / "store.lock").unlink()
    before = {p.relative_to(base): p.read_bytes() for p in base.rglob("*.bin")}

    tier = _open(base)
    try:
        assert {p.relative_to(base): p.read_bytes() for p in base.rglob("*.bin")} == before
        assert _entry_ids(tier) == {tier.entry_id_for(entry) for entry in entries}
        assert tier._current_bytes_for_cap() == _on_disk(tier)
        for entry, rows in zip(entries, (1024, 1280, 1536)):
            record = tier.lookup(list(entry.token_ids), **IDENTITY)
            assert record is not None and record.entry_id == tier.entry_id_for(entry)
            assert mx.array_equal(record.cache_snapshot.states[0], _KV(rows).state).item()
        # The first eviction from it is exact too.
        newest = tier.entry_id_for(entries[2])
        tier._evict_until_room(0, cap_bytes=1, protect=frozenset({newest}))
        assert _entry_ids(tier) == {newest}
        _assert_live_blobs_whole(tier)
        assert tier._current_bytes_for_cap() == _on_disk(tier)
    finally:
        tier.close()
