"""SSD cold tier: retired blobs, unreadable payloads and torn censuses.

A pass that retires entries deletes their blobs later, in batches that wait
for the foreground. Until then the bytes are on disk but already spoken for:
another pass that counts them evicts live entries to pay for the same room.

Contract pinned here:

- bytes a pass is about to free are not charged to any other pass, and leave
  that ledger exactly once, however the pass ends;
- no blob is deleted while a live row's payload cannot be read; an eviction
  retires a row whose payload is lost or is not a payload first;
- a census taken across a change prices the store as the disk is;
- a payload is read once per entry, not once per pass;
- archive() starts the new store with a clean ledger.
"""

from __future__ import annotations

import json
import os
import time

import pytest
from test_cold_tier_accounting import _on_disk
from test_cold_tier_age_limit import (
    KB,
    _assert_live_blobs_whole,
    _blob,
    _entry_ids,
    _payload,
    _seed,
)
from test_cold_tier_store_lock import _entry

from mtplx.cache_bank import cold_tier as cold_tier_module
from mtplx.cache_bank import reconcile as reconcile_module
from mtplx.cache_bank.codec import ColdEncodeInterrupted
from mtplx.cache_bank.cold_tier import SessionBankColdTier

AGE_ENV = "MTPLX_SSD_SESSION_CACHE_MAX_AGE_S"
DAY = 86400.0


@pytest.fixture
def tier(tmp_path, monkeypatch):
    monkeypatch.setenv(AGE_ENV, str(DAY))
    cold = SessionBankColdTier(
        base_dir=tmp_path / "bank", mode="on", min_prefix_tokens=2, max_bytes=10**9
    )
    yield cold
    cold.foreground_busy = None
    cold.close()


def _four(tier):
    ids = [_seed(tier, f"e{i}", [_blob(f"b{i}-", 100 * KB)], age_s=90 - i) for i in range(4)]
    tier._managed_disk_usage(force=True)
    return ids


# --- 1. bytes on their way out -----------------------------------------------


def test_eviction_does_not_pay_again_for_blobs_an_expiry_is_deleting(tier, monkeypatch):
    for name in ("old1", "old2"):
        _seed(tier, name, [_blob(name, 100 * KB)], age_s=2 * DAY)
    live = {_seed(tier, name, [_blob(name, 100 * KB)], age_s=60) for name in ("a", "b")}
    tier._managed_disk_usage(force=True)
    original = tier._delete_unreferenced_blobs
    results = []

    def delete(*args, **kwargs):
        if not results:
            results.append(None)
            results[0] = tier._evict_until_room(0, cap_bytes=350 * KB)
        return original(*args, **kwargs)

    monkeypatch.setattr(tier, "_delete_unreferenced_blobs", delete)
    tier._expire_old_entries()

    assert results == [True]
    assert _entry_ids(tier) == live, "a live entry paid for expired blobs"
    assert tier._current_bytes_for_cap() == _on_disk(tier)
    assert not tier._pending_free


@pytest.mark.parametrize("moment", ("before_first_victim", "before_delete"))
def test_two_evictions_free_the_room_once(tier, moment):
    ids = _four(tier)
    wanted = 4 if moment == "before_first_victim" else 3
    nested = []

    def arrival():
        if not nested and len(_entry_ids(tier)) == wanted:
            nested.append(None)
            nested[0] = tier._evict_until_room(0, cap_bytes=350 * KB)

    assert tier._evict_until_room(0, cap_bytes=350 * KB, on_yield=arrival) is True
    assert nested == [True]
    assert _entry_ids(tier) == set(ids[1:])
    _assert_live_blobs_whole(tier)
    assert tier._current_bytes_for_cap() == _on_disk(tier)
    assert not tier._pending_free


def _at_delete(tier, action, *, entries_left=3):
    """An on_yield that runs ``action`` once, after the retirement."""
    done = []

    def arrival():
        if not done and len(_entry_ids(tier)) == entries_left:
            done.append(True)
            action()

    return arrival


@pytest.mark.parametrize("how", ("exception", "stop"))
def test_an_ended_pass_leaves_nothing_pending(tier, monkeypatch, how):
    monkeypatch.setattr(tier, "_start_orphan_cleanup", lambda **_kwargs: None)
    _four(tier)

    def end():
        assert tier._current_bytes_for_cap() == _on_disk(tier) - 100 * KB
        if how == "stop":
            tier._stop.set()
        else:
            raise ColdEncodeInterrupted()

    arrival = _at_delete(tier, end)
    if how == "stop":
        assert tier._evict_until_room(0, cap_bytes=350 * KB, on_yield=arrival) is False
    else:
        with pytest.raises(ColdEncodeInterrupted):
            tier._evict_until_room(0, cap_bytes=350 * KB, on_yield=arrival)
    assert not tier._pending_free
    assert tier._current_bytes_for_cap() == _on_disk(tier) > 400 * KB
    assert tier._reclaimable_bytes_estimate() == 100 * KB, "left for the cleanup"


def test_a_pending_blob_a_write_claims_is_priced_again(tier):
    _four(tier)
    digest, raw = _blob("b0-", 100 * KB)
    prices = []

    def claim():
        prices.append(tier._current_bytes_for_cap())
        tier._claim_inflight(digests={digest})
        prices.append(tier._current_bytes_for_cap())

    try:
        tier._evict_until_room(0, cap_bytes=350 * KB, on_yield=_at_delete(tier, claim))
        assert prices[1] - prices[0] == 100 * KB
        assert tier._blob_path(digest).read_bytes() == raw
        assert not tier._pending_free
        assert tier._current_bytes_for_cap() == _on_disk(tier) > 400 * KB
    finally:
        tier._release_inflight(digests={digest})


@pytest.mark.parametrize("walk", ("census", "cleanup"))
def test_a_walk_during_the_wait_does_not_count_pending_blobs_twice(tier, walk):
    _four(tier)
    seen = []

    def run():
        if walk == "census":
            tier._managed_disk_usage(force=True)
            on_the_way_out = 100 * KB
        else:
            tier._cleanup_untracked_cache_once()  # deletes the blob itself
            on_the_way_out = 0
        seen.append(tier._current_bytes_for_cap() == _on_disk(tier) - on_the_way_out)
        # A cleanup that runs now is not credited with them a second time.
        with tier._disk_usage_lock:
            tier._orphan_cleanup_running = True
        seen.append(tier._current_bytes_for_cap() == _on_disk(tier) - on_the_way_out)
        with tier._disk_usage_lock:
            tier._orphan_cleanup_running = False

    assert tier._evict_until_room(
        0, cap_bytes=350 * KB, on_yield=_at_delete(tier, run)
    )
    assert seen == [True, True]
    assert len(_entry_ids(tier)) == 3
    assert not tier._pending_free
    assert tier._current_bytes_for_cap() == _on_disk(tier)


def test_a_blob_the_cleanup_took_first_is_subtracted_once(tier, monkeypatch):
    """The cleanup walk deletes a pending blob, the waiting pass finds it gone,
    and only then does the walk install its census."""
    _four(tier)
    digest = _blob("b0-", 100 * KB)[0]
    original = tier._reconcile_walk

    def walk(*, dry_run):
        report = original(dry_run=dry_run)
        assert not tier._blob_path(digest).exists()
        assert tier._delete_unreferenced_blobs({digest})
        assert tier._current_bytes_for_cap() == _on_disk(tier)
        return report

    def run():
        monkeypatch.setattr(tier, "_reconcile_walk", walk)
        tier._cleanup_untracked_cache_once()
        monkeypatch.setattr(tier, "_reconcile_walk", original)
        assert tier._current_bytes_for_cap() == _on_disk(tier)

    assert tier._evict_until_room(0, cap_bytes=350 * KB, on_yield=_at_delete(tier, run))
    assert tier._current_bytes_for_cap() == _on_disk(tier)


# --- 2. payloads that cannot be read -----------------------------------------

NOT_A_PAYLOAD = ("null", "[]", "{", '{"tensor_blobs": [1]}')


@pytest.mark.parametrize("text", NOT_A_PAYLOAD)
def test_entry_blob_hashes_reads_anything(tmp_path, text):
    (tmp_path / "payload.json").write_text(text, encoding="utf-8")
    assert reconcile_module.entry_blob_hashes(tmp_path) == set()


@pytest.mark.parametrize("text", NOT_A_PAYLOAD)
def test_no_blob_goes_while_a_live_row_cannot_be_read(tier, text):
    needed = _blob("needed", 10 * KB)
    broken = _seed(tier, "broken", [needed])
    _payload(tier, broken).write_text(text, encoding="utf-8")
    for dry_run in (True, False):
        report = reconcile_module.reconcile_store(tier.base_dir, dry_run=dry_run)
        assert report.unreadable_entries == 1
        assert report.orphan_blob_files == 0
    assert tier._blob_path(needed[0]).exists()

    # The tier's own cleanup keeps both too. An eviction retires the row,
    # which nothing can restore, and only then lets its blobs go.
    tier._cleanup_untracked_cache_once()
    assert _entry_ids(tier) == {broken}
    assert tier._blob_path(needed[0]).exists()
    tier._evict_until_room(0, cap_bytes=1)
    assert _entry_ids(tier) == set()
    deadline = time.time() + 5
    while tier._orphan_cleanup_is_running() and time.time() < deadline:
        time.sleep(0.01)
    assert not tier._blob_path(needed[0]).exists()
    assert tier._current_bytes_for_cap() == _on_disk(tier) == 0


def test_a_payload_that_only_fails_to_open_keeps_its_row_and_all_blobs(tier):
    ids = _four(tier)
    payload = _payload(tier, ids[3])
    payload.chmod(0)
    if os.access(payload, os.R_OK):
        pytest.skip("this user reads every file")
    try:
        assert tier._evict_until_room(0, cap_bytes=250 * KB) is False
        tier._cleanup_untracked_cache_once()
        assert _entry_ids(tier) == set(ids), "evicting frees nothing now"
        for index in range(4):
            assert tier._blob_path(_blob(f"b{index}-", 100 * KB)[0]).exists()
    finally:
        payload.chmod(0o644)
    assert tier._evict_until_room(0, cap_bytes=250 * KB) is True
    assert _entry_ids(tier) == set(ids[2:])


def test_a_corrupt_row_does_not_cost_live_entries(tier):
    ids = _four(tier)
    _payload(tier, ids[3]).write_text("null", encoding="utf-8")
    tier._evict_until_room(0, cap_bytes=350 * KB)
    deadline = time.time() + 5
    while _on_disk(tier) > 350 * KB and time.time() < deadline:
        time.sleep(0.01)
    assert _on_disk(tier) <= 350 * KB
    assert _entry_ids(tier) == set(ids[:3])
    _assert_live_blobs_whole(tier)


# --- 3. a census across a change ----------------------------------------------


def _census_with(tier, monkeypatch, change, *, after_walk=True):
    original = tier._scan_managed_disk_usage

    def scan():
        if not after_walk:
            change()
        usage = original()
        if after_walk:
            change()
        return usage

    with monkeypatch.context() as patch:
        patch.setattr(tier, "_scan_managed_disk_usage", scan)
        assert tier._managed_disk_usage(force=True)["disk_usage_stale"] is True


@pytest.mark.parametrize("after_walk", (True, False))
@pytest.mark.parametrize("earlier_census", (True, False))
def test_a_torn_census_keeps_shared_blobs_priced(
    tier, monkeypatch, earlier_census, after_walk
):
    shared = _blob("shared", 100 * KB)
    older = _seed(tier, "older", [shared], age_s=60)
    _seed(tier, "newer", [shared])
    if earlier_census:
        tier._managed_disk_usage(force=True)

    def retire():
        with tier._connect() as conn:
            row = conn.execute(
                "SELECT * FROM entries WHERE entry_id = ?", (older,)
            ).fetchone()
        tier._delete_entry_row(row)

    _census_with(tier, monkeypatch, retire, after_walk=after_walk)
    record = 2 * KB  # the retired payload.json may be counted, nothing more
    assert 0 <= tier._current_bytes_for_cap() - _on_disk(tier) <= record
    if earlier_census:
        assert tier._current_bytes_for_cap() == _on_disk(tier)


@pytest.mark.parametrize("after_walk", (True, False))
def test_a_torn_census_is_exact_across_an_eviction_and_an_install(
    tier, monkeypatch, after_walk
):
    _four(tier)

    def change():
        assert tier._evict_until_room(0, cap_bytes=350 * KB)
        _seed(tier, "new", [_blob("new", 70 * KB)])

    _census_with(tier, monkeypatch, change, after_walk=after_walk)
    assert tier._current_bytes_for_cap() == _on_disk(tier)


@pytest.mark.parametrize("earlier_census", (True, False))
def test_a_row_another_server_commits_during_a_census_is_priced(
    tier, tmp_path, monkeypatch, earlier_census
):
    """This tier's generation does not move for it."""
    _four(tier)
    if earlier_census:
        tier._managed_disk_usage(force=True)
    other = SessionBankColdTier(base_dir=tier.base_dir, mode="on", min_prefix_tokens=2)
    try:
        deadline = time.time() + 5  # its cleanup at open would take the new blob
        while "startup_reconcile" not in other._stats and time.time() < deadline:
            time.sleep(0.01)
        _census_with(
            tier, monkeypatch, lambda: _seed(other, "new", [_blob("new", 70 * KB)])
        )
        assert tier._current_bytes_for_cap() == _on_disk(tier)
    finally:
        other.close()


def test_a_torn_census_still_finds_large_orphans(tier, monkeypatch):
    _four(tier)
    orphan, raw = _blob("orphan", 300 * KB)
    tier._write_blob(orphan, raw)
    _census_with(tier, monkeypatch, lambda: _seed(tier, "new", [_blob("new", KB)]))
    assert _on_disk(tier) - 2 * KB <= tier._current_bytes_for_cap() <= _on_disk(tier) + 2 * KB


def test_a_row_that_books_too_much_stays_healed_after_a_change(tier):
    """Why the estimate may be negative also for an outdated snapshot."""
    _seed(tier, "over", [_blob("over", 100 * KB)], booked=500 * KB)
    tier._managed_disk_usage(force=True)
    _seed(tier, "new", [_blob("new", KB)])
    assert tier._current_bytes_for_cap() == _on_disk(tier)


# --- 4. payloads are read once -------------------------------------------------


def _count_reads(monkeypatch):
    reads = []
    original = reconcile_module.read_entry_blob_hashes

    def read(entry_dir):
        reads.append(entry_dir.name)
        return original(entry_dir)

    monkeypatch.setattr(reconcile_module, "read_entry_blob_hashes", read)
    monkeypatch.setattr(cold_tier_module, "read_entry_blob_hashes", read)
    return reads


def test_an_interrupted_eviction_does_not_read_payloads_again(tier, monkeypatch):
    ids = _four(tier)
    reads = _count_reads(monkeypatch)
    calls = []

    def arrival():
        calls.append(True)
        if len(calls) == 3:
            raise ColdEncodeInterrupted()

    with pytest.raises(ColdEncodeInterrupted):
        tier._evict_until_room(0, cap_bytes=350 * KB, on_yield=arrival)
    first = len(reads)
    assert 1 <= first < 4
    assert tier._evict_until_room(0, cap_bytes=350 * KB) is True
    # The rest once, and the victim's own full list.
    assert len(reads) == 4 + 1
    assert set(tier._blob_keys) == set(ids[1:]), "dropped with the entry"


def test_an_installed_entry_is_known_without_a_read(tier, monkeypatch):
    reads = _count_reads(monkeypatch)
    for writer in (tier.spill_entry, tier.put_entry):
        entry = _entry(40 if writer == tier.spill_entry else 56, 512)
        assert writer(entry) and tier.flush(timeout_s=10)
    reads.clear()
    keys, unreadable = tier._live_blob_keys({})
    assert len(keys) == 2 and not unreadable and not reads
    for entry_id, known in keys.items():
        names = reconcile_module.entry_blob_hashes(_payload(tier, entry_id).parent)
        assert len(known) == len(names) > 0


def test_an_installed_entry_counts_as_saved_when_the_index_fails(tier, monkeypatch):
    """The manifest row is the commit point; nothing after it may undo it."""

    def fail(*_args):
        raise OSError("stat failed")

    monkeypatch.setattr(tier, "_remember_blob_keys", fail)
    entry = _entry(40, 512)
    assert tier.spill_entry(entry)
    assert tier.is_published(entry) and tier.stats()["write_failures"] == 0


def test_a_rewritten_payload_is_read_again(tier, monkeypatch):
    entry_id = _seed(tier, "one", [_blob("one", KB)])
    before = tier._live_blob_keys({})[0][entry_id]
    digest, raw = _blob("two", KB)
    text = json.dumps({"tensor_blobs": {"t": {"sha256": digest, "nbytes": len(raw)}}})
    _payload(tier, entry_id).write_text(text, encoding="utf-8")
    assert list(tier._live_blob_keys({})[0][entry_id]) != list(before)


def test_the_payload_index_is_bounded(tier, monkeypatch):
    monkeypatch.setattr(cold_tier_module, "_BLOB_KEYS_MAX_BYTES", 2 * 8)
    ids = _four(tier)
    assert set(tier._live_blob_keys({})[0]) == set(ids)
    assert len(tier._blob_keys) == 2
    # One pass still reads each of them once.
    reads = _count_reads(monkeypatch)
    assert tier._evict_until_room(0, cap_bytes=150 * KB) is True
    assert len(reads) <= 4 + 3 + 1


# --- 5. archive ------------------------------------------------------------------


def test_archive_starts_with_a_clean_ledger(tier):
    ids = _four(tier)
    _seed(tier, "over", [_blob("over", KB)], booked=900 * KB)
    tier._managed_disk_usage(force=True)
    tier._live_blob_keys({})
    with tier._connect() as conn:
        row = conn.execute("SELECT * FROM entries WHERE entry_id = ?", (ids[0],)).fetchone()
    tier._delete_entry_row(row)
    tier.archive()
    assert tier._current_bytes_for_cap() == 0
    assert tier.stats()["live_file_bytes"] == 0
    deadline = time.time() + 5  # the census that stats() started
    while tier._disk_usage_scan_running and time.time() < deadline:
        time.sleep(0.01)
    assert not tier._blob_keys and not tier._pending_free
    _seed(tier, "new", [_blob("new", 10 * KB)])
    assert tier._current_bytes_for_cap() == _on_disk(tier)


def test_a_census_that_an_archive_overtook_is_not_installed(tier, monkeypatch):
    _four(tier)
    original = tier._scan_managed_disk_usage

    def scan():
        usage = original()
        tier.archive()
        return usage

    monkeypatch.setattr(tier, "_scan_managed_disk_usage", scan)
    tier._managed_disk_usage(force=True)
    assert tier._current_bytes_for_cap() == 0
