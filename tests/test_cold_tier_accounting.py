"""SSD cold tier: the priced bytes stay the bytes on disk through evictions.

Live store, 2026-12: 63.77 GB of blobs, 61.84 GB of them named by live
entries, but the manifest rows booked only 41.19 GB. A row books the bytes its
write added; blobs an older entry paid for stay on disk when that entry is
retired and a newer one still names them. The eviction loop counted the
retired row's whole booking as freed, so it stopped early and reported a store
under its cap that was not, and /health showed 22.8 GB of live blobs as
``untracked`` beside 1.9 GB of real garbage.

Contract pinned here:

- after an eviction the cap gate prices exactly what is on disk, with no walk;
- the eviction goes on until the bytes really are free, and keeps every blob a
  live entry or a write in flight names;
- payloads are read a fixed number of times per eviction, never per victim;
- wrong bookings in an old manifest, low or high, heal at the start census;
- blobs a save wrote before it gave up are counted, once, also after a retry;
- live bytes no row books and true orphans are separate figures.
"""

from __future__ import annotations

import random
import threading
import time

import mlx.core as mx
import pytest
from test_cold_tier_age_limit import (
    IDENTITY,
    KB,
    _assert_live_blobs_whole,
    _blob,
    _entry_ids,
    _seed,
)
from test_cold_tier_store_lock import _KV, _entry

from mtplx.cache_bank import cold_tier as cold_tier_module
from mtplx.cache_bank import reconcile as reconcile_module
from mtplx.cache_bank.codec import ColdEncodeInterrupted
from mtplx.cache_bank.cold_tier import SessionBankColdTier


def _on_disk(tier) -> int:
    return sum(
        path.stat().st_size
        for path in tier.base_dir.rglob("*")
        if path.is_file() and not path.name.startswith("manifest.sqlite")
    )


@pytest.fixture
def tier(tmp_path):
    cold = SessionBankColdTier(
        base_dir=tmp_path / "bank", mode="on", min_prefix_tokens=2, max_bytes=10**9
    )
    yield cold
    cold.close()


def test_retiring_the_entry_that_booked_shared_blobs_keeps_them_priced(tier):
    shared = _blob("shared", 100 * KB)
    _seed(tier, "older", [shared], age_s=60)
    newer = _seed(tier, "newer", [shared, _blob("tail", 10 * KB)])
    tier._managed_disk_usage(force=True)
    assert tier._current_bytes_for_cap() == _on_disk(tier)

    # Only the older entry may go, and its blobs stay: there is no room.
    assert (
        tier._evict_until_room(0, cap_bytes=50 * KB, protect=frozenset({newer})) is False
    )

    assert _entry_ids(tier) == {newer}
    _assert_live_blobs_whole(tier)
    assert tier._current_bytes_for_cap() == _on_disk(tier) > 110 * KB
    # The stats say the same at once, without a new walk.
    stats = tier.stats()
    assert stats["shared_live_file_bytes"] == 100 * KB
    assert stats["orphan_file_bytes"] == 0
    assert stats["untracked_file_bytes"] == 100 * KB
    assert stats["live_file_bytes"] == _on_disk(tier)


def test_eviction_goes_on_until_the_bytes_are_really_free(tier):
    shared = _blob("shared", 100 * KB)
    first = _seed(tier, "first", [shared], age_s=90)
    second = _seed(tier, "second", [shared, _blob("tail", KB)], age_s=60)
    other = _seed(tier, "other", [_blob("other", 50 * KB)], age_s=30)
    newest = _seed(tier, "newest", [_blob("newest", 20 * KB)])
    tier._managed_disk_usage(force=True)
    cap = _on_disk(tier) - 90 * KB

    assert tier._evict_until_room(0, cap_bytes=cap) is True

    assert _on_disk(tier) <= cap
    assert _entry_ids(tier) == {other, newest}, (first, second)
    _assert_live_blobs_whole(tier)
    assert tier._current_bytes_for_cap() == _on_disk(tier)


def test_a_blob_a_write_in_flight_claims_survives_and_stays_priced(tier):
    claimed, free = _blob("claimed", 40 * KB), _blob("free", 40 * KB)
    _seed(tier, "victim", [claimed, free])
    tier._managed_disk_usage(force=True)
    tier._claim_inflight(digests={claimed[0]})
    try:
        assert tier._evict_until_room(0, cap_bytes=10 * KB) is False
        assert tier._cleanup_untracked_cache_once()["files_deleted"] == 0
        assert tier._blob_path(claimed[0]).read_bytes() == claimed[1]
        assert not tier._blob_path(free[0]).exists()
        assert tier._current_bytes_for_cap() == _on_disk(tier) == 40 * KB
    finally:
        tier._release_inflight(digests={claimed[0]})


def test_an_interrupted_eviction_leaves_its_blobs_priced_as_orphans(tier, monkeypatch):
    """An owner-thread spill gives way between retiring rows and deleting
    blobs. The blobs wait for the cleanup, and while it runs the next write
    must not evict live entries to pay for them."""
    monkeypatch.setattr(tier, "_start_orphan_cleanup", lambda **_kwargs: None)
    _seed(tier, "victim", [_blob("victim", 80 * KB)], age_s=60)
    _seed(tier, "kept", [_blob("kept", 30 * KB)])
    tier._managed_disk_usage(force=True)
    calls = []

    def arrival():
        with tier._connect() as conn:
            retired = conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0] < 2
        calls.append(retired)
        if retired:
            raise ColdEncodeInterrupted()

    with pytest.raises(ColdEncodeInterrupted):
        tier._evict_until_room(0, cap_bytes=50 * KB, on_yield=arrival)

    assert tier._current_bytes_for_cap() == _on_disk(tier) > 110 * KB
    assert tier._reclaimable_bytes_estimate() == 80 * KB
    with tier._disk_usage_lock:
        tier._orphan_cleanup_running = True
    try:
        assert tier._current_bytes_for_cap() == _on_disk(tier) - 80 * KB
    finally:
        with tier._disk_usage_lock:
            tier._orphan_cleanup_running = False


def test_payload_reads_do_not_grow_with_the_number_of_victims(tier, monkeypatch):
    for index in range(12):
        _seed(tier, f"e{index}", [_blob(f"b{index}-", 10 * KB)], age_s=100 - index)
    tier._managed_disk_usage(force=True)
    reads = [0]
    original = reconcile_module.read_entry_blob_sizes

    def counted(entry_dir):
        reads[0] += 1
        return original(entry_dir)

    monkeypatch.setattr(reconcile_module, "read_entry_blob_sizes", counted)
    monkeypatch.setattr(cold_tier_module, "read_entry_blob_sizes", counted)
    assert tier._evict_until_room(0, cap_bytes=25 * KB) is True
    assert len(_entry_ids(tier)) == 2
    # One index of all 12, and the full list of each of the 10 victims.
    assert reads[0] == 12 + 10


@pytest.mark.parametrize("booked", (16, 500 * KB), ids=("too_low", "too_high"))
def test_wrong_bookings_in_an_old_manifest_heal_at_the_start_census(tmp_path, booked):
    base = tmp_path / "bank"
    old = SessionBankColdTier(base_dir=base, mode="on", min_prefix_tokens=2)
    _seed(old, "survivor", [_blob("shared", 100 * KB)], booked=booked)
    old.close()

    cold = SessionBankColdTier(base_dir=base, mode="on", min_prefix_tokens=2)
    try:
        deadline = time.time() + 10
        while "startup_reconcile" not in cold._stats and time.time() < deadline:
            time.sleep(0.01)
        assert cold._current_bytes_for_cap() == _on_disk(cold)
        stats = cold.stats()
        assert stats["live_file_bytes"] == _on_disk(cold)
        assert stats["orphan_file_bytes"] == 0
        assert (stats["shared_live_file_bytes"] >= 100 * KB) is (booked == 16)
        _assert_live_blobs_whole(cold)
        # And it stays exact when the wrongly booked row goes.
        assert cold._evict_until_room(0, cap_bytes=1) is True
        assert cold._current_bytes_for_cap() == _on_disk(cold) == 0
    finally:
        cold.close()


# --- the real writers --------------------------------------------------------


@pytest.mark.parametrize("writer", ("spill", "staged"))
def test_the_newer_entry_restores_after_the_older_one_is_evicted(tier, writer):
    older, newer = _entry(40, 1024), _entry(56, 1280)
    for entry in (older, newer):
        if writer == "spill":
            assert tier.spill_entry(entry)
        else:
            assert tier.put_entry(entry)
            assert tier.flush(timeout_s=30)
    tier._managed_disk_usage(force=True)
    newer_id = tier.entry_id_for(newer)
    tier._evict_until_room(0, cap_bytes=1, protect=frozenset({newer_id}))

    assert _entry_ids(tier) == {newer_id}
    record = tier.lookup(list(range(1, 57)), **IDENTITY)
    assert record is not None and record.entry_id == newer_id
    assert mx.array_equal(record.cache_snapshot.states[0], _KV(1280).state).item()
    assert tier._current_bytes_for_cap() == _on_disk(tier)


@pytest.mark.parametrize("fault", ("yield", "disk", "encode", "rename", "row"))
@pytest.mark.parametrize("writer", ("spill", "staged"))
def test_what_a_failed_save_left_behind_is_counted_once(tier, monkeypatch, writer, fault):
    if writer == "staged" and fault in ("yield", "encode"):
        pytest.skip("the writer thread gets finished bytes")
    assert tier.spill_entry(_entry(40, 1024))
    tier._managed_disk_usage(force=True)
    write, wrote = tier._write_blob, []
    errors = {"yield": ColdEncodeInterrupted(), "disk": OSError(28, "full"), "encode": KeyError()}

    def failing_write(digest, raw):
        if len(wrote) == 2 and fault in errors:
            raise errors[fault]
        added = write(digest, raw)
        if added:
            wrote.append(len(raw))
        return added

    def fail(*_args, **_kwargs):
        raise OSError(28, "full")

    def save():
        entry = _entry(72, 2560)
        if writer == "spill":
            return tier.spill_entry(entry)
        assert tier.put_entry(entry) and tier.flush(timeout_s=30)
        return tier.is_published(entry)

    with monkeypatch.context() as patch:
        patch.setattr(tier, "_write_blob", failing_write)
        if fault == "rename":
            patch.setattr(cold_tier_module.tempfile, "mkdtemp", fail)
        elif fault == "row":
            patch.setattr(tier, "_insert_manifest", fail)
        assert not save()
    assert wrote
    assert tier._current_bytes_for_cap() == _on_disk(tier)

    # The retry reuses those blobs: not too high now, nor after they go.
    assert save()
    assert tier._current_bytes_for_cap() == _on_disk(tier)
    tier._cleanup_untracked_cache_once()
    assert tier._current_bytes_for_cap() == _on_disk(tier)
    tier._evict_until_room(0, cap_bytes=1)
    assert tier._current_bytes_for_cap() == _on_disk(tier) == 0


def test_a_spill_that_adds_no_blob_books_only_its_payload(tier):
    """physical 0 fell back to the logical size: the store was priced as if
    every fully shared copy were a second one."""
    first = _entry(40, 1024)
    assert tier.spill_entry(first)
    tier._managed_disk_usage(force=True)
    again = _entry(40, 1024)
    again.snapshot_epoch = 41
    assert tier.spill_entry(again)
    assert len(_entry_ids(tier)) == 2
    assert tier._current_bytes_for_cap() == _on_disk(tier)


def test_stats_does_not_wait_for_the_store_lock(tier):
    _seed(tier, "live", [_blob("live", 20 * KB)])
    tier._managed_disk_usage(force=True)
    done = threading.Event()
    with tier._base_lock:
        reader = threading.Thread(target=lambda: (tier.stats(), done.set()))
        reader.start()
        assert done.wait(5), "/health waited behind a writer"
    reader.join()


def test_the_count_equals_the_disk_after_each_of_1000_evictions(tier):
    """Random sharing: each entry takes blobs that others have or had."""
    rng = random.Random(7)
    pool = [_blob(f"pool{i}-", rng.randrange(200, 3000)) for i in range(120)]
    for index in range(30):
        _seed(tier, f"s{index}", rng.sample(pool, rng.randrange(1, 12)), age_s=1e6 - index)
    tier._managed_disk_usage(force=True)
    index = 30
    while tier._stats["entries_evicted"] < 1000:
        for _ in range(rng.randrange(1, 9)):
            blobs = rng.sample(pool, rng.randrange(1, 12))
            _seed(tier, f"s{index}", blobs, age_s=1e6 - index)
            index += 1
        cap = _on_disk(tier) - rng.randrange(1, 40000)
        assert tier._evict_until_room(0, cap_bytes=cap) is True
        assert tier._current_bytes_for_cap() == _on_disk(tier) <= cap
        assert not tier._pending_free
    _assert_live_blobs_whole(tier)
    # No blob of a removed entry is left behind either.
    assert tier._cleanup_untracked_cache_once()["files_deleted"] == 0
    assert not tier._stats["orphan_cleanup_runs"]
