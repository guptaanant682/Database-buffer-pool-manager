"""
tests/test_lru_k.py
~~~~~~~~~~~~~~~~~~~

Comprehensive unit tests for the LRU-K replacement policy.

Coverage targets:
  • Empty replacer behaviour
  • Under-K vs full-K eviction ordering
  • Pinning prevents eviction
  • remove() clears history
  • K=1 degrades to standard LRU
  • Large K values
"""

from __future__ import annotations

import pytest

from zenith_cache.replacer.lru_k import LRUKReplacer


# ── Fixtures ─────────────────────────────────────────────────────────


@pytest.fixture
def replacer() -> LRUKReplacer:
    """A default replacer with 5 frames and K=2."""
    return LRUKReplacer(num_frames=5, k=2)


# ── Basic behaviour ─────────────────────────────────────────────────


class TestBasic:
    def test_empty_victim(self, replacer: LRUKReplacer) -> None:
        """No frames tracked → victim() returns None."""
        assert replacer.victim() is None

    def test_single_frame_evictable(self, replacer: LRUKReplacer) -> None:
        replacer.record_access(0)
        replacer.set_evictable(0, True)
        assert replacer.victim() == 0

    def test_single_frame_pinned(self, replacer: LRUKReplacer) -> None:
        replacer.record_access(0)
        # Default state after first access: non-evictable
        assert replacer.victim() is None

    def test_size_property(self, replacer: LRUKReplacer) -> None:
        """size reflects the number of evictable frames."""
        assert replacer.size == 0
        replacer.record_access(0)
        replacer.set_evictable(0, True)
        assert replacer.size == 1
        replacer.record_access(1)
        replacer.set_evictable(1, True)
        assert replacer.size == 2
        replacer.set_evictable(0, False)
        assert replacer.size == 1


# ── Under-K vs full-K eviction ──────────────────────────────────────


class TestEvictionPriority:
    def test_under_k_evicted_before_full_k(self) -> None:
        """Frames with < K accesses are evicted before frames with ≥ K."""
        r = LRUKReplacer(num_frames=3, k=2)

        # Frame 0: 2 accesses (full-K)
        r.record_access(0)
        r.record_access(0)
        r.set_evictable(0, True)

        # Frame 1: 1 access (under-K)
        r.record_access(1)
        r.set_evictable(1, True)

        assert r.victim() == 1  # under-K first

    def test_under_k_fifo_order(self) -> None:
        """Among under-K frames, the one with the earliest first access is evicted."""
        r = LRUKReplacer(num_frames=5, k=3)

        r.record_access(2)  # first access earliest
        r.record_access(3)
        r.set_evictable(2, True)
        r.set_evictable(3, True)

        assert r.victim() == 2  # oldest newcomer

    def test_full_k_lru_order(self) -> None:
        """Among full-K frames, the one with the oldest K-th-from-last access wins."""
        r = LRUKReplacer(num_frames=4, k=2)

        # Frame 0: accesses at t=1, t=2
        r.record_access(0)
        r.record_access(0)
        # Frame 1: accesses at t=3, t=4
        r.record_access(1)
        r.record_access(1)

        r.set_evictable(0, True)
        r.set_evictable(1, True)

        assert r.victim() == 0  # older K-th-back timestamp

    def test_mixed_eviction_sequence(self) -> None:
        """Full eviction sequence: under-K drained first, then full-K."""
        r = LRUKReplacer(num_frames=4, k=2)

        # Frame 0: full-K
        r.record_access(0)
        r.record_access(0)
        r.set_evictable(0, True)

        # Frame 1: under-K
        r.record_access(1)
        r.set_evictable(1, True)

        # Frame 2: full-K (but older)
        # Need to record before frame 0 to make it older.
        # Since frame 0 already has accesses at t=1,2 and frame 2 will
        # get accesses at t=5,6 — frame 0 is actually older.
        r.record_access(2)
        r.record_access(2)
        r.set_evictable(2, True)

        # 1st eviction: under-K frame 1
        assert r.victim() == 1
        r.remove(1)

        # 2nd eviction: full-K frame 0 (older K-th-back)
        assert r.victim() == 0
        r.remove(0)

        # 3rd eviction: frame 2
        assert r.victim() == 2


# ── Pin / Unpin ──────────────────────────────────────────────────────


class TestPinning:
    def test_pinned_frame_not_evicted(self) -> None:
        r = LRUKReplacer(num_frames=3, k=2)
        r.record_access(0)
        r.record_access(1)
        r.set_evictable(0, False)  # explicitly pinned
        r.set_evictable(1, True)
        assert r.victim() == 1

    def test_all_pinned_returns_none(self) -> None:
        r = LRUKReplacer(num_frames=3, k=2)
        r.record_access(0)
        r.record_access(1)
        # Both default to non-evictable
        assert r.victim() is None

    def test_unpin_makes_evictable(self) -> None:
        r = LRUKReplacer(num_frames=3, k=2)
        r.record_access(0)
        assert r.victim() is None
        r.set_evictable(0, True)
        assert r.victim() == 0


# ── Remove ───────────────────────────────────────────────────────────


class TestRemove:
    def test_remove_clears_history(self) -> None:
        r = LRUKReplacer(num_frames=3, k=2)
        r.record_access(0)
        r.record_access(0)
        r.set_evictable(0, True)
        assert r.victim() == 0

        r.remove(0)
        assert r.victim() is None
        assert r.size == 0

    def test_remove_nonexistent(self) -> None:
        """Removing a frame that isn't tracked should not raise."""
        r = LRUKReplacer(num_frames=3, k=2)
        r.remove(99)  # no-op, no error


# ── Edge cases ───────────────────────────────────────────────────────


class TestEdgeCases:
    def test_k_equals_one_is_standard_lru(self) -> None:
        """With K=1, LRU-K degrades to standard LRU."""
        r = LRUKReplacer(num_frames=4, k=1)
        r.record_access(0)
        r.record_access(1)
        r.record_access(2)
        r.set_evictable(0, True)
        r.set_evictable(1, True)
        r.set_evictable(2, True)

        # All have exactly 1 access (full-K with K=1).
        # Frame 0 has the oldest timestamp.
        assert r.victim() == 0

    def test_large_k(self) -> None:
        """With large K, most frames stay in the under-K bucket."""
        r = LRUKReplacer(num_frames=3, k=100)
        for _ in range(50):
            r.record_access(0)
        r.set_evictable(0, True)
        # 50 < 100 → still under-K
        assert r.victim() == 0

    def test_invalid_params(self) -> None:
        with pytest.raises(ValueError):
            LRUKReplacer(num_frames=0)
        with pytest.raises(ValueError):
            LRUKReplacer(num_frames=5, k=0)

    def test_re_access_after_remove(self) -> None:
        """A removed frame can be re-registered by a new access."""
        r = LRUKReplacer(num_frames=3, k=2)
        r.record_access(0)
        r.set_evictable(0, True)
        r.remove(0)
        assert r.victim() is None

        r.record_access(0)
        r.set_evictable(0, True)
        assert r.victim() == 0
