"""
tests/test_buffer_pool.py
~~~~~~~~~~~~~~~~~~~~~~~~~

Unit tests for the BufferPoolManager.
"""

from __future__ import annotations

import pytest

from zenith_cache.buffer.buffer_pool import BufferPoolManager
from zenith_cache.common.exceptions import (
    BufferFullException,
    PagePinnedException,
)
from zenith_cache.storage.disk_manager import DiskManager, PAGE_SIZE


# ── Fixtures ─────────────────────────────────────────────────────────


@pytest.fixture
def env(tmp_path):
    """Create a DiskManager + BufferPoolManager, clean up after."""
    db_path = tmp_path / "bpm_test.db"
    dm = DiskManager(db_path=db_path, initial_pages=64)
    bpm = BufferPoolManager(pool_size=5, disk_manager=dm, k=2)
    yield dm, bpm
    dm.close()


# ── Fetch / Unpin ────────────────────────────────────────────────────


class TestFetch:
    def test_fetch_cold_page(self, env) -> None:
        dm, bpm = env
        pid = dm.allocate_page()
        dm.write_page(pid, bytearray(b"\xAA" * PAGE_SIZE))

        page = bpm.fetch_page(pid)
        assert page.page_id == pid
        assert page.pin_count == 1
        assert page.data[0] == 0xAA

    def test_fetch_cached_page_is_hit(self, env) -> None:
        dm, bpm = env
        pid = dm.allocate_page()
        dm.write_page(pid, bytearray(PAGE_SIZE))

        p1 = bpm.fetch_page(pid)
        p2 = bpm.fetch_page(pid)
        assert p1 is p2  # same Page object
        assert p2.pin_count == 2
        assert bpm.metrics.hits >= 1

    def test_unpin(self, env) -> None:
        dm, bpm = env
        pid = dm.allocate_page()
        dm.write_page(pid, bytearray(PAGE_SIZE))
        bpm.fetch_page(pid)

        result = bpm.unpin_page(pid, is_dirty=False)
        assert result is True

    def test_unpin_nonexistent(self, env) -> None:
        _, bpm = env
        assert bpm.unpin_page(9999, is_dirty=False) is False

    def test_unpin_sets_dirty(self, env) -> None:
        dm, bpm = env
        pid = dm.allocate_page()
        dm.write_page(pid, bytearray(PAGE_SIZE))
        page = bpm.fetch_page(pid)
        bpm.unpin_page(pid, is_dirty=True)
        assert page.is_dirty is True

    def test_dirty_is_sticky(self, env) -> None:
        """Unpinning with is_dirty=False should NOT clear a dirty flag."""
        dm, bpm = env
        pid = dm.allocate_page()
        dm.write_page(pid, bytearray(PAGE_SIZE))
        page = bpm.fetch_page(pid)
        bpm.unpin_page(pid, is_dirty=True)
        bpm.fetch_page(pid)
        bpm.unpin_page(pid, is_dirty=False)
        assert page.is_dirty is True  # still dirty


# ── Flush ────────────────────────────────────────────────────────────


class TestFlush:
    def test_flush_page(self, env) -> None:
        dm, bpm = env
        pid = dm.allocate_page()
        dm.write_page(pid, bytearray(PAGE_SIZE))
        page = bpm.fetch_page(pid)
        page.data[0] = 0xFF
        bpm.unpin_page(pid, is_dirty=True)

        bpm.flush_page(pid)
        assert page.is_dirty is False
        assert dm.read_page(pid)[0] == 0xFF

    def test_flush_nonexistent(self, env) -> None:
        _, bpm = env
        assert bpm.flush_page(9999) is False

    def test_flush_all(self, env) -> None:
        dm, bpm = env
        pids = []
        for i in range(3):
            pid = dm.allocate_page()
            dm.write_page(pid, bytearray(PAGE_SIZE))
            pids.append(pid)

        for pid in pids:
            page = bpm.fetch_page(pid)
            page.data[0] = pid + 1
            bpm.unpin_page(pid, is_dirty=True)

        bpm.flush_all_pages()

        for pid in pids:
            assert dm.read_page(pid)[0] == pid + 1


# ── New / Delete ─────────────────────────────────────────────────────


class TestNewDelete:
    def test_new_page(self, env) -> None:
        _, bpm = env
        page = bpm.new_page()
        assert page is not None
        assert page.page_id >= 0
        assert page.pin_count == 1

    def test_delete_page(self, env) -> None:
        dm, bpm = env
        page = bpm.new_page()
        pid = page.page_id
        bpm.unpin_page(pid)
        assert bpm.delete_page(pid) is True
        assert not dm.is_allocated(pid)

    def test_delete_pinned_raises(self, env) -> None:
        _, bpm = env
        page = bpm.new_page()
        with pytest.raises(PagePinnedException):
            bpm.delete_page(page.page_id)

    def test_delete_nonexistent(self, env) -> None:
        _, bpm = env
        assert bpm.delete_page(9999) is False


# ── Eviction ─────────────────────────────────────────────────────────


class TestEviction:
    def test_eviction_when_pool_full(self, env) -> None:
        dm, bpm = env
        # Pool size is 5.  Fill it entirely, then unpin all.
        pages = []
        for _ in range(5):
            p = bpm.new_page()
            pages.append(p)

        for p in pages:
            bpm.unpin_page(p.page_id)

        # Fetching a 6th page should trigger eviction — no exception.
        pid = dm.allocate_page()
        dm.write_page(pid, bytearray(PAGE_SIZE))
        page = bpm.fetch_page(pid)
        assert page.page_id == pid
        assert bpm.metrics.evictions >= 1

    def test_all_pinned_raises_buffer_full(self, env) -> None:
        _, bpm = env
        # Pin 5 pages (entire pool) without unpinning.
        for _ in range(5):
            bpm.new_page()

        with pytest.raises(BufferFullException):
            bpm.new_page()  # no room, all pinned

    def test_dirty_page_written_on_eviction(self, env) -> None:
        dm, bpm = env
        pids = []
        for _ in range(5):
            p = bpm.new_page()
            p.data[0] = 0xFE
            pids.append(p.page_id)
            bpm.unpin_page(p.page_id, is_dirty=True)

        # Trigger eviction
        extra_pid = dm.allocate_page()
        dm.write_page(extra_pid, bytearray(PAGE_SIZE))
        bpm.fetch_page(extra_pid)

        # At least one evicted dirty page should have been flushed
        assert bpm.metrics.disk_writes >= 1
