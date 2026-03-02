"""
tests/test_disk_manager.py
~~~~~~~~~~~~~~~~~~~~~~~~~~

Unit tests for the DiskManager (mmap-backed, bitmap-tracked page I/O).
"""

from __future__ import annotations

import os
import tempfile

import pytest

from zenith_cache.common.exceptions import (
    DiskIOException,
    PageNotFoundException,
)
from zenith_cache.storage.disk_manager import DiskManager, PAGE_SIZE


# ── Fixtures ─────────────────────────────────────────────────────────


@pytest.fixture
def tmp_db(tmp_path):
    """Yield a DiskManager backed by a temp file, closed after test."""
    db_path = tmp_path / "test.db"
    dm = DiskManager(db_path=db_path, page_size=PAGE_SIZE, initial_pages=16)
    yield dm
    dm.close()


# ── Allocation ───────────────────────────────────────────────────────


class TestAllocation:
    def test_allocate_returns_sequential_ids(self, tmp_db: DiskManager) -> None:
        pid0 = tmp_db.allocate_page()
        pid1 = tmp_db.allocate_page()
        assert pid0 == 0
        assert pid1 == 1

    def test_deallocate_and_reallocate(self, tmp_db: DiskManager) -> None:
        pid = tmp_db.allocate_page()
        tmp_db.deallocate_page(pid)
        assert not tmp_db.is_allocated(pid)
        pid2 = tmp_db.allocate_page()
        assert pid2 == pid  # reclaimed

    def test_deallocate_unallocated_page(self, tmp_db: DiskManager) -> None:
        with pytest.raises(PageNotFoundException):
            tmp_db.deallocate_page(0)  # never allocated

    def test_is_allocated(self, tmp_db: DiskManager) -> None:
        assert not tmp_db.is_allocated(0)
        pid = tmp_db.allocate_page()
        assert tmp_db.is_allocated(pid)

    def test_negative_page_id(self, tmp_db: DiskManager) -> None:
        assert not tmp_db.is_allocated(-1)


# ── Read / Write ─────────────────────────────────────────────────────


class TestReadWrite:
    def test_write_then_read_roundtrip(self, tmp_db: DiskManager) -> None:
        pid = tmp_db.allocate_page()
        data = bytearray(PAGE_SIZE)
        data[0] = 0xDE
        data[1] = 0xAD
        data[-1] = 0xFF
        tmp_db.write_page(pid, data)

        result = tmp_db.read_page(pid)
        assert result[0] == 0xDE
        assert result[1] == 0xAD
        assert result[-1] == 0xFF

    def test_read_returns_bytearray(self, tmp_db: DiskManager) -> None:
        pid = tmp_db.allocate_page()
        result = tmp_db.read_page(pid)
        assert isinstance(result, bytearray)
        assert len(result) == PAGE_SIZE

    def test_write_wrong_size_raises(self, tmp_db: DiskManager) -> None:
        pid = tmp_db.allocate_page()
        with pytest.raises(ValueError, match="exactly"):
            tmp_db.write_page(pid, b"short")

    def test_read_unallocated_raises(self, tmp_db: DiskManager) -> None:
        with pytest.raises(PageNotFoundException):
            tmp_db.read_page(0)

    def test_write_unallocated_raises(self, tmp_db: DiskManager) -> None:
        with pytest.raises(PageNotFoundException):
            tmp_db.write_page(0, bytearray(PAGE_SIZE))

    def test_page_0_boundary(self, tmp_db: DiskManager) -> None:
        """Page 0 lives right after the header — verify no overlap."""
        pid = tmp_db.allocate_page()
        assert pid == 0
        data = bytearray(range(256)) * (PAGE_SIZE // 256)
        tmp_db.write_page(pid, data)
        assert tmp_db.read_page(pid) == data

    def test_multiple_pages_independent(self, tmp_db: DiskManager) -> None:
        """Writing to one page must not corrupt another."""
        p0 = tmp_db.allocate_page()
        p1 = tmp_db.allocate_page()

        d0 = bytearray(b"\xAA" * PAGE_SIZE)
        d1 = bytearray(b"\xBB" * PAGE_SIZE)

        tmp_db.write_page(p0, d0)
        tmp_db.write_page(p1, d1)

        assert tmp_db.read_page(p0) == d0
        assert tmp_db.read_page(p1) == d1


# ── Persistence ──────────────────────────────────────────────────────


class TestPersistence:
    def test_data_survives_reopen(self, tmp_path) -> None:
        """Closing and re-opening the db file preserves data."""
        db_path = tmp_path / "persist.db"
        dm1 = DiskManager(db_path=db_path, initial_pages=8)
        pid = dm1.allocate_page()
        data = bytearray(b"\x42" * PAGE_SIZE)
        dm1.write_page(pid, data)
        dm1.close()

        dm2 = DiskManager(db_path=db_path)
        assert dm2.is_allocated(pid)
        assert dm2.read_page(pid) == data
        dm2.close()


# ── Properties ───────────────────────────────────────────────────────


class TestProperties:
    def test_page_size(self, tmp_db: DiskManager) -> None:
        assert tmp_db.page_size == PAGE_SIZE

    def test_num_pages(self, tmp_db: DiskManager) -> None:
        assert tmp_db.num_pages == 16

    def test_invalid_page_size(self, tmp_path) -> None:
        with pytest.raises(ValueError):
            DiskManager(db_path=tmp_path / "bad.db", page_size=100)


# ── Context manager ─────────────────────────────────────────────────


class TestContextManager:
    def test_with_statement(self, tmp_path) -> None:
        db_path = tmp_path / "ctx.db"
        with DiskManager(db_path=db_path, initial_pages=4) as dm:
            pid = dm.allocate_page()
            dm.write_page(pid, bytearray(PAGE_SIZE))
        # Should not raise after close
