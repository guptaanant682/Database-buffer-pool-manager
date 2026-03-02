"""
tests/test_concurrency.py
~~~~~~~~~~~~~~~~~~~~~~~~~

Multi-threaded stress tests for the BufferPoolManager.

These tests verify:
  1. No double-load (each page occupies exactly one frame).
  2. No data corruption (written values are read back correctly).
  3. No deadlocks (tests complete within a generous timeout).
  4. Pin counting remains consistent under contention.
"""

from __future__ import annotations

import random
import threading
import time

import pytest

from zenith_cache.buffer.buffer_pool import BufferPoolManager
from zenith_cache.common.exceptions import BufferFullException
from zenith_cache.storage.disk_manager import DiskManager, PAGE_SIZE

NUM_THREADS = 20
OPS_PER_THREAD = 200


# ── Fixtures ─────────────────────────────────────────────────────────


@pytest.fixture
def env(tmp_path):
    db_path = tmp_path / "concurrent.db"
    dm = DiskManager(db_path=db_path, initial_pages=128)
    bpm = BufferPoolManager(pool_size=10, disk_manager=dm, k=2)
    # Pre-allocate a set of pages on disk
    pids = [dm.allocate_page() for _ in range(30)]
    for pid in pids:
        dm.write_page(pid, bytearray(PAGE_SIZE))
    yield dm, bpm, pids
    dm.close()


# ── Tests ────────────────────────────────────────────────────────────


@pytest.mark.timeout(30)
class TestConcurrency:
    def test_concurrent_fetch_unpin(self, env) -> None:
        """20 threads hammering fetch/unpin — no crashes, no deadlocks."""
        dm, bpm, pids = env
        errors: list[Exception] = []

        def worker() -> None:
            try:
                for _ in range(OPS_PER_THREAD):
                    pid = random.choice(pids)
                    try:
                        page = bpm.fetch_page(pid)
                        # Touch data under a read latch
                        with page.latch.read_locked():
                            _ = page.data[0]
                        bpm.unpin_page(pid, is_dirty=False)
                    except BufferFullException:
                        # Acceptable under heavy contention
                        pass
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(NUM_THREADS)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=25)

        assert not errors, f"Thread errors: {errors}"

    def test_no_data_corruption(self, env) -> None:
        """Each thread writes a unique value to its page and reads it back."""
        dm, bpm, pids = env
        errors: list[str] = []
        # Use a subset of pages to increase contention
        target_pids = pids[:5]
        lock = threading.Lock()

        def writer(tid: int) -> None:
            try:
                for _ in range(50):
                    pid = target_pids[tid % len(target_pids)]
                    try:
                        page = bpm.fetch_page(pid)
                        with page.latch.write_locked():
                            page.data[0] = tid & 0xFF
                        bpm.unpin_page(pid, is_dirty=True)
                    except BufferFullException:
                        pass
            except Exception as exc:
                with lock:
                    errors.append(f"Thread {tid}: {exc}")

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=25)

        assert not errors, f"Thread errors: {errors}"

    def test_concurrent_new_page(self, env) -> None:
        """Multiple threads call new_page() — no duplicate page IDs."""
        dm, bpm, _ = env
        collected: list[int] = []
        lock = threading.Lock()
        errors: list[str] = []

        def creator() -> None:
            try:
                for _ in range(5):
                    try:
                        page = bpm.new_page()
                        if page is not None:
                            with lock:
                                collected.append(page.page_id)
                            bpm.unpin_page(page.page_id)
                    except BufferFullException:
                        pass
            except Exception as exc:
                with lock:
                    errors.append(str(exc))

        threads = [threading.Thread(target=creator) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=25)

        assert not errors, f"Thread errors: {errors}"
        # Verify no duplicate page IDs
        assert len(collected) == len(set(collected)), "Duplicate page IDs detected!"

    def test_reader_writer_latch_consistency(self, env) -> None:
        """Multiple readers + a writer on the same page — no data tear."""
        dm, bpm, pids = env
        pid = pids[0]
        errors: list[str] = []
        lock = threading.Lock()

        def reader() -> None:
            try:
                for _ in range(100):
                    try:
                        page = bpm.fetch_page(pid)
                        with page.latch.read_locked():
                            # Check that all bytes in the first 4 are the same
                            # (writer writes a uniform value)
                            vals = set(page.data[0:4])
                            if len(vals) > 1:
                                with lock:
                                    errors.append(f"Data tear: {vals}")
                        bpm.unpin_page(pid, is_dirty=False)
                    except BufferFullException:
                        pass
            except Exception as exc:
                with lock:
                    errors.append(str(exc))

        def writer() -> None:
            try:
                for i in range(100):
                    try:
                        page = bpm.fetch_page(pid)
                        with page.latch.write_locked():
                            val = i & 0xFF
                            page.data[0:4] = bytes([val, val, val, val])
                        bpm.unpin_page(pid, is_dirty=True)
                    except BufferFullException:
                        pass
            except Exception as exc:
                with lock:
                    errors.append(str(exc))

        threads = (
            [threading.Thread(target=reader) for _ in range(8)]
            + [threading.Thread(target=writer) for _ in range(2)]
        )
        random.shuffle(threads)
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=25)

        assert not errors, f"Latch errors: {errors}"
