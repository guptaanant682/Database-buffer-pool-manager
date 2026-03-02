"""
zenith_cache.buffer.page
~~~~~~~~~~~~~~~~~~~~~~~~

Data structures for an in-memory page frame: :class:`RWLatch` (reader-writer
lock) and :class:`Page`.

RWLatch
-------
A reader-writer lock built on :class:`threading.Condition`.  It allows
unlimited concurrent readers **or** a single exclusive writer.

    • ``acquire_read()`` / ``release_read()`` — shared access
    • ``acquire_write()`` / ``release_write()`` — exclusive access
    • ``read_locked()`` / ``write_locked()`` — context-manager shortcuts

Page
----
The minimal metadata unit that lives inside a buffer-pool frame.

    • ``data`` — mutable ``bytearray`` of ``PAGE_SIZE`` bytes
    • ``page_id`` — disk identifier (``-1`` ⇒ empty/invalid)
    • ``pin_count`` — managed exclusively by the :class:`BufferPoolManager`
    • ``is_dirty`` — ``True`` if in-memory data diverges from disk
    • ``latch`` — per-page :class:`RWLatch`
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Generator

from zenith_cache.storage.disk_manager import PAGE_SIZE

# ─────────────────────────────────────────────────────────────────────
# Reader-Writer Latch
# ─────────────────────────────────────────────────────────────────────


class RWLatch:
    """Lightweight reader-writer lock (non-reentrant).

    Implementation uses a single :class:`threading.Condition` and two
    counters (``_readers``, ``_writer``).

    Lock hierarchy
    ~~~~~~~~~~~~~~
    The buffer pool's *global latch* must **always** be acquired
    **before** any per-page RWLatch.  Violating this ordering invites
    deadlocks.
    """

    __slots__ = ("_cond", "_readers", "_writer", "_write_waiters")

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._readers: int = 0
        self._writer: bool = False
        self._write_waiters: int = 0  # prevents reader starvation of writers

    # ── Read (shared) ────────────────────────────────────────────────

    def acquire_read(self) -> None:
        """Acquire a **shared** read lock.

        Blocks while a writer holds or is waiting for the latch
        (writer-preference to avoid starvation).
        """
        with self._cond:
            while self._writer or self._write_waiters > 0:
                self._cond.wait()
            self._readers += 1

    def release_read(self) -> None:
        """Release a previously acquired shared read lock."""
        with self._cond:
            self._readers -= 1
            if self._readers == 0:
                self._cond.notify_all()

    # ── Write (exclusive) ────────────────────────────────────────────

    def acquire_write(self) -> None:
        """Acquire an **exclusive** write lock.

        Blocks while *any* readers or another writer hold the latch.
        """
        with self._cond:
            self._write_waiters += 1
            while self._readers > 0 or self._writer:
                self._cond.wait()
            self._write_waiters -= 1
            self._writer = True

    def release_write(self) -> None:
        """Release a previously acquired exclusive write lock."""
        with self._cond:
            self._writer = False
            self._cond.notify_all()

    # ── Context managers ─────────────────────────────────────────────

    @contextmanager
    def read_locked(self) -> Generator[None, None, None]:
        """Context manager for a shared read lock."""
        self.acquire_read()
        try:
            yield
        finally:
            self.release_read()

    @contextmanager
    def write_locked(self) -> Generator[None, None, None]:
        """Context manager for an exclusive write lock."""
        self.acquire_write()
        try:
            yield
        finally:
            self.release_write()


# ─────────────────────────────────────────────────────────────────────
# Page
# ─────────────────────────────────────────────────────────────────────


@dataclass
class Page:
    """An in-memory page that mirrors one on-disk data page.

    Attributes
    ----------
    page_id:
        Disk page identifier.  ``-1`` means the frame is empty / unused.
    data:
        Mutable buffer of ``page_size`` bytes.
    pin_count:
        Number of active consumers.  A page with ``pin_count > 0`` must
        **never** be evicted.
    is_dirty:
        ``True`` when in-memory data has been modified but not yet flushed.
    latch:
        Per-page reader-writer lock.
    """

    page_id: int = -1
    data: bytearray = field(default_factory=lambda: bytearray(PAGE_SIZE))
    pin_count: int = 0
    is_dirty: bool = False
    latch: RWLatch = field(default_factory=RWLatch, repr=False)

    # ── Helpers ──────────────────────────────────────────────────────

    @property
    def is_valid(self) -> bool:
        """``True`` if this frame currently holds a real page."""
        return self.page_id != -1

    def reset(self) -> None:
        """Reset the page to a blank state (used when evicting)."""
        self.page_id = -1
        self.pin_count = 0
        self.is_dirty = False
        self.data[:] = b"\x00" * len(self.data)
        # Latch is not replaced — threads that have a reference to it
        # will still see the same object.

    def get_data_view(self) -> memoryview:
        """Return a zero-copy :class:`memoryview` of the page data.

        Callers **must** hold at least a read latch before calling.
        """
        return memoryview(self.data)

    def __repr__(self) -> str:
        dirty = "D" if self.is_dirty else " "
        return f"Page(id={self.page_id}, pin={self.pin_count}, {dirty})"
