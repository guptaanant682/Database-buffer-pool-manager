"""
zenith_cache.buffer.buffer_pool
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**BufferPoolManager** — the heart of ZenithCache.

It maintains a fixed-size array of in-memory :class:`Page` frames and
transparently shuttles pages between disk and RAM.

Thread-safety model
-------------------
- A **global latch** (``_latch``) protects the page table, free list,
  and frame metadata (pin_count, is_dirty, page_id).
- Each :class:`Page` has its own **RWLatch** for data-level concurrency.
- Lock order: global latch → page RWLatch.  Never reverse.

Typical call flow
~~~~~~~~~~~~~~~~~
::

    page = bpm.fetch_page(42)         # pin_count++ (global latch held)
    with page.latch.read_locked():    # data-level read lock
        val = page.data[0:4]
    bpm.unpin_page(42, is_dirty=False) # pin_count-- (global latch held)
"""

from __future__ import annotations

import logging
import time
import threading
from collections import deque
from typing import Optional

from zenith_cache.buffer.page import Page
from zenith_cache.common.exceptions import (
    BufferFullException,
    PageNotFoundException,
    PagePinnedException,
    DiskIOException,
)
from zenith_cache.common.metrics import MetricsDashboard
from zenith_cache.replacer.lru_k import LRUKReplacer
from zenith_cache.storage.disk_manager import DiskManager

logger = logging.getLogger("zenith_cache.buffer_pool")


class BufferPoolManager:
    """Fixed-size buffer pool with LRU-K eviction and dirty-page write-back.

    Parameters
    ----------
    pool_size:
        Number of frames (pages that can reside in RAM simultaneously).
    disk_manager:
        The :class:`DiskManager` instance for reading/writing pages.
    k:
        The *K* parameter for the LRU-K replacer (default 2).
    metrics:
        Optional :class:`MetricsDashboard`.  If ``None``, a fresh one is
        created internally.
    """

    def __init__(
        self,
        pool_size: int,
        disk_manager: DiskManager,
        k: int = 2,
        metrics: MetricsDashboard | None = None,
    ) -> None:
        if pool_size <= 0:
            raise ValueError("pool_size must be positive")

        self._pool_size = pool_size
        self._disk_manager = disk_manager
        self._replacer = LRUKReplacer(pool_size, k=k)
        self._metrics = metrics or MetricsDashboard()

        # ── Global latch ─────────────────────────────────────────────
        self._latch = threading.Lock()

        # ── Frames ───────────────────────────────────────────────────
        self._pages: list[Page] = [Page() for _ in range(pool_size)]

        # page_id → frame_id
        self._page_table: dict[int, int] = {}

        # Frame IDs that currently hold no page
        self._free_list: deque[int] = deque(range(pool_size))

    # ── Public API ───────────────────────────────────────────────────

    def fetch_page(self, page_id: int) -> Page:
        """Fetch a page into the buffer pool and pin it.

        If the page is already cached, its ``pin_count`` is incremented
        and the page is returned immediately (cache hit).

        If the page is not cached, the manager finds a free frame (or
        evicts a victim via LRU-K), reads the page from disk, and pins
        it.

        Returns
        -------
        Page
            The in-memory page.  The caller **must** eventually call
            :meth:`unpin_page` when it is done.

        Raises
        ------
        PageNotFoundException
            If the page does not exist on disk.
        BufferFullException
            If every frame is pinned and no victim can be found.
        """
        with self._latch:
            # ── Cache hit? ───────────────────────────────────────────
            if page_id in self._page_table:
                frame_id = self._page_table[page_id]
                page = self._pages[frame_id]
                page.pin_count += 1
                self._replacer.set_evictable(frame_id, False)
                self._replacer.record_access(frame_id)
                self._metrics.record_hit()
                logger.debug("HIT  page=%d frame=%d pin=%d", page_id, frame_id, page.pin_count)
                return page

            # ── Cache miss — need a frame ────────────────────────────
            self._metrics.record_miss()
            frame_id = self._get_free_frame()

            # Read from disk (while still holding global latch to ensure
            # no other thread loads the same page concurrently).
            t0 = time.monotonic()
            disk_data = self._disk_manager.read_page(page_id)
            elapsed = time.monotonic() - t0
            self._metrics.record_disk_read(elapsed)

            page = self._pages[frame_id]
            page.page_id = page_id
            page.data[:] = disk_data
            page.pin_count = 1
            page.is_dirty = False

            self._page_table[page_id] = frame_id
            self._replacer.record_access(frame_id)
            self._replacer.set_evictable(frame_id, False)
            logger.debug("MISS page=%d frame=%d (loaded from disk)", page_id, frame_id)
            return page

    def unpin_page(self, page_id: int, is_dirty: bool = False) -> bool:
        """Unpin a page after the caller is finished with it.

        Parameters
        ----------
        page_id:
            The page to unpin.
        is_dirty:
            If ``True``, the page is marked dirty (must be flushed
            before eviction).  A sticky flag: once dirty, stays dirty
            until an explicit flush.

        Returns
        -------
        bool
            ``True`` if the page was found and unpinned, ``False``
            otherwise.
        """
        with self._latch:
            if page_id not in self._page_table:
                return False

            frame_id = self._page_table[page_id]
            page = self._pages[frame_id]

            if page.pin_count <= 0:
                logger.warning("unpin_page(%d): pin_count already 0", page_id)
                return False

            page.pin_count -= 1
            if is_dirty:
                page.is_dirty = True

            if page.pin_count == 0:
                self._replacer.set_evictable(frame_id, True)

            logger.debug(
                "UNPIN page=%d frame=%d pin=%d dirty=%s",
                page_id, frame_id, page.pin_count, page.is_dirty,
            )
            return True

    def flush_page(self, page_id: int) -> bool:
        """Force-write a specific page to disk (regardless of dirty flag).

        Critical for Write-Ahead Logging (WAL) protocols.

        Returns ``True`` on success, ``False`` if the page is not in the
        buffer pool.
        """
        with self._latch:
            if page_id not in self._page_table:
                return False

            frame_id = self._page_table[page_id]
            page = self._pages[frame_id]
            self._write_page_to_disk(page)
            page.is_dirty = False
            logger.debug("FLUSH page=%d frame=%d", page_id, frame_id)
            return True

    def flush_all_pages(self) -> None:
        """Flush every dirty page to disk.

        Called during orderly shutdown to guarantee durability.
        """
        with self._latch:
            for page in self._pages:
                if page.is_valid and page.is_dirty:
                    self._write_page_to_disk(page)
                    page.is_dirty = False
            logger.info("flush_all_pages: all dirty pages written to disk")

    def new_page(self) -> Optional[Page]:
        """Allocate a brand-new page on disk and load it into the pool.

        Returns
        -------
        Page or None
            The freshly created page (pinned), or ``None`` if allocation
            failed.
        """
        with self._latch:
            frame_id = self._get_free_frame()

            # Allocate on disk
            try:
                page_id = self._disk_manager.allocate_page()
            except DiskIOException:
                # Put the frame back
                self._free_list.append(frame_id)
                return None

            page = self._pages[frame_id]
            page.page_id = page_id
            page.data[:] = b"\x00" * len(page.data)
            page.pin_count = 1
            page.is_dirty = False

            self._page_table[page_id] = frame_id
            self._replacer.record_access(frame_id)
            self._replacer.set_evictable(frame_id, False)
            logger.debug("NEW  page=%d frame=%d", page_id, frame_id)
            return page

    def delete_page(self, page_id: int) -> bool:
        """Remove a page from the buffer pool and deallocate it on disk.

        The page **must not** be pinned by any consumer.

        Returns ``True`` on success, ``False`` if not found.

        Raises
        ------
        PagePinnedException
            If the page's ``pin_count > 0``.
        """
        with self._latch:
            if page_id not in self._page_table:
                return False

            frame_id = self._page_table[page_id]
            page = self._pages[frame_id]

            if page.pin_count > 0:
                raise PagePinnedException(page_id, page.pin_count)

            # Remove from page table, replacer, free the frame
            del self._page_table[page_id]
            self._replacer.remove(frame_id)
            page.reset()
            self._free_list.append(frame_id)

            # Deallocate on disk
            self._disk_manager.deallocate_page(page_id)
            logger.debug("DELETE page=%d frame=%d", page_id, frame_id)
            return True

    # ── Properties ───────────────────────────────────────────────────

    @property
    def pool_size(self) -> int:
        return self._pool_size

    @property
    def metrics(self) -> MetricsDashboard:
        return self._metrics

    @property
    def replacer(self) -> LRUKReplacer:
        return self._replacer

    # ── Private helpers ──────────────────────────────────────────────

    def _get_free_frame(self) -> int:
        """Return a free frame_id, evicting a victim if necessary.

        Must be called while holding ``_latch``.

        Raises
        ------
        BufferFullException
            When all frames are pinned.
        """
        # Try the free list first
        if self._free_list:
            return self._free_list.popleft()

        # Ask the replacer for a victim
        victim_frame = self._replacer.victim()
        if victim_frame is None:
            raise BufferFullException(self._pool_size)

        # Evict the victim
        victim_page = self._pages[victim_frame]
        logger.debug(
            "EVICT page=%d frame=%d dirty=%s",
            victim_page.page_id, victim_frame, victim_page.is_dirty,
        )

        if victim_page.is_dirty:
            self._write_page_to_disk(victim_page)

        # Bookkeeping
        del self._page_table[victim_page.page_id]
        self._replacer.remove(victim_frame)
        victim_page.reset()
        self._metrics.record_eviction()
        return victim_frame

    def _write_page_to_disk(self, page: Page) -> None:
        """Write *page.data* to its disk location.

        Must be called while holding ``_latch``.
        """
        t0 = time.monotonic()
        self._disk_manager.write_page(page.page_id, bytes(page.data))
        elapsed = time.monotonic() - t0
        self._metrics.record_disk_write(elapsed)
