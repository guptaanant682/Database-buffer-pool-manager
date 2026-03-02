"""
zenith_cache.storage.prefetcher
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**AsyncPrefetcher** — a background daemon thread that predicts upcoming
sequential page accesses and pre-loads them into the buffer pool.

Detection heuristic
-------------------
If the last two fetched page IDs form a stride (e.g. 5 → 6 → predict 7),
the prefetcher submits a non-blocking fetch for the next page.

The prefetcher is purely advisory: if the prediction is wrong, the
page is simply unpinned and eligible for eviction.

Usage
-----
>>> prefetcher = AsyncPrefetcher(bpm)
>>> prefetcher.start()
>>> # … application fetches pages …
>>> prefetcher.hint(page_id=5)
>>> prefetcher.hint(page_id=6)   # triggers prefetch of page 7
>>> prefetcher.stop()
"""

from __future__ import annotations

import logging
import queue
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from zenith_cache.buffer.buffer_pool import BufferPoolManager

logger = logging.getLogger("zenith_cache.prefetcher")

_SENTINEL = -1  # poison pill for shutdown


class AsyncPrefetcher:
    """Background sequential-scan prefetcher.

    Parameters
    ----------
    bpm:
        The :class:`BufferPoolManager` to prefetch into.
    max_pending:
        Maximum number of outstanding prefetch hints in the queue.
    """

    def __init__(self, bpm: "BufferPoolManager", max_pending: int = 64) -> None:
        self._bpm = bpm
        self._queue: queue.Queue[int] = queue.Queue(maxsize=max_pending)
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

        # Access history for stride detection (last two hinted page IDs)
        self._history_lock = threading.Lock()
        self._prev: int | None = None
        self._prev_prev: int | None = None

    # ── Lifecycle ────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the background prefetcher thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name="zenith-prefetcher", daemon=True
        )
        self._thread.start()
        logger.info("Prefetcher started")

    def stop(self) -> None:
        """Signal the prefetcher to stop and wait for it to finish."""
        self._stop_event.set()
        # Wake up the worker if it's blocked on get()
        try:
            self._queue.put_nowait(_SENTINEL)
        except queue.Full:
            pass
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        logger.info("Prefetcher stopped")

    # ── Public hint ──────────────────────────────────────────────────

    def hint(self, page_id: int) -> None:
        """Record a page access and, if a sequential stride is detected,
        enqueue a prefetch for the next predicted page.
        """
        with self._history_lock:
            if (
                self._prev is not None
                and self._prev_prev is not None
            ):
                stride = self._prev - self._prev_prev
                if stride != 0 and page_id - self._prev == stride:
                    predicted = page_id + stride
                    if predicted >= 0:
                        try:
                            self._queue.put_nowait(predicted)
                            logger.debug("Prefetch enqueued: page %d", predicted)
                        except queue.Full:
                            pass  # drop prediction — not critical

            self._prev_prev = self._prev
            self._prev = page_id

    # ── Worker loop ──────────────────────────────────────────────────

    def _run(self) -> None:
        """Background loop: dequeue predicted page IDs and prefetch them."""
        while not self._stop_event.is_set():
            try:
                page_id = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if page_id == _SENTINEL:
                break
            self._prefetch(page_id)

    def _prefetch(self, page_id: int) -> None:
        """Attempt to load a page into the pool, then immediately unpin."""
        try:
            page = self._bpm.fetch_page(page_id)
            # Immediately unpin — we just wanted it resident in cache
            self._bpm.unpin_page(page_id, is_dirty=False)
            logger.debug("Prefetched page %d", page_id)
        except Exception:
            # Non-critical — swallow any error gracefully
            logger.debug("Prefetch failed for page %d (not critical)", page_id)
