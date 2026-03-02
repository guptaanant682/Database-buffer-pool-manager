"""
zenith_cache.replacer.lru_k
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**LRU-K Replacement Policy** — a production eviction algorithm used by
real databases like PostgreSQL.

Standard LRU evicts the *least recently used* page, but it is easily
polluted by sequential scans: a one-time full-table scan pushes every
"hot" page out of the cache.

LRU-K tracks the **last K timestamps** of access for every frame.
Eviction priority:

1. Frames with **fewer than K** recorded accesses are evicted first,
   ordered by their *earliest* access (FIFO among newcomers).
2. Among frames with ≥ K accesses, the one whose **K-th-from-last**
   access is oldest is chosen (true temporal distance).

This naturally protects frequently accessed pages from being evicted
by a burst of one-off reads.

Thread safety
-------------
All public methods acquire ``_lock``.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Optional


class LRUKReplacer:
    """LRU-K page replacement policy.

    Parameters
    ----------
    num_frames:
        Maximum number of frame slots the replacer will manage.
    k:
        The *K* in LRU-K (number of access timestamps to retain).
        Default is 2 — the most common choice in practice.
    """

    def __init__(self, num_frames: int, k: int = 2) -> None:
        if num_frames <= 0:
            raise ValueError("num_frames must be positive")
        if k <= 0:
            raise ValueError("k must be positive")

        self._num_frames = num_frames
        self._k = k
        self._lock = threading.Lock()

        # Monotonically increasing logical clock — avoids expensive
        # real-time calls and guarantees unique ordering.
        self._current_ts: int = 0

        # Per-frame state
        # history[fid] = deque of last K timestamps (most recent at right)
        self._history: dict[int, deque[int]] = {}
        # evictable[fid] → True means the replacer is *allowed* to evict it
        self._evictable: dict[int, bool] = {}

    # ── Public API ───────────────────────────────────────────────────

    def record_access(self, frame_id: int) -> None:
        """Record an access to *frame_id*.

        Appends a new timestamp to its access history (max length K).
        If the frame has never been seen, it is registered automatically
        as **non-evictable** (pinned).
        """
        with self._lock:
            self._current_ts += 1
            if frame_id not in self._history:
                self._history[frame_id] = deque(maxlen=self._k)
                self._evictable[frame_id] = False
            self._history[frame_id].append(self._current_ts)

    def victim(self) -> Optional[int]:
        """Select the best frame to evict.

        Returns ``None`` if no evictable frame exists.

        Algorithm
        ---------
        1. Partition evictable frames into *under-K* (< K accesses) and
           *full-K* (≥ K accesses).
        2. If any *under-K* frames exist → evict the one with the
           **smallest first-access timestamp** (longest-standing newcomer).
        3. Otherwise → evict the *full-K* frame with the **smallest
           K-th-from-last timestamp** (largest backward K-distance).
        """
        with self._lock:
            best_under_k: tuple[int, int] | None = None  # (timestamp, frame_id)
            best_full_k: tuple[int, int] | None = None

            for fid, hist in self._history.items():
                if not self._evictable.get(fid, False):
                    continue

                if len(hist) < self._k:
                    # Under-K: use earliest timestamp
                    ts = hist[0]
                    if best_under_k is None or ts < best_under_k[0]:
                        best_under_k = (ts, fid)
                else:
                    # Full-K: use the K-th-from-last timestamp
                    ts = hist[0]  # deque[0] is the K-th-from-last
                    if best_full_k is None or ts < best_full_k[0]:
                        best_full_k = (ts, fid)

            # Prefer evicting under-K first (sequential-scan protection)
            if best_under_k is not None:
                return best_under_k[1]
            if best_full_k is not None:
                return best_full_k[1]
            return None

    def set_evictable(self, frame_id: int, evictable: bool) -> None:
        """Mark *frame_id* as evictable or non-evictable (pinned).

        Non-evictable frames are skipped by :meth:`victim`.
        """
        with self._lock:
            if frame_id in self._history:
                self._evictable[frame_id] = evictable

    def remove(self, frame_id: int) -> None:
        """Completely remove *frame_id* from the replacer.

        Called when a page is deleted or a frame is reused for a
        different page.
        """
        with self._lock:
            self._history.pop(frame_id, None)
            self._evictable.pop(frame_id, None)

    @property
    def size(self) -> int:
        """Number of frames currently marked as evictable."""
        with self._lock:
            return sum(1 for v in self._evictable.values() if v)

    # ── Dunder ───────────────────────────────────────────────────────

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"LRUKReplacer(num_frames={self._num_frames}, k={self._k}, "
            f"tracked={len(self._history)}, evictable={self.size})"
        )
