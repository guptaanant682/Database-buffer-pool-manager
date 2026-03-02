#!/usr/bin/env python3
"""
benchmarks/hit_rate_sim.py
~~~~~~~~~~~~~~~~~~~~~~~~~~

Compare cache hit rates: **standard LRU** (K=1) vs **LRU-K** (K=2).

The workload uses a **Zipf distribution** (α = 1.2) to generate
skewed page requests:  a small number of "hot" pages are accessed
very frequently, while many "cold" pages are accessed only once or
twice — exactly the pattern seen in real OLTP workloads.

A synthetic "sequential scan burst" is injected mid-workload to
demonstrate how LRU-K resists scan pollution while standard LRU
flushes its hot set.

Usage
-----
    python benchmarks/hit_rate_sim.py
"""

from __future__ import annotations

import random
import sys
import time
from collections import deque
from typing import Optional


# ─────────────────────────────────────────────────────────────────────
# Simplified replacer simulators (no disk I/O needed)
# ─────────────────────────────────────────────────────────────────────


class SimpleLRU:
    """Basic LRU cache replacement (equivalent to LRU-K with K=1)."""

    def __init__(self, capacity: int) -> None:
        self._cap = capacity
        self._cache: dict[int, None] = {}
        self._order: deque[int] = deque()

    def access(self, page_id: int) -> bool:
        """Return True on cache hit, False on miss."""
        if page_id in self._cache:
            self._order.remove(page_id)
            self._order.append(page_id)
            return True

        # Miss
        if len(self._cache) >= self._cap:
            victim = self._order.popleft()
            del self._cache[victim]

        self._cache[page_id] = None
        self._order.append(page_id)
        return False


class SimpleLRUK:
    """LRU-K simulator (K configurable)."""

    def __init__(self, capacity: int, k: int = 2) -> None:
        self._cap = capacity
        self._k = k
        self._cache: dict[int, None] = {}
        self._history: dict[int, deque[int]] = {}
        self._ts: int = 0

    def access(self, page_id: int) -> bool:
        self._ts += 1
        if page_id not in self._history:
            self._history[page_id] = deque(maxlen=self._k)
        self._history[page_id].append(self._ts)

        if page_id in self._cache:
            return True

        # Miss — may need to evict
        if len(self._cache) >= self._cap:
            victim = self._pick_victim()
            if victim is not None:
                del self._cache[victim]
                # Keep history for potential future access
            else:
                return False  # all pinned — should not happen in sim

        self._cache[page_id] = None
        return False

    def _pick_victim(self) -> Optional[int]:
        best_under: tuple[int, int] | None = None
        best_full: tuple[int, int] | None = None

        for pid in self._cache:
            hist = self._history.get(pid)
            if hist is None:
                continue
            if len(hist) < self._k:
                ts = hist[0]
                if best_under is None or ts < best_under[0]:
                    best_under = (ts, pid)
            else:
                ts = hist[0]
                if best_full is None or ts < best_full[0]:
                    best_full = (ts, pid)

        if best_under is not None:
            return best_under[1]
        if best_full is not None:
            return best_full[1]
        return None


# ─────────────────────────────────────────────────────────────────────
# Workload generator
# ─────────────────────────────────────────────────────────────────────


def zipf_workload(
    num_requests: int,
    num_pages: int,
    alpha: float = 1.2,
    scan_start: int | None = None,
    scan_length: int = 0,
    scan_position: float = 0.5,
) -> list[int]:
    """Generate a Zipf-distributed workload with an optional sequential scan burst.

    Parameters
    ----------
    num_requests:
        Total number of page requests.
    num_pages:
        Range of page IDs [0, num_pages).
    alpha:
        Zipf skew (higher = more skewed).
    scan_start:
        First page of the sequential scan range.
    scan_length:
        How many pages in the scan.
    scan_position:
        Where in the workload (0.0–1.0) to inject the scan.
    """
    # Pre-compute Zipf weights
    weights = [1.0 / (i ** alpha) for i in range(1, num_pages + 1)]
    total = sum(weights)
    probs = [w / total for w in weights]

    workload: list[int] = []
    scan_inserted = False
    scan_at = int(num_requests * scan_position)

    for i in range(num_requests):
        if not scan_inserted and i >= scan_at and scan_start is not None and scan_length > 0:
            # Inject sequential scan
            workload.extend(range(scan_start, scan_start + scan_length))
            scan_inserted = True
        else:
            # Zipf draw
            workload.append(random.choices(range(num_pages), weights=probs, k=1)[0])

    return workload


# ─────────────────────────────────────────────────────────────────────
# Main benchmark
# ─────────────────────────────────────────────────────────────────────


def run_benchmark() -> None:
    random.seed(42)

    NUM_PAGES = 500
    POOL_SIZE = 50
    NUM_REQUESTS = 10_000
    SCAN_START = 400         # pages 400-499 are "cold" scan pages
    SCAN_LENGTH = 100

    workload = zipf_workload(
        num_requests=NUM_REQUESTS,
        num_pages=NUM_PAGES,
        alpha=1.2,
        scan_start=SCAN_START,
        scan_length=SCAN_LENGTH,
        scan_position=0.5,
    )

    configs = [
        ("LRU (K=1)", SimpleLRU(POOL_SIZE)),
        ("LRU-K (K=2)", SimpleLRUK(POOL_SIZE, k=2)),
        ("LRU-K (K=3)", SimpleLRUK(POOL_SIZE, k=3)),
    ]

    print("=" * 65)
    print("  ZenithCache — LRU vs LRU-K Hit-Rate Benchmark")
    print("=" * 65)
    print(f"  Pages: {NUM_PAGES}  |  Pool: {POOL_SIZE}  |  "
          f"Requests: {len(workload)}  |  Scan: {SCAN_LENGTH} pages")
    print("-" * 65)
    print(f"  {'Policy':<20} {'Hits':>8} {'Misses':>8} {'Hit Rate':>10} {'Time':>10}")
    print("-" * 65)

    for name, cache in configs:
        hits = 0
        t0 = time.perf_counter()
        for pid in workload:
            if cache.access(pid):
                hits += 1
        elapsed = time.perf_counter() - t0
        misses = len(workload) - hits
        rate = hits / len(workload) * 100
        print(f"  {name:<20} {hits:>8,} {misses:>8,} {rate:>9.2f}% {elapsed:>9.3f}s")

    print("=" * 65)
    print()
    print("  Key Takeaway: LRU-K resists sequential scan pollution.")
    print("  After the burst of 100 cold pages (mid-workload), standard")
    print("  LRU evicts hot pages, while LRU-K protects them because")
    print("  cold pages have fewer than K accesses.")
    print()


if __name__ == "__main__":
    run_benchmark()
