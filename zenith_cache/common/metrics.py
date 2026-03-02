"""
zenith_cache.common.metrics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Thread-safe metrics dashboard for monitoring cache performance at runtime.

Tracks:
  • Cache hits / misses  (→ hit rate)
  • Disk reads / writes  (→ I/O pressure)
  • Eviction count       (→ memory pressure)
  • I/O latency samples  (→ average latency)

All counters are guarded by a single lightweight lock so they can be
safely updated from any thread—including the async prefetcher.

Usage
-----
>>> from zenith_cache.common.metrics import MetricsDashboard
>>> m = MetricsDashboard()
>>> m.record_hit()
>>> m.record_miss()
>>> m.hit_rate()
0.5
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


@dataclass
class MetricsDashboard:
    """Real-time performance counters for the buffer pool manager."""

    # ── Counters ──────────────────────────────────────────────────────
    _hits: int = field(default=0, init=False, repr=False)
    _misses: int = field(default=0, init=False, repr=False)
    _evictions: int = field(default=0, init=False, repr=False)
    _disk_reads: int = field(default=0, init=False, repr=False)
    _disk_writes: int = field(default=0, init=False, repr=False)

    # Latency tracking — stores *total* seconds and sample count for O(1) avg
    _io_latency_total: float = field(default=0.0, init=False, repr=False)
    _io_latency_count: int = field(default=0, init=False, repr=False)

    # ── Lock ──────────────────────────────────────────────────────────
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    # ── Recording methods ─────────────────────────────────────────────

    def record_hit(self) -> None:
        """Record a successful page fetch from the buffer pool (cache hit)."""
        with self._lock:
            self._hits += 1

    def record_miss(self) -> None:
        """Record a page fetch that required disk I/O (cache miss)."""
        with self._lock:
            self._misses += 1

    def record_eviction(self) -> None:
        """Record a page eviction event."""
        with self._lock:
            self._evictions += 1

    def record_disk_read(self, latency_s: float | None = None) -> None:
        """Record a disk read.  Optionally include its latency in seconds."""
        with self._lock:
            self._disk_reads += 1
            if latency_s is not None:
                self._io_latency_total += latency_s
                self._io_latency_count += 1

    def record_disk_write(self, latency_s: float | None = None) -> None:
        """Record a disk write.  Optionally include its latency in seconds."""
        with self._lock:
            self._disk_writes += 1
            if latency_s is not None:
                self._io_latency_total += latency_s
                self._io_latency_count += 1

    # ── Query methods ─────────────────────────────────────────────────

    def hit_rate(self) -> float:
        """Return cache hit rate as a float in [0.0, 1.0].

        Returns 0.0 if no requests have been recorded yet.
        """
        with self._lock:
            total = self._hits + self._misses
            return self._hits / total if total > 0 else 0.0

    def avg_io_latency_ms(self) -> float:
        """Return average I/O latency in **milliseconds**.

        Returns 0.0 if no latency samples have been recorded.
        """
        with self._lock:
            if self._io_latency_count == 0:
                return 0.0
            return (self._io_latency_total / self._io_latency_count) * 1000.0

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    @property
    def evictions(self) -> int:
        with self._lock:
            return self._evictions

    @property
    def disk_reads(self) -> int:
        with self._lock:
            return self._disk_reads

    @property
    def disk_writes(self) -> int:
        with self._lock:
            return self._disk_writes

    # ── Utilities ─────────────────────────────────────────────────────

    def reset(self) -> None:
        """Reset every counter to zero.  Useful in benchmarking."""
        with self._lock:
            self._hits = 0
            self._misses = 0
            self._evictions = 0
            self._disk_reads = 0
            self._disk_writes = 0
            self._io_latency_total = 0.0
            self._io_latency_count = 0

    def summary(self) -> str:
        """Human-readable one-line summary of current metrics."""
        with self._lock:
            total = self._hits + self._misses
            hr = (self._hits / total * 100) if total > 0 else 0.0
            avg_lat = (
                (self._io_latency_total / self._io_latency_count * 1000)
                if self._io_latency_count > 0
                else 0.0
            )
        return (
            f"[ZenithCache Metrics] "
            f"Hit Rate: {hr:.1f}% | "
            f"Hits: {self._hits} | Misses: {self._misses} | "
            f"Evictions: {self._evictions} | "
            f"Disk R/W: {self._disk_reads}/{self._disk_writes} | "
            f"Avg I/O: {avg_lat:.2f} ms"
        )

    def __repr__(self) -> str:  # pragma: no cover
        return self.summary()
