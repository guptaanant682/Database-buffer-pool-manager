# ZenithCache

A production-grade, thread-safe **Database Buffer Pool Manager** in Python — the same memory management architecture used by PostgreSQL, MySQL/InnoDB, and SQLite.

It abstracts disk I/O into a virtual memory pool, allowing applications to work with datasets far larger than available RAM through intelligent page eviction and write-back caching.

## Architecture

```
                        Application Layer
                  fetch_page() / unpin_page() / new_page()
                              |
                              v
   +--------------------------------------------------+
   |              BufferPoolManager                    |
   |                                                   |
   |   Page Table          Frame Array (pre-allocated) |
   |   {page_id -> fid}    [Frame0][Frame1]...[FrameN] |
   |                        Each with RWLatch          |
   |                                                   |
   |   LRU-K Replacer (K=2)                            |
   |   Per-frame access history -> victim() selection  |
   +---------------------------+-----------------------+
                               |
                     read_page / write_page
                               |
                               v
   +--------------------------------------------------+
   |                  DiskManager                      |
   |   mmap-backed file with free-page bitmap          |
   |   [Header|Page0|Page1|Page2|...|PageN]            |
   +--------------------------------------------------+
```

## Features

- **mmap-backed Disk I/O** — Memory-mapped file with free-page bitmap, auto-grow, binary serialization via `struct`
- **LRU-K Replacement Policy** — Tracks last K access timestamps per frame; resists sequential scan pollution (unlike standard LRU)
- **Per-Page Reader-Writer Latches** — Multiple concurrent readers OR one exclusive writer per page, with writer-preference to prevent starvation
- **Thread-Safe Buffer Pool** — Global latch + per-page RWLatch with strict lock hierarchy for deadlock prevention
- **Dirty Page Write-Back** — Lazy write policy: modified pages are only flushed to disk on eviction or explicit flush
- **Async Prefetcher** — Background daemon thread that detects sequential scan strides and pre-loads predicted pages
- **Metrics Dashboard** — Real-time thread-safe counters for cache hit rate, disk I/O latency, and eviction tracking
- **Zero-Copy Design** — `bytearray` + `memoryview` throughout; no unnecessary data copying between buffers

## Quick Start

```bash
# Clone and install dependencies
git clone https://github.com/YOUR_USERNAME/zenith-cache.git
cd zenith-cache
pip install -r requirements.txt
```

### Basic Usage

```python
from zenith_cache.storage.disk_manager import DiskManager
from zenith_cache.buffer.buffer_pool import BufferPoolManager
import struct

# Create a database file and buffer pool
dm = DiskManager("my_database.db")
bpm = BufferPoolManager(pool_size=100, disk_manager=dm, k=2)

# Create a page and write structured data
page = bpm.new_page()
struct.pack_into("!I32sd", page.data, 0, 1, b"Alice", 95000.0)
bpm.unpin_page(page.page_id, is_dirty=True)

# Fetch it back (cache hit — no disk I/O)
page = bpm.fetch_page(page.page_id)
with page.latch.read_locked():
    emp_id, name, salary = struct.unpack_from("!I32sd", page.data, 0)
bpm.unpin_page(page.page_id)

# Check performance
print(f"Hit Rate: {bpm.metrics.hit_rate()*100:.1f}%")

# Shutdown safely
bpm.flush_all_pages()
dm.close()
```

### Thread-Safe Concurrent Access

```python
import threading

def worker(bpm, page_id):
    page = bpm.fetch_page(page_id)
    with page.latch.read_locked():       # shared read access
        data = page.data[0:4]
    bpm.unpin_page(page_id)

# 10 threads reading the same page simultaneously
threads = [threading.Thread(target=worker, args=(bpm, 0)) for _ in range(10)]
for t in threads: t.start()
for t in threads: t.join()
```

## Running Tests

```bash
# Full test suite with coverage
pytest tests/ -v --cov=zenith_cache --cov-report=term-missing

# Concurrency stress test (20 threads, 4000+ operations)
pytest tests/test_concurrency.py -v -s
```

### Test Coverage

| Test File | Focus |
|---|---|
| `test_lru_k.py` | Eviction ordering, pinning, under-K vs full-K, edge cases |
| `test_disk_manager.py` | Alloc/dealloc, read/write roundtrip, persistence across reopens |
| `test_buffer_pool.py` | Fetch/unpin/flush/new/delete, eviction, dirty tracking |
| `test_concurrency.py` | 20-thread stress test, RW-latch data integrity, no deadlocks |

## Benchmark

```bash
python benchmarks/hit_rate_sim.py
```

Compares **LRU vs LRU-K** hit rates under a Zipf-distributed workload with a sequential scan burst. LRU-K consistently outperforms standard LRU by protecting hot pages during scan storms.

## Project Structure

```
zenith_cache/
├── common/
│   ├── exceptions.py       # BufferFullException, PageNotFoundException, etc.
│   └── metrics.py          # Thread-safe hit rate, latency, eviction counters
├── storage/
│   ├── disk_manager.py     # mmap-backed page I/O with free-page bitmap
│   └── prefetcher.py       # Async sequential scan predictor (daemon thread)
├── buffer/
│   ├── page.py             # RWLatch (reader-writer lock) + Page dataclass
│   └── buffer_pool.py      # BufferPoolManager — the core API
└── replacer/
    └── lru_k.py            # LRU-K replacement policy

tests/                      # 48+ tests including 20-thread stress tests
benchmarks/                 # LRU vs LRU-K hit rate comparison
```

## Technical Details

### Lock Hierarchy (Deadlock Prevention)

```
BufferPoolManager._latch  →  DiskManager._lock  →  Page.latch
                          →  Replacer._lock
```

The global BPM latch is always acquired **first**. Page latches are acquired **after**. This total ordering guarantees zero deadlock cycles.

### LRU-K Eviction Algorithm

Unlike standard LRU which tracks only the last access, LRU-K (K=2) maintains a history of the last 2 accesses per page:

1. **Under-K pages** (< 2 accesses) are evicted first — these are likely one-off scan pages
2. **Full-K pages** (≥ 2 accesses) are evicted by oldest K-th-back timestamp — true temporal distance

This prevents sequential scan pollution: a full table scan won't flush your hot working set.

### On-Disk Layout

```
Byte 0-7:    Magic ("ZENITHDB")
Byte 8-11:   Page size (uint32)
Byte 12-15:  Number of pages (uint32)
Byte 16+:    Free-page bitmap (1 bit per page)
Page 1+:     Data pages (4096 bytes each)
```

## Tech Stack

| Component | Technology |
|---|---|
| File I/O | `mmap` (memory-mapped files) |
| Binary Serialization | `struct` module |
| Data Buffers | `bytearray` + `memoryview` (zero-copy) |
| Concurrency | `threading.Lock`, `threading.Condition` |
| Testing | `pytest`, `pytest-cov`, `pytest-timeout` |

## License

MIT
