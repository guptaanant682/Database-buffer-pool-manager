"""
zenith_cache.storage.disk_manager
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Page-based disk I/O backed by :mod:`mmap`.

The ``DiskManager`` divides a single database file (``zenith.db``) into
fixed-size **pages** (default 4 096 bytes).  A **free-page bitmap** stored
in a reserved header region tracks which pages are allocated.

Layout on disk
--------------
::

    ┌─────────────────────────────────────────────────┐
    │  Header Page (page 0)                           │
    │  ┌────────────────────────────────────────────┐  │
    │  │ magic (8 B) │ page_size (4 B) │ num_pages  │  │
    │  │ (4 B) │ bitmap_offset (4 B) │ bitmap …     │  │
    │  └────────────────────────────────────────────┘  │
    ├─────────────────────────────────────────────────┤
    │  Data Page 1  (4 096 bytes)                     │
    ├─────────────────────────────────────────────────┤
    │  Data Page 2  (4 096 bytes)                     │
    ├─────────────────────────────────────────────────┤
    │  …                                              │
    └─────────────────────────────────────────────────┘

The header page is **not** exposed to callers.  ``page_id = 0`` maps to
the first *data* page (offset = PAGE_SIZE * 1).

Thread safety
-------------
All public methods acquire ``_lock`` before touching the mmap or bitmap.
"""

from __future__ import annotations

import mmap
import os
import struct
import threading
from pathlib import Path
from typing import Union

from zenith_cache.common.exceptions import (
    DiskIOException,
    PageNotFoundException,
)

# ── Constants ────────────────────────────────────────────────────────────
PAGE_SIZE: int = 4096  # bytes per page
_MAGIC: bytes = b"ZENITHDB"  # 8-byte file signature
_HEADER_FMT: str = "!8sII"  # magic(8) + page_size(4) + num_pages(4)
_HEADER_SIZE: int = struct.calcsize(_HEADER_FMT)  # 16 bytes
_BITMAP_OFFSET: int = _HEADER_SIZE  # bitmap starts right after the fixed header
_DEFAULT_INITIAL_PAGES: int = 256  # pre-allocate room for 256 data pages


class DiskManager:
    """Low-level page-oriented I/O manager backed by ``mmap``.

    Parameters
    ----------
    db_path:
        Filesystem path to the database file.  Created if it does not exist.
    page_size:
        Size of each data page in bytes (default 4 096).
    initial_pages:
        Number of data pages pre-allocated on first creation.
    """

    # ── Construction / Destruction ───────────────────────────────────

    def __init__(
        self,
        db_path: Union[str, Path] = "zenith.db",
        page_size: int = PAGE_SIZE,
        initial_pages: int = _DEFAULT_INITIAL_PAGES,
    ) -> None:
        if page_size <= 0 or page_size % 512 != 0:
            raise ValueError(
                f"page_size must be a positive multiple of 512, got {page_size}"
            )

        self._db_path = Path(db_path)
        self._page_size = page_size
        self._lock = threading.Lock()

        # Bitmap lives inside the header page.  Maximum pages we can track
        # with the remaining space in one header page:
        self._max_bitmap_bytes = self._page_size - _BITMAP_OFFSET
        self._max_pages = self._max_bitmap_bytes * 8

        is_new = not self._db_path.exists() or self._db_path.stat().st_size == 0

        if is_new:
            self._create_db(initial_pages)
        else:
            self._open_db()

    # ── Public API ───────────────────────────────────────────────────

    def read_page(self, page_id: int) -> bytearray:
        """Read a full page from disk.

        Returns a **copy** as a ``bytearray`` to avoid dangling mmap
        references after the manager is closed.

        Raises
        ------
        PageNotFoundException
            If `page_id` has not been allocated.
        DiskIOException
            On any underlying I/O failure.
        """
        with self._lock:
            self._assert_allocated(page_id)
            offset = self._data_offset(page_id)
            try:
                return bytearray(self._mm[offset : offset + self._page_size])
            except Exception as exc:
                raise DiskIOException(
                    f"Failed to read page {page_id}", original=exc
                ) from exc

    def write_page(self, page_id: int, data: Union[bytes, bytearray, memoryview]) -> None:
        """Write exactly ``page_size`` bytes to the given page.

        Raises
        ------
        PageNotFoundException
            If `page_id` has not been allocated.
        ValueError
            If ``len(data) != page_size``.
        DiskIOException
            On any underlying I/O error.
        """
        if len(data) != self._page_size:
            raise ValueError(
                f"Data length must be exactly {self._page_size}, got {len(data)}"
            )
        with self._lock:
            self._assert_allocated(page_id)
            offset = self._data_offset(page_id)
            try:
                self._mm[offset : offset + self._page_size] = bytes(data)
                self._mm.flush()
            except Exception as exc:
                raise DiskIOException(
                    f"Failed to write page {page_id}", original=exc
                ) from exc

    def allocate_page(self) -> int:
        """Allocate a new data page on disk.

        Returns the ``page_id`` of the freshly allocated page (zero-initialised).

        Raises
        ------
        DiskIOException
            If the file cannot grow or the bitmap is full.
        """
        with self._lock:
            page_id = self._find_free_bit()
            if page_id is None:
                # Try to grow the file
                page_id = self._grow()
                if page_id is None:
                    raise DiskIOException("Bitmap is full — cannot allocate more pages.")

            self._set_bit(page_id, True)
            self._flush_header()

            # Zero-fill the new page
            offset = self._data_offset(page_id)
            self._mm[offset : offset + self._page_size] = b"\x00" * self._page_size
            self._mm.flush()
            return page_id

    def deallocate_page(self, page_id: int) -> None:
        """Mark a page as free.  Its on-disk data is zeroed.

        Raises
        ------
        PageNotFoundException
            If `page_id` is not currently allocated.
        """
        with self._lock:
            self._assert_allocated(page_id)
            self._set_bit(page_id, False)
            self._flush_header()

            # Zero the data region so stale reads are deterministic
            offset = self._data_offset(page_id)
            self._mm[offset : offset + self._page_size] = b"\x00" * self._page_size
            self._mm.flush()

    def is_allocated(self, page_id: int) -> bool:
        """Check whether *page_id* is currently marked as allocated."""
        with self._lock:
            if page_id < 0 or page_id >= self._num_pages:
                return False
            return self._get_bit(page_id)

    @property
    def page_size(self) -> int:
        """Return the configured page size in bytes."""
        return self._page_size

    @property
    def num_pages(self) -> int:
        """Return the current total capacity (allocated + free data pages)."""
        with self._lock:
            return self._num_pages

    def close(self) -> None:
        """Flush all pending writes and release the memory map."""
        with self._lock:
            if self._mm is not None:
                try:
                    self._mm.flush()
                    self._mm.close()
                except Exception:
                    pass  # best-effort on shutdown
                self._mm = None  # type: ignore[assignment]
            if self._fd is not None:
                try:
                    os.close(self._fd)
                except Exception:
                    pass
                self._fd = None  # type: ignore[assignment]

    # ── Private helpers ──────────────────────────────────────────────

    def _assert_allocated(self, page_id: int) -> None:
        """Raise :class:`PageNotFoundException` if *page_id* is invalid or unallocated.

        Must be called while ``_lock`` is held.
        """
        if page_id < 0 or page_id >= self._num_pages or not self._get_bit(page_id):
            raise PageNotFoundException(page_id)

    def _create_db(self, initial_pages: int) -> None:
        """Create a brand-new database file with *initial_pages* data pages."""
        num_pages = min(initial_pages, self._max_pages)
        total_size = self._page_size * (1 + num_pages)  # header + data pages

        # Write an empty file of the desired size
        with open(self._db_path, "wb") as f:
            f.write(b"\x00" * total_size)

        self._fd = os.open(str(self._db_path), os.O_RDWR)
        self._mm = mmap.mmap(self._fd, total_size)
        self._num_pages = num_pages

        # Write fixed header
        struct.pack_into(_HEADER_FMT, self._mm, 0, _MAGIC, self._page_size, num_pages)

        # Initialise bitmap to all-free (zeros) — already zeroed
        self._mm.flush()

    def _open_db(self) -> None:
        """Open an existing database file and validate its header."""
        self._fd = os.open(str(self._db_path), os.O_RDWR)
        file_size = os.fstat(self._fd).st_size
        self._mm = mmap.mmap(self._fd, file_size)

        magic, page_size, num_pages = struct.unpack_from(_HEADER_FMT, self._mm, 0)
        if magic != _MAGIC:
            self.close()
            raise DiskIOException(
                f"Invalid database file (bad magic: {magic!r})"
            )
        if page_size != self._page_size:
            self.close()
            raise DiskIOException(
                f"Page size mismatch: file has {page_size}, expected {self._page_size}"
            )
        self._num_pages = num_pages

    def _data_offset(self, page_id: int) -> int:
        """Byte offset of data page *page_id* in the mmap."""
        return self._page_size * (1 + page_id)

    # ── Bitmap helpers ───────────────────────────────────────────────

    def _get_bit(self, page_id: int) -> bool:
        byte_idx = _BITMAP_OFFSET + page_id // 8
        bit_idx = page_id % 8
        return bool(self._mm[byte_idx] & (1 << bit_idx))

    def _set_bit(self, page_id: int, value: bool) -> None:
        byte_idx = _BITMAP_OFFSET + page_id // 8
        bit_idx = page_id % 8
        if value:
            self._mm[byte_idx] = self._mm[byte_idx] | (1 << bit_idx)
        else:
            self._mm[byte_idx] = self._mm[byte_idx] & ~(1 << bit_idx)

    def _find_free_bit(self) -> int | None:
        """Return the index of the first free page, or None."""
        for pid in range(self._num_pages):
            if not self._get_bit(pid):
                return pid
        return None

    def _flush_header(self) -> None:
        """Persist the fixed header (including num_pages) to disk."""
        struct.pack_into(
            _HEADER_FMT, self._mm, 0, _MAGIC, self._page_size, self._num_pages
        )
        self._mm.flush()

    def _grow(self) -> int | None:
        """Double the data-page capacity (up to ``_max_pages``).

        Returns the first newly available page_id, or None if we're at max.
        """
        old = self._num_pages
        if old >= self._max_pages:
            return None

        new_num = min(old * 2, self._max_pages)
        new_total_size = self._page_size * (1 + new_num)

        # Resize the underlying file and remap
        self._mm.flush()
        self._mm.close()
        os.ftruncate(self._fd, new_total_size)
        self._mm = mmap.mmap(self._fd, new_total_size)
        self._num_pages = new_num

        # Update the stored page count
        self._flush_header()
        return old  # first page in the newly allocated range

    # ── Context manager ──────────────────────────────────────────────

    def __enter__(self) -> "DiskManager":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass  # destructor — never raise
