"""
zenith_cache.common.exceptions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Custom exception hierarchy for ZenithCache.

All exceptions inherit from :class:`ZenithError` so callers can catch
a single base class or handle specific failure modes individually.
"""

from __future__ import annotations


class ZenithError(Exception):
    """Base exception for every error raised by ZenithCache."""


class BufferFullException(ZenithError):
    """Raised when the buffer pool has no free frames and no evictable page.

    This typically means every frame is pinned by an active consumer.
    The caller should retry after releasing (unpinning) some pages.
    """

    def __init__(self, pool_size: int) -> None:
        self.pool_size = pool_size
        super().__init__(
            f"Buffer pool is full ({pool_size} frames). "
            "All frames are pinned — cannot evict any page."
        )


class PageNotFoundException(ZenithError):
    """Raised when a requested page_id does not exist on disk.

    Common cause: accessing a page_id that was never allocated, or one
    that has already been deallocated.
    """

    def __init__(self, page_id: int) -> None:
        self.page_id = page_id
        super().__init__(f"Page {page_id} does not exist on disk.")


class DiskIOException(ZenithError):
    """Raised when a low-level I/O operation (mmap read/write) fails.

    Wraps the original OS-level error for easier debugging.
    """

    def __init__(self, message: str, original: Exception | None = None) -> None:
        self.original = original
        super().__init__(message)


class PagePinnedException(ZenithError):
    """Raised when attempting to delete or evict a page whose pin_count > 0.

    A pinned page is actively being used by one or more consumers.
    The caller must unpin the page first.
    """

    def __init__(self, page_id: int, pin_count: int) -> None:
        self.page_id = page_id
        self.pin_count = pin_count
        super().__init__(
            f"Page {page_id} is still pinned (pin_count={pin_count}). "
            "Unpin it before deleting."
        )
