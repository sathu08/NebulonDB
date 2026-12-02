"""
Durability helpers (B2).
========================

Platform-aware fsync. On macOS ``os.fsync`` only pushes data to the drive's
volatile write cache — it does not guarantee the bytes survive power loss.
``F_FULLFSYNC`` (via ``fcntl``) asks the drive itself to flush. Linux keeps
plain ``os.fsync`` (``fdatasync``-equivalent behavior is what the engine
needs: data + metadata for the WAL file).

Usage: ``platform_fsync(file_obj_or_fd)`` — accepts either a file object
(anything with ``fileno()``) or a raw fd int.
"""

import os
import sys

try:
    import fcntl as _fcntl
except ImportError:  # Windows / minimal builds
    _fcntl = None

# fcntl.F_FULLFSYNC exists on darwin; fall back to its numeric value (51).
_F_FULLFSYNC = getattr(_fcntl, "F_FULLFSYNC", 51) if _fcntl is not None else None


def platform_fsync(target) -> None:
    """Flush *target* (file object or fd) durably, raising on failure.

    Failures propagate (never swallowed): a failed fsync means the data may
    not be on stable storage, and callers (WAL group-commit, manifest and
    metadata persistence) must treat the store as failed, not as durable.
    """
    fd = target.fileno() if hasattr(target, "fileno") else target
    if sys.platform == "darwin" and _fcntl is not None and _F_FULLFSYNC is not None:
        try:
            _fcntl.fcntl(fd, _F_FULLFSYNC)
            return
        except OSError:
            # Device does not support F_FULLFSYNC (e.g. some virtual FS):
            # fall through to os.fsync rather than failing the write path.
            pass
    os.fsync(fd)
