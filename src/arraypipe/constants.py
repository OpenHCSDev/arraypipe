"""Domain-agnostic storage and execution backend constants for ArrayPipe."""

from __future__ import annotations

from polystore.constants import Backend

DEFAULT_BACKEND = Backend.MEMORY

REQUIRES_DISK_READ = "requires_disk_read"
REQUIRES_DISK_WRITE = "requires_disk_write"
FORCE_DISK_WRITE = "force_disk_write"
READ_BACKEND = "read_backend"
WRITE_BACKEND = "write_backend"
