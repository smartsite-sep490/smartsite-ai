"""Bounded host-memory admission without loading models or touching GPU state."""

import ctypes
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

MemoryAdmissionReason = Literal["READY", "MEMORY_LOW", "MEMORY_UNAVAILABLE", "NOT_CONFIGURED"]


@dataclass(frozen=True, slots=True)
class ResourceAdmission:
    ready: bool
    reason: MemoryAdmissionReason


def probe_memory_admission(
    minimum_available_bytes: int | None,
    *,
    available_bytes: Callable[[], int | None] | None = None,
) -> ResourceAdmission:
    """Refuse recovery when admission is absent, unreadable, or below its reviewed floor.

    This is host-memory admission, not a GPU-capacity guarantee. Thresholds are
    configured per runtime after measuring its complete model set.
    """
    if minimum_available_bytes is None:
        return ResourceAdmission(False, "NOT_CONFIGURED")
    if type(minimum_available_bytes) is not int or minimum_available_bytes <= 0:
        raise ValueError("Memory admission requires a positive byte threshold")
    try:
        available = (available_bytes or _available_memory_bytes)()
    except (OSError, ValueError, AttributeError, MemoryError):
        available = None
    if type(available) is not int or available < 0:
        return ResourceAdmission(False, "MEMORY_UNAVAILABLE")
    if available < minimum_available_bytes:
        return ResourceAdmission(False, "MEMORY_LOW")
    return ResourceAdmission(True, "READY")


def _available_memory_bytes() -> int | None:
    if os.name == "nt":
        return _windows_available_commit_bytes()
    if os.name == "posix" and Path("/proc/meminfo").is_file():
        # MemAvailable includes reclaimable caches. Under strict overcommit also
        # respect the remaining commit limit; no allocation is attempted here.
        values = _parse_meminfo(Path("/proc/meminfo").read_text())
        available = values.get("MemAvailable")
        if Path("/proc/sys/vm/overcommit_memory").read_text().strip() == "2":
            limit, committed = values.get("CommitLimit"), values.get("Committed_AS")
            if limit is None or committed is None or available is None:
                return None
            available = min(available, max(0, limit - committed))
        cgroup_remaining = _cgroup_remaining_bytes()
        if available is not None and cgroup_remaining is not None:
            available = min(available, cgroup_remaining)
        return available
    return None


def _cgroup_remaining_bytes(
    root: Path = Path("/sys/fs/cgroup"),
    membership_file: Path = Path("/proc/self/cgroup"),
) -> int | None:
    """Clamp visible cgroup v1/v2 limits instead of mistaking host RAM for Docker RAM."""
    if not membership_file.is_file():
        raise OSError("Cgroup memory membership unavailable")
    remaining: list[int] = []
    lines = membership_file.read_text().splitlines()
    if not lines:
        raise ValueError("Empty cgroup membership")
    for line in lines:
        _hierarchy, controllers, group = line.split(":", 2)
        if not group.startswith("/"):
            raise ValueError("Invalid cgroup membership")
        if not controllers:
            base, limit_name, usage_name = root, "memory.max", "memory.current"
        elif "memory" in controllers.split(","):
            base = root / "memory"
            limit_name, usage_name = "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            continue
        parts = Path(group.lstrip("/")).parts
        if ".." in parts or len(parts) > 32:
            raise ValueError("Invalid cgroup memory path")
        # Namespace mounts can expose this process's group at the mount root.
        # Inspect that root and every visible ancestor of the reported group.
        directories = [base, *(base.joinpath(*parts[:i]) for i in range(1, len(parts) + 1))]
        observed_limit = False
        for directory in directories:
            limit_path = directory / limit_name
            if not limit_path.is_file():
                continue
            observed_limit = True
            raw_limit = limit_path.read_text().strip()
            if raw_limit == "max":
                continue
            limit = int(raw_limit)
            usage = int((directory / usage_name).read_text().strip())
            if limit < 0 or usage < 0:
                raise ValueError("Invalid cgroup memory counters")
            remaining.append(max(0, limit - usage))
        if not observed_limit:
            raise OSError("Cgroup memory limit unavailable")
    return min(remaining) if remaining else None


def _parse_meminfo(text: str) -> dict[str, int]:
    result: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[2] == "kB":
            result[parts[0].removesuffix(":")] = int(parts[1]) * 1024
    return result


def _windows_available_commit_bytes() -> int | None:
    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_uint32),
            ("load", ctypes.c_uint32),
            ("total_physical", ctypes.c_uint64),
            ("available_physical", ctypes.c_uint64),
            ("total_pagefile", ctypes.c_uint64),
            ("available_pagefile", ctypes.c_uint64),
            ("total_virtual", ctypes.c_uint64),
            ("available_virtual", ctypes.c_uint64),
            ("available_extended_virtual", ctypes.c_uint64),
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    query = ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
    query.argtypes = [ctypes.POINTER(MemoryStatus)]
    query.restype = ctypes.c_int
    if not query(ctypes.byref(status)):
        return None
    # A large page file can hide physical pressure. Loading a detector then
    # risks paging out the video worker even though the allocation succeeds.
    return min(status.available_physical, status.available_pagefile, status.available_virtual)
