import pytest

from smartsite_ai.runtime.memory_admission import (
    _cgroup_remaining_bytes,
    _parse_meminfo,
    probe_memory_admission,
)


@pytest.mark.parametrize(
    "physical,commit,virtual", [(99, 150, 150), (150, 99, 150), (150, 150, 99)]
)
def test_windows_admission_respects_each_available_limit(monkeypatch, physical, commit, virtual):
    import ctypes
    from types import SimpleNamespace

    from smartsite_ai.runtime.memory_admission import _windows_available_commit_bytes

    def query(pointer):
        status = pointer._obj
        status.available_physical = physical
        status.available_pagefile = commit
        status.available_virtual = virtual
        return 1

    kernel = SimpleNamespace(GlobalMemoryStatusEx=query)
    monkeypatch.setattr(ctypes, "WinDLL", lambda *args, **kwargs: kernel, raising=False)
    assert _windows_available_commit_bytes() == 99


def test_unconfigured_admission_never_reads_resources():
    def forbidden():
        raise AssertionError("unconfigured probe")

    result = probe_memory_admission(None, available_bytes=forbidden)
    assert not result.ready and result.reason == "NOT_CONFIGURED"


@pytest.mark.parametrize(
    "available,ready,reason",
    [
        (99, False, "MEMORY_LOW"),
        (100, True, "READY"),
        (101, True, "READY"),
        (None, False, "MEMORY_UNAVAILABLE"),
        (-1, False, "MEMORY_UNAVAILABLE"),
        (True, False, "MEMORY_UNAVAILABLE"),
    ],
)
def test_admission_boundary(available, ready, reason):
    result = probe_memory_admission(100, available_bytes=lambda: available)
    assert result.ready is ready and result.reason == reason


@pytest.mark.parametrize("minimum", [0, -1, True, 1.0])
def test_invalid_admission_floor_rejected(minimum):
    with pytest.raises(ValueError):
        probe_memory_admission(minimum, available_bytes=lambda: 100)


@pytest.mark.parametrize(
    "exception",
    [
        OSError("private detail"),
        ValueError("private detail"),
        AttributeError("private detail"),
        MemoryError("private detail"),
    ],
)
def test_probe_failure_is_not_capacity_or_error_detail(exception):
    def fail():
        raise exception

    result = probe_memory_admission(100, available_bytes=fail)
    assert not result.ready and result.reason == "MEMORY_UNAVAILABLE"
    assert "private detail" not in repr(result)


def test_memory_info_parser_converts_kib_and_ignores_non_memory_lines():
    assert _parse_meminfo("MemAvailable: 10 kB\nCommitLimit: 20 kB\nHugePages_Free: 0\n") == {
        "MemAvailable": 10240,
        "CommitLimit": 20480,
    }


@pytest.mark.parametrize("version", [1, 2])
def test_container_memory_limit_clamps_host_ram(tmp_path, version):
    root = tmp_path / "cgroup"
    base = root if version == 2 else root / "memory"
    child = base / "camera"
    child.mkdir(parents=True)
    limit, usage = (
        ("memory.max", "memory.current")
        if version == 2
        else ("memory.limit_in_bytes", "memory.usage_in_bytes")
    )
    (base / limit).write_text("1000")
    (base / usage).write_text("950")
    (child / limit).write_text("900")
    (child / usage).write_text("100")
    membership = tmp_path / "membership"
    membership.write_text("0::/camera" if version == 2 else "2:memory:/camera")
    assert _cgroup_remaining_bytes(root, membership) == 50


def test_unlimited_cgroup_does_not_invent_headroom(tmp_path):
    (tmp_path / "memory.max").write_text("max")
    membership = tmp_path / "membership"
    membership.write_text("0::/")
    assert _cgroup_remaining_bytes(tmp_path, membership) is None


def test_missing_finite_cgroup_usage_fails_closed(tmp_path):
    (tmp_path / "memory.max").write_text("100")
    membership = tmp_path / "membership"
    membership.write_text("0::/")
    result = probe_memory_admission(
        1, available_bytes=lambda: _cgroup_remaining_bytes(tmp_path, membership)
    )
    assert not result.ready and result.reason == "MEMORY_UNAVAILABLE"


@pytest.mark.parametrize("version", [1, 2])
def test_missing_active_memory_controller_limit_fails_closed(tmp_path, version):
    membership = tmp_path / "membership"
    membership.write_text("0::/camera" if version == 2 else "2:memory:/camera")
    result = probe_memory_admission(
        1, available_bytes=lambda: _cgroup_remaining_bytes(tmp_path, membership)
    )
    assert not result.ready and result.reason == "MEMORY_UNAVAILABLE"


@pytest.mark.parametrize("contents", ["", "0::", "0::relative", "0::/camera/../other"])
def test_incomplete_membership_never_uses_host_headroom(tmp_path, contents):
    membership = tmp_path / "membership"
    membership.write_text(contents)
    (tmp_path / "memory.max").write_text("max")
    result = probe_memory_admission(
        1, available_bytes=lambda: _cgroup_remaining_bytes(tmp_path, membership) or 100
    )
    assert result.reason == "MEMORY_UNAVAILABLE"


def test_missing_cgroup_membership_is_not_unlimited_host_memory(tmp_path):
    result = probe_memory_admission(
        1, available_bytes=lambda: _cgroup_remaining_bytes(tmp_path, tmp_path / "missing")
    )
    assert not result.ready and result.reason == "MEMORY_UNAVAILABLE"
