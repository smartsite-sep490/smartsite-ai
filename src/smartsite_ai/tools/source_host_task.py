"""Dedicated Windows Task Scheduler entry point. Never install a task on import."""

import sys
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from smartsite_ai.ingestion.configuration_process_lease import ConfigurationProcessLease
from smartsite_ai.tools.operator_watchdog import maintenance_requested
from smartsite_ai.tools.source_host_supervisor import _report
from smartsite_ai.tools.source_host_supervisor import scheduled_result as scheduled_guard


def _profile_state() -> Path:
    from smartsite_ai.tools.source_operator import load_operator_profile

    if sys.argv.count("--profile") != 1:
        raise ValueError("Expected one profile")
    return load_operator_profile(Path(sys.argv[sys.argv.index("--profile") + 1])).state_directory


def run() -> int:
    """Optionally bound timer-driven relaunches across complete process loss."""
    if sys.argv[1:2] != ["--retry-directory"]:
        scheduled_guard()
        return 0
    if len(sys.argv) < 3 or not Path(sys.argv[2]).is_absolute():
        _report("HOST_TASK_INVALID_DIRECTORY")
        return 0

    state = Path(sys.argv[2])
    halted = state / "scheduled-halted"
    try:
        if maintenance_requested(state):
            return 0
        try:
            halted.lstat()
        except FileNotFoundError:
            pass
        else:
            _report("HOST_TASK_HALTED")
            return 0

        try:
            configured = _profile_state()
            if state.resolve(strict=True) != configured.resolve(strict=True):
                raise ValueError("State path mismatch")
        except (ValueError, RuntimeError, IndexError, OSError):
            _report("HOST_TASK_INVALID_DIRECTORY")
            return 0
        # An old Job Object may still be releasing its children on this tick.
        # The real operator independently acquires these leases on startup.
        for prefix in ("smartsite-guard:", "smartsite-supervisor:"):
            lease = ConfigurationProcessLease(
                configured, uuid5(NAMESPACE_URL, prefix + str(configured).casefold())
            )
            try:
                lease.acquire()
            except RuntimeError:
                _report("HOST_TASK_OWNERSHIP_PENDING")
                return 0
            finally:
                lease.release()
        # Charge each attempt before launch. Windows IgnoreNew prevents
        # concurrent timers. An unhandled process loss cannot erase the budget.
        for slot in range(3):
            try:
                (state / f"scheduled-attempt-{slot}").mkdir()
                break
            except FileExistsError:
                continue
        else:
            _report("HOST_TASK_BUDGET_EXHAUSTED")
            return 0
    except MemoryError:
        _report("HOST_WAITING_FOR_MEMORY")
        return 0
    except OSError:
        _report("HOST_TASK_STATE_UNAVAILABLE")
        return 0

    original = sys.argv
    try:
        sys.argv = [original[0], *original[3:]]
        result = scheduled_guard(slot=slot)
    finally:
        sys.argv = original
    # Clean shutdown returns this slot. Maintenance remains blocked by
    # PAUSE_SUPERVISOR. Handled failures require explicit operator review.
    try:
        if result:
            halted.mkdir(exist_ok=True)
        else:
            (state / f"scheduled-attempt-{slot}").rmdir()
    except OSError:
        # Leave conflicting state intact. Never recursively clear a retry slot.
        _report("HOST_TASK_STATE_UNAVAILABLE")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
