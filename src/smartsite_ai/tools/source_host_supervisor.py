"""Opt-in Windows supervisor for the local physical source operator."""

import argparse
import ctypes
import hashlib
import json
import mmap
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

from smartsite_ai.ingestion.configuration_process_lease import ConfigurationProcessLease
from smartsite_ai.runtime.memory_admission import probe_memory_admission
from smartsite_ai.tools.operator_watchdog import HEARTBEAT_ENV, STALL_EXIT, maintenance_requested


def contain_operator() -> None:
    """Own a private, non-inheritable job for this process and all future children."""
    from ctypes import wintypes as w

    class Limits(ctypes.Structure):
        _fields_ = [
            ("times", ctypes.c_int64 * 2),
            ("flags", w.DWORD),
            ("working_sets", ctypes.c_size_t * 2),
            ("processes", w.DWORD),
            ("affinity", ctypes.c_size_t),
            ("priority", w.DWORD),
            ("scheduling", w.DWORD),
        ]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [("basic", Limits), ("io", ctypes.c_uint64 * 6), ("memory", ctypes.c_size_t * 4)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateJobObjectW
    create.argtypes = [w.LPVOID, w.LPCWSTR]
    create.restype = w.HANDLE
    configure = kernel.SetInformationJobObject
    configure.argtypes = [w.HANDLE, ctypes.c_int, w.LPVOID, w.DWORD]
    assign = kernel.AssignProcessToJobObject
    assign.argtypes = [w.HANDLE, w.HANDLE]
    kernel.GetCurrentProcess.restype = w.HANDLE
    kernel.CloseHandle.argtypes = [w.HANDLE]
    job = create(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    limits = ExtendedLimits()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not configure(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)) or not assign(
        job, kernel.GetCurrentProcess()
    ):
        error = ctypes.get_last_error()
        kernel.CloseHandle(job)
        raise ctypes.WinError(error)
    # The operator deliberately holds this single handle until process teardown.
    # A crash closes it even when Python finally blocks cannot run.


_CTRL_C_EXIT_UNSIGNED = 0xC000013A
_CTRL_C_EXIT_SIGNED = _CTRL_C_EXIT_UNSIGNED - (1 << 32)
_CLEAN_STOP_CODES = frozenset({0, 130, _CTRL_C_EXIT_UNSIGNED, _CTRL_C_EXIT_SIGNED})
_SUPERVISION_STOPPED = 78


_WINDOWS_MEMORY_ERRORS = (8, 14, 1455)


def _open_heartbeat(tag: str) -> mmap.mmap | None:
    try:
        return mmap.mmap(-1, 1, tagname=tag)
    except MemoryError:
        return None
    except OSError as exc:
        if getattr(exc, "winerror", None) not in _WINDOWS_MEMORY_ERRORS:
            raise
        return None


def _spawn_operator(argv: list[str], env: dict[str, str]) -> subprocess.Popen[bytes] | None:
    # Admission is a snapshot. Windows can run out of commit during CreateProcess.
    # Only retry creation failures, never a wait error on a possibly live child.
    try:
        return subprocess.Popen(argv, env=env)
    except OSError as exc:
        if getattr(exc, "winerror", None) not in _WINDOWS_MEMORY_ERRORS:
            raise
        return None


def _wait_operator(
    child: subprocess.Popen[bytes],
    *,
    shutdown_timeout: float = 30.0,
    heartbeat: mmap.mmap | bytearray | None = None,
    state: Path | None = None,
    stall_timeout: int = 0,
    terminate: Callable[[int], object] = os._exit,
) -> int:
    with child:
        try:
            if heartbeat is None or state is None or not stall_timeout:
                return child.wait()
            previous = misses = 0
            while True:
                try:
                    return child.wait(timeout=stall_timeout / 4)
                except subprocess.TimeoutExpired:
                    current = heartbeat[0]
                    if not current or current != previous or maintenance_requested(state):
                        previous, misses = current, 0
                        continue
                    # Give the in-process watchdog priority. Count distinct waits
                    # so one laptop suspend cannot exhaust the budget.
                    misses += 1
                    if (
                        misses >= 6
                        and child.poll() is None
                        and not maintenance_requested(state)
                        and heartbeat[0] == current
                    ):
                        # Only the guarded supervisor owns a nested kill-on-close
                        # Job and an outer process capable of restarting it.
                        terminate(STALL_EXIT)
                        return STALL_EXIT
        except KeyboardInterrupt:
            # Both share the console. Give the operator time to drain captures.
            try:
                child.wait(timeout=shutdown_timeout)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                try:
                    child.kill()
                except ProcessLookupError:
                    pass
                except PermissionError:
                    if child.poll() is None:
                        raise
                while True:
                    try:
                        child.wait()
                        break
                    except KeyboardInterrupt:
                        pass
            return 130


def _report(state: str, **counts: int) -> None:
    """Losing the process that tails logs must not stop the recovery loop."""
    try:
        line = json.dumps({"state": state, **counts}) + "\n"
    except MemoryError:
        # Static fallback while the supervisor is waiting for memory.
        line = '{"state":"HOST_DIAGNOSTICS_MEMORY_PRESSURE"}\n'
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        try:
            stream.write(line)
            stream.flush()
            return
        except (OSError, ValueError, MemoryError):
            # Broken pipe or closed stream. Neither is a child failure.
            continue


def supervise(
    launch: Callable[[], int | None],
    ready: Callable[[], bool],
    paused: Callable[[], bool],
    *,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    retry_spawn_memory: bool = False,
    fast_first_check: bool = False,
) -> int:
    failures = 0
    memory_delay = 1
    consecutive = 0
    waiting = False
    while not paused():
        try:
            admitted = ready()
        except MemoryError:
            # Even constructing the probe result can fail under commit pressure.
            # No child was launched. Require two fresh samples before retrying.
            admitted = False
        consecutive = min(2, consecutive + 1) if admitted else 0
        if paused():
            return 0
        if not consecutive and not waiting:
            _report("HOST_WAITING_FOR_MEMORY")
            waiting = True
        if consecutive < 2:
            # Only shorten the first clean sample pair on scheduled startup.
            # Any pressure or later retry uses the full stabilization interval.
            delay = 1 if fast_first_check and admitted else 5
            fast_first_check = False
            sleep(delay)
            continue
        waiting = False
        started = clock()
        code = launch()
        if code in _CLEAN_STOP_CODES:
            return 0
        if code is None and retry_spawn_memory:
            # CreateProcess did not start a child. Never retry an ambiguous wait
            # failure, or forgive crashes of previously running children.
            consecutive = 0
            memory_delay = min(60, memory_delay * 2)
            _report("HOST_SPAWN_MEMORY_PRESSURE", failures=failures, retryAfterSeconds=memory_delay)
            if paused():
                return 0
            sleep(memory_delay)
            continue
        memory_delay = 1
        # An unresponsive loop can spend the entire reset interval waiting
        # for the watchdog. Elapsed time alone cannot prove useful uptime.
        stable = code is not None and code != STALL_EXIT and clock() - started >= 300
        failures = 1 if stable else failures + 1
        state = "HOST_SPAWN_MEMORY_PRESSURE" if code is None else "HOST_EXITED"
        if code == STALL_EXIT:
            state = "HOST_EVENT_LOOP_STALLED"
        _report(state, failures=failures)
        if failures >= 5:
            return 1
        if paused():
            return 0
        consecutive = 0
        sleep(2**failures)
    return 0


def scheduled_guard() -> int:
    scheduled_result()
    return 0


class _BootMemoryPressure(MemoryError):
    """No child or supervisor lease exists yet. A timer can safely retry."""


def _windows_session() -> tuple[int, int]:
    """Measure the current task from inside its own Windows security context."""
    from ctypes import wintypes as w

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    session = w.DWORD()
    lookup = kernel.ProcessIdToSessionId
    lookup.argtypes = (w.DWORD, ctypes.POINTER(w.DWORD))
    lookup.restype = w.BOOL
    if not lookup(os.getpid(), ctypes.byref(session)):
        raise ctypes.WinError(ctypes.get_last_error())
    uptime = kernel.GetTickCount64
    uptime.argtypes = ()
    uptime.restype = ctypes.c_ulonglong
    return session.value, uptime()


def _record_scheduled_launch(receipts: Path, slot: int) -> None:
    """Best-effort diagnostics only. Never use this file as ownership proof."""
    try:
        session, uptime = _windows_session()
        payload = json.dumps(
            {
                "windowsSessionId": session,
                "uptimeMs": uptime,
                "startedAtUnixMs": time.time_ns() // 1_000_000,
                "attempt": slot,
            }
        )
        with (receipts / f"launch-{slot}.json").open("x", encoding="ascii") as file:
            file.write(payload)
    except (OSError, MemoryError, AttributeError):
        _report("HOST_LAUNCH_DIAGNOSTICS_UNAVAILABLE")


def _receipt_folder(digest: str) -> str:
    # Leave room for the 64-character camera filename on non-long-path Windows.
    # The child also validates the full profile digest from the owning guard.
    return f"receipts-{digest[:32]}"


def _scheduled_receipts(state: Path, slot: int, digest: str) -> Path:
    """Transfer only the preceding bounded task's private receipt directory.

    Called under the exclusive guard lease. Never search old temporary epochs,
    adopt a process or restore a source from the receipt itself.
    """
    from smartsite_ai.training.dataset_integrity import is_link_like

    def attempt(index: int) -> Path:
        path = state / f"scheduled-attempt-{index}"
        if not path.is_dir() or is_link_like(path):
            raise ValueError("Invalid scheduled attempt")
        return path / _receipt_folder(digest)

    if slot not in range(3):
        raise ValueError("Invalid scheduled slot")
    current = attempt(slot)
    if os.path.lexists(current):
        raise ValueError("Scheduled receipt destination already exists")
    if slot:
        prior = attempt(slot - 1)
        if os.path.lexists(prior):
            if not prior.is_dir() or is_link_like(prior):
                raise ValueError("Invalid prior scheduled receipts")
            prior.rename(current)
            return current
    current.mkdir()
    return current


def scheduled_result(*, slot: int | None = None) -> int:
    """Keep the OS retry budget exclusively for unexpected process loss."""
    try:
        result = main(["--guard-supervisor", *sys.argv[1:]], scheduled_slot=slot)
    except _BootMemoryPressure:
        _report("HOST_WAITING_FOR_MEMORY")
        return 0
    except KeyboardInterrupt:
        return 0
    except (Exception, SystemExit):
        result = _SUPERVISION_STOPPED
    if result not in _CLEAN_STOP_CODES:
        # A handled failure (including the five-crash fuse) requires review.
        # A nonzero exit here would let Task Scheduler reset the fuse.
        _report("HOST_TASK_HALTED", code=result)
        return _SUPERVISION_STOPPED
    return 0


def main(arguments: list[str] | None = None, *, scheduled_slot: int | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--port", type=int, default=62035)
    parser.add_argument("--stall-timeout-seconds", type=int, default=0)
    parser.add_argument(
        "--retry-spawn-memory",
        action="store_true",
        help="Wait for Windows spawn memory without consuming crash retries",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--contained", action="store_true", help=argparse.SUPPRESS)
    modes.add_argument("--guarded", action="store_true", help=argparse.SUPPRESS)
    modes.add_argument(
        "--guard-supervisor",
        action="store_true",
        help="Recover unexpected supervisor loss within this private host epoch",
    )
    args = parser.parse_args(arguments)
    if args.stall_timeout_seconds and not 60 <= args.stall_timeout_seconds <= 3600:
        parser.error("Use 0 to disable the watchdog or a timeout of 60 to 3600 seconds")
    if os.name != "nt" or not 1 <= args.port <= 65535:
        parser.error("Requires Windows and a valid control port")
    if args.guard_supervisor:
        # Both the foreground guard and the scheduled guard must own the tree.
        contain_operator()
    args.scheduled_slot = scheduled_slot
    return _run_host(args, parser)


def _run_host(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from smartsite_ai.tools import source_operator

    profile_path = args.profile
    argv = ["--profile", str(profile_path), "--port", str(args.port)]
    if args.contained:
        directory = Path(os.environ.pop("SMARTSITE_OPERATOR_EPOCH"))
        contain_operator()
        return source_operator.main(
            argv, supervisor_directory=directory, stall_timeout=args.stall_timeout_seconds
        )
    try:
        profile = source_operator.load_operator_profile(profile_path)
        digest = hashlib.sha256(profile.model_dump_json().encode()).hexdigest()
    except MemoryError as error:
        if args.guard_supervisor and args.retry_spawn_memory:
            raise _BootMemoryPressure from error
        raise
    floor = profile.minimum_available_memory_bytes
    if floor is None:
        parser.error("Set minimumAvailableMemoryBytes before supervising")
    state = profile.state_directory
    scheduled = False
    guarded_epoch = None
    if args.guarded:
        contain_operator()
        guarded_epoch = Path(os.environ.pop("SMARTSITE_GUARD_EPOCH")).resolve(strict=True)
        root = state.resolve(strict=True)
        temporary = guarded_epoch.parent == root and guarded_epoch.name.startswith("host-epoch-")
        scheduled = guarded_epoch in {
            root / f"scheduled-attempt-{slot}" / _receipt_folder(digest) for slot in range(3)
        }
        if not (temporary or scheduled) or digest != os.environ.pop("SMARTSITE_GUARD_PROFILE"):
            raise ValueError("Guard context changed")
    with ExitStack() as stack:
        # Remain the sole supervisor even during backoff between child lifetimes.
        def acquire(namespace: str) -> None:
            lock = ConfigurationProcessLease(
                state, uuid5(NAMESPACE_URL, namespace + str(state).casefold())
            )
            lock.acquire()
            stack.callback(lock.release)

        if not args.guarded:
            acquire("smartsite-guard:")
        if not args.guard_supervisor:
            acquire("smartsite-supervisor:")
        if guarded_epoch:
            epoch = str(guarded_epoch)
        elif args.guard_supervisor and args.scheduled_slot is not None:
            receipts = _scheduled_receipts(state, args.scheduled_slot, digest)
            # An abrupt host loss skips cleanup. Any orderly return retires
            # the proof before releasing the guard, including maintenance.
            stack.callback(receipts.rename, state / f"retired-receipts-{uuid4().hex}")
            _record_scheduled_launch(receipts, args.scheduled_slot)
            epoch = str(receipts)
        else:
            epoch = stack.enter_context(
                tempfile.TemporaryDirectory(dir=state, prefix="host-epoch-")
            )

        def launch() -> int | None:
            if maintenance_requested(state):
                return 0
            try:
                current = source_operator.load_operator_profile(profile_path)
            except MemoryError:
                # No process exists yet. Repeat admission and revalidate on
                # the next launch. Never retry a failed wait on a live child.
                return None
            if current != profile:
                raise ValueError("Operator profile changed")
            if maintenance_requested(state):
                return 0
            if args.guard_supervisor:
                mode = ["--guarded"]
                if args.retry_spawn_memory:
                    mode.append("--retry-spawn-memory")
                context = {"SMARTSITE_GUARD_EPOCH": epoch, "SMARTSITE_GUARD_PROFILE": digest}
            else:
                mode = ["--contained"]
                context = {"SMARTSITE_OPERATOR_EPOCH": epoch}
            with ExitStack() as lifetime:
                heartbeat = None
                if args.guarded and args.stall_timeout_seconds:
                    tag = "Local\\SmartSite-" + uuid4().hex
                    heartbeat = _open_heartbeat(tag)
                    if heartbeat is None:
                        return None
                    lifetime.enter_context(heartbeat)
                    context[HEARTBEAT_ENV] = tag
                try:
                    env = dict(os.environ)
                    env.pop(HEARTBEAT_ENV, None)
                    env.update(context)
                    command = [
                        sys.executable,
                        "-m",
                        "smartsite_ai.tools.source_host_supervisor",
                        *argv,
                        "--stall-timeout-seconds",
                        str(args.stall_timeout_seconds),
                        *mode,
                    ]
                except MemoryError:
                    # No child exists yet. Release the heartbeat before retrying
                    # admission. Never catch ambiguous launch or wait failures here.
                    return None
                child = _spawn_operator(command, env=env)
                if child is None:
                    return None
                code = (
                    _wait_operator(
                        child,
                        heartbeat=heartbeat,
                        state=state,
                        stall_timeout=args.stall_timeout_seconds,
                    )
                    if heartbeat is not None
                    else _wait_operator(child)
                )
            if args.guard_supervisor and code == _SUPERVISION_STOPPED:
                # A tripped inner fuse or configuration failure is not a crash.
                raise RuntimeError("Supervisor stopped")
            return code

        result = supervise(
            launch,
            lambda: probe_memory_admission(floor).ready,
            lambda: maintenance_requested(state),
            retry_spawn_memory=args.retry_spawn_memory,
            fast_first_check=scheduled or args.scheduled_slot is not None,
        )
        return _SUPERVISION_STOPPED if args.guarded and result else result


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except Exception:
        _report("HOST_SUPERVISION_UNAVAILABLE")
        raise SystemExit(_SUPERVISION_STOPPED if "--guarded" in sys.argv else 1) from None
