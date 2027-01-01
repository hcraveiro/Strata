"""serve/winjob.py - on Windows, tie the processes Strata starts to the server's own lifetime.

Closing the console window, Task Manager or a crash end the server without running its cleanup, and the engine,
the vision encoder and the MCP servers kept running on their own. `contain(proc)` puts a child in a job object that
is set to kill everything in it when its last handle closes - and the only handle is this process's, which the OS
closes however the server ends. Processes the child starts later join the same job. The server itself stays out of
the job, so a browser that `--open` starts is not tied to it. Each child (and the server) is also opted out of Windows
power throttling, see `no_throttle` (#691). Elsewhere, and if the job cannot be made, a no-op.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import subprocess
import threading
import time
import uuid

_REAL_POPEN = subprocess.Popen   # the class itself, before any test replaces the name

_job = None
_lock = threading.Lock()
_WINDOWS = os.name == "nt"

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class _IoCounters(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount",
                                                       "OtherOperationCount", "ReadTransferCount",
                                                       "WriteTransferCount", "OtherTransferCount")]

    class _BasicLimits(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", _BasicLimits), ("IoInfo", _IoCounters),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    _JobObjectExtendedLimitInformation = 9

    _k32.CreateJobObjectW.restype = wintypes.HANDLE
    _k32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    _k32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    _k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    _k32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)

    class _BasicAccounting(ctypes.Structure):
        _fields_ = [(name, ctypes.c_longlong) for name in
                    ("TotalUserTime", "TotalKernelTime", "ThisPeriodTotalUserTime", "ThisPeriodTotalKernelTime")] + [
                    (name, wintypes.DWORD) for name in
                    ("TotalPageFaultCount", "TotalProcesses", "ActiveProcesses", "TotalTerminatedProcesses")]

    _k32.QueryInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID,
                                               wintypes.DWORD, ctypes.POINTER(wintypes.DWORD))
    _k32.IsProcessInJob.argtypes = (wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL))

    def _active_processes(job):
        info = _BasicAccounting()
        if not _k32.QueryInformationJobObject(job, 1, ctypes.byref(info), ctypes.sizeof(info), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(info.ActiveProcesses)

    def _assign_owned(job, proc):
        handle = int(proc._handle)
        no_throttle(handle)
        if not _k32.AssignProcessToJobObject(job, handle):
            raise ctypes.WinError(ctypes.get_last_error())
        member = wintypes.BOOL()
        if not _k32.IsProcessInJob(handle, job, ctypes.byref(member)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not member.value:
            raise OSError("process membership in private job was not confirmed")

    def _terminate_owned(job):
        if not _k32.TerminateJobObject(job, 1):
            raise ctypes.WinError(ctypes.get_last_error())

    def _close_owned(job):
        if not _k32.CloseHandle(job):
            raise ctypes.WinError(ctypes.get_last_error())

    def _make_job():
        job = _k32.CreateJobObjectW(None, None)     # no security attributes: the handle is not inherited
        if not job:
            return None
        info = _ExtendedLimits()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not _k32.SetInformationJobObject(job, _JobObjectExtendedLimitInformation, ctypes.byref(info),
                                            ctypes.sizeof(info)):
            _k32.CloseHandle(job)
            return None
        return job

    class _PowerThrottling(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    _k32.SetProcessInformation.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    _k32.GetCurrentProcess.restype = wintypes.HANDLE

    def no_throttle(handle) -> bool:
        """Opt a process out of Windows power throttling (EcoQoS).  Without it Windows 11 treats a process whose console
        window is minimized as background work and, on a hybrid CPU, moves its threads to the E-cores: generation
        slowed by about 20% while the server window was minimized (#691, i9-13980HX: 36.6 -> 43.2 tok/s)."""
        for mask in (0x1 | 0x4, 0x1):               # EXECUTION_SPEED and IGNORE_TIMER_RESOLUTION, both off (Windows 11);
            info = _PowerThrottling(1, mask, 0)     # Windows 10 knows the first only: ERROR_INVALID_PARAMETER for both
            if _k32.SetProcessInformation(handle, 4, ctypes.byref(info), ctypes.sizeof(info)):   # ProcessPowerThrottling
                return True
        return False

    no_throttle(_k32.GetCurrentProcess())           # the server itself (tokenizing, streaming) too
else:
    def no_throttle(handle) -> bool:
        return False


def terminate() -> bool:
    """End every process in the job now (the deadline kill of an owner that must not leave a tree behind). False when
    there is no job (nothing was contained, or not Windows)."""
    if os.name != "nt" or not _job:
        return False
    return bool(_k32.TerminateJobObject(_job, 1))


CREATE_SUSPENDED = 0x00000004


def start_contained(args, **kw):
    """``subprocess.Popen(args, **kw)`` with the child in the kill-on-close job before it runs a single instruction.
    contain() after Popen leaves a window: a child that starts a process in its first milliseconds (the `npx` / `uvx`
    wrappers of MCP servers, serve/mcp.py) can do so before it is assigned, and that process stays outside the job and
    survives a hard kill of the server.  So the child is created suspended, assigned, then resumed.  The resume
    happens whatever the assignment did (a child that is not in the job still runs, as contain() would leave it); a
    child that cannot be resumed is ended and the start fails, never left hanging.  Elsewhere: plain Popen."""
    if os.name != "nt":
        return subprocess.Popen(args, **kw)
    # the caller's own flags (CREATE_NO_WINDOW, CREATE_NEW_PROCESS_GROUP, ...) are kept; every other argument passes as is
    kw["creationflags"] = kw.get("creationflags", 0) | CREATE_SUSPENDED
    proc = subprocess.Popen(args, **kw)
    real = isinstance(proc, _REAL_POPEN)              # (a test's stand-in object has no suspended process behind it)
    try:
        contain(proc)                                  # False when refused (the server's own job forbids it): it still runs
    except BaseException:
        if real:
            _end(proc)                                 # the caller never gets it: not left suspended, not left running
        raise
    pid = getattr(proc, "pid", None)
    resumed = isinstance(pid, int) and pid > 0 and _resume(pid)   # (a stand-in wrapping a real process is resumed too)
    if real and not resumed:
        _end(proc)
        program = args[0] if args else "?"
        raise OSError(f"Windows started {program} but did not let it run, so Strata stopped it. "
                      "Start it again; if this keeps happening, restart the computer.")
    return proc


def _end(proc) -> None:
    try:
        proc.kill()
        proc.wait(10)
    except (OSError, subprocess.TimeoutExpired):
        pass


if os.name == "nt":
    class _ThreadEntry(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ThreadID", wintypes.DWORD),
                    ("th32OwnerProcessID", wintypes.DWORD), ("tpBasePri", wintypes.LONG), ("tpDeltaPri", wintypes.LONG),
                    ("dwFlags", wintypes.DWORD)]

    _TH32CS_SNAPTHREAD, _THREAD_SUSPEND_RESUME = 0x00000004, 0x0002
    _INVALID_HANDLE = wintypes.HANDLE(-1).value
    _k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _k32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    _k32.Thread32First.argtypes = (wintypes.HANDLE, ctypes.POINTER(_ThreadEntry))
    _k32.Thread32Next.argtypes = (wintypes.HANDLE, ctypes.POINTER(_ThreadEntry))
    _k32.OpenThread.restype = wintypes.HANDLE
    _k32.OpenThread.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _k32.ResumeThread.restype = wintypes.DWORD
    _k32.ResumeThread.argtypes = (wintypes.HANDLE,)
    _k32.CloseHandle.argtypes = (wintypes.HANDLE,)


def _resume(pid: int) -> bool:
    """Resume every thread of a process created suspended (a new process has one, its main thread).  True if at least
    one thread was resumed."""
    if os.name != "nt":
        return True
    snap = _k32.CreateToolhelp32Snapshot(_TH32CS_SNAPTHREAD, 0)
    if not snap or snap == _INVALID_HANDLE:
        return False
    resumed = 0
    try:
        entry = _ThreadEntry()
        entry.dwSize = ctypes.sizeof(_ThreadEntry)
        ok = _k32.Thread32First(snap, ctypes.byref(entry))
        while ok:
            if entry.th32OwnerProcessID == pid:
                th = _k32.OpenThread(_THREAD_SUSPEND_RESUME, False, entry.th32ThreadID)
                if th:
                    if _k32.ResumeThread(th) != 0xFFFFFFFF:
                        resumed += 1
                    _k32.CloseHandle(th)
            ok = _k32.Thread32Next(snap, ctypes.byref(entry))
    finally:
        _k32.CloseHandle(snap)
    return resumed > 0


def contain(proc) -> bool:
    """Put a started subprocess.Popen in the kill-on-close job. True if it is in; False (harmlessly) otherwise."""
    global _job
    if os.name != "nt" or proc is None:
        return False
    with _lock:
        if _job is None:
            _job = _make_job() or 0
        if not _job:
            return False
    try:
        no_throttle(int(proc._handle))
        return bool(_k32.AssignProcessToJobObject(_job, int(proc._handle)))
    except (AttributeError, OSError, ValueError):
        return False


@dataclass(frozen=True)
class JobStatus:
    """Process-scope observations only, never GPU or resource-release evidence."""

    scope_id: str
    role: str
    root_pid: int | None
    root_exit_code: int | None
    assigned: bool
    resumed: bool
    active_processes: int | None
    closed: bool


class OwnedJob:
    """Strict, one-use Windows job for one engine or vision process tree.

    Reuses the existing kill-on-close job and suspended-start machinery,
    but never joins or terminates the server's shared job. Assignment and
    membership must succeed before resume. The caller must retain this
    object even if start or cleanup raises. A failed cleanup is retryable;
    a start is not. No PID supplied by a caller is ever opened or killed.

    Job accounting proves only membership/termination in this process
    scope. GPU release and coordinator effect evidence require separate
    verification. No POSIX process-group/PDEATHSIG fallback is certified
    as complete descendant containment by this class.
    """

    def __init__(self, role):
        if role not in ("engine", "vision"):
            raise ValueError("private job requires engine or vision role")
        if not _WINDOWS:
            raise NotImplementedError("strict private job containment is Windows-only")
        self.role = role
        self.scope_id = uuid.uuid4().hex
        self._lock = threading.RLock()
        self._job = _make_job()
        if not self._job:
            raise OSError("cannot create private kill-on-close job")
        self._root = None
        self._used = self._assigned = self._resumed = False

    @property
    def root(self):
        """Captured Popen identity, including a failed start; never a PID lookup."""
        with self._lock:
            return self._root

    def _require_open(self):
        if self._job is None:
            raise RuntimeError("private job is closed")

    def snapshot(self):
        with self._lock:
            root = self._root
            return JobStatus(self.scope_id, self.role, root.pid if root is not None else None,
                             root.poll() if root is not None else None,
                             self._assigned, self._resumed,
                             _active_processes(self._job) if self._job is not None else None,
                             self._job is None)

    def start(self, args, *, deadline, **kw):
        """Start suspended and retain the exact child on all failures.

        The caller supplies its absolute monotonic start deadline. Popen,
        assignment and resume are not preemptible OS calls. A late return
        never establishes success and cleanup has its own finite allowance.
        """
        if type(deadline) not in (int, float) or not math.isfinite(deadline):
            raise ValueError("invalid private job deadline")

        def check_deadline():
            if time.monotonic() >= deadline:
                raise TimeoutError("private job start deadline")

        with self._lock:
            self._require_open()
            if self._used:
                raise RuntimeError("private job is one-use")
            flags = kw.get("creationflags", 0)
            if (kw.get("shell") or kw.get("executable") is not None
                    or kw.get("startupinfo") is not None or not kw.get("close_fds", True)
                    or flags & 0x01000000):  # CREATE_BREAKAWAY_FROM_JOB
                raise ValueError("unsafe private job spawn options")
            kw["creationflags"] = flags | CREATE_SUSPENDED
            kw["close_fds"] = True
            self._used = True
            if _active_processes(self._job) != 0:
                raise RuntimeError("private job not empty before start")
            check_deadline()
            self._root = subprocess.Popen(args, **kw)
            try:
                check_deadline()
                _assign_owned(self._job, self._root)
                self._assigned = True
                check_deadline()
                if not _resume(self._root.pid):
                    raise OSError("cannot resume contained root")
                self._resumed = True
                check_deadline()
                return self._root
            except BaseException:
                # The root might still be suspended and outside our job
                # (assignment failed), or inside it (membership/resume
                # failed). Clean both using only our captured handles.
                self._terminate_and_wait_locked(10.0)
                raise

    def _terminate_and_wait_locked(self, timeout):
        self._require_open()
        end = time.monotonic() + timeout
        root = self._root
        # Query failure must not be interpreted as an empty scope. A
        # termination attempt targets only the private job, not the shared
        # job or an arbitrary PID. On failure retain the handle for retry.
        if root is not None and not self._assigned and root.poll() is None:
            # Assignment may have failed before the root joined the job.
            # Do not let a failed job query strand that suspended root.
            try:
                root.kill()
            except OSError:
                if root.poll() is None:
                    raise
            root.wait(timeout=max(0.0, end - time.monotonic()))
        if _active_processes(self._job):
            _terminate_owned(self._job)
        if root is not None:
            root.wait(timeout=max(0.0, end - time.monotonic()))
        while _active_processes(self._job):
            left = end - time.monotonic()
            if left <= 0:
                raise TimeoutError("private job still contains active processes")
            time.sleep(min(0.05, left))

    def terminate_and_wait(self, timeout=10.0):
        """Terminate only this scope and wait for root and job accounting.

        The finite timeout bounds waiting, not the duration of OS calls.
        Does not close the handle or certify GPU release.
        """
        if (type(timeout) not in (int, float) or not math.isfinite(timeout)
                or not 0 < timeout <= 60):
            raise ValueError("invalid private job timeout")
        with self._lock:
            self._terminate_and_wait_locked(timeout)
            return self.snapshot()

    def close(self):
        """Close only after the root is reaped and the private job is empty."""
        with self._lock:
            if self._job is None:
                return
            if ((self._root is not None and self._root.poll() is None)
                    or _active_processes(self._job) != 0):
                raise RuntimeError("cannot close a nonempty private job")
            _close_owned(self._job)
            self._job = None
