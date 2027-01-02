"""serve/winjob.py: a contained child - and whatever it starts - ends when the process that contained it ends, even
when that process is killed outright (the console window closed, Task Manager), with no cleanup of its own.

    python -m unittest serve.test_winjob      (Windows only; skipped elsewhere)

The test holds a handle to the child and to the grandchild (kernel32, from the standard library) instead of asking `tasklist` whether a PID is
listed: a handle names one process object, so a PID that Windows hands out again to some other program cannot pass for the child, and when a
process is still there after the wait the failure says which process it is (image name, creation time, seconds since the kill).
"""
import os
import subprocess
import sys
import time
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# stands in for the server: contains a child that starts a grandchild, prints both pids, then waits to be killed
PARENT = f"""
import subprocess, sys, time
sys.path.insert(0, {str(ROOT)!r})
from serve.winjob import contain
code = ("import subprocess, sys, time; g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); "
        "print(g.pid, flush=True); time.sleep(120)")
child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
ok = contain(child)
print(ok, child.pid, child.stdout.readline().strip(), flush=True)
time.sleep(120)
"""

_PROCESS_TERMINATE, _PROCESS_QUERY_LIMITED_INFORMATION, _SYNCHRONIZE = 0x0001, 0x1000, 0x00100000
_WAIT_OBJECT_0 = 0
_FILETIME_UNIX_EPOCH_S = 11644473600          # seconds from 1601-01-01 (FILETIME) to 1970-01-01

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _k32.WaitForSingleObject.restype = wintypes.DWORD
    _k32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    _k32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
    _k32.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.FILETIME),) * 4
    _k32.QueryFullProcessImageNameW.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD))


def _identity(handle) -> tuple[str, float]:
    """(image file name, creation time as seconds since 1970) of the process behind an open handle."""
    created, a, b, c = (wintypes.FILETIME() for _ in range(4))
    if not _k32.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(a), ctypes.byref(b), ctypes.byref(c)):
        raise ctypes.WinError(ctypes.get_last_error())
    text, size = ctypes.create_unicode_buffer(1024), wintypes.DWORD(1024)
    name = Path(text.value).name if _k32.QueryFullProcessImageNameW(handle, 0, text, ctypes.byref(size)) else "?"
    return name, ((created.dwHighDateTime << 32) | created.dwLowDateTime) / 1e7 - _FILETIME_UNIX_EPOCH_S


def _when(seconds: float) -> str:
    return datetime.fromtimestamp(seconds).strftime("%H:%M:%S.%f")[:-3]


class Held:
    """A process held by a handle. The handle keeps the process object (and so its identity) alive; `exited()` asks that object, never the PID."""

    def __init__(self, pid: int, label: str):
        self.pid, self.label = pid, label
        self.handle = _k32.OpenProcess(_SYNCHRONIZE | _PROCESS_QUERY_LIMITED_INFORMATION | _PROCESS_TERMINATE, False, pid)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        self.image, self.created = _identity(self.handle)

    def exited(self) -> bool:
        return _k32.WaitForSingleObject(self.handle, 0) == _WAIT_OBJECT_0

    def holder_of_the_pid_now(self) -> str:
        """What a fresh OpenProcess by PID finds: image name and creation time, and whether it is the process held here."""
        handle = _k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, self.pid)
        if not handle:
            return "no process has the PID"
        try:
            image, created = _identity(handle)
        finally:
            _k32.CloseHandle(handle)
        same = abs(created - self.created) < 0.001           # the creation time is what tells two processes with one PID apart (an exited process has no image name to ask for)
        return "%s created %s (%s)" % (image if image != "?" else "an exited process", _when(created), "the same process" if same else "NOT the process held")

    def explain(self, since_kill: float) -> str:
        # tasklist writes in the console's OEM code page (cp850 on a Western European Windows): its table frame bytes are not valid
        # UTF-8, so text=True raised in the reader thread and left stdout None (#2331)
        out = subprocess.run(["tasklist", "/FI", f"PID eq {self.pid}", "/NH"], capture_output=True, text=True,
                             encoding="oem", errors="replace").stdout
        listed = (out or "").strip().replace("\n", " | ")
        return ("%s outlived the server: pid %d is %s, created %s; %.1f s after the kill it is still running; the PID is held now by: %s; tasklist: %s"
                % (self.label, self.pid, self.image, _when(self.created), since_kill, self.holder_of_the_pid_now(), listed or "-"))

    def end(self) -> None:
        if self.handle:
            if not self.exited():                     # on a failure, don't leave them sleeping (this very process, by handle)
                _k32.TerminateProcess(self.handle, 1)
            _k32.CloseHandle(self.handle)
            self.handle = None


@unittest.skipUnless(os.name == "nt", "job objects are Windows-only")
class TestWinJob(unittest.TestCase):
    def test_children_end_with_a_killed_server(self):
        # a venv's python.exe is a launcher that runs the real interpreter as its child: kill() must reach the latter
        python = getattr(sys, "_base_executable", None) or sys.executable
        parent = subprocess.Popen([python, "-c", PARENT], stdout=subprocess.PIPE, text=True)
        child = grandchild = None
        try:
            ok, child_pid, grandchild_pid = parent.stdout.readline().split()
            child, grandchild = Held(int(child_pid), "the child"), Held(int(grandchild_pid), "the grandchild")
            self.assertEqual(ok, "True")
            self.assertFalse(child.exited() or grandchild.exited())
            parent.kill()                       # TerminateProcess: no atexit, no finally - like closing the window
            t_kill = time.monotonic()
            parent.wait(10)
            deadline = time.monotonic() + 10
            while not (child.exited() and grandchild.exited()) and time.monotonic() < deadline:
                time.sleep(0.05)
            for held in (child, grandchild):
                if not held.exited():
                    self.fail(held.explain(time.monotonic() - t_kill))
        finally:
            if parent.poll() is None:
                parent.kill()
            for held in (child, grandchild):
                if held is not None:
                    held.end()

    def test_private_lifeline_job_reaps_descendants_without_touching_other_scope(self):
        from serve import lifeline, winjob
        from unittest.mock import patch
        python = getattr(sys, "_base_executable", None) or sys.executable
        sleeper = "import time; time.sleep(120)"
        # Root exits voluntarily, leaving a descendant inside its job.
        parent_code = ("import subprocess, sys; "
                       "subprocess.Popen([sys.executable, '-I', '-S', '-c', "
                       + repr(sleeper) + "], close_fds=True)")
        engine = winjob.OwnedJob("engine")
        def cleanup(scope):
            if scope.snapshot().closed:
                return
            scope.terminate_and_wait(10)
            scope.close()
        self.addCleanup(cleanup, engine)
        vision = winjob.OwnedJob("vision")
        self.addCleanup(cleanup, vision)
        self.assertNotEqual(engine.scope_id, vision.scope_id)
        # No persistent per-user records in this in-process test.
        with patch.object(lifeline.procs, "write_record", return_value=None):
            root = lifeline.popen([python, "-I", "-S", "-c", parent_code], role="engine",
                                  owned_job=engine, owned_deadline=time.monotonic() + 30,
                                  stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            other = lifeline.popen([python, "-I", "-S", "-c", sleeper], role="vision",
                                   owned_job=vision, owned_deadline=time.monotonic() + 30,
                                   stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.assertEqual(root.wait(timeout=10), 0)
        status = engine.snapshot()
        self.assertTrue(status.assigned and status.resumed)
        self.assertEqual(status.root_exit_code, 0)
        self.assertGreaterEqual(status.active_processes, 1)
        with self.assertRaisesRegex(RuntimeError, "nonempty"):
            engine.close()
        status = engine.terminate_and_wait(10)
        self.assertEqual(status.active_processes, 0)
        engine.close()
        self.assertIsNone(other.poll())
        self.assertGreaterEqual(vision.snapshot().active_processes, 1)
        self.assertEqual(vision.terminate_and_wait(10).active_processes, 0)
        vision.close()

    def test_native_constructors_use_private_jobs_and_owned_pumps(self):
        from serve import lifeline, server
        from serve.lifecycle_native import NativeProcessOwner
        from unittest.mock import patch
        python = getattr(sys, "_base_executable", None) or sys.executable
        real_popen = server.popen

        def spawn(what, argv, *, role, **kw):
            self.assertIn(role, ("engine", "vision"))
            self.assertEqual(kw["owned_job"].role, role)
            expected = "READY 4096 stop" if role == "engine" else "READY 64 own"
            # Exercise the actual constructor and lifeline, substituting only
            # the executable. No native model, GPU or untrusted command.
            script = ("import sys; print(" + repr(expected) + ", flush=True); "
                      "sys.exit(0 if sys.stdin.readline() == 'QUIT\\n' else 3)")
            return real_popen(what, [python, "-I", "-S", "-u", "-c", script], role=role, **kw)

        engine = NativeProcessOwner("engine", 11, time.monotonic() + 30)
        vision = NativeProcessOwner("vision", 12, time.monotonic() + 30)
        self.addCleanup(engine.close, graceful=False)
        self.addCleanup(vision.close, graceful=False)
        with patch.object(server, "popen", side_effect=spawn), \
                patch.object(lifeline.procs, "write_record", return_value=None):
            e = engine.build("strata-fixture.exe", [])
            v = vision.build(dict(exe="vision-fixture.exe", model="model.gguf",
                                  mmproj="mmproj.gguf", max_tokens=300))
        self.assertEqual(e.gen, 11)
        self.assertEqual(v.gen, 12)
        self.assertTrue(engine.snapshot()["ready"])
        self.assertTrue(vision.snapshot()["ready"])
        self.assertNotEqual(engine.job.snapshot().scope_id, vision.job.snapshot().scope_id)
        self.assertFalse(e.alive())
        self.assertFalse(v.alive())
        engine.close()
        self.assertTrue(engine.snapshot()["closed"])
        self.assertFalse(engine.snapshot()["reader_alive"])
        self.assertEqual(engine.job.snapshot().root_exit_code, 0)
        self.assertTrue(vision.snapshot()["ready"])
        self.assertIsNone(vision.proc.poll())
        vision.close()
        self.assertTrue(vision.snapshot()["closed"])
        self.assertFalse(vision.snapshot()["reader_alive"])
        self.assertEqual(vision.job.snapshot().root_exit_code, 0)

    def test_native_request_uses_owned_resident_pipe_without_process_exit(self):
        self._exercise_native_request_pipe(reusable=False)

    def test_native_reusable_boundary_preserves_resident_pipe(self):
        self._exercise_native_request_pipe(reusable=True)

    def test_unified_native_boundary_preserves_resident_pipe(self):
        self._exercise_native_request_pipe(reusable=True, unified=True)

    def test_native_recovery_reaps_exact_owned_scope(self):
        self._exercise_native_request_pipe(reusable=False, recovery=True)

    def _exercise_native_request_pipe(self, *, reusable, unified=False, recovery=False):
        from serve import lifeline, server
        from serve.lifecycle import Limits, ResultCode, ResourceState
        from serve.lifecycle_evidence import (OwnershipObservation, ProcessObservation,
                                               RecoveryEvidence, ScopeObservation)
        from serve.lifecycle_native_effects import NativeEffectBackend, NativeProbeResult
        from serve.lifecycle_transitions import LifecycleTransitions, Transition
        from unittest.mock import patch
        python = getattr(sys, "_base_executable", None) or sys.executable
        real_popen = server.popen
        script = (
            "import sys\n"
            "print('INFO engine=strata-q4-lite-serve-0', flush=True)\n"
            "print('READY 4096 stop', flush=True)\n"
            "if sys.stdin.readline() != 'GEN 8 1,2,3\\n': sys.exit(2)\n"
            "print('PP 3 3 1 3000', flush=True)\n"
            "print('T 7', flush=True)\n"
            "print('DONE 1 3 1.0 2.0 stop 0 0 0 0 0', flush=True)\n"
            "sys.exit(0 if sys.stdin.readline() == 'QUIT\\n' else 3)\n"
        )

        if recovery:
            script = (
                "import sys\n"
                "print('INFO engine=strata-q4-lite-serve-0', flush=True)\n"
                "print('READY 4096 stop', flush=True)\n"
                "if sys.stdin.readline() != 'GEN 8 1,2,3\\n': sys.exit(2)\n"
                "print('T 7', flush=True)\n"
                "print('DONE 2 3 1.0 2.0 stop 0 0 0 0 0', flush=True)\n"
                "sys.stdin.readline()\n"
                "sys.exit(3)\n"
            )

        if reusable:
            script = (
                "import sys\n"
                "print('INFO engine=strata-q4-lite-serve-0', flush=True)\n"
                "print('READY 4096 stop mlr_fence_v1', flush=True)\n"
                "for i, command in enumerate(('GEN 8 1,2,3', 'GEN 8 1,2,3,7,9')):\n"
                "    if sys.stdin.readline().rstrip('\\n') != command: sys.exit(2)\n"
                "    if i: print('RESUME 3', flush=True)\n"
                "    print('T ' + str(7+i), flush=True)\n"
                "    print(f'DONE 1 {3+2*i} 1.0 2.0 stop 0 0 {3*i} 0 0', flush=True)\n"
                "    fence = sys.stdin.readline().split()\n"
                "    if len(fence) != 2 or fence[0] != 'MLR_FENCE': sys.exit(4)\n"
                "    print('MLR_FENCED ' + fence[1], flush=True)\n"
                "sys.exit(0 if sys.stdin.readline() == 'QUIT\\n' else 3)\n"
            )

        if unified:
            script = (
                "import sys\n"
                "print('INFO engine=0.1.96 context=4096', flush=True)\n"
                "print('READY 4096 stop hold holdb mlr_fence_v1 mlr_unified_v1', flush=True)\n"
                "for i, command in enumerate(('GEN 8 1,2,3', 'GEN 8 1,2,3,7,9')):\n"
                "    if sys.stdin.readline().rstrip('\\n') != command: sys.exit(2)\n"
                "    print(f'RESUME {3*i}', flush=True)\n"
                "    print(f'REUSED {3*i}', flush=True)\n"
                "    print('T ' + str(7+i), flush=True)\n"
                "    print(f'DONE 1 {3+2*i} 1.0 2.0 stop 0 0 {3*i} 0 0 2 3 4.5 {3-i} 6 chunk=0 experts_streamed=0', flush=True)\n"
                "    fence = sys.stdin.readline().split()\n"
                "    if len(fence) != 2 or fence[0] != 'MLR_FENCE': sys.exit(4)\n"
                "    print('MLR_FENCED ' + fence[1], flush=True)\n"
                "sys.exit(0 if sys.stdin.readline() == 'QUIT\\n' else 3)\n"
            )

        def spawn(what, argv, *, role, **kw):
            self.assertEqual(role, "engine")
            return real_popen(what, [python, "-I", "-S", "-u", "-c", script],
                              role=role, **kw)

        def probe(target):
            # Simulated resource ownership, real pipe and job diagnostics.
            ownership = (OwnershipObservation.OWNED if target.processes is ProcessObservation.READY
                         else OwnershipObservation.RELEASED)
            return NativeProbeResult(target, ScopeObservation(
                target.resource, target.scope_identity, target.processes, ownership, True))

        backend = NativeEffectBackend(engine_args=("strata-fixture.exe", []), probe=probe)
        path = LifecycleTransitions(limits=Limits(4, 20), clock=time.monotonic, backend=backend)

        def cleanup():
            for scope in backend._scopes.values():
                if scope.owner is not None:
                    scope.owner.close(graceful=False)
        self.addCleanup(cleanup)
        startup_recovery_owner = path.begin_recovery()
        seal = path.seal_recovery(startup_recovery_owner)
        snap = path.snapshot()
        evidence = RecoveryEvidence(snap["incarnation"], seal, snap["engine_generation"], tuple(
            ScopeObservation(role, role + "-scope", ProcessObservation.TERMINATED,
                             OwnershipObservation.RELEASED, True) for role in ("engine", "vision")))
        self.assertIs(path.reconcile_unloaded(evidence, manual_hold=False).code, ResultCode.OK)
        self.assertIs(path.transition(Transition.UNLOCK).code, ResultCode.OK)
        with patch.object(server, "popen", side_effect=spawn), \
                patch.object(lifeline.procs, "write_record", return_value=None):
            reports = path.dispatch(path.transition(Transition.LOAD)).reports
        self.assertIs(reports[-1].completion.code, ResultCode.OK)
        owner = backend._scopes["engine"].owner
        root = owner.proc
        admitted = path.admission.submit("pipe", 1, time.monotonic() + 15).admitted
        self.assertIsNotNone(admitted)
        result = backend.run_inference(path._coordinator, admitted, ids=(1, 2, 3),
                                       max_new=8, timeout=10)
        if recovery:
            from serve.lifecycle import TicketState
            from serve.lifecycle_native_recovery import NativeRecoveryProbeResult
            self.assertIs(result.report.code, ResultCode.UNCERTAIN)
            self.assertIsNone(result.done)
            self.assertIsNone(root.poll())
            self.assertEqual(path.snapshot()["in_flight"], 1)
            generation = path.snapshot()["engine_generation"]

            def recovery_probe(target):
                self.assertTrue(owner.snapshot()["closed"])
                self.assertIsNotNone(root.poll())
                self.assertEqual(path.snapshot()["in_flight"], 1)
                return NativeRecoveryProbeResult(target, ScopeObservation(
                    target.resource, target.scope_identity, target.processes,
                    OwnershipObservation.RELEASED, True))

            report = backend.recover_unloaded(path, probe=recovery_probe, timeout=15)
            self.assertIs(report.code, ResultCode.OK)
            self.assertEqual(path.snapshot()["engine_generation"], generation + 1)
            self.assertIs(path.snapshot()["resource"], ResourceState.NOT_OWNED)
            self.assertTrue(path.snapshot()["manual_hold"])
            self.assertEqual(path.snapshot()["in_flight"], 0)
            self.assertIs(path._coordinator.tickets["pipe"].state, TicketState.UNCERTAIN)
            self.assertIsNotNone(root.poll())
            self.assertTrue(owner.snapshot()["closed"])
            self.assertFalse(owner.snapshot()["reader_alive"])
            return
        self.assertIs(result.report.code, ResultCode.OK)
        self.assertIsNone(result.error)
        self.assertEqual(result.tokens, (7,))
        self.assertEqual(result.done.admitted, admitted)
        if reusable:
            self.assertIsNotNone(result.done.boundary_nonce)
            second = path.admission.submit("pipe-second", 1, time.monotonic() + 15).admitted
            self.assertIsNotNone(second)
            next_result = backend.run_inference(path._coordinator, second,
                                                ids=(1, 2, 3, 7, 9), max_new=8, timeout=10)
            self.assertIs(next_result.report.code, ResultCode.OK)
            self.assertIsNone(next_result.error)
            self.assertEqual(next_result.tokens, (8,))
            self.assertEqual(next_result.done.reused, 3)
            self.assertNotEqual(next_result.done.boundary_nonce, result.done.boundary_nonce)
            self.assertIs(owner.proc, root)
        else:
            self.assertIsNone(result.done.boundary_nonce)
        self.assertIsNone(root.poll())
        self.assertTrue(owner.snapshot()["ready"])
        self.assertIs(path.snapshot()["resource"], ResourceState.OWNED)
        self.assertEqual(path.snapshot()["in_flight"], 0)
        self.assertIs(path.dispatch(path.transition(Transition.UNLOAD)).reports[-1].completion.code,
                      ResultCode.OK)
        self.assertEqual(root.poll(), 0)
        self.assertTrue(owner.snapshot()["closed"])
        self.assertFalse(owner.snapshot()["reader_alive"])

    def test_elsewhere_or_without_a_process_it_is_a_no_op(self):
        from serve.winjob import contain
        self.assertFalse(contain(None))


@unittest.skipUnless(os.name == "nt", "power throttling is a Windows setting")
class TestNoThrottle(unittest.TestCase):
    def test_a_contained_child_is_opted_out_of_power_throttling(self):
        # #691: contain() also sets ProcessPowerThrottling (EcoQoS off), so a minimized server window does not move the
        # engine to the E-cores
        from serve import winjob
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            self.assertTrue(winjob.no_throttle(int(child._handle)))
            self.assertTrue(winjob.contain(child))
        finally:
            child.kill()
            child.wait(10)


if __name__ == "__main__":
    unittest.main()
