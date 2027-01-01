"""Explicit Windows native startup/teardown ownership, inactive by default.

This is the actual constructor path, not a mock protocol. It does not enable
legacy inference or publish coordinator physical evidence. The explicit native
request backend owns any request I/O; resource verification remains separate.
The owner survives constructor failure and retains the private job on failure.
"""

from __future__ import annotations

import math
import queue
import shutil
import subprocess
import threading
import time

from .winjob import OwnedJob


class NativeStartError(RuntimeError):
    pass


class NativeProcessOwner:
    """One generation of one role; retain this owner until cleanup succeeds."""

    def __init__(self, role, generation, deadline):
        if role not in ("engine", "vision"):
            raise ValueError("invalid native role")
        if type(generation) is not int or generation < 1:
            raise ValueError("invalid generation")
        if type(deadline) not in (int, float) or not math.isfinite(deadline):
            raise ValueError("invalid native deadline")
        self.role, self.generation, self.deadline = role, generation, deadline
        self.job = self.resource = self.proc = None
        self._stdin = self._stdout = None
        self._log = self._directory = None
        self._job_closed = False
        self._reader = self._writer = None
        self._fault = None
        self._eof = threading.Event()
        self._lines = queue.Queue(maxsize=256)
        self._lock = threading.RLock()
        self._used = self._launch_used = self._aux_owned = self._ready_read = False
        self._ready = self._closed = False

    def _remaining(self):
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("native startup deadline")
        return left

    def build(self, *args, **kwargs):
        """Construct exactly the existing server class, retaining partial state."""
        from .server import StrataEngine, Vision

        with self._lock:
            if self._used or self._closed:
                raise NativeStartError("native owner is one-use")
            if "owned_start" in kwargs:
                raise TypeError("owner is supplied by build")
            self._used = True
            self._remaining()
            cls = StrataEngine if self.role == "engine" else Vision
            self.resource = cls.__new__(cls)
            try:
                cls.__init__(self.resource, *args, owned_start=self, **kwargs)
                self._remaining()
                if not self._ready:
                    raise NativeStartError("constructor did not confirm READY")
                return self.resource
            except BaseException:
                # A failed constructor must never lose its process scope.
                self.close(graceful=False)
                raise

    def bind(self, resource, role):
        with self._lock:
            if (not self._used or self._closed or self.resource is not resource
                    or role != self.role or self._launch_used):
                raise NativeStartError("native owner binding mismatch")
            self._remaining()

    def own_aux(self, resource, *, log=None, directory=None):
        # Retain constructor-created resources before checking the deadline:
        # a timeout here must not leak an open log or fresh work directory.
        with self._lock:
            if (not self._used or self._closed or self.resource is not resource
                    or self._launch_used or self._aux_owned):
                raise NativeStartError("native auxiliary ownership mismatch")
            self._aux_owned = True
            self._log, self._directory = log, directory
            self._remaining()

    def launch(self, resource, what, argv, **kwargs):
        """Launch through server.popen and the existing strict lifeline."""
        with self._lock:
            return self._launch_locked(resource, what, argv, **kwargs)

    def _launch_locked(self, resource, what, argv, **kwargs):
        from .server import popen

        self.bind(resource, self.role)
        self._launch_used = True
        self.job = OwnedJob(self.role)
        self._remaining()
        try:
            returned = popen(what, argv, role=self.role, owned_job=self.job,
                             owned_deadline=self.deadline, **kwargs)
        finally:
            # Even a failed wrapper can have created a suspended root.
            self.proc = self.job.root
            if self.proc is not None:
                self._stdin, self._stdout = self.proc.stdin, self.proc.stdout
        self._remaining()
        if returned is not self.proc or self.proc is None or self._stdin is None or self._stdout is None:
            raise NativeStartError("native process/pipe ownership mismatch")
        self._reader = threading.Thread(target=self._pump, args=(self._stdout,),
                                        name="mlr-owned-native-pump", daemon=False)
        self._reader.start()
        return self.proc

    def _pump(self, pipe):
        # The reader never looks up a mutable resource.proc or successor queue.
        try:
            while True:
                line = pipe.readline(65537)
                if not line:
                    self._eof.set()
                    self._lines.put_nowait(None)
                    return
                if len(line) > 65536 or not line.endswith("\n"):
                    raise NativeStartError("invalid native output line")
                if line.startswith(("ERR", "FATAL")):
                    raise NativeStartError("native startup error line")
                self._lines.put_nowait(line)
        except Exception as fault:
            self._fault = type(fault).__name__

    def _check(self, resource):
        self._remaining()
        if (self.resource is not resource or getattr(resource, "_owned_start", None) is not self
                or self.job.root is not self.proc or resource.proc is not self.proc or self.proc.stdin is not self._stdin
                or self.proc.stdout is not self._stdout or self.proc.poll() is not None
                or self._fault is not None or self._eof.is_set()):
            raise NativeStartError("native startup channel unavailable")

    def read_ready(self, resource, on_info=None):
        """Consume the bounded startup channel once; never share its queue reader."""
        with self._lock:
            if self._ready_read or self._ready or self._closed:
                raise NativeStartError("native READY channel is one-use")
            self._ready_read = True
            while True:
                self._check(resource)
                try:
                    line = self._lines.get(timeout=min(0.1, self._remaining()))
                except queue.Empty:
                    continue
                self._check(resource)
                if line is None or line.startswith(("ERR", "FATAL")):
                    raise NativeStartError("native startup failed")
                if line.startswith("INFO ") and on_info is not None:
                    on_info(line)
                if line.startswith("READY"):
                    words = line.split()
                    if (len(words) < 2 or words[0] != "READY" or not words[1].isascii()
                            or not words[1].isdigit() or not 0 < int(words[1]) <= 2**31 - 1):
                        raise NativeStartError("invalid native READY")
                    return words

    def confirm_ready(self, resource):
        with self._lock:
            if not self._ready_read or self._ready or self._closed:
                raise NativeStartError("native READY confirmation is one-use")
            self._check(resource)
            if resource.gen != self.generation or self._reader is None or not self._reader.is_alive():
                raise NativeStartError("native generation/pump ownership mismatch")
            info = self.job.snapshot()
            if (info.role != self.role or info.root_pid != self.proc.pid
                    or info.root_exit_code is not None or not info.assigned or not info.resumed
                    or info.closed or info.active_processes is None or info.active_processes < 1):
                raise NativeStartError("native job membership not confirmed")
            self._check(resource)
            self._ready = True

    def snapshot(self):
        """Diagnostic observation, not lifecycle release evidence."""
        with self._lock:
            return dict(role=self.role, generation=self.generation, ready=(
                self._ready and not self._closed and self._fault is None
                and not self._eof.is_set() and self.proc is not None
                and self.resource.proc is self.proc and self.resource.gen == self.generation
                and self.resource._owned_start is self and self.proc.stdin is self._stdin
                and self.proc.stdout is self._stdout and self.proc.poll() is None
                and self._reader is not None and self._reader.is_alive()),
                closed=self._closed, eof=self._eof.is_set(), fault=self._fault,
                reader_alive=self._reader is not None and self._reader.is_alive(),
                writer_alive=self._writer is not None and self._writer.is_alive(),
                job=self.job.snapshot() if self.job is not None else None)

    def close(self, *, graceful=True, timeout=10.0):
        """Only this private scope; no legacy global kill or retry.

        The reader and optional QUIT writer are joined before pipes close.
        If teardown fails, keep owner/handles for a retry, never new startup.
        Timeout bounds waiting; underlying OS operations are not preemptible.
        """
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 60:
            raise ValueError("invalid native cleanup timeout")
        with self._lock:
            if self._closed:
                return
            end = time.monotonic() + timeout
            was_ready, self._ready = self._ready, False
            if self.job is not None and not self._job_closed:
                root = self.job.root
                if (graceful and was_ready and root is self.proc and root is not None
                        and root.poll() is None and self._stdin is not None
                        and (self._writer is None or not self._writer.is_alive())):
                    # QUIT is scope teardown, not in-flight cancellation.
                    # Never replace a blocked request writer.
                    def send_quit(pipe):
                        try:
                            pipe.write("QUIT\n")
                            pipe.flush()
                        except (OSError, ValueError):
                            pass
                    self._writer = threading.Thread(target=send_quit, args=(self._stdin,),
                                                    name="mlr-owned-native-quit", daemon=False)
                    self._writer.start()
                    self._writer.join(max(0.0, min(timeout / 3, end - time.monotonic())))
                    if not self._writer.is_alive():
                        try:
                            root.wait(timeout=max(0.0, min(timeout / 3, end - time.monotonic())))
                        except subprocess.TimeoutExpired:
                            pass
                # Also handles constructor failure after Popen but before the
                # launch returned, including an unassigned suspended root.
                left = end - time.monotonic()
                if left <= 0:
                    raise TimeoutError("native cleanup deadline")
                status = self.job.terminate_and_wait(left)
                if status.active_processes != 0 or (root is not None and status.root_exit_code is None):
                    raise NativeStartError("native scope still active")
                for worker in (self._writer, self._reader):
                    if worker is not None and worker.ident is not None:
                        worker.join(max(0.0, end - time.monotonic()))
                        if worker.is_alive():
                            raise NativeStartError("native pipe worker still owned")
                for pipe in (self._stdin, self._stdout):
                    if pipe is not None:
                        pipe.close()
                self.job.close()
                self._job_closed = True
            if self._log not in (None, subprocess.DEVNULL):
                self._log.close()
            if self._directory is not None and self._directory.exists():
                shutil.rmtree(self._directory)
            if self.resource is not None and getattr(self.resource, "_owned_start", None) is self:
                current = getattr(self.resource, "proc", None)
                if current is None or current is self.proc:
                    if self.role == "engine":
                        self.resource.ended = True
                    else:
                        self.resource.stopped = True
                    self.resource.proc = None
            self._closed = True
