"""Real OS-pipe qualification, using only a fixed, non-native child.

This extends the R7A parser fixture, not the live StrataEngine lifecycle.
The only executable is the current Python interpreter running a fixed
script that has no descendants, model, GPU or external resource ownership.
A completed exchange requires valid DONE, child exit, EOF and joined pipe
workers. Abnormal exits retain coordinator uncertainty even if reaped.
"""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import time

from .lifecycle_protocol import ProtocolUncertain, ScriptedProtocolExchange


_CHILD = r"""
import json
import sys
import time

cfg = json.loads(sys.argv[1])
if cfg["mode"] == "no_read":
    time.sleep(60)
    sys.exit(7)

def emit(lines):
    for line in lines:
        if line is None:
            sys.exit(0)
        sys.stdout.buffer.write(line.encode("ascii") + b"\n")
        sys.stdout.buffer.flush()

expected = f"GEN {cfg['max_new']} {','.join(map(str, cfg['ids']))}\n"
if sys.stdin.buffer.readline() != expected.encode("ascii"):
    sys.exit(2)
emit(cfg["gen_lines"])
if cfg["stop_lines"]:
    if sys.stdin.buffer.readline() != b"STOP\n":
        sys.exit(3)
    emit(cfg["stop_lines"])
if cfg["mode"] == "stall":
    time.sleep(60)
sys.exit(4 if cfg["mode"] == "bad_exit" else 0)
"""


class OwnedPipeExchange(ScriptedProtocolExchange):
    """One-use real pipe exchange with a fixed, owned fixture subprocess.

    The original parser still sees the R7A private process facade and queue.
    Every actual write goes to the captured child's stdin through an owned
    worker. A bounded reader feeds only that exchange's queue. No live engine,
    arbitrary executable, process ID, command or existing pipe is accepted.

    Spawn and OS termination calls themselves are not preemptible here.
    The finite exchange deadline bounds waiting on workers and DONE; a
    separate finite cleanup allowance is used to kill/reap the direct child
    and join its workers. If cleanup cannot be proved, retain this object and
    its handles and call close again. No process-tree or native GPU claim.
    """

    def __init__(self, path, admitted, *, ids, max_new, gen_lines, stop_lines=(),
                 mode="normal"):
        super().__init__(path, admitted, ids=ids, max_new=max_new,
                         gen_lines=gen_lines, stop_lines=stop_lines)
        if mode not in ("normal", "no_read", "stall", "bad_exit"):
            raise ValueError("invalid fixture mode")
        if any(line is not None and not line.isascii()
               for line in gen_lines + stop_lines):
            raise ValueError("ASCII fixture lines required")
        # Child derives and validates the expected GEN from compact ids.
        # Keep argv bounded independently of the actual GEN write size.
        config = json.dumps(dict(ids=ids, max_new=max_new, gen_lines=gen_lines,
                                 stop_lines=stop_lines, mode=mode),
                            separators=(",", ":"), ensure_ascii=True)
        argv = [sys.executable, "-I", "-S", "-u", "-c", _CHILD, config]
        if len(config) > 20000 or len(subprocess.list2cmdline(argv)) > 30000:
            raise ValueError("fixture configuration too large")
        self._argv = tuple(argv)
        # One extra slot for EOF after the maximum scripted transcript.
        self._lines.maxsize = 129
        self._run_lock = threading.Lock()
        self._child = None
        self._stdin = self._stdout = None
        self._reader = self._writer = None
        self._read_error = None
        self._eof = threading.Event()
        self._reaped = False
        self._cleaned = False
        self._forced = False
        self._returncode = None
        self._pid = None

    def snapshot(self):
        return dict(pid=self._pid, reaped=self._reaped, cleaned=self._cleaned,
                    forced=self._forced, returncode=self._returncode,
                    eof=self._eof.is_set(), read_error=self._read_error,
                    reader_alive=self._reader is not None and self._reader.is_alive(),
                    writer_alive=self._writer is not None and self._writer.is_alive())

    def _check_channel(self):
        super()._check_channel()
        if self._child is not None:
            if self._child.stdin is not self._stdin or self._child.stdout is not self._stdout:
                raise ProtocolUncertain("owned pipe identity changed")
            if self._read_error is not None:
                raise ProtocolUncertain("fixture reader failed")

    def _start_child(self):
        if self._child is not None:
            raise ProtocolUncertain("fixture child already started")
        self._remaining()
        child = subprocess.Popen(
            self._argv,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, bufsize=0, close_fds=True)
        self._child = child
        self._pid = child.pid
        self._stdin, self._stdout = child.stdin, child.stdout
        # Popen is not preemptible. Recheck before any worker can write GEN;
        # an expired request may reap the fresh child, but must not start it.
        self._remaining()
        self._reader = threading.Thread(target=self._pump, args=(self._stdout,),
                                        name="mlr-fixture-pipe-reader", daemon=False)
        self._reader.start()

    def _pump(self, pipe):
        try:
            while True:
                data = pipe.readline(4098)
                if not data:
                    self._eof.set()
                    self._lines.put_nowait(None)
                    return
                if len(data) > 4097 or not data.endswith(b"\n"):
                    raise ProtocolUncertain("oversized or partial fixture line")
                self._lines.put_nowait(data[:-1].decode("ascii"))
        except Exception as fault:
            self._read_error = type(fault).__name__

    def _flush(self):
        self._check_channel()
        line = self._pending_write
        if line is None:
            raise ProtocolUncertain("flush without write")
        if not self._gen_flushed:
            self._start_child()
        if self._writer is not None and self._writer.is_alive():
            raise ProtocolUncertain("previous pipe write still owned")
        done = threading.Event()
        errors = []

        def write(pipe, data):
            try:
                self._remaining()
                view = memoryview(data)
                while view:
                    n = pipe.write(view)
                    if n is None or n <= 0:
                        raise OSError("incomplete pipe write")
                    view = view[n:]
                pipe.flush()
            except Exception as fault:
                errors.append(type(fault).__name__)
            finally:
                done.set()

        self._writer = threading.Thread(target=write,
                                        args=(self._stdin, line.encode("ascii")),
                                        name="mlr-fixture-pipe-writer", daemon=False)
        self._writer.start()
        if not done.wait(self._remaining()):
            raise ProtocolUncertain("pipe write deadline")
        self._writer.join(self._remaining())
        if self._writer.is_alive() or errors:
            raise ProtocolUncertain("fixture pipe write failed")
        self._check_channel()
        if line == "STOP\n":
            self._stop_flushed = True
        else:
            self._gen_flushed = True
        self._pending_write = None

    def _join_workers(self, remaining):
        for worker in (self._writer, self._reader):
            if worker is not None and worker.ident is not None:
                worker.join(remaining())
                if worker.is_alive():
                    raise ProtocolUncertain("fixture pipe worker still alive")

    def _verified_done(self):
        self._check_channel()
        if self._done_line is None:
            raise ProtocolUncertain("missing DONE")
        # DONE alone is not enough for this one-use child. Wait for the
        # exact captured process and drain the reader through physical EOF.
        self._returncode = self._child.wait(timeout=self._remaining())
        self._reaped = True
        self._join_workers(self._remaining)
        self._check_channel()
        if self._returncode != 0 or not self._eof.is_set():
            raise ProtocolUncertain("fixture child did not exit cleanly")
        try:
            end = queue.Queue.get(self._lines, block=False)
        except queue.Empty as fault:
            raise ProtocolUncertain("missing pipe EOF marker") from fault
        if end is not None or not self._lines.empty():
            raise ProtocolUncertain("trailing output after DONE")
        receipt = super()._verified_done()
        self._cleanup()
        return receipt

    def _cleanup(self):
        if self._cleaned:
            return
        if self._child is None:
            self._cleaned = True
            return
        child = self._child
        end = time.monotonic() + 5.0

        def remaining():
            return max(0.0, end - time.monotonic())

        # Kill only the captured direct child; never a supplied PID or
        # successor. Fixed child has no descendants. Reap before closing
        # handles, and never close a pipe while a worker is still using it.
        if child.poll() is None:
            self._forced = True
            try:
                child.kill()
            except OSError:
                if child.poll() is None:
                    raise
        self._returncode = child.wait(timeout=remaining())
        self._reaped = True
        self._join_workers(remaining)
        self._stdin.close()
        self._stdout.close()
        self._cleaned = True

    def close(self):
        """Retry cleanup only; never retry the exchange."""
        if not self._run_lock.acquire(blocking=False):
            raise ProtocolUncertain("exchange still owned")
        try:
            self._cleanup()
        finally:
            self._run_lock.release()

    def run(self, deadline, *, timeout=2.0, stop_after=None, on_token=None):
        if not self._run_lock.acquire(blocking=False):
            raise ProtocolUncertain("exchange still owned")
        try:
            if self._cleaned:
                raise ProtocolUncertain("exchange is one-use")
            try:
                return super().run(deadline, timeout=timeout, stop_after=stop_after,
                                   on_token=on_token)
            finally:
                self._cleanup()
        finally:
            self._run_lock.release()
