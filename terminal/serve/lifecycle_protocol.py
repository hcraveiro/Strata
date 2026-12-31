"""Inactive qualification bridge for the native single-turn line protocol.

This module owns only an in-memory scripted pipe and queue. It exercises the
original StrataEngine.generate (including its STOP/drain path and DONE parser)
against an exact MLR invocation. It does not construct a native process, attach
to an existing engine, or provide evidence that a GPU/process has been released.

The legacy single-turn wire protocol has no request ID in DONE. Its correlation
here depends on a fresh, exclusive, one-use fixture channel. Establishing
equivalent ownership of a live native channel is a separate integration gate.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import math
import queue
import threading
import time

from .lifecycle_adapter import AdmittedAttempt
from .lifecycle_transitions import LifecycleTransitions
from .server import StrataEngine


class ProtocolUncertain(RuntimeError):
    """The scripted exchange cannot establish its terminal observation."""


@dataclass(frozen=True)
class ScriptedDone:
    admitted: AdmittedAttempt
    engine_generation: int
    generated: int
    prompt_tokens: int
    finish: str
    stop_flushed: bool


@dataclass(frozen=True)
class ScriptedOutcome:
    tokens: tuple[int, ...]
    done: ScriptedDone | None
    report: object
    error: str | None


class _FixtureProcess:
    """No OS process or writable external handle."""

    def __init__(self, owner):
        self.stdin = _FixtureWriter(owner)

    def poll(self):
        return None


class _FixtureWriter:
    def __init__(self, owner):
        self.owner = owner

    def write(self, line):
        self.owner._write(line)
        return len(line)

    def flush(self):
        self.owner._flush()


class _FixtureLines(queue.Queue):
    def __init__(self, owner):
        super().__init__(maxsize=128)
        self.owner = owner

    def get(self, block=True, timeout=None):
        owner = self.owner
        owner._check_channel()
        if not owner._gen_flushed:
            raise ProtocolUncertain("read before GEN flush")
        left = owner._remaining()
        # The real legacy drain can pass timeout=None; never inherit that
        # unbounded wait in this explicitly bounded fixture.
        wait = left if timeout is None else min(left, timeout)
        try:
            line = super().get(block=block, timeout=wait if block else None)
        except queue.Empty:
            owner._check_channel()
            raise
        owner._check_channel()
        owner._observe(line)
        return line


class _Cancel(threading.Event):
    def __init__(self, path, admitted):
        super().__init__()
        self.path, self.admitted = path, admitted

    def is_set(self):
        return (super().is_set()
                or self.admitted.attempt in self.path.admission.pending_cancellations())


class ScriptedProtocolExchange:
    """One exact admitted generation, one private fixture pipe, no replay.

    The scripts supply GEN and optional STOP replies only after their respective
    flushes. No caller-supplied pipe, queue, process or live engine is accepted.
    The original engine reader/parser is used unchanged. The local monotonic
    budget also caps the request's coordinator deadline, including STOP drain.
    A trusted test callback may inject cancellation or identity changes; it
    must return promptly. This is not a bound on native I/O or callbacks.
    """

    def __init__(self, path, admitted, *, ids, max_new, gen_lines, stop_lines=()):
        if type(path) is not LifecycleTransitions or type(admitted) is not AdmittedAttempt:
            raise TypeError("exact strict path and admitted attempt required")
        if (type(ids) is not tuple or not 0 < len(ids) <= 4096
                or any(type(x) is not int or not 0 <= x <= 2**31 - 1 for x in ids)
                or type(max_new) is not int or not 0 < max_new <= 4096):
            raise ValueError("invalid bounded fixture prompt")
        if (type(gen_lines) is not tuple or type(stop_lines) is not tuple
                or len(gen_lines) + len(stop_lines) > 128
                or any(line is not None and
                       (type(line) is not str or len(line) > 4096 or "\n" in line or "\r" in line)
                       for line in gen_lines + stop_lines)):
            raise ValueError("invalid bounded fixture transcript")
        self.path, self.admitted = path, admitted
        self.ids, self.max_new = ids, max_new
        self._gen_lines, self._stop_lines = gen_lines, stop_lines
        self._owner = threading.Lock()
        self._used = False
        self._pending_write = None
        self._gen_flushed = self._stop_flushed = False
        self._done_line = None
        self._tokens_read = 0
        self._commands = []
        self._deadline = self._local_end = 0.0
        # Use the actual generation method without ever invoking its native
        # constructor. Only this fixture owns the process and reply queue.
        self.engine = StrataEngine.__new__(StrataEngine)
        self._proc = _FixtureProcess(self)
        self._lines = _FixtureLines(self)
        self._born = admitted.generation
        self.engine.proc, self.engine.lines, self.engine.gen = self._proc, self._lines, self._born
        self.engine.batch = self.engine.dsv41_multi = 0
        self.engine.silence_s = 0
        self.engine.can_stop = True
        self.engine.ended = self.engine.closing = False
        self.engine.last = {}

    @property
    def commands(self):
        """Bounded transcript of attempted writes (not acknowledgements)."""
        return tuple(self._commands)

    def _remaining(self):
        left = min(self._deadline - self.path._coordinator._clock(),
                   self._local_end - time.monotonic())
        if left <= 0:
            raise ProtocolUncertain("absolute exchange deadline")
        return left

    def _check_channel(self):
        if (type(self.engine) is not StrataEngine
                or self.engine.proc is not self._proc or self.engine.lines is not self._lines
                or self.engine.gen != self._born or self.engine.ended or self.engine.closing
                or type(self._proc) is not _FixtureProcess
                or type(self._proc.stdin) is not _FixtureWriter
                or self._proc.stdin.owner is not self
                or not self.engine.alive()):
            raise ProtocolUncertain("exchange channel identity changed")
        self._remaining()

    def _write(self, line):
        self._check_channel()
        if self._pending_write is not None or self._done_line is not None:
            raise ProtocolUncertain("write after unfinished or terminal exchange")
        if not self._gen_flushed:
            want = f"GEN {self.max_new} {','.join(map(str, self.ids))}\n"
            if line != want or not self._lines.empty() or self._commands:
                raise ProtocolUncertain("GEN requires an empty one-use channel")
        elif line != "STOP\n" or self._stop_flushed:
            raise ProtocolUncertain("only one STOP for this GEN is allowed")
        self._commands.append(line)
        self._pending_write = line

    def _flush(self):
        self._check_channel()
        line = self._pending_write
        if line is None:
            raise ProtocolUncertain("flush without write")
        if line == "STOP\n":
            self._stop_flushed = True
            replies = self._stop_lines
        else:
            self._gen_flushed = True
            replies = self._gen_lines
        self._pending_write = None
        for reply in replies:
            self._lines.put_nowait(reply)

    def _observe(self, line):
        # Only the small reviewed single-turn transcript subset is qualified.
        # Unknown lines, ERR and EOF are not acknowledgements. In particular,
        # an ERR followed by DONE cannot certify this exchange as healthy.
        if self._done_line is not None or line is None:
            raise ProtocolUncertain("output after DONE or EOF")
        fields = line.split()
        if not fields:
            raise ProtocolUncertain("empty protocol line")
        if fields[0] == "T":
            if len(fields) != 2 or not fields[1].isascii() or not fields[1].isdigit():
                raise ProtocolUncertain("invalid token line")
            self._tokens_read += 1
            if self._tokens_read > self.max_new:
                raise ProtocolUncertain("too many token lines")
        elif fields[0] == "PP":
            if (len(fields) != 3 or any(not x.isascii() or not x.isdigit() for x in fields[1:])
                    or not 0 <= int(fields[1]) <= int(fields[2]) == len(self.ids)):
                raise ProtocolUncertain("invalid progress line")
        elif fields[0] == "DONE":
            # The existing parser handles these complete positional groups.
            # Reject partial groups, unknown finish reasons and impossible
            # counts in this deliberately conservative fixture subset.
            if len(fields) not in (6, 9, 11, 14, 15, 16):
                raise ProtocolUncertain("invalid DONE shape")
            try:
                ints = [int(x) for i, x in enumerate(fields)
                        if i in (1, 2, 6, 7, 8, 9, 10, 11, 12, 14, 15)]
                times = [float(fields[i]) for i in (3, 4, 13) if i < len(fields)]
                if (any(n < 0 for n in ints) or any(not math.isfinite(t) or t < 0 for t in times)
                        or int(fields[1]) != self._tokens_read
                        or int(fields[2]) != len(self.ids)
                        or fields[5] not in ("stop", "length", "cancel", "stopped")
                        or (len(fields) >= 9 and (int(fields[6]) > int(fields[7])
                                                  or int(fields[8]) > len(self.ids)))):
                    raise ValueError("inconsistent DONE")
            except (ValueError, OverflowError) as error:
                raise ProtocolUncertain("invalid DONE values") from error
            self._done_line = line
        else:
            raise ProtocolUncertain("unsupported protocol line")

    def _verified_done(self):
        self._check_channel()
        if (not self._gen_flushed or self._pending_write is not None
                or self._done_line is None or not self._lines.empty()):
            raise ProtocolUncertain("missing DONE or trailing output")
        fields = self._done_line.split()
        finish = "cancel" if fields[5] == "stopped" else fields[5]
        last = self.engine.last
        if (last.get("generated") != int(fields[1]) or last.get("prompt_tokens") != len(self.ids)
                or last.get("finish") != finish):
            raise ProtocolUncertain("original DONE parser did not confirm observation")
        return ScriptedDone(self.admitted, self._born, int(fields[1]), len(self.ids),
                            finish, self._stop_flushed)

    def run(self, deadline, *, timeout=2.0, stop_after=None, on_token=None):
        if (type(deadline) not in (int, float) or not math.isfinite(deadline)
                or type(timeout) not in (int, float) or not math.isfinite(timeout)
                or not 0 < timeout <= 30
                or (stop_after is not None and
                    (type(stop_after) is not int or not 0 < stop_after <= self.max_new))):
            raise ValueError("invalid exchange bounds")
        if not self._owner.acquire(blocking=False):
            raise ProtocolUncertain("exchange already owned")
        try:
            if self._used:
                raise ProtocolUncertain("exchange is one-use")
            self._used = True
            self._deadline = deadline
            self._local_end = time.monotonic() + timeout
            self._check_channel()
            claim = self.path.admission.claim_inference(self.admitted)
            if claim.code.value != "ok":
                # Never report terminal state for someone else's claim.
                raise ProtocolUncertain("exact invocation refused")
            tokens = []
            done = None
            error = None
            cancel = _Cancel(self.path, self.admitted)
            try:
                with closing(self.engine.generate(self.ids, self.max_new, {}, cancel)) as gen:
                    for token in gen:
                        if token is None:
                            continue
                        tokens.append(token)
                        if on_token is not None:
                            on_token(token)
                        if stop_after is not None and len(tokens) == stop_after:
                            cancel.set()
                        if cancel.is_set():
                            break
                done = self._verified_done()
            except Exception as fault:
                # Any post-claim fault remains uncertain. Even closing the
                # Python generator, EOF or a flushed STOP cannot release it.
                error = type(fault).__name__
            except BaseException:
                self.path.admission.complete(self.admitted, physical_finished=False,
                                             success=False, uncertain=True)
                raise
            cancelled = done is not None and (cancel.is_set() or done.finish == "cancel")
            # This reports only fixture completion to the offline coordinator.
            # Do not use this class or outcome as physical native evidence.
            report = self.path.admission.complete(
                self.admitted, physical_finished=done is not None,
                success=done is not None and not cancelled,
                uncertain=done is None, cancelled=cancelled)
            return ScriptedOutcome(tuple(tokens), done, report, error)
        finally:
            self._owner.release()
