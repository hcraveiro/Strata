"""Exact, explicitly invoked serial Q4-Lite native dispatch.

The existing native owner supplies the real resident process, captured pipes,
and pump. No new process or legacy generate path is used. The reviewed wire
dialect has untagged DONE. Engines advertising mlr_fence_v1 must acknowledge
a unique barrier on the serial command loop after DONE before reuse. Older
engines remain first-turn-only. Executable/configuration are trusted inputs.

A valid DONE is request-terminal evidence for this subset, not process exit or
GPU release. No Service or HTTP path selects this backend yet.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import queue
import threading
import time
import uuid

from .lifecycle import Result, ResultCode
from .lifecycle_adapter import AdmittedAttempt


class NativeRequestUncertain(RuntimeError):
    pass


@dataclass(frozen=True)
class NativeDone:
    admitted: AdmittedAttempt
    scope_identity: str
    job_scope_id: str
    generated: int
    prompt_tokens: int
    finish: str
    stop_flushed: bool
    reused: int = 0
    boundary_nonce: str | None = None


@dataclass(frozen=True)
class NativeRequestOutcome:
    admitted: AdmittedAttempt
    tokens: tuple[int, ...]
    done: NativeDone | None
    report: Result
    error: str | None


def _dialect(engine):
    """Select a trusted advertised wire dialect, never infer from a model name."""
    unified = getattr(engine, "_mlr_unified_v1", False) is True
    standalone = engine.info.get("engine") == "strata-q4-lite-serve-0"
    if unified:
        version = engine.info.get("engine")
        if (standalone or getattr(engine, "_mlr_fence_v1", False) is not True
                or type(version) is not str or not version):
            return None
        return "unified"
    return "standalone" if standalone else None


class _OwnedRequest:
    """One bounded exchange under the backend and native owner locks."""

    def __init__(self, coordinator, scope, admitted, ids, max_new, deadline, timeout):
        self.coordinator, self.scope, self.admitted = coordinator, scope, admitted
        self.ids, self.max_new, self.deadline = ids, max_new, deadline
        self.local_end = time.monotonic() + timeout
        self.owner = scope.owner
        self.scope_id, self.job_scope_id = scope.identity, scope.job_scope_id
        self.engine = self.owner.resource
        self.proc, self.job = scope.root, scope.job
        self.stdin, self.stdout = self.owner._stdin, self.owner._stdout
        self.lines = self.owner._lines
        self.reader = self.owner._reader
        self.tokens = []
        self.resume = 0
        self.resume_seen = False
        self.reused_seen = False
        self.unified = _dialect(self.engine) == "unified"
        self.saw_progress = False
        self.fence_capable = getattr(self.engine, "_mlr_fence_v1", False) is True
        self.previous_boundary = scope.reusable_boundary
        self.writer = None
        self.stop_flushed = False
        self.cancelled = False

    def _remaining(self):
        left = min(self.deadline - self.coordinator._clock(),
                   self.local_end - time.monotonic())
        if left <= 0:
            raise NativeRequestUncertain("native request deadline")
        return left

    def _check(self):
        # Also used inside the writer: do not acquire the owner lock here.
        o, e = self.owner, self.engine
        if (not o._ready or o._closed or o._fault is not None or o._eof.is_set()
                or self.scope.owner is not o or self.scope.job is not self.job
                or self.scope.root is not self.proc or self.scope.identity != self.scope_id
                or self.scope.job_scope_id != self.job_scope_id
                or o.job is not self.job or self.job.root is not self.proc
                or o.proc is not self.proc or o.resource is not e or e.proc is not self.proc
                or e._owned_start is not o or o.generation != self.admitted.generation
                or e.gen != self.admitted.generation or self.scope.generation != o.generation
                or o._stdin is not self.stdin or self.proc.stdin is not self.stdin
                or o._stdout is not self.stdout or self.proc.stdout is not self.stdout
                or o._lines is not self.lines or e.lines is not self.lines
                or o._reader is not self.reader or e.pump is not self.reader
                or not self.reader.is_alive() or self.proc.poll() is not None):
            raise NativeRequestUncertain("native request channel identity or health changed")
        self._remaining()

    def _cancelled(self):
        a = self.admitted.attempt
        return (a.ticket_id, a.execution_id) in self.coordinator.pending_cancellations()

    def _write(self, command, *, gen=False):
        self._check()
        o = self.owner
        if o._writer is not None and o._writer.is_alive():
            raise NativeRequestUncertain("native writer still owned")
        done = threading.Event()
        errors = []

        def write():
            try:
                self._check()
                if gen and not self.lines.empty():
                    raise NativeRequestUncertain("output before GEN")
                offset = 0
                while offset < len(command):
                    self._check()
                    count = self.stdin.write(command[offset:])
                    if type(count) is not int or not 0 < count <= len(command) - offset:
                        raise OSError("incomplete native pipe write")
                    offset += count
                self._check()
                self.stdin.flush()
                self._check()
            except BaseException as fault:
                errors.append(type(fault).__name__)
            finally:
                done.set()

        self.writer = threading.Thread(target=write, name="mlr-owned-native-request-write",
                                       daemon=False)
        o._writer = self.writer
        self._check()
        self.writer.start()
        if not done.wait(self._remaining()):
            raise NativeRequestUncertain("native write deadline")
        self.writer.join(self._remaining())
        if self.writer.is_alive() or errors:
            raise NativeRequestUncertain("native write or flush failed")
        self._check()

    @staticmethod
    def _uint(word):
        if not word.isascii() or not word.isdigit() or len(word) > 18:
            raise NativeRequestUncertain("invalid native integer")
        return int(word)

    @staticmethod
    def _number(word):
        try:
            value = float(word)
        except (ValueError, OverflowError) as fault:
            raise NativeRequestUncertain("invalid native statistic") from fault
        if not math.isfinite(value) or value < 0:
            raise NativeRequestUncertain("invalid native statistic")
        return value

    def _telemetry(self, fields):
        kind = fields[0]
        if kind == "INFO" and self.unified:
            # The unified serial loop reports online PCIe share calibration.
            if len(fields) != 2 or not fields[1].startswith("pcie_frac="):
                raise NativeRequestUncertain("unsupported unified INFO")
            value = self._number(fields[1].split("=", 1)[1])
            if value > 1:
                raise NativeRequestUncertain("invalid unified PCIe share")
            self.engine._update_info(" ".join(fields))
            return
        if kind != "RESUME":
            self.saw_progress = True
        if kind == "RESUME":
            if (not self.fence_capable or self.resume_seen or self.saw_progress
                    or self.tokens or len(fields) != 2
                    or (not self.unified and self.previous_boundary is None)):
                raise NativeRequestUncertain("unexpected native RESUME")
            self.resume = self._uint(fields[1])
            self.resume_seen = True
            # Unified may restore a persistent checkpoint covering the full prompt.
            upper_ok = self.resume <= len(self.ids) if self.unified else self.resume < len(self.ids)
            if not (0 if self.unified else 1) <= self.resume or not upper_ok:
                raise NativeRequestUncertain("invalid native RESUME")
        elif kind == "REUSED" and self.unified:
            if (not self.resume_seen or self.reused_seen or self.tokens or len(fields) != 2
                    or self._uint(fields[1]) != self.resume):
                raise NativeRequestUncertain("inconsistent unified REUSED")
            self.reused_seen = True
        elif kind == "PP":
            # Q4-Lite emits PP done total ms tok/s.
            if ((self.unified and (not self.resume_seen or self.reused_seen))
                    or len(fields) != 5 or self._uint(fields[2]) != len(self.ids)
                    or not self.resume <= self._uint(fields[1]) <= len(self.ids)):
                raise NativeRequestUncertain("invalid native progress")
            self._number(fields[3])
            self._number(fields[4])
        elif kind in ("STAT", "SPEC"):
            if not 2 <= len(fields) <= 64:
                raise NativeRequestUncertain("invalid native telemetry")
            seen = set()
            for item in fields[1:]:
                key, sep, value = item.partition("=")
                if (not sep or not key or not key.isascii() or not key.replace("_", "").isalnum()
                        or key in seen):
                    raise NativeRequestUncertain("invalid native telemetry")
                seen.add(key)
                self._number(value)
        elif kind == "SPEC2":
            if len(fields) != 2 or not fields[1].startswith("depth="):
                raise NativeRequestUncertain("invalid native depth telemetry")
            pairs = fields[1][6:].split(",")
            if not 1 <= len(pairs) <= 64:
                raise NativeRequestUncertain("invalid native depth telemetry")
            for pair in pairs:
                accepted, sep, offered = pair.partition("/")
                if not sep or self._uint(accepted) > self._uint(offered):
                    raise NativeRequestUncertain("invalid native depth telemetry")
        else:
            # Unknown dialect, malformed line, ERR or EOF is never a terminal receipt.
            raise NativeRequestUncertain("unsupported native protocol line")

    def _done(self, line, fields):
        # Standalone has 11 fields. Unified has 16 positional fields,
        # optionally 5 lookup-chain counters, then exactly two named fields.
        if (len(fields) not in (18, 23) if self.unified else len(fields) != 11):
            raise NativeRequestUncertain("invalid native DONE shape")
        generated, prompt = self._uint(fields[1]), self._uint(fields[2])
        self._number(fields[3])
        self._number(fields[4])
        finish = fields[5]
        accepted, offered, reused, hits, lookups = map(self._uint, fields[6:11])
        if self.unified:
            self._uint(fields[11])
            self._uint(fields[12])
            self._number(fields[13])
            read = self._uint(fields[14])
            self._uint(fields[15])
            if (not self.resume_seen or not self.reused_seen or read > prompt - reused
                    or (finish != "cancel" and read != prompt - reused)):
                raise NativeRequestUncertain("inconsistent unified prompt accounting")
            if len(fields) == 23:
                chain_ok, chain_offered, suffix_ok, suffix_offered, windows = map(self._uint, fields[16:21])
                if chain_ok > chain_offered or suffix_ok > suffix_offered:
                    raise NativeRequestUncertain("invalid unified lookup accounting")
            for word, key in zip(fields[-2:], ("chunk", "experts_streamed")):
                if not word.startswith(key + "="):
                    raise NativeRequestUncertain("invalid unified DONE telemetry")
                self._uint(word.split("=", 1)[1])
        if (generated != len(self.tokens) or prompt != len(self.ids)
                or finish not in ("stop", "length", "cancel")
                or (finish == "length" and generated != self.max_new)
                or (finish == "stop" and generated == 0)
                or (finish == "cancel" and not self.stop_flushed)
                or accepted > offered or accepted > generated or reused != self.resume or hits > lookups):
            raise NativeRequestUncertain("inconsistent native DONE")
        self.engine._parse_done(line)
        last = self.engine.last
        if (last.get("generated") != generated or last.get("prompt_tokens") != prompt
                or last.get("finish") != finish):
            raise NativeRequestUncertain("native DONE parser disagreement")
        self._check()
        if not self.lines.empty():
            raise NativeRequestUncertain("extra output after native DONE")
        nonce = self._fence() if self.fence_capable else None
        return NativeDone(self.admitted, self.scope_id, self.job_scope_id,
                          generated, prompt, finish, self.stop_flushed, reused, nonce)

    def _fence(self):
        # The trusted Q4-Lite main command loop handles this only after GEN
        # returns. Input STOPs sent before the fence have already been read.
        # No STOP is sent after DONE, including while awaiting this receipt.
        nonce = uuid.uuid4().hex
        self._write(f"MLR_FENCE {nonce}\n")
        while True:
            self._check()
            try:
                line = self.lines.get(timeout=min(0.05, self._remaining()))
            except queue.Empty:
                continue
            self._check()
            if line != f"MLR_FENCED {nonce}\n" or not self.lines.empty():
                raise NativeRequestUncertain("invalid native fence receipt")
            return nonce

    def run(self):
        self._check()
        if not self.lines.empty():
            raise NativeRequestUncertain("stale output before GEN")
        self.engine.last = {}
        # Explicit greedy text only. Never use legacy generation/control.
        self._write(f"GEN {self.max_new} {','.join(map(str, self.ids))}\n", gen=True)
        while True:
            self._check()
            if self._cancelled():
                self.cancelled = True
                if not self.stop_flushed:
                    self._write("STOP\n")
                    self.stop_flushed = True
            try:
                line = self.lines.get(timeout=min(0.05, self._remaining()))
            except queue.Empty:
                continue
            self._check()
            if type(line) is not str or not line.endswith("\n"):
                raise NativeRequestUncertain("native EOF or malformed line")
            fields = line.split()
            if not fields:
                raise NativeRequestUncertain("empty native line")
            if fields[0] == "T":
                if ((self.unified and not self.reused_seen)
                        or len(fields) != 2 or len(self.tokens) >= self.max_new):
                    raise NativeRequestUncertain("invalid native token line")
                token = self._uint(fields[1])
                if token > 2**31 - 1:
                    raise NativeRequestUncertain("native token out of range")
                self.tokens.append(token)
            elif fields[0] == "DONE":
                receipt = self._done(line, fields)
                self.cancelled = self.cancelled or self._cancelled() or receipt.finish == "cancel"
                return receipt
            else:
                self._telemetry(fields)


def _run_owned_request(backend, coordinator, admitted, *, ids, max_new, timeout):
    """Called only by NativeEffectBackend while holding its exclusive lock."""
    if type(admitted) is not AdmittedAttempt:
        raise TypeError("exact admitted native attempt required")
    if (type(ids) is not tuple or not 0 < len(ids) <= 524288
            or any(type(t) is not int or not 0 <= t <= 2**31 - 1 for t in ids)
            or type(max_new) is not int or not 0 < max_new <= 65536
            or type(timeout) not in (int, float) or not math.isfinite(timeout)
            or not 0 < timeout <= 3600):
        raise ValueError("invalid bounded native request")
    if coordinator.limits.max_in_flight != 1:
        raise ValueError("single in-flight native request required")
    scope = backend._scopes.get("engine")
    # Claim only via the original bound coordinator. On refusal, do not
    # report completion for an invocation that might belong to another caller.
    a = admitted.attempt
    if backend._request_caller is not None:
        raise NativeRequestUncertain("previous native caller not drained")
    claim, token = coordinator.begin_native_inference(
        a.ticket_id, execution_id=a.execution_id, generation=admitted.generation)
    if claim.code is not ResultCode.OK:
        return NativeRequestOutcome(admitted, (), None, claim, "invocation refused")

    def complete(*, physical, success=False, uncertain=False, cancelled=False):
        return coordinator.complete_ticket(a.ticket_id, execution_id=a.execution_id,
                                           generation=admitted.generation,
                                           physical_finished=physical, success=success,
                                           uncertain=uncertain, cancelled=cancelled)

    exchange = owner = None
    receipt = error = None
    cancelled = False
    physical = False
    try:
        try:
            if (scope is None or scope.generation != admitted.generation
                    or scope.teardown_verified or not backend._same_scope(scope)):
                raise NativeRequestUncertain("native effect scope mismatch")
            owner = scope.owner
            with owner._lock:
                if not owner.snapshot()["ready"]:
                    raise NativeRequestUncertain("native owner is not ready")
                engine = owner.resource
                if (a.ticket_id, a.execution_id) in coordinator.pending_cancellations():
                    physical, cancelled = True, True
                    error = "cancelled before GEN"
                elif ((scope.inference_used and
                       (scope.reusable_boundary is None or getattr(engine, "_mlr_fence_v1", False) is not True))
                      or _dialect(engine) is None
                      or not engine.can_stop or engine.batch or engine.dsv41_multi
                      or len(ids) + max_new >= engine.max_context):
                    # The exact claim is ours and no GEN was sent for it.
                    physical = True
                    error = "native subset or first-turn limit"
                else:
                    scope.inference_used = True
                    exchange = _OwnedRequest(coordinator, scope, admitted, ids, max_new,
                                             claim.invocation_deadline, timeout)
                    scope.reusable_boundary = None
                    receipt = exchange.run()
                    if not backend._same_scope(scope):
                        raise NativeRequestUncertain("native job scope changed before completion")
                    exchange._check()
                    physical, cancelled = True, exchange.cancelled
        except BaseException as fault:
            # Keep the original root, pump and any blocked writer owned.
            # No implicit kill, replay or terminal inference from cleanup.
            if owner is not None:
                with owner._lock:
                    owner._ready = False
            receipt, physical = None, False
            error = type(fault).__name__
            if not isinstance(fault, Exception):
                complete(physical=False, uncertain=True)
                raise
        report = complete(physical=physical, success=receipt is not None and not cancelled,
                          uncertain=not physical, cancelled=physical and cancelled)
        if physical and receipt is not None and report.code is ResultCode.OK:
            scope.reusable_boundary = receipt.boundary_nonce
        return NativeRequestOutcome(admitted, tuple(exchange.tokens) if exchange else (),
                                    receipt, report, error)
    finally:
        # Keep the local accounting latch when a pipe write/flush is still
        # blocked. The backend can drain it later, without completing work.
        writer = exchange.writer if exchange is not None else None
        if writer is not None and writer.is_alive():
            backend._request_caller = (token, writer)
        else:
            if writer is not None and writer.ident is not None:
                writer.join(0)
            coordinator.end_native_inference(token)
