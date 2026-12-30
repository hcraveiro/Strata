"""Inactive HTTP request path for MLR transport qualification.

Call only from an already parsed HTTP handler. This module creates no listener,
worker, production flag or native backend. The caller owns authentication,
header deadlines, the bounded transition driver and the strict lifecycle path.
Only fixed-length JSON is qualified here; reject other framing before reading.
The byte budget accounts for transport-owned input and a configured working
allowance, not measured Python heap, tokenizer or native memory.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import select
import socket
import sys
import threading
import time
from typing import TYPE_CHECKING
from uuid import uuid4

from .lifecycle_wait import WaitStatus, queue_deadline, wait_for_admission

if TYPE_CHECKING:
    from .lifecycle_adapter import AdmittedAttempt


ROUTES = {"/v1/chat/completions": "chat", "/v1/completions": "completions",
          "/v1/responses": "responses", "/v1/messages": "anthropic"}


class IngressBudget:
    """One atomic count/byte reservation, released by its original owner."""

    def __init__(self, *, max_requests: int, max_bytes: int):
        if any(type(n) is not int or n <= 0 for n in (max_requests, max_bytes)):
            raise ValueError("positive integer ingress limits required")
        self.max_requests, self.max_bytes = max_requests, max_bytes
        self._lock = threading.Lock()
        self._charges: dict[object, int] = {}
        self._bytes = 0

    def reserve(self, size: int) -> object | None:
        if type(size) is not int or size <= 0:
            raise ValueError("positive integer reservation required")
        with self._lock:
            if len(self._charges) >= self.max_requests or self._bytes + size > self.max_bytes:
                return None
            token = object()
            self._charges[token] = size
            self._bytes += size
            return token

    def release(self, token: object) -> None:
        with self._lock:
            self._bytes -= self._charges.pop(token)

    def snapshot(self) -> tuple[int, int]:
        with self._lock:
            return len(self._charges), self._bytes


@dataclass(frozen=True)
class InferenceReply:
    """Trusted, synchronous fake backend receipt and protocol-specific body.

    The backend must not retain transport-owned payloads after returning, and
    must independently bound its own output, memory, execution and I/O. It may
    not write to the socket. This is not a native termination verifier.
    """
    admitted: AdmittedAttempt
    physical_finished: bool
    success: bool
    body: bytes


class HttpFailure(Exception):
    def __init__(self, status: int, code: str):
        super().__init__(code)
        self.status, self.code = status, code


class Wire:
    def __init__(self, handler, deadline, clock, stall):
        self.handler, self.deadline, self.clock, self.stall = handler, deadline, clock, stall
        self.started = self.streaming = self.headers_complete = False
        handler.close_connection = True

    def bound(self, deadline=None):
        left = (self.deadline if deadline is None else deadline) - self.clock()
        if left <= 0:
            raise TimeoutError("HTTP deadline expired")
        self.handler.connection.settimeout(min(left, self.stall))

    def disconnected(self):
        sock = self.handler.connection
        try:
            readable, _, _ = select.select([sock], [], [], 0)
            if not readable:
                return False
            return sock.recv(1, socket.MSG_PEEK) == b""
        except (ConnectionError, OSError, ValueError):
            return True

    def headers(self, status, content_type, *, size=None, streaming=False, deadline=None):
        self.bound(deadline)
        # Never try a second status line after any attempted header write.
        self.started, self.streaming = True, streaming
        h = self.handler
        h.protocol_version = "HTTP/1.1"
        h.send_response(status)
        h.send_header("Content-Type", content_type)
        h.send_header("Connection", "close")
        if streaming:
            h.send_header("Cache-Control", "no-cache")
            h.send_header("X-Accel-Buffering", "no")
            h.send_header("Transfer-Encoding", "chunked")
        else:
            h.send_header("Content-Length", str(size))
        h.end_headers()
        self.headers_complete = True

    def write(self, data, deadline=None):
        if not data:
            return
        self.bound(deadline)
        if self.streaming:
            data = ("%x\r\n" % len(data)).encode("ascii") + data + b"\r\n"
        self.handler.connection.sendall(data)

    def finish(self, deadline=None):
        if self.streaming:
            self.bound(deadline)
            self.handler.connection.sendall(b"0\r\n\r\n")

    def error(self, protocol, failure):
        # The request deadline never extends for inference. Permit one short,
        # independently bounded attempt to report an already terminal error.
        deadline = self.clock() + self.stall
        kind = "rate_limit_error" if failure.status == 429 else (
            "invalid_request_error" if failure.status < 500 else "server_error")
        error = {"type": kind, "code": failure.code, "message": failure.code.replace("_", " ")}
        payload = {"error": error}
        if protocol == "anthropic":
            error["type"] = {"server_error": "api_error", "invalid_request_error": "invalid_request_error"}.get(kind, kind)
            payload["type"] = "error"
        elif protocol == "responses":
            error["param"] = None
        if self.started:
            if not self.streaming or not self.headers_complete:
                return
            if protocol == "responses":
                # No response object has been created during the queue wait.
                payload = {"type": "error", "code": failure.code, "message": error["message"],
                           "param": None, "sequence_number": 0}
            frame = (b"event: error\n" if protocol not in ("chat", "completions") else b"") + b"data: " + json.dumps(payload).encode() + b"\n\n"
            if protocol in ("chat", "completions"):
                frame += b"data: [DONE]\n\n"
            self.write(frame, deadline)
            self.finish(deadline)
        else:
            body = json.dumps(payload).encode()
            self.headers(failure.status, "application/json", size=len(body), deadline=deadline)
            self.write(body, deadline)


def _body_size(handler, maximum):
    headers = handler.headers
    if headers.get_all("Transfer-Encoding"):
        raise HttpFailure(400, "unsupported_transfer_encoding")
    values = headers.get_all("Content-Length") or []
    if len(values) != 1 or not values[0].isascii() or not values[0].isdigit() or len(values[0]) > 10:
        raise HttpFailure(400, "invalid_content_length")
    size = int(values[0])
    if size > maximum:
        raise HttpFailure(413, "body_too_large")
    if not size:
        raise HttpFailure(400, "empty_body")
    return size


def _read_body(wire, size, stopping):
    # read1 returns after at most one underlying read, so slow trickles cannot
    # repeatedly restart a per-read timeout past the absolute deadline.
    data = bytearray()
    while len(data) < size:
        if stopping():
            raise HttpFailure(503, "server_draining")
        wire.bound()
        try:
            piece = wire.handler.rfile.read1(min(65536, size - len(data)))
        except TimeoutError as error:
            if wire.clock() >= wire.deadline:
                raise
            raise HttpFailure(408, "request_body_stalled") from error
        if not piece:
            raise ConnectionError("incomplete request body")
        data.extend(piece)
    wire.bound()
    return data


def _reject_json_constant(value):
    raise ValueError(f"non-standard JSON constant: {value}")


def _check_retained_json(payload, allowance):
    """Conservative shallow-size sum for retained JSON, not peak heap accounting."""
    remaining = allowance

    def visit(value, depth):
        nonlocal remaining
        remaining -= sys.getsizeof(value)
        if remaining < 0 or depth > 64:
            raise HttpFailure(413, "decoded_body_too_large")
        if isinstance(value, dict):
            for key, child in value.items():
                visit(key, depth + 1)
                visit(child, depth + 1)
        elif isinstance(value, list):
            for child in value:
                visit(child, depth + 1)

    visit(payload, 0)


def serve_request(handler, path, budget: IngressBudget, **kwargs):
    """Only the composed strict path is supported outside boundary tests."""
    from .lifecycle_transitions import LifecycleTransitions

    if type(path) is not LifecycleTransitions:
        raise TypeError("strict LifecycleTransitions required")
    return _serve_request(handler, path, budget, **kwargs)


def _serve_request(handler, path, budget: IngressBudget, *, authorized, offer_effects, infer,
                  stopping, timeout: float, max_body: int, working_allowance: int,
                  max_reply: int, clock=time.monotonic, stall: float = 0.25,
                  heartbeat_interval: float = 10.0, poll_interval: float = 0.1):
    """Serve one request using a strict LifecycleTransitions instance.

    The application must authenticate and reuse existing per-key policy via
    authorized, enforce header limits before entry, and provide nonblocking
    reservation handoff to an owned, bounded transition driver. All callbacks
    are trusted and must honor deadlines; no detached worker is created here.
    The synchronous fake infer callback returns exactly one terminal receipt.
    Real streaming generation and native dispatch are separate gates.
    """
    if any(type(n) is not int or n <= 0 for n in (max_body, working_allowance, max_reply)):
        raise ValueError("positive body, working and reply limits required")
    if any(type(n) not in (int, float) or not math.isfinite(n) or n <= 0
           for n in (stall, heartbeat_interval, poll_interval)) or stall > 1:
        raise ValueError("finite positive I/O intervals and bounded socket stall required")
    deadline = queue_deadline(clock=clock, timeout=timeout)
    wire = Wire(handler, deadline, clock, stall)
    protocol = ROUTES.get(handler.path.split("?", 1)[0])
    token = attempt = admitted = raw = payload = reply = None
    waiting_owned = invoked = completion_attempted = response_committed = terminal_proven = False
    failure = None
    admission = path.admission

    def stopped():
        return stopping() or wire.disconnected()

    def complete(*, physical_finished, success, uncertain=False, cancelled=False):
        nonlocal completion_attempted
        completion_attempted = True
        return admission.complete(admitted, physical_finished=physical_finished, success=success,
                                  uncertain=uncertain, cancelled=cancelled)

    try:
        if protocol is None:
            raise HttpFailure(404, "not_found")
        if authorized(handler) is not True:
            raise HttpFailure(401, "unauthorized")
        if stopping():
            raise HttpFailure(503, "server_draining")
        size = _body_size(handler, max_body)
        # Reserve raw input plus explicit working/response allowances before read.
        # The retained JSON estimate is checked below; transient decoder and
        # backend allocations are not measured by this transport budget.
        token = budget.reserve(size + working_allowance + max_reply)
        if token is None:
            raise HttpFailure(429, "admission_full")
        raw = _read_body(wire, size, stopping)
        try:
            payload = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
        except (ValueError, UnicodeError, RecursionError):
            raise HttpFailure(400, "invalid_json") from None
        if not isinstance(payload, dict) or type(payload.get("stream", False)) is not bool:
            raise HttpFailure(400, "invalid_request")
        _check_retained_json(payload, working_allowance)
        stream = payload.get("stream", False)
        raw = None
        if stopped():
            raise HttpFailure(503, "server_draining")
        wire.bound()
        ticket_id = uuid4().hex
        decision = admission.submit(ticket_id, size, deadline)
        status = decision.result.code.value
        candidate = decision.attempt
        if status not in ("ok", "pending"):
            if candidate is not None or decision.admitted is not None:
                raise HttpFailure(503, "invalid_admission")
            if clock() >= deadline:
                raise HttpFailure(429, "request_deadline")
            raise HttpFailure(429 if status == "full" else 503, "admission_refused")
        if candidate is None or candidate.ticket_id != ticket_id:
            raise HttpFailure(503, "invalid_admission")
        attempt = candidate
        # No authority may be inferred from a contradictory grant. Cancel only
        # a still-queued exact attempt, never another owner's admitted work.
        waiting_owned = True
        if status == "ok":
            grant = decision.admitted
            if (grant is None or grant.attempt != attempt
                    or type(grant.generation) is not int or grant.generation < 0):
                raise HttpFailure(503, "invalid_admission")
            admitted = grant
            waiting_owned = False
        elif decision.admitted is not None:
            raise HttpFailure(503, "invalid_admission")
        if decision.result.effects:
            offer_effects(decision.result)
        if stream:
            wire.headers(200, "text/event-stream; charset=utf-8", streaming=True)
        if admitted is None:
            # The waiter owns queued cancellation until it returns, including
            # exception paths. A lost grant is NOT assumed to be terminal.
            waiting_owned = False
            outcome = wait_for_admission(admission, attempt, deadline=deadline, clock=clock,
                                         cancelled=stopped, wait=time.sleep,
                                         heartbeat=wire.write if stream else None,
                                         heartbeat_interval=heartbeat_interval, poll_interval=poll_interval)
            if outcome.decision is not None:
                admitted = outcome.decision.admitted
            if outcome.status is not WaitStatus.ADMITTED:
                if outcome.status is WaitStatus.DEADLINE:
                    raise HttpFailure(429, "queue_wait_timeout")
                raise HttpFailure(503, "server_draining" if stopping() else "admission_cancelled")
        if admitted is None:
            raise HttpFailure(503, "missing_admission")
        if stopped():
            raise HttpFailure(503, "server_draining")
        wire.bound()
        # Last local check immediately before calling the synchronous fake
        # backend. Real native dispatch needs its own one-shot boundary.
        invoked = True
        reply = infer(protocol, payload, admitted, deadline, lambda: stopped() or clock() >= deadline)
        if (type(reply) is not InferenceReply or reply.admitted != admitted
                or type(reply.physical_finished) is not bool or type(reply.success) is not bool
                or not reply.physical_finished):
            complete(physical_finished=False, success=False, uncertain=True)
            raise HttpFailure(503, "uncertain_inference")
        receipt = complete(physical_finished=True, success=reply.success)
        if receipt.code.value != "ok":
            raise HttpFailure(503, "uncertain_inference")
        terminal_proven = True
        if not reply.success:
            raise HttpFailure(503, "inference_failed")
        if type(reply.body) is not bytes or not 0 < len(reply.body) <= max_reply:
            raise HttpFailure(502, "invalid_reply")
        if stopped():
            raise HttpFailure(503, "server_draining")
        wire.bound()
        if not stream:
            wire.headers(200, "application/json", size=len(reply.body))
        response_committed = True
        wire.write(reply.body)
        wire.finish()
    except HttpFailure as error:
        failure = error
    except TimeoutError:
        if invoked and not terminal_proven:
            failure = HttpFailure(503, "uncertain_inference")
        elif clock() < deadline:
            failure = HttpFailure(504 if invoked else 503,
                                  "response_write_stalled" if invoked else "transport_io_stalled")
        elif invoked:
            failure = HttpFailure(504, "request_deadline_after_inference")
        else:
            failure = HttpFailure(429, "request_deadline")
    except OSError:
        # No success frame or retry on a lost connection. A backend I/O error
        # does not prove that inference terminated.
        if invoked and not terminal_proven:
            failure = HttpFailure(503, "uncertain_inference")
    except Exception:
        failure = HttpFailure(503, "uncertain_inference" if invoked and not terminal_proven else "transport_failed")
    finally:
        try:
            if admitted is not None and not completion_attempted:
                # This caller knows whether its only synchronous callback was
                # entered. Once entered, an exception cannot prove completion.
                complete(physical_finished=not invoked, success=False,
                         uncertain=invoked, cancelled=not invoked)
            elif waiting_owned:
                admission.cancel_waiting(attempt)
        except Exception:
            # Never retry a failed terminal report or infer release from it.
            failure = HttpFailure(503, "terminal_reporting_failed")
        finally:
            raw = payload = reply = None
            if token is not None:
                budget.release(token)
    if failure is not None and not response_committed:
        try:
            if not wire.disconnected():
                wire.error(protocol, failure)
        except OSError:
            pass
