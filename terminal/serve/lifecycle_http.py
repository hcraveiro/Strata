"""Inactive HTTP request path for MLR transport qualification.

Call only from an already parsed HTTP handler. This module creates no listener,
worker, production flag or native backend. The caller owns authentication,
header deadlines, the bounded transition driver and the strict lifecycle path.
Fixed-length and strict chunked JSON are supported. The optional ingress
header guard is for inactive handler qualification, not a production listener.
The byte budget accounts for transport-owned input and a configured working
allowance, not measured Python heap, tokenizer or native memory.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import json
import math
import select
import socket
import sys
import threading
import time
from types import GeneratorType, SimpleNamespace
from typing import TYPE_CHECKING
from uuid import uuid4

from .lifecycle_wait import SSE_KEEPALIVE, WaitStatus, queue_deadline, wait_for_admission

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

    def grow(self, token: object, size: int) -> bool:
        """Reserve announced chunk bytes before reading them, atomically."""
        if type(size) is not int or size <= 0:
            raise ValueError("positive integer growth required")
        with self._lock:
            current = self._charges[token]
            if self._bytes + size > self.max_bytes:
                return False
            self._charges[token] = current + size
            self._bytes += size
            return True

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


@dataclass(frozen=True)
class StreamEnd:
    """Trusted terminal receipt for the exact admitted attempt, not native evidence."""

    admitted: AdmittedAttempt
    physical_finished: bool
    success: bool
    done: dict


@dataclass(frozen=True)
class StreamSource:
    """Prepared metadata and one owned generator: Event, None (ping), StreamEnd.

    The final receipt must be the last item; exhaustion or close alone is not
    completion evidence. The producer owns its I/O, allocation and time bounds.
    There is no Service.run call, native dispatch or request preparation here.
    """

    model: str
    prompt_tokens: int
    names: dict
    events: GeneratorType


class HttpFailure(Exception):
    def __init__(self, status: int, code: str):
        super().__init__(code)
        self.status, self.code = status, code


class Wire:
    def __init__(self, handler, deadline, clock, stall, chunk_writer=None):
        self.handler, self.deadline, self.clock, self.stall = handler, deadline, clock, stall
        self.chunk_writer = chunk_writer
        self.writer = None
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
        if not hasattr(h, "_cors"):
            h.send_header("Connection", "close")
        if streaming:
            h.send_header("Cache-Control", "no-cache")
            h.send_header("X-Accel-Buffering", "no")
            h.send_header("Transfer-Encoding", "chunked")
        else:
            h.send_header("Content-Length", str(size))
        if hasattr(h, "_cors"):
            h._cors()
        h.end_headers()
        if streaming and self.chunk_writer is not None:
            self.writer = self.chunk_writer(h.wfile)
        self.headers_complete = True

    def write(self, data, deadline=None):
        if not data:
            return
        self.bound(deadline)
        if self.writer is not None:
            if self.writer.write(data) != len(data):
                raise ConnectionError("incomplete stream write")
            self.writer.flush()
            return
        if self.streaming:
            data = ("%x\r\n" % len(data)).encode("ascii") + data + b"\r\n"
        self.handler.connection.sendall(data)

    def finish(self, deadline=None):
        if self.streaming:
            self.bound(deadline)
            if self.writer is not None:
                self.writer.finish()
            else:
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


class IncrementalStream:
    """Reuse real protocol assemblers over an already-admitted fake event source.

    Count serialized output cumulatively, not measured Python heap. The
    Responses assembler retains output; the producer and assembler still need
    independent peak-memory bounds before any production integration.
    """

    def __init__(self, wire, protocol, payload, maximum, stopped):
        self.wire, self.protocol, self.payload = wire, protocol, payload
        self.maximum, self.stopped = maximum, stopped
        self.sent = 0
        self.asm = None
        self.created = self.terminal_started = self.write_failed = False

    def check(self):
        if self.stopped():
            raise HttpFailure(503, "admission_cancelled")
        self.wire.bound()

    @staticmethod
    def frame(item, event=None):
        prefix = b"" if event is None else f"event: {event}\n".encode()
        return prefix + b"data: " + json.dumps(item, ensure_ascii=False, allow_nan=False).encode() + b"\n\n"

    def emit(self, frame, *, terminal=False, created=False):
        self.check()
        if self.sent + len(frame) > self.maximum:
            raise HttpFailure(502, "reply_too_large")
        if terminal:
            # Never attempt another terminal frame after an attempted write.
            self.terminal_started = True
        try:
            self.wire.write(frame)
        except OSError:
            self.write_failed = True
            raise
        self.sent += len(frame)
        if created:
            self.created = True

    def emit_terminal(self, frames):
        # Check the whole terminal group before publishing any success marker.
        # A partial network write can still fail: never send a second terminal.
        if not frames or self.sent + sum(map(len, frames)) > self.maximum:
            raise HttpFailure(502, "reply_too_large")
        for frame in frames:
            self.emit(frame, terminal=True)

    def _checked_events(self, events, accept_end):
        from .frontend import Event, ToolCall

        while True:
            self.check()
            try:
                item = next(events)
            except StopIteration:
                raise HttpFailure(503, "missing_stream_receipt") from None
            if type(item) is StreamEnd:
                # Exhaust the owned generator before accepting its receipt:
                # no second end, trailing output or failing producer cleanup.
                self.check()
                try:
                    next(events)
                except StopIteration:
                    pass
                else:
                    raise HttpFailure(503, "trailing_stream_event")
                done = accept_end(item)
                self.check()
                yield "done", done
                return
            self.check()
            if item is None:
                yield "ping", None
            elif (type(item) is Event and type(item.text) is str
                  and item.kind in ("reasoning", "content", "tool_start", "tool_args", "tool_call")
                  and (item.kind in ("reasoning", "content") or type(item.call) is ToolCall)):
                yield "event", item
            else:
                raise HttpFailure(502, "invalid_stream_event")

    def run(self, source, accept_end):
        if type(source) is not StreamSource or type(source.events) is not GeneratorType:
            raise HttpFailure(502, "invalid_stream_source")
        with closing(source.events):
            from . import responses
            from .server import anthropic_events, openai_chunks

            if (type(source.model) is not str or not source.model
                    or type(source.prompt_tokens) is not int or not 0 < source.prompt_tokens <= sys.maxsize
                    or type(source.names) is not dict):
                raise HttpFailure(502, "invalid_stream_source")
            with closing(self._checked_events(source.events, accept_end)) as run:
                # These existing assemblers only consume prepared events here.
                # No actual Service, engine, load, or secondary admission exists.
                svc = SimpleNamespace(engine=None, model_for=lambda req: source.model,
                                      run=lambda *a, **k: run)
                ids = range(source.prompt_tokens)
                cancel = threading.Event()
                if self.protocol == "chat":
                    options = self.payload.get("stream_options")
                    split_usage = isinstance(options, dict) and bool(options.get("include_usage"))
                    terminal_frames = []
                    with closing(openai_chunks(svc, {}, ids, False, None, 0, cancel, run=run)) as chunks:
                        for chunk in chunks:
                            if chunk is None:
                                self.emit(SSE_KEEPALIVE)
                                continue
                            terminal = any(c.get("finish_reason") is not None for c in chunk["choices"])
                            frames = [self.frame(chunk)]
                            if split_usage and chunk.get("usage") is not None:
                                frames = [self.frame({k: v for k, v in chunk.items() if k != "usage"}),
                                          self.frame({k: chunk[k] for k in ("id", "object", "created", "model")}
                                                     | {"choices": [], "usage": chunk["usage"]})]
                            if terminal:
                                terminal_frames.extend(frames)
                            else:
                                for frame in frames:
                                    self.emit(frame)
                    if not terminal_frames:
                        raise HttpFailure(503, "missing_stream_terminal")
                    self.emit_terminal(terminal_frames + [b"data: [DONE]\n\n"])
                elif self.protocol == "anthropic":
                    terminal_frames = []
                    with closing(anthropic_events(svc, {}, ids, False, None, 0, cancel)) as events:
                        for item in events:
                            if item is None:
                                self.emit(SSE_KEEPALIVE)
                            else:
                                name, event = item
                                frame = self.frame(event, name)
                                if name in ("message_delta", "message_stop"):
                                    terminal_frames.append(frame)
                                else:
                                    self.emit(frame)
                    if len(terminal_frames) != 2:
                        raise HttpFailure(503, "missing_stream_terminal")
                    self.emit_terminal(terminal_frames)
                else:
                    include = self.payload.get("include")
                    self.asm = responses.Assembler(self.payload, source.model, source.prompt_tokens, source.names,
                                                   isinstance(include, list) and "reasoning.encrypted_content" in include)
                    for event in self.asm.start():
                        self.emit(self.frame(event, event["type"]), created=event["type"] == "response.created")
                    for kind, item in run:
                        if kind == "ping":
                            self.emit(SSE_KEEPALIVE)
                        elif kind == "event":
                            for event in self.asm.feed(item):
                                self.emit(self.frame(event, event["type"]))
                        else:
                            frames = [self.frame(event, event["type"]) for event in self.asm.finish(item)]
                            self.emit_terminal(frames)
                self.wire.finish()

    def error(self, failure):
        if self.terminal_started or self.write_failed:
            return
        deadline = self.wire.clock() + self.wire.stall
        if not self.created:
            kind = "rate_limit_error" if failure.status == 429 else (
                "invalid_request_error" if failure.status < 500 else "server_error")
            error = {"type": kind, "code": failure.code,
                     "message": failure.code.replace("_", " ")}
            payload = {"error": error}
            if self.protocol == "anthropic":
                error["type"] = {"server_error": "api_error",
                                 "invalid_request_error": "invalid_request_error"}.get(kind, kind)
                payload["type"] = "error"
            elif self.protocol == "responses":
                payload = {"type": "error", "code": failure.code,
                           "message": error["message"], "param": None, "sequence_number": 0}
            frame = ((b"event: error\n" if self.protocol not in ("chat", "completions") else b"")
                     + b"data: " + json.dumps(payload).encode() + b"\n\n")
            if self.protocol in ("chat", "completions"):
                frame += b"data: [DONE]\n\n"
            if self.sent + len(frame) > self.maximum:
                return
            self.terminal_started = True
            self.wire.write(frame, deadline)
            self.wire.finish(deadline)
            return
        # A real response object already exists: use the same failed event
        # builder as the production Responses handler. Count it against the
        # same cumulative serialized-byte limit; close instead if it cannot fit.
        event = self.asm.failed(failure.code.replace("_", " "), "server_error")
        frame = self.frame(event, event["type"])
        if self.sent + len(frame) > self.maximum:
            return
        self.terminal_started = True
        self.wire.write(frame, deadline)
        self.wire.finish(deadline)


def _body_size(handler, maximum):
    headers = handler.headers
    encodings = headers.get_all("Transfer-Encoding") or []
    values = headers.get_all("Content-Length") or []
    if encodings:
        if values:
            raise HttpFailure(400, "ambiguous_body_framing")
        if len(encodings) != 1 or encodings[0].strip().lower() != "chunked":
            raise HttpFailure(400, "unsupported_transfer_encoding")
        return None
    if len(values) != 1 or not values[0].isascii() or not values[0].isdigit() or len(values[0]) > 10:
        raise HttpFailure(400, "invalid_content_length")
    size = int(values[0])
    if size > maximum:
        raise HttpFailure(413, "body_too_large")
    if not size:
        raise HttpFailure(400, "empty_body")
    return size


def _read_piece(wire, count, stopping):
    if stopping():
        raise HttpFailure(503, "server_draining")
    wire.bound()
    try:
        piece = wire.handler.rfile.read1(count)
    except TimeoutError as error:
        if wire.clock() >= wire.deadline:
            raise
        raise HttpFailure(408, "request_body_stalled") from error
    if not piece:
        raise HttpFailure(400, "incomplete_request_body")
    wire.bound()
    return piece


def _read_body(wire, size, stopping, data=None):
    # read1 returns after at most one underlying read, so slow trickles cannot
    # repeatedly restart a per-read timeout past the absolute deadline.
    if data is None:
        data = bytearray()
    target = len(data) + size
    while len(data) < target:
        data.extend(_read_piece(wire, min(65536, target - len(data)), stopping))
    return data


def _read_chunked(wire, maximum, stopping, budget, token):
    """Strict HTTP/1.1 chunked subset, with bounded framing and exact charges.

    Extensions and nonempty trailers are deliberately unsupported here. No
    partial body is returned on expiry. Charge each announced chunk before
    reading payload bytes, and never allocate based on an unbounded size line.
    """
    data = bytearray()
    for _ in range(4096):
        line = bytearray()
        while not line.endswith(b"\n"):
            if len(line) >= 18:  # at most sixteen hexadecimal digits + CRLF
                raise HttpFailure(400, "invalid_chunk_size")
            line.extend(_read_piece(wire, 1, stopping))
        digits = line[:-2]
        if (not line.endswith(b"\r\n") or not digits
                or any(c not in b"0123456789abcdefABCDEF" for c in digits)):
            raise HttpFailure(400, "invalid_chunk_size")
        size = int(digits, 16)
        if size == 0:
            if _read_body(wire, 2, stopping) != b"\r\n":
                raise HttpFailure(400, "unsupported_chunk_trailers")
            if not data:
                raise HttpFailure(400, "empty_body")
            return data
        if len(data) + size > maximum:
            raise HttpFailure(413, "body_too_large")
        if not budget.grow(token, size):
            raise HttpFailure(429, "admission_full")
        _read_body(wire, size, stopping, data)
        if _read_body(wire, 2, stopping) != b"\r\n":
            raise HttpFailure(400, "invalid_chunk_terminator")
    raise HttpFailure(400, "too_many_chunks")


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
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child, depth + 1)

    visit(payload, 0)
    return allowance - remaining


class HeaderLimitExceeded(OSError):
    pass


class HeaderReader:
    """Bound the standard handler parser's readline calls, without reparsing HTTP.

    This is a byte/deadline guard, not a connection manager. The caller must
    cap accepted connections/workers before constructing the handler. Read-ahead
    inside the buffered socket and kernel buffers are outside this count.
    """

    def __init__(self, raw, connection, *, deadline, clock, stall, maximum):
        self.raw, self.connection = raw, connection
        self.deadline, self.clock, self.stall = deadline, clock, stall
        self.remaining = maximum
        self.active = True

    def readline(self, size=-1):
        if not self.active:
            return self.raw.readline(size)
        line = bytearray()
        while size < 0 or len(line) < size:
            left = self.deadline - self.clock()
            if left <= 0:
                raise TimeoutError("header deadline expired")
            if self.remaining <= 0:
                raise HeaderLimitExceeded("header byte limit exceeded")
            self.connection.settimeout(min(left, self.stall))
            piece = self.raw.read1(1)
            if not piece:
                break
            if self.clock() >= self.deadline:
                raise TimeoutError("header deadline expired")
            self.remaining -= 1
            line.extend(piece)
            if piece == b"\n":
                break
        return bytes(line)

    def __getattr__(self, name):
        return getattr(self.raw, name)


def guarded_handler(base, *, timeout, max_header_bytes, stall=0.25, clock=time.monotonic):
    """Inactive test-harness subclass of the existing HTTP handler.

    Reuse its request parser; never start a server here. The captured deadline
    is handed unchanged to serve_request. Limit one request per connection.
    Rejected or incomplete headers close without reading an untrusted body.
    """
    if type(max_header_bytes) is not int or max_header_bytes <= 0:
        raise ValueError("positive header byte limit required")
    if type(stall) not in (int, float) or not math.isfinite(stall) or not 0 < stall <= 1:
        raise ValueError("bounded header stall required")

    class Guarded(base):
        def handle_one_request(self):
            self.ingress_deadline = queue_deadline(clock=clock, timeout=timeout)
            original = self.rfile
            self.rfile = HeaderReader(original, self.connection, deadline=self.ingress_deadline,
                                      clock=clock, stall=stall, maximum=max_header_bytes)
            # The legacy handler's post-answer drain must not run after an
            # incomplete header or after this transport owns the body.
            self.body_read = True
            try:
                super().handle_one_request()
            except HeaderLimitExceeded:
                self.close_connection = True
            finally:
                self.rfile = original
                self.close_connection = True

        def parse_request(self):
            try:
                accepted = super().parse_request()
                if accepted and self.headers.get_all("Expect"):
                    self.send_error(417)
                    return False
                return accepted
            finally:
                self.rfile.active = False

        def handle_expect_100(self):
            # Do not solicit unreserved body bytes via an interim response.
            self.send_error(417)
            return False

    return Guarded


def serve_request(handler, path, budget: IngressBudget, **kwargs):
    """Only the composed strict path is supported outside boundary tests."""
    from .lifecycle_transitions import LifecycleTransitions

    if type(path) is not LifecycleTransitions:
        raise TypeError("strict LifecycleTransitions required")
    return _serve_request(handler, path, budget, **kwargs)


def serve_existing_request(handler, path, budget: IngressBudget, *, key_limits, **kwargs):
    """Inactive entry for a guarded existing handler; no listener or runtime switch.

    Reuse the handler's authentication, origin policy, canonical route mapping
    and chunk writer. Only the four supported inference routes are served here.
    The caller owns the guarded handler, worker bound and transition driver.
    """
    from .lifecycle_transitions import LifecycleTransitions
    from .server import KeyLimits, V1_V1_ALIASES, _ChunkedWriter

    if type(path) is not LifecycleTransitions:
        raise TypeError("strict LifecycleTransitions required")
    if key_limits is not None and type(key_limits) is not KeyLimits:
        raise TypeError("existing KeyLimits required")
    handler.body_read = True
    if not handler._authorized():
        return
    route = handler.path.split("?", 1)[0].rstrip("/")
    route = V1_V1_ALIASES.get(route, route)
    if (route.startswith("/v1/") or route == "/completion") and handler._foreign_page():
        return
    return serve_request(handler, path, budget, authorized=lambda h: True,
                         ingress_deadline=handler.ingress_deadline, chunk_writer=_ChunkedWriter,
                         route=route, key_limits=key_limits, **kwargs)


def _serve_request(handler, path, budget: IngressBudget, *, authorized, offer_effects, infer,
                  stopping, timeout: float, max_body: int, working_allowance: int,
                  max_reply: int, clock=time.monotonic, stall: float = 0.25,
                  heartbeat_interval: float = 10.0, poll_interval: float = 0.1,
                  ingress_deadline: float | None = None, chunk_writer=None,
                  route=None, key_limits=None, infer_stream=None, text_preparer=None):
    """Serve one request using a strict LifecycleTransitions instance.

    The application must authenticate via authorized, enforce header limits
    before entry, and provide nonblocking
    reservation handoff to an owned, bounded transition driver. All callbacks
    are trusted and must honor deadlines; no detached worker is created here.
    The synchronous fake infer callback returns exactly one terminal receipt.
    Optional infer_stream drives existing assemblers over a trusted, prepared
    fake event source. An explicit isolated text_preparer supplies PreparedText
    instead of the original payload to infer_stream. Native dispatch and full
    API parity remain separate gates.
    """
    if any(type(n) is not int or n <= 0 for n in (max_body, working_allowance, max_reply)):
        raise ValueError("positive body, working and reply limits required")
    if any(type(n) not in (int, float) or not math.isfinite(n) or n <= 0
           for n in (stall, heartbeat_interval, poll_interval)) or stall > 1:
        raise ValueError("finite positive I/O intervals and bounded socket stall required")
    deadline = queue_deadline(clock=clock, timeout=timeout) if ingress_deadline is None else ingress_deadline
    if type(deadline) not in (int, float) or not math.isfinite(deadline):
        raise ValueError("finite ingress deadline required")
    wire = Wire(handler, deadline, clock, stall, chunk_writer)
    protocol = ROUTES.get(handler.path.split("?", 1)[0] if route is None else route)
    token = attempt = admitted = raw = payload = reply = source = prepared = None
    waiting_owned = invoked = completion_attempted = response_committed = terminal_proven = False
    failure = None
    incremental = None
    incremental_started = False
    key_owned = False
    key = getattr(handler, "key_id", None)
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
        wire.bound()
        size = _body_size(handler, max_body)
        # Reserve raw input plus explicit working/response allowances before read.
        # The retained JSON estimate is checked below; transient decoder and
        # backend allocations are not measured by this transport budget.
        token = budget.reserve((size or 0) + working_allowance + max_reply)
        if token is None:
            raise HttpFailure(429, "admission_full")
        if size is None:
            raw = _read_chunked(wire, max_body, stopping, budget, token)
            size = len(raw)
        else:
            raw = _read_body(wire, size, stopping)
        try:
            payload = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
        except (ValueError, UnicodeError, RecursionError):
            raise HttpFailure(400, "invalid_json") from None
        if not isinstance(payload, dict) or type(payload.get("stream", False)) is not bool:
            raise HttpFailure(400, "invalid_request")
        _check_retained_json(payload, working_allowance)
        stream = payload.get("stream", False)
        if stream and infer_stream is not None:
            if protocol not in ("chat", "anthropic", "responses"):
                raise HttpFailure(400, "incremental_protocol_not_supported")
            # Structured validation, logprobs and MCP need the real prepared
            # request path; do not silently claim them in this offline subset.
            text = payload.get("text")
            fmt = text.get("format") if isinstance(text, dict) else None
            if (payload.get("response_format") is not None or payload.get("logprobs")
                    or payload.get("strata_mcp") or payload.get("return_progress")
                    or (fmt is not None and fmt != {"type": "text"})):
                raise HttpFailure(400, "incremental_option_not_supported")
        raw = None
        ticket_bytes = size
        if text_preparer is not None:
            from .lifecycle_prepare import TextPreparer
            if type(text_preparer) is not TextPreparer:
                raise TypeError("isolated TextPreparer required")
            if not stream or infer_stream is None:
                raise HttpFailure(400, "prepared_stream_required")

            def check_preparation():
                if stopped():
                    raise HttpFailure(503, "admission_cancelled")
                wire.bound()

            try:
                prepared = text_preparer.prepare(protocol, payload, check_preparation)
            except ValueError:
                raise HttpFailure(400, "invalid_prepared_request") from None
            check_preparation()
            # Charge both original JSON and retained prepared representation
            # within the already-reserved working allowance. Count shared
            # references conservatively; transient rendering is not measured.
            retained = _check_retained_json((payload, vars(prepared)),
                                            working_allowance - sys.getsizeof(prepared))
            ticket_bytes += retained + sys.getsizeof(prepared)
        if stopped():
            raise HttpFailure(503, "server_draining")
        wire.bound()
        # Reuse the existing key policy before submitting the only MLR ticket.
        # The key charge covers this HTTP request's wait and fake generation,
        # not native ownership: uncertain admitted work stays fenced by MLR.
        if key_limits is not None:
            next_beat = clock()
            while True:
                if stopped():
                    raise HttpFailure(503, "server_draining" if stopping() else "admission_cancelled")
                if clock() >= deadline:
                    raise HttpFailure(429, "queue_wait_timeout")
                if key_limits.try_acquire(key):
                    key_owned = True
                    break
                if stream:
                    if not wire.started:
                        wire.headers(200, "text/event-stream; charset=utf-8", streaming=True)
                    if clock() >= next_beat:
                        wire.write(SSE_KEEPALIVE)
                        next_beat = clock() + heartbeat_interval
                left = deadline - clock()
                if left > 0:
                    pause = min(poll_interval, left)
                    if stream:
                        pause = min(pause, max(0, next_beat - clock()))
                    time.sleep(pause)
            if stopped():
                raise HttpFailure(503, "server_draining" if stopping() else "admission_cancelled")
            wire.bound()
        ticket_id = uuid4().hex
        decision = admission.submit(ticket_id, ticket_bytes, deadline)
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
        if stream and not wire.started:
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
        # Last local check immediately before calling the trusted fake
        # backend. Real native dispatch needs its own one-shot boundary.
        invoked = True
        if stream and infer_stream is not None:
            incremental = IncrementalStream(wire, protocol, payload, max_reply, stopped)
            incremental_started = True

            def accept_end(end):
                nonlocal terminal_proven
                if (end.admitted != admitted or type(end.physical_finished) is not bool
                        or type(end.success) is not bool or not end.physical_finished):
                    raise HttpFailure(503, "uncertain_inference")
                done = end.done
                invalid = (type(done) is not dict or done.get("finish") not in ("stop", "length")
                           or type(done.get("completion_tokens")) is not int
                           or (type(done) is dict and done.get("completion_tokens", -1) < 0)
                           or (type(done) is dict and any(
                               type(done[key]) is not int or done[key] < 0
                               for key in ("prompt_tokens", "reused", "reasoning_tokens") if key in done)))
                mismatch = (prepared is not None and type(done) is dict and not invalid and (
                    done.get("prompt_tokens", len(prepared.ids)) != len(prepared.ids)
                    or done["completion_tokens"] > prepared.max_new
                    or done.get("reused", 0) > len(prepared.ids)
                    or done.get("reasoning_tokens", 0) > done["completion_tokens"]))
                if invalid or mismatch:
                    # Physical completion is known, but malformed output metadata
                    # must never be recorded as a successful inference receipt.
                    receipt = complete(physical_finished=True, success=False)
                    if receipt.code.value != "ok":
                        raise HttpFailure(503, "uncertain_inference")
                    terminal_proven = True
                    raise HttpFailure(502, "prepared_receipt_mismatch" if mismatch else "invalid_stream_receipt")
                receipt = complete(physical_finished=True, success=end.success)
                if receipt.code.value != "ok":
                    raise HttpFailure(503, "uncertain_inference")
                terminal_proven = True
                if not end.success:
                    raise HttpFailure(503, "inference_failed")
                return done

            source = infer_stream(protocol, prepared if prepared is not None else payload, admitted,
                                  deadline, lambda: stopped() or clock() >= deadline)
            if prepared is not None and type(source) is StreamSource:
                if (source.model != prepared.model or source.prompt_tokens != len(prepared.ids)
                        or source.names != prepared.names):
                    if type(source.events) is GeneratorType:
                        source.events.close()
                    raise HttpFailure(502, "prepared_metadata_mismatch")
            incremental.run(source, accept_end)
            response_committed = True
        else:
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
            try:
                if incremental is not None and failure is not None and not response_committed:
                    try:
                        if not wire.disconnected():
                            incremental.error(failure)
                    except (OSError, ValueError, TypeError, RecursionError):
                        pass
            finally:
                raw = payload = reply = incremental = None
                source = prepared = None
                try:
                    if key_owned:
                        key_limits.release(key)
                finally:
                    if token is not None:
                        budget.release(token)
    if failure is not None and not response_committed and not incremental_started:
        try:
            if not wire.disconnected():
                wire.error(protocol, failure)
        except OSError:
            pass
