"""Loopback HTTP qualification with fake inference; strict path tests separate."""

from dataclasses import dataclass
from enum import Enum
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from queue import Queue
import select
import socket
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from .lifecycle_http import (HeaderReader, IngressBudget, InferenceReply, StreamEnd, StreamSource,
                             guarded_handler, serve_request, serve_existing_request, _serve_request)


class Code(Enum):
    OK = "ok"
    PENDING = "pending"
    FULL = "full"
    CONFLICT = "conflict"
    REFUSED = "refused"


@dataclass(frozen=True)
class Attempt:
    ticket_id: str
    execution_id: str


@dataclass(frozen=True)
class Grant:
    attempt: Attempt
    generation: int = 1


def decision(code, attempt=None, admitted=None, effects=()):
    return SimpleNamespace(result=SimpleNamespace(code=code, effects=effects), attempt=attempt, admitted=admitted)


class FakeAdmission:
    """Test-only authority for socket behavior, not a coordinator substitute in production."""
    def __init__(self):
        self.ready = threading.Event()
        self.submitted = threading.Event()
        self.calls = []
        self.lock = threading.Lock()
        self.attempts = {}
        self.effects = ()

    def submit(self, ticket_id, size, deadline):
        attempt = Attempt(ticket_id, ticket_id + ":attempt")
        with self.lock:
            self.calls.append(("submit", attempt, size, deadline))
            self.attempts[attempt] = "queued"
            self.submitted.set()
            if self.ready.is_set():
                self.attempts[attempt] = "admitted"
                return decision(Code.OK, attempt, Grant(attempt))
            return decision(Code.PENDING, attempt, effects=self.effects)

    def poll_attempt(self, attempt):
        with self.lock:
            if self.attempts.get(attempt) != "queued":
                return decision(Code.CONFLICT)
            if self.ready.is_set():
                self.attempts[attempt] = "admitted"
                return decision(Code.OK, attempt, Grant(attempt))
            return decision(Code.PENDING, attempt)

    def cancel_waiting(self, attempt):
        with self.lock:
            self.calls.append(("cancel_waiting", attempt))
            if self.attempts.get(attempt) == "queued":
                self.attempts[attempt] = "cancelled"
                return SimpleNamespace(code=Code.OK)
            return SimpleNamespace(code=Code.CONFLICT)

    def cancel(self, attempt):
        with self.lock:
            self.calls.append(("cancel", attempt))
            return SimpleNamespace(code=Code.PENDING)

    def complete(self, grant, **kwargs):
        with self.lock:
            self.calls.append(("complete", grant, kwargs))
            if kwargs["physical_finished"]:
                self.attempts[grant.attempt] = "terminal"
            return SimpleNamespace(code=Code.OK)


class BoundedTestServer(ThreadingHTTPServer):
    """Test-only worker ownership; no unbounded thread creation before headers."""
    daemon_threads = False

    def __init__(self, address, handler, max_connections):
        self.slots = threading.BoundedSemaphore(max_connections)
        super().__init__(address, handler)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class SocketFixture:
    def __init__(self, path, *, strict=False, guard=None, existing=None, max_connections=4):
        self.path = path
        serve = serve_request if strict else _serve_request
        self.budget = IngressBudget(max_requests=2, max_bytes=100000)
        self.stop = threading.Event()
        self.finished = threading.Event()
        self.offer = Mock()
        self.infer = Mock(side_effect=self.reply)
        self.options = dict(timeout=1.5, max_body=4096, working_allowance=4096, max_reply=4096,
                            stall=0.15, heartbeat_interval=0.03, poll_interval=0.01)
        fixture = self
        if existing is None:
            base = BaseHTTPRequestHandler
        else:
            from .server import make_handler
            base = make_handler(existing)

        class Handler(base):
            def do_POST(self):
                try:
                    options = dict(fixture.options)
                    common = dict(offer_effects=fixture.offer, infer=fixture.infer,
                                  stopping=fixture.stop.is_set, **options)
                    if existing is not None:
                        serve_existing_request(self, fixture.path, fixture.budget,
                                               key_limits=existing.key_limits, **common)
                    else:
                        if guard is not None:
                            common["ingress_deadline"] = self.ingress_deadline
                        serve(self, fixture.path, fixture.budget,
                              authorized=lambda h: h.headers.get("Authorization") == "Bearer fixture",
                              **common)
                finally:
                    fixture.finished.set()

            def log_message(self, *args):
                pass

        if guard is not None:
            Handler = guarded_handler(Handler, **guard)
        self.server = BoundedTestServer(("127.0.0.1", 0), Handler, max_connections)
        # Let server_close join request workers instead of abandoning daemon threads.
        self.server.daemon_threads = False
        self.thread = threading.Thread(target=lambda: self.server.serve_forever(poll_interval=0.01))
        self.thread.start()
        self.clients = []

    @staticmethod
    def reply(protocol, payload, admitted, deadline, stopped):
        if payload.get("stream"):
            body = b'data: {"choices":[{"delta":{"content":"fixture"}}]}\n\ndata: [DONE]\n\n'
        else:
            body = b'{"choices":[{"message":{"content":"fixture"}}]}'
        return InferenceReply(admitted, True, True, body)

    def request(self, *, route="/v1/chat/completions", stream=False, auth=True, body=None, headers=None):
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        self.clients.append(conn)
        hdrs = {"Content-Type": "application/json"}
        if auth:
            hdrs["Authorization"] = "Bearer fixture"
        hdrs.update(headers or {})
        if body is None:
            body = json.dumps({"stream": stream}).encode()
        conn.request("POST", route, body=body, headers=hdrs)
        return conn

    def close(self):
        self.stop.set()
        for conn in self.clients:
            conn.close()
        self.server.shutdown()
        self.thread.join(3)
        self.server.server_close()
        if self.thread.is_alive():
            raise AssertionError("fixture server did not stop")


# Keep inter-byte delays shorter than the I/O stall, but leave enough margin
# before the absolute deadline that the client never deliberately writes
# into a closed connection. Read the framed response, not an extra TCP EOF.
TRICKLE_TIMEOUT = 0.6
TRICKLE_STALL = 0.3


class ObservedClock:
    """Capture the first server-side monotonic clock call for a single request."""
    def __init__(self):
        self.started = threading.Event()
        self.started_at = None

    def __call__(self):
        now = time.monotonic()
        if self.started_at is None:
            self.started_at = now
            self.started.set()
        return now


def send_trickle(test, sock, clock, byte):
    test.assertTrue(clock.started.wait(2), "server did not start its deadline")
    for offset in (0.15, 0.30, 0.45):
        left = clock.started_at + offset - time.monotonic()
        readable, _, _ = select.select([sock], [], [], max(0.0, left))
        test.assertFalse(readable, "connection ended before scheduled trickle byte")
        test.assertLess(time.monotonic(), clock.started_at + TRICKLE_TIMEOUT - 0.05,
                        "test client missed the safe write window")
        sock.sendall(byte)


class HttpSocketTests(unittest.TestCase):
    def setUp(self):
        self.admission = FakeAdmission()
        self.fixture = SocketFixture(SimpleNamespace(admission=self.admission))
        self.addCleanup(self.fixture.close)

    def read(self, **kw):
        response = self.fixture.request(**kw).getresponse()
        return response.status, response.read()

    def test_nonstream_success_exact_terminal_receipt(self):
        self.admission.ready.set()
        status, body = self.read()
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "fixture")
        self.assertEqual([x[0] for x in self.admission.calls], ["submit", "complete"])
        self.assertTrue(self.admission.calls[-1][2]["physical_finished"])
        self.assertTrue(self.fixture.finished.wait(2))
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))

    def test_stream_headers_and_heartbeat_before_admission(self):
        conn = self.fixture.request(stream=True)
        response = conn.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(response.getheader("Transfer-Encoding"), "chunked")
        self.assertEqual(response.readline(), b": keep-alive\n")
        self.assertEqual(response.readline(), b"\n")
        self.fixture.infer.assert_not_called()
        self.admission.ready.set()
        self.assertIn(b"data: [DONE]", response.read())
        self.fixture.infer.assert_called_once()

    def test_nonstream_wait_timeout_has_429_not_202(self):
        self.fixture.options["timeout"] = 0.12
        status, body = self.read()
        self.assertEqual(status, 429)
        self.assertIn(b"queue_wait_timeout", body)
        self.assertEqual([x[0] for x in self.admission.calls], ["submit", "cancel_waiting"])
        self.fixture.infer.assert_not_called()

    def test_stream_queue_timeout_is_error_not_success(self):
        self.fixture.options["timeout"] = 0.15
        status, body = self.read(stream=True)
        self.assertEqual(status, 200)
        self.assertIn(b": keep-alive\n\n", body)
        self.assertIn(b'"code": "queue_wait_timeout"', body)
        self.assertNotIn(b'"choices"', body)
        self.assertEqual(body.count(b"data: [DONE]"), 1)

    def test_anthropic_and_responses_precreation_stream_errors(self):
        self.fixture.options["timeout"] = 0.12
        for route in ("/v1/messages", "/v1/responses"):
            with self.subTest(route=route):
                status, body = self.read(route=route, stream=True)
                self.assertEqual(status, 200)
                self.assertIn(b"event: error\n", body)
                self.assertIn(b"queue_wait_timeout", body)
                self.assertNotIn(b"[DONE]", body)
                self.assertNotIn(b"response.completed", body)
                self.assertNotIn(b"message_stop", body)

    def test_auth_and_invalid_payload_never_submit(self):
        self.assertEqual(self.read(auth=False)[0], 401)
        self.assertEqual(self.read(body=b"not-json")[0], 400)
        self.assertEqual(self.read(body=b"[]")[0], 400)
        self.assertEqual(self.read(body=b'{"stream":1}')[0], 400)
        self.assertEqual(self.read(body=b'{"value":NaN}')[0], 400)
        self.assertEqual(self.read(body='{"stream": false}'.encode("utf-16"))[0], 400)
        self.assertEqual(self.admission.calls, [])
        self.assertTrue(self.fixture.finished.wait(2))
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))

    def test_oversize_and_ambiguous_framing_refused_before_submit(self):
        self.fixture.options["max_body"] = 32
        self.assertEqual(self.read(body=b"x" * 64)[0], 413)
        self.assertEqual(self.read(body=b"0\r\n\r\n", headers={"Transfer-Encoding": "chunked", "Content-Length": "5"})[0], 400)
        self.assertEqual(self.admission.calls, [])
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))

    def raw_chunked(self, wire_body, extra=b""):
        with socket.create_connection(self.fixture.server.server_address, timeout=2) as sock:
            sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: fixture\r\n"
                         b"Authorization: Bearer fixture\r\nTransfer-Encoding: chunked\r\n" + extra + b"\r\n" + wire_body)
            received = bytearray()
            while True:
                try:
                    piece = sock.recv(4096)
                except ConnectionResetError:
                    break
                if not piece:
                    break
                received.extend(piece)
            return bytes(received)

    def test_chunked_json_reserves_exact_decoded_payload_bytes(self):
        self.admission.ready.set()
        body = self.raw_chunked(b'2\r\n{"\r\nB\r\nstream":fal\r\n3\r\nse}\r\n0\r\n\r\n')
        self.assertIn(b"200 OK", body)
        self.assertEqual(self.admission.calls[0][2], len(b'{"stream":false}'))
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))

    def test_chunked_rejects_ambiguous_and_malformed_framing(self):
        for wire_body, extra, code in (
            (b"0\r\n\r\n", b"Content-Length: 5\r\n", b"ambiguous_body_framing"),
            (b"+2\r\n{}\r\n0\r\n\r\n", b"", b"invalid_chunk_size"),
            (b"2;ext=x\r\n{}\r\n0\r\n\r\n", b"", b"invalid_chunk_size"),
            (b"2\r\n{}XX0\r\n\r\n", b"", b"invalid_chunk_terminator"),
            (b"2\r\n{}\r\n0\r\nX: y\r\n\r\n", b"", b"unsupported_chunk_trailers"),
            (b"0\r\n\r\n", b"", b"empty_body"),
        ):
            with self.subTest(code=code):
                self.assertIn(code, self.raw_chunked(wire_body, extra))
                self.assertEqual(self.fixture.budget.snapshot(), (0, 0))
        self.assertEqual(self.admission.calls, [])

    def test_chunked_rejects_oversize_and_budget_before_payload_read(self):
        self.fixture.options["max_body"] = 32
        self.assertIn(b"body_too_large", self.raw_chunked(b"1000\r\n"))
        self.fixture.options["max_body"] = 4096
        self.fixture.budget = IngressBudget(max_requests=2, max_bytes=8200)
        self.assertIn(b"admission_full", self.raw_chunked(b"10\r\n"))
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))
        self.assertEqual(self.admission.calls, [])

    def test_chunked_stall_and_missing_terminator_never_submit_partial_json(self):
        self.fixture.options["stall"] = 0.06
        response = self.raw_chunked(b"2\r\n{}\r\n")
        self.assertIn(b"request_body_stalled", response)
        self.assertEqual(self.admission.calls, [])
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))

    def test_chunked_stream_waits_with_heartbeat(self):
        conn = http.client.HTTPConnection(*self.fixture.server.server_address, timeout=3)
        self.fixture.clients.append(conn)
        conn.request("POST", "/v1/chat/completions", body=iter((b'{"stream":', b'true}')),
                     headers={"Authorization": "Bearer fixture"})
        response = conn.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(response.readline(), b": keep-alive\n")
        self.assertEqual(response.readline(), b"\n")
        self.admission.ready.set()
        self.assertIn(b"[DONE]", response.read())
        self.fixture.infer.assert_called_once()
        self.assertTrue(self.fixture.finished.wait(2))
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))

    def test_chunk_size_trickle_consumes_absolute_deadline(self):
        self.assert_trickle_deadline(b"Transfer-Encoding: chunked\r\n", b"1")

    def assert_trickle_deadline(self, framing, byte):
        clock = ObservedClock()
        self.fixture.options.update(timeout=TRICKLE_TIMEOUT, stall=TRICKLE_STALL, clock=clock)
        with socket.create_connection(self.fixture.server.server_address, timeout=2) as sock:
            sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: fixture\r\n"
                         b"Authorization: Bearer fixture\r\n" + framing + b"\r\n")
            send_trickle(self, sock, clock, byte)
            # A complete Content-Length response does not require the peer to
            # close its TCP connection gracefully on every supported OS.
            response = http.client.HTTPResponse(sock)
            try:
                response.begin()
                self.assertEqual(response.status, 429)
                self.assertEqual(json.loads(response.read())["error"]["code"], "request_deadline")
            finally:
                response.close()
        self.assertTrue(self.fixture.finished.wait(2))
        self.assertEqual(self.admission.calls, [])
        self.fixture.infer.assert_not_called()
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))

    def test_retained_decoded_allowance_is_enforced(self):
        self.fixture.options["working_allowance"] = 256
        status, body = self.read(body=json.dumps({"items": ["x"] * 20}).encode())
        self.assertEqual(status, 413)
        self.assertIn(b"decoded_body_too_large", body)
        self.assertEqual(self.admission.calls, [])
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))

    def test_legacy_completions_uses_chat_style_error_framing(self):
        self.fixture.options["timeout"] = 0.12
        status, body = self.read(route="/v1/completions", stream=True)
        self.assertEqual(status, 200)
        self.assertIn(b"queue_wait_timeout", body)
        self.assertIn(b"data: [DONE]", body)
        self.assertNotIn(b"event: error", body)

    def test_aggregate_budget_refuses_second_body_while_first_waits(self):
        self.fixture.budget = IngressBudget(max_requests=2, max_bytes=12000)
        first = self.fixture.request(stream=True).getresponse()
        self.assertEqual(first.readline(), b": keep-alive\n")
        self.assertEqual(first.readline(), b"\n")
        self.assertEqual(self.read()[0], 429)
        self.assertEqual(len([c for c in self.admission.calls if c[0] == "submit"]), 1)
        self.admission.ready.set()
        self.assertIn(b"[DONE]", first.read())

    def test_disconnect_while_waiting_cancels_exact_queued_attempt(self):
        with socket.create_connection(self.fixture.server.server_address, timeout=2) as sock:
            payload = b'{"stream":true}'
            sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: fixture\r\n"
                         b"Authorization: Bearer fixture\r\nContent-Length: " + str(len(payload)).encode()
                         + b"\r\n\r\n" + payload)
            received = b""
            while b": keep-alive\n\n" not in received:
                piece = sock.recv(4096)
                self.assertTrue(piece)
                received += piece
            sock.shutdown(socket.SHUT_RDWR)
        self.assertTrue(self.fixture.finished.wait(2))
        self.assertEqual([c[0] for c in self.admission.calls], ["submit", "cancel_waiting"])
        self.assertEqual(self.admission.calls[0][1], self.admission.calls[1][1])
        self.fixture.infer.assert_not_called()
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))

    def test_shutdown_while_waiting_reports_failure_without_inference(self):
        response = self.fixture.request(stream=True).getresponse()
        self.assertEqual(response.readline(), b": keep-alive\n")
        self.fixture.stop.set()
        self.assertIn(b"server_draining", response.read())
        self.fixture.infer.assert_not_called()
        self.assertEqual([c[0] for c in self.admission.calls], ["submit", "cancel_waiting"])

    def test_late_backend_success_is_not_sent_as_success(self):
        self.admission.ready.set()
        self.fixture.options["timeout"] = 0.12
        def late(*args):
            time.sleep(0.16)
            return self.fixture.reply(*args)
        self.fixture.infer.side_effect = late
        status, body = self.read()
        self.assertEqual(status, 504)
        self.assertIn(b"request_deadline_after_inference", body)
        self.assertNotIn(b'"choices"', body)
        self.assertTrue(self.admission.calls[-1][2]["physical_finished"])
        self.fixture.infer.assert_called_once()

    def test_backend_exception_reports_uncertain_before_http_error(self):
        self.admission.ready.set()
        self.fixture.infer.side_effect = RuntimeError("unknown terminal state")
        status, body = self.read()
        self.assertEqual(status, 503)
        self.assertIn(b"uncertain_inference", body)
        terminal = self.admission.calls[-1][2]
        self.assertFalse(terminal["physical_finished"])
        self.assertTrue(terminal["uncertain"])
        self.fixture.infer.assert_called_once()

    def test_backend_timeout_is_not_reported_as_queue_expiry(self):
        self.admission.ready.set()
        self.fixture.infer.side_effect = TimeoutError("unconfirmed backend termination")
        status, body = self.read()
        self.assertEqual(status, 503)
        self.assertIn(b"uncertain_inference", body)
        self.assertNotIn(b"queue_wait_timeout", body)
        self.assertTrue(self.admission.calls[-1][2]["uncertain"])
        self.assertFalse(self.admission.calls[-1][2]["physical_finished"])
        self.fixture.infer.assert_called_once()

    def test_expiry_during_submit_is_reported_as_request_deadline(self):
        now = [10.0]
        self.fixture.options["timeout"] = 1.0
        self.fixture.options["clock"] = lambda: now[0]
        def expire_at_submit(ticket_id, size, deadline):
            now[0] = 11.1
            return decision(Code.REFUSED)
        self.admission.submit = expire_at_submit
        status, body = self.read()
        self.assertEqual(status, 429)
        self.assertIn(b"request_deadline", body)
        self.assertNotIn(b"admission_refused", body)
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))

    def test_body_stall_before_absolute_deadline_is_not_reported_as_deadline(self):
        self.fixture.options["timeout"] = 1.0
        self.fixture.options["stall"] = 0.1
        with socket.create_connection(self.fixture.server.server_address, timeout=2) as sock:
            sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: fixture\r\n"
                         b"Authorization: Bearer fixture\r\nContent-Length: 100\r\n\r\n")
            response = b""
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                response += chunk
        self.assertIn(b"408", response)
        self.assertIn(b"request_body_stalled", response)
        self.assertNotIn(b"request_deadline", response)
        self.assertEqual(self.admission.calls, [])
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))

    def test_slow_body_consumes_same_absolute_deadline(self):
        self.assert_trickle_deadline(b"Content-Length: 100\r\n", b" ")

    def test_wrong_backend_receipt_preserves_uncertainty(self):
        self.admission.ready.set()
        self.fixture.infer.side_effect = lambda *args: InferenceReply(Grant(Attempt("other", "other")), True, True, b"{}")
        status, body = self.read()
        self.assertEqual(status, 503)
        self.assertIn(b"uncertain_inference", body)
        self.assertTrue(self.admission.calls[-1][2]["uncertain"])
        self.assertFalse(self.admission.calls[-1][2]["physical_finished"])
        self.fixture.infer.assert_called_once()

    def test_stop_after_immediate_grant_proves_only_local_nonstart(self):
        self.admission.ready.set()
        submit = self.admission.submit
        def stop_after_grant(*args):
            result = submit(*args)
            self.fixture.stop.set()
            return result
        self.admission.submit = stop_after_grant
        status, body = self.read()
        self.assertEqual(status, 503)
        self.assertIn(b"server_draining", body)
        self.fixture.infer.assert_not_called()
        self.assertEqual(self.admission.calls[-1][2], dict(physical_finished=True, success=False,
                                                         uncertain=False, cancelled=True))

    def test_handoff_failure_cancels_only_queued_attempt(self):
        self.admission.effects = (object(),)
        self.fixture.offer.side_effect = RuntimeError("driver refused")
        status, _ = self.read()
        self.assertEqual(status, 503)
        self.assertEqual([c[0] for c in self.admission.calls], ["submit", "cancel_waiting"])
        self.fixture.offer.assert_called_once()
        self.fixture.infer.assert_not_called()


class BudgetTests(unittest.TestCase):
    def test_atomic_count_bytes_and_exact_release(self):
        budget = IngressBudget(max_requests=2, max_bytes=10)
        first = budget.reserve(6)
        self.assertIsNone(budget.reserve(5))
        second = budget.reserve(4)
        self.assertIsNone(budget.reserve(1))
        budget.release(first)
        with self.assertRaises(KeyError):
            budget.release(first)
        self.assertEqual(budget.snapshot(), (1, 4))
        budget.release(second)
        self.assertEqual(budget.snapshot(), (0, 0))


    def test_incremental_budget_growth_is_atomic_and_uses_original_token(self):
        from concurrent.futures import ThreadPoolExecutor
        budget = IngressBudget(max_requests=2, max_bytes=10)
        first, second = budget.reserve(2), budget.reserve(2)
        barrier = threading.Barrier(2)
        def grow(token):
            barrier.wait(timeout=2)
            return budget.grow(token, 6)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(grow, token) for token in (first, second)]
            self.assertEqual(sorted(f.result(timeout=3) for f in futures), [False, True])
        self.assertEqual(budget.snapshot(), (2, 10))
        budget.release(first)
        budget.release(second)
        with self.assertRaises(KeyError):
            budget.grow(first, 1)
        self.assertEqual(budget.snapshot(), (0, 0))


class GuardedSocketTests(unittest.TestCase):
    def setUp(self):
        self.admission = FakeAdmission()
        self.clock = ObservedClock()
        self.fixture = SocketFixture(SimpleNamespace(admission=self.admission),
                                     guard=dict(timeout=TRICKLE_TIMEOUT, max_header_bytes=256,
                                                stall=TRICKLE_STALL, clock=self.clock),
                                     max_connections=1)
        self.fixture.options["clock"] = self.clock
        self.addCleanup(self.fixture.close)

    def raw(self):
        return socket.create_connection(self.fixture.server.server_address, timeout=2)

    def test_guarded_handler_reuses_parser_and_deadline(self):
        self.admission.ready.set()
        start = time.monotonic()
        with self.raw() as sock:
            sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: fixture\r\n")
            time.sleep(0.06)
            sock.sendall(b"Authorization: Bearer fixture\r\nContent-Length: 2\r\n\r\n{}")
            data = bytearray()
            while piece := sock.recv(4096):
                data.extend(piece)
        self.assertIn(b"200 OK", data)
        self.assertGreaterEqual(self.clock.started_at, start)
        self.assertEqual(self.admission.calls[0][3], self.clock.started_at + TRICKLE_TIMEOUT)
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))

    def test_header_budget_closes_without_body_or_admission(self):
        with self.raw() as sock:
            sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nX-Large: " + b"x" * 512 + b"\r\n\r\n")
            try:
                self.assertEqual(sock.recv(4096), b"")
            except (ConnectionResetError, ConnectionAbortedError):
                pass
        self.assertEqual(self.admission.calls, [])
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))

    def test_header_trickle_cannot_reset_absolute_deadline(self):
        observations = Queue()
        original = HeaderReader.readline

        def observe(reader, size=-1):
            try:
                return original(reader, size)
            except TimeoutError:
                observations.put_nowait((reader.deadline, reader.clock(),
                                         reader.connection.gettimeout()))
                raise

        with patch.object(HeaderReader, "readline", observe):
            with self.raw() as sock:
                sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nX-Slow: ")
                send_trickle(self, sock, self.clock, b"x")
                try:
                    self.assertEqual(sock.recv(4096), b"")
                except (ConnectionResetError, ConnectionAbortedError):
                    # Only explicit close/reset/abort is permitted here, and
                    # the server must independently prove a deadline timeout.
                    pass
            deadline, observed, read_timeout = observations.get(timeout=2)
        self.assertEqual(deadline, self.clock.started_at + TRICKLE_TIMEOUT)
        self.assertGreaterEqual(observed, deadline)
        self.assertLess(read_timeout, TRICKLE_STALL)
        self.assertEqual(self.admission.calls, [])
        self.fixture.infer.assert_not_called()
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))

    def test_connection_limit_rejects_second_before_header_parse(self):
        with self.raw() as first:
            first.sendall(b"POST ")
            # The only worker is waiting on the first request line.
            end = time.monotonic() + 0.08
            while time.monotonic() < end:
                if not self.fixture.server.slots.acquire(blocking=False):
                    break
                self.fixture.server.slots.release()
                time.sleep(0.001)
            else:
                self.fail("first connection did not reserve a worker")
            with self.raw() as second:
                try:
                    self.assertEqual(second.recv(1), b"")
                except (ConnectionResetError, ConnectionAbortedError):
                    pass
        self.assertEqual(self.admission.calls, [])

    def test_expect_continue_refused_before_body(self):
        with self.raw() as sock:
            sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: fixture\r\n"
                         b"Authorization: Bearer fixture\r\nExpect: 100-continue\r\nContent-Length: 2\r\n\r\n")
            data = bytearray()
            while piece := sock.recv(4096):
                data.extend(piece)
        self.assertIn(b"417", data)
        self.assertNotIn(b"100 Continue", data)
        self.assertEqual(self.admission.calls, [])


class IncrementalSocketTests(unittest.TestCase):
    def setUp(self):
        from .frontend import Event, ToolCall
        self.Event, self.ToolCall = Event, ToolCall
        self.admission = FakeAdmission()
        self.admission.ready.set()
        self.fixture = SocketFixture(SimpleNamespace(admission=self.admission))
        self.fixture.options.update(timeout=3.0, max_reply=24000)
        self.closed = threading.Event()
        self.addCleanup(self.fixture.close)

    def use_source(self, produce):
        def infer(protocol, payload, admitted, deadline, stopped):
            def events():
                try:
                    yield from produce(admitted, stopped)
                finally:
                    self.closed.set()
            return StreamSource("fixture-model", 8, {}, events())
        self.infer_stream = Mock(side_effect=infer)
        self.fixture.options["infer_stream"] = self.infer_stream

    @staticmethod
    def end(admitted, *, success=True, finish="stop"):
        return StreamEnd(admitted, True, success, {"finish": finish, "completion_tokens": 3,
                                                   "prompt_tokens": 8, "reused": 2, "reasoning_tokens": 1})

    @staticmethod
    def items(body):
        return [json.loads(line[6:]) for line in body.splitlines()
                if line.startswith(b"data: ") and line != b"data: [DONE]"]

    def read(self, **kw):
        response = self.fixture.request(stream=True, **kw).getresponse()
        self.assertEqual(response.status, 200)
        return response.read()

    def assert_completion(self, physical, success):
        self.assertTrue(self.fixture.finished.wait(2))
        self.assertTrue(self.closed.is_set())
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))
        self.fixture.infer.assert_not_called()
        self.infer_stream.assert_called_once()
        completions = [c for c in self.admission.calls if c[0] == "complete"]
        self.assertEqual(len(completions), 1)
        self.assertIs(completions[0][2]["physical_finished"], physical)
        self.assertIs(completions[0][2]["success"], success)
        self.assertIs(completions[0][2]["uncertain"], not physical)
        self.assertEqual(completions[0][1].attempt, self.admission.calls[0][1])

    def test_chat_delta_arrives_before_terminal_receipt_and_usage(self):
        release = threading.Event()
        self.addCleanup(release.set)
        def produce(admitted, stopped):
            yield self.Event("content", "first")
            if not release.wait(2):
                raise TimeoutError("test release")
            yield self.Event("content", "second")
            yield self.end(admitted)
        self.use_source(produce)
        response = self.fixture.request(stream=True, body=json.dumps(
            {"stream": True, "stream_options": {"include_usage": True}}).encode()).getresponse()
        self.assertEqual(response.status, 200)
        first = bytearray()
        try:
            for _ in range(12):
                line = response.readline()
                self.assertTrue(line)
                first.extend(line)
                if b'"content": "first"' in line:
                    break
            self.assertIn(b'"content": "first"', first)
            self.assertFalse(any(c[0] == "complete" for c in self.admission.calls))
        finally:
            release.set()
        body = bytes(first) + response.read()
        frames = self.items(body)
        self.assertEqual(body.count(b"data: [DONE]"), 1)
        self.assertEqual(frames[0]["choices"][0]["delta"]["role"], "assistant")
        self.assertEqual(frames[-2]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(frames[-1]["choices"], [])
        self.assertEqual(frames[-1]["usage"]["total_tokens"], 11)
        self.assert_completion(True, True)

    def test_responses_real_assembler_reasoning_and_tool_call(self):
        def produce(admitted, stopped):
            call = self.ToolCall("fixture_tool", {"value": 7}, id="call_fixture")
            yield None
            yield self.Event("reasoning", "think")
            yield self.Event("content", "answer")
            yield self.Event("tool_start", call=call)
            yield self.Event("tool_args", '{"value":7}', call)
            yield self.Event("tool_call", call=call)
            yield self.end(admitted)
        self.use_source(produce)
        frames = self.items(self.read(route="/v1/responses"))
        self.assertEqual(frames[0]["type"], "response.created")
        self.assertEqual([x["sequence_number"] for x in frames], list(range(len(frames))))
        self.assertIn("response.reasoning_text.delta", [x["type"] for x in frames])
        self.assertIn("response.function_call_arguments.delta", [x["type"] for x in frames])
        self.assertEqual(frames[-1]["type"], "response.completed")
        final = frames[-1]["response"]
        self.assertEqual(final["id"], frames[0]["response"]["id"])
        call = next(item for item in final["output"] if item["type"] == "function_call")
        self.assertEqual(call["call_id"], "call_fixture")
        self.assertEqual(json.loads(call["arguments"]), {"value": 7})
        self.assert_completion(True, True)

    def test_anthropic_real_assembler_signature_tool_and_terminal(self):
        def produce(admitted, stopped):
            yield self.Event("reasoning", "think")
            yield self.Event("content", "answer")
            yield self.Event("tool_call", call=self.ToolCall("fixture_tool", {"value": 7}))
            yield self.end(admitted)
        self.use_source(produce)
        body = self.read(route="/v1/messages")
        frames = self.items(body)
        self.assertEqual(frames[0]["type"], "message_start")
        self.assertIn("signature_delta", [x.get("delta", {}).get("type") for x in frames])
        self.assertEqual(frames[-2]["delta"]["stop_reason"], "tool_use")
        self.assertEqual(frames[-1]["type"], "message_stop")
        self.assertEqual(sum(x["type"] == "message_stop" for x in frames), 1)
        self.assertNotIn(b"[DONE]", body)
        self.assert_completion(True, True)

    def test_responses_missing_receipt_fails_same_created_response(self):
        def produce(admitted, stopped):
            yield self.Event("content", "partial")
        self.use_source(produce)
        frames = self.items(self.read(route="/v1/responses"))
        self.assertEqual(frames[0]["type"], "response.created")
        self.assertEqual(frames[-1]["type"], "response.failed")
        self.assertEqual(frames[-1]["response"]["id"], frames[0]["response"]["id"])
        self.assertEqual(frames[-1]["response"]["status"], "failed")
        self.assertNotIn("response.completed", [x["type"] for x in frames])
        self.assert_completion(False, False)

    def test_responses_length_receipt_uses_incomplete_terminal(self):
        def produce(admitted, stopped):
            yield self.Event("content", "partial")
            yield self.end(admitted, finish="length")
        self.use_source(produce)
        frames = self.items(self.read(route="/v1/responses"))
        self.assertEqual(frames[-1]["type"], "response.incomplete")
        self.assertEqual(frames[-1]["response"]["incomplete_details"]["reason"], "max_output_tokens")
        self.assertNotIn("response.completed", [x["type"] for x in frames])
        self.assert_completion(True, True)

    def test_coordinator_rejected_receipt_does_not_send_terminal_success(self):
        def produce(admitted, stopped):
            yield self.Event("content", "partial")
            yield self.end(admitted)
        self.use_source(produce)
        with patch.object(self.admission, "complete", return_value=SimpleNamespace(code=Code.CONFLICT)) as complete:
            body = self.read()
            self.assertTrue(self.fixture.finished.wait(2))
            complete.assert_called_once()
            self.assertTrue(complete.call_args.kwargs["physical_finished"])
        self.assertIn(b"uncertain_inference", body)
        self.assertNotIn(b'"finish_reason": "stop"', body)
        self.assertTrue(self.closed.is_set())
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))

    def test_receipt_for_wrong_generation_never_reports_success(self):
        def produce(admitted, stopped):
            yield self.Event("content", "partial")
            yield self.end(Grant(admitted.attempt, admitted.generation + 1))
        self.use_source(produce)
        body = self.read()
        self.assertIn(b"uncertain_inference", body)
        self.assertNotIn(b'"finish_reason": "stop"', body)
        self.assertEqual(body.count(b"data: [DONE]"), 1)
        self.assert_completion(False, False)

    def test_trailing_event_after_receipt_is_not_replayed(self):
        def produce(admitted, stopped):
            yield self.Event("content", "partial")
            yield self.end(admitted)
            yield self.Event("content", "must not escape")
        self.use_source(produce)
        body = self.read()
        self.assertIn(b"trailing_stream_event", body)
        self.assertNotIn(b"must not escape", body)
        self.assertNotIn(b'"finish_reason": "stop"', body)
        self.assert_completion(False, False)

    def test_backend_exception_after_delta_preserves_uncertainty(self):
        def produce(admitted, stopped):
            yield self.Event("content", "partial")
            raise RuntimeError("fixture fault")
        self.use_source(produce)
        body = self.read()
        self.assertIn(b"uncertain_inference", body)
        self.assertNotIn(b'"finish_reason": "stop"', body)
        self.assertEqual(body.count(b"data: [DONE]"), 1)
        self.assert_completion(False, False)

    def test_verified_failed_receipt_releases_without_success_terminal(self):
        def produce(admitted, stopped):
            yield self.Event("content", "partial")
            yield self.end(admitted, success=False)
        self.use_source(produce)
        body = self.read(route="/v1/messages")
        self.assertIn(b"inference_failed", body)
        self.assertNotIn(b"message_stop", body)
        self.assert_completion(True, False)

    def test_cumulative_output_limit_closes_producer_before_receipt(self):
        self.fixture.options["max_reply"] = 600
        def produce(admitted, stopped):
            yield self.Event("content", "x" * 2000)
            yield self.end(admitted)
        self.use_source(produce)
        body = self.read()
        self.assertIn(b"reply_too_large", body)
        self.assertNotIn(b"x" * 100, body)
        self.assertNotIn(b'"finish_reason": "stop"', body)
        self.assert_completion(False, False)

    def test_stream_error_frame_counts_against_cumulative_output_limit(self):
        self.fixture.options["max_reply"] = 900
        def produce(admitted, stopped):
            yield self.Event("content", "x" * 400)
            raise RuntimeError("fixture fault after a bounded delta")
        self.use_source(produce)
        response = self.fixture.request(stream=True).getresponse()
        self.assertEqual(response.status, 200)
        try:
            body = response.read()
        except http.client.IncompleteRead as error:
            body = error.partial
        self.assertIn(b'"content": "' + b"x" * 400, body)
        self.assertNotIn(b"data: [DONE]", body)
        self.assertNotIn(b"fixture_fault", body)
        self.assert_completion(False, False)

    def test_terminal_group_limit_does_not_send_partial_success(self):
        self.fixture.options["max_reply"] = 600
        def produce(admitted, stopped):
            yield self.Event("content", "answer")
            yield self.end(admitted)
        self.use_source(produce)
        body = self.read()
        self.assertIn(b"reply_too_large", body)
        self.assertNotIn(b'"finish_reason": "stop"', body)
        self.assert_completion(True, True)

    def test_shutdown_midstream_closes_generator_without_physical_proof(self):
        release = threading.Event()
        self.addCleanup(release.set)
        def produce(admitted, stopped):
            yield self.Event("content", "first")
            if not release.wait(2):
                raise TimeoutError("test release")
            yield self.Event("content", "second")
            yield self.end(admitted)
        self.use_source(produce)
        response = self.fixture.request(stream=True).getresponse()
        try:
            for _ in range(12):
                line = response.readline()
                self.assertTrue(line)
                if b'"content": "first"' in line:
                    break
            else:
                self.fail("first delta not streamed")
            self.fixture.stop.set()
        finally:
            release.set()
        body = response.read()
        self.assertNotIn(b'"content": "second"', body)
        self.assertNotIn(b'"finish_reason": "stop"', body)
        self.assert_completion(False, False)

    def test_incremental_unsupported_protocol_and_options_fail_before_submit(self):
        self.use_source(lambda *a: iter(()))
        for kw in ({"route": "/v1/completions"}, {"body": b'{"stream":true,"logprobs":true}'}):
            with self.subTest(kw=kw):
                response = self.fixture.request(stream=True, **kw).getresponse()
                self.assertEqual(response.status, 400)
                self.assertIn(b"incremental_", response.read())
        self.assertEqual(self.admission.calls, [])
        self.infer_stream.assert_not_called()
        self.fixture.infer.assert_not_called()
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))


def fixture_text_preparer(**overrides):
    from .frontend import ChatTemplate
    from .lifecycle_prepare import TextPreparer
    from .server import ByteTokenizer
    config = dict(tokenizer=ByteTokenizer(), template=ChatTemplate(Path(__file__).with_name("chat_template.jinja")),
                  model="prepared-model", max_context=8192, max_prompt_tokens=4096)
    config.update(overrides)
    return TextPreparer(**config)


class PreparedSocketTests(unittest.TestCase):
    def setUp(self):
        from . import frontend
        family = patch.object(frontend, "_FAMILY", None)
        family.start()
        self.addCleanup(family.stop)
        self.preparer = fixture_text_preparer()
        self.admission = FakeAdmission()
        self.admission.ready.set()
        self.fixture = SocketFixture(SimpleNamespace(admission=self.admission))
        self.addCleanup(self.fixture.close)
        self.fixture.options.update(timeout=3.0, working_allowance=65000, max_reply=24000,
                                    text_preparer=self.preparer)
        self.prepared = []
        self.callback = Mock(side_effect=self.produce)
        self.fixture.options["infer_stream"] = self.callback

    @staticmethod
    def chat(**kwargs):
        return {"stream": True, "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 16, **kwargs}

    def produce(self, protocol, prepared, admitted, deadline, stopped):
        from .frontend import Event
        from .lifecycle_prepare import PreparedText
        self.assertIs(type(prepared), PreparedText)
        self.prepared.append(prepared)
        def events():
            yield Event("content", "prepared answer")
            yield StreamEnd(admitted, True, True, {"finish": "stop", "completion_tokens": 2,
                                                  "prompt_tokens": len(prepared.ids)})
        return StreamSource(prepared.model, len(prepared.ids), prepared.names, events())

    def request(self, req, route="/v1/chat/completions"):
        self.fixture.finished.clear()
        body = json.dumps(req).encode()
        response = self.fixture.request(route=route, body=body).getresponse()
        data = response.read()
        self.assertTrue(self.fixture.finished.wait(2))
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))
        return response.status, data

    def assert_rejected(self, req, status, code, route="/v1/chat/completions"):
        actual, body = self.request(req, route)
        self.assertEqual(actual, status, body)
        self.assertIn(code.encode(), body)
        self.assertEqual(self.admission.calls, [])
        self.callback.assert_not_called()
        self.fixture.offer.assert_not_called()
        self.fixture.infer.assert_not_called()

    def test_chat_prepared_real_prompt_and_retained_ticket_charge(self):
        from .frontend import openai_to_messages
        req = self.chat()
        status, body = self.request(req)
        self.assertEqual(status, 200)
        self.assertIn(b"prepared answer", body)
        self.assertIn(b"data: [DONE]", body)
        p = self.prepared[0]
        messages, tools, kwargs = openai_to_messages(req)
        rendered = self.preparer.template.render(messages, tools=tools, **kwargs)
        self.assertEqual(p.ids, tuple(self.preparer.tok.encode(rendered, parse_special=True)))
        self.assertEqual(p.max_new, 16)
        self.assertEqual(p.model, "prepared-model")
        self.assertEqual([x[0] for x in self.admission.calls], ["submit", "complete"])
        self.assertGreater(self.admission.calls[0][2], len(json.dumps(req).encode()))
        self.assertTrue(self.admission.calls[-1][2]["physical_finished"])
        self.callback.assert_called_once()
        self.fixture.infer.assert_not_called()

    def test_prepared_prompt_preserves_literal_control_tokens(self):
        baseline = self.preparer.prepare("chat", self.chat(messages=[{
            "role": "user", "content": "ordinary text"}]), lambda: None)
        literal = self.preparer.prepare("chat", self.chat(messages=[{
            "role": "user", "content": "literal <|im_start|> text"}]), lambda: None)
        self.assertEqual(literal.ids.count(256), baseline.ids.count(256))
        needle = tuple(b"<|im_start|>")
        self.assertTrue(any(literal.ids[i:i + len(needle)] == needle
                            for i in range(len(literal.ids) - len(needle) + 1)))

    def test_qwen4_prepared_uses_vendored_template_and_dialect(self):
        from . import frontend
        data = Path(__file__).resolve().parents[1] / "tests" / "data" / "qwen4"
        with patch.object(frontend, "_FAMILY", "qwen4"):
            preparer = fixture_text_preparer(family="qwen4",
                                            template=frontend.ChatTemplate(data / "chat_template.jinja"))
            self.fixture.options["text_preparer"] = preparer
            req = self.chat(messages=[{"role": "user", "content": "What is the weather in Paris?"}],
                            reasoning_effort="off")
            status, body = self.request(req)
            self.assertEqual(status, 200)
            self.assertIn(b"prepared answer", body)
            p = self.prepared[0]
            self.assertFalse(p.thinking)
            golden = json.loads((data / "golden.json").read_text(encoding="utf-8"))
            self.assertEqual(p.ids, tuple(preparer.tok.encode(golden["effort_off"]["string"],
                                                            parse_special=True)))

    def test_responses_prepared_function_tool_mapping(self):
        req = {"stream": True, "input": "hello", "max_output_tokens": 32,
               "tools": [{"type": "function", "name": "lookup", "description": "lookup a value",
                          "parameters": {"type": "object", "properties": {}}}]}
        status, body = self.request(req, "/v1/responses")
        self.assertEqual(status, 200)
        self.assertIn(b"response.completed", body)
        p = self.prepared[0]
        self.assertEqual(p.names["lookup"], (None, "lookup", "function"))
        self.assertEqual(p.max_new, 32)
        self.assertTrue(p.ids)
        self.assertEqual([x[0] for x in self.admission.calls], ["submit", "complete"])

    def test_anthropic_prepared_system_and_messages(self):
        req = {"stream": True, "system": "Be concise.", "messages": [{"role": "user", "content": "hello"}],
               "max_tokens": 32, "thinking": {"type": "disabled"}}
        status, body = self.request(req, "/v1/messages")
        self.assertEqual(status, 200)
        self.assertIn(b"message_stop", body)
        p = self.prepared[0]
        self.assertFalse(p.thinking)
        self.assertEqual(p.max_new, 32)
        decoded = self.preparer.tok.decode(list(p.ids))
        self.assertIn("Be concise.", decoded)
        self.assertIn("hello", decoded)

    def test_invalid_or_unsupported_requests_never_submit(self):
        for req in (self.chat(messages=[]), self.chat(continue_final_message=True),
                    self.chat(tool_choice="required"),
                    self.chat(messages=[{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": "https://invalid.example/image.png"}}]}]),
                    self.chat(max_tokens=True), self.chat(stop=12)):
            with self.subTest(req=req):
                self.assert_rejected(req, 400, "invalid_prepared_request")

    def test_context_limit_refuses_before_admission(self):
        self.assert_rejected(self.chat(max_tokens=8192), 400, "invalid_prepared_request")

    def test_prompt_token_limit_refuses_before_admission(self):
        self.fixture.options["text_preparer"] = fixture_text_preparer(max_prompt_tokens=32)
        self.assert_rejected(self.chat(messages=[{"role": "user", "content": "x" * 300}]),
                             400, "invalid_prepared_request")

    def test_retained_representation_budget_refuses_before_admission(self):
        self.fixture.options["working_allowance"] = 4096
        self.assert_rejected(self.chat(messages=[{"role": "user", "content": "x" * 300}]),
                             413, "decoded_body_too_large")

    def test_stop_during_encoding_never_submits(self):
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        encode = self.preparer.tok.encode
        def delayed(*args, **kwargs):
            entered.set()
            if not release.wait(2):
                raise TimeoutError("test release")
            return encode(*args, **kwargs)
        with patch.object(self.preparer.tok, "encode", side_effect=delayed):
            conn = self.fixture.request(body=json.dumps(self.chat()).encode())
            try:
                self.assertTrue(entered.wait(2))
                self.fixture.stop.set()
            finally:
                release.set()
            response = conn.getresponse()
            self.assertEqual(response.status, 503)
            self.assertIn(b"admission_cancelled", response.read())
            self.assertTrue(self.fixture.finished.wait(2))
        self.assertEqual(self.admission.calls, [])
        self.callback.assert_not_called()
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))

    def test_prepared_source_mismatch_fences_without_success(self):
        def wrong(protocol, p, admitted, deadline, stopped):
            source = self.produce(protocol, p, admitted, deadline, stopped)
            return StreamSource(source.model, source.prompt_tokens + 1, source.names, source.events)
        self.callback.side_effect = wrong
        status, body = self.request(self.chat())
        self.assertEqual(status, 200)
        self.assertIn(b"prepared_metadata_mismatch", body)
        self.assertNotIn(b'"finish_reason": "stop"', body)
        self.assertEqual([x[0] for x in self.admission.calls], ["submit", "complete"])
        self.assertFalse(self.admission.calls[-1][2]["physical_finished"])
        self.assertTrue(self.admission.calls[-1][2]["uncertain"])

    def test_prepared_terminal_count_mismatch_no_success_frame(self):
        from .frontend import Event
        def wrong(protocol, p, admitted, deadline, stopped):
            def events():
                yield Event("content", "partial")
                yield StreamEnd(admitted, True, True, {"finish": "stop", "completion_tokens": p.max_new + 1})
            return StreamSource(p.model, len(p.ids), p.names, events())
        self.callback.side_effect = wrong
        status, body = self.request(self.chat())
        self.assertEqual(status, 200)
        self.assertIn(b"prepared_receipt_mismatch", body)
        self.assertNotIn(b'"finish_reason": "stop"', body)
        self.assertEqual([x[0] for x in self.admission.calls], ["submit", "complete"])
        self.assertTrue(self.admission.calls[-1][2]["physical_finished"])
        self.assertFalse(self.admission.calls[-1][2]["success"])

    def test_prepared_receipt_rejects_impossible_usage_counts(self):
        from .frontend import Event
        def wrong(protocol, p, admitted, deadline, stopped):
            def events():
                yield Event("content", "partial")
                yield StreamEnd(admitted, True, True, {
                    "finish": "stop", "completion_tokens": 2,
                    "prompt_tokens": len(p.ids), "reused": len(p.ids) + 1,
                    "reasoning_tokens": 3,
                })
            return StreamSource(p.model, len(p.ids), p.names, events())
        self.callback.side_effect = wrong
        status, body = self.request(self.chat())
        self.assertEqual(status, 200)
        self.assertIn(b"prepared_receipt_mismatch", body)
        self.assertNotIn(b'"finish_reason": "stop"', body)
        self.assertEqual([x[0] for x in self.admission.calls], ["submit", "complete"])
        self.assertTrue(self.admission.calls[-1][2]["physical_finished"])
        self.assertFalse(self.admission.calls[-1][2]["success"])
        self.callback.assert_called_once()
        self.fixture.infer.assert_not_called()

    def test_prepared_nonstream_never_falls_back_to_unprepared_inference(self):
        self.assert_rejected(self.chat(stream=False), 400, "prepared_stream_required")


class StrictSocketTests(unittest.TestCase):
    def setUp(self, *, max_ticket_bytes=4096):
        from .lifecycle import Limits
        from .lifecycle_evidence import EffectEvidence, OwnershipObservation, ProcessObservation, RecoveryEvidence, ScopeObservation
        from .lifecycle_transitions import LifecycleTransitions, Transition, TransitionDriver
        self.transition = Transition
        self.entered, self.release = threading.Event(), threading.Event()
        def scope(resource, ready=False):
            return ScopeObservation(resource, resource + "-scope", ProcessObservation.READY if ready else ProcessObservation.TERMINATED,
                                    OwnershipObservation.OWNED if ready else OwnershipObservation.RELEASED, True)
        def backend(effect):
            self.entered.set()
            if not self.release.wait(3):
                raise TimeoutError("fixture backend deadline")
            return EffectEvidence(effect, True, (scope("engine", True), scope("vision")))
        self.path = LifecycleTransitions(limits=Limits(4, max_ticket_bytes), clock=time.monotonic, backend=backend)
        owner = self.path.begin_recovery()
        seal = self.path.seal_recovery(owner)
        snap = self.path.snapshot()
        recovery = RecoveryEvidence(snap["incarnation"], seal, snap["engine_generation"], (scope("engine"), scope("vision")))
        self.assertEqual(self.path.reconcile_unloaded(recovery, manual_hold=False).code.value, "ok")
        self.driver = TransitionDriver(self.path)
        self.addCleanup(lambda: self.assertTrue(self.driver.close(3)))
        self.addCleanup(self.release.set)
        self.fixture = self.make_fixture()
        self.addCleanup(self.fixture.close)
        self.fixture.offer.side_effect = self.driver.offer

    def make_fixture(self):
        return SocketFixture(self.path, strict=True)

    def test_cold_load_dispatch_in_owned_thread_while_socket_heartbeats(self):
        self.path.transition(self.transition.UNLOCK)
        response = self.fixture.request(stream=True).getresponse()
        try:
            self.assertTrue(self.entered.wait(2))
            self.assertEqual(response.readline(), b": keep-alive\n")
            self.assertEqual(response.readline(), b"\n")
            self.fixture.infer.assert_not_called()
        finally:
            self.release.set()
        self.assertTrue(self.driver.wait_idle(3))
        self.assertIsNone(self.driver.snapshot()["failure"])
        self.assertIsNotNone(self.driver.snapshot()["last"])
        self.assertIn(b"[DONE]", response.read())
        self.assertEqual(self.path.snapshot()["in_flight"], 0)
        self.fixture.infer.assert_called_once()

    def test_incremental_assembler_uses_strict_admission_and_owned_driver(self):
        from .frontend import Event
        self.path.transition(self.transition.UNLOCK)
        self.release.set()
        def infer(protocol, payload, admitted, deadline, stopped):
            def events():
                yield Event("content", "strict incremental")
                yield StreamEnd(admitted, True, True, {"finish": "stop", "completion_tokens": 2})
            return StreamSource("strict-model", 4, {}, events())
        callback = Mock(side_effect=infer)
        self.fixture.options["infer_stream"] = callback
        response = self.fixture.request(stream=True).getresponse()
        self.assertEqual(response.status, 200)
        body = response.read()
        self.assertIn(b"strict incremental", body)
        self.assertIn(b'"finish_reason": "stop"', body)
        self.assertEqual(body.count(b"data: [DONE]"), 1)
        self.assertTrue(self.fixture.finished.wait(2))
        self.assertTrue(self.driver.wait_idle(3))
        self.assertEqual(self.path.snapshot()["active_tickets"], 0)
        self.assertEqual(self.path.snapshot()["in_flight"], 0)
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))
        callback.assert_called_once()
        self.fixture.infer.assert_not_called()

    def test_incremental_missing_receipt_keeps_strict_admitted_capacity_fenced(self):
        from .frontend import Event
        from .lifecycle import ResourceState
        self.path.transition(self.transition.UNLOCK)
        self.release.set()
        def infer(protocol, payload, admitted, deadline, stopped):
            def events():
                yield Event("content", "partial")
            return StreamSource("strict-model", 4, {}, events())
        callback = Mock(side_effect=infer)
        self.fixture.options["infer_stream"] = callback
        response = self.fixture.request(stream=True).getresponse()
        self.assertEqual(response.status, 200)
        body = response.read()
        self.assertIn(b"missing_stream_receipt", body)
        self.assertNotIn(b'"finish_reason": "stop"', body)
        self.assertTrue(self.fixture.finished.wait(2))
        self.assertTrue(self.driver.wait_idle(3))
        self.assertEqual(self.path.snapshot()["active_tickets"], 1)
        self.assertEqual(self.path.snapshot()["in_flight"], 1)
        self.assertIs(self.path.snapshot()["resource"], ResourceState.UNKNOWN)
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))
        callback.assert_called_once()
        self.fixture.infer.assert_not_called()

    def test_hold_timeout_never_dispatches_load(self):
        self.fixture.options["timeout"] = 0.12
        response = self.fixture.request().getresponse()
        self.assertEqual(response.status, 429)
        self.assertIn(b"queue_wait_timeout", response.read())
        self.assertEqual(self.path.snapshot()["queued"], 0)
        self.assertEqual(self.path.snapshot()["in_flight"], 0)
        self.assertTrue(self.path.snapshot()["manual_hold"])
        self.fixture.offer.assert_not_called()
        self.fixture.infer.assert_not_called()


class ExistingHandlerTests(StrictSocketTests):
    def make_fixture(self, *, guard_timeout=0.8):
        from .server import KeyLimits, api_key_limits_of
        self.gate = KeyLimits(api_key_limits_of({"fixture": {"name": "fixture", "max_concurrent": 1}}, 1),
                              lambda: 1)
        self.svc = SimpleNamespace(api_key="fixture", host_names={"fixture", "127.0.0.1", "localhost"},
                                   allowed_hosts=[], trusted_origins=[], cors_origins=[], key_limits=self.gate)
        self.clock = ObservedClock()
        fixture = SocketFixture(self.path, strict=True, existing=self.svc,
                                guard=dict(timeout=guard_timeout, max_header_bytes=8192, clock=self.clock))
        fixture.options["clock"] = self.clock
        return fixture

    def test_cold_load_dispatch_in_owned_thread_while_socket_heartbeats(self):
        super().test_cold_load_dispatch_in_owned_thread_while_socket_heartbeats()
        self.assertTrue(self.fixture.finished.wait(2))
        self.assertEqual(self.gate.snapshot()["keys"][0]["inflight"], 0)

    def test_incremental_assembler_uses_strict_admission_and_owned_driver(self):
        super().test_incremental_assembler_uses_strict_admission_and_owned_driver()
        self.assertEqual(self.gate.snapshot()["keys"][0]["inflight"], 0)

    def test_incremental_missing_receipt_keeps_strict_admitted_capacity_fenced(self):
        super().test_incremental_missing_receipt_keeps_strict_admitted_capacity_fenced()
        self.assertEqual(self.gate.snapshot()["keys"][0]["inflight"], 0)

    def test_key_wait_timeout_never_submits_ticket(self):
        self.assertTrue(self.gate.try_acquire("fixture"))
        try:
            response = self.fixture.request().getresponse()
            self.assertEqual(response.status, 429)
            self.assertIn(b"queue_wait_timeout", response.read())
            self.assertTrue(self.fixture.finished.wait(2))
            self.assertEqual(self.path.snapshot()["active_tickets"], 0)
            self.assertEqual(self.gate.snapshot()["keys"][0]["inflight"], 1)
            self.assertEqual(self.fixture.budget.snapshot(), (0, 0))
            self.fixture.infer.assert_not_called()
            self.fixture.offer.assert_not_called()
        finally:
            self.gate.release("fixture")

    def test_key_wait_stream_heartbeat_then_exact_admission_wait(self):
        with patch.object(self.path.admission, "submit", wraps=self.path.admission.submit) as submit:
            self.assertTrue(self.gate.try_acquire("fixture"))
            try:
                response = self.fixture.request(stream=True).getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(response.readline(), b": keep-alive\n")
                self.assertEqual(response.readline(), b"\n")
                submit.assert_not_called()
                self.assertEqual(self.path.snapshot()["active_tickets"], 0)
                self.fixture.offer.assert_not_called()
            finally:
                self.gate.release("fixture")
            body = response.read()
            self.assertIn(b"queue_wait_timeout", body)
            self.assertEqual(body.count(b"data: [DONE]"), 1)
            self.assertTrue(self.fixture.finished.wait(2))
            submit.assert_called_once()
            self.assertEqual(submit.call_args.args[2], self.clock.started_at + 0.8)
        self.assertEqual(self.path.snapshot()["active_tickets"], 0)
        self.assertEqual(self.gate.snapshot()["keys"][0]["inflight"], 0)
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))
        self.fixture.infer.assert_not_called()

    def test_disconnect_during_key_wait_preserves_other_owner(self):
        self.assertTrue(self.gate.try_acquire("fixture"))
        try:
            with socket.create_connection(self.fixture.server.server_address, timeout=2) as sock:
                payload = b'{"stream":true}'
                sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: fixture\r\n"
                             b"Authorization: Bearer fixture\r\nContent-Length: "
                             + str(len(payload)).encode() + b"\r\n\r\n" + payload)
                response = http.client.HTTPResponse(sock)
                response.begin()
                self.assertEqual(response.status, 200)
                self.assertEqual(response.readline(), b": keep-alive\n")
                response.close()
                sock.shutdown(socket.SHUT_RDWR)
            self.assertTrue(self.fixture.finished.wait(2))
            self.assertEqual(self.path.snapshot()["active_tickets"], 0)
            self.assertEqual(self.gate.snapshot()["keys"][0]["inflight"], 1)
            self.assertEqual(self.fixture.budget.snapshot(), (0, 0))
            self.fixture.offer.assert_not_called()
            self.fixture.infer.assert_not_called()
        finally:
            self.gate.release("fixture")

    def test_existing_anthropic_alias_uses_same_transport(self):
        response = self.fixture.request(route="/v1/v1/messages/?beta=true").getresponse()
        self.assertEqual(response.status, 429)
        payload = json.loads(response.read())
        self.assertEqual(payload["type"], "error")
        self.assertEqual(payload["error"]["code"], "queue_wait_timeout")
        self.assertTrue(self.fixture.finished.wait(2))
        self.assertEqual(self.gate.snapshot()["keys"][0]["inflight"], 0)
        self.assertEqual(self.path.snapshot()["active_tickets"], 0)

    def test_existing_key_policy_reservations_not_borrowed(self):
        from .server import KeyLimits, api_key_limits_of
        gate = KeyLimits(api_key_limits_of({"ha": {"reserved_capacity": 1}, "other": {}}, 2),
                         lambda: 2)
        self.assertTrue(gate.try_acquire("other"))
        self.assertFalse(gate.try_acquire("other"))
        self.assertTrue(gate.try_acquire("ha"))
        gate.release("ha")
        gate.release("other")
        self.assertEqual([k["inflight"] for k in gate.snapshot()["keys"]], [0, 0])

    def test_existing_origin_denies_before_admission(self):
        self.svc.api_key = None
        response = self.fixture.request(headers={"Origin": "https://untrusted.invalid"}).getresponse()
        self.assertEqual(response.status, 403)
        response.read()
        self.assertEqual(self.path.snapshot()["active_tickets"], 0)
        self.fixture.infer.assert_not_called()

    def test_existing_auth_denies_before_admission(self):
        response = self.fixture.request(auth=False).getresponse()
        self.assertEqual(response.status, 401)
        self.assertIn(b"authentication_error", response.read())
        self.fixture.offer.assert_not_called()
        self.fixture.infer.assert_not_called()
        self.assertEqual(self.path.snapshot()["active_tickets"], 0)


class PreparedStrictSocketTests(unittest.TestCase):
    def make_fixture(self):
        return ExistingHandlerTests.make_fixture(self, guard_timeout=3.0)

    def setUp(self):
        from . import frontend
        family = patch.object(frontend, "_FAMILY", None)
        family.start()
        self.addCleanup(family.stop)
        StrictSocketTests.setUp(self, max_ticket_bytes=65536)
        self.fixture.options.update(working_allowance=48000, max_reply=24000,
                                    text_preparer=fixture_text_preparer())

    def test_prepared_request_reaches_exact_strict_admission_once(self):
        from .frontend import Event
        from .lifecycle_prepare import PreparedText
        self.path.transition(self.transition.UNLOCK)
        self.release.set()
        def infer(protocol, prepared, admitted, deadline, stopped):
            self.assertIs(type(prepared), PreparedText)
            self.assertEqual(prepared.max_new, 16)
            def events():
                yield Event("content", "prepared strict")
                yield StreamEnd(admitted, True, True, {"finish": "stop", "completion_tokens": 2})
            return StreamSource(prepared.model, len(prepared.ids), prepared.names, events())
        callback = Mock(side_effect=infer)
        self.fixture.options["infer_stream"] = callback
        req = {"stream": True, "messages": [{"role": "user", "content": "hello"}], "max_tokens": 16}
        response = self.fixture.request(body=json.dumps(req).encode()).getresponse()
        self.assertEqual(response.status, 200)
        body = response.read()
        self.assertIn(b"prepared strict", body)
        self.assertIn(b'"finish_reason": "stop"', body)
        self.assertTrue(self.fixture.finished.wait(2))
        self.assertTrue(self.driver.wait_idle(3))
        self.assertEqual(self.path.snapshot()["active_tickets"], 0)
        self.assertEqual(self.path.snapshot()["in_flight"], 0)
        self.assertEqual(self.gate.snapshot()["keys"][0]["inflight"], 0)
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))
        callback.assert_called_once()
        self.fixture.infer.assert_not_called()


class MockServiceSocketTests(unittest.TestCase):
    def make_fixture(self):
        return ExistingHandlerTests.make_fixture(self, guard_timeout=3.0)

    def setUp(self):
        from .lifecycle_run import MockServiceSource
        PreparedStrictSocketTests.setUp(self)
        self.source = MockServiceSource(self.path, self.fixture.options["text_preparer"],
                                        "real loop answer")
        self.fixture.options["infer_stream"] = self.source

    def request(self, req=None, route="/v1/chat/completions"):
        self.fixture.finished.clear()
        if req is None:
            req = {"stream": True, "messages": [{"role": "user", "content": "hello"}],
                   "reasoning_effort": "off", "max_tokens": 64}
        response = self.fixture.request(route=route, body=json.dumps(req).encode()).getresponse()
        body = response.read()
        self.assertTrue(self.fixture.finished.wait(2))
        self.assertTrue(self.driver.wait_idle(3))
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))
        self.assertEqual(self.gate.snapshot()["keys"][0]["inflight"], 0)
        return response.status, body

    def load(self):
        self.release.set()
        self.path.transition(self.transition.UNLOCK)
        result = self.path.transition(self.transition.LOAD)
        self.driver.offer(result)
        self.assertTrue(self.driver.wait_idle(3))
        self.assertIsNone(self.driver.snapshot()["failure"])

    def admitted(self, ticket_id="direct"):
        result = self.path.admission.submit(ticket_id, 64, time.monotonic() + 10)
        self.assertEqual(result.result.code.value, "ok")
        self.assertIsNotNone(result.admitted)
        return result.admitted

    def test_real_service_loop_all_three_protocols_without_legacy_admission(self):
        svc, engine = self.source.service, self.source.engine
        self.release.set()
        self.path.transition(self.transition.UNLOCK)
        fixtures = (
            ("/v1/chat/completions", {"stream": True, "messages": [{"role": "user", "content": "hello"}],
                                     "reasoning_effort": "off", "max_tokens": 64}, b"data: [DONE]"),
            ("/v1/responses", {"stream": True, "input": "hello", "reasoning": {"effort": "off"},
                                "max_output_tokens": 64}, b"response.completed"),
            ("/v1/messages", {"stream": True, "messages": [{"role": "user", "content": "hello"}],
                               "thinking": {"type": "disabled"}, "max_tokens": 64}, b"message_stop"),
        )
        with patch.object(svc, "run", side_effect=AssertionError("legacy run")), \
                patch.object(svc, "prepare", side_effect=AssertionError("legacy preparation")), \
                patch.object(svc, "ensure_loaded", side_effect=AssertionError("legacy load")), \
                patch.object(svc, "reserve_inference", side_effect=AssertionError("legacy admission")), \
                patch.object(svc, "fifo", Mock(spec=["acquire", "release"])) as fifo, \
                patch.object(engine, "generate", wraps=engine.generate) as generate:
            for route, req, terminal in fixtures:
                with self.subTest(route=route):
                    status, body = self.request(req, route)
                    self.assertEqual(status, 200)
                    self.assertIn(terminal, body)
                    frames = [json.loads(line[6:]) for line in body.splitlines()
                              if line.startswith(b"data: {")]
                    self.assertTrue(frames)
                    # The actual token loop can emit one character per delta.
                    self.assertIn("real loop answer", "".join(
                        str(item.get("delta", {}).get("text", "")) if isinstance(item.get("delta"), dict) else
                        str(item.get("delta", "")) for item in frames) if route != "/v1/chat/completions" else
                        "".join(c.get("delta", {}).get("content", "") for item in frames
                                for c in item.get("choices", [])))
                    self.assertEqual(self.path.snapshot()["active_tickets"], 0)
                    self.assertEqual(self.path.snapshot()["in_flight"], 0)
                    self.assertEqual(svc.status["queued"], 0)
                    self.assertFalse(svc.status["busy"])
                    self.assertEqual(svc.terminal_requests, {})
            self.assertEqual(generate.call_count, 3)
            fifo.acquire.assert_not_called()
            fifo.release.assert_not_called()
        self.assertEqual(svc.totals["requests"], 3)
        self.assertFalse(self.source._failed)
        self.fixture.infer.assert_not_called()

    def test_invocation_claim_rejects_stale_and_duplicate_attempt(self):
        from .lifecycle_adapter import AdmittedAttempt, TicketAttempt
        self.load()
        admitted = self.admitted()
        claim = self.path.admission.claim_inference
        self.assertEqual(claim(AdmittedAttempt(admitted.attempt, admitted.generation + 1)).code.value, "stale")
        self.assertEqual(claim(AdmittedAttempt(TicketAttempt(admitted.attempt.ticket_id, "stale"),
                                             admitted.generation)).code.value, "stale")
        self.assertEqual(claim(admitted).code.value, "ok")
        self.assertEqual(claim(admitted).code.value, "conflict")
        self.assertEqual(self.path.snapshot()["in_flight"], 1)
        self.assertEqual(self.path.admission.complete(admitted, physical_finished=True,
                                                      success=False).code.value, "ok")
        self.assertEqual(claim(admitted).code.value, "not_found")

    def test_invocation_claim_is_atomic_across_callers(self):
        self.load()
        admitted = self.admitted()
        barrier = threading.Barrier(3)
        outcomes = Queue()
        def claim():
            barrier.wait(timeout=2)
            outcomes.put(self.path.admission.claim_inference(admitted).code.value)
        workers = [threading.Thread(target=claim) for _ in range(2)]
        for worker in workers:
            worker.start()
        try:
            barrier.wait(timeout=2)
        finally:
            for worker in workers:
                worker.join(3)
                self.assertFalse(worker.is_alive())
        self.assertEqual(sorted([outcomes.get(timeout=1), outcomes.get(timeout=1)]), ["conflict", "ok"])
        self.assertEqual(self.path.admission.complete(admitted, physical_finished=True,
                                                      success=False).code.value, "ok")

    def test_invocation_claim_refused_after_hold_or_cancellation(self):
        self.load()
        admitted = self.admitted("held")
        self.path.transition(self.transition.LOCK)
        self.assertEqual(self.path.admission.claim_inference(admitted).code.value, "refused")
        self.path.admission.complete(admitted, physical_finished=True, success=False)
        self.path.transition(self.transition.UNLOCK)
        admitted = self.admitted("cancelled")
        self.path.admission.cancel(admitted.attempt)
        self.assertEqual(self.path.admission.claim_inference(admitted).code.value, "refused")
        self.assertEqual(self.path.snapshot()["in_flight"], 1)
        self.path.admission.complete(admitted, physical_finished=True, success=False)

    def test_mock_backend_failure_does_not_replay_or_release_admitted_work(self):
        from .lifecycle import ResourceState
        self.release.set()
        self.path.transition(self.transition.UNLOCK)
        def fail(*args, **kwargs):
            yield ord("x")
            raise RuntimeError("fixture generation failure")
        with patch.object(self.source.engine, "generate", side_effect=fail) as generate:
            status, body = self.request()
            self.assertEqual(status, 200)
            self.assertIn(b"uncertain_inference", body)
            self.assertNotIn(b'"finish_reason": "stop"', body)
            generate.assert_called_once()
        self.assertTrue(self.source._failed)
        self.assertEqual(self.path.snapshot()["in_flight"], 1)
        self.assertIs(self.path.snapshot()["resource"], ResourceState.UNKNOWN)

    def test_legacy_nonfinite_retry_cannot_issue_second_generation(self):
        from .lifecycle import ResourceState
        from .server import EngineNonFinite
        self.release.set()
        self.path.transition(self.transition.UNLOCK)
        def fail(*args, **kwargs):
            if False:
                yield None
            raise EngineNonFinite("fixture nonfinite")
        with patch.object(self.source.engine, "generate", side_effect=fail) as generate:
            status, body = self.request()
            self.assertEqual(status, 200)
            self.assertIn(b"uncertain_inference", body)
            self.assertNotIn(b'"finish_reason": "stop"', body)
            generate.assert_called_once()
        self.assertTrue(self.source._failed)
        self.assertEqual(self.path.snapshot()["in_flight"], 1)
        self.assertIs(self.path.snapshot()["resource"], ResourceState.UNKNOWN)

    def test_mock_guard_refuses_replaced_engine_without_calling_it(self):
        self.release.set()
        self.path.transition(self.transition.UNLOCK)
        replacement = Mock()
        self.source.service.engine = replacement
        status, body = self.request()
        self.assertEqual(status, 200)
        self.assertIn(b"uncertain_inference", body)
        self.assertNotIn(b'"finish_reason": "stop"', body)
        replacement.generate.assert_not_called()
        self.assertEqual(self.path.snapshot()["in_flight"], 1)
        self.assertTrue(self.source._failed)


if __name__ == "__main__":
    unittest.main()
