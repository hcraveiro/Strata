"""Loopback HTTP qualification with fake inference; strict path tests separate."""

from dataclasses import dataclass
from enum import Enum
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from queue import Queue
import select
import socket
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from .lifecycle_http import HeaderReader, IngressBudget, InferenceReply, guarded_handler, serve_request, serve_existing_request, _serve_request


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


class StrictSocketTests(unittest.TestCase):
    def setUp(self):
        from .lifecycle import Limits
        from .lifecycle_evidence import EffectEvidence, OwnershipObservation, ProcessObservation, RecoveryEvidence, ScopeObservation
        from .lifecycle_transitions import LifecycleTransitions, Transition
        self.transition = Transition
        self.entered, self.release = threading.Event(), threading.Event()
        self.addCleanup(self.release.set)
        def scope(resource, ready=False):
            return ScopeObservation(resource, resource + "-scope", ProcessObservation.READY if ready else ProcessObservation.TERMINATED,
                                    OwnershipObservation.OWNED if ready else OwnershipObservation.RELEASED, True)
        def backend(effect):
            self.entered.set()
            if not self.release.wait(3):
                raise TimeoutError("fixture backend deadline")
            return EffectEvidence(effect, True, (scope("engine", True), scope("vision")))
        self.path = LifecycleTransitions(limits=Limits(4, 4096), clock=time.monotonic, backend=backend)
        owner = self.path.begin_recovery()
        seal = self.path.seal_recovery(owner)
        snap = self.path.snapshot()
        recovery = RecoveryEvidence(snap["incarnation"], seal, snap["engine_generation"], (scope("engine"), scope("vision")))
        self.assertEqual(self.path.reconcile_unloaded(recovery, manual_hold=False).code.value, "ok")
        self.fixture = self.make_fixture()
        self.addCleanup(self.fixture.close)
        self.mailbox = Queue(maxsize=1)
        self.fixture.offer.side_effect = self.mailbox.put_nowait

    def make_fixture(self):
        return SocketFixture(self.path, strict=True)

    def test_cold_load_dispatch_in_owned_thread_while_socket_heartbeats(self):
        self.path.transition(self.transition.UNLOCK)
        response = self.fixture.request(stream=True).getresponse()
        reservation = self.mailbox.get(timeout=2)
        errors = []
        def dispatch():
            try:
                self.path.dispatch(reservation)
            except BaseException as error:
                errors.append(error)
        driver = threading.Thread(target=dispatch)
        driver.start()
        try:
            self.assertTrue(self.entered.wait(2))
            self.assertEqual(response.readline(), b": keep-alive\n")
            self.assertEqual(response.readline(), b"\n")
            self.fixture.infer.assert_not_called()
        finally:
            self.release.set()
            driver.join(3)
        self.assertFalse(driver.is_alive())
        self.assertEqual(errors, [])
        self.assertIn(b"[DONE]", response.read())
        self.assertEqual(self.path.snapshot()["in_flight"], 0)
        self.fixture.infer.assert_called_once()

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
    def make_fixture(self):
        from .server import KeyLimits, api_key_limits_of
        self.gate = KeyLimits(api_key_limits_of({"fixture": {"name": "fixture", "max_concurrent": 1}}, 1),
                              lambda: 1)
        self.svc = SimpleNamespace(api_key="fixture", host_names={"fixture", "127.0.0.1", "localhost"},
                                   allowed_hosts=[], trusted_origins=[], cors_origins=[], key_limits=self.gate)
        self.clock = ObservedClock()
        fixture = SocketFixture(self.path, strict=True, existing=self.svc,
                                guard=dict(timeout=0.8, max_header_bytes=8192, clock=self.clock))
        fixture.options["clock"] = self.clock
        return fixture

    def test_cold_load_dispatch_in_owned_thread_while_socket_heartbeats(self):
        super().test_cold_load_dispatch_in_owned_thread_while_socket_heartbeats()
        self.assertTrue(self.fixture.finished.wait(2))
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


if __name__ == "__main__":
    unittest.main()
