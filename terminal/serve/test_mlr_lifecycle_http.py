"""Loopback HTTP qualification with fake inference; strict path tests separate."""

from dataclasses import dataclass
from enum import Enum
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from queue import Queue
import socket
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from terminal.serve.lifecycle_http import IngressBudget, InferenceReply, serve_request, _serve_request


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


class SocketFixture:
    def __init__(self, path, *, strict=False):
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

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                try:
                    serve(self, fixture.path, fixture.budget,
                                  authorized=lambda h: h.headers.get("Authorization") == "Bearer fixture",
                                  offer_effects=fixture.offer, infer=fixture.infer,
                                  stopping=fixture.stop.is_set, **fixture.options)
                finally:
                    fixture.finished.set()

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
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

    def test_oversize_and_chunked_refused_before_submit(self):
        self.fixture.options["max_body"] = 32
        self.assertEqual(self.read(body=b"x" * 64)[0], 413)
        self.assertEqual(self.read(body=b"0\r\n\r\n", headers={"Transfer-Encoding": "chunked"})[0], 400)
        self.assertEqual(self.admission.calls, [])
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
        self.fixture.options["timeout"] = 0.18
        self.fixture.options["stall"] = 0.1
        with socket.create_connection(self.fixture.server.server_address, timeout=2) as sock:
            sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: fixture\r\n"
                         b"Authorization: Bearer fixture\r\nContent-Length: 100\r\n\r\n")
            # Keep each inter-byte delay below the stall timeout, but do not
            # finish the body before the request's absolute deadline.
            for _ in range(5):
                time.sleep(0.045)
                try:
                    sock.sendall(b" ")
                except OSError:
                    break
            data = b""
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
            self.assertIn(b"429", data)
            self.assertIn(b"request_deadline", data)
        self.assertEqual(self.admission.calls, [])
        self.assertEqual(self.fixture.budget.snapshot(), (0, 0))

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


class StrictSocketTests(unittest.TestCase):
    def setUp(self):
        from terminal.serve.lifecycle import Limits
        from terminal.serve.lifecycle_evidence import EffectEvidence, OwnershipObservation, ProcessObservation, RecoveryEvidence, ScopeObservation
        from terminal.serve.lifecycle_transitions import LifecycleTransitions, Transition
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
        self.fixture = SocketFixture(self.path, strict=True)
        self.addCleanup(self.fixture.close)
        self.mailbox = Queue(maxsize=1)
        self.fixture.offer.side_effect = self.mailbox.put_nowait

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


if __name__ == "__main__":
    unittest.main()
