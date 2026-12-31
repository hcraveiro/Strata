"""Explicit offline bridge to the real Service generation loop.

Only the original in-process MockEngine and ByteTokenizer are accepted. No
listener, native engine, vision or runtime option is provided. A coordinator
claim is a one-shot logical permission, not proof of native start or finish.
"""

from __future__ import annotations

from contextlib import closing
from inspect import GEN_CLOSED, getgeneratorstate
import math
import threading
from types import GeneratorType

from . import frontend
from .lifecycle_adapter import AdmittedAttempt
from .lifecycle_http import StreamEnd, StreamSource
from .lifecycle_prepare import PreparedText, TextPreparer
from .lifecycle_transitions import LifecycleTransitions
from .server import ByteTokenizer, MockEngine, Service


class _RequestCancel(threading.Event):
    def __init__(self, path, admitted, stopped):
        super().__init__()
        self._path, self._admitted, self._stopped = path, admitted, stopped

    def is_set(self):
        return (super().is_set() or self._stopped()
                or self._admitted.attempt in self._path.admission.pending_cancellations())


class _MockInvocation:
    def __init__(self, owner, prepared, admitted, cancel):
        self.owner, self.prepared, self.admitted, self.cancel = owner, prepared, admitted, cancel
        self.entered = self.claimed = False
        self.generator = None

    def validate_service(self, svc):
        if (svc is not self.owner.service or type(svc) is not Service
                or svc.engine is not self.owner.engine or type(svc.engine) is not MockEngine
                or getattr(svc.engine, "batch", 0) or svc.vision is not None
                or svc.opencc is not None or svc.mcp is not None or svc.images is not None
                or svc.key_limits is not None or svc.keep_awake is not None
                or svc.tok is not self.owner.preparer.tok
                or svc.template is not self.owner.preparer.template
                or svc.family is not None or frontend._FAMILY is not None
                or svc.tool_markup_retry or svc.reasoning_close_retry
                or svc.reasoning_loop_recovery or svc.think_eos_ban
                or any(getattr(svc.embeddings, name, None) is not None
                       for name in ("path", "keys", "hy4", "inkling"))):
            raise RuntimeError("offline mock service identity or configuration changed")

    def validate_entry(self, svc, ids, thinking, tools, max_new, sampling, cancel,
                       force, declared_only, deferred, raw):
        self.validate_service(svc)
        p = self.prepared
        if (self.entered or self.cancel is not cancel or tuple(ids) != p.ids
                or thinking is not p.thinking or tools is not None
                or max_new != p.max_new or sampling != p.request
                or force is not None or declared_only or deferred or raw):
            raise RuntimeError("invalid prepared mock invocation")
        self.entered = True

    def claim(self, svc, prompt, max_new, cancel, embeddings):
        self.validate_service(svc)
        if (not self.entered or self.claimed or self.cancel is not cancel
                or tuple(prompt) != self.prepared.ids or max_new != self.prepared.max_new
                or embeddings is not None or cancel.is_set()):
            raise RuntimeError("mock invocation refused; no second generation pass")
        result = self.owner.path.admission.claim_inference(self.admitted)
        if result.code.value != "ok":
            raise RuntimeError("exact invocation permission refused")
        self.claimed = True

    def record_generator(self, gen):
        if not self.claimed or self.generator is not None or type(gen) is not GeneratorType:
            raise RuntimeError("unexpected mock generation iterator")
        self.generator = gen

    def closed_mock_generation(self):
        return (self.claimed and self.generator is not None
                and getgeneratorstate(self.generator) == GEN_CLOSED)


class MockServiceSource:
    """Own a dedicated single-turn Service, never an externally supplied live one.

    It runs the original token loop, parser, stop matching and accounting.
    Only a single generation pass of plain text is supported. A nonblocking
    ownership latch detects accidental concurrent use rather than queuing.
    Abnormal exit quarantines this fixture; closing a generator does not
    establish native completion. The HTTP transport owns terminal reporting.
    """

    def __init__(self, path, preparer, script):
        if type(path) is not LifecycleTransitions or type(preparer) is not TextPreparer:
            raise TypeError("strict transition path and isolated preparer required")
        if (path._coordinator.limits.max_in_flight != 1
                or type(preparer.tok) is not ByteTokenizer
                or preparer.family is not None or frontend._FAMILY is not None
                or type(script) is not str or len(script) > 4096):
            raise ValueError("single-turn generic mock fixture required")
        self.path, self.preparer = path, preparer
        self.engine = MockEngine(preparer.tok, script, max_context=preparer.max_context)
        self.service = Service(self.engine, preparer.tok, preparer.template,
                               model_name=preparer.model, fit_max_tokens=False)
        self.service.aliases = list(preparer.aliases)
        self.service.answer_room = False
        self.service.tool_markup_retry = False
        self._owner = threading.Lock()
        self._failed = False

    def __call__(self, protocol, prepared, admitted, deadline, stopped):
        if (protocol not in ("chat", "responses", "anthropic")
                or type(prepared) is not PreparedText or type(admitted) is not AdmittedAttempt
                or type(deadline) not in (int, float) or not math.isfinite(deadline)
                or prepared.tools is not None or prepared.names
                or prepared.model != self.service.model_for(prepared.request)
                or not 0 < len(prepared.ids) <= self.preparer.max_prompt_tokens
                or not 0 < prepared.max_new <= self.preparer.max_context - len(prepared.ids)):
            raise ValueError("unsupported prepared mock request")
        return StreamSource(prepared.model, len(prepared.ids), prepared.names,
                            self._events(prepared, admitted, lambda: stopped()
                                         or self.path._coordinator._clock() >= deadline))

    def _events(self, prepared, admitted, stopped):
        if not self._owner.acquire(blocking=False):
            raise RuntimeError("mock service already owned")
        healthy = False
        try:
            if self._failed:
                raise RuntimeError("mock service quarantined")
            cancel = _RequestCancel(self.path, admitted, stopped)
            guard = _MockInvocation(self, prepared, admitted, cancel)
            done = None
            # This bypasses only the legacy queue/load path in the explicit
            # mock seam. The transport already owns key and ticket admission.
            with closing(self.service._run(list(prepared.ids), prepared.thinking, None,
                                           prepared.max_new, prepared.request, cancel,
                                           _mlr_mock=guard)) as run:
                for kind, item in run:
                    if done is not None:
                        raise RuntimeError("unexpected data after Service terminal")
                    if kind == "event":
                        yield item
                    elif kind == "ping":
                        yield None
                    elif kind == "done" and type(item) is dict:
                        done = item
                    else:
                        raise RuntimeError("unexpected Service event")
            guard.validate_service(self.service)
            if done is None or not guard.closed_mock_generation():
                raise RuntimeError("missing exact mock completion")
            # This is evidence for an in-process scripted generator only.
            # Do not translate it into evidence about a native engine.
            success = done.get("finish") in ("stop", "length") and not cancel.is_set()
            healthy = True
            yield StreamEnd(admitted, True, success, done)
        finally:
            if not healthy:
                self._failed = True
            self._owner.release()
