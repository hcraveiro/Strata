"""Inactive text preparation for the MLR transport.

Reuse the existing protocol converters and prompt encoder without constructing
a Service, touching its caches, loading a model or acquiring a native turn.
This is a deliberately restricted text-only path, not Service.prepare parity.
The caller supplies a trusted, isolated tokenizer/template and fixed context.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

from . import frontend, responses
from .server import CTX_SLACK, Service, check_request_sampling, stop_strings, token_limit


@dataclass(frozen=True)
class PreparedText:
    """Transport-owned data; nested objects must not be mutated or retained by the producer."""

    request: dict
    ids: tuple[int, ...]
    thinking: bool
    max_new: int
    tools: list | None
    names: dict
    model: str


_COMMON = {"model", "stream", "tools", "tool_choice", "temperature", "top_p", "top_k",
           "seed", "stop"}
_FIELDS = {
    "chat": _COMMON | {"messages", "max_tokens", "max_completion_tokens", "stream_options",
                       "chat_template_kwargs", "reasoning_effort", "reasoning"},
    "anthropic": _COMMON | {"messages", "system", "max_tokens", "thinking", "output_config",
                            "stop_sequences"},
    "responses": _COMMON | {"input", "instructions", "max_output_tokens", "include",
                            "text", "store", "metadata", "parallel_tool_calls", "reasoning"},
}


class TextPreparer:
    """An isolated, non-caching view for the existing Service prompt encoder.

    Only the generic and Qwen4 rendering paths are supported. The frontend's
    process-wide family must already match the configured family; never change
    it per request. Tokenization/rendering is synchronous and trusted to
    return within its own bounds. The transport checks cancellation/deadline
    around preparation and accounts retained data, not transient heap peaks.
    """

    def __init__(self, *, tokenizer, template, model, max_context, max_prompt_tokens,
                 family=None, aliases=(), think_unasked=True):
        if type(template) is not frontend.ChatTemplate:
            raise TypeError("existing ChatTemplate required")
        if (family not in (None, "qwen4") or frontend._FAMILY != family
                or bool(template._is_qwen4) != (family == "qwen4")):
            raise ValueError("unsupported or mismatched frontend family/template")
        if (type(model) is not str or not model or type(aliases) is not tuple
                or any(type(a) is not str or not a for a in aliases)
                or type(think_unasked) is not bool):
            raise ValueError("invalid preparation configuration")
        if (type(max_context) is not int or type(max_prompt_tokens) is not int
                or max_context <= CTX_SLACK + 1
                or not 0 < max_prompt_tokens < max_context - CTX_SLACK):
            raise ValueError("invalid preparation token bounds")
        self.tok, self.template = tokenizer, template
        self.model, self.aliases = model, aliases
        self.max_context, self.max_prompt_tokens = max_context, max_prompt_tokens
        self.family, self.think_unasked = family, think_unasked
        self.literals = frontend.literal_tags(getattr(tokenizer, "control_tokens", ()))
        self.prompts = None
        self.hy4 = self.inkling = self.effort_end = False
        self.reasoning_budget_tokens = 0
        self.reasoning_budget_configured = True

    def render_prompt(self, messages, tools, kwargs):
        return Service.render_prompt(self, messages, tools, kwargs)

    def prepare(self, protocol, payload, check) -> PreparedText:
        check()
        if frontend._FAMILY != self.family:
            raise ValueError("frontend family changed")
        if protocol not in _FIELDS or set(payload) - _FIELDS[protocol]:
            raise ValueError("unsupported text preparation fields")
        req = copy.deepcopy(payload)
        if frontend.tool_choice_of(req.get("tool_choice"))[0] not in ("auto", "none"):
            raise ValueError("forced tool choice not supported in isolated preparation")
        if (req.get("store") is not None and req["store"] is not False) or (req.get("text") is not None
                and req["text"] != {"format": {"type": "text"}}):
            raise ValueError("unsupported response storage or format")
        # No hosted/custom tools or deferred tools in this initial subset.
        declared = req.get("tools")
        if declared is not None:
            if type(declared) is not list:
                raise ValueError("tools must be a list")
            for tool in declared:
                if (type(tool) is not dict or tool.get("defer_loading")
                        or tool.get("type", "function" if protocol == "anthropic" else None) != "function"):
                    raise ValueError("only ordinary function tools supported")
        names = {}
        if protocol == "chat":
            messages, tools, kwargs = frontend.openai_to_messages(req)
            new = token_limit(req.get("max_completion_tokens"), "max_completion_tokens")
            old = token_limit(req.get("max_tokens"), "max_tokens")
            max_new = new or old or 0
        elif protocol == "anthropic":
            messages, tools, kwargs = frontend.anthropic_to_messages(req, self.think_unasked)
            callable_tools, deferred = frontend.anthropic_tools(req)
            if deferred or callable_tools != tools:
                raise ValueError("deferred or added tools not supported")
            max_new = token_limit(req.get("max_tokens"), "max_tokens") or 0
        else:
            responses.check_request(req)
            items = req.get("input")
            if isinstance(items, list) and any(
                    type(item) is not dict or item.get("type", "message") not in
                    ("message", "function_call", "function_call_output") for item in items):
                raise ValueError("unsupported Responses input item")
            messages = responses.input_messages(req)
            tools, names, skipped = responses.request_tools(req)
            if skipped or any(v[2] != "function" for v in names.values()):
                raise ValueError("unsupported Responses tool")
            kwargs = responses.template_kwargs(req, {})
            max_new = token_limit(req.get("max_output_tokens"), "max_output_tokens") or 0
        frontend.require_messages(messages)
        if frontend.images_of(messages) or frontend.continuation_of(messages):
            raise ValueError("images and continuation require a separate preparation path")
        if frontend.tool_choice_of(req.get("tool_choice"))[0] == "none":
            tools = None
            names = {}
        stop_strings(req)
        check_request_sampling(req)
        # Anthropic conversion may have supplied a reasoning budget. Validate
        # it by the original service's helper, using fixed offline defaults.
        Service.reasoning_budget(self, req)
        check()
        # The real encoder preserves quoted control-token literals. It uses
        # our isolated view, never a live Service or its PromptEncoder cache.
        ids, closed = Service._encode_prompt(self, messages, tools, kwargs, store=False)
        check()
        if frontend._FAMILY != self.family:
            raise ValueError("frontend family changed")
        if (type(ids) is not list or not 0 < len(ids) <= self.max_prompt_tokens
                or any(type(i) is not int or i < 0 for i in ids)):
            raise ValueError("prepared prompt exceeds token bound or contains invalid ids")
        room = self.max_context - CTX_SLACK - len(ids)
        if room < 1 or max_new > room:
            raise ValueError("request exceeds the context window; requests are never truncated")
        thinking = frontend.thinking_enabled(kwargs) and not closed
        check()
        return PreparedText(req, tuple(ids), thinking, room if max_new <= 0 else max_new,
                            tools, names, Service.model_for(self, req))
