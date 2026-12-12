"""Measure LangChain model and tool executions during one V1 HTTP attempt.

Only names, timings, outcomes and provider usage leave the callbacks. The configure
hook also covers bare model calls outside a graph (planning and case review).
"""
import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock
from time import perf_counter
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tracers.context import register_configure_hook

active_meter = ContextVar("v1_turn_meter", default=None)
register_configure_hook(active_meter, inheritable=True)
_phase = ContextVar("v1_meter_phase", default="main")
_guardrail_attempt = ContextVar("v1_guardrail_attempt", default=None)


@contextmanager
def guardrail_attempt(number):
    token = _guardrail_attempt.set(number)
    try:
        yield
    finally:
        _guardrail_attempt.reset(token)


async def in_phase(name, coroutine):
    token = _phase.set(name)
    try:
        return await coroutine
    finally:
        _phase.reset(token)


def _elapsed(start, end):
    return max(0, round((end - start) * 1000))


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _model_result(response):
    output = response.llm_output or {}
    first = next((group[0] for group in response.generations if group), None)
    message = getattr(first, "message", None)
    metadata = getattr(message, "response_metadata", {}) or {}
    model = metadata.get("model_name") or metadata.get("model") or output.get("model_name")
    # One callback represents one input, even when the provider returns n choices.
    # Use the raw provider counters before normalized fields which may default to 0.
    raw = output.get("token_usage") or metadata.get("token_usage")
    if raw:
        return model, _count(raw.get("prompt_tokens")), _count(raw.get("completion_tokens"))
    usage = getattr(message, "usage_metadata", None) or {}
    return model, _count(usage.get("input_tokens")), _count(usage.get("output_tokens"))


class TurnMeter(BaseCallbackHandler):
    run_inline = True

    def __init__(self, turn_id):
        self.turn_id = turn_id
        self.case_id = None
        self.route = "slot"
        self.receipt_reused = None
        self.attempt_id = uuid4().hex
        self.started = perf_counter()
        self._operations = []
        self._running = {}
        self._lock = RLock()

    @contextmanager
    def observing(self):
        token = active_meter.set(self)
        try:
            yield
        finally:
            active_meter.reset(token)

    def _start(self, kind, name, run_id, **extra):
        with self._lock:
            item = dict(kind=kind, name=name, phase=_phase.get(), run_id=str(run_id), **extra)
            if kind == "model" and (attempt := _guardrail_attempt.get()) is not None:
                item["guardrail_attempt"] = attempt
            self._operations.append(item)
            self._running[run_id] = (item, perf_counter())

    def _finish(self, run_id, status, **fields):
        with self._lock:
            if pair := self._running.pop(run_id, None):
                item, started = pair
                item.update(status=status, latency_ms=_elapsed(started, perf_counter()), **fields)

    def on_chat_model_start(self, serialized, messages, *, run_id, invocation_params=None,
                            metadata=None, **kwargs):
        params = invocation_params or {}
        model = params.get("model") or params.get("model_name") or (metadata or {}).get("ls_model_name")
        self._start("model", model, run_id, input_tokens=None, output_tokens=None)

    def on_llm_end(self, response, *, run_id, **kwargs):
        model, inputs, outputs = _model_result(response)
        self._finish(run_id, "ok", input_tokens=inputs, output_tokens=outputs,
                     **({"name": model} if model else {}))

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._finish(run_id, "cancelled" if isinstance(error, asyncio.CancelledError) else "error",
                     error_type=type(error).__name__)

    def start_fallback(self, run_id, model, error):
        # The factory invokes its fallback via _agenerate/_generate; LangChain
        # emits one outer end callback for the result of that second attempt.
        with self._lock:
            if run_id in self._running:
                self.on_llm_error(error, run_id=run_id)
                self._start("model", model, run_id, fallback=True, input_tokens=None, output_tokens=None)

    def on_tool_start(self, serialized, input_str, *, run_id, name=None, **kwargs):
        self._start("tool", (serialized or {}).get("name") or name, run_id)

    def on_tool_end(self, output, *, run_id, **kwargs):
        self._finish(run_id, "error" if getattr(output, "status", None) == "error" else "ok")

    def on_tool_error(self, error, *, run_id, **kwargs):
        self.on_llm_error(error, run_id=run_id)

    def tool_names(self):
        with self._lock:
            return [op["name"] for op in self._operations if op["kind"] == "tool" and op["name"]]

    def finish(self, status, error_type=None):
        with self._lock:
            for run_id in list(self._running):
                self._finish(run_id, "cancelled" if status == "cancelled" else "incomplete")
            operations = [dict(op) for op in self._operations]
        models = [op for op in operations if op["kind"] == "model"]
        metrics = dict(
            attempt_id=self.attempt_id, status=status, receipt_reused=self.receipt_reused,
            latency_ms=_elapsed(self.started, perf_counter()), model_calls=len(models),
            tool_calls=len(operations) - len(models), operations=operations,
            usage_missing_calls=sum(op["input_tokens"] is None or op["output_tokens"] is None for op in models),
        )
        for field in ("input_tokens", "output_tokens"):
            values = [op[field] for op in models]
            metrics["reported_" + field] = sum(count for count in values if count is not None)
            metrics[field] = None if None in values else metrics["reported_" + field]
        if error_type:
            metrics["error_type"] = error_type
        return metrics


def observe_fallback(run_manager, model, error):
    meter = active_meter.get()
    if meter is not None and run_manager is not None:
        meter.start_fallback(run_manager.run_id, model, error)
