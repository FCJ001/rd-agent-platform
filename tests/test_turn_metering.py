"""V1 request metering through LangChain's real callback dispatch (no provider or DB)."""
import asyncio
import json
from contextlib import aclosing, asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool

from src.agents import llm_factory, turn_execution
from src.api.routers import chat
from src.core import trace
from src.core.deps import UserContext
from src.core.logger import trace_id_var
from src.core.turn_meter import TurnMeter, active_meter, in_phase


class Model(llm_factory.ChatOpenAIWithFallback):
    raw_reply: str = "provider response"
    usage: dict | None = None
    timeout_primary: bool = False

    async def _primary_agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.timeout_primary:
            raise openai.APITimeoutError(request=httpx.Request("POST", "http://fixture.invalid/"))
        result = AIMessage(content=self.raw_reply, usage_metadata=self.usage)
        return ChatResult(generations=[ChatGeneration(message=result)])


def model(name, **kwargs):
    return Model(model=name, api_key="fixture", **kwargs)


@tool
async def fixture_read(secret_arg: str) -> str:
    """Read a test value."""
    return secret_arg


async def test_model_fallback_and_partial_usage_across_phases(monkeypatch):
    monkeypatch.setattr(llm_factory, "get_settings", lambda: SimpleNamespace(MODEL_FALLBACK_ENABLED=True))
    meter = TurnMeter("t1")
    primary = model("primary-alias", timeout_primary=True)
    primary.fallback = model("fallback-deployment", usage={"input_tokens": 11, "output_tokens": 4, "total_tokens": 15})
    with meter.observing():
        await in_phase("side", primary.ainvoke("private value"))
        await fixture_read.ainvoke({"secret_arg": "private value"})
    metrics = meter.finish("ok")
    assert metrics["model_calls"] == 2 and metrics["tool_calls"] == 1
    assert metrics["input_tokens"] is None and metrics["output_tokens"] is None
    assert metrics["reported_input_tokens"] == 11 and metrics["reported_output_tokens"] == 4
    first, second, tool_op = metrics["operations"]
    assert [op["name"] for op in (first, second)] == ["primary-alias", "fallback-deployment"]
    assert first["status"] == "error" and first["error_type"] == "APITimeoutError"
    assert second["phase"] == "side" and second["status"] == "ok" and second["fallback"] is True
    assert tool_op["name"] == "fixture_read" and tool_op["latency_ms"] >= 0
    assert "private value" not in json.dumps(metrics) and "provider response" not in json.dumps(metrics)


async def test_splitter_metered_outside_graph_and_concurrent_attempts_isolated(monkeypatch):
    splitter = model("splitter", raw_reply='{"answer":"","side":"日志记载了一个事件"}',
                     usage={"input_tokens": 9, "output_tokens": 4, "total_tokens": 13})
    monkeypatch.setattr(turn_execution, "build_chat_model", lambda **kwargs: splitter)

    async def one(turn_id, text):
        meter = TurnMeter(turn_id)
        with meter.observing():
            await in_phase("planning", turn_execution.split_request("听感？", text))
        return meter.finish("ok")

    active, replay = await asyncio.gather(one("a", "日志记载了一个事件"), one("b", "声音正常"))
    assert active["attempt_id"] != replay["attempt_id"]
    assert active["input_tokens"] == 9 and active["output_tokens"] == 4
    assert active["operations"][0]["phase"] == "planning"
    assert replay["model_calls"] == replay["input_tokens"] == replay["output_tokens"] == 0
    assert active_meter.get() is None


@pytest.mark.parametrize("outcome", ["ok", "partial", "failed", "cancelled"])
async def test_request_attempt_sink_and_response_share_trace(monkeypatch, outcome):
    persisted = AsyncMock()
    monkeypatch.setattr(trace, "record_turn_trace", persisted)
    monkeypatch.setattr(chat, "_get_chat_agent", AsyncMock(return_value=object()))

    @asynccontextmanager
    async def lock(_):
        yield

    monkeypatch.setattr(chat, "_chat_turn_lock", lock)
    started = asyncio.Event()

    class PendingModel(Model):
        async def _primary_agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            started.set()
            await asyncio.Event().wait()

    async def run(_agent, config, ctx, req, message):
        meter = active_meter.get()
        assert meter is config["callbacks"][0]
        meter.case_id = "case-from-receipt"
        if outcome == "cancelled":
            await PendingModel(model="interrupted", api_key="fixture").ainvoke("private prompt")
        else:
            await model("missing-usage").ainvoke("private prompt")
        if outcome == "failed":
            raise RuntimeError("private error")
        yield {"type": "done", "reply": "ok", "route": "side",
               "side_status": "failed" if outcome == "partial" else "done", "triage_pending": False}

    monkeypatch.setattr(turn_execution, "run_turn", run)
    ctx = UserContext("1", "slot-v1-trace")
    req = chat.ChatRequest(session_id=ctx.session_id, message="查资料", turn_id="retry-me")

    async def consume():
        async with aclosing(chat._slot_events(req, ctx)) as events:
            return [event async for event in events]

    token = trace_id_var.set("gateway-id-longer-than-12")
    try:
        if outcome == "failed":
            frames = [frame async for frame in chat._slot_stream(req, ctx)]
            assert "gateway-id-longer-than-12" in frames[-1] and "private error" not in frames[-1]
        elif outcome == "cancelled":
            task = asyncio.create_task(consume())
            await asyncio.wait_for(started.wait(), timeout=2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            [done] = await consume()
            assert done["trace_id"] == "gateway-id-longer-than-12"
            assert done["metering"] == persisted.await_args.args[0]["metrics"]
    finally:
        trace_id_var.reset(token)
    persisted.assert_awaited_once()
    row = persisted.await_args.args[0]
    assert row["turn_id"] == "retry-me" and row["case_id"] == "case-from-receipt"
    assert row["trace_id"] == "gateway-id-longer-than-12"
    assert row["metrics"]["status"] == outcome and row["metrics"]["input_tokens"] is None
    assert row["metrics"]["model_calls"] == row["metrics"]["usage_missing_calls"] == 1
    assert row["thread_prompt_tokens"] is None
    if outcome == "cancelled":
        assert row["metrics"]["operations"][0]["status"] == "cancelled"


async def test_guardrail_retry_is_charged_twice():
    from src.agents.guardrail import with_retry_feedback

    meter = TurnMeter("guardrail")
    llm = model("extractor", usage={"input_tokens": 12, "output_tokens": 3, "total_tokens": 15})

    async def generate(feedback):
        llm.raw_reply = "{}" if feedback else "malformed"
        return await llm.ainvoke("task")

    with meter.observing():
        await with_retry_feedback(generate, lambda r: json.loads(r.content), label="test")

    metrics = meter.finish("ok")
    assert [op["guardrail_attempt"] for op in metrics["operations"]] == [1, 2]
    assert metrics["model_calls"] == 2 and metrics["input_tokens"] == 24 and metrics["output_tokens"] == 6
