"""Opt-in Redis Stack checkpoint test. Configure an isolated CASE_TEST_REDIS_URL."""

import os
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.redis import AsyncRedisSaver
from fastapi import HTTPException

from src.agents.triage import session_graph
from src.agents import turn_execution
from tests import test_orchestrator_subgraph as harness

bare_supervisor = harness.bare_supervisor
triage_io = harness.triage_io


@pytest.mark.integration
@pytest.mark.parametrize(
    "already_committed", [False, True], ids=["before-projection-write", "after-projection-write"]
)
async def test_nested_redis_publish_retry(qualified_redis, triage_io, monkeypatch, already_committed):
    url = qualified_redis
    case = "case-" + uuid4().hex
    thread = "slot1:" + uuid4().hex
    receipts = {}
    fail = True
    turns = {}

    async def get_turn(ctx, turn, fingerprint=None):
        receipt = turns.get(turn)
        if receipt and fingerprint is not None:
            assert receipt["fingerprint"] == fingerprint
        return receipt

    async def create_turn(ctx, turn, fingerprint, plan):
        assert turn not in turns
        turns[turn] = {"case_id": case, "plan": plan, "steps": {}, "fingerprint": fingerprint}
        return turns[turn]

    async def finish_step(ctx, turn, step, result):
        assert step not in turns[turn]["steps"]
        turns[turn]["steps"][step] = result

    async def get_view(ctx, case_id):
        assert case_id == case
        return receipts.get("answer") or receipts["open"]

    async def accepted(ctx, case_id):
        return []

    for name, method in (
        ("get_turn", get_turn),
        ("load_or_create_turn", create_turn),
        ("finish_step", finish_step),
        ("get_case_view", get_view),
        ("accepted_findings", accepted),
    ):
        monkeypatch.setattr(turn_execution.case_store, name, method)
    monkeypatch.setattr(turn_execution, "triage_gate", nullcontext)

    async def run_answer(graph, turn_id):
        request = SimpleNamespace(message="声音正常", case_id=case, question_id=prompt["question_id"])
        context = replace(harness._ctx(), turn_id=turn_id, case_id=case, slot_mode=True)
        return [
            event
            async for event in turn_execution.run_turn(graph, config, context, request, request.message)
        ]

    async def persist(view, operation):
        nonlocal fail
        if operation == "answer" and fail:
            fail = False
            if already_committed:
                receipts[operation] = view
            raise ConnectionError("simulated application projection write failure")
        assert receipts.setdefault(operation, view) == view

    monkeypatch.setattr(session_graph, "_save_projection", persist)
    config = {"configurable": {"case_id": case, "thread_id": thread, "turn_id": "open"}}
    try:
        async with AsyncRedisSaver.from_conn_string(
            url, ttl={"default_ttl": 10, "refresh_on_read": True}
        ) as saver:
            monkeypatch.setattr(harness, "MemorySaver", lambda: saver)
            graph, _, _ = await harness._build(triage_io, json_script=['{"proposals":[]}'] * 2)
            await graph.ainvoke(
                {"messages": [HumanMessage(content="中控屏黑屏", id="open")]},
                config,
                context=harness._ctx(),
                durability="sync",
            )
            parked = await graph.aget_state(config)
            prompt = session_graph._pending_interrupt(parked)
            assert prompt["question_id"] == receipts["open"]["pending"]["question_id"]
            assert parked.next == ("triage",)
            assert await session_graph.read_case_checkpoint(graph, config, parked) == (prompt, None)
            config["configurable"]["turn_id"] = "answer"
            with pytest.raises(ConnectionError):
                await run_answer(graph, "answer")
            assert turns["answer"]["steps"] == {}

        # A newly assembled graph plus a fresh saver/client simulates process restart.
        async with AsyncRedisSaver.from_conn_string(url) as saver:
            monkeypatch.setattr(harness, "MemorySaver", lambda: saver)

            graph, model, _ = await harness._build(
                triage_io, supervisor_script=[AIMessage(content="已处理。")]
            )
            parent = await graph.aget_state(config)
            assert parent.next == ("triage",)
            assert session_graph._pending_interrupt(parent)["question_id"] == prompt["question_id"]
            assert parent.tasks[0].name == "triage"
            assert parent.tasks[0].error
            nested = await graph.aget_state(config, subgraphs=True)
            child = nested.tasks[0].state
            assert await session_graph.read_case_checkpoint(graph, config, parent) == ({}, "answer")
            assert child.next == ("case_publish",)
            assert child.values["case_input"]["turn_id"] == "answer"
            assert child.values["case_view"]["round"] == 1
            assert child.values["case_view"]["pending"] is None
            assert ("answer" in receipts) == already_committed
            with pytest.raises(HTTPException) as rejected:
                await run_answer(graph, "another-turn")
            assert rejected.value.status_code == 409
            assert "another-turn" not in turns
            events = await run_answer(graph, "answer")
            final = events[-1]
            assert final["type"] == "done" and final["triage_pending"] is False
            assert final["case_view"]["revision"] == 2
            assert final["reply"] == turns["answer"]["steps"]["main"]["reply"]
            assert (await run_answer(graph, "answer"))[-1] == final
            assert model.calls == 0
            assert "answer" in receipts
            assert receipts["answer"]["round"] == 1
            assert receipts["answer"]["applied_turn_ids"] == ["open", "answer"]
            finished = await graph.aget_state(config)
            assert not finished.next and not session_graph._pending_interrupt(finished)
    finally:
        async with AsyncRedisSaver.from_conn_string(url) as saver:
            await saver.adelete_thread(thread)


@pytest.fixture
def qualified_redis():
    url = os.getenv("CASE_TEST_REDIS_URL")
    if not url:
        pytest.skip("Set CASE_TEST_REDIS_URL to a disposable Redis Stack instance.")
    return url
