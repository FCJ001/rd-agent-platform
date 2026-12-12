"""Contracts at the boundary between the V1 chat endpoints and their two agents."""

from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from src.agents import turn_execution as execution
from src.agents.workers.side_assistant import _side_tools
from src.api.routers import chat
from src.core.deps import UserContext


@pytest.mark.parametrize(
    ("message", "answer", "side"),
    [
        ("声音正常", "声音正常", ""),
        ("先看 LOG-17", "", "先看 LOG-17"),
        ("先查一下 LOG-17，请给出显示服务最后一次事件的时间和内容。",
         "", "先查一下 LOG-17，请给出显示服务最后一次事件的时间和内容。"),
        (
            "黑屏时音乐一直在放，顺便帮我解读 LOG-17",
            "黑屏时音乐一直在放",
            "顺便帮我解读 LOG-17",
        ),
        (
            "更正，上次声音也断了，另外帮我查日志",
            "更正，上次声音也断了",
            "另外帮我查日志",
        ),
        ("看这份日志\nL13 音乐仍在播放", "", "看这份日志\nL13 音乐仍在播放"),
    ],
)
async def test_split_exact_fragments(message, answer, side):
    assert await execution.split_request("声音中断了吗？", message) == (
        answer,
        side,
        False,
    )


async def test_classifier_cannot_invent_an_answer(monkeypatch):
    fake = SimpleNamespace(
        ainvoke=AsyncMock(return_value=SimpleNamespace(content='{"answer":"音乐中断","side":"日志"}'))
    )
    monkeypatch.setattr(execution, "build_chat_model", lambda **_: fake)
    assert await execution.split_request("声音呢？", "日志记载了一个事件") == (
        "",
        "",
        True,
    )


def test_read_only_toolset_and_report_reference_scope():
    names = {tool.name for tool in _side_tools(read_only=True)}
    assert {"call_report_agent", "call_knowledge_agent"} <= names
    assert (
        not {
            "call_triage_agent",
            "call_create_issue",
            "call_confirm_issue",
            "call_close_issue",
            "call_link_issue",
        }
        & names
    )
    assert execution.report_references("查 ISO-26262 规范", {}) == set()
    assert execution.report_references("看 log-17", {}) == {"LOG-17"}
    assert execution.report_references("解读 benchA", {"reports": [{"source_ref": "BENCHA"}]}) == {
        "BENCHA"
    }


def pending_snapshot():
    interrupt = SimpleNamespace(
        value={"case_id": "c1", "question_id": "q1", "question": "黑屏时音乐正常吗？"}
    )
    task = SimpleNamespace(interrupts=[interrupt])
    return SimpleNamespace(tasks=[task], next=("triage",), values={})


def test_checkpoint_namespaces_include_identity_and_line():
    ctx = UserContext("1", "slot-v1-s", business_line="ia")
    config = chat._slot_config(ctx)["configurable"]["thread_id"]
    assert chat._slot_config(replace(ctx, business_line="ev"))["configurable"]["thread_id"] != config
    assert chat._slot_config(replace(ctx, user_id="2"))["configurable"]["thread_id"] != config
    assert chat._slot_config(replace(ctx, turn_id="retry"))["configurable"]["thread_id"] == config


async def test_mixed_retry_and_replay(monkeypatch):
    ctx = UserContext("10", "slot-v1-demo", turn_id="one", slot_mode=True)
    req = chat.ChatRequest(
        session_id=ctx.session_id,
        message="音乐正常，顺便解读 LOG-17",
        case_id="c1",
        question_id="q1",
        turn_id=ctx.turn_id,
    )
    config = chat._slot_config(ctx)
    receipt = None
    view = {
        "case_id": "c1",
        "revision": 1,
        "pending": {"question_id": "q1", "text": "听感？"},
    }
    snapshots = [pending_snapshot()]
    resumes = []

    async def fetch(_ctx, turn_id, fingerprint=None):
        return receipt

    async def begin(_ctx, turn_id, fingerprint, plan):
        nonlocal receipt
        receipt = {"plan": plan, "case_id": "c1", "steps": {}}
        return receipt

    async def finish(_ctx, turn_id, name, result):
        receipt["steps"][name] = result

    class Graph:
        async def aget_state(self, config):
            return snapshots[-1]

        async def astream(self, payload, **kwargs):
            resumes.append(payload.resume)
            view.update(
                revision=2,
                pending=None,
                suggestion="检查显示链路",
                applied_turn_ids=["one"],
            )
            snapshots.append(SimpleNamespace(tasks=[], next=(), values={}))
            yield {"triage": {}}

    side = AsyncMock(return_value="L14 已发现重连")
    evidence = AsyncMock(side_effect=[False, True])
    for name, fn in {
        "get_turn": fetch,
        "load_or_create_turn": begin,
        "finish_step": finish,
        "get_case_view": AsyncMock(return_value=view),
        "accepted_findings": AsyncMock(return_value=[]),
        "analyzed_in_turn": evidence,
    }.items():
        monkeypatch.setattr(execution.case_store, name, fn)

    @asynccontextmanager
    async def gate():
        yield

    monkeypatch.setattr(execution, "triage_gate", gate)
    monkeypatch.setattr(execution, "answer_offtopic", side)

    async def run():
        return [e async for e in execution.run_turn(Graph(), config, ctx, req, req.message)]

    first = (await run())[-1]
    assert first["side_status"] == "failed" and first["case_view"]["revision"] == 2
    assert set(receipt["steps"]) == {"main"}
    second = (await run())[-1]
    replay = (await run())[-1]
    assert second == replay and second["side_status"] == "done"
    assert len(resumes) == 1 and resumes[0]["answer"] == "音乐正常"
    assert side.await_count == evidence.await_count == 2
    assert side.await_args.kwargs["read_only"] is True


async def test_stale_question_rejected_before_planning():
    with pytest.raises(HTTPException) as exc:
        await execution.plan_request("音乐正常", {"question_id": "new"}, {}, "old")
    assert exc.value.status_code == 409


async def test_old_protocol_and_pinned_custom_session(monkeypatch):
    ctx = UserContext("10", "custom")
    bound = AsyncMock(return_value=True)
    monkeypatch.setattr(execution.case_store, "has_slot_turns", bound)
    req = chat.ChatRequest(session_id="custom", message="继续")
    assert not await chat._slot_protocol(req, ctx)
    assert bound.await_count == 0
    assert await chat._slot_protocol(req.model_copy(update={"turn_id": "t"}), ctx)
    bound.assert_awaited_once_with(ctx)


async def test_source_qualifier_cannot_be_dropped(monkeypatch):
    model = SimpleNamespace(
        ainvoke=AsyncMock(return_value=SimpleNamespace(content='{"answer":"音乐正常","side":""}'))
    )
    monkeypatch.setattr(execution, "build_chat_model", lambda **_: model)
    assert await execution.split_request("你听到了什么？", "日志推测音乐正常") == ("", "", True)


async def test_enrollment_flag_allows_existing_turns(monkeypatch):
    ctx = UserContext("10", "slot-v1-test", slot_mode=True, turn_id="one")
    req = chat.ChatRequest(session_id=ctx.session_id, turn_id="one", message="查看报告 LOG-17")
    monkeypatch.setattr(execution, "get_settings", lambda: SimpleNamespace(SLOT_TRIAGE_ENABLED=False))
    monkeypatch.setattr(
        execution.case_store,
        "get_case_view",
        AsyncMock(return_value={"case_id": "c1", "phase": "concluded", "pending": None}),
    )
    monkeypatch.setattr(execution.case_store, "latest_case_id", AsyncMock(return_value="c1"))
    begin = AsyncMock(return_value={"case_id": "c1"})
    monkeypatch.setattr(execution.case_store, "load_or_create_turn", begin)
    await execution._create_receipt(req, ctx, {}, req.message, {}, "request")
    assert begin.await_args.args[-1]["kind"] == "side"
    # A generic new task still reaches the supervisor. Enrollment is decided
    # by the actual diagnosis handoff after it has chosen a tool.
    await execution._create_receipt(req, ctx, {}, "请协助查询知识库", {}, "other")
    assert begin.await_args.args[-1]["kind"] == "side"
    await execution._create_receipt(req, ctx, {}, "你好", {}, "greeting")
    assert begin.await_args.args[-1]["kind"] == "new"


@pytest.mark.parametrize("command", ["退出诊断", "切换"])
async def test_exit_and_switch_replay(monkeypatch, command):
    ctx = UserContext("10", "slot-v1-switch", case_id="c1", turn_id="parent", slot_mode=True)
    req = chat.ChatRequest(
        session_id=ctx.session_id,
        turn_id=ctx.turn_id,
        message=command,
        case_id=ctx.case_id,
        question_id="q1",
    )
    case = {"case_id": "c1", "revision": 1, "pending": {"question_id": "q1", "text": "听感？"}}
    receipts = {}
    snapshots = [pending_snapshot()]
    commands = []

    async def get(_ctx, turn_id, fingerprint=None):
        return receipts.get(turn_id)

    async def begin(_ctx, turn_id, fingerprint, plan):
        receipt = {"case_id": _ctx.case_id, "plan": plan, "steps": {}}
        receipts[turn_id] = receipt
        return receipt

    async def finish(_ctx, turn_id, name, result):
        receipts[turn_id]["steps"][name] = result

    class Graph:
        async def aget_state(self, config):
            return snapshots[-1]

        async def astream(self, payload, **kwargs):
            commands.append(payload.resume["answer"])
            case.update(
                revision=2,
                phase="exited",
                pending=None,
                suggestion="已退出本次诊断。",
                applied_turn_ids=["parent"],
            )
            snapshots.append(SimpleNamespace(tasks=[], next=(), values={}))
            yield {"triage": {}}

    @asynccontextmanager
    async def gate():
        yield

    for name, fn in {
        "get_turn": get,
        "load_or_create_turn": begin,
        "finish_step": finish,
        "get_case_view": AsyncMock(return_value=case),
        "accepted_findings": AsyncMock(return_value=[]),
        "analyzed_in_turn": AsyncMock(return_value=True),
    }.items():
        monkeypatch.setattr(execution.case_store, name, fn)
    side = AsyncMock(return_value="日志里有显示服务重连。")
    monkeypatch.setattr(execution, "answer_offtopic", side)
    monkeypatch.setattr(execution, "triage_gate", gate)
    monkeypatch.setattr(chat, "_read_switch_msg", AsyncMock(return_value="请解读 LOG-17"))
    for _ in range(2):
        events = [
            e async for e in execution.run_turn(Graph(), chat._slot_config(ctx), ctx, req, command)
        ]
        assert not events[-1]["triage_pending"]
        assert "已退出" in events[-1]["reply"]
        if command == "切换":
            assert "显示服务重连" in events[-1]["reply"]
    assert commands == ["退出诊断"]
    assert side.await_count == (1 if command == "切换" else 0)
