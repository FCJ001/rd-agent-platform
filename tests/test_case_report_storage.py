"""Report citations can be verified without a model; the receipt test runs against PostgreSQL."""
import asyncio
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

from fastapi import HTTPException
import pytest

from src.agents.report import parser
from src.agents.report.timing import ReportTiming
from src.core.deps import UserContext
from src.modules.alm import case_store as store


LOG = "\n".join(["常规记录"] * 12 + ["媒体进程心跳", "显示服务重连"])


async def test_only_source_lines_are_citable(monkeypatch):
    def no_model():
        raise AssertionError("discrete log events require no model")

    monkeypatch.setattr(parser, "_get_llm_json", no_model)
    result = await parser.analyze_report_structured(LOG + "\n显示服务重连失败", "日志")
    assert [(f["line_start"], f["line_end"], f["category"], f["quote"]) for f in result["findings"]] == [
        (13, 13, "media_heartbeat", "媒体进程心跳"), (14, 14, "display_reconnect", "显示服务重连")]
    assert result["summary"] == await parser.analyze_report(LOG, "日志")
    assert not parser.extract_findings("未检测到媒体进程心跳\ndisplay reconnect failed")


@pytest.mark.integration
@pytest.mark.asyncio(loop_scope="session")
async def test_case_receipts_evidence_and_frozen_drafts(monkeypatch):
    from src.agents.tools.worker_tools import call_report_agent
    from src.agents.triage import session_graph
    from src.infra.db import engine
    # The suite may use different event loops. Drop idle connections left by other tests.
    await engine.dispose()
    ctx = UserContext(user_id="42", business_line="ia", session_id=uuid4().hex, turn_id="turn1")
    assert not await store.has_slot_turns(ctx)
    case = await store.load_or_create_turn(ctx, "turn1", "request", {"kind": "new"})
    assert await store.has_slot_turns(ctx) and not await store.has_slot_turns(replace(ctx, business_line="ev"))
    assert case["case_id"] is None and await store.latest_case_id(ctx) is None
    dupes = await asyncio.gather(*[store.ensure_case(ctx, "turn1") for _ in range(3)])
    case_id, = set(dupes)
    ctx = replace(ctx, case_id=case_id)
    assert (await store.get_turn(ctx, "turn1", "request"))["case_id"] == case_id
    with pytest.raises(HTTPException, match="409"):
        await store.get_turn(ctx, "turn1", "changed")

    question = {"slot_id": "audio_during_blackout", "question_id": "q1", "text": "还有声音吗？"}
    projection = {"revision": 1, "phase": "waiting", "pending": question, "slots": {}}
    await store.save_projection(case_id, projection, "turn1")
    await store.save_projection(case_id, projection, "turn1")
    with pytest.raises(HTTPException, match="409"):
        await store.save_projection(case_id, projection, "different")
    timed_log = "\n".join(["记录"] * 12 + ["09:41:12 媒体进程心跳", "09:41:13 显示服务重连", "10:05:13 显示服务重连"])
    report = await store.register_report(ctx, case_id, "LOG-17", timed_log)
    assert report == await store.register_report(ctx, case_id, "LOG-17", timed_log)
    read = await call_report_agent.coroutine(message="请看 LOG-17", runtime=SimpleNamespace(context=ctx))
    assert read.startswith('<untrusted src="report_agent">') and "L14 待核对时钟" in read
    view = await store.get_case_view(ctx, case_id)
    first = view["findings"][0]
    with pytest.raises(HTTPException, match="409"):
        await store.adopt_finding(ctx, case_id, report["report_id"], first["finding_id"], 1, first["timing_key"])
    timing = ReportTiming.model_validate({
        "incident": {"trial_id": "台架17", "start": "2026-12-04T09:41:10+08:00", "end": "2026-12-04T09:41:15+08:00"},
        "clock": {"trial_id": "台架17", "utc_offset_minutes": 480, "log_date": "2026-12-04", "correction_seconds": 0}
    })
    view = await store.set_report_timing(ctx, case_id, report["report_id"], timing)
    heartbeat, reconnect, outside = view["findings"]
    assert await store.set_report_timing(ctx, case_id, report["report_id"], timing) == view
    with pytest.raises(HTTPException, match="404"):
        await store.set_report_timing(replace(ctx, user_id="41"), case_id, report["report_id"], timing)
    assert [f["alignment"] for f in view["findings"]] == ["in_window", "in_window", "outside_window"]
    with pytest.raises(HTTPException, match="409"):
        await store.adopt_finding(ctx, case_id, report["report_id"], heartbeat["finding_id"], 1, first["timing_key"])
    with pytest.raises(HTTPException, match="409"):
        await store.adopt_finding(ctx, case_id, report["report_id"], outside["finding_id"], 1, outside["timing_key"])
    wrong_trial = timing.model_copy(update={"clock": timing.clock.model_copy(update={"trial_id": "台架18"})})
    with pytest.raises(HTTPException, match="时间基准已变更"):
        await store.set_report_timing(ctx, case_id, report["report_id"], wrong_trial)
    alternate = await store.set_report_timing(ctx, case_id, report["report_id"],
        wrong_trial.model_copy(update={"expected_timing_key": heartbeat["timing_key"]}))
    foreign = alternate["findings"][0]
    assert foreign["alignment"] == "other_trial"
    with pytest.raises(HTTPException, match="409"):
        await store.adopt_finding(ctx, case_id, report["report_id"], foreign["finding_id"], 1, foreign["timing_key"])
    await store.set_report_timing(ctx, case_id, report["report_id"],
                                  timing.model_copy(update={"expected_timing_key": foreign["timing_key"]}))
    read = await call_report_agent.coroutine(message="请看 LOG-17", runtime=SimpleNamespace(context=ctx))
    assert "L14 故障窗内" in read and "L15 故障窗外" in read
    assert not await store.accepted_findings(ctx, case_id)
    for other in [replace(ctx, user_id="41"), replace(ctx, session_id="other"), replace(ctx, business_line="ev")]:
        with pytest.raises(HTTPException, match="404"):
            await store.get_case_view(other, case_id)
        with pytest.raises(HTTPException, match="404"):
            await store.resolve_report(other, case_id, "LOG-17")
    newer = await store.register_report(ctx, case_id, "LOG-17", LOG + "\n新的记录")
    assert newer["report_id"] != report["report_id"]
    assert (await store.resolve_report(ctx, case_id, "LOG-17"))["report_id"] == report["report_id"]
    with pytest.raises(HTTPException, match="404"):
        await store.adopt_finding(ctx, case_id, newer["report_id"], reconnect["finding_id"], 1, reconnect["timing_key"])
    await asyncio.gather(*[store.adopt_finding(ctx, case_id, report["report_id"], heartbeat["finding_id"], 1, heartbeat["timing_key"])
                           for _ in range(2)])
    view = await store.get_case_view(ctx, case_id)
    assert view["revision"] == 2 and view["pending"] == question and view["slots"] == {}
    with pytest.raises(HTTPException, match="409"):
        await store.adopt_finding(ctx, case_id, report["report_id"], reconnect["finding_id"], 1, reconnect["timing_key"])

    with pytest.raises(HTTPException, match="已有采纳记录"):
        await store.set_report_timing(ctx, case_id, report["report_id"],
                                      wrong_trial.model_copy(update={"expected_timing_key": heartbeat["timing_key"]}))
    draft = await store.create_case_draft(ctx, case_id, "draft-1")
    assert draft["evidence_snapshot"]["incident_window"]["trial_id"] == "台架17"
    assert draft["evidence_snapshot"]["source_clocks"][0]["clock"]["correction_seconds"] == 0
    assert [row["finding_id"] for row in draft["evidence_snapshot"]["findings"]] == [heartbeat["finding_id"]]
    await store.save_projection(case_id, {**projection, "revision": 3, "phase": "concluded",
                                          "pending": None, "suggestion": "补充证据"}, "answer")
    async def failed_review(*args, **kwargs):
        raise RuntimeError("review unavailable")
    monkeypatch.setattr(session_graph, "review_case_projection", failed_review)
    with pytest.raises(RuntimeError, match="unavailable"):
        await store.adopt_finding(ctx, case_id, report["report_id"], reconnect["finding_id"], 3, reconnect["timing_key"])
    assert len(await store.accepted_findings(ctx, case_id)) == 1
    async def review(view, **kw):
        assert not view["pending"] and len(kw["findings"]) == 2
        return {**view, "revision": view["revision"] + 1, "suggestion": "复测显示链路"}
    monkeypatch.setattr(session_graph, "review_case_projection", review)
    result = await store.adopt_finding(ctx, case_id, report["report_id"], reconnect["finding_id"], 3, reconnect["timing_key"])
    assert result["revision"] == 4 and result["suggestion"] == "复测显示链路"
    assert await store.create_case_draft(ctx, case_id, "draft-1") == draft
    second = await store.create_case_draft(ctx, case_id, "draft-2")
    assert "L14" in second["description"] and "复测显示链路" in second["description"]
    assert draft["source_revision"] == 2 and second["source_revision"] == 4
    fresh_ctx = replace(ctx, case_id=None, turn_id="new")
    await store.load_or_create_turn(fresh_ctx, "new", "another diagnosis", {"kind": "new"})
    new_id = await store.ensure_case(fresh_ctx, "new")
    assert new_id != case_id and await store.latest_case_id(ctx) == new_id
    assert not (await store.get_case_view(ctx, new_id))["findings"]
    await engine.dispose()


@pytest.mark.integration
@pytest.mark.asyncio(loop_scope="session")
async def test_report_retry_draft_permissions_and_history(monkeypatch):
    from src.agents.tools.platform_tools import call_confirm_issue
    from src.agents.tools.worker_tools import call_report_agent
    from src.agents.triage.history import query_past_diagnoses, format_past_diagnoses

    ctx = UserContext(user_id="42", role="engineer", session_id=uuid4().hex, business_line="ia",
                      turn_id="request")
    await store.load_or_create_turn(ctx, ctx.turn_id, "请解读 LOG-17", {"kind": "side"})
    ctx.case_id = await store.ensure_case(ctx, ctx.turn_id)
    runtime = SimpleNamespace(context=ctx)
    async def read():
        return await call_report_agent.coroutine(message="LOG-17", runtime=runtime)
    async def completed():
        return await store.analyzed_in_turn(ctx, ctx.case_id, ctx.turn_id, "LOG-17")

    with pytest.raises(store.ReportStepIncomplete, match="登记"):
        await read()
    assert not await completed()
    await store.register_report(ctx, ctx.case_id, "LOG-17", LOG)
    async def failed(*args):
        raise OSError("write failure")
    with monkeypatch.context() as patch:
        patch.setattr(store, "store_analysis", failed)
        with pytest.raises(store.ReportStepIncomplete, match="引用暂不可采纳"):
            await read()
        assert not await completed()
    await read()
    assert await completed()
    assert not await store.analyzed_in_turn(ctx, ctx.case_id, "different", "LOG-17")
    assert not await store.analyzed_in_turn(ctx, ctx.case_id, ctx.turn_id, "LOG-99")

    from src.infra.db import session_scope
    from src.modules.alm.model import Phenomenon
    symptom = "回归黑屏" + uuid4().hex[:12]
    private_note = "专用备注" + uuid4().hex[:10]
    async with session_scope() as db:
        db.add(Phenomenon(code=uuid4().hex[:24], name=symptom, business_line="ia"))
    await store.save_projection(ctx.case_id, {
        "phase": "concluded", "revision": 1, "slots": {
            "symptoms": {"status": "known", "values": [symptom, private_note]},
            "audio_during_blackout": {"status": "conflict", "values": []},
            "recovery": {"status": "uncertain", "values": []},
        }, "suggestion": "核实同一时刻的音频输出。原文见 " + private_note,
        "history_suggestion": "核实同一时刻的音频输出。",
    }, "conclude")
    draft = await store.create_case_draft(ctx, ctx.case_id, "draft")
    assert "听感的观察存在分歧" in draft["description"]
    assert "恢复方式（现场未能确认）" in draft["description"]
    assert "核实同一时刻的音频输出" in draft["description"]
    async def confirm(actor):
        return await call_confirm_issue.coroutine(draft_id=draft["draft_id"],
                                                  runtime=SimpleNamespace(context=actor))
    assert "无权" in await confirm(replace(ctx, user_id="43"))
    assert "无权" in await confirm(replace(ctx, case_id="other"))
    for actor in (replace(ctx, session_id="other"), replace(ctx, business_line="ev")):
        assert "无权" in await confirm(actor)
    assert "未提交到 ALM" in await confirm(ctx)

    async def search(role, uid, line, scope):
        return await query_past_diagnoses(symptom, role=role, user_id=uid,
                                          business_line=line, scope=scope)
    for role, uid, line, scope in (("engineer", "42", "ia", "mine"),
                                    ("engineer", "43", "ia", "line")):
        result = await search(role, uid, line, scope)
        assert "阶段性排查建议：核实同一时刻的音频输出" in format_past_diagnoses(result)
        assert result["level"] == "unreviewed"
        if scope == "line":
            assert private_note not in str(result["items"])
            assert not (await query_past_diagnoses(private_note, role=role, user_id=uid,
                                                    business_line=line, scope=scope))["items"]
    for role, uid, line, scope in (("customer", "43", "ia", "line"),
                                    ("engineer", "43", "ev", "line"), ("engineer", "43", "ia", "mine")):
        assert not (await search(role, uid, line, scope))["items"]
