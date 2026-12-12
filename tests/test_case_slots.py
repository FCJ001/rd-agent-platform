"""新版案件分诊：来源约束、有效观察投影与图的真实 interrupt/resume 契约。"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from src.agents.triage import session_graph as sg, slots
from tests import test_orchestrator_subgraph as harness
from tests.test_orchestrator_subgraph import _build, _ctx

# Use the same memory checkpointer and mocked external I/O as the legacy graph tests.
bare_supervisor = harness.bare_supervisor
triage_io = harness.triage_io


def observe(previous, text, turn_id, *, user="u1", window="current", target="audio_during_blackout"):
    return slots.merge_observations(
        previous, slots._rules(text, target), text=text, turn_id=turn_id, user_id=user, window=window
    )


@pytest.mark.parametrize(("text", "expected"), [
    ("仪表盘黑屏", ["仪表黑屏"]),
    ("中控正常，副驾娱乐屏偶发黑屏", ["副驾娱乐屏黑屏"]),
    ("没有出现中控屏黑屏", []),
    ("不是中控屏黑屏，是仪表盘黑屏", ["仪表黑屏"]),
    ("手机黑屏", ["手机黑屏"]),
])
def test_other_displays_and_denials_do_not_start_console_diagnosis(text, expected):
    values = slots.effective_slots(observe([], text, "t1", target=None))
    assert values["symptoms"]["values"] == expected
    assert slots.select_next_slot(values, [], [], 0) != "audio_during_blackout"
    assert "听感" not in slots.recommendation(values, [], [])
    assert "中控屏黑屏" not in slots.project_evidence(values, "", [])["confirmed_phenomena"]
    shortened = {"slot_id": "symptoms", "values": ["中控屏黑屏"], "quote": "黑屏"}
    assert not slots.merge_observations([], [shortened], text=text, turn_id="t2", user_id="u")


def test_cold_start_and_negative_recovery_survive_extraction():
    text = "仪表盘正常但中控黑屏，冷车启动后出现，重启后没有恢复"
    values = slots.effective_slots(observe([], text, "t1", target=None))
    assert values["onset_context"]["status"] == "known"
    assert values["onset_context"]["values"] == ["冷车启动"]
    assert values["recovery"]["values"] == ["仍未恢复"]
    assert slots.select_next_slot(values, [], [], 0) == "audio_during_blackout"
    wrong = {"slot_id": "recovery", "values": ["重启恢复"], "quote": "恢复"}
    assert not slots.merge_observations([], [wrong], text=text, turn_id="t2", user_id="u")


def test_evidence_correction_history_and_window_conflict():
    first = observe([], "我确认声音没断", "t1")
    assert observe(first, "我确认声音没断", "t1") == first
    changed = observe(first, "更正，看了录像，声音也中断了", "t2")
    assert len(changed) == 2
    assert changed[1]["supersedes"] == [first[0]["observation_id"]]
    assert changed[1]["source_type"] == "recording"
    audio = slots.effective_slots(changed)["audio_during_blackout"]
    assert (audio["status"], audio["values"]) == ("known", [slots.INTERRUPTED])
    other = observe(changed, "我听到声音正常", "t3", user="u2")
    assert slots.effective_slots(other)["audio_during_blackout"]["status"] == "conflict"
    later = observe(changed, "声音正常", "t4", window="another-reproduction")
    assert slots.effective_slots(later)["audio_during_blackout"] == audio


def test_scan_and_uncertainty_evidence_semantics():
    assert (
        slots.effective_slots(observe([], "没扫过", "a", target="dtc_codes"))["dtc_codes"]["status"]
        == "uncertain"
    )
    clear = slots.effective_slots(observe([], "已扫描且无故障码", "b"))
    assert clear["dtc_codes"]["values"] == [slots.SCAN_CLEAR]
    reported = slots.effective_slots(observe([], "读到 U0155", "c"))
    assert reported["dtc_codes"]["values"] == ["U0155"]
    assert slots.project_evidence(clear, "", [])["dtc_codes"] == []
    assert (
        slots.effective_slots(observe([], "好像声音正常，不过记不清", "d"))["audio_during_blackout"][
            "status"
        ]
        == "uncertain"
    )
    assert (
        slots.effective_slots(observe([], "日志说，声音正常", "e"))["audio_during_blackout"]["status"]
        == "missing"
    )


def test_evidence_projection_rebuilds_only_current_polarity():
    rows = observe([], "中控屏黑屏，声音正常", "first")
    old = slots.project_evidence(slots.effective_slots(rows), "中控屏显示异常\n音频中断", [])
    assert old["denied_phenomena"] == ["音频中断"]
    rows = observe(rows, "更正，看了录像，声音也中断了", "second")
    new = slots.project_evidence(slots.effective_slots(rows), "中控屏显示异常\n音频中断", [])
    assert new["denied_phenomena"] == []
    assert new["confirmed_phenomena"] == ["中控屏显示异常", "音频中断"]


def test_model_candidates_require_original_quote_and_eligible_source():
    p = {
        "slot_id": "audio_during_blackout",
        "action": "assert",
        "values": [slots.CONTINUOUS],
        "quote": "声音正常",
    }
    for text in [
        "日志写了声音正常",
        "第三方报告说，声音正常",
        "这是另一辆车的声音正常",
        "黑屏后媒体心跳仍在",
    ]:
        assert slots.merge_observations([], [p], text=text, turn_id="1", user_id="u") == []


@pytest.fixture
def saved_views(monkeypatch):
    saved = []

    async def save(view, turn_id):
        saved.append((view, turn_id))

    monkeypatch.setattr(sg, "_save_projection", save)
    return saved


async def open_case(triage_io, text):
    # Include original text in handoff exactly as the tool's contract specifies.
    script = [
        AIMessage(
            content="", tool_calls=[{"name": "call_triage_agent", "args": {"message": text}, "id": "c1"}]
        ),
        AIMessage(content="已处理本次分诊。"),
    ]
    graph, llm, _ = await _build(triage_io, json_script=['{"proposals":[]}'] * 6, supervisor_script=script)
    cfg = {"configurable": {"case_id": "case-a", "turn_id": "turn-open", "thread_id": "u:s"}}
    result = await graph.ainvoke({"messages": [HumanMessage(content=text)]}, config=cfg, context=_ctx())
    return graph, llm, cfg, result


async def test_graph_multislot_skips_audio_and_unknown_concludes(triage_io, saved_views):
    _, model, _, result = await open_case(triage_io, "中控黑屏，音乐一直在放，重启能好")
    assert not result.get("__interrupt__")
    first = saved_views[-1][0]
    assert first["slots"]["recovery"]["values"] == ["重启恢复"]
    assert first["slots"]["audio_during_blackout"]["values"] == [slots.CONTINUOUS]
    assert first["phase"] == "concluded"
    assert result["messages"][-1].content == first["suggestion"]
    assert model.calls == 1


async def test_committed_question_and_unrelated_correction_then_response(triage_io, saved_views):
    graph, model, cfg, result = await open_case(triage_io, "中控黑屏，重启后恢复")
    pending = result["__interrupt__"][0].value
    assert pending["question_id"] == saved_views[-1][0]["pending"]["question_id"]

    def answer(turn, text, **changes):
        return Command(resume={**pending, "turn_id": turn, "answer": text, **changes})

    fixed = await graph.ainvoke(answer("fix", "更正，是自行恢复", action="correct"), cfg, context=_ctx())
    assert fixed["__interrupt__"][0].value == pending
    assert saved_views[-1][0]["round"] == 0
    finding = {
        "report_id": 1,
        "finding_id": "f14",
        "source_ref": "LOG-17:L14",
        "category": "display_reconnect",
        "adopted": True,
        "alignment": "in_window",
    }
    result = await graph.ainvoke(
        answer("answer", "声音没断", findings=[finding], revision=3), cfg, context=_ctx()
    )
    assert not result.get("__interrupt__")
    view, turn = saved_views[-1]
    assert turn == "answer" and view["revision"] == 4
    assert view["pending"] is None and view["round"] == 1
    assert "优先检查显示链路" in view["suggestion"]
    assert model.calls == 3 and view["applied_turn_ids"] == ["turn-open", "fix", "answer"]
    assert view["slots"]["recovery"]["values"] == ["自行恢复"]


async def test_unknown_never_inferred_from_log_and_review_changes_snapshot(triage_io, saved_views):
    graph, _, cfg, result = await open_case(triage_io, "车机黑屏")
    p = result["__interrupt__"][0].value
    beat = {"report_id": 1, "finding_id": "f13", "category": "media_heartbeat", "adopted": True, "alignment": "in_window"}
    await graph.ainvoke(
        Command(resume={**p, "answer": "记不清", "turn_id": "u", "findings": [beat]}), cfg, context=_ctx()
    )
    before = saved_views[-1][0]
    assert before["slots"]["audio_during_blackout"]["status"] == "uncertain"
    assert not before["pending"] and "补采" in before["suggestion"]
    # No creation of a new graph / user-answer round on a concluded case review.
    from tests.test_orchestrator_subgraph import _ScriptedLLM, _fake_db_factory
    from src.agents.triage.graph import TriageDeps

    deps = TriageDeps(_ScriptedLLM(['{"proposals":[]}']), None, _fake_db_factory)
    after = await sg.review_case_projection(
        before,
        case_id="case-a",
        turn_id="fix",
        findings=[beat],
        correction="更正，看了录像，音乐也断了",
        deps=deps,
    )
    assert "主机整体异常" in after["suggestion"] and "补采" in before["suggestion"]
    assert after["round"] == before["round"] and after["revision"] == before["revision"] + 1
    assert (
        await sg.review_case_projection(after, case_id="case-a", turn_id="fix", findings=[beat], deps=deps)
        == after
    )


async def test_safety_uses_shared_guard_before_retrieval(triage_io, saved_views):
    _, _, _, result = await open_case(triage_io, "车机黑屏，车辆冒烟")
    assert not result.get("__interrupt__")
    assert "安全警示" in saved_views[-1][0]["suggestion"]
    assert triage_io["causes"] == 0


async def test_publish_retry_resumes_saved_graph_without_new_answer(triage_io, monkeypatch):
    published = {}
    fail_answer_once = True

    async def interrupt_save(view, turn):
        nonlocal fail_answer_once
        # Simulate a lost acknowledgment after the write is committed.
        previous = published.setdefault(turn, view)
        assert previous == view
        if turn == "reply" and fail_answer_once:
            fail_answer_once = False
            raise ConnectionError("acknowledgment lost")

    monkeypatch.setattr(sg, "_save_projection", interrupt_save)
    graph, model, config, result = await open_case(triage_io, "中控屏黑屏")
    answer = {**result["__interrupt__"][0].value, "answer": "声音也中断了", "turn_id": "reply"}
    with pytest.raises(ConnectionError):
        await graph.ainvoke(Command(resume=answer), config, context=_ctx())
    calls_after_commit = model.calls
    # Recover the outstanding graph task; replaying Command(resume=...) would answer twice.
    result = await graph.ainvoke(None, config, context=_ctx())
    assert not result.get("__interrupt__")
    assert model.calls == calls_after_commit
    assert list(published) == ["turn-open", "reply"]
    assert published["reply"]["round"] == 1
    assert "主机整体异常" in published["reply"]["suggestion"]


async def test_sourced_natural_language_proposal_for_onset_context():
    model = harness._ScriptedLLM(
        [
            '{"proposals":[{"slot_id":"onset_context","action":"assert",'
            '"values":["切换导航画面时"],"quote":"从音乐切到地图的一瞬间"}]}'
        ]
    )
    text = "从音乐切到地图的一瞬间"
    proposals = await slots.extract_proposals(text, None, "", model)
    rows = slots.merge_observations([], proposals, text=text, turn_id="propose", user_id="u1")
    assert model.calls == 1
    assert slots.effective_slots(rows)["onset_context"]["values"] == ["切换导航画面时"]
    assert rows[0]["quote"] == text


async def test_stale_resume_cannot_poison_valid_followup(triage_io, saved_views):
    graph, model, cfg, result = await open_case(triage_io, "中控黑屏")
    p = result["__interrupt__"][0].value
    reply = {**p, "answer": "声音正常", "turn_id": "good"}
    stale = {**reply, "question_id": "prior-question", "turn_id": "stale"}
    parked = await graph.ainvoke(Command(resume=stale), cfg, context=_ctx())
    assert parked["__interrupt__"][0].value == p
    assert model.calls == 1
    await graph.ainvoke(Command(resume=reply), cfg, context=_ctx())
    assert saved_views[-1][0]["applied_turn_ids"] == ["turn-open", "good"]
    assert saved_views[-1][0]["round"] == 1


async def test_adoption_after_close_uses_snapshot_without_model_or_db(triage_io, saved_views, monkeypatch):
    await open_case(triage_io, "中控黑屏，声音正常")
    before = saved_views[-1][0]

    def forbidden(*args, **kwargs):
        pytest.fail("report-only review must not contact external services for unchanged graph evidence")

    import src.agents.workers.triage_agent as worker

    monkeypatch.setattr(worker, "TriageAgent", forbidden)
    monkeypatch.setattr(sg, "node_query_candidates", forbidden)
    finding = {
        "finding_id": "f14",
        "report_id": 2,
        "source_ref": "LOG-17",
        "line_start": 14,
        "category": "display_reconnect",
        "adopted": True,
        "alignment": "in_window",
    }
    view = await sg.review_case_projection(before, case_id="case-a", turn_id="accept", findings=[finding])
    assert "优先检查显示链路" in view["suggestion"] and "LOG-17" in view["suggestion"]
    assert view["pending"] is None and view["round"] == before["round"]
    assert "vocabulary" not in view


async def test_handoff_uses_human_source_and_creates_new_case(triage_io, saved_views, monkeypatch):
    from dataclasses import replace
    from src.modules.alm import case_store

    called = []

    async def ensure(ctx, turn_id):
        called.append((ctx.user_id, turn_id))
        return "handoff-case"

    monkeypatch.setattr(case_store, "ensure_case", ensure)
    graph, _, _ = await _build(triage_io, json_script=['{"proposals":[]}'])
    # Existing supervisor fixture only forwards «车机黑屏». Keep the actual full observation.
    ctx = replace(_ctx(), slot_mode=True, turn_id="real-open")
    full = "中控黑屏，音乐一直在放，重启能好"
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content=full)]},
        {"configurable": {"thread_id": "real-thread"}},
        context=ctx,
    )
    assert not result.get("__interrupt__")
    view, turn = saved_views[-1]
    assert (view["case_id"], turn) == ("handoff-case", "real-open")
    assert view["slots"]["audio_during_blackout"]["values"] == [slots.CONTINUOUS]
    assert called == [(ctx.user_id, "real-open")]


async def test_external_failure_cannot_manufacture_answer():
    import httpx
    import openai

    class Offline:
        async def ainvoke(self, messages):
            raise openai.APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))

    known = await slots.extract_proposals("声音没断", "audio_during_blackout", "", Offline())
    assert known[0].values == [slots.CONTINUOUS]
    with pytest.raises(openai.APIConnectionError):
        await slots.extract_proposals("翻看设备采样后有新的判断", "audio_during_blackout", "", Offline())
    rows = observe([], "没扫过", "turn", target="audio_during_blackout")
    assert slots.effective_slots(rows)["audio_during_blackout"]["status"] == "missing"


async def test_unadopted_or_foreign_finding_cannot_change_case_direction(triage_io, saved_views):
    await open_case(triage_io, "中控黑屏，音乐正常")
    original = saved_views[-1][0]
    f = {
        "case_id": "case-a",
        "report_id": 7,
        "finding_id": "l14",
        "category": "display_reconnect",
        "adopted": False,
    }
    reviewed = await sg.review_case_projection(
        original,
        case_id="case-a",
        turn_id="review",
        findings=[f, {**f, "adopted": True, "case_id": "another-case"}],
    )
    assert reviewed["adopted_findings"] == []
    assert reviewed["suggestion"] == original["suggestion"]


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ({"all_phenomena": ["中控屏黑屏（重启后恢复）"]}, {"all_phenomena": ["黑屏自行恢复"]}, "recovery"),
        ({"dtc_matched": ["U0155"]}, {"dtc_matched": ["B1010"]}, "dtc_codes"),
        ({"all_phenomena": ["行驶中黑屏"]}, {"all_phenomena": ["冷车启动时黑屏"]}, "onset_context"),
        ({"dtc_matched": ["U0155", "U0100"]}, {"dtc_matched": ["U0100", "U0155"]}, None),
        ({"dtc_matched": ["U0155"]}, {"dtc_matched": []}, None),
        ({"fix_way": "若黑屏则重启恢复"}, {"fix_way": "等待自行恢复"}, None),
    ],
)
def test_blackout_followup_requires_a_real_candidate_difference(first, second, expected, monkeypatch):
    from src.agents.triage.state import CandidateCause
    from src.agents.triage import thresholds

    monkeypatch.setattr(thresholds, "load_policy", lambda: None)
    values = slots.effective_slots(observe([], "中控屏黑屏，声音正常", "open"))
    competing = [
        CandidateCause(code=key, name=key, confidence=0.45, **fields)
        for key, fields in [("a", first), ("b", second)]
    ]
    assert slots.select_next_slot(values, competing, [], 0) == expected
    if expected:
        values[expected]["status"] = "uncertain"
        assert slots.select_next_slot(values, competing, [expected], 1) is None
        values[expected]["status"] = "known"
        assert slots.select_next_slot(values, competing, [expected], 1) is None
        values[expected]["status"] = "missing"
        competing[0].confidence = 0.9
        assert slots.select_next_slot(values, competing, [], 1) is None


def test_blackout_recovery_answer_matches_registered_phenomenon_for_scoring():
    values = slots.effective_slots(observe([], "中控屏黑屏，重启后恢复，声音正常", "open"))
    vocabulary = "中控屏黑屏\n黑屏自行恢复\n中控屏黑屏（重启后恢复）\n空调重启后恢复"
    evidence = slots.project_evidence(values, vocabulary, [])
    assert evidence["confirmed_phenomena"] == ["中控屏黑屏", "中控屏黑屏（重启后恢复）"]
    assert slots.project_evidence(values, slots.scoring_vocabulary(vocabulary), []) == evidence


async def test_blackout_extra_question_changes_real_scoring(triage_io, saved_views, monkeypatch):
    from src.agents.triage import confidence, graph as engine, thresholds
    from src.agents.triage.state import CandidateCause

    def competing(names, business_line):
        return [
            CandidateCause(
                code=code,
                name=code,
                matched_phenomena=["中控屏黑屏"],
                base_confidence=0.34,
                all_phenomena=["中控屏黑屏", "显示卡顿", "系统死机"],
                dtc_matched=[dtc],
            )
            for code, dtc in [("a", "U0155"), ("b", "U0100")]
        ]

    monkeypatch.setattr(engine, "query_causes_by_phenomena", competing)
    monkeypatch.setattr(engine, "apply_context_weights", confidence.apply_context_weights)
    monkeypatch.setattr(thresholds, "load_policy", lambda: None)
    graph, _, cfg, first = await open_case(triage_io, "中控黑屏，音乐正常，重启能好")
    pending = first["__interrupt__"][0].value
    assert pending["slot_id"] == "dtc_codes"
    assert [c["code"] for c in saved_views[-1][0]["candidates"]] == ["a", "b"]
    final = await graph.ainvoke(
        Command(resume={**pending, "answer": "扫描读到 U0100", "turn_id": "scan"}), cfg, context=_ctx()
    )
    assert not final.get("__interrupt__")
    view = saved_views[-1][0]
    assert [c["code"] for c in view["candidates"]] == ["b", "a"]
    assert view["candidates"][0]["confidence"] > view["candidates"][1]["confidence"]


async def test_disabled_handoff_exits_cleanly_but_consultation_works(triage_io, saved_views, monkeypatch):
    from dataclasses import replace
    from src.agents import orchestrator
    from src.modules.alm import case_store

    monkeypatch.setattr(orchestrator.settings, "SLOT_TRIAGE_ENABLED", False)
    checks = []

    async def turn(ctx, turn_id):
        checks.append(turn_id)
        return {"case_id": None}

    async def cannot_create(ctx, turn_id):
        pytest.fail("disabled handoff created a new case")

    monkeypatch.setattr(case_store, "get_turn", turn)
    monkeypatch.setattr(case_store, "ensure_case", cannot_create)
    graph, model, _ = await _build(
        triage_io,
        supervisor_script=[
            AIMessage(
                content="",
                tool_calls=[{"name": "call_triage_agent", "args": {"message": "黑屏"}, "id": "d1"}],
            ),
            AIMessage(content="这里是现有研发质量工作台。"),
        ],
    )
    cfg = {"configurable": {"thread_id": "no-new-slots"}}
    ctx = replace(_ctx(), slot_mode=True, turn_id="request-diagnosis")
    paused = await graph.ainvoke({"messages": [HumanMessage(content="黑屏")]}, cfg, context=ctx)
    assert "新建槽位诊断已暂停" in paused["messages"][-1].content
    snapshot = await graph.aget_state(cfg)
    assert not snapshot.next and not snapshot.tasks and not paused.get("active_task")
    consult = await graph.ainvoke(
        {"messages": [HumanMessage(content="这个工作台是什么？")]},
        cfg,
        context=replace(ctx, turn_id="request-consultation"),
    )
    assert consult["messages"][-1].content == "这里是现有研发质量工作台。"
    assert checks == ["request-diagnosis"] and not saved_views and model.calls == 0


async def test_disabled_handoff_recovers_case_bound_in_turn_receipt(triage_io, saved_views, monkeypatch):
    from dataclasses import replace
    from src.agents import orchestrator
    from src.modules.alm import case_store

    monkeypatch.setattr(orchestrator.settings, "SLOT_TRIAGE_ENABLED", False)

    async def lookup(ctx, turn_id):
        return {"case_id": "existing"}

    async def ensure(ctx, turn_id):
        assert turn_id == "replayed"
        return "existing"

    monkeypatch.setattr(case_store, "get_turn", lookup)
    monkeypatch.setattr(case_store, "ensure_case", ensure)
    graph, _, _ = await _build(triage_io, json_script=['{"proposals":[]}'])
    cfg = {"configurable": {"thread_id": "disabled-existing"}}
    ctx = replace(_ctx(), slot_mode=True, case_id=None, turn_id="replayed")
    result = await graph.ainvoke({"messages": [HumanMessage(content="车机黑屏")]}, cfg, context=ctx)
    assert result["__interrupt__"][0].value["case_id"] == "existing"
    assert saved_views[-1][0]["pending"]["slot_id"] == "audio_during_blackout"


def test_model_quote_must_support_reported_hearing():
    sentence = "这次中控黑屏后一直没恢复，帮我梳理一下。"
    proposal = {"slot_id": "audio_during_blackout", "values": [slots.CONTINUOUS], "quote": sentence}
    assert slots.merge_observations([], [proposal], text=sentence, turn_id="u1", user_id="eng") == []
    wrong = {**proposal, "quote": "声音断了"}
    assert slots.merge_observations([], [wrong], text=wrong["quote"], turn_id="u2", user_id="eng") == []
    bare = {**proposal, "quote": "没断"}
    assert not slots.merge_observations([], [bare], text="没断", turn_id="u3", user_id="eng")
    assert slots.merge_observations([], [bare], text="没断", turn_id="u3", user_id="eng",
                                    target="audio_during_blackout")[0]["values"] == [slots.CONTINUOUS]
