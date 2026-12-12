"""Durable case ownership, revisioned projections and per-turn receipts.

The triage engine computes projections. Only server-bound report versions can supply
observations. All UI reads include the authenticated user, session and business line.
"""
import hashlib
import json
from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from src.agents.report.timing import ReportTiming, correlate, has_ambiguous_days
from src.infra.db import session_scope
from src.modules.alm.model import (
    AiCaseTurn, AiFindingAdoption, AiIssueDraft, AiReportInterpretation, AiTriageCase,
)


class ReportStepIncomplete(Exception):
    """User can retry the same side step after registering the source or restoring storage."""

    def __init__(self, display):
        super().__init__(display)
        self.display = display


def _hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _timing_key(report_id, window, clock):
    return _hash(json.dumps([report_id, window, clock], sort_keys=True, separators=(",", ":")))


def _scope(model, ctx):
    return (model.user_id == str(ctx.user_id), model.session_id == ctx.session_id,
            model.business_line == ctx.business_line, model.access_version == ctx.access_version)


def _missing():
    return HTTPException(404, "该记录不存在或不属于当前案件")


async def _case(db, ctx, case_id, *, lock=False):
    stmt = select(AiTriageCase).where(AiTriageCase.case_id == case_id, *_scope(AiTriageCase, ctx))
    row = await db.scalar(stmt.with_for_update() if lock else stmt)
    if row is None:
        raise _missing()
    return row


async def _turn(db, ctx, turn_id, *, lock=False):
    stmt = select(AiCaseTurn).where(*_scope(AiCaseTurn, ctx), AiCaseTurn.turn_id == turn_id)
    return await db.scalar(stmt.with_for_update() if lock else stmt)


def _turn_view(row, message=None):
    if message is not None and row.request_hash != _hash(message):
        raise HTTPException(409, "同一 turn_id 已用于不同请求")
    return {"turn_id": row.turn_id, "case_id": row.case_id, "plan": row.plan,
            "kind": row.plan.get("kind"), "steps": row.steps}


async def has_slot_turns(ctx):
    async with session_scope() as db:
        stmt = select(AiCaseTurn.id).where(*_scope(AiCaseTurn, ctx)).limit(1)
        return await db.scalar(stmt) is not None


async def get_turn(ctx, turn_id, message=None):
    async with session_scope() as db:
        row = await _turn(db, ctx, turn_id)
        return _turn_view(row, message) if row else None


async def load_or_create_turn(ctx, turn_id, message, plan):
    case_id = getattr(ctx, "case_id", None) or None
    async with session_scope() as db:
        if case_id:
            await _case(db, ctx, case_id)
        await db.execute(insert(AiCaseTurn).values(
            user_id=str(ctx.user_id), session_id=ctx.session_id, business_line=ctx.business_line,
            access_version=ctx.access_version,
            turn_id=turn_id, case_id=case_id, request_hash=_hash(message), plan=plan, steps={},
        ).on_conflict_do_nothing(constraint="uq_case_turn"))
        row = await _turn(db, ctx, turn_id)
        if row is None or (case_id and row.case_id != case_id):
            raise HTTPException(409, "该回合与当前案件不一致")
        return _turn_view(row, message)


async def finish_step(ctx, turn_id, step, result):
    async with session_scope() as db:
        turn = await _turn(db, ctx, turn_id, lock=True)
        if turn is None:
            raise _missing()
        if step not in turn.steps:
            turn.steps = {**turn.steps, step: result}
        return _turn_view(turn)


async def ensure_case(ctx, turn_id):
    """Called by a diagnostic handoff, never merely by starting a chat turn."""
    async with session_scope() as db:
        turn = await _turn(db, ctx, turn_id, lock=True)
        case_id = (turn and turn.case_id) or getattr(ctx, "case_id", None)
        if case_id:
            return (await _case(db, ctx, case_id)).case_id
        await db.execute(insert(AiTriageCase).values(
            case_id=str(uuid4()), user_id=str(ctx.user_id), session_id=ctx.session_id,
            business_line=ctx.business_line, start_turn=turn_id, access_version=ctx.access_version,
        ).on_conflict_do_nothing(constraint="uq_case_start"))
        row = await db.scalar(select(AiTriageCase).where(
            *_scope(AiTriageCase, ctx), AiTriageCase.start_turn == turn_id))
        if row is None:
            raise HTTPException(409, "该回合与当前案件不一致")
        if turn:
            turn.case_id = row.case_id
        return row.case_id


async def latest_case_id(ctx):
    async with session_scope() as db:
        return await db.scalar(select(AiTriageCase.case_id).where(
            *_scope(AiTriageCase, ctx)).order_by(AiTriageCase.id.desc()).limit(1))


def _write_projection(case, view, operation):
    revision = int(view["revision"])
    if case.last_operation == operation and case.revision == revision:
        return
    # Redis may replay a successfully persisted engine write after PostgreSQL has
    # accepted a later observation. Reconcile by operation without reviving its snapshot.
    if revision < case.revision and operation in case.projection.get("applied_turn_ids", []):
        return
    if case.revision + 1 != revision:
        raise HTTPException(409, "案件版本已更新，请刷新再试")
    # Hydrated report and draft lists live in their own tables.
    case.projection = {k: v for k, v in view.items() if k not in ("findings", "drafts", "reports", "incident_window")}
    case.revision = revision
    case.phase = view["phase"]
    case.last_operation = operation


async def save_projection(case_id, view, turn_id):
    """Internal engine write. Never use an unverified client-supplied case ID."""
    if view.get("case_id", case_id) != case_id:
        raise HTTPException(409, "快照与案件不一致")
    async with session_scope() as db:
        case = await db.scalar(select(AiTriageCase).where(
            AiTriageCase.case_id == case_id).with_for_update())
        if case is None:
            raise _missing()
        _write_projection(case, view, turn_id)


async def _findings(db, case):
    rows = (await db.execute(select(
        AiReportInterpretation.id, AiReportInterpretation.source_ref,
        AiReportInterpretation.source_version, AiReportInterpretation.findings, AiReportInterpretation.source_clock,
    ).where(AiReportInterpretation.case_id == case.case_id).order_by(AiReportInterpretation.id))).all()
    adoptions = {(row.report_id, row.finding_id): row for row in (await db.scalars(
        select(AiFindingAdoption).where(AiFindingAdoption.case_id == case.case_id))).all()}
    result = []
    for rid, ref, version, findings, clock in rows:
        timing_key = _timing_key(rid, case.incident_window, clock)
        for finding in findings or []:
            status, event_at = correlate(finding["quote"], case.incident_window, clock)
            adoption = adoptions.get((rid, finding["finding_id"]))
            result.append({**finding, "case_id": case.case_id, "report_id": rid, "source_ref": ref,
                "source_version": version, "alignment": status, "event_at": event_at, "timing_key": timing_key,
                "adopted": bool(adoption and adoption.alignment_snapshot and status == "in_window")})
    return result


async def _case_view(db, case):
    drafts = (await db.execute(select(
        AiIssueDraft.id.label("draft_id"), AiIssueDraft.title,
        AiIssueDraft.source_revision, AiIssueDraft.status, AiIssueDraft.description, AiIssueDraft.issue_no,
    ).where(AiIssueDraft.case_id == case.case_id).order_by(AiIssueDraft.id))).mappings().all()
    reports = (await db.execute(select(
        AiReportInterpretation.id.label("report_id"), AiReportInterpretation.source_ref,
        AiReportInterpretation.source_version, AiReportInterpretation.source_clock,
    ).where(AiReportInterpretation.case_id == case.case_id).order_by(AiReportInterpretation.id))).mappings().all()
    projection = dict(case.projection)
    if any(f.get("alignment") != "in_window" for f in projection.get("adopted_findings") or []):
        projection.update(suggestion="历史报告引用待核对试验时间窗，请重新核对后采纳。",
                          history_suggestion="", adopted_findings=[])
    return {**projection, "case_id": case.case_id, "revision": case.revision,
            "phase": case.phase, "schema_version": case.schema_version,
            "incident_window": case.incident_window, "findings": await _findings(db, case),
            "drafts": [dict(d) for d in drafts], "reports": [
                {**r, "timing_key": _timing_key(r.report_id, case.incident_window, r.source_clock)} for r in reports]}


async def get_case_view(ctx, case_id):
    async with session_scope() as db:
        # Writers serialize on this row as well, keeping the hydrated view consistent.
        case = await _case(db, ctx, case_id, lock=True)
        return await _case_view(db, case)


async def accepted_findings(ctx, case_id):
    async with session_scope() as db:
        case = await _case(db, ctx, case_id)
        return [f for f in await _findings(db, case) if f["adopted"]]


def _report_info(report):
    return {"report_id": report.id, "source_ref": report.source_ref, "source_version": report.source_version}


async def register_report(ctx, case_id, source_ref, report_text, report_type="日志"):
    """Register immutable content; submitting identical bytes reuses the version."""
    async with session_scope() as db:
        await _case(db, ctx, case_id, lock=True)
        key = dict(case_id=case_id, source_ref=source_ref.upper(), source_version=_hash(report_text))
        report = await db.scalar(select(AiReportInterpretation).filter_by(**key))
        if report is None:
            report = AiReportInterpretation(**key, access_version=ctx.access_version, user_id=int(ctx.user_id), session_id=ctx.session_id,
                                            raw_text=report_text, report_type=report_type)
            db.add(report)
            await db.flush()
        return _report_info(report)


async def set_report_timing(ctx, case_id, report_id, timing: ReportTiming):
    """Set the incident for this case and the clock for this immutable source version."""
    async with session_scope() as db:
        case = await _case(db, ctx, case_id, lock=True)
        report = await db.scalar(select(AiReportInterpretation).filter_by(case_id=case_id, id=report_id))
        if report is None:
            raise _missing()
        window = timing.incident.model_dump(mode="json")
        clock = timing.clock.model_dump(mode="json")
        clock["ambiguous_days"] = has_ambiguous_days(report.raw_text or "")
        if case.incident_window == window and report.source_clock == clock:
            return await _case_view(db, case)
        if case.phase == "exited":
            raise HTTPException(409, "该诊断已退出")
        if (case.incident_window or report.source_clock or timing.expected_timing_key) and (
            timing.expected_timing_key != _timing_key(report.id, case.incident_window, report.source_clock)
        ):
            raise HTTPException(409, "时间基准已变更，请刷新案件并重新核对")
        # Independently calibrated sources may use different batch identifiers.
        # Once evidence is adopted its reference frame must remain reproducible.
        used = select(AiFindingAdoption.id).where(AiFindingAdoption.case_id == case_id,
                                                  AiFindingAdoption.alignment_snapshot.isnot(None))
        if case.incident_window == window:
            used = used.where(AiFindingAdoption.report_id == report_id)
        if await db.scalar(used.limit(1)):
            raise HTTPException(409, "已有采纳记录使用这个时间基准，修改试验基准请新建案件")
        case.incident_window, report.source_clock = window, clock
        await db.flush()
        return await _case_view(db, case)


async def resolve_report(ctx, case_id, source_ref):
    async with session_scope() as db:
        case = await _case(db, ctx, case_id)
        stmt = select(AiReportInterpretation).filter_by(case_id=case_id, source_ref=source_ref.upper())
        turn_id = getattr(ctx, "turn_id", None)
        turn = await _turn(db, ctx, turn_id, lock=True) if turn_id else None
        if turn and turn.case_id != case_id:
            raise HTTPException(409, "报告步骤与当前回合的案件不一致")
        key = "report_version:" + source_ref.upper()
        if turn and key in turn.steps:
            stmt = stmt.where(AiReportInterpretation.id == turn.steps[key])
        report = await db.scalar(stmt.order_by(AiReportInterpretation.id.desc()).limit(1))
        if report is None:
            raise _missing()
        if turn and key not in turn.steps:
            turn.steps = {**turn.steps, key: report.id}
        return {**_report_info(report), "report_text": report.raw_text, "report_type": report.report_type,
                "interpretation": report.interpretation, "findings": report.findings or [],
                "incident_window": case.incident_window, "source_clock": report.source_clock}


async def analyzed_in_turn(ctx, case_id, turn_id, source_ref):
    """Validate the pinned version, even if a later report with this name exists."""
    async with session_scope() as db:
        await _case(db, ctx, case_id)
        turn = await _turn(db, ctx, turn_id)
        if not turn or turn.case_id != case_id:
            return False
        ref = source_ref.upper()
        rid = turn.steps.get("report_version:" + ref)
        if not rid:
            return False
        return (await db.scalar(select(AiReportInterpretation.id).where(
            AiReportInterpretation.id == rid, AiReportInterpretation.case_id == case_id,
            AiReportInterpretation.source_ref == ref, AiReportInterpretation.interpretation.is_not(None),
        ))) is not None


async def store_analysis(ctx, case_id, report_id, analysis):
    from src.agents.report.parser import extract_findings
    async with session_scope() as db:
        await _case(db, ctx, case_id, lock=True)
        report = await db.scalar(select(AiReportInterpretation).filter_by(case_id=case_id, id=report_id))
        if report is None:
            raise _missing()
        if report.interpretation is not None:
            return report.interpretation
        # Match the validated extraction against precisely this registered original.
        verified = extract_findings(report.raw_text)
        if analysis["findings"] != verified or _hash(report.raw_text) != report.source_version:
            raise HTTPException(409, "报告引用与已登记原文不一致")
        report.findings = [
            {**f, "finding_id": _hash(f"{report.id}:{report.source_version}:{f['line_start']}:{f['category']}")}
            for f in verified
        ]
        report.interpretation = analysis["summary"]
        report.parsed_metrics = json.dumps(analysis["metrics"], ensure_ascii=False)
        report.abnormal_count = analysis["abnormal_count"]
        return report.interpretation


async def adopt_finding(ctx, case_id, report_id, finding_id, expected_revision, timing_key):
    from src.agents.triage.session_graph import review_case_projection

    async with session_scope() as db:
        case = await _case(db, ctx, case_id, lock=True)
        view = await _case_view(db, case)
        finding = next((f for f in view["findings"] if f["report_id"] == report_id
                        and f["finding_id"] == finding_id), None)
        if finding is None:
            raise _missing()
        if finding["adopted"]:
            return view
        if case.revision != expected_revision or case.phase == "exited":
            raise HTTPException(409, "案件已变更或已退出，请刷新再试")
        if finding["alignment"] != "in_window":
            raise HTTPException(409, "请核对试验批次、来源时钟与故障时间窗，此发现尚不可采纳")
        if timing_key != finding["timing_key"]:
            raise HTTPException(409, "时间基准已变更，请刷新案件并重新核对")
        adoption = await db.scalar(select(AiFindingAdoption).filter_by(
            case_id=case_id, report_id=report_id, finding_id=finding_id))
        if adoption is None:
            adoption = AiFindingAdoption(case_id=case_id, report_id=report_id, finding_id=finding_id,
                                         user_id=str(ctx.user_id))
            db.add(adoption)
        clock = next(r["source_clock"] for r in view["reports"] if r["report_id"] == report_id)
        adoption.alignment_snapshot = {"incident": case.incident_window, "clock": clock, "event_at": finding["event_at"],
                                       "source_version": finding["source_version"]}
        finding["adopted"] = True
        operation = "adopt:" + finding_id
        if case.phase == "concluded":
            projected = await review_case_projection(
                view, case_id=case_id, turn_id=operation,
                findings=[f for f in view["findings"] if f["adopted"]], user_id=str(ctx.user_id))
        else:
            projected = {**view, "revision": case.revision + 1}
        _write_projection(case, projected, operation)
        await db.flush()
        return await _case_view(db, case)


def _draft_data(draft):
    return {"draft_id": draft.id, "title": draft.title, "description": draft.description,
            "source_revision": draft.source_revision, "evidence_snapshot": draft.evidence_snapshot}


_SLOT_LABELS = {"symptoms": "故障现象", "recovery": "恢复方式",
                "audio_during_blackout": "黑屏时的听感", "onset_context": "发生工况",
                "dtc_codes": "故障码"}


def _draft_description(case, snapshot):
    facts, gaps, doubts = [], [], []
    for key, label in _SLOT_LABELS.items():
        slot = snapshot.get("slots", {}).get(key, {})
        values = "、".join(map(str, slot.get("values", [])))
        status = slot.get("status", "missing")
        if status == "known":
            facts.append(f"{label}：{values}")
        elif status == "conflict":
            doubts.append(f"{label}的观察存在分歧，请核对原始记录。")
        else:
            gaps.append(f"{label}（{'现场未能确认' if status == 'uncertain' else '待补充'}）")
    citations = [f"{f['source_ref']} L{f['line_start']}：{f['quote']}" for f in snapshot["findings"]]
    next_question = (snapshot.get("pending") or {}).get("text")
    return "\n".join(filter(None, [
        f"案件 {case.case_id} · 版本 {case.revision}",
        (f"试验 {case.incident_window['trial_id']} · 故障时间窗 {case.incident_window['start']} 至 "
         f"{case.incident_window['end']}" if case.incident_window else None), *facts, *citations,
        snapshot.get("suggestion"), *doubts, "待补信息：" + "、".join(gaps) if gaps else None,
        f"当前追问：{next_question}" if next_question else None,
    ]))


async def create_case_draft(ctx, case_id, turn_id, *, title=None, severity="normal"):
    async with session_scope() as db:
        case = await _case(db, ctx, case_id, lock=True)
        existing = await db.scalar(select(AiIssueDraft).filter_by(case_id=case_id, turn_id=turn_id))
        if existing:
            return _draft_data(existing)
        view = await _case_view(db, case)
        snapshot = {k: v for k, v in view.items() if k not in ("findings", "drafts", "reports")}
        snapshot["findings"] = [f for f in view["findings"] if f["adopted"]]
        cited_reports = {f["report_id"] for f in snapshot["findings"]}
        snapshot["source_clocks"] = [{"report_id": r["report_id"], "source_version": r["source_version"],
                                      "clock": r["source_clock"]} for r in view["reports"]
                                     if r["report_id"] in cited_reports]
        description = _draft_description(case, snapshot)
        draft = AiIssueDraft(
            case_id=case_id, turn_id=turn_id, user_id=int(ctx.user_id), session_id=ctx.session_id,
            access_version=ctx.access_version,
            source_revision=case.revision, evidence_snapshot=snapshot,
            title=(title or "研发质量分诊问题单")[:200], description=description, severity=severity,
            business_line=ctx.business_line or "", owner_domain_id=ctx.owner_domain_id,
            source=ctx.role, status="pending",
        )
        db.add(draft)
        await db.flush()
        return _draft_data(draft)
