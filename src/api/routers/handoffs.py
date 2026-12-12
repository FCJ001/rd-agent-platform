"""Employee workbench: a single-recipient, immutable draft copy for retesting."""
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from src.core.base_schema import ResponseSchema
from src.core.deps import UserContext, get_current_user
from src.infra.db import get_db
from src.modules.alm.case_store import _case
from src.modules.alm.handoff_model import AiDraftHandoff
from src.modules.alm.model import AiIssueDraft
from src.modules.user.model import User


router = APIRouter(prefix="/api/v1/triage", tags=["草稿复测交接"])


class ShareInput(BaseModel):
    recipient_id: int = Field(gt=0)
    recipient_version: int = Field(gt=0)
    source_revision: int = Field(ge=0)


class DecisionInput(BaseModel):
    source_revision: int = Field(ge=0)
    status: Literal["accepted", "returned"]
    reason: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def check_reason(self):
        self.reason = (self.reason or "").strip() or None
        if (self.status == "returned") != bool(self.reason):
            raise ValueError("退回时请填写原因")
        return self


def _engineer(ctx):
    if ctx.role != "engineer" or not ctx.business_line:
        raise HTTPException(403, "此操作需要有业务线归属的工程师账号")


def _eligible(employee, line):
    return (employee.business_line == line, employee.role_type == "engineer",
            employee.is_active.is_(True))


async def _engineers(db, ctx, versions):
    """Hold both grants through the write, including concurrent transfers and disablements."""
    rows = (await db.scalars(select(User).where(
        User.id.in_(versions), *_eligible(User, ctx.business_line)
    ).order_by(User.id).with_for_update(read=True))).all()
    if {user.id: user.access_version for user in rows} != versions:
        raise HTTPException(404, "交接记录或参与人不可用，请刷新")
    return {user.id: user for user in rows}


def _view(handoff, sender, recipient):
    return {"handoff_id": handoff.id, "draft_id": handoff.draft_id,
            "source_revision": handoff.source_revision, "draft": handoff.snapshot,
            "sender": sender.real_name or sender.username,
            "recipient": recipient.real_name or recipient.username,
            "status": handoff.status, "reason": handoff.reason,
            "shared_at": handoff.created_at, "updated_at": handoff.updated_at}


@router.get("/handoffs/recipients")
async def recipients(response: Response, ctx: UserContext = Depends(get_current_user),
                     db: AsyncSession = Depends(get_db)):
    _engineer(ctx)
    uid = int(ctx.user_id)
    await _engineers(db, ctx, {uid: ctx.access_version})
    response.headers["Cache-Control"] = "no-store"
    users = (await db.scalars(select(User).where(
        User.id != uid, *_eligible(User, ctx.business_line)
    ).order_by(User.real_name, User.id))).all()
    return ResponseSchema(data=[{"recipient_id": str(u.id), "recipient_version": u.access_version,
                                 "name": u.real_name or u.username} for u in users])


@router.post("/cases/{case_id}/drafts/{draft_id}/handoff")
async def share(case_id: str, draft_id: int, req: ShareInput,
                ctx: UserContext = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    _engineer(ctx)
    uid = int(ctx.user_id)
    if uid == req.recipient_id:
        raise HTTPException(422, "请选择其他工程师")
    people = await _engineers(db, ctx, {uid: ctx.access_version, req.recipient_id: req.recipient_version})
    # The owner's existing private-case scope (including session and generation) applies here.
    await _case(db, ctx, case_id, lock=True)
    draft = await db.scalar(select(AiIssueDraft).where(
        AiIssueDraft.id == draft_id, AiIssueDraft.case_id == case_id,
        AiIssueDraft.user_id == uid, AiIssueDraft.session_id == ctx.session_id,
        AiIssueDraft.access_version == ctx.access_version, AiIssueDraft.business_line == ctx.business_line,
    ).with_for_update())
    if draft is None or draft.source_revision is None:
        raise HTTPException(404, "该草稿不可用")
    if req.source_revision != draft.source_revision:
        raise HTTPException(409, "草稿版本不一致，请重新核对")
    handoff = await db.scalar(select(AiDraftHandoff).filter_by(draft_id=draft.id))
    if handoff:
        if (handoff.recipient_id, handoff.recipient_version) != (req.recipient_id, req.recipient_version):
            raise HTTPException(409, "此草稿已有交接记录")
    else:
        if draft.status != "pending":
            raise HTTPException(409, "仅可交接待确认的案件草稿")
        # Copy only the displayed draft. The full evidence snapshot contains private
        # observations, session history and unshared report information.
        description = (draft.description or "").removeprefix(f"案件 {case_id} · 版本 {draft.source_revision}\n")
        handoff = AiDraftHandoff(draft_id=draft.id, source_revision=draft.source_revision,
                                 sender_id=uid, sender_version=ctx.access_version,
                                 recipient_id=req.recipient_id, recipient_version=req.recipient_version,
                                 business_line=ctx.business_line,
                                 snapshot={"title": draft.title, "description": description,
                                           "severity": draft.severity})
        db.add(handoff)
        await db.flush()
    receipt = _view(handoff, people[uid], people[req.recipient_id])
    await db.commit()
    return ResponseSchema(data=receipt)


@router.get("/handoffs")
async def list_handoffs(folder: Literal["inbox", "outbox"], response: Response,
                        ctx: UserContext = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    _engineer(ctx)
    sender, recipient = aliased(User), aliased(User)
    actor = recipient if folder == "inbox" else sender
    stmt = (select(AiDraftHandoff, sender, recipient)
            .join(sender, sender.id == AiDraftHandoff.sender_id)
            .join(recipient, recipient.id == AiDraftHandoff.recipient_id)
            .where(actor.id == int(ctx.user_id), actor.access_version == ctx.access_version,
                   AiDraftHandoff.business_line == ctx.business_line,
                   sender.access_version == AiDraftHandoff.sender_version,
                   recipient.access_version == AiDraftHandoff.recipient_version,
                   *_eligible(sender, ctx.business_line), *_eligible(recipient, ctx.business_line))
            .order_by(AiDraftHandoff.id.desc()))
    response.headers["Cache-Control"] = "no-store"
    return ResponseSchema(data=[_view(h, a, b) for h, a, b in (await db.execute(stmt)).all()])


@router.post("/handoffs/{handoff_id}/decision")
async def decide(handoff_id: int, req: DecisionInput,
                 ctx: UserContext = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    _engineer(ctx)
    row = await db.scalar(select(AiDraftHandoff).where(
        AiDraftHandoff.id == handoff_id, AiDraftHandoff.business_line == ctx.business_line,
        AiDraftHandoff.recipient_id == int(ctx.user_id), AiDraftHandoff.recipient_version == ctx.access_version,
    ).with_for_update())
    if row is None:
        raise HTTPException(404, "交接记录不可用")
    people = await _engineers(db, ctx, {row.sender_id: row.sender_version, row.recipient_id: row.recipient_version})
    if row.source_revision != req.source_revision:
        raise HTTPException(409, "草稿版本不一致，请重新核对")
    if row.status == "pending":
        row.status, row.reason = req.status, req.reason
        await db.flush()
        # updated_at is assigned by PostgreSQL. Avoid implicit async ORM reload in _view.
        await db.refresh(row)
    elif (row.status, row.reason) != (req.status, req.reason):
        raise HTTPException(409, "此版草稿已有处理结果")
    receipt = _view(row, people[row.sender_id], people[row.recipient_id])
    await db.commit()
    return ResponseSchema(data=receipt)
