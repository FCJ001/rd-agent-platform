"""Human review of closed issues. PostgreSQL is the only publication boundary."""
import asyncio
import re
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Response
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, field_validator
from sqlalchemy import func, or_, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from scripts.project_issue_graph import project_issues
from src.agents.issue_vectors import index_issues
from src.agents.triage.slots import CONTINUOUS, INTERRUPTED, RECOVERY, SCAN_CLEAR, SlotId
from src.core.base_schema import ResponseSchema
from src.core.deps import UserContext, get_current_user
from src.core.logger import logger
from src.core.permissions import build_issue_filters
from src.infra.db import get_db
from src.modules.alm.issue_knowledge import IssueKnowledge
from src.modules.alm.issue_review import IssueReview
from src.modules.alm.model import AlmIssue
from src.modules.user.model import User
from src.utils.dtc import DTC_CODE_RE
from src.utils.mask import mask_free_text

router = APIRouter(prefix="/api/v1/issue-reviews", tags=["工单知识复核"])
_ID_MAX = 2**63 - 1
Id = Annotated[int, Field(gt=0, le=_ID_MAX)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000, pattern=r"^[^\x00]+$"),
                 AfterValidator(mask_free_text)]
Feature = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160, pattern=r"^[^\x00]+$"),
                    AfterValidator(mask_free_text)]
_CLOSED = ("closed", "verified")
_STALE = "工单或知识版本已变更，请重新核对后提交"
_UNAVAILABLE = "工单、提案或参与人不可用，请刷新"


class Versions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entity_version: int = Field(ge=0, lt=2**31, strict=True)
    revision: int = Field(ge=0, lt=2**31 - 1, strict=True)


class Proposal(Versions):
    request_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    issue_id: Id
    reviewer_id: Id
    reviewer_version: int = Field(gt=0, lt=2**31, strict=True)
    features: dict[SlotId, Feature]
    root_cause: Text
    solution: Text
    verification: Text

    @field_validator("features")
    @classmethod
    def validate_features(cls, values):
        if "symptoms" not in values:
            raise ValueError("请填写已核实的故障现象")
        if "recovery" in values and values["recovery"] not in RECOVERY:
            raise ValueError("请核对恢复方式")
        if "audio_during_blackout" in values and values["audio_during_blackout"] not in (CONTINUOUS, INTERRUPTED):
            raise ValueError("请核对黑屏时听感")
        dtc = values.get("dtc_codes")
        if dtc and dtc != SCAN_CLEAR:
            codes = re.split(r"[,，、\s]+", dtc.upper())
            if not all(DTC_CODE_RE.fullmatch(code) for code in codes):
                raise ValueError("请用逗号分隔故障码，未扫描请留空")
            values["dtc_codes"] = ",".join(dict.fromkeys(codes))
        return values


class Decision(Versions):
    status: Literal["approved", "rejected"]
    comment: Text


def _require(ctx, *roles):
    if ctx.role not in roles:
        raise HTTPException(403, "当前角色无权执行此操作")


def _reviewer_scope(user, line):
    return (user.role_type == "admin", user.is_active.is_(True),
            or_(user.business_line.is_(None), user.business_line == line))


async def _participants(db, author_id, author_version, reviewer_id=None, reviewer_version=None):
    # Hold both grants through commit. Refresh any identity cached by get_current_user.
    ids = [author_id] if reviewer_id is None else [author_id, reviewer_id]
    users = (await db.scalars(select(User).where(User.id.in_(ids), User.is_active.is_(True))
                              .order_by(User.id).with_for_update(read=True)
                              .execution_options(populate_existing=True))).all()
    people = {u.id: u for u in users}
    author, reviewer = people.get(author_id), people.get(reviewer_id)
    if (not author or author.role_type != "engineer" or author.access_version != author_version
            or not author.business_line or not author.owner_domain_id):
        raise HTTPException(404, _UNAVAILABLE)
    if reviewer_id is not None and (
        not reviewer or reviewer.role_type != "admin" or reviewer.access_version != reviewer_version
    ):
        raise HTTPException(404, _UNAVAILABLE)
    return author, reviewer


async def _source(db, ctx, author, reviewer=None, *, issue_no=None, issue_id=None):
    # Lock the parent even on first publication, when there is no knowledge row to lock.
    key = AlmIssue.id == issue_id if issue_id is not None else AlmIssue.issue_no == issue_no
    stmt = select(AlmIssue).where(key, *build_issue_filters(ctx), AlmIssue.status.in_(_CLOSED),
                                  AlmIssue.business_line == author.business_line,
                                  AlmIssue.owner_domain_id == author.owner_domain_id)
    if reviewer and reviewer.business_line is not None:
        stmt = stmt.where(AlmIssue.business_line == reviewer.business_line)
    issue = await db.scalar(stmt.with_for_update(read=reviewer is None))
    if issue is None:
        raise HTTPException(404, _UNAVAILABLE)
    knowledge = await db.scalar(select(IssueKnowledge).filter_by(issue_id=issue.id)
                                .with_for_update(read=reviewer is None))
    return issue, knowledge


def _snapshot(knowledge):
    if knowledge is None:
        return None
    return {key: getattr(knowledge, key) for key in (
        "features", "root_cause", "solution", "verification", "issue_version", "synthetic"
    )}


def _display(snapshot):
    """Do not expose contact details from pre-existing knowledge in the review editor."""
    return {
        **snapshot,
        **{key: mask_free_text(snapshot[key]) for key in ("root_cause", "solution", "verification")},
        "features": {key: mask_free_text(value) for key, value in snapshot["features"].items()},
    }


def _view(row, issue, author, reviewer, revision):
    previous = row.previous
    if previous and previous["issue_version"] != row.issue_version:
        previous = None  # Never disclose a resolution from a prior ALM version.
    stale = row.status == "pending" and (issue.entity_version != row.issue_version or revision != row.base_revision)
    return {
        "review_id": str(row.id), "issue_id": str(issue.id), "issue_no": issue.issue_no, "title": mask_free_text(issue.title),
        "entity_version": row.issue_version, "revision": row.base_revision, "status": row.status, "stale": stale,
        "previous": _display(previous) if previous else None, "proposed": row.proposed, "comment": row.comment,
        "synthetic": bool(row.previous and row.previous["synthetic"]),
        "submitter": author.real_name or author.username, "reviewer": reviewer.real_name or reviewer.username,
        "submitted_at": row.created_at, "reviewed_at": row.reviewed_at,
        "published_revision": row.base_revision + 1 if row.status == "approved" else None,
    }


@router.get("/source")
async def source(response: Response, issue_no: str = Query(min_length=1, max_length=50, pattern=r"^[^\x00]+$"),
                 ctx: UserContext = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    _require(ctx, "engineer")
    author, _ = await _participants(db, int(ctx.user_id), ctx.access_version)
    issue, current = await _source(db, ctx, author, issue_no=issue_no)
    admins = (await db.scalars(select(User).where(*_reviewer_scope(User, issue.business_line))
                               .order_by(User.real_name, User.id))).all()
    response.headers["Cache-Control"] = "no-store"
    valid = current and current.issue_version == issue.entity_version
    return ResponseSchema(data={
        "issue_id": str(issue.id), "issue_no": issue.issue_no, "title": mask_free_text(issue.title),
        "entity_version": issue.entity_version, "revision": current.revision if current else 0,
        **(_display(_snapshot(current)) if valid else {}),
        "reviewers": [{"reviewer_id": str(u.id), "reviewer_version": u.access_version,
                       "name": u.real_name or u.username} for u in admins],
    })


@router.post("")
async def submit(req: Proposal, ctx: UserContext = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    _require(ctx, "engineer")
    author, reviewer = await _participants(db, int(ctx.user_id), ctx.access_version,
                                           req.reviewer_id, req.reviewer_version)
    issue, current = await _source(db, ctx, author, reviewer, issue_id=req.issue_id)
    revision = current.revision if current else 0
    key = dict(submitter_id=author.id, submitter_version=author.access_version, request_id=req.request_id)
    fields = dict(issue_id=issue.id, issue_version=req.entity_version, base_revision=req.revision,
                  reviewer_id=reviewer.id, reviewer_version=reviewer.access_version,
                  proposed=req.model_dump(include={"features", "root_cause", "solution", "verification"}))
    row = await db.scalar(select(IssueReview).filter_by(**key))
    if row:
        if any(getattr(row, k) != v for k, v in fields.items()):
            raise HTTPException(409, "同一提交编号已用于其他内容，请重新核对")
    else:
        if (issue.entity_version, revision) != (req.entity_version, req.revision):
            raise HTTPException(409, _STALE)
        previous = _snapshot(current)
        if (previous and current.issue_version == issue.entity_version
                and all(previous[k] == v for k, v in fields["proposed"].items())):
            raise HTTPException(422, "内容未变更，请核对修订项")
        # Same request ID racing on two different issue locks must not overwrite either proposal.
        row = await db.scalar(insert(IssueReview).values(**key, **fields, previous=previous)
                              .on_conflict_do_nothing(constraint="uq_issue_review_request").returning(IssueReview))
        if row is None:
            raise HTTPException(409, "提交编号已使用，请重新核对")
    receipt = _view(row, issue, author, reviewer, revision)
    await db.commit()
    return ResponseSchema(data=receipt)


@router.get("")
async def inbox(response: Response, before: int | None = Query(None, gt=0, le=_ID_MAX),
                ctx: UserContext = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    _require(ctx, "engineer", "admin")
    author, reviewer = aliased(User), aliased(User)
    actor = author if ctx.role == "engineer" else reviewer
    stmt = (select(IssueReview, AlmIssue, author, reviewer, func.coalesce(IssueKnowledge.revision, 0))
            .join(AlmIssue, AlmIssue.id == IssueReview.issue_id)
            .join(author, author.id == IssueReview.submitter_id)
            .join(reviewer, reviewer.id == IssueReview.reviewer_id)
            .outerjoin(IssueKnowledge, IssueKnowledge.issue_id == AlmIssue.id)
            .where(actor.id == int(ctx.user_id), actor.access_version == ctx.access_version,
                   *build_issue_filters(ctx), AlmIssue.status.in_(_CLOSED),
                   author.role_type == "engineer", author.is_active.is_(True),
                   author.access_version == IssueReview.submitter_version,
                   author.owner_domain_id == AlmIssue.owner_domain_id,
                   author.business_line == AlmIssue.business_line,
                   reviewer.access_version == IssueReview.reviewer_version,
                   *_reviewer_scope(reviewer, AlmIssue.business_line)))
    if before is not None:
        stmt = stmt.where(IssueReview.id < before)
    rows = await db.execute(stmt.order_by(IssueReview.id.desc()).limit(50))
    response.headers["Cache-Control"] = "no-store"
    return ResponseSchema(data=[_view(*row) for row in rows])


async def _refresh(name, action, issue_id):
    try:
        await asyncio.to_thread(action, [issue_id])
    except Exception as exc:
        # The two derived indexes can be rebuilt independently by their respective CLIs.
        logger.warning("工单知识已发布，{} 待重建 issue_id={} error={}", name, issue_id, type(exc).__name__)


@router.post("/{review_id}/decision")
async def decide(req: Decision, review_id: int = Path(gt=0, le=_ID_MAX),
                 ctx: UserContext = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    _require(ctx, "admin")
    row = await db.scalar(select(IssueReview).filter_by(
        id=review_id, reviewer_id=int(ctx.user_id), reviewer_version=ctx.access_version
    ).with_for_update())
    if row is None:
        raise HTTPException(404, _UNAVAILABLE)
    author, reviewer = await _participants(db, row.submitter_id, row.submitter_version,
                                           row.reviewer_id, row.reviewer_version)
    issue, current = await _source(db, ctx, author, reviewer, issue_id=row.issue_id)
    revision = current.revision if current else 0
    if (row.issue_version, row.base_revision) != (req.entity_version, req.revision):
        raise HTTPException(409, _STALE)
    publish = row.status == "pending" and req.status == "approved"
    if row.status != "pending":
        if (row.status, row.comment) != (req.status, req.comment):
            raise HTTPException(409, "本次提案已有审核结果")
    else:
        if (issue.entity_version, revision, _snapshot(current)) != (row.issue_version, row.base_revision, row.previous):
            raise HTTPException(409, _STALE)
        if publish:
            if current is None:
                current = IssueKnowledge(issue_id=issue.id)
                db.add(current)
            current.issue_version = issue.entity_version
            current.revision = revision + 1
            for key in ("features", "root_cause", "solution", "verification"):
                setattr(current, key, row.proposed[key])
        row.status, row.comment, row.reviewed_at = req.status, req.comment, func.now()
        await db.flush()
        await db.refresh(row)
    receipt = _view(row, issue, author, reviewer, revision)
    await db.commit()
    if publish:
        await asyncio.gather(_refresh("图谱", project_issues, issue.id), _refresh("向量索引", index_issues, issue.id))
    return ResponseSchema(data=receipt)
