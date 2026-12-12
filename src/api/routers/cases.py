"""Authenticated case projections, report registration and explicit evidence adoption."""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.agents.report.timing import ReportTiming
from src.agents.issue_history import enrich_case
from src.agents.triage.lock import CHAT_LOCK_PREFIX, session_lock
from src.core.base_schema import ResponseSchema
from src.core.config import get_settings
from src.core.deps import UserContext, get_current_user
from src.core.exceptions import ConversationBusyError
from src.modules.alm import case_store


router = APIRouter(prefix="/api/v1/triage/cases", tags=["triage cases"])


class ReportInput(BaseModel):
    source_ref: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z][A-Za-z0-9._-]*$")
    report_text: str = Field(min_length=1, max_length=100_000)
    report_type: str = Field(default="日志", min_length=1, max_length=30)

    @field_validator("report_text")
    @classmethod
    def nonempty_text(cls, value):
        if not value.strip():
            raise ValueError("请提供报告原文")
        return value


class AdoptionInput(BaseModel):
    report_id: int = Field(gt=0)
    expected_revision: int = Field(ge=0)
    timing_key: str = Field(pattern=r"^[0-9a-f]{64}$")


@router.get("/{case_id}")
async def read_case(case_id: str, ctx: UserContext = Depends(get_current_user)):
    return ResponseSchema(data=await enrich_case(ctx, await case_store.get_case_view(ctx, case_id)))


@router.post("/{case_id}/reports")
async def register_report(case_id: str, req: ReportInput, ctx: UserContext = Depends(get_current_user)):
    return ResponseSchema(data=await case_store.register_report(ctx, case_id, **req.model_dump()))


@router.put("/{case_id}/reports/{report_id}/timing")
async def set_report_timing(case_id: str, report_id: int, req: ReportTiming,
                            ctx: UserContext = Depends(get_current_user)):
    result = await case_store.set_report_timing(ctx, case_id, report_id, req)
    return ResponseSchema(data=await enrich_case(ctx, result))


@router.post("/{case_id}/findings/{finding_id}/adopt")
async def adopt(case_id: str, finding_id: str, req: AdoptionInput,
                ctx: UserContext = Depends(get_current_user)):
    try:
        async with session_lock(ctx.thread_key(ctx.session_id), prefix=CHAT_LOCK_PREFIX,
                                ttl_seconds=get_settings().CHAT_LOCK_TIMEOUT_SECONDS):
            result = await case_store.adopt_finding(ctx, case_id, req.report_id, finding_id,
                                                   req.expected_revision, req.timing_key)
    except ConversationBusyError as exc:
        raise HTTPException(409, "会话正在处理其他操作，请稍后重试") from exc
    return ResponseSchema(data=await enrich_case(ctx, result))
