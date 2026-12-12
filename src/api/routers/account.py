"""Workbench authentication uses the same employee identity as chat and case tools."""
from fastapi import APIRouter, Depends, Response

from src.core.config import get_settings
from src.core.deps import UserContext, get_current_user

router = APIRouter(prefix="/api/v1/account", tags=["员工身份"])


@router.get("/mode")
async def account_mode():
    return {"development_login": get_settings().is_dev}


@router.get("/me")
async def account_me(response: Response, ctx: UserContext = Depends(get_current_user)):
    response.headers["Cache-Control"] = "no-store"
    return {"user_id": ctx.user_id, "real_name": ctx.real_name, "role": ctx.role,
            "business_line": ctx.business_line, "owner_domain_id": ctx.owner_domain_id,
            "access_version": ctx.access_version}
