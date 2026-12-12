"""ALM 工作台工具。建单和结案适配器尚未接入，草稿与平台回执分别处理。"""

from datetime import datetime, timezone

from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime

from src.core.config import get_settings
from src.core.deps import UserContext
from src.core.logger import logger

settings = get_settings()


_SEVERITIES = {"blocker", "critical", "normal", "minor"}
_DRAFT_PENDING = "pending"
_DRAFT_SUBMITTED = "submitted"
_DRAFT_EXPIRED = "expired"
# 业务线取值来自 settings.BUSINESS_LINES（见 config.py 注释），不再写死在代码里


# ── 草稿存取（薄封装，单测通过 monkeypatch 这几个函数隔离 DB）──────────

async def _save_draft(payload: dict) -> int:
    """落一张 pending 草稿，返回草稿编号。失败抛异常由工具层兜底。"""
    from src.infra.db import AsyncSessionLocal
    from src.modules.alm.model import AiIssueDraft

    async with AsyncSessionLocal() as db:
        draft = AiIssueDraft(**payload, status=_DRAFT_PENDING)
        db.add(draft)
        await db.commit()
        return draft.id


async def _load_draft(draft_id: int, ctx: UserContext):
    """只从当前授权的会话和案件读取草稿正文。"""
    from sqlalchemy import select
    from src.infra.db import AsyncSessionLocal
    from src.modules.alm.model import AiIssueDraft

    async with AsyncSessionLocal() as db:
        return await db.scalar(select(AiIssueDraft).where(
            AiIssueDraft.id == draft_id, AiIssueDraft.user_id == int(ctx.user_id),
            AiIssueDraft.access_version == ctx.access_version,
            AiIssueDraft.business_line == ctx.business_line, AiIssueDraft.session_id == ctx.session_id,
            AiIssueDraft.case_id == ctx.case_id,
        ))


async def _expire_draft(draft_id: int) -> None:
    """仅将待确认且超时的草稿标为过期。"""
    from sqlalchemy import update
    from src.infra.db import AsyncSessionLocal
    from src.modules.alm.model import AiIssueDraft

    async with AsyncSessionLocal() as db:
        stmt = (
            update(AiIssueDraft)
            .where(
                AiIssueDraft.id == draft_id,
                # 条件更新 = 幂等：并发的第二次确认/过期判定都改不动行
                AiIssueDraft.status == _DRAFT_PENDING,
            )
            .values(status=_DRAFT_EXPIRED)
        )
        await db.execute(stmt)
        await db.commit()


def _draft_age_seconds(draft) -> float:
    """草稿距今秒数。created_at 是 DB 服务器时间（naive 视为 UTC）。"""
    created = draft.created_at
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - created).total_seconds()


@tool
async def call_create_issue(
    title: str,
    description: str,
    severity: str,
    business_line: str,
    runtime: ToolRuntime[UserContext],
) -> str:
    """生成问题单草稿（**不建单**，等待用户确认）。
    适用场景：诊断收敛后需要正式跟踪、或用户要求建单时。
    调用时机：Agent 判断需要走正式流程。返回草稿编号并展示给用户；
    用户明确同意后调用 call_confirm_issue 核对实际提交状态。

    Args:
        title: 问题标题（简短描述）
        description: 问题描述（故障现象、DTC码等）
        severity: 严重度（blocker/critical/normal/minor）
        business_line: 业务线标签，服务端按员工归属校验。
    """
    # 参数先校验：LLM 传参不可信，脏数据不能进草稿
    if severity not in _SEVERITIES:
        return f"草稿生成失败：severity 取值不合法（{severity!r}），只允许 {'/'.join(sorted(_SEVERITIES))}。"

    ctx = runtime.context
    # 业务线来自认证员工资料。
    # 允许的取值来自配置，新项目上线改 BUSINESS_LINES 即可
    allowed = settings.business_lines
    scope = ctx.business_line
    if scope not in allowed:
        return (
            f"草稿生成失败：business_line 取值不合法（{scope!r}），"
            f"只允许 {'/'.join(sorted(allowed))}。"
        )

    if getattr(ctx, "case_id", None):
        from src.modules.alm.case_store import create_case_draft
        draft = await create_case_draft(ctx, ctx.case_id, ctx.turn_id, title=title, severity=severity)
        return f"已生成问题单草稿（编号 {draft['draft_id']}），依据案件版本 {draft['source_revision']}。可核对该版本并交给工程师复测。"

    try:
        user_id = int(ctx.user_id) if ctx.user_id else None
        draft_id = await _save_draft({
            "user_id": user_id,
            "access_version": ctx.access_version,
            "session_id": ctx.session_id or "unknown",
            "title": title[:200],
            "description": description,
            "severity": severity,
            "business_line": scope,
            "source": ctx.role,
            "owner_domain_id": ctx.owner_domain_id,
        })
    except Exception as e:
        # 草稿落不下去就绝不能往下走（确认时无据可依）
        logger.warning(f"[JAVA-API] 草稿保存失败 user={ctx.user_id} title={title!r}: {e}")
        return "草稿保存失败（数据库异常），请稍后重试。"

    ttl_min = settings.ISSUE_DRAFT_TTL_SECONDS // 60
    return (
        f"已生成问题单草稿（编号 {draft_id}）：\n"
        f"- 标题：{title}\n"
        f"- 严重度：{severity} | 业务线：{scope}\n"
        f"- 描述：{description}\n\n"
        f"请把草稿内容展示给用户并请其确认。用户确认后调用 "
        f"call_confirm_issue(draft_id={draft_id}) 核对提交状态；用户要求修改时，"
        f"按新内容重新生成草稿即可（旧草稿 {ttl_min} 分钟未确认自动过期）。"
    )


@tool
async def call_confirm_issue(
    draft_id: int,
    runtime: ToolRuntime[UserContext],
) -> str:
    """确认提交问题单草稿（用户明确同意创建后才能调用）。
    属主校验 + 幂等：只有本人创建、仍处于 pending 且未过期的草稿可提交。

    Args:
        draft_id: 草稿编号（call_create_issue 返回的编号）
    """
    ctx = runtime.context
    try:
        draft = await _load_draft(draft_id, ctx)
    except Exception as e:
        logger.warning(f"[JAVA-API] 草稿读取失败 draft={draft_id}: {e}")
        return "草稿读取失败，请稍后重试。"

    if draft is None:
        return f"草稿 {draft_id} 不存在或无权访问，请在原案件中查看。"

    # ★ IDOR 防护：属主不符直接拒，不泄露草稿内容
    if (draft.user_id is None or int(ctx.user_id or 0) != draft.user_id
            or draft.access_version != ctx.access_version):
        logger.warning(
            f"[JAVA-API] 草稿属主校验失败 draft={draft_id} "
            f"owner={draft.user_id} caller={ctx.user_id}"
        )
        return f"无权操作草稿 {draft_id}。"

    if getattr(draft, "case_id", None):
        from src.modules.alm.case_store import get_case_view
        if draft.case_id != getattr(ctx, "case_id", None):
            return f"无权操作其他案件的草稿 {draft_id}。"
        await get_case_view(ctx, draft.case_id)
    if draft.status == _DRAFT_SUBMITTED:
        if draft.issue_no and draft.issue_no.strip():
            return f"草稿 {draft_id} 已提交过（单号 {draft.issue_no}），请勿重复确认。"
        return f"草稿 {draft_id} 缺少 ALM 回执，请核对平台记录。"
    if draft.status == _DRAFT_EXPIRED:
        return f"草稿 {draft_id} 已过期，请重新生成。"

    # 惰性过期：超时未确认的 pending 草稿就地关闭
    if _draft_age_seconds(draft) > settings.ISSUE_DRAFT_TTL_SECONDS:
        await _expire_draft(draft_id)
        ttl_min = settings.ISSUE_DRAFT_TTL_SECONDS // 60
        return f"草稿 {draft_id} 已超过 {ttl_min} 分钟未确认，已过期。请重新生成。"

    # Until the create-issue adapter can return a real issue number, both legacy
    # and case-backed drafts remain pending, even when an API URL is configured.
    return f"草稿 {draft_id} 已保存。正式建单接口尚未接入，本次未提交到 ALM。"


async def _visible_issue_number(ctx, issue_no):
    from src.core.permissions import visible_issue
    from src.infra.db import session_scope

    async with session_scope() as db:
        return await visible_issue(db, ctx, issue_no=issue_no) is not None


@tool
async def call_link_issue(
    issue_no: str,
    runtime: ToolRuntime[UserContext],
) -> str:
    """关联已有问题单到当前诊断会话。
    适用场景：用户提到已有问题单号，需要基于此单进行诊断。

    Args:
        issue_no: ALM 平台问题单号，如 ISS-2025-00123
    """
    ctx = runtime.context
    if not await _visible_issue_number(ctx, issue_no):
        return "问题单不存在或无权访问。"

    logger.info(
        f"[JAVA-API] GET {settings.PLATFORM_ALM_API_URL}/issues/{issue_no} "
        f"user={ctx.user_id} session={ctx.session_id}"
    )

    return (
        f"已在本会话关联问题单 {issue_no}（仅本地关联，未调用平台接口）。\n"
        f"查看详情：{settings.PLATFORM_ALM_URL}/issues/{issue_no}\n"
        f"接下来可以对此问题进行诊断分析。"
    )


@tool
async def call_close_issue(
    issue_no: str,
    root_cause: str,
    fix_action: str,
    runtime: ToolRuntime[UserContext],
) -> str:
    """在 ALM 平台结案。
    适用场景：诊断出明确根因且修复方案已实施时。
    注意：Agent 只建议结案，最终由平台侧审批。

    Args:
        issue_no: ALM 平台问题单号
        root_cause: 根因描述
        fix_action: 修复措施
    """
    ctx = runtime.context
    if not await _visible_issue_number(ctx, issue_no):
        return "问题单不存在或无权访问。"
    return (
        f"问题单 {issue_no} 的结案建议尚未提交到 ALM。\n"
        f"根因：{root_cause}\n"
        f"修复措施：{fix_action}\n"
        f"请到平台核对并提交：{settings.PLATFORM_ALM_URL}/issues/{issue_no}"
    )


PLATFORM_TOOLS = [call_create_issue, call_confirm_issue, call_link_issue, call_close_issue]
