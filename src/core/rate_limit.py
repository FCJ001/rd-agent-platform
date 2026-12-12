# ============================================================
# LLM 端点限流（Redis 固定窗口，按用户 + 租户双桶）
#
# 为什么需要：认证只能证明"是合法用户"，挡不住合法用户刷
# chat / triage 这类一次消耗一次 LLM 调用的端点（成本 DoS）。
# SSE 流式端点还会长时间占住连接，更需要配额。
#
# 设计：
#   - 固定窗口计数（INCR + 首次 EXPIRE），实现最简单、Redis 往返少；
#     窗口边界的双倍突发对 LLM 端点无所谓 —— 目标是挡滥用不是精确计量
#   - key 按 user_id 隔离：多用户共享窗口会互相挤兑
#   - 租户桶（business_line 维度）：单条业务线的所有用户合计一个上限，
#     防一条线的批量脚本把全局限额吃光、别的线全部 429（租户公平性）。
#     两个桶是【叠加】关系：任一超限即拒绝
#   - ★ Redis 故障时 fail-open：限流是成本保护，不能反过来
#     把 Redis 抖动放大成全站 429；可用性靠 /health 的 critical 探测兜底
# ============================================================

import time

from fastapi import Depends
from loguru import logger

from src.core.deps import UserContext, get_current_user
from src.core.exceptions import ERR_RATE_LIMITED, BizException
from src.infra.redis_cache import _redis_client


async def enforce_rate_limit(
    client, scope: str, user_id: str, limit: int, window_seconds: int,
    *, business_line: str | None = None, tenant_limit: int = 0,
) -> None:
    """限流核心逻辑（独立出来便于单测，不绑 FastAPI）。

    超限抛 BizException(ERR_RATE_LIMITED) → 全局处理器映射 HTTP 429。
    business_line + tenant_limit（>0 启用）叠加租户级配额。
    """
    window = int(time.time()) // window_seconds
    key = f"ratelimit:{scope}:{user_id}:{window}"
    try:
        count = await client.incr(key)
        if count == 1:
            await client.expire(key, window_seconds)
        tenant_count = None
        if business_line and tenant_limit > 0:
            # 租户键与用户键同一窗口粒度：计数语义一致，解释成本为零
            tkey = f"ratelimit:{scope}:line:{business_line}:{window}"
            tenant_count = await client.incr(tkey)
            if tenant_count == 1:
                await client.expire(tkey, window_seconds)
    except Exception as e:
        logger.warning(f"[RATE-LIMIT] Redis 不可用，fail-open scope={scope} user={user_id}: {e}")
        return
    if count > limit:
        raise BizException("请求过于频繁，请稍后再试", ERR_RATE_LIMITED)
    if tenant_count is not None and tenant_count > tenant_limit:
        # 文案与用户超限一致：不向调用方暴露租户配额的存在（避免探测定额）
        logger.info(
            f"[RATE-LIMIT] 租户桶超限 scope={scope} line={business_line} "
            f"count={tenant_count}/{tenant_limit}"
        )
        raise BizException("当前业务线请求过于频繁，请稍后再试", ERR_RATE_LIMITED)


def rate_limit(scope: str, limit: int, window_seconds: int = 60, tenant_limit: int = 0):
    """FastAPI 依赖工厂：rate_limit("chat", limit=30, tenant_limit=120) → Depends 用。

    get_current_user 在同请求内被 FastAPI 依赖缓存去重，不会查两次库。
    tenant_limit > 0 时按认证身份的 business_line 叠加租户级配额
    （business_line 为空的用户不加租户桶，只按用户桶限）。
    """
    async def _dep(user: UserContext = Depends(get_current_user)) -> None:
        await enforce_rate_limit(
            _redis_client, scope, user.user_id, limit, window_seconds,
            business_line=user.business_line, tenant_limit=tenant_limit,
        )

    return _dep
