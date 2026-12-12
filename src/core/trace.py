# ============================================================
# 回合级 trace sink（production-plan §6.4 的持久层落地）
#
# 双写策略：
#   ① loguru [TRACE] JSON 行 —— 原有格式不变，日志兜底（DB 没建表/
#      挂掉时 trace 仍可从日志捞）；
#   ② ai_trace 表 —— 可查询的持久层，L0 路由评测集的回填数据源
#      （eval/harvest_routing_cases.py）。
#
# ★ 本模块是唯一的 sink 收口：后续接 Langfuse / OTel 时在 _persist_db
#   旁边加一个 sink 函数即可，chat 层调用方零改动（AutoGen 0.4 的
#   OTel-first 思路：观测是内建 span，不是事后拼日志）。
#
# ★ 失败绝不影响业务回复：任何异常 warning 后吞掉（与影子表写入同一
#   纪律 —— 可观测性路径不允许成为可用性风险）。
# ============================================================

import json

from src.core.logger import logger

# message 字段落库截断长度：够 L0 路由判定，限制敏感面/存储成本
MESSAGE_MAX_CHARS = 500


def turn_trace_payload(
    trace_id: str,
    user_id: str,
    session_id: str,
    role: str,
    route: str,
    *,
    business_line: str | None = None,
    message: str = "",
    tools: list[str] | None = None,
    latency_ms: int = 0,
    reply_chars: int = 0,
    pending_followup: bool = False,
    thread_prompt_tokens: int | None = 0,
    thread_completion_tokens: int | None = 0,
    model: str = "",
    prompt_version: str = "",
    case_id: str | None = None,
    turn_id: str | None = None,
    metrics: dict | None = None,
) -> dict:
    """组装回合 trace 的标准载荷（chat 层只传业务字段，格式在这里统一）。"""
    return {
        "trace_id": trace_id,
        "case_id": case_id,
        "turn_id": turn_id,
        "metrics": metrics,
        "user_id": user_id,
        "session_id": session_id,
        "business_line": business_line,
        "role": role,
        "route": route,
        "message": (message or "")[:MESSAGE_MAX_CHARS],
        "tools": tools or [],
        "latency_ms": latency_ms,
        "reply_chars": reply_chars,
        "pending_followup": pending_followup,
        "thread_prompt_tokens": thread_prompt_tokens,
        "thread_completion_tokens": thread_completion_tokens,
        "model": model,
        "prompt_version": prompt_version,
    }


async def record_turn_trace(payload: dict) -> None:
    """回合结束记录一条 trace：日志行 + ai_trace 表（均 best-effort）。

    调用方 await 本函数即可（一次小 INSERT 的时延可接受，与影子表写入
    同一模式）；任何失败只 warning，绝不抛出。
    """
    try:
        logger.info("[TRACE] " + json.dumps(payload, ensure_ascii=False))
    except Exception:
        pass
    try:
        await _persist_db(payload)
    except Exception as e:
        # 建表迁移没跑 / DB 抖动：日志行已经在上面落了，这里不挡业务
        logger.warning(f"[TRACE] ai_trace 落库失败 trace_id={payload.get('trace_id')}: {type(e).__name__}")


async def _persist_db(payload: dict) -> None:
    from src.infra.db import AsyncSessionLocal
    from src.modules.alm.model import AiTrace

    async with AsyncSessionLocal() as db:
        db.add(AiTrace(
            trace_id=payload["trace_id"],
            case_id=payload.get("case_id"),
            turn_id=payload.get("turn_id"),
            metrics=payload.get("metrics"),
            user_id=payload["user_id"],
            session_id=payload["session_id"],
            business_line=payload.get("business_line"),
            role=payload.get("role") or "customer",
            route=payload["route"],
            message=payload.get("message") or None,
            tools=json.dumps(payload.get("tools") or [], ensure_ascii=False),
            latency_ms=payload.get("latency_ms") or 0,
            reply_chars=payload.get("reply_chars") or 0,
            pending_followup=bool(payload.get("pending_followup")),
            thread_prompt_tokens=payload.get("thread_prompt_tokens", 0),
            thread_completion_tokens=payload.get("thread_completion_tokens", 0),
            model=payload.get("model") or None,
            prompt_version=payload.get("prompt_version") or None,
        ))
        await db.commit()
