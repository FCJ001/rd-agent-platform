"""统一对话入口。

B2 重构后没有"分诊 bypass"：分诊多轮追问由 call_triage_agent 工具内的
langgraph interrupt() 驱动，回合控制权在 Supervisor checkpointer。
本路由看快照里有没有挂起的 interrupt：
  - 有 → 用户这条消息是追问的回答，Command(resume) 恢复图继续跑
  - 有且是退出指令 → resume 进图，工具清 store 退出诊断
  - 有且判定为离题请求 → **不碰图**：旁路助手就地回答 + 回放追问
    （docs/design-side-assistant-bypass.md，SIDE_ASSISTANT_ENABLED 开关）
  - 无 → 正常作为新消息进 Supervisor

★ 身份只来自服务端认证（get_current_user），请求体里的 user_id/role
仅做一致性校验，绝不作为身份来源 —— 否则任何人可冒充任意用户/角色。
"""

import asyncio
import hashlib
import json
import time
import uuid

from contextlib import asynccontextmanager, aclosing
from dataclasses import replace
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from anyio import CancelScope
from langgraph.types import Command
from pydantic import BaseModel, Field

from src.agents.supervisor_agent import get_supervisor_agent
from src.agents.triage.gate import triage_gate
from src.agents.triage.lock import CHAT_LOCK_PREFIX, session_lock
from src.agents.triage.offtopic import INTENT_OTHER, classify_offtopic
from src.agents.sub_agents import (
    SWITCH_EXIT_TOKEN, entry_tool_for, is_task_exit, is_task_switch,
)
from src.agents.workers.side_assistant import answer_offtopic
from src.core.deps import UserContext, get_current_user
from src.core.base_schema import ResponseSchema
from src.core.config import get_settings
from src.core.exceptions import (
    ERR_CONVERSATION_BUSY, ERR_INTERNAL, ERR_PERMISSION_DENIED, ERR_SYSTEM_BUSY,
    BizException, ConversationBusyError, TriageSystemBusyError,
)
from src.core.logger import logger, new_trace_id, trace_id_var
from src.core.turn_meter import TurnMeter
from src.core.rate_limit import rate_limit
from src.utils.mask import mask_free_text

router = APIRouter(prefix="/api/v1/chat", tags=["智能对话"])

settings = get_settings()

# 同步与流式共用一个桶：预算按用户算，不按端点算
# 同步与流式共用一个桶：预算按用户算，不按端点算。
# tenant_limit：业务线维度叠加配额 —— 单线的批量脚本不该吃光全局限额
_chat_rate_limit = rate_limit("chat", limit=30, window_seconds=60, tenant_limit=120)


class ChatRequest(BaseModel):
    session_id: str = Field(..., max_length=100, description="会话ID（同会话多轮使用相同ID）")
    # 长度上限：进 LLM 的文本无上限等于把成本 DoS 的面直接敞开
    message: str = Field(..., max_length=8000, description="用户消息")
    turn_id: str | None = Field(None, min_length=1, max_length=128)
    case_id: str | None = Field(None, min_length=1, max_length=36)
    question_id: str | None = Field(None, min_length=1, max_length=128)
    slot_mode: bool = False
    # 兼容旧前端的冗余字段：服务端不作为身份来源，只校验一致性
    user_id: str | None = Field(None, description="已废弃：身份以认证为准，不匹配时拒绝")
    role: str | None = Field(None, description="已废弃：角色以认证为准")


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    # 本回合结束时是否挂起分诊追问（前端据此显示「诊断进行中」横幅/提示语）
    triage_pending: bool = False
    turn_id: str | None = None
    new_case: bool = False
    case_view: dict | None = None
    side_status: str | None = None
    tool_calls: list[str] | None = None
    trace_id: str | None = None
    metering: dict | None = None


def _authed_ctx(user: UserContext, req: ChatRequest) -> UserContext:
    """认证身份 + 请求体会话号 → Agent 上下文。身份维度全部来自认证。"""
    if req.user_id and req.user_id != user.user_id:
        raise BizException(
            f"请求体 user_id={req.user_id} 与认证身份 {user.user_id} 不一致",
            ERR_PERMISSION_DENIED,
        )
    from src.agents.model_provider import bind_model_session

    bind_model_session(user.thread_key(req.session_id))
    return replace(user, session_id=req.session_id)


def _stable_bucket(user_id: str) -> int:
    """用户 → 稳定 0-99 桶。sha256 而非内置 hash()：后者有 PYTHONHASHSEED
    随机化，多 worker/多进程下同一用户会抖桶（灰度口径不可复现）。"""
    return int(hashlib.sha256(user_id.encode("utf-8")).hexdigest(), 16) % 100


def _use_subgraph(user_id: str) -> bool:
    """该用户本回合是否走编排图（单图化灰度的百分比放量决策）。

    SUBGRAPH_TRIAGE_ENABLED 是总闸（false = 全量旧路径）；
    SUBGRAPH_TRIAGE_ROLLOUT_PERCENT 在总闸开时按用户分桶放量：
      100 = 全量（与旧「翻开关」行为一致）  0 = 无人走新路径  1-99 = 真金丝雀
    按用户（而非请求）分桶：同一用户的新旧路径体验稳定，
    回归排查时一个用户的所有回合都在同一条路径上。
    """
    if not settings.SUBGRAPH_TRIAGE_ENABLED:
        return False
    pct = settings.SUBGRAPH_TRIAGE_ROLLOUT_PERCENT
    if pct >= 100:
        return True
    if pct <= 0:
        return False
    return _stable_bucket(user_id) < pct


async def _get_chat_agent(use_subgraph: bool | None = None, user_id: str = ""):
    """chat 入口的 agent：编排图（单图化）或旧 supervisor。

    两者对外接口一致（ainvoke/astream/aget_state + context），chat 层的
    路由/旁路/忙回放逻辑零感知。
    use_subgraph：百分比灰度决策结果（_use_subgraph）；None 时按总闸
    全量决策（兼容既有测试的直接调用）。"""
    if use_subgraph is None:
        use_subgraph = _use_subgraph(user_id)
    if use_subgraph:
        from src.agents.orchestrator import get_orchestrator_agent
        return await get_orchestrator_agent()
    return await get_supervisor_agent()


def _needs_turn_gate(use_subgraph: bool | None = None, user_id: str = "") -> bool:
    """编排图模式下，分诊的模型容量闸门由 chat 层承担。

    旧路径的闸门在 call_triage_agent 工具内（每诊断轮一次）；编排图下
    追问轮 = resume 回合，工具层不存在了，闸门挪到这里。
    只 gate resume 回合（确定是分诊轮）；新消息回合是否进诊断要跑完
    supervisor 路由才知道，ungated —— 代价是每场诊断的第一轮不占闸门，
    上限由回合锁 + 用户级限流兜住（容量口径收紧而非放开）。
    ★ 决策必须与 _get_chat_agent 同源（同一用户同一回合同一路径），
      闸门挂错路径会造成「图走新版、闸门按旧版」的口径错位。
    """
    if use_subgraph is None:
        use_subgraph = _use_subgraph(user_id)
    return use_subgraph


def _pending_payload_from_snapshot(snapshot) -> dict:
    """从快照对象提取挂起任务的 interrupt 载荷（没有则空 dict）。

    载荷形状契约（子智能体注册表 sub_agents.py 锚定）：
    {"type": "<agent>_followup", "round": n, "question": str}
    type 用于查退出词表/旁路摘除，question 用于回放与渲染。
    """
    for task in snapshot.tasks:
        for intr in task.interrupts:
            payload = intr.value or {}
            if payload.get("question"):
                return payload
    return {}


def _question_from_snapshot(snapshot) -> str:
    """从快照对象提取挂起的追问文本（没有则空串）。"""
    return _pending_payload_from_snapshot(snapshot).get("question", "")


def _compose_bypass_reply(answer: str, question: str) -> str:
    """旁路回复编排：回答 + 分隔线 + 回放挂起追问（bypass 设计 §3.4）。"""
    return (
        f"{answer}\n\n---\n\n"
        f"我们接着刚才的诊断 —— {question}\n\n"
        f"（想结束诊断去办别的事，回复「切换」，将自动办理你刚才的问题；"
        f"仅退出不办事，回复「退出诊断」）"
    )


def _compose_bypass_failure(question: str) -> str:
    """旁路助手失败的兜底：★ 不回落 resume（离题文本进分诊会白烧一轮且
    污染现象集），回放追问 + 失败提示，状态零变动。"""
    return (
        "刚才那条消息没能处理成功，可以先回答下面的追问，或重发一次。\n\n"
        f"---\n\n我们接着刚才的诊断 —— {question}\n\n"
        f"（想结束诊断去办别的事，回复「切换」，将自动办理你刚才的问题；"
        f"仅退出不办事，回复「退出诊断」）"
    )


# ── 任务切换暂存（确认式换台）──────────────────────────────────────────
# 旁路回合把离题消息暂存（脱敏后文本），用户确认「切换」后自动作为新输入
# 续发 —— 离题消息没进主图历史（旁路不碰图），不暂存切换后系统不知道
# 用户要办什么。短命 key：TTL 5 分钟 + 消费即删，不做任何诊断快照。

SWITCH_STASH_TTL_SECONDS = 300


async def _stash_switch_msg(thread_id: str, message: str) -> None:
    """暂存脱敏后的离题消息。失败静默（丢暂存只是切换退化为提示重发）。"""
    try:
        from src.infra.redis_cache import get_redis_client
        client = await get_redis_client()
        await client.set(f"switch_stash:{thread_id}", message, ex=SWITCH_STASH_TTL_SECONDS)
    except Exception as e:
        logger.warning(f"[CHAT] 切换暂存失败（切换将退化为提示重发）thread={thread_id}: {e}")


async def _read_switch_msg(thread_id: str) -> str | None:
    """Peek before the V1 switch plan commits; its child has a durable receipt."""
    from src.infra.redis_cache import get_redis_client
    client = await get_redis_client()
    return await client.get(f"switch_stash:{thread_id}")


async def _pop_switch_msg(thread_id: str) -> str | None:
    """取出并删除暂存。任何异常按无暂存处理（走兜底文案）。"""
    try:
        from src.infra.redis_cache import get_redis_client
        client = await get_redis_client()
        key = f"switch_stash:{thread_id}"
        msg = await client.get(key)
        if msg is not None:
            await client.delete(key)
        return msg if isinstance(msg, str) else None
    except Exception:
        return None


async def _route_turn(agent, config: dict, message: str, ctx: UserContext):
    """回合路由（同步/SSE 共用）：快照只取一次，判定发生在任何图调用之前。

    返回 (action, bypass_reply)：
      ("new", None)    无挂起 → 作为新消息进 Supervisor
      ("resume", None) 挂起且是追问回答/退出指令 → Command(resume) 进图
      ("bypass", text) 挂起且判定离题且开关开 → 旁路回答 + 回放追问，不碰图

    顺序即语义（bypass 设计 §3.1 分流表）：
      快照 → 退出词（精确匹配，零成本）→ 离题判定（正则门 + 小模型）→
      开关（影子模式判定照跑只记日志，不改路由）。
    ★ 判定必须在图调用之前（langgraph 契约 [E]：工具消费 resume 值之后再
      抛异常会导致值错位），所以本函数只读快照、绝不 ainvoke。
    """
    snapshot = await agent.aget_state(config)
    payload = _pending_payload_from_snapshot(snapshot)
    question = payload.get("question", "")
    if not question:
        return "new", None
    # 退出判定按挂起任务的 type 查注册表（未登记类型一律不是退出，fail-safe）
    if is_task_exit(payload.get("type", ""), message):
        return "resume", None
    # ★ 切换拦截必须在离题判定之前：「切换」不命中离题正则，漏拦截会被
    #   当成追问回答喂进分诊。精确匹配、只由用户显式关键词触发。
    if is_task_switch(message):
        return "switch", None

    # 影子模式：classify 照跑（[SIDE] 日志是误判率统计的数据源），
    # 路由是否改变由 SIDE_ASSISTANT_ENABLED 决定
    try:
        verdict = await classify_offtopic(question, message)
    except Exception as e:
        # classify 自身已兜底到 answer；这里再防一层 —— 判定器崩了
        # 最坏回到旁路上线前的行为，绝不能挡正常对话
        logger.warning(f"[CHAT] 离题判定异常，按回答处理: {type(e).__name__} {e}")
        verdict = "answer"
    if verdict != INTENT_OTHER or not settings.SIDE_ASSISTANT_ENABLED:
        return "resume", None

    try:
        # 摘除当前活跃子智能体的入口工具：旁路线程不得另起同种流程
        # （与挂起任务抢状态的老问题，对每个子智能体都成立）
        exclude = entry_tool_for(payload.get("type", ""))
        answer = await answer_offtopic(message, question, ctx, exclude_tool=exclude)
        # 暂存脱敏后的离题消息（入口已 mask）：确认「切换」后自动续发
        await _stash_switch_msg(config["configurable"]["thread_id"], message)
        return "bypass", _compose_bypass_reply(answer, question)
    except Exception as e:
        # 旁路助手失败：不回落 resume，回放追问 + 失败提示（§3.4）
        logger.warning(
            f"[CHAT] 旁路助手失败，回放追问 session={ctx.session_id}: "
            f"{type(e).__name__} {e}"
        )
        return "bypass", _compose_bypass_failure(question)


def _reply_from_result(result: dict) -> str:
    """从图运行结果提取给用户的回复。

    ★ 分诊追问轮图会暂停在工具内：最后一条消息是模型的 tool_call（content
    为空），追问文本只在 interrupt payload 里，必须从这里取。
    """
    interrupts = result.get("__interrupt__")
    if interrupts:
        question = (interrupts[0].value or {}).get("question", "")
        return question or "请继续描述故障细节。"
    return result["messages"][-1].content


async def _pending_question(agent, config: dict) -> str:
    """取快照里挂起的追问文本（没有则空串）。"""
    try:
        snapshot = await agent.aget_state(config)
    except Exception:
        return ""
    return _question_from_snapshot(snapshot)


async def _on_conversation_busy(agent, config: dict, session_id: str, exc: Exception):
    """分诊被拒（会话忙/系统容量满）的兜底：尽力把挂起的追问还给用户，而不是甩一个错误。

    ★ 为什么要捞追问而不是直接报错：call_triage_agent 在追问轮被拒时会把
      异常原样抛出图外（否则工具正常返回会消费掉挂起的 interrupt，会话
      状态机错位 —— 见 worker_tools._triage_busy_fallback）。checkpoint
      因此还停在追问点，这里把问题文本从快照里捞出来回放，用户重答即可。
      同一会话并发是**正常用户行为**（连点两次发送、多标签页），报一句
      「请稍后再试」等于把问题弄丢，用户不知道该答什么。
    """
    question = await _pending_question(agent, config)
    if question:
        logger.info(
            f"[CHAT] 忙被拒，回退为回放挂起追问 session={session_id} exc={type(exc).__name__}"
        )
        return ResponseSchema(data=ChatResponse(
            reply=question, session_id=session_id, triage_pending=True,
        ))

    if isinstance(exc, TriageSystemBusyError):
        logger.warning(f"[CHAT] 系统容量满且无挂起追问，按系统忙拒绝 session={session_id}")
        raise BizException("当前诊断请求较多，请稍后再试。", ERR_SYSTEM_BUSY)

    logger.warning(f"[CHAT] 会话忙且无挂起追问，拒绝并发 session={session_id}")
    raise BizException(
        "上一次请求还在处理中，请稍等几秒再发送。", ERR_CONVERSATION_BUSY,
    )


def _chat_turn_lock(thread_id: str):
    """chat 回合锁：保护本会话在 Supervisor checkpointer 里的消息历史。

    ★ 这是控制面（谁有权推进状态机）的互斥，与分诊数据锁（triage_state）
      覆盖的是不同资源，所以是两把前缀不同的独立锁，而不是同一把：
      本回合内会调用 call_triage_agent，工具自己会去拿 triage_lock ——
      合并成一把就是同一请求对自己加锁，不可重入会直接自锁。

    为什么必须有：两条并发请求（用户连点发送、多标签页、前端重试）会各自
    读历史、各自写 checkpoint，后写覆盖先写导致丢消息；而且两边各自判断
    「有没有挂起追问」形成 TOCTOU，可能同时对同一 thread 发 Command(resume)。

    ★ 这不是「理论上可能」：langgraph-checkpoint-redis 的 aput 里，更新
      「最新 checkpoint 指针」是一个裸 SET（aio.py 里
      `await self._redis.set(latest_pointer_key, checkpoint_key)`），
      checkpoint blob 的写入走 `pipeline(transaction=False)` —— 全链路没有
      CAS / WATCH / 版本比对。两条并发 run 各写各的 blob，最后写指针的那个赢，
      另一条的状态直接成为不可达的孤儿（表现就是丢消息）。所以这把锁是承重的，
      不是"再保险一道"。

    TTL 取 CHAT_LOCK_TIMEOUT_SECONDS（比会话锁小得多）：持有时长是本回合
    全部工具调用的累加（可以好几分钟），靠续租兜正常慢任务，TTL 只负责
    「进程崩溃后多久自动解锁」。
    """
    return session_lock(
        thread_id,
        prefix=CHAT_LOCK_PREFIX,
        ttl_seconds=settings.CHAT_LOCK_TIMEOUT_SECONDS,
    )


# ── 回合级结构化 trace ──────────────────────────────────────────────────
# v1（日志行）→ v2：字段补全（message 脱敏截断 + 工具序列 + prompt 版本），
# 双写 loguru [TRACE] 与 ai_trace 表（src/core/trace.py 统一收口，
# 后续接 Langfuse/OTel 在那里加 sink，本层零改动）。
# token 是 thread 累计口径（messages 带全量历史，逐条 usage_metadata 求和
# 会跨回合重复计），相邻两条 trace 相减即得单回合成本。

def _thread_token_usage(result: dict | None) -> dict:
    """按 AIMessage.usage_metadata 求和（thread 累计口径）。"""
    if not result:
        return {}
    prompt = completion = 0
    for m in result.get("messages", []):
        um = getattr(m, "usage_metadata", None)
        if um:
            prompt += um.get("input_tokens") or 0
            completion += um.get("output_tokens") or 0
    if prompt or completion:
        return {"thread_prompt_tokens": prompt, "thread_completion_tokens": completion}
    return {}


def _tools_from_result(result: dict | None) -> list[str]:
    """提取本回合被调用的工具名序列（去重保序，L0 回填的标注来源）。"""
    if not result:
        return []
    seen: list[str] = []
    for m in result.get("messages", []):
        for tc in getattr(m, "tool_calls", None) or []:
            name = tc.get("name") if isinstance(tc, dict) else None
            if name and name not in seen:
                seen.append(name)
    return seen


def _prompt_version() -> str:
    """当前生效的 prompt 版本组合（supervisor + triage）。"""
    from src.agents.supervisor_agent import SUPERVISOR_PROMPT_VERSION
    from src.agents.triage.prompts import TRIAGE_PROMPTS_VERSION
    return f"sup={SUPERVISOR_PROMPT_VERSION};triage={TRIAGE_PROMPTS_VERSION}"


async def _record_turn_trace(
    trace_id: str, ctx: UserContext, action: str, started: float,
    reply: str = "", result: dict | None = None, pending: bool | None = None,
    message: str = "", tool_calls: list[str] | None = None,
) -> None:
    """回合结束记一条结构化 trace。失败静默（trace 不能挡正常回复）。

    pending：本回合结束时是否挂起分诊追问（同步路径从 result 推导，
    SSE 路径由调用方显式传）。result 用于 token 记账与工具序列提取。
    """
    try:
        if pending is None:
            pending = bool(result and result.get("__interrupt__"))
        usage = _thread_token_usage(result)
        from src.core.trace import record_turn_trace, turn_trace_payload
        await record_turn_trace(turn_trace_payload(
            trace_id=trace_id,
            user_id=ctx.user_id,
            session_id=ctx.session_id,
            role=ctx.role,
            route=action,   # new | resume | bypass | switch
            business_line=ctx.business_line,
            message=message,
            tools=tool_calls if tool_calls is not None else _tools_from_result(result),
            latency_ms=int((time.perf_counter() - started) * 1000),
            reply_chars=len(reply or ""),
            pending_followup=pending,
            thread_prompt_tokens=usage.get("thread_prompt_tokens", 0),
            thread_completion_tokens=usage.get("thread_completion_tokens", 0),
            model=settings.CHAT_MODEL,
            prompt_version=_prompt_version(),
        ))
    except Exception:
        pass


async def _slot_protocol(req: ChatRequest, ctx: UserContext) -> bool:
    if req.slot_mode or req.case_id or req.question_id or req.session_id.startswith("slot-v1-"):
        return True
    if req.turn_id:
        from src.modules.alm.case_store import has_slot_turns
        return await has_slot_turns(ctx)
    # Clients that predate request IDs speak the original protocol.
    return False


def _slot_config(ctx: UserContext) -> dict:
    identity = json.dumps([ctx.user_id, ctx.business_line, ctx.session_id, ctx.access_version], ensure_ascii=False)
    namespace = hashlib.sha256(identity.encode()).hexdigest()
    return {"configurable": {"thread_id": f"slot1:{namespace}", "turn_id": ctx.turn_id}}


def _request_trace_id():
    trace_id = trace_id_var.get()
    return trace_id if trace_id and trace_id != "-" else new_trace_id()


async def _slot_events(req, ctx, trace_id=None):
    from src.agents.turn_execution import run_turn
    from src.agents.issue_history import enrich_case
    from src.core.trace import record_turn_trace, turn_trace_payload

    if not req.turn_id:
        raise HTTPException(422, "新版对话需提供 turn_id，重试时沿用原值")
    if not req.session_id.strip():
        raise HTTPException(422, "会话标识不能为空")
    if not req.message.strip():
        raise HTTPException(422, "消息不能为空")
    ctx = replace(ctx, slot_mode=True, turn_id=req.turn_id)
    lock_key = ctx.thread_key(ctx.session_id)
    trace_id = trace_id or _request_trace_id()
    meter = TurnMeter(req.turn_id)
    message = mask_free_text(req.message)
    done = {}
    metrics = None
    status = "failed"
    error_type = None
    try:
        async with _chat_turn_lock(lock_key), _tracked_turn(lock_key):
            agent = await _get_chat_agent(True)
            config = {**_slot_config(ctx), "callbacks": [meter]}
            if not req.session_id.startswith("slot-v1-") and not req.case_id:
                legacy = await agent.aget_state({"configurable": {"thread_id": lock_key}})
                if legacy.values or legacy.next:
                    raise HTTPException(409, "该会话已有历史，请新建会话启用槽位诊断")
            async with aclosing(run_turn(agent, config, ctx, req, message)) as events:
                while True:
                    # End the callback context before yielding across an ASGI boundary.
                    with meter.observing():
                        event = await anext(events, None)
                    if event is None:
                        break
                    if event["type"] == "done":
                        if event.get("case_view"):
                            event["case_view"] = await enrich_case(ctx, event["case_view"])
                        done = event
                        meter.route = event.pop("route", meter.route)
                        status = "partial" if event.get("side_status") == "failed" else "ok"
                        metrics = meter.finish(status)
                        event.update(trace_id=trace_id, metering=metrics, tool_calls=meter.tool_names())
                    yield event
    except (asyncio.CancelledError, GeneratorExit):
        if metrics is None:
            status = "cancelled"
        raise
    except ConversationBusyError as exc:
        error_type = type(exc).__name__
        raise BizException("上一次请求还在处理，请稍后重试原回合", ERR_CONVERSATION_BUSY) from exc
    except Exception as exc:
        error_type = type(exc).__name__
        raise
    finally:
        metrics = metrics or meter.finish(status, error_type)
        # Starlette cancels the generator on disconnect. Finish the best-effort
        # write in that case too, after releasing the conversation lock.
        with CancelScope(shield=True):
            await record_turn_trace(turn_trace_payload(
                trace_id=trace_id, user_id=ctx.user_id, session_id=ctx.session_id, role=ctx.role,
                route=meter.route, case_id=meter.case_id, turn_id=req.turn_id, metrics=metrics,
                business_line=ctx.business_line, message=message,
                tools=meter.tool_names(),
                latency_ms=metrics["latency_ms"], reply_chars=len(done.get("reply") or ""),
                pending_followup=bool(done.get("triage_pending")), prompt_version=_prompt_version(),
                model=next((op["name"] for op in metrics.get("operations", ())
                            if op.get("kind") == "model" and op.get("name")), ""),
                thread_prompt_tokens=None, thread_completion_tokens=None,
            ))


async def _slot_stream(req, ctx):
    trace_id = _request_trace_id()
    try:
        async with aclosing(_slot_events(req, ctx, trace_id)) as events:
            async for event in events:
                yield _sse_frame(event)
    except (HTTPException, BizException) as exc:
        from src.core.exceptions import BIZ_HTTP_STATUS
        status = exc.status_code if isinstance(exc, HTTPException) else BIZ_HTTP_STATUS.get(exc.code, 400)
        code = exc.status_code if isinstance(exc, HTTPException) else exc.code
        message = exc.detail if isinstance(exc, HTTPException) else exc.message
        yield _sse_frame({"type": "error", "code": code, "status": status, "message": message, "trace_id": trace_id})
    except Exception:
        logger.exception("[CHAT/STREAM] slot request failed trace_id={}", trace_id)
        yield _sse_frame({"type": "error", "code": ERR_INTERNAL, "status": 500,
                          "message": "服务暂不可用，可重试原回合", "trace_id": trace_id})


@router.post("", response_model=ResponseSchema[ChatResponse])
async def chat(
    req: ChatRequest,
    user: UserContext = Depends(get_current_user),
    _rl: None = Depends(_chat_rate_limit),
):
    """
    统一对话接口。

    路由依据（单一控制面 = Supervisor checkpointer）：
    - 分诊工具挂起等待追问回答（interrupt）→ Command(resume) 恢复
    - 挂起且判定离题且开关开 → 旁路回答 + 回放追问（不碰图）
    - 否则 → 作为新消息进 Supervisor 决策路由

    异常统一走全局处理器：500 只回兜底文案，str(e) 的内部细节绝不外泄。
    """
    import time

    trace_id = uuid.uuid4().hex[:12]
    started = time.perf_counter()
    ctx = _authed_ctx(user, req)
    if await _slot_protocol(req, ctx):
        async with aclosing(_slot_events(req, ctx)) as events:
            async for event in events:
                if event["type"] == "done":
                    return ResponseSchema(data=ChatResponse.model_validate(event), trace_id=event["trace_id"])
        raise RuntimeError("slot turn completed without a result")
    # thread_id 以认证身份开头：会话按用户物理隔离，猜 ID 劫持他人会话无效
    thread_id = ctx.thread_key(req.session_id)
    # 单图化百分比灰度：本用户本回合一锤定音（agent 与闸门同源）
    subgraph = _use_subgraph(ctx.user_id)
    agent = await _get_chat_agent(subgraph)
    config = {"configurable": {"thread_id": thread_id}}

    # 原始敏感数据不进 LLM：自由文本先打码（VIN/手机号）
    message = mask_free_text(req.message)

    try:
        async with _chat_turn_lock(thread_id):
            async with _tracked_turn(thread_id):
                action, bypass_reply = await _route_turn(agent, config, message, ctx)
                if action == "bypass":
                    # 离题请求：旁路回答 + 回放追问，图一次都没碰（状态零变动）
                    logger.info(
                        f"[CHAT] side bypass user={ctx.user_id} session={req.session_id}"
                    )
                    await _record_turn_trace(
                        trace_id, ctx, "bypass", started, reply=bypass_reply,
                        pending=True, message=message,
                    )
                    return ResponseSchema(data=ChatResponse(
                        reply=bypass_reply, session_id=req.session_id, triage_pending=True,
                    ))
                if action == "switch":
                    # 确认式换台：① 规范化退出令牌终结当前流程（复用既有退出分支，
                    # 旧/新路径都认）② 暂存的离题消息自动续发（无暂存则提示重发）
                    logger.info(f"[CHAT] task switch user={ctx.user_id} session={req.session_id}")
                    if subgraph:
                        async with triage_gate():
                            result = await agent.ainvoke(
                                Command(resume=SWITCH_EXIT_TOKEN), config=config, context=ctx,
                            )
                    else:
                        result = await agent.ainvoke(
                            Command(resume=SWITCH_EXIT_TOKEN), config=config, context=ctx,
                        )
                    stashed = await _pop_switch_msg(thread_id)
                    if stashed:
                        result2 = await agent.ainvoke(
                            {"messages": [{"role": "user", "content": stashed}]},
                            config=config, context=ctx,
                        )
                        reply = _reply_from_result(result) + "\n\n---\n\n" + _reply_from_result(result2)
                        pending = bool(result2.get("__interrupt__"))
                    else:
                        reply = _reply_from_result(result) + "\n\n请把你的新需求直接发送给我。"
                        pending = False
                    await _record_turn_trace(
                        trace_id, ctx, "switch", started, reply=reply,
                        pending=pending, message=message,
                    )
                    return ResponseSchema(data=ChatResponse(
                        reply=reply, session_id=req.session_id, triage_pending=pending,
                    ))
                if action == "resume":
                    logger.info(f"[CHAT] triage resume user={ctx.user_id} session={req.session_id}")
                    payload = Command(resume=message)
                else:
                    payload = {"messages": [{"role": "user", "content": message}]}
                if action == "resume" and subgraph:
                    # 编排图模式：闸门在图外（拒绝发生在任何图执行之前，
                    # 契约 [E] —— checkpoint 原地，忙回放兜底）
                    async with triage_gate():
                        result = await agent.ainvoke(payload, config=config, context=ctx)
                else:
                    result = await agent.ainvoke(payload, config=config, context=ctx)
    except (ConversationBusyError, TriageSystemBusyError) as e:
        return await _on_conversation_busy(agent, config, req.session_id, e)

    reply = _reply_from_result(result)
    await _record_turn_trace(
        trace_id, ctx, action, started, reply=reply, result=result, message=message,
    )
    return ResponseSchema(data=ChatResponse(
        reply=reply, session_id=req.session_id,
        triage_pending=bool(result.get("__interrupt__")),
    ))


# ── 回合取消（把既有的 fencing 取消能力接到用户手里）─────────────────────
# 机制：本进程内的回合任务登记（_tracked_turn）+ Redis pub/sub 跨 worker
# 分发 —— 多 worker 部署下，回合可能跑在任意一个进程里，取消信号必须
# 广播（CANCEL_CHANNEL），由「正持有该回合任务的进程」执行 task.cancel()。
# 取消 = CancelledError 在 await 点展开 → 回合锁随 async with 释放，
# 与 SSE 客户端断连走的是同一条已被验证的清理路径。

CANCEL_CHANNEL = "chat_cancel"
_running_turns: dict[str, asyncio.Task] = {}
_running_guard = None  # 延迟创建：事件循环启动后才能安全建 asyncio.Lock


def _get_running_guard():
    global _running_guard
    if _running_guard is None:
        _running_guard = asyncio.Lock()
    return _running_guard


@asynccontextmanager
async def _tracked_turn(thread_id: str):
    """登记本回合任务，供取消端点/订阅器 task.cancel()。"""
    task = asyncio.current_task()
    async with _get_running_guard():
        _running_turns[thread_id] = task
    try:
        yield
    finally:
        async with _get_running_guard():
            if _running_turns.get(thread_id) is task:
                _running_turns.pop(thread_id, None)


async def cancel_subscriber_loop() -> None:
    """订阅取消信号并取消本进程持有的回合任务（main lifespan 启动）。

    常驻重连：订阅异常退出后 2s 重建 —— 取消能力不允许因一次 Redis 抖动
    静默失效（失效期的取消请求只是无效果，不会误伤别的回合）。
    """
    while True:
        pubsub = None
        try:
            from src.infra.redis_cache import get_redis_client
            client = await get_redis_client()
            pubsub = client.pubsub()
            await pubsub.subscribe(CANCEL_CHANNEL)
            # Poll before the shared pool's 5s socket timeout, including during idle periods.
            while True:
                msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=2)
                if not msg or msg.get("type") != "message":
                    continue
                tid = msg.get("data")
                if isinstance(tid, bytes):
                    tid = tid.decode("utf-8", "replace")
                if not tid:
                    continue
                async with _get_running_guard():
                    task = _running_turns.get(tid)
                if task is not None and not task.done():
                    logger.warning(f"[CHAT] 取消进行中的回合 thread={tid}")
                    task.cancel()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"[CHAT] 取消订阅异常（2s 后重建）: {e}")
            await asyncio.sleep(2)
        finally:
            if pubsub is not None:
                try:
                    await pubsub.aclose()
                except Exception:
                    pass


class ChatCancelRequest(BaseModel):
    session_id: str = Field(..., max_length=100, description="要取消的会话 ID")


@router.post("/cancel", response_model=ResponseSchema)
async def chat_cancel(
    req: ChatCancelRequest,
    user: UserContext = Depends(get_current_user),
    _rl: None = Depends(rate_limit("chat_cancel", limit=10)),
):
    """取消本用户某会话正在进行的回合。

    ★ 只能取消自己的回合：thread_id 以认证身份开头，与回合锁同一口径
      —— 伪造 session_id 最多取消自己的会话，动不了别人的。
    取消效果：回合任务被 cancel（与 SSE 断连同一条清理路径，锁正常释放）；
    进行中的 LLM 调用结果作废，checkpoint 停在回合开始前的状态。
    """
    thread_id = user.thread_key(req.session_id)
    from src.agents.triage.lock import CHAT_LOCK_PREFIX, lock_key

    try:
        from src.infra.redis_cache import get_redis_client
        client = await get_redis_client()
        running = bool(await client.get(lock_key(CHAT_LOCK_PREFIX, thread_id)))
        if running:
            await client.publish(CANCEL_CHANNEL, thread_id)
    except Exception as e:
        logger.warning(f"[CHAT] 取消请求失败 thread={thread_id}: {e}")
        raise BizException("取消请求暂时失败，请稍后再试", ERR_INTERNAL)

    status = "cancel_requested" if running else "idle"
    return ResponseSchema(data={"status": status, "session_id": req.session_id})


# ── SSE 流式接口 ────────────────────────────────────────────────────────────

def _sse_frame(data: dict) -> str:
    """构建 SSE 帧：data: {json}\n\n"""
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


# 步骤帧的节点名 → 用户可读标签（前端进度提示用；未映射的节点原样透传）。
# 编排图（orchestrator）节点：supervisor/triage/triage_done；
# 旧路径（create_agent）内部节点：agent/tools。
_STEP_NODE_LABELS = {
    "supervisor": "意图路由",
    "triage": "故障诊断",
    "triage_done": "诊断收尾",
    "agent": "思考中",
    "tools": "工具调用",
}


async def _stream_turn_frames(agent, payload, config, ctx):
    """token + updates 双模式流：token 帧之间穿插 step 帧（节点完成事件）。

    step 帧（{"type":"step","node":...,"label":...}）是给前端做进度提示的
    （「意图路由 → 故障诊断」），也让分诊多跳轮的等待有中间反馈；
    token 帧与原 stream_mode="messages" 行为完全一致。
    """
    async for chunk in agent.astream(
        payload, config=config, context=ctx, stream_mode=["messages", "updates"],
    ):
        if not isinstance(chunk, tuple) or len(chunk) != 2:
            continue
        mode, data = chunk
        if mode == "messages":
            msg_chunk = data[0] if isinstance(data, tuple) and data else data
            if hasattr(msg_chunk, "content") and msg_chunk.content:
                yield _sse_frame({"type": "token", "content": msg_chunk.content})
        elif mode == "updates" and isinstance(data, dict):
            for node in data:
                if node == "__interrupt__":
                    continue
                yield _sse_frame({
                    "type": "step", "node": node,
                    "label": _STEP_NODE_LABELS.get(node, node),
                })


@router.post("/stream")
async def chat_stream(
    req: ChatRequest,
    user: UserContext = Depends(get_current_user),
    _rl: None = Depends(_chat_rate_limit),
):
    """
    流式对话接口（Server-Sent Events）。

    路由逻辑与同步接口一致（checkpointer 快照决定 resume 或新消息）。

    SSE 帧格式：
        data: {"type":"token","content":"..."}      LLM 增量文本
        data: {"type":"step","node":"triage","label":"故障诊断"}
                                                     节点完成事件（进度提示，可忽略）
        data: {"type":"done","session_id":"...","triage_pending":bool}
        data: {"type":"error","message":"...","trace_id":"..."}
    """
    ctx = _authed_ctx(user, req)

    if await _slot_protocol(req, ctx):
        return StreamingResponse(_slot_stream(req, ctx), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    async def event_generator():
        trace_id = uuid.uuid4().hex[:12]
        started = time.perf_counter()
        triage_pending = False   # 本回合结束时是否挂起追问（done 帧带给前端）
        try:
            thread_id = ctx.thread_key(req.session_id)
            config = {"configurable": {"thread_id": thread_id}}
            message = mask_free_text(req.message)
            # 单图化百分比灰度：与同步路径同一决策函数（同用户同路径）
            subgraph = _use_subgraph(ctx.user_id)
            agent = await _get_chat_agent(subgraph)

            # 回合锁与同步接口同一命名空间：流式/同步两种调用在同一个会话上
            # 也互相排斥，而不只是「同步 vs 同步」。
            # ★ 锁覆盖到 SSE 帧推送结束为止：生成器把帧 yield 给客户端时回合
            #   并未结束，checkpoint 仍在被写。客户端断开时 Starlette 取消
            #   该任务，CancelledError 落在 yield 处 → 这里展开释放锁。
            async with _chat_turn_lock(thread_id):
                async with _tracked_turn(thread_id):
                    action, bypass_reply = await _route_turn(agent, config, message, ctx)
                    if action == "bypass":
                        # 离题请求：跳过图 token 流，整段文本作为一帧下发（前端零协议改动）
                        logger.info(
                            f"[CHAT/STREAM] side bypass user={ctx.user_id} session={req.session_id}"
                        )
                        await _record_turn_trace(
                            trace_id, ctx, "bypass", started, reply=bypass_reply,
                            pending=True, message=message,
                        )
                        triage_pending = True   # 旁路不碰图，挂起原样保持
                        yield _sse_frame({"type": "token", "content": bypass_reply})
                    elif action == "switch":
                        # 换台：退出段 + 续发段串行流式，分隔线拼接
                        logger.info(f"[CHAT/STREAM] task switch user={ctx.user_id} session={req.session_id}")
                        if subgraph:
                            async with triage_gate():
                                async for frame in _stream_turn_frames(
                                    agent, Command(resume=SWITCH_EXIT_TOKEN), config, ctx,
                                ):
                                    yield frame
                        else:
                            async for frame in _stream_turn_frames(
                                agent, Command(resume=SWITCH_EXIT_TOKEN), config, ctx,
                            ):
                                yield frame
                        yield _sse_frame({"type": "token", "content": "\n\n---\n\n"})
                        stashed = await _pop_switch_msg(thread_id)
                        if stashed:
                            async for frame in _stream_turn_frames(
                                agent,
                                {"messages": [{"role": "user", "content": stashed}]},
                                config, ctx,
                            ):
                                yield frame
                            snapshot = await agent.aget_state(config)
                            triage_pending = any(t.interrupts for t in snapshot.tasks)
                            for task in snapshot.tasks:
                                for intr in task.interrupts:
                                    question = (intr.value or {}).get("question", "")
                                    if question:
                                        yield _sse_frame({"type": "token", "content": question})
                        else:
                            yield _sse_frame({"type": "token", "content": "请把你的新需求直接发送给我。"})
                    else:
                        if action == "resume":
                            logger.info(f"[CHAT/STREAM] triage resume user={ctx.user_id} session={req.session_id}")
                            payload = Command(resume=message)
                        else:
                            payload = {"messages": [{"role": "user", "content": message}]}

                        if action == "resume" and subgraph:
                            # 编排图模式：闸门在图外（拒绝发生在任何图执行之前，
                            # 契约 [E] —— checkpoint 原地，忙回放兜底）
                            async with triage_gate():
                                async for frame in _stream_turn_frames(agent, payload, config, ctx):
                                    yield frame
                        else:
                            async for frame in _stream_turn_frames(agent, payload, config, ctx):
                                yield frame

                        # 分诊追问轮图暂停在工具内，问题文本不经过消息流，从快照补推
                        snapshot = await agent.aget_state(config)
                        has_pending = any(t.interrupts for t in snapshot.tasks)
                        for task in snapshot.tasks:
                            for intr in task.interrupts:
                                question = (intr.value or {}).get("question", "")
                                if question:
                                    yield _sse_frame({"type": "token", "content": question})
                        await _record_turn_trace(
                            trace_id, ctx, action, started,
                            result={"messages": snapshot.values.get("messages", [])},
                            pending=has_pending,
                            message=message,
                        )
                        triage_pending = has_pending

            yield _sse_frame({"type": "done", "session_id": req.session_id, "triage_pending": triage_pending})

        except (ConversationBusyError, TriageSystemBusyError) as e:
            # 忙不是错：回放挂起追问（checkpoint 停在追问点，用户重答即可）；
            # 没有挂起追问则回一句可重试的业务提示，绝不能落进下面的
            # 「服务内部异常」文案 —— 那会让用户以为系统挂了。
            # ★ code 字段区分忙类业务错与真故障：前端据此渲染「可重试」
            #   的排队提示而不是错误样式（见 src/static/index.html）。
            logger.warning(
                f"[CHAT/STREAM] 忙被拒 exc={type(e).__name__} trace_id={trace_id}"
            )
            question = await _pending_question(agent, config)
            if question:
                triage_pending = True
                yield _sse_frame({"type": "token", "content": question})
            elif isinstance(e, TriageSystemBusyError):
                yield _sse_frame({
                    "type": "error",
                    "code": ERR_SYSTEM_BUSY,
                    "message": "当前诊断请求较多，请稍后再试。",
                    "trace_id": trace_id,
                })
            else:
                yield _sse_frame({
                    "type": "error",
                    "code": ERR_CONVERSATION_BUSY,
                    "message": "上一次请求还在处理中，请稍等几秒再发送。",
                    "trace_id": trace_id,
                })
            yield _sse_frame({"type": "done", "session_id": req.session_id, "triage_pending": triage_pending})

        except Exception:
            logger.exception(f"[CHAT/STREAM] error trace_id={trace_id}")
            yield _sse_frame({
                "type": "error",
                "code": ERR_INTERNAL,
                "message": "服务内部异常，请稍后重试",
                "trace_id": trace_id,
            })

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
