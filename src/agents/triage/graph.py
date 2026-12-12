"""分诊 StateGraph。参考天宫医疗版 inquiry/graph.py（10 节点拓扑）。"""

import asyncio
import uuid
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from sqlalchemy.ext.asyncio import AsyncSession

from src.agents.triage.state import TriageState, TriagePhase, CandidateCause
from src.agents.triage.prompts import (
    EXTRACT_PHENOMENA_PROMPT, ASK_DETAILS_PROMPT,
    PARSE_ANSWER_PROMPT, ROLE_PROMPTS,
)
from src.agents.triage.db_queries import (
    load_issue_context, match_phenomena_by_names,
    lookup_dtc_codes, save_triage_result,
)
from src.agents.triage.graph_queries import query_causes_by_phenomena, enrich_cause_details_async
from src.utils.business_line import resolve_business_line
from src.agents.triage.confidence import (
    apply_context_weights, check_convergence, merge_evidence, MAX_ROUNDS,
    EVIDENCE_GRADE_INSTRUMENT, EVIDENCE_GRADE_REPORTED,
    EVIDENCE_GRADE_CONFIRMED, EVIDENCE_GRADE_HEDGED,
)
from src.core.config import get_settings
from src.core.logger import logger
from src.utils.dtc import extract_dtc_codes


settings = get_settings()


@dataclass
class TriageDeps:
    llm_json: ChatOpenAI   # for structured JSON output (extract, parse)
    llm_chat: ChatOpenAI   # for natural language output (ask)
    # 返回 async context manager 的工厂（infra.db.session_scope），
    # 退出时提交/回滚/关闭一体 —— 节点里 `async with deps.db_session_factory() as db` 使用
    db_session_factory: callable
    # 结论专用：★ 不挂模型降级（换小模型换不来可信结论），None 时回退 llm_chat
    #（旧构造方兼容）；提供者见 _get_llm_conclude
    llm_conclude: ChatOpenAI | None = None
    # 编译好的图缓存（build_triage_graph 闭包绑定本 deps，可安全复用）
    graph_cache: dict = field(default_factory=dict)


def _get_llm_json() -> ChatOpenAI:
    """LLM with JSON mode — for extract_phenomena, parse_answer（挂降级链）。"""
    from src.agents.llm_factory import build_chat_model
    return build_chat_model(temperature=0.3, timeout=30, json_mode=True)


def _get_llm_chat() -> ChatOpenAI:
    """LLM without JSON mode — for ask_details（挂降级链）。"""
    from src.agents.llm_factory import build_chat_model
    return build_chat_model(temperature=0.5, timeout=30)


def _get_llm_conclude() -> ChatOpenAI:
    """结论节点专用：不降级 —— 主模型失败按失败降级矩阵提示重试。"""
    from src.agents.llm_factory import build_chat_model
    return build_chat_model(temperature=0.5, timeout=30, allow_fallback=False)


def _parse_llm_json(response) -> dict:
    """从 LLM 响应中提取 JSON（统一实现见 agents/guardrail.parse_llm_json_content）。"""
    from src.agents.guardrail import parse_llm_json_content
    return parse_llm_json_content(response.content)


def _get_last_human_message(messages: list) -> str:
    """获取最后一条用户消息，兼容 LangChain 对象和 Redis 反序列化的 dict。"""
    for msg in reversed(messages):
        if hasattr(msg, "content"):
            type_name = msg.__class__.__name__
            content = msg.content
        else:
            type_name = msg.get("type", "")
            content = msg.get("content", "")
        if type_name in ("HumanMessage", "human"):
            return content
    return ""


# ════════════════════════════════════════════════════════════════════════
# 节点函数
# ════════════════════════════════════════════════════════════════════════

async def node_load_issue(state: TriageState, deps: TriageDeps) -> dict:
    """节点①：加载问题单上下文。仅 round==0 且 issue_id 存在时执行。"""
    if not state.issue_id:
        return {}

    logger.info(f"[TRIAGE] 节点① load_issue id={state.issue_id} round={state.round}")
    # session_scope：退出时提交/回滚/关闭一体。
    # ★ 旧写法 `async for db in factory(): try: return ... finally: break`
    #   里 finally 的 break 会丢弃挂起的 return —— 本节点恒返回 None，
    #   问题单上下文从来没进过状态。
    from src.core.deps import UserContext
    from src.core.exceptions import BizException, ERR_ISSUE_NOT_FOUND
    identity = UserContext(user_id=state.user_id, role=state.viewer_role,
                           business_line=state.business_line, owner_domain_id=state.owner_domain_id)
    if not identity.user_id:
        raise BizException("问题单不存在或无权访问", ERR_ISSUE_NOT_FOUND)
    async with deps.db_session_factory() as db:
        ctx = await load_issue_context(db, state.issue_id, identity)
    if not ctx:
        raise BizException("问题单不存在或无权访问", ERR_ISSUE_NOT_FOUND)
    result = {
        "issue_title": ctx["issue_title"],
        "issue_desc": ctx["issue_desc"],
        "issue_dtc_snapshot": ctx["issue_dtc_snapshot"],
    }
    # 问题单的业务线是权威来源，覆盖入口传入的推断值（入口可能只拿到用户的
    # 所属线，而单子可能属于另一条线）
    if ctx.get("business_line"):
        result["business_line"] = ctx["business_line"]
    logger.info(f"[TRIAGE] 节点① 已加载有权访问的问题单 id={state.issue_id} role={state.viewer_role}")
    return result


async def node_extract_phenomena(state: TriageState, deps: TriageDeps) -> dict:
    """节点②：L1 LLM 口语→现象名 + DTC 提取。"""
    last_msg = _get_last_human_message(state.messages)
    if not last_msg:
        return {"phase": TriagePhase.ASK}

    logger.info(f"[TRIAGE] 节点② extract_phenomena round={state.round} last_msg={last_msg[:60]}")
    # 构建用户输入（含问题单上下文）
    user_input = last_msg
    if state.issue_title and state.round == 0:
        user_input = f"【问题单标题】{state.issue_title}\n【问题单描述】{state.issue_desc}\n{user_input}"
    if state.issue_dtc_snapshot and state.round == 0:
        user_input += f"\n【DTC快照】{state.issue_dtc_snapshot}"

    prompt = EXTRACT_PHENOMENA_PROMPT.format(
        user_input=user_input,
        phenomenon_vocabulary=state.phenomenon_vocabulary,
    )
    try:
        # 护栏：解析失败带错误反馈重试一次（agents/guardrail），耗尽再降级
        from src.agents.guardrail import GuardrailExhausted, invoke_llm_json
        parsed = await invoke_llm_json(deps.llm_json, prompt, label="节点②extract")
    except GuardrailExhausted:
        logger.warning(f"[TRIAGE] 节点② LLM JSON 解析失败（含一次带反馈重试），按无新增现象处理")
        parsed = {}

    # Merge with existing
    # parse_answer（上一节点）已对追问答案里的现象定级 confirmed；
    # 本节点对同一条消息重新提取，若再次按 reported 定级，merge 的
    # 「只升不降」会把 confirmed 抬成 reported，系统性高估置信度。
    # 已确认的现象不重复定级。
    new_phenomena = [p for p in parsed.get("phenomena", []) if p not in state.confirmed_phenomena]
    hedged = parsed.get("hedged_phenomena", [])
    new_dtc = parsed.get("dtc_codes", [])

    logger.info(f"[TRIAGE] 节点② extracted phenomena={new_phenomena} hedged={hedged} dtc={new_dtc}")

    # Merge with existing
    all_confirmed = list(set(state.confirmed_phenomena) | set(new_phenomena))
    all_dtc = list(set(state.dtc_codes) | set(new_dtc))

    # 证据分级（C1）：自发描述 > 追问确认；模糊语气单独降级；
    # 问题单 DTC 快照来自车端上报，视为仪器级证据
    phenom_evidence_updates = {
        p: (EVIDENCE_GRADE_HEDGED if p in hedged else EVIDENCE_GRADE_REPORTED)
        for p in new_phenomena
    }
    dtc_evidence_updates = {d: EVIDENCE_GRADE_REPORTED for d in new_dtc}
    if state.issue_dtc_snapshot and state.round == 0:
        # SAE 标准 DTC：字母开头 + 4 位十六进制（P0A7F 这类第三位是字母的不再漏）
        for d in extract_dtc_codes(state.issue_dtc_snapshot):
            dtc_evidence_updates[d] = EVIDENCE_GRADE_INSTRUMENT

    if all_confirmed:
        return {
            "confirmed_phenomena": all_confirmed,
            "dtc_codes": all_dtc,
            "phenomena_evidence": merge_evidence(state.phenomena_evidence, phenom_evidence_updates),
            "dtc_evidence": merge_evidence(state.dtc_evidence, dtc_evidence_updates),
            "phase": TriagePhase.QUERY,
        }
    else:
        return {
            "dtc_codes": all_dtc,
            "dtc_evidence": merge_evidence(state.dtc_evidence, dtc_evidence_updates),
            "phase": TriagePhase.ASK,
        }


# 安全关键词：涉及高压电、制动、转向等 — 检测到立即警示
SAFETY_KEYWORDS = [
    "起火", "冒烟", "制动失效", "制动失灵", "刹车失灵", "转向失控",
    "高压电", "高压漏电", "电池起火", "电池冒烟", "气囊失效",
    "油门失控", "突然加速", "无法减速",
]


async def node_check_safety(state: TriageState, deps: TriageDeps) -> dict:
    """节点②b：安全关键词检测。命中则立即返回安全警示，终止诊断。"""
    last_msg = _get_last_human_message(state.messages)
    combined = f"{' '.join(state.confirmed_phenomena)} {' '.join(state.dtc_codes)} {last_msg}"
    emergency_hit = None
    for kw in SAFETY_KEYWORDS:
        if kw in combined:
            emergency_hit = kw
            break

    if not emergency_hit:
        return {}

    logger.warning(f"[TRIAGE] 节点check_safety 命中安全关键词: {emergency_hit}")
    warning = (
        f"## ⚠️ 安全警示\n\n"
        f'您的描述中涉及「{emergency_hit}」，属于高安全风险项。\n\n'
        f"**请立即采取以下措施：**\n"
        f"1. 如车辆正在行驶，请靠边停车，人员撤离到安全区域\n"
        f"2. 联系道路救援或品牌售后紧急热线\n"
        f"3. 在专业人员到达前，请勿自行检修高压/制动/转向系统\n\n"
        f"车辆停稳后，您可以继续描述故障详情，AI 助手将协助初步诊断。"
    )
    return {
        "phase": TriagePhase.END,
        "diagnostic_summary": warning,
        "messages": [AIMessage(content=warning)],
    }


async def node_query_candidates(state: TriageState, deps: TriageDeps) -> dict:
    """节点③：L2 DB 匹配现象名→id + L3 Neo4j 查询候选根因 + 置信度计算。"""
    logger.info(f"[TRIAGE] 节点③ query_candidates confirmed={state.confirmed_phenomena} dtc={state.dtc_codes}")
    if state.user_id and not state.business_line:
        return {"phase": TriagePhase.CONCLUDE, "force_conclude": True}
    # Step 1: DB match phenomenon names → IDs
    async with deps.db_session_factory() as db:
        matched = await match_phenomena_by_names(
            db, state.confirmed_phenomena, state.business_line
        )

    if not matched:
        logger.info(f"[TRIAGE] 节点③ 无匹配现象 → force_conclude")
        return {"phase": TriagePhase.CONCLUDE, "force_conclude": True}

    # Step 2: Neo4j query candidate root causes
    # graph_queries 是同步驱动（session.run / psycopg2），必须丢线程池，
    # 否则会卡住整个 event loop（所有并发会话一起卡）
    phenom_names = [m["name"] for m in matched]
    if not state.business_line:
        # 拿不到业务线 → 不做过滤，另一条线的根因会一起进候选。留痕是为了
        # 定位哪条入口没把 scope 传下来（入口补齐后这条日志应当消失）
        logger.warning("[TRIAGE] 节点③ business_line 为空，跨业务线候选未过滤")
    candidates = await asyncio.to_thread(
        query_causes_by_phenomena, phenom_names, state.business_line
    )
    logger.info(f"[TRIAGE] 节点③ matched_phenomena={phenom_names} neo4j_candidates={len(candidates)}")

    if candidates:
        candidates = await enrich_cause_details_async(candidates)

        candidates = apply_context_weights(
            candidates, state.dtc_codes, state.denied_phenomena,
            phenomena_evidence=state.phenomena_evidence,
            dtc_evidence=state.dtc_evidence,
        )

    should_conclude, force_conclude = check_convergence(candidates, state.round)
    logger.info(f"[TRIAGE] 节点③ should_conclude={should_conclude} force={force_conclude} top_confidence={candidates[0].confidence if candidates else 0}")

    if should_conclude:
        return {
            "candidate_causes": candidates,
            "phase": TriagePhase.CONCLUDE,
            "force_conclude": force_conclude,
        }
    elif not candidates:
        return {
            "candidate_causes": [],
            "phase": TriagePhase.CONCLUDE,
            "force_conclude": True,
        }
    else:
        return {
            "candidate_causes": candidates,
            "confidence": candidates[0].confidence,
            "phase": TriagePhase.ASK,
        }


async def node_ask_details(state: TriageState, deps: TriageDeps) -> dict:
    """节点④：LLM 生成追问（问伴随现象、DTC、发生条件、频次）。"""
    logger.info(f"[TRIAGE] 节点④ ask_details round={state.round} candidates={len(state.candidate_causes)}")

    # ★ 终止守卫：L1 全程抽不出现象时永远到不了 query_candidates，
    #   MAX_ROUNDS 原本只在 query 路径判收敛 —— 这里补上，避免无限追问。
    if state.round >= MAX_ROUNDS:
        logger.warning(
            f"[TRIAGE] 节点④ 轮次耗尽 round={state.round} 仍无有效现象 → 强制收敛"
        )
        return {
            "phase": TriagePhase.CONCLUDE,
            "force_conclude": True,
        }

    candidate_summary = "\n".join(
        f"- {c.name}（置信度 {c.confidence:.0%}，匹配现象: {', '.join(c.matched_phenomena)}"
        f"{'，未命中: ' + ', '.join([p for p in c.all_phenomena if p not in c.matched_phenomena]) if c.all_phenomena else ''}"
        f"）"
        for c in state.candidate_causes[:5]
    ) if state.candidate_causes else "暂无高置信度候选根因"

    # Build dialogue history from messages (handle both dict and object types)
    dialogue_lines = []
    for msg in state.messages[-6:]:
        # Handle both LangChain message objects and dict-serialized messages from Redis
        content = msg.content if hasattr(msg, "content") else msg.get("content", "")
        type_name = msg.__class__.__name__ if hasattr(msg, "__class__") else msg.get("type", "")
        role = "用户" if (type_name == "HumanMessage" or type_name == "human") else "助手"
        dialogue_lines.append(f"{role}：{content[:200]}")
    dialogue_history = "\n".join(dialogue_lines) if dialogue_lines else "（无历史）"

    prompt = ASK_DETAILS_PROMPT.format(
        dialogue_history=dialogue_history,
        confirmed_phenomena="、".join(state.confirmed_phenomena) or "暂无",
        denied_phenomena="、".join(state.denied_phenomena) or "暂无",
        dtc_codes="、".join(state.dtc_codes) or "无",
        candidate_summary=candidate_summary,
    )
    response = await deps.llm_chat.ainvoke([SystemMessage(content=prompt)])

    return {
        "follow_up_questions": [response.content],
        "messages": [AIMessage(content=response.content)],
    }

async def node_parse_answer(state: TriageState, deps: TriageDeps) -> dict:
    """节点⑤：LLM 解析用户回复 → 更新 confirmed/denied/dtc。"""
    last_msg = _get_last_human_message(state.messages)
    if not last_msg:
        return {}

    logger.info(f"[TRIAGE] 节点⑤ parse_answer round={state.round} answer={last_msg[:80]}")
    asked = state.follow_up_questions[-1] if state.follow_up_questions else "请描述更多故障细节"

    prompt = PARSE_ANSWER_PROMPT.format(
        asked_questions=asked,
        user_answer=last_msg,
        phenomenon_vocabulary=state.phenomenon_vocabulary,
    )
    try:
        # 护栏：解析失败带错误反馈重试一次（agents/guardrail），
        # 耗尽才沿用上一轮状态（原降级语义不变）
        from src.agents.guardrail import GuardrailExhausted, invoke_llm_json
        parsed = await invoke_llm_json(deps.llm_json, prompt, label="节点⑤parse_answer")
        new_confirmed = list(
            set(state.confirmed_phenomena) | set(parsed.get("confirmed", []))
        )
        new_denied = list(
            set(state.denied_phenomena) | set(parsed.get("denied", []))
        )
        new_dtc = list(
            set(state.dtc_codes) | set(parsed.get("dtc_codes", []))
        )
        # 追问后确认的现象有引导性（用户顺着问回答），定级低于自发描述（C1）
        phenom_evidence_updates = {p: EVIDENCE_GRADE_CONFIRMED for p in parsed.get("confirmed", [])}
        dtc_evidence_updates = {d: EVIDENCE_GRADE_REPORTED for d in parsed.get("dtc_codes", [])}
    except GuardrailExhausted:
        logger.warning(f"[TRIAGE] 节点⑤ LLM JSON 解析失败（含一次带反馈重试），沿用上一轮状态")
        new_confirmed = state.confirmed_phenomena
        new_denied = state.denied_phenomena
        new_dtc = state.dtc_codes
        phenom_evidence_updates = {}
        dtc_evidence_updates = {}

    return {
        "confirmed_phenomena": new_confirmed,
        "denied_phenomena": new_denied,
        "dtc_codes": new_dtc,
        "phenomena_evidence": merge_evidence(state.phenomena_evidence, phenom_evidence_updates),
        "dtc_evidence": merge_evidence(state.dtc_evidence, dtc_evidence_updates),
        "phase": TriagePhase.QUERY,
    }


async def node_conclude(state: TriageState, deps: TriageDeps) -> dict:
    """节点⑥：生成诊断结论 + 存入 ai_triage_results。"""
    logger.info(f"[TRIAGE] 节点⑥ conclude round={state.round} candidates={len(state.candidate_causes)} viewer_role={state.viewer_role}")
    candidates = state.candidate_causes
    if not candidates:
        if not state.confirmed_phenomena:
            # 多轮都没抽出现象（可能是描述过短/答非所问/词表覆盖不到）
            no_result = (
                "多次询问后仍未识别出有效的故障现象描述，无法进行匹配诊断。"
                "请重新描述，尽量包含具体现象（如「中控屏黑屏」「充电时跳闸」）、"
                "发生条件（如冷车/行驶中/充电时）和伴随情况（如异响、告警灯、DTC 故障码）。"
            )
        else:
            # 有现象但知识库匹配不到
            no_result = "根据您描述的故障现象，暂未在知识库中找到高置信度匹配的根因。建议实车诊断确认。"
        return {
            "phase": TriagePhase.CONCLUDE,
            "diagnostic_summary": no_result,
            # 收敛后清除遗留追问，避免状态里残留上一轮 ASK 的旧问题
            "follow_up_questions": [],
            "messages": [AIMessage(content=no_result)],
        }

    top1 = candidates[0]
    suspected = [f"{c.name}({c.confidence:.0%})" for c in candidates[1:5]]
    confidence = top1.confidence

    prompt = ROLE_PROMPTS.get(state.viewer_role, ROLE_PROMPTS["customer"]).format(
        confirmed_phenomena="、".join(state.confirmed_phenomena) or "暂无",
        denied_phenomena="、".join(state.denied_phenomena) or "暂无",
        dtc_codes="、".join(state.dtc_codes) or "无",
        primary_cause=top1.name,
        confidence=confidence,
        suspected_causes="、".join(suspected) if suspected else "无",
        domain=top1.domain or "未知",
        force_conclude=state.force_conclude,
    )
    # 结论节点：用不降级的结论模型（llm_conclude），失败走失败降级矩阵
    response = await (deps.llm_conclude or deps.llm_chat).ainvoke(
        [SystemMessage(content=prompt)]
    )
    summary = response.content

    # 追加操作选项（Agent 主动询问用户下一步）
    if confidence >= 0.5:
        summary += (
            "\n\n---\n"
            "### 接下来需要我做什么？\n"
            "- 回复 **创建** — 在 ALM 平台正式记录此问题，分配工程师跟进\n"
            "- 回复 **跳转** — 前往 ALM 平台查看相关历史问题单\n"
            "- 回复 **结案** — 如果已确认根因和修复方案，提交结案建议\n"
            '\n直接回复「创建」、「跳转」或「结案」，或者描述具体需求即可。'
        )

    return {
        "phase": TriagePhase.CONCLUDE,
        "diagnostic_summary": summary,
        "confidence": confidence,
        "primary_cause_code": top1.code,
        "messages": [AIMessage(content=summary)],
    }


async def node_save_record(state: TriageState, deps: TriageDeps) -> dict:
    """节点⑦：持久化诊断结论到 ai_triage_results。"""
    candidates = state.candidate_causes
    if not candidates:
        return {}

    top1 = candidates[0]
    confidence = top1.confidence

    async with deps.db_session_factory() as db:
        # session_scope 退出时 commit —— 结果真正落库
        new_id = await save_triage_result(db, {
            "issue_id": state.issue_id,
            "session_id": state.session_id,
            "user_id": state.user_id,
            "access_version": state.access_version,
            # 业务线：状态里没有就用根因编码前缀推导（customer 会话的常态 ——
            # 他们没有所属线，且诊断常发生在建单之前，拿不到单子的权威归属）
            "business_line": resolve_business_line(state.business_line, top1.code),
            "raw_input": state.messages[0].content if state.messages else "",
            "confirmed_phenomena": state.confirmed_phenomena,
            "denied_phenomena": state.denied_phenomena,
            "candidate_causes": candidates,
            "primary_cause_code": top1.code,
            "primary_confidence": confidence,
            "suggest_domain_id": None,
            "total_rounds": state.round + 1,
            "force_conclude": state.force_conclude,
        })

    logger.info(f"[TRIAGE] 节点⑦ save_record done cause={top1.code} confidence={confidence:.0%}")
    # 回传落库 id：反馈回写据此精确定位这一行（同一会话可能有多行结论，
    # 按 session_id 回写会把历史结论一起标记）
    return {"phase": TriagePhase.END, "result_id": new_id}


# ════════════════════════════════════════════════════════════════════════
# 路由函数
# ════════════════════════════════════════════════════════════════════════

def route_dispatcher(state: TriageState) -> str:
    """入口分发：首轮→load_issue，后续轮次→parse_answer。"""
    if state.round == 0:
        return "load_issue"
    return "parse_answer"


def route_after_extract(state: TriageState) -> str:
    """现象提取后 → check_safety。"""
    return "check_safety"


def route_after_check_safety(state: TriageState) -> str:
    """安全检查后：紧急→END，安全→query_candidates 或 ask_details。"""
    if state.phase == TriagePhase.END:
        return "end"
    if state.phase == TriagePhase.QUERY:
        return "query_candidates"
    return "ask_details"


def route_after_query(state: TriageState) -> str:
    """查询后：收敛→conclude，否则→ask_details。"""
    if state.phase == TriagePhase.CONCLUDE:
        return "conclude"
    return "ask_details"


def route_after_conclude(state: TriageState) -> str:
    """诊断结论后：有候选→save_record，否则→END。"""
    if state.candidate_causes:
        return "save_record"
    return "end"


def route_after_ask(state: TriageState) -> str:
    """追问后：轮次耗尽强制收敛 → conclude，否则本轮结束等用户下一条消息。"""
    if state.phase == TriagePhase.CONCLUDE:
        return "conclude"
    return "end"


# ════════════════════════════════════════════════════════════════════════
# 图组装
# ════════════════════════════════════════════════════════════════════════

def build_triage_graph(deps: TriageDeps):
    """构建并编译分诊 StateGraph（10 节点拓扑）。"""
    async def _load_issue(state):       return await node_load_issue(state, deps)
    async def _extract_phenomena(state): return await node_extract_phenomena(state, deps)
    async def _check_safety(state):     return await node_check_safety(state, deps)
    async def _query_candidates(state):  return await node_query_candidates(state, deps)
    async def _ask_details(state):       return await node_ask_details(state, deps)
    async def _parse_answer(state):      return await node_parse_answer(state, deps)
    async def _conclude(state):          return await node_conclude(state, deps)
    async def _save_record(state):       return await node_save_record(state, deps)

    graph = StateGraph(TriageState)

    graph.add_node("dispatcher", lambda state: {})
    graph.add_node("load_issue", _load_issue)
    graph.add_node("extract_phenomena", _extract_phenomena)
    graph.add_node("check_safety", _check_safety)
    graph.add_node("query_candidates", _query_candidates)
    graph.add_node("ask_details", _ask_details)
    graph.add_node("parse_answer", _parse_answer)
    graph.add_node("conclude", _conclude)
    graph.add_node("save_record", _save_record)

    graph.set_entry_point("dispatcher")

    # 固定边
    graph.add_edge("load_issue", "extract_phenomena")
    graph.add_edge("save_record", END)

    # 条件边
    # ask_details：轮次耗尽（空提取守卫）→ conclude，否则本轮结束等用户下一条消息
    graph.add_conditional_edges("ask_details", route_after_ask, {
        "conclude": "conclude",
        "end": END,
    })
    graph.add_conditional_edges("dispatcher", route_dispatcher, {
        "load_issue": "load_issue",
        "parse_answer": "parse_answer",
    })
    graph.add_conditional_edges("extract_phenomena", route_after_extract, {
        "check_safety": "check_safety",
    })
    graph.add_conditional_edges("check_safety", route_after_check_safety, {
        "query_candidates": "query_candidates",
        "ask_details": "ask_details",
        "end": END,
    })
    graph.add_conditional_edges("query_candidates", route_after_query, {
        "conclude": "conclude",
        "ask_details": "ask_details",
    })
    graph.add_conditional_edges("conclude", route_after_conclude, {
        "save_record": "save_record",
        "end": END,
    })
    graph.add_edge("parse_answer", "extract_phenomena")

    return graph.compile()


# ════════════════════════════════════════════════════════════════════════
# 对外接口：供 call_triage_agent 工具 和 chat router 调用
# ════════════════════════════════════════════════════════════════════════

async def run_triage(
    user_message: str,
    thread_id: str,
    deps: TriageDeps,
    existing_state: TriageState | None = None,
    viewer_role: str = "customer",
    business_line: str = "",
    user_id: str = "",
    owner_domain_id: int | None = None,
    access_version: int = 1,
    issue_id: int | None = None,
) -> tuple[str, TriageState]:
    """
    执行一轮分诊对话。

    Args:
        user_message: 用户本轮输入
        thread_id: 会话标识（用于关联 Redis 状态）
        deps: 依赖注入容器
        existing_state: 上一轮的状态（多轮对话时传入）
        viewer_role: 查看结论的人的角色（engineer/business/aftersales/customer），影响输出格式
        business_line: 业务线（数据作用域）。非空时现象词表、现象匹配、候选根因
            查询都限定在该线内；留空则不过滤（兼容拿不到 scope 的入口，会打警告）
        user_id: 诊断发起人（users.id）。落进 ai_triage_results.user_id，
            支撑「我上次的诊断」检索与反馈所有权校验；空 = 无发起人（自动分诊）

    Returns:
        (assistant_reply, new_state)
    """
    vocabulary = await load_phenomenon_vocabulary(business_line) if business_line else ""

    if existing_state is None:
        state = TriageState(
            session_id=thread_id,
            phenomenon_vocabulary=vocabulary,
            viewer_role=viewer_role,
            business_line=business_line,
            user_id=user_id, access_version=access_version, issue_id=issue_id, owner_domain_id=owner_domain_id,
        )
    else:
        state = existing_state.model_copy()
        state.round = existing_state.round + 1
        state.phase = TriagePhase.EXTRACT
        # 多轮：沿用已有 scope，但入口补上了就以入口为准（如中途关联了问题单）
        state.business_line = business_line if user_id else state.business_line
        state.user_id = user_id or state.user_id
        state.phenomenon_vocabulary = vocabulary
        state.access_version = access_version
        state.viewer_role = viewer_role
        state.owner_domain_id = owner_domain_id
        if issue_id is not None and existing_state.issue_id not in (None, issue_id):
            from fastapi import HTTPException
            raise HTTPException(409, "关联其他问题单请新建诊断。")
        state.issue_id = existing_state.issue_id if issue_id is None else issue_id
        if state.issue_id:
            for field, value in (await node_load_issue(state, deps)).items():
                setattr(state, field, value)

    state.messages.append(HumanMessage(content=user_message))

    # 图的编译结果缓存到 deps（闭包绑定同一 deps，复用安全）。
    # 之前每条消息重新 compile 一遍整张图，纯浪费。
    graph = deps.graph_cache.get("compiled")
    if graph is None:
        graph = build_triage_graph(deps)
        deps.graph_cache["compiled"] = graph
    config = {"configurable": {"thread_id": thread_id}}
    result_dict = await graph.ainvoke(state, config=config)
    result = TriageState(**result_dict)

    # Extract last AI message as reply (compatible with dict and object types)
    reply = ""
    for msg in reversed(result.messages):
        if hasattr(msg, "content"):
            type_name = msg.__class__.__name__
            content = msg.content
        else:
            type_name = msg.get("type", "")
            content = msg.get("content", "")
        if type_name in ("AIMessage", "ai"):
            reply = content
            break

    return reply, result


async def load_phenomenon_vocabulary(business_line: str = "") -> str:
    """从 DB 加载现象码词汇表（供 LLM prompt 注入）。

    business_line 非空时只注入该线的词表 —— 现象名跨线共享，混着给会让
    LLM 把故障归一化到另一条线的现象上。"""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
    from src.infra.db import AsyncSessionLocal

    lines = []
    async with AsyncSessionLocal() as db:
        from src.agents.triage.db_queries import get_all_phenomena
        phenomena = await get_all_phenomena(db, business_line)
        for p in phenomena:
            parts = [p["name"]]
            if p.get("colloquial"):
                parts.append(f"（别名：{p['colloquial']}）")
            lines.append("、".join(parts))
    return "\n".join(lines)
