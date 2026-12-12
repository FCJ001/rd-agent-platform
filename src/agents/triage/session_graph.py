# ============================================================
# 多轮分诊会话子图（P1 单图化）
# 设计：docs/multi-agent-architecture-design.md §6.3
#
# 与旧机制（worker_tools.call_triage_agent 的工具内循环）的本质区别：
#   旧：interrupt 在工具里，工具是原子单元 —— resume 重放整个工具，
#       进度只能存外部 TriageSessionStore + 快进空转对齐。
#   新：分诊作为父图的【子图节点】，每个节点独立 checkpoint ——
#       追问等待是图内 interrupt，恢复从断点节点续跑，
#       **没有外部 store、没有快进、没有重放**。
#
# 节点复用 graph.py 的现有实现（extract/safety/query/ask/parse/conclude/
# save_record 全部原样），只重排等待结构：
#
#   intake（首轮：scope 初始化 + 词表加载）
#     → load_issue → extract → check_safety → query
#         ├─ 收敛 → conclude → save_record → END
#         └─ 未收敛 → ask_details → wait_answer(interrupt 等回答)
#                        ├─ 退出指令 → END（诊断作废）
#                        └─ 回答 → parse_answer → extract（下一轮循环）
#
# ★ resume 重放语义对齐：interrupt() 是 wait_answer 的第一条语句，
#   重放零 LLM 成本；ask_details 的 LLM 工作在上一节点已完成并落盘，
#   永不重跑 —— 这就是快进结构被消灭的机制根源。
#
# 机制依据：scripts/probe_orchestrator_mechanics.py 四项探针
# （agent 作父图节点 / 工具 Command 跳转 / 子图 interrupt+父图 resume /
#  子图二次进入状态不残留）在 langgraph 1.1.6 上全部验证通过。
# ============================================================

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from src.agents.triage import slots
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src.agents.triage.graph import (
    TriageDeps,
    _get_last_human_message,
    node_ask_details,
    node_check_safety,
    node_conclude,
    node_extract_phenomena,
    node_load_issue,
    node_parse_answer,
    node_query_candidates,
    node_save_record,
    load_phenomenon_vocabulary,
)
from src.agents.triage.session_store import is_triage_exit
from src.agents.triage.state import CandidateCause, TriagePhase, TriageState, TriageSessionState
from src.core.logger import logger
from src.core.deps import UserContext
from src.agents.issue_history import question_basis


def _interrupt_payload(round_no: int, question: str) -> dict:
    """挂起载荷 —— 与旧 worker_tools 的形状保持一致：
    chat 层的快照路由（_pending_question）、SSE 补推、前端渲染都依赖
    {"type": "triage_followup", "round", "question"} 这个契约，不能改。"""
    return {"type": "triage_followup", "round": round_no, "question": question[:500]}


def _pending_interrupt(snapshot):
    for task in snapshot.tasks:
        for item in task.interrupts:
            payload = item.value
            if isinstance(payload, dict) and payload.get("question"):
                return payload
    return {}


async def read_case_checkpoint(agent, config, snapshot):
    """Return the live question or the turn whose already-started graph task needs continuation.

    Redis may retain the parent triage task's previous interrupt alongside a child
    error. The child checkpoint owns the actual position; only a pending case_wait
    with its own interrupt can accept a new Command(resume=...).
    """
    fallback = _pending_interrupt(snapshot)
    if not any(getattr(t, "name", "") == "triage" for t in snapshot.tasks):
        return fallback, None
    detailed = await agent.aget_state(config, subgraphs=True)
    for task in detailed.tasks:
        if task.name != "triage":
            continue
        child = task.state
        if not hasattr(child, "values") or not isinstance(child.values, dict):
            continue
        view = child.values.get("case_view") or {}
        if not view.get("case_id"):
            continue
        if "case_wait" in child.next:
            pending = _pending_interrupt(child)
            if pending:
                return pending, None
        # case_evaluate / case_publish or a checkpoint immediately preceding
        # the actual wait/return: resume the saved work with None, not new input.
        return {}, (child.values.get("case_input") or {}).get("turn_id")
    return fallback, None


def _adopted_findings(rows, case_id):
    """调用方从授权案件取数。拒绝混入别案或未获采纳的发现。"""
    unique = {}
    for row in rows:
        if (
            row.get("case_id") in (case_id, None)
            and row.get("adopted") is True
            and row.get("alignment") == "in_window"
            and row.get("finding_id")
            and row.get("report_id") is not None
        ):
            unique[(row["report_id"], row["finding_id"])] = dict(row)
    return list(unique.values())


async def _evaluate_case(
    view,
    *,
    case_id,
    turn_id,
    text,
    user_id,
    findings,
    deps,
    review=False,
    correction=False,
    base_revision=0,
    vocabulary=None,
    ctx=None,
):
    """计算一份案件投影。主图与结论后复核共用相同的安全、召回与槽位规则。"""
    if not turn_id or not case_id or view.get("case_id", case_id) != case_id:
        raise ValueError("案件或操作标识不匹配")
    if turn_id in view.get("applied_turn_ids", []):
        return view
    revision = max(view.get("revision", 0), base_revision) + 1
    old_pending = view.get("pending")
    target = old_pending["slot_id"] if old_pending and not correction else None
    rows = view.get("observations", [])
    previous_ids = {o["observation_id"] for o in rows}
    if vocabulary is None:
        vocabulary = view.get("scoring_vocabulary", "")
        if text and view.get("business_line"):
            vocabulary = await load_phenomenon_vocabulary(view["business_line"])
    if text and deps is None:
        from src.agents.workers.triage_agent import TriageAgent

        deps = TriageAgent()._build_deps()
    if text:
        proposals = await slots.extract_proposals(text, target, vocabulary, deps.llm_json)
        rows = slots.merge_observations(
            rows, proposals, text=text, turn_id=turn_id, user_id=user_id, correction=correction, target=target
        )
    changed = {o["slot_id"] for o in rows if o["observation_id"] not in previous_ids}
    values = slots.effective_slots(rows)
    findings = _adopted_findings(findings, case_id)
    round_no = view.get("round", 0)
    answered_pending = bool(old_pending and text and (not correction or old_pending["slot_id"] in changed))
    if answered_pending:
        round_no += 1
    projected = slots.project_evidence(values, vocabulary, findings)
    engine = TriageState(
        **projected,
        business_line=view.get("business_line", ""),
        user_id=user_id,
        round=round_no,
        messages=[HumanMessage(content=text)] if text else [],
    )
    safety = await node_check_safety(engine, deps)
    candidates = []
    asked = list(view.get("asked", []))
    pending = None
    phase = "concluded"
    if safety.get("phase") == TriagePhase.END or view.get("safety_stop"):
        suggestion = safety.get("diagnostic_summary") or view["suggestion"]
        safety_stop = True
    elif view.get("phase") == "exited":
        phase, suggestion, safety_stop = "exited", view["suggestion"], False
    else:
        # Empty scope must never fan a case query out over all business lines.
        if not text and projected == view.get("projected_evidence"):
            # A report-only review changes no graph inputs for heartbeat/reconnect.
            # Reuse the case's scored candidates without creating an external model client.
            candidates = [CandidateCause.model_validate(c) for c in view.get("candidates", [])]
        elif projected["confirmed_phenomena"] and engine.business_line:
            if deps is None:
                from src.agents.triage.graph import TriageDeps
                from src.infra.db import session_scope

                deps = TriageDeps(llm_json=None, llm_chat=None, db_session_factory=session_scope)
            matched = await node_query_candidates(engine, deps)
            candidates = matched.get("candidate_causes", [])
        safety_stop = False
        suggestion = slots.recommendation(values, findings, candidates)
        next_slot = slots.select_next_slot(values, candidates, asked, round_no)
        if (
            correction
            and old_pending
            and old_pending["slot_id"] not in changed
            and values[old_pending["slot_id"]]["status"] == "missing"
        ):
            # An unrelated correction must not consume the pending question.
            next_slot = old_pending["slot_id"]
        basis = None
        if not review and not correction and not (old_pending and old_pending["slot_id"] not in changed):
            basis = await question_basis(ctx, values, findings, asked, round_no)
            if basis:
                next_slot = basis["slot_id"]
        if next_slot and not review:
            phase = "waiting"
            if old_pending and old_pending["slot_id"] == next_slot and next_slot not in changed:
                pending = old_pending
            else:
                question = slots.QUESTIONS[next_slot]
                if values[next_slot]["status"] == "conflict":
                    question = "同一时间窗的记录有分歧，请核对原始记录。" + question
                pending = {
                    "slot_id": next_slot,
                    "question_id": slots.stable_id(case_id, revision, next_slot),
                    "text": question,
                    "opened_at_revision": revision,
                }
                if basis:
                    pending["basis"] = basis
                asked.append(next_slot)
    return {
        **view,
        "case_id": case_id,
        "schema_version": 1,
        "revision": revision,
        "round": round_no,
        "phase": phase,
        "safety_stop": safety_stop,
        "observations": rows,
        "slots": values,
        "projected_evidence": projected,
        "scoring_vocabulary": slots.scoring_vocabulary(vocabulary),
        "suggestion": suggestion,
        "history_suggestion": (
            "触发安全警示，请按专业流程复核。" if safety_stop
            else slots.recommendation(values, findings, candidates, include_citation=False)
        ) if phase == "concluded" else None,
        "pending": pending,
        "asked": asked,
        "adopted_findings": findings,
        "candidates": [c.model_dump() for c in candidates],
        "applied_turn_ids": [*view.get("applied_turn_ids", []), turn_id],
        "last_applied_question_id": old_pending["question_id"] if answered_pending else None,
    }


async def review_case_projection(
    view, *, case_id, turn_id, findings, correction=None, user_id="", deps=None
):
    """用已结论案件快照重算，不虚构回答或恢复已结束的子图。调用方保存返回的投影。"""
    if view.get("pending"):
        raise ValueError("尚有待答问题，须在原诊断子图内更新")
    return await _evaluate_case(
        view,
        case_id=case_id,
        turn_id=turn_id,
        findings=findings,
        text=correction or "",
        user_id=user_id or view.get("user_id", ""),
        deps=deps,
        review=True,
        correction=bool(correction),
    )


async def _save_projection(view, turn_id):
    from src.modules.alm.case_store import save_projection

    await save_projection(view["case_id"], view, turn_id)


def build_triage_session_graph(deps: TriageDeps):
    """构建多轮分诊会话子图（编译产物，作为父图的 triage 节点）。"""

    async def _intake(state: TriageSessionState, config: RunnableConfig) -> dict:
        """首轮入口：从父图 task_scope 初始化引擎字段 + 加载词表。

        每次诊断（子图每次被进入）都全新跑一遍 —— P4 保证无残留。
        """
        scope = state.task_scope or {}
        config_values = config.get("configurable", {})
        case_id = scope.get("case_id") or config_values.get("case_id")
        business_line = scope.get("business_line") or ""
        vocabulary = await load_phenomenon_vocabulary(business_line) if business_line or (not scope.get("user_id") and not case_id) else ""
        logger.info(
            f"[TRIAGE-SG] intake session={scope.get('session_id')} "
            f"role={scope.get('viewer_role')} line={scope.get('business_line')}"
        )
        case_view = {}
        case_input = {}
        if case_id:
            case_view = {
                "case_id": case_id,
                "business_line": scope.get("business_line") or "",
                "user_id": scope.get("user_id") or "",
            }
            case_input = {
                "turn_id": scope.get("turn_id") or config_values.get("turn_id") or f"{case_id}:open",
                "answer": _get_last_human_message(state.messages),
            }
        return {
            "case_view": case_view,
            "case_input": case_input,
            "round": 0,
            "phase": TriagePhase.EXTRACT,
            "viewer_role": scope.get("viewer_role") or "customer",
            "owner_domain_id": scope.get("owner_domain_id"),
            "access_version": scope.get("access_version", 1),
            "business_line": scope.get("business_line") or "",
            "user_id": scope.get("user_id") or "",
            "session_id": scope.get("session_id") or "",
            "issue_id": scope.get("issue_id"),
            "phenomenon_vocabulary": vocabulary,
            # 上一场诊断的残留清洗（防御：正常路径 P4 已保证全新）
            "confirmed_phenomena": [],
            "denied_phenomena": [],
            "dtc_codes": [],
            "candidate_causes": [],
            "follow_up_questions": [],
            "force_conclude": False,
        }

    async def _wait_answer(state: TriageSessionState) -> dict:
        """等待用户回答挂起的追问。

        ★ interrupt() 必须是第一条语句：resume 重放本节点时零 LLM 成本，
        且拒绝/异常若发生在 interrupt 之前（[E] 语义），值不提交、重试用新值。
        """
        question = state.follow_up_questions[-1] if state.follow_up_questions else "请继续描述故障细节。"
        answer = interrupt(_interrupt_payload(state.round + 1, question))

        if is_triage_exit(answer):
            logger.info(f"[TRIAGE-SG] 用户退出诊断 round={state.round}")
            return {
                "phase": TriagePhase.END,
                "messages": [
                    AIMessage(
                        content="分诊已按你的要求退出，本轮诊断作废。如需重新诊断，请直接描述故障现象。"
                    )
                ],
            }

        # 回答入历史 + 轮次推进（与旧 run_triage 的逐轮语义一致：
        # 新一轮从 parse_answer 开始消化这条回答）
        return {
            "round": state.round + 1,
            "messages": [HumanMessage(content=answer)],
        }

    def _route_after_wait(state: TriageSessionState) -> str:
        if state.phase == TriagePhase.END:
            return "end"
        return "parse_answer"

    async def _case_evaluate(state: TriageSessionState):
        view, event = state.case_view, state.case_input
        turn_id, text = event["turn_id"], event["answer"]
        if is_triage_exit(text) and view.get("pending"):
            view = {
                **view,
                "pending": None,
                "phase": "exited",
                "suggestion": "已退出本次故障诊断。",
                "revision": max(view["revision"], event.get("revision", 0)) + 1,
                "applied_turn_ids": [*view["applied_turn_ids"], turn_id],
            }
        else:
            view = await _evaluate_case(
                view,
                case_id=view["case_id"],
                turn_id=turn_id,
                text=text,
                user_id=state.user_id,
                deps=deps,
                correction=event.get("action") == "correct",
                findings=event.get("findings", view.get("adopted_findings", [])),
                base_revision=event.get("revision", 0),
                vocabulary=state.phenomenon_vocabulary,
                ctx=UserContext(user_id=state.user_id, role=state.viewer_role,
                                owner_domain_id=state.owner_domain_id, business_line=state.business_line,
                                access_version=state.access_version),
            )
        return {"case_view": view}

    async def _case_publish(state: TriageSessionState):
        view = state.case_view
        await _save_projection(view, state.case_input["turn_id"])
        if not view["pending"]:
            return {"messages": [AIMessage(content=view["suggestion"])]}
        return {}

    async def _case_wait(state: TriageSessionState):
        view = state.case_view
        pending = view["pending"]
        # The HTTP entry normally rejects stale answers before resume. If a replay
        # still supplies one, park on the same question; throwing after interrupt
        # would leave that stale resume value in the node's replay sequence.
        while True:
            answer = interrupt(
                {
                    **_interrupt_payload(view["round"] + 1, pending["text"]),
                    "case_id": view["case_id"],
                    "question_id": pending["question_id"],
                    "slot_id": pending["slot_id"],
                }
            )
            if isinstance(answer, str):
                # Old UI and the explicit exit/switch tokens remain supported.
                answer = {
                    "answer": answer,
                    "case_id": view["case_id"],
                    "question_id": pending["question_id"],
                    "turn_id": slots.stable_id(
                        view["case_id"], pending["question_id"], view["revision"], answer
                    ),
                }
            if (
                isinstance(answer, dict)
                and isinstance(answer.get("turn_id"), str)
                and answer["turn_id"]
                and isinstance(answer.get("answer"), str)
                and answer.get("case_id") == view["case_id"]
                and answer.get("question_id") == pending["question_id"]
                and answer["turn_id"] not in view.get("applied_turn_ids", [])
            ):
                break
        # The committed node output is also a recovery marker if the next node fails.
        return {
            "case_input": answer,
            "messages": [HumanMessage(content=answer["answer"], id=answer["turn_id"])],
        }

    async def _load_issue(state):       return await node_load_issue(state, deps)
    async def _extract(state):          return await node_extract_phenomena(state, deps)
    async def _check_safety(state):     return await node_check_safety(state, deps)
    async def _query(state):            return await node_query_candidates(state, deps)
    async def _ask(state):              return await node_ask_details(state, deps)
    async def _parse(state):            return await node_parse_answer(state, deps)
    async def _conclude(state):         return await node_conclude(state, deps)
    async def _save_record(state):      return await node_save_record(state, deps)

    g = StateGraph(TriageSessionState)
    g.add_node("case_evaluate", _case_evaluate)
    g.add_node("case_publish", _case_publish)
    g.add_node("case_wait", _case_wait)
    g.add_node("intake", _intake)
    g.add_node("load_issue", _load_issue)
    g.add_node("extract_phenomena", _extract)
    g.add_node("check_safety", _check_safety)
    g.add_node("query_candidates", _query)
    g.add_node("ask_details", _ask)
    g.add_node("wait_answer", _wait_answer)
    g.add_node("parse_answer", _parse)
    g.add_node("conclude", _conclude)
    g.add_node("save_record", _save_record)

    g.add_edge(START, "intake")
    g.add_edge("intake", "load_issue")
    g.add_conditional_edges(
        "load_issue",
        lambda state: "case" if state.case_view else "legacy",
        {"case": "case_evaluate", "legacy": "extract_phenomena"},
    )
    g.add_edge("case_evaluate", "case_publish")
    g.add_conditional_edges(
        "case_publish",
        lambda state: "wait" if state.case_view.get("pending") else "done",
        {"wait": "case_wait", "done": END},
    )
    g.add_edge("case_wait", "case_evaluate")
    g.add_edge("extract_phenomena", "check_safety")
    g.add_edge("parse_answer", "extract_phenomena")

    def _route_after_safety(state: TriageSessionState) -> str:
        if state.phase == TriagePhase.END:
            return "end"
        if state.phase == TriagePhase.QUERY:
            return "query_candidates"
        return "ask_details"

    def _route_after_query(state: TriageSessionState) -> str:
        if state.phase == TriagePhase.CONCLUDE:
            return "conclude"
        return "ask_details"

    def _route_after_conclude(state: TriageSessionState) -> str:
        if state.candidate_causes:
            return "save_record"
        return "end"

    g.add_conditional_edges("check_safety", _route_after_safety, {
        "query_candidates": "query_candidates",
        "ask_details": "ask_details",
        "end": END,
    })
    g.add_conditional_edges("query_candidates", _route_after_query, {
        "conclude": "conclude",
        "ask_details": "ask_details",
    })
    # 追问完进等待节点（旧图是 end 本轮、工具层 interrupt；新图等待在图内）
    g.add_edge("ask_details", "wait_answer")
    g.add_conditional_edges("wait_answer", _route_after_wait, {
        "parse_answer": "parse_answer",
        "end": END,
    })
    g.add_conditional_edges("conclude", _route_after_conclude, {
        "save_record": "save_record",
        "end": END,
    })
    g.add_edge("save_record", END)

    return g.compile()
