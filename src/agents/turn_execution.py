"""Execute one authenticated V1 chat request. Called under the existing conversation lock."""

import hashlib
import json
import re
from contextlib import aclosing, nullcontext
from dataclasses import replace

from fastapi import HTTPException
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from src.agents.llm_factory import build_chat_model
from src.agents.sub_agents import is_task_switch, SWITCH_EXIT_TOKEN
from src.agents.triage.gate import triage_gate
from src.agents.triage.offtopic import hits_offtopic_regex
from src.agents.triage.session_store import is_triage_exit
from src.agents.triage.session_graph import read_case_checkpoint
from src.agents.triage.slots import CORRECTION
from src.agents.workers.side_assistant import answer_offtopic
from src.core.config import get_settings
from src.core.logger import logger
from src.core.turn_meter import active_meter, in_phase
from src.modules.alm import case_store

_SIDE_REQUEST = re.compile(
    r"(?:先|顺便|另外|同时)?(?:帮我|麻烦|请)?(?:再)?(?:看(?:一[下眼]|看)?|解读|分析|查(?:一[下查]|询)?|读(?:一下)?|解释)(?:下)?"
)
_JOIN = re.compile(r"[，,。；;！!？?\n]+|(?=顺便|同时帮我|另外帮我)")
_REPORT_REF = re.compile(r"(?<![A-Za-z0-9_.-])([A-Za-z][A-Za-z0-9_.]*-\d+[A-Za-z0-9_.-]*)", re.ASCII)
_DRAFT = re.compile(
    r"^(?:请|帮我)?(?:生成|创建|保存|整理)(?:一份|一个)?(?:本次|当前)?(?:问题单|工单)草稿[。！! ]*$"
)
_SIDE_TOPIC = re.compile(r"报告|日志|LOG[-_ ]?\w+|文档|规范|统计|知识|历史|相似案例|相似工单|闭环工单|变更|标准|是什么意思", re.I)
_REPORT_FOLLOWUP = re.compile(r"^(?:请|麻烦|并|再|也|帮我)*(?:给出|列出|告诉我|标出|摘录|引用|列明|说明)")


def report_references(message, view):
    registered = [r["source_ref"] for r in (view or {}).get("reports", [])]
    mentioned = {
        ref
        for ref in registered
        if re.search(
            r"(?<![A-Za-z0-9_.-])" + re.escape(ref) + r"(?![A-Za-z0-9_.-])",
            message,
            re.I,
        )
    }
    for ref in _REPORT_REF.findall(message):
        if re.search(r"报告|日志|台架|扫描", message) or ref.upper().startswith(("LOG-", "RPT-")):
            mentioned.add(ref.upper().rstrip("."))
    return mentioned


def _matches_input(message, answer, side):
    """A model may split a request, but must retain its qualifiers and attribution."""
    if not isinstance(answer, str) or not isinstance(side, str) or not (answer or side):
        return False
    spans = sorted((message.find(part), part) for part in (answer, side) if part)
    cursor = 0
    for start, part in spans:
        if start < cursor or message[cursor:start].strip(" ，,。；;！!？?\t\n"):
            return False
        cursor = start + len(part)
    return not message[cursor:].strip(" ，,。；;！!？?\t\n")


async def split_request(question, message, *, judge=None):
    """Return exact input spans; never synthesize a user's answer from a report."""
    clauses = [c.strip() for c in _JOIN.split(message) if c.strip()]
    side = [
        c for c in clauses if _SIDE_TOPIC.search(c) and (_SIDE_REQUEST.search(c) or "什么意思" in c)
    ]
    if side:
        # A multi-line log belongs to the read task. Do not promote copied log
        # rows (or arbitrary report prose) to an engineer's own observation.
        first = message.find(side[0])
        before = message[:first].strip(" ，,。；;")
        if before and "\n" not in before and not _SIDE_TOPIC.search(before):
            return before, message[first:], False
        if (len(clauses) == 1 or "\n" in message
                or (not before and all(c in side or _REPORT_FOLLOWUP.match(c) for c in clauses))):
            return "", message, False
    if not hits_offtopic_regex(message) and not _SIDE_TOPIC.search(message):
        return message, "", False
    try:
        model = judge or build_chat_model(
            temperature=0,
            timeout=8,
            json_mode=True,
            model=get_settings().SIDE_ASSISTANT_MODEL,
        )
        result = await model.ainvoke(
            [
                (
                    "system",
                    "区分对工程师追问的回答或更正与临时查报告、知识或历史的请求。"
                    "只返回 JSON，answer 和 side 必须是原话的连续且不重叠片段，没有的填空串。"
                    "报告中的引文不是工程师的现场回答。无法判断时两项都为空。",
                ),
                (
                    "user",
                    json.dumps({"question": question, "message": message}, ensure_ascii=False),
                ),
            ]
        )
        fields = json.loads(result.content)
        answer, side_text = fields["answer"], fields["side"]
        if _matches_input(message, answer, side_text):
            return answer, side_text, False
    except Exception as exc:
        logger.info("[CASE] intent clarification required: {}", type(exc).__name__)
    return "", "", True


async def plan_request(message, pending, view, requested_question_id):
    actual = pending.get("question_id")
    if requested_question_id and requested_question_id != actual:
        raise HTTPException(409, "这道追问已经改变，请刷新案件后重试。")
    plan = {"kind": "new", "answer": "", "side": "", "question_id": actual}
    if view and _DRAFT.fullmatch(message.strip()):
        return dict(plan, kind="draft")
    if actual and (is_task_switch(message) or is_triage_exit(message)):
        return dict(
            plan,
            kind="switch" if is_task_switch(message) else "answer",
            answer=SWITCH_EXIT_TOKEN if is_task_switch(message) else message,
        )
    if not actual:
        if view and CORRECTION.search(message):
            if view.get("phase") == "exited":
                raise HTTPException(409, "本次诊断已退出，请新建诊断记录现场事实。")
            answer, side, ambiguous = await split_request("", message)
            if ambiguous or not answer:
                return dict(plan, kind="clarify")
            return dict(plan, kind="review", answer=answer, side=side)
        if view and _SIDE_REQUEST.search(message) and _SIDE_TOPIC.search(message):
            return dict(plan, kind="side", side=message)
        return plan
    answer, side, ambiguous = await split_request(pending["question"], message)
    if ambiguous:
        return dict(plan, kind="clarify")
    return dict(
        plan,
        kind="mixed" if answer and side else "side" if side else "answer",
        answer=answer,
        side=side,
        correction=bool(CORRECTION.search(answer)),
    )


def step(label):
    return {"type": "step", "node": "case", "label": label}


async def _create_receipt(req, ctx, config, message, pending, fingerprint):
    if req.case_id and pending.get("case_id") and req.case_id != pending["case_id"]:
        raise HTTPException(409, "当前追问属于另一次诊断，请刷新案件。")
    case_id = req.case_id or pending.get("case_id") or await case_store.latest_case_id(ctx)
    view = await case_store.get_case_view(ctx, case_id) if case_id else None
    meter = active_meter.get()
    if meter and meter.turn_id == ctx.turn_id and view:
        meter.case_id = view["case_id"]
    if view and view.get("pending") and not pending:
        raise HTTPException(
            409,
            "执行断点已失效，本次回答未提交。仍可查看原案，请在新会话重新诊断。",
        )
    plan = await in_phase("planning", plan_request(message, pending, view, req.question_id))
    if pending and plan["kind"] in {"mixed", "answer", "switch"} and not req.question_id:
        raise HTTPException(409, "回答需携带原追问标识，请刷新案件后重试。")
    if plan["kind"] == "new":
        # The supervisor binds this receipt only when it hands off an actual
        # diagnostic task. A second diagnosis in this chat gets its own case.
        case_id = None
    if meter and meter.turn_id == ctx.turn_id:
        meter.case_id, meter.route = case_id, plan["kind"]
    plan["case_id"] = case_id
    if plan["kind"] == "switch":
        from src.api.routers.chat import _read_switch_msg

        plan["next_request"] = await _read_switch_msg(
            f"{config['configurable']['thread_id']}:{case_id}"
        )
    return await case_store.load_or_create_turn(
        replace(ctx, case_id=case_id), ctx.turn_id, fingerprint, plan
    )


async def _read_side(message, ctx, config, view, cached):
    if cached:
        return cached["reply"], "done"
    try:
        answer = await answer_offtopic(
            message,
            ((view or {}).get("pending") or {}).get("text", ""),
            ctx,
            exclude_tool="call_triage_agent",
            read_only=True,
            callbacks=config.get("callbacks"),
        )
        for source_ref in report_references(message, view):
            if not await case_store.analyzed_in_turn(ctx, ctx.case_id, ctx.turn_id, source_ref):
                raise case_store.ReportStepIncomplete(
                    f"{source_ref} 尚未完成可核对的解读。请确认已登记报告，或重试原回合。"
                )
    except case_store.ReportStepIncomplete as exc:
        return exc.display, "failed"
    except Exception as exc:
        logger.warning("[CASE] side task failed: {}", type(exc).__name__)
        return "旁路任务暂未完成，可以重试。", "failed"
    await case_store.finish_step(ctx, ctx.turn_id, "side", {"reply": answer})
    if view and view.get("pending"):
        from src.api.routers.chat import _stash_switch_msg

        await _stash_switch_msg(f"{config['configurable']['thread_id']}:{ctx.case_id}", message)
    return answer, "done"


async def run_turn(agent, config, ctx, req, message):
    """Yield semantic progress and one committed user response for HTTP/SSE alike."""
    # The same turn ID cannot be rebound to a different case or question.
    fingerprint = json.dumps([req.message, req.case_id, req.question_id], ensure_ascii=False)
    receipt = await case_store.get_turn(ctx, ctx.turn_id, fingerprint)
    meter = active_meter.get()
    if meter and meter.turn_id == ctx.turn_id:
        meter.receipt_reused = receipt is not None
        if receipt:
            meter.case_id, meter.route = receipt.get("case_id"), receipt["plan"]["kind"]
    snapshot = await agent.aget_state(config)
    pending, inflight = await read_case_checkpoint(agent, config, snapshot)
    if snapshot.next and not pending and not inflight:
        inflight = (getattr(snapshot, "metadata", None) or {}).get("turn_id")
    if inflight and inflight != ctx.turn_id and not (receipt and "main" in receipt["steps"]):
        raise HTTPException(409, "另一个未完成的回合需要用原 turn_id 重试。")
    if not receipt:
        receipt = await _create_receipt(req, ctx, config, message, pending, fingerprint)
    plan = receipt["plan"]
    case_id = receipt.get("case_id") or plan.get("case_id")
    ctx = replace(ctx, case_id=case_id)
    current_view_id = case_id
    kind = plan["kind"]
    if meter and meter.turn_id == ctx.turn_id:
        meter.case_id, meter.route = case_id, kind
    steps = receipt.get("steps") or {}
    side_status = None
    view = await case_store.get_case_view(ctx, case_id) if case_id else None
    reply = steps.get("main", {}).get("reply", "")
    if kind == "clarify":
        reply = "请分别说明你亲自确认的事实，以及想查看的报告或资料。"
    elif kind == "draft" and "main" not in steps:
        draft = await case_store.create_case_draft(ctx, case_id, ctx.turn_id)
        reply = f"已保存问题单草稿 #{draft['draft_id']}，可核对案件事实、依据与下一步。"
        await case_store.finish_step(ctx, ctx.turn_id, "main", {"reply": reply})
    elif kind == "review" and "main" not in steps:
        from src.agents.triage.session_graph import review_case_projection

        if ctx.turn_id not in view.get("applied_turn_ids", []):
            findings = await case_store.accepted_findings(ctx, case_id)
            revised = await in_phase("review", review_case_projection(
                view,
                case_id=case_id,
                turn_id=ctx.turn_id,
                findings=findings,
                correction=plan["answer"],
                user_id=ctx.user_id,
            ))
            await case_store.save_projection(case_id, revised, ctx.turn_id)
        view = await case_store.get_case_view(ctx, case_id)
        reply = view.get("suggestion") or "已复核本案。"
        await case_store.finish_step(ctx, ctx.turn_id, "main", {"reply": reply})
    elif kind in {"new", "mixed", "answer", "switch"} and "main" not in steps:
        is_answer = bool(plan["answer"])
        current = pending.get("question_id")
        applied = view and ctx.turn_id in view.get("applied_turn_ids", [])
        prior_message = any(
            getattr(m, "id", None) == ctx.turn_id for m in snapshot.values.get("messages", [])
        )
        payload = None
        if inflight == ctx.turn_id:
            # The subgraph already accepted this operation. Even if the parent
            # still shows the previous interrupt, only continue its saved nodes.
            payload = None
        elif is_answer and current == plan["question_id"] and not applied:
            payload = Command(
                resume={
                    "case_id": case_id,
                    "question_id": current,
                    "answer": plan["answer"],
                    "turn_id": ctx.turn_id,
                    "action": "correct" if plan.get("correction") else "answer",
                    "revision": view["revision"],
                    "findings": await case_store.accepted_findings(ctx, case_id),
                }
            )
        elif not is_answer and not prior_message and not applied:
            payload = {"messages": [HumanMessage(content=message, id=ctx.turn_id)]}
        elif is_answer and not applied and not snapshot.next:
            raise HTTPException(409, "回答针对的追问已经结束，请刷新案件。")
        elif is_answer and current and current != plan["question_id"] and not applied:
            raise HTTPException(409, "回答针对的追问已经更新，请刷新案件。")
        if payload is not None or (snapshot.next and not pending):
            yield step("更新分诊事实" if is_answer else "分派任务")
            async with triage_gate() if is_answer else nullcontext():
                async for update in agent.astream(
                    payload,
                    config=config,
                    context=ctx,
                    stream_mode="updates",
                    durability="sync",
                ):
                    if "triage" in update:
                        yield step("已处理分诊")
        snapshot = await agent.aget_state(config)
        pending, inflight = await read_case_checkpoint(agent, config, snapshot)
        if inflight:
            raise HTTPException(503, "诊断尚未完成，请重试原回合。")
        current_receipt = await case_store.get_turn(ctx, ctx.turn_id)
        case_id = (current_receipt or {}).get("case_id") or case_id or pending.get("case_id")
        if meter and meter.turn_id == ctx.turn_id:
            meter.case_id = case_id
        ctx = replace(ctx, case_id=case_id)
        view = await case_store.get_case_view(ctx, case_id) if case_id else None
        messages = snapshot.values.get("messages", [])
        if view:
            reply = (view.get("pending") or {}).get("text") or view.get("suggestion", "")
        else:
            reply = messages[-1].content if messages else ""
        if not isinstance(reply, str):
            reply = ""
        await case_store.finish_step(ctx, ctx.turn_id, "main", {"reply": reply})
    if kind == "switch":
        if not plan.get("next_request"):
            reply += "\n请把你的新需求直接发送给我。"
        else:
            switched = steps.get("switched")
            if not switched:
                # A child receipt lets a task switch resume after the exit was
                # committed without replaying either the original answer or a write.
                child_id = "switch:" + hashlib.sha256(ctx.turn_id.encode()).hexdigest()
                child = req.model_copy(
                    update={
                        "message": plan["next_request"],
                        "turn_id": child_id,
                        "case_id": case_id,
                        "question_id": None,
                    }
                )
                child_cfg = {**config, "configurable": {**config["configurable"], "turn_id": child_id}}
                async with aclosing(
                    run_turn(
                        agent,
                        child_cfg,
                        replace(ctx, turn_id=child_id),
                        child,
                        plan["next_request"],
                    )
                ) as events:
                    async for event in events:
                        if event["type"] == "step":
                            yield event
                        elif event["type"] == "done":
                            switched = {
                                "reply": event["reply"],
                                "side_status": event["side_status"],
                                "case_id": (event["case_view"] or {}).get("case_id"),
                            }
                if switched["side_status"] != "failed":
                    await case_store.finish_step(ctx, ctx.turn_id, "switched", switched)
            reply += "\n\n" + switched["reply"]
            side_status = switched["side_status"]
            case_id = switched["case_id"] or case_id
    if plan.get("side"):
        if "side" not in steps:
            yield step("旁路助手处理插问")
        reply, side_status = await in_phase(
            "side", _read_side(plan["side"], ctx, config, view, steps.get("side"))
        )
    if case_id:
        view = await case_store.get_case_view(ctx, case_id)
        if plan.get("side") or kind == "clarify":
            latest = (view.get("pending") or {}).get("text") or view.get("suggestion")
            if latest:
                reply += f"\n\n本案当前进度：{latest}"
    yield {"type": "token", "content": reply}
    yield {
        "type": "done",
        "new_case": bool(case_id and (kind == "new" or case_id != current_view_id)),
        "reply": reply,
        "session_id": ctx.session_id,
        "triage_pending": bool(view and view.get("pending")),
        "case_view": view,
        "side_status": side_status,
        "turn_id": ctx.turn_id,
        "route": kind,
    }
