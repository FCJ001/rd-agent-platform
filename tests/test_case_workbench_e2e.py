"""黑屏案例的 HTTP → LangGraph → Redis Stack/PG 联调。

在独立的 PostgreSQL 测试库和 Redis Stack 上运行。以下端口示例应换成实际映射。
该测试会创建测试用户、案件、报告及草稿；在使用完可丢弃的测试实例中运行。

    export APP_ENV=dev CASE_E2E=1
    export DB_HOST=127.0.0.1 DB_PORT=57135 DB_NAME=triage_smoke DB_USER=postgres DB_PASSWORD=postgres
    export REDIS_HOST=127.0.0.1 REDIS_PORT=57134 REDIS_DB=0 REDIS_PASSWORD=''
    python -m alembic upgrade head
    python -m pytest -m integration tests/test_case_workbench_e2e.py -q
    # 自选：使用项目配置的真实主/旁路模型及 API 密钥发送同样的合成用例
    CASE_E2E_REAL_MODEL=1 python -m pytest -m integration tests/test_case_workbench_e2e.py -q

FastAPI 两种响应、身份校验、案件事务、追问挂起和恢复均走真实实现。
默认替换模型，Neo4j 候选/详情用合成记录，长期记忆使用内存 store。
两种模式都不会把草稿提交给外部 ALM。报告样例可在工作台以 LOG-17 登记。
"""

import json
import os
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.redis import AsyncRedisSaver
from langgraph.store.memory import InMemoryStore
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert


REPORT = Path(__file__).parent / "fixtures" / "black_screen_LOG-17.txt"
FIRST_MESSAGE = "我的车机中控屏行驶中偶发黑屏，重启恢复。请帮我做故障分诊。"


class CaseTestModel(BaseChatModel):
    """模型测试替身只生成工具调用或结构化提案，工具本身由图运行。"""

    tool_names: tuple[str, ...] = ()

    @property
    def _llm_type(self):
        return "case-e2e-fixture"

    def bind_tools(self, tools, **kwargs):
        names = tuple(
            tool.name if hasattr(tool, "name") else tool.get("name", "") for tool in tools
        )
        return self.model_copy(update={"tool_names": names})

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        last = messages[-1]
        if isinstance(last, HumanMessage) and self.tool_names:
            if "call_triage_agent" in self.tool_names:
                name, args = "call_triage_agent", {"message": last.content}
            else:
                name, args = (
                    "call_report_agent",
                    {"message": "LOG-17", "report_type": "日志"},
                )
            message = AIMessage(
                content="", tool_calls=[{"name": name, "args": args, "id": uuid4().hex}]
            )
        elif self.tool_names:
            message = AIMessage(content="已处理本次请求。")
        else:
            # 确定性抽取规则仍处理用户原话；只替换模型给出的追加提案。
            message = AIMessage(content='{"proposals":[],"metrics":[]}')
        message.usage_metadata = {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}
        message.response_metadata["model_name"] = "case-e2e-fixture"
        return ChatResult(generations=[ChatGeneration(message=message)])


def require_disposable_services():
    if os.environ.get("CASE_E2E") != "1":
        pytest.skip(
            "Set CASE_E2E=1 and explicitly configure disposable PostgreSQL and Redis Stack."
        )
    from src.core.config import get_settings

    settings = get_settings()
    for key in (
        "APP_ENV",
        "DB_HOST",
        "DB_PORT",
        "DB_NAME",
        "DB_USER",
        "DB_PASSWORD",
        "REDIS_HOST",
        "REDIS_PORT",
        "REDIS_DB",
        "REDIS_PASSWORD",
    ):
        assert key in os.environ and str(getattr(settings, key)) == os.environ[key], (
            f"显式设置 {key}"
        )
    assert settings.is_dev and settings.DB_HOST in ("localhost", "127.0.0.1", "::1")
    assert settings.REDIS_HOST in ("localhost", "127.0.0.1", "::1")
    assert settings.DB_NAME.endswith(("_test", "_smoke")), "使用专用测试数据库"
    return settings


@pytest.mark.integration
@pytest.mark.asyncio(loop_scope="session")
async def test_black_screen_report_replay_and_drafts(monkeypatch):
    settings = require_disposable_services()
    from src.agents import orchestrator
    from src.agents.triage import graph
    from src.agents.triage.state import CandidateCause
    from src.agents.workers import side_assistant, triage_agent
    from src.api.routers import chat
    from src.infra.db import session_scope
    from src.infra.redis_cache import get_checkpointer_redis
    from src.main import app
    from src.modules.alm.model import AiIssueDraft, AiTrace, Phenomenon
    from src.modules.user.model import User

    session = "slot-v1-" + str(uuid4())
    async with session_scope() as db:
        users = [
            User(
                id=uuid4().int % 2**62,
                username="qa-" + uuid4().hex,
                role_type="engineer",
                business_line="ia",
            )
            for _ in range(2)
        ]
        db.add_all(users)
        await db.execute(
            insert(Phenomenon)
            .values(
                code="QA-CASE-DISPLAY",
                name="中控屏黑屏",
                business_line="ia",
                colloquial="黑屏",
            )
            .on_conflict_do_nothing()
        )

    def candidates(names, business_line):
        return [
            CandidateCause(
                code="RC-TEST-DISPLAY",
                name="显示链路待验证",
                domain="智能座舱",
                business_line=business_line,
                confidence=0.45,
                base_confidence=0.45,
                matched_phenomena=list(names),
                all_phenomena=["中控屏黑屏"],
            )
        ]

    async def enrichment(rows):
        return rows

    monkeypatch.setattr(graph, "query_causes_by_phenomena", candidates)
    monkeypatch.setattr(graph, "enrich_cause_details_async", enrichment)
    real_model = os.environ.get("CASE_E2E_REAL_MODEL") == "1"
    if real_model:
        assert settings.OPENCODE_API_KEY or settings.DASHSCOPE_API_KEY, "真实模型需要密钥"
        from src.agents.model_provider import ChatOpenAI, chat_options

        model = ChatOpenAI(
            model=settings.CHAT_MODEL,
            **chat_options(settings),
            temperature=0,
            timeout=45,
        )
    else:
        model = CaseTestModel()
        for attr in ("_get_llm_json", "_get_llm_chat", "_get_llm_conclude"):
            monkeypatch.setattr(triage_agent, attr, lambda: model)
        monkeypatch.setattr(side_assistant, "ChatOpenAI", lambda **kwargs: model)
    monkeypatch.setattr(side_assistant, "_side_assistants", {})
    saver = AsyncRedisSaver(redis_client=get_checkpointer_redis(), ttl={"default_ttl": 10})
    await saver.asetup()
    agent = await orchestrator.build_orchestrator_agent(
        llm=model,
        triage_deps=triage_agent.TriageAgent()._build_deps(),
        checkpointer=saver,
        store=InMemoryStore(),
    )

    async def use_test_agent(*args, **kwargs):
        return agent

    monkeypatch.setattr(chat, "_get_chat_agent", use_test_agent)
    headers = {"X-User-Id": str(users[0].id), "X-Session-Id": session}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://case.test",
        headers=headers,
    ) as client:

        def turn(text, view=None):
            payload = {
                "session_id": session,
                "turn_id": uuid4().hex,
                "slot_mode": True,
                "message": text,
            }
            if view:
                payload["case_id"] = view["case_id"]
                if view.get("pending"):
                    payload["question_id"] = view["pending"]["question_id"]
            return payload

        async def ask(payload, *, stream=False):
            path = "/api/v1/chat/stream" if stream else "/api/v1/chat"
            response = await client.post(path, json=payload)
            response.raise_for_status()
            if stream:
                frames = [
                    json.loads(line[6:])
                    for line in response.text.splitlines()
                    if line.startswith("data: ")
                ]
                assert not [f for f in frames if f["type"] == "error"]
                result = next(f for f in frames if f["type"] == "done")
            else:
                result = response.json()["data"]
            assert result["trace_id"] == response.headers["X-Trace-Id"]
            return result

        opened = await ask(turn(FIRST_MESSAGE), stream=True)
        if not real_model:
            meter = opened["metering"]
            assert meter["input_tokens"] == 7 * meter["model_calls"] > 0
            assert meter["output_tokens"] == 3 * meter["model_calls"]
        assert "call_triage_agent" in opened["tool_calls"]
        view = opened["case_view"]
        assert view["pending"]["slot_id"] == "audio_during_blackout"
        path = "/api/v1/triage/cases/" + view["case_id"]
        assert (await client.get(path)).json()["data"]["pending"] == view["pending"]
        assert (await client.get(path, headers={"X-User-Id": str(users[1].id)})).status_code in (
            403,
            404,
        )

        mixed = turn("声音正常，顺便解读 LOG-17。", view)
        unfinished = await ask(mixed, stream=True)
        assert unfinished["side_status"] == "failed"
        before = unfinished["case_view"]
        response = await client.post(
            path + "/reports",
            json={
                "source_ref": "LOG-17",
                "report_type": "日志",
                "report_text": REPORT.read_text(encoding="utf-8"),
            },
        )
        response.raise_for_status()
        rid = response.json()["data"]["report_id"]
        timing = {"incident": {"trial_id": "TRIAL-17", "start": "2026-12-04T09:41:10+08:00",
                               "end": "2026-12-04T09:41:15+08:00"},
                  "clock": {"trial_id": "TRIAL-17", "log_date": "2026-12-04",
                            "utc_offset_minutes": 480, "correction_seconds": 0}}
        (await client.put(f"{path}/reports/{rid}/timing", json=timing)).raise_for_status()
        replay = await ask(mixed)
        assert replay["side_status"] == "done"
        assert "call_report_agent" in replay["tool_calls"]
        assert "call_triage_agent" not in replay["tool_calls"]
        assert unfinished["metering"]["status"] == "partial"
        assert replay["metering"]["receipt_reused"] is True
        assert {op["phase"] for op in replay["metering"]["operations"]} == {"side"}
        cached = await ask(mixed)
        assert cached["metering"]["model_calls"] == cached["metering"]["input_tokens"] == 0
        assert cached["metering"]["tool_calls"] == 0
        view = replay["case_view"]
        assert (
            view["revision"] == before["revision"]
            and view["observations"] == before["observations"]
        )
        finding = next(f for f in view["findings"] if f["category"] == "display_reconnect")
        assert finding["quote"] == REPORT.read_text(encoding="utf-8").splitlines()[13]
        assert finding["line_start"] == 14 and not finding["adopted"]
        url = path + "/findings/" + finding["finding_id"] + "/adopt"
        adoption = {
            "report_id": finding["report_id"],
            "expected_revision": view["revision"],
            "timing_key": finding["timing_key"],
        }
        view = (await client.post(url, json=adoption)).raise_for_status().json()["data"]
        assert "优先检查显示链路" in view["suggestion"]
        assert "优先检查显示链路" in view["history_suggestion"]
        assert "LOG-17" not in view["history_suggestion"]
        assert (await client.post(url, json=adoption)).json()["data"]["revision"] == view[
            "revision"
        ]

        first_draft = turn("生成问题单草稿", view)
        draft_view = (await ask(first_draft, stream=True))["case_view"]
        assert len(draft_view["drafts"]) == 1
        assert (await ask(first_draft))["case_view"]["drafts"] == draft_view["drafts"]
        reviewed = await ask(turn("更正，查看回放后确认声音也中断了。", view))
        assert any(op["phase"] == "review" for op in reviewed["metering"]["operations"])
        view = reviewed["case_view"]
        assert "并查主机" in view["suggestion"]
        final = (await ask(turn("生成问题单草稿", view)))["case_view"]
        assert len(final["drafts"]) == 2
        assert (await client.get(path)).json()["data"]["drafts"] == final["drafts"]

        # A selects two different frozen versions. B sees only their shared
        # draft text and gives each version its own retest decision.
        mailbox = "/api/v1/triage/handoffs"
        b_headers = {"X-User-Id": str(users[1].id), "X-Session-Id": "own-inbox"}
        targets = (await client.get(mailbox + "/recipients")).raise_for_status().json()["data"]
        target = next(t for t in targets if t["recipient_id"] == str(users[1].id))
        for draft, observation, status, reason in zip(
            final["drafts"], ("声音连续", "声音同步中断"), ("returned", "accepted"),
            ("请核对回放中的声音是否同时中断", None), strict=True,
        ):
            shared = await client.post(f"{path}/drafts/{draft['draft_id']}/handoff", json={
                "source_revision": draft["source_revision"], "recipient_id": target["recipient_id"],
                "recipient_version": target["recipient_version"],
            })
            receipt = shared.raise_for_status().json()["data"]
            inbox = (await client.get(mailbox, params={"folder": "inbox"}, headers=b_headers)).json()["data"]
            assert receipt in inbox
            assert observation in receipt["draft"]["description"] and "LOG-17 L14" in receipt["draft"]["description"]
            decision = await client.post(f"{mailbox}/{receipt['handoff_id']}/decision", headers=b_headers, json={
                "source_revision": draft["source_revision"], "status": status, "reason": reason,
            })
            assert decision.raise_for_status().json()["data"]["status"] == status
        sent = (await client.get(mailbox, params={"folder": "outbox"})).json()["data"]
        assert [(r["status"], r["reason"]) for r in sent] == [
            ("accepted", None), ("returned", "请核对回放中的声音是否同时中断")]
        assert (await client.get(path, headers=b_headers)).status_code == 404
        assert (await client.get(path)).json()["data"]["drafts"] == final["drafts"]

        # A fresh diagnostic can begin in the same chat. Its own first utterance
        # already supplies the hearing slot, and must not inherit the earlier log.
        next_case = await ask(
            turn(
                "请启动一场新的独立故障分诊。另一台试验车中控黑屏时音乐一直在放，重启能恢复。",
                final,
            )
        )
        other = next_case["case_view"]
        assert next_case["new_case"] and other["case_id"] != final["case_id"]
        assert other["slots"]["audio_during_blackout"]["values"] == ["声音连续"]
        assert (other["pending"] or {}).get("slot_id") != "audio_during_blackout"
        assert other["drafts"] == other["findings"] == []
        assert (await client.get(path)).json()["data"]["revision"] == final["revision"]

    async with session_scope() as db:
        attempts = (await db.scalars(select(AiTrace).where(
            AiTrace.case_id == view["case_id"], AiTrace.turn_id == mixed["turn_id"]
        ).order_by(AiTrace.id))).all()
        assert [row.metrics for row in attempts] == [r["metering"] for r in (unfinished, replay, cached)]
        assert len({row.metrics["attempt_id"] for row in attempts}) == 3
        assert all(row.thread_prompt_tokens is None for row in attempts)
        snapshots = (
            await db.scalars(
                select(AiIssueDraft.evidence_snapshot)
                .where(AiIssueDraft.case_id == view["case_id"])
                .order_by(AiIssueDraft.id)
            )
        ).all()
    assert [s["slots"]["audio_during_blackout"]["values"] for s in snapshots] == [
        ["声音连续"],
        ["声音同步中断"],
    ]
    assert all(any(f["line_start"] == 14 for f in s["findings"]) for s in snapshots)


@pytest.mark.integration
@pytest.mark.asyncio(loop_scope="session")
async def test_employee_access_after_domain_transfer_and_disablement(monkeypatch):
    require_disposable_services()
    from dataclasses import replace
    from types import SimpleNamespace

    from fastapi import HTTPException
    from sqlalchemy import update

    from src.agents.dedup.matcher import DedupMatcher
    from src.agents.tools.platform_tools import call_confirm_issue
    from src.agents.triage.db_queries import load_issue_context
    from src.agents.triage.lock import CHAT_LOCK_PREFIX, lock_key
    from src.agents.triage.session_store import TriageSessionStore
    from src.agents.triage.state import TriageState
    from src.infra.redis_cache import get_redis_client
    from src.agents.workers import triage_agent
    from src.api.routers.chat import _slot_config
    from src.core.auth import sign_user_token
    from src.core.deps import UserContext
    from src.infra.db import session_scope
    from src.main import app
    from src.modules.alm import case_store
    from src.modules.alm.model import AlmIssue, OwnerDomain
    from src.modules.user.model import User

    # A and B work on the same product line in different responsibility domains.
    async with session_scope() as db:
        domains = [OwnerDomain(name=uuid4().hex, business_line="ia") for _ in range(2)]
        db.add_all(domains)
        await db.flush()
        employees = [User(id=uuid4().int % 2**62, username=uuid4().hex, role_type="engineer",
                          business_line="ia", owner_domain_id=domain.id) for domain in domains]
        issues = [AlmIssue(issue_no=uuid4().hex, title=f"域内诊断样例 {domain.id}",
                           owner_domain_id=domain.id, business_line="ia") for domain in domains]
        db.add_all([*employees, *issues])
        await db.flush()

    session, turn = "slot-v1-" + uuid4().hex, uuid4().hex
    a = UserContext(str(employees[0].id), session, "engineer", "ia", domains[0].id)
    b = replace(a, user_id=str(employees[1].id), owner_domain_id=domains[1].id)
    await case_store.load_or_create_turn(a, turn, "黑屏", {"kind": "new"})
    case_id = await case_store.ensure_case(a, turn)
    await case_store.save_projection(case_id, {"phase": "waiting", "revision": 1, "slots": {},
        "pending": {"question_id": "q1", "text": "声音是否连续？"}}, turn)
    await case_store.finish_step(a, turn, "reply", "仅甲可见的回执")
    draft = await case_store.create_case_draft(a, case_id, "create")
    report = await case_store.register_report(a, case_id, "LOG-17", "仅甲可见的报告原文")
    case_path = f"/api/v1/triage/cases/{case_id}"
    headers = {"X-Auth-Token": sign_user_token(a.user_id), "X-Session-Id": session}
    b_headers = {**headers, "X-Auth-Token": sign_user_token(b.user_id)}
    old_headers = {**headers, "X-Access-Version": "1"}
    redis = await get_redis_client()
    pending = TriageSessionStore(redis)
    old_key = a.thread_key(session)
    await pending.save(old_key, TriageState(session_id=old_key), "调岗前的挂起追问")
    await redis.set(lock_key(CHAT_LOCK_PREFIX, old_key), "old-turn", ex=60)
    # An unauthorized legacy diagnosis must stop before any model call.
    for name in ("_get_llm_json", "_get_llm_chat", "_get_llm_conclude"):
        monkeypatch.setattr(triage_agent, name, lambda: object())

    async def change_employee(**changes):
        async with session_scope() as db:
            await db.execute(update(User).where(User.id == employees[0].id).values(**changes))

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/api/v1/account/me", headers=headers)).json()["access_version"] == 1
        assert (await client.get(case_path, headers=headers)).json()["data"]["pending"]["question_id"] == "q1"
        assert (await client.get(case_path, headers=b_headers)).status_code == 404
        assert (await client.post(case_path + "/reports", headers=b_headers,
                                  json={"source_ref": "LOG-18", "report_text": "test"})).status_code == 404
        for identity, allowed, hidden in ((a, issues[0], issues[1]), (b, issues[1], issues[0])):
            matcher = DedupMatcher(identity=identity)
            for rows in (await matcher._load_candidates("ia", ids=[allowed.id, hidden.id]),
                         await matcher._load_candidates("ia")):
                ids = {row["id"] for row in rows}
                assert allowed.id in ids and hidden.id not in ids
            async with session_scope() as db:
                assert (await load_issue_context(db, allowed.id, identity))["issue_title"] == allowed.title
                assert await load_issue_context(db, hidden.id, identity) is None
        forbidden = await client.post("/api/v1/triage", headers=headers,
                                      json={"raw_input": "黑屏", "issue_id": issues[1].id})
        detail = await client.get(f"/api/v1/issues/{issues[1].id}", headers=headers)
        assert forbidden.json()["code"] == detail.json()["code"] == 40301
        assert issues[1].title not in forbidden.text

        await change_employee(real_name="更新昵称")
        assert (await client.get("/api/v1/account/me", headers=old_headers)).status_code == 200
        await change_employee(owner_domain_id=domains[1].id)
        assert (await client.get("/api/v1/account/me", headers=old_headers)).json()["code"] == 40204
        assert (await client.get("/api/v1/account/me", headers=headers)).json()["access_version"] == 2
        assert (await client.get(case_path, headers=headers)).status_code == 404
        current = replace(a, access_version=2, owner_domain_id=domains[1].id)
        assert _slot_config(current) != _slot_config(a) and current.thread_key(session) != a.thread_key(session)
        assert (await pending.load(old_key)).reply == "调岗前的挂起追问"
        assert await pending.load(current.thread_key(session)) is None
        cancel = await client.post("/api/v1/chat/cancel", headers=headers, json={"session_id": session})
        assert cancel.json()["data"]["status"] == "idle"
        assert await redis.get(lock_key(CHAT_LOCK_PREFIX, old_key)) == "old-turn"
        resume = await client.post("/api/v1/triage", headers=headers,
                                   json={"raw_input": "继续", "session_id": old_key})
        assert resume.status_code == 403 and "调岗前的挂起追问" not in resume.text
        assert await case_store.get_turn(current, turn) is None
        with pytest.raises(HTTPException, match="409"):
            await case_store.load_or_create_turn(current, turn, "黑屏", {"kind": "new"})
        reply = await call_confirm_issue.coroutine(draft["draft_id"], SimpleNamespace(context=current))
        assert "无权" in reply
        feedback = await client.post("/api/v1/report/feedback", headers=headers, json={
            "session_id": session, "record_id": report["report_id"], "adopted": True})
        assert feedback.json()["data"]["updated"] is False
        # New permission grants access to the employee's new responsibility domain.
        assert (await client.get(f"/api/v1/issues/{issues[1].id}", headers=headers)).json()["data"]["id"] == issues[1].id
        assert (await client.post("/api/v1/chat/cancel", headers=old_headers,
                                  json={"session_id": session})).status_code == 403
        await change_employee(business_line="ev")
        await change_employee(business_line="ia", owner_domain_id=domains[0].id)
        assert (await client.get("/api/v1/account/me", headers=headers)).json()["access_version"] == 4
        assert (await client.get(case_path, headers=headers)).status_code == 404
        await change_employee(is_active=False)
        for response in (await client.get(case_path, headers=headers),
                         await client.post("/api/v1/chat/cancel", headers=headers, json={"session_id": session}),
                         await client.post("/api/v1/chat", headers=headers, json={
                             "message": "黑屏", "case_id": case_id, "session_id": session, "turn_id": turn})):
            assert response.status_code == 401


async def test_supervisor_receives_authenticated_preference_store():
    """Exercise real LangGraph tool dispatch on a fresh thread for each employee."""
    from langchain_core.messages import ToolMessage
    from langgraph.checkpoint.memory import InMemorySaver
    from src.agents.orchestrator import build_orchestrator_agent
    from src.agents.triage.graph import TriageDeps
    from src.core.deps import UserContext
    from src.infra.db import session_scope

    class PreferenceModel(CaseTestModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            last = messages[-1]
            if isinstance(last, ToolMessage):
                message = AIMessage(content=last.content)
            else:
                name, args = (("save_memory", {"content": "先列日志行号"}) if "记住" in last.content
                              else ("search_memory", {"query": "偏好"}))
                message = AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": uuid4().hex}])
            return ChatResult(generations=[ChatGeneration(message=message)])

    model = PreferenceModel()
    agent = await build_orchestrator_agent(
        llm=model, triage_deps=TriageDeps(llm_json=model, llm_chat=model, db_session_factory=session_scope),
        checkpointer=InMemorySaver(), store=InMemoryStore(),
    )

    async def ask(uid, text):
        ctx = UserContext(uid, uuid4().hex, "engineer", "ia")
        result = await agent.ainvoke({"messages": [HumanMessage(content=text)]},
            config={"configurable": {"thread_id": "slot1:" + uuid4().hex}}, context=ctx)
        return result["messages"][-1].content

    assert "已记住" in await ask("7", "记住先列日志行号")
    assert "先列日志行号" in await ask("7", "我的偏好")
    assert "没有已保存" in await ask("70", "我的偏好")
