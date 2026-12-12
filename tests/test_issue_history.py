"""Regression checks for case grounding, publication and the live retrieval boundary."""
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import update

from eval.issue_history_eval import NEGATIVES, cases
from src.agents import issue_history as history, issue_vectors
from src.agents.issue_corpus import generate_history
from src.agents.issue_retrieval import rank_issues
from src.agents.triage.slots import effective_slots
from src.core.deps import UserContext


def _slots(**kwargs):
    slots = effective_slots([])
    for field, value in kwargs.items():
        slots[field].update(status="known", values=[value])
    return slots


def test_questions_use_compatible_cases_and_do_not_repeat():
    docs = [d for d in generate_history() if d["domain_name"] == "智能座舱域"]
    s = _slots(symptoms="中控屏黑屏")
    first = history.choose_question(docs, history.known_features(s), s, [])
    assert (first["slot_id"], first["support"], first["gain_bits"]) == ("recovery", 576, 1.585)
    s = _slots(symptoms="中控屏黑屏", recovery="重启恢复", onset_context="行驶中")
    features = history.known_features(s)
    assert history.choose_question(docs, features, s, []) == {
        "slot_id": "audio_during_blackout", "gain_bits": 1.0, "support": 48, "synthetic_count": 48}
    assert history.choose_question(docs[:3], features, s, []) is None
    assert history.choose_question(docs, features, s, ["audio_during_blackout"])["slot_id"] != "audio_during_blackout"
    s["audio_during_blackout"].update(status="known", values=["声音连续"])
    assert history.choose_question(docs, history.known_features(s), s, []) is None


def test_query_uses_only_current_positive_facts_and_adopted_scans():
    s = _slots(symptoms="中控屏黑屏", recovery="重启恢复", audio_during_blackout="声音连续")
    s["recovery"]["status"] = "conflict"
    s["audio_during_blackout"]["status"] = "uncertain"
    s["onset_context"].update(status="known", denied_values=["行驶中"])
    scan = {"category": "dtc_code", "adopted": True, "alignment": "in_window", "quote": "读取 B1103"}
    result = history.known_features(s, [scan, dict(scan, quote="U0184", adopted=False),
                                        dict(scan, quote="P0A80", alignment="outside_window")])
    assert result == {"symptoms": "中控屏黑屏", "dtc_codes": "B1103"}


@pytest.mark.asyncio
async def test_history_failures_and_out_of_scope_cannot_break_or_rewrite_case(monkeypatch):
    view = {"slots": _slots(symptoms="中控屏黑屏")}
    calls = []

    async def fail(ctx, **kwargs):
        calls.append(ctx.user_id)
        raise RuntimeError()

    monkeypatch.setattr(history, "search_history", fail)
    for role in ("unknown", "customer", "business", "aftersales", "engineer"):
        assert await history.enrich_case(UserContext("9", role=role), view) is view
    engineer = UserContext("7", role="engineer", business_line="ia", owner_domain_id=7)
    for blocked in (dict(view, safety_stop=True), dict(view, phase="exited")):
        assert await history.enrich_case(engineer, blocked) is blocked
    response = await history.enrich_case(engineer, view)
    assert calls == ["7"] and response["issue_history"]["unavailable"] is True
    assert "issue_history" not in view


def test_stale_and_partial_index_fall_back_to_current_revision(monkeypatch):
    docs = [dict(d, issue_id=i, revision=2, entity_version=1)
            for i, d in enumerate(generate_history()[:2], 91)]
    hits = []

    def search(**kw):
        assert kw["expr"] == "issue_id in [91, 92]"
        return [hits]

    monkeypatch.setattr(issue_vectors, "_collection", lambda: SimpleNamespace(search=search))
    monkeypatch.setattr(history, "get_settings", lambda: SimpleNamespace(ISSUE_VECTOR_ENABLED=True))
    assert history._rank(docs, "黑屏", {})["vector_source"] == "local"
    hits.extend(SimpleNamespace(id=i, entity={"revision": 1, "entity_version": 1}, distance=0.8) for i in (91, 92))
    assert history._rank(docs, "黑屏", {})["vector_source"] == "local"
    for hit in hits:
        hit.entity["revision"] = 2
    result = history._rank(docs, "黑屏", {})
    assert result["vector_source"] == "milvus"
    assert all("description" not in hit and isinstance(hit["issue_id"], str) for hit in result["items"])


def test_eval_queries_are_disjoint_and_negative_controls_have_no_hits():
    docs = generate_history()
    inputs = {q for _, q, _ in cases()}
    assert len(inputs) == 208 and inputs.isdisjoint({d[k] for d in docs for k in ("title", "description")})
    for query in NEGATIVES:
        assert not rank_issues(docs, query, {}), query


@pytest.mark.integration
@pytest.mark.asyncio(loop_scope="session")
async def test_role_and_source_version_are_checked_before_ranking():
    from src.infra.db import session_scope
    from src.main import app
    from src.modules.alm.issue_knowledge import IssueKnowledge
    from src.modules.alm.model import AlmIssue, OwnerDomain
    from src.modules.user.model import User
    from tests.test_case_workbench_e2e import require_disposable_services

    require_disposable_services()
    async with session_scope() as db:
        domains = [OwnerDomain(name=uuid4().hex, business_line="ia") for _ in range(2)]
        db.add_all(domains)
        await db.flush()
        users = [User(username=uuid4().hex, business_line="ia", owner_domain_id=owner, role_type=role)
                 for role, owner in (("engineer", domains[0].id), ("engineer", domains[1].id),
                                     ("business", None), ("customer", None))]
        db.add_all(users)
        await db.flush()
        for line, status, version in (("ia", "verified", 1), ("ev", "closed", 1),
                                      ("ia", "open", 1), ("ia", "closed", 2)):
            issue = AlmIssue(issue_no=uuid4().hex, title="中控屏黑屏", description="不得返回客户投诉原文",
                             status=status, entity_version=version, owner_domain_id=domains[0].id, business_line=line)
            db.add(issue)
            await db.flush()
            if status == "verified":
                allowed = issue.id
            db.add(IssueKnowledge(issue_id=issue.id, issue_version=1, features={"symptoms": "中控屏黑屏"},
                                  root_cause="座舱服务", solution="修复", verification="复测通过"))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        async def ask(user, **extra):
            return await client.post("/api/v1/issues/history/search", headers={"X-User-Id": str(user.id)},
                                     json={"query": "黑屏", **extra})

        result = (await ask(users[0])).raise_for_status().json()["data"]
        assert result["available"] == 1 and result["items"][0]["issue_id"] == str(allowed)
        assert "不得返回" not in str(result)
        assert not (await ask(users[1])).json()["data"]["items"]
        assert (await ask(users[0], role="admin")).status_code == 422
        for user in users[2:]:
            assert (await ask(user)).status_code == 403
        async with session_scope() as db:
            await db.execute(update(AlmIssue).where(AlmIssue.id == allowed).values(entity_version=2))
        assert not (await ask(users[0])).json()["data"]["items"]
