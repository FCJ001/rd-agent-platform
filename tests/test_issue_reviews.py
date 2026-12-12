"""Run database cases only on a migrated, disposable local PG with CASE_E2E=1."""
import asyncio
import os
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import select, update

from src.core.config import get_settings
from src.infra.db import session_scope
from src.main import app
from src.modules.alm.issue_knowledge import IssueKnowledge
from src.modules.alm.issue_review import IssueReview
from src.modules.alm.model import AlmIssue, OwnerDomain
from src.modules.user.model import User

BASE = "/api/v1/issue-reviews"
pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture
async def client():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        yield c


async def test_review_routes_require_identity(client):
    for path in (BASE, BASE + "/source?issue_no=UNKNOWN"):
        assert (await client.get(path)).status_code == 401
    for path in (BASE, BASE + "/1/decision"):
        assert (await client.post(path, json={})).status_code == 401


def headers(person, version=1):
    return {"X-User-Id": str(person.id), "X-Access-Version": str(version)}


def proposal(issue, reviewer, revision=2):
    return {"issue_id": str(issue.id), "entity_version": 3, "revision": revision,
            "reviewer_id": str(reviewer.id), "reviewer_version": 1, "request_id": uuid4().hex,
            "features": {"symptoms": "中控屏黑屏", "recovery": "重启恢复"},
            "root_cause": "显示驱动未正确初始化", "solution": "更新显示驱动",
            "verification": "复测单 QA123，连续冷启动 20 次未重现"}


def decision(revision=2):
    return {"entity_version": 3, "revision": revision, "status": "approved", "comment": "已核对 QA123 复测记录"}


def decision_path(receipt):
    return f"{BASE}/{receipt['review_id']}/decision"


@pytest.fixture
async def example(monkeypatch):
    if os.getenv("CASE_E2E") != "1":
        pytest.skip("需要 CASE_E2E=1 和隔离 PostgreSQL")
    settings = get_settings()
    for key in ("APP_ENV", "DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD"):
        assert key in os.environ and str(getattr(settings, key)) == os.environ[key], key
    assert settings.is_dev and settings.DB_HOST in ("localhost", "127.0.0.1", "::1")
    assert settings.DB_NAME.endswith(("_test", "_smoke", "_qa"))
    from src.api.routers import issue_reviews

    monkeypatch.setattr(settings, "ISSUE_VECTOR_ENABLED", False)
    indexed = []

    def fail_graph(issue_id):
        indexed.append(("graph", issue_id[0]))
        raise OSError("offline")

    monkeypatch.setattr(issue_reviews, "project_issues", fail_graph)
    monkeypatch.setattr(issue_reviews, "index_issues", lambda key: indexed.append(("vector", key[0])))
    async with session_scope() as db:
        domain = OwnerDomain(name=uuid4().hex, business_line="ia")
        db.add(domain)
        await db.flush()
        people = [
            User(id=uuid4().int % 2**62, username=uuid4().hex, role_type=role, owner_domain_id=owner,
                 business_line="ia" if role != "admin" else None, is_active=enabled)
            for role, owner, enabled in [
                ("engineer", domain.id, True), ("admin", None, True), ("admin", None, True),
                ("engineer", None, True), ("business", domain.id, True), ("admin", None, False),
            ]
        ]
        db.add_all(people)
        issue = AlmIssue(id=uuid4().int % 2**62, issue_no="QA-" + uuid4().hex, title="冷启动时黑屏",
                         owner_domain_id=domain.id, entity_version=3, business_line="ia", status="verified")
        db.add(issue)
        await db.flush()
        db.add(IssueKnowledge(issue_id=issue.id, issue_version=3, revision=2,
                              features={"symptoms": "中控屏黑屏"}, root_cause="历史根因", solution="原处置",
                              verification="原验证", synthetic=True))
    return issue, people, indexed


@pytest.mark.integration
async def test_only_named_admin_can_publish_once_after_verifying_evidence(client, example):
    issue, (author, admin, other, outsider, business, disabled), indexed = example
    source = BASE + "/source?issue_no=" + issue.issue_no
    lookup = (await client.get(source, headers=headers(author))).raise_for_status()
    assert lookup.headers["cache-control"] == "no-store"
    data = lookup.json()["data"]
    assert data["revision"] == 2 and data["root_cause"] == "历史根因"
    choices = {r["reviewer_id"] for r in data["reviewers"]}
    assert {str(admin.id), str(other.id)} <= choices and str(disabled.id) not in choices
    body = proposal(issue, admin)
    for actor, code in [(outsider, 404), (business, 403), (admin, 403)]:
        assert (await client.get(source, headers=headers(actor))).status_code == code
        assert (await client.post(BASE, headers=headers(actor), json=body)).status_code == code
    for bad in (business, disabled):
        res = await client.post(BASE, headers=headers(author), json=proposal(issue, bad))
        assert res.status_code == 404
    for patch in ({"revision": 1}, {"entity_version": 2}):
        assert (await client.post(BASE, headers=headers(author), json=body | patch)).status_code == 409
    results = await asyncio.gather(*(client.post(BASE, headers=headers(author), json=body) for _ in range(3)))
    receipt = results[0].raise_for_status().json()["data"]
    assert all(r.raise_for_status().json()["data"] == receipt for r in results)
    assert receipt["status"] == "pending" and receipt["previous"]["solution"] == "原处置"
    assert receipt["proposed"]["verification"] == body["verification"]
    assert (await client.post(BASE, headers=headers(author), json=body | {"solution": "修改"})).status_code == 409
    path = decision_path(receipt)
    assert (await client.post(path, headers=headers(author), json=decision())).status_code == 403
    assert (await client.post(path, headers=headers(other), json=decision())).status_code == 404
    assert (await client.get(BASE, headers=headers(other))).json()["data"] == []
    assert (await client.get(BASE, headers=headers(admin))).json()["data"] == [receipt]
    assert (await client.post(path, headers=headers(admin), json=decision(3))).status_code == 409
    assert (await client.get(source, headers=headers(author))).json()["data"]["solution"] == "原处置"
    assert not indexed
    responses = await asyncio.gather(*(client.post(path, headers=headers(admin), json=decision()) for _ in range(3)))
    final = responses[0].raise_for_status().json()["data"]
    assert all(r.raise_for_status().json()["data"] == final for r in responses)
    assert final["status"] == "approved" and final["reviewed_at"] and final["comment"] == decision()["comment"]
    assert sorted(indexed) == [("graph", issue.id), ("vector", issue.id)]
    assert (await client.post(path, headers=headers(admin), json=decision() | {"status": "rejected"})).status_code == 409
    assert (await client.get(BASE, headers=headers(author))).json()["data"] == [final]
    assert (await client.post(BASE, headers=headers(author), json=body)).json()["data"] == final
    async with session_scope() as db:
        published = await db.get(IssueKnowledge, issue.id)
        assert (published.revision, published.issue_version, published.synthetic) == (3, 3, True)
        assert published.root_cause == body["root_cause"] and published.features == body["features"]
        assert (await db.get(AlmIssue, issue.id)).entity_version == 3
        row = (await db.scalars(select(IssueReview).filter_by(issue_id=issue.id))).one()
        assert row.previous["root_cause"] == "历史根因" and row.reviewer_id == admin.id


@pytest.mark.integration
async def test_rejection_preserves_source_and_competing_first_publications_are_serialized(client, example):
    issue, (author, admin, *_), indexed = example
    async with session_scope() as db:
        await db.delete(await db.get(IssueKnowledge, issue.id))
        await db.execute(update(AlmIssue).filter_by(id=issue.id).values(status="closed"))
    async def submit():
        result = await client.post(BASE, headers=headers(author), json=proposal(issue, admin, 0))
        return decision_path(result.raise_for_status().json()["data"])

    path = await submit()
    rejection = decision(0) | {"status": "rejected", "comment": "请附日志时间窗"}
    result = (await client.post(path, headers=headers(admin), json=rejection)).raise_for_status()
    assert result.json()["data"]["status"] == "rejected" and not indexed
    async with session_scope() as db:
        assert await db.get(IssueKnowledge, issue.id) is None
    paths = [await submit(), await submit()]
    responses = await asyncio.gather(*(client.post(p, headers=headers(admin), json=decision(0)) for p in paths))
    assert sorted(r.status_code for r in responses) == [200, 409]
    async with session_scope() as db:
        published = await db.get(IssueKnowledge, issue.id)
        assert published.revision == 1 and not published.synthetic
    assert len(indexed) == 2


@pytest.mark.integration
@pytest.mark.parametrize("change", ["submitter", "reviewer", "reopened", "version", "knowledge"])
async def test_access_and_source_are_checked_again_at_approval(client, example, change):
    issue, (author, admin, *_), indexed = example
    submitted = await client.post(BASE, headers=headers(author), json=proposal(issue, admin))
    path = decision_path(submitted.raise_for_status().json()["data"])
    revoked = change in ("submitter", "reviewer")
    async with session_scope() as db:
        if revoked:
            actor = author if change == "submitter" else admin
            change_grant = update(User).where(User.id == actor.id)
            await db.execute(change_grant.values(**({"role_type": "business"} if actor == author else {"is_active": False})))
            await db.execute(change_grant.values(role_type=actor.role_type, is_active=True))
        elif change == "knowledge":
            await db.execute(update(IssueKnowledge).filter_by(issue_id=issue.id).values(revision=3))
        else:
            patch = {"status": "open"} if change == "reopened" else {"entity_version": 4}
            await db.execute(update(AlmIssue).filter_by(id=issue.id).values(**patch))
    auditor = headers(admin, 3 if change == "reviewer" else 1)
    if revoked:
        assert (await client.get(BASE, headers=auditor)).json()["data"] == []
        assert (await client.get(BASE, headers=headers(author, 3 if change == "submitter" else 1))).json()["data"] == []
    response = await client.post(path, headers=auditor, json=decision())
    assert response.status_code == (404 if revoked or change == "reopened" else 409)
    assert not indexed
    async with session_scope() as db:
        assert (await db.get(IssueKnowledge, issue.id)).root_cause == "历史根因"


@pytest.mark.integration
async def test_unassigned_and_cross_line_grants_are_not_eligible(client, example):
    issue, (author, admin, *_), _ = example
    source = BASE + "/source?issue_no=" + issue.issue_no
    async with session_scope() as db:
        await db.execute(update(User).where(User.id == admin.id).values(business_line="ev"))
    reviewers = (await client.get(source, headers=headers(author))).json()["data"]["reviewers"]
    assert str(admin.id) not in {u["reviewer_id"] for u in reviewers}
    body = proposal(issue, admin) | {"reviewer_version": 2}
    assert (await client.post(BASE, headers=headers(author), json=body)).status_code == 404
    async with session_scope() as db:
        await db.execute(update(User).where(User.id == author.id).values(business_line=None))
    assert (await client.get(source, headers=headers(author, 2))).status_code in (403, 404)


@pytest.mark.integration
async def test_reverify_updated_issue_requires_fresh_complete_evidence(client, example):
    issue, (author, admin, *_), _ = example
    source = BASE + "/source?issue_no=" + issue.issue_no
    async with session_scope() as db:
        await db.execute(update(AlmIssue).filter_by(id=issue.id).values(entity_version=4))
    read = await client.get(source, headers=headers(author))
    assert "原验证" not in read.text and read.json()["data"]["revision"] == 2
    body = proposal(issue, admin) | {"entity_version": 4}
    for patch in [{"verification": "  "}, {"features": {}}, {"features": {"symptoms": "异响", "hidden": "1"}},
                  {"features": {"symptoms": "黑屏", "recovery": "猜测恢复"}}, {"entity_version": True},
                  {"features": {"symptoms": "异响", "dtc_codes": "未扫描"}}, {"synthetic": False}]:
        assert (await client.post(BASE, headers=headers(author), json=body | patch)).status_code == 422
    result = await client.post(BASE, headers=headers(author), json=body)
    assert "原验证" not in result.text
    path = decision_path(result.raise_for_status().json()["data"])
    for status in ("approved", "rejected"):
        invalid = decision() | {"entity_version": 4, "status": status, "comment": " "}
        assert (await client.post(path, headers=headers(admin), json=invalid)).status_code == 422
    assert (await client.post(path, headers=headers(admin), json=decision())).status_code == 409
    approved = await client.post(path, headers=headers(admin), json=decision() | {"entity_version": 4})
    assert approved.raise_for_status().json()["data"]["published_revision"] == 3
    search = await client.post("/api/v1/issues/history/search", headers=headers(author), json={"query": "中控屏黑屏"})
    hit = search.raise_for_status().json()["data"]["items"][0]
    assert (hit["issue_no"], hit["revision"], hit["entity_version"]) == (issue.issue_no, 3, 4)
    assert hit["root_cause"] == body["root_cause"] and hit["verification"] == body["verification"]


async def test_review_text_is_masked_before_publication_and_slots_are_normalized():
    from src.api.routers.issue_reviews import Proposal, Decision

    proposed = Proposal.model_validate({
        "issue_id": "33", "reviewer_id": "44", "request_id": "abc", "reviewer_version": 1,
        "revision": 1, "entity_version": 0, "root_cause": "电源故障", "solution": "重新接线",
        "verification": "  QA001, 联系 13812345678  ", "features": {"symptoms": " 黑屏 ", "dtc_codes": "b1101，U0155,b1101"},
    })
    assert proposed.features == {"symptoms": "黑屏", "dtc_codes": "B1101,U0155"}
    assert proposed.verification == "QA001, 联系 138****5678"
    assert "13812345678" not in Decision.model_validate(decision() | {"comment": "报告已确认 13812345678"}).comment


@pytest.mark.integration
async def test_imported_contact_information_is_not_disclosed_to_editor_or_reviewer(client, example):
    issue, (author, admin, *_), _ = example
    async with session_scope() as db:
        await db.execute(update(IssueKnowledge).filter_by(issue_id=issue.id).values(
            solution="联系 13812345678", features={"symptoms": "屏幕黑屏", "onset_context": "联系 13812345678"}))
    responses = [
        await client.get(BASE + "/source?issue_no=" + issue.issue_no, headers=headers(author)),
        await client.post(BASE, headers=headers(author), json=proposal(issue, admin)),
        await client.get(BASE, headers=headers(admin)),
    ]
    for result in responses:
        assert "138****5678" in result.raise_for_status().text and "13812345678" not in result.text
