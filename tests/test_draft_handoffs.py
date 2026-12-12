"""Authenticated handoffs on disposable PG. Run with CASE_E2E=1 and -m integration."""
import asyncio
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import select, update

from src.core.deps import UserContext
from src.infra.db import session_scope
from src.main import app
from src.modules.alm import case_store
from src.modules.alm.handoff_model import AiDraftHandoff
from src.modules.alm.model import AiIssueDraft
from src.modules.user.model import User
from tests.test_case_workbench_e2e import require_disposable_services

pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="session")]
BASE = "/api/v1/triage"
MAILBOX = BASE + "/handoffs"


async def prepare():
    require_disposable_services()
    async with session_scope() as db:
        people = []
        for line, role, enabled in [("ia", "engineer", True)] * 3 + [
            ("ev", "engineer", True), ("ia", "business", True), ("ia", "engineer", False),
        ]:
            person = User(id=uuid4().int % 2**62, username="qa-" + uuid4().hex,
                          business_line=line, role_type=role, is_active=enabled)
            db.add(person)
            people.append(person)
    a = people[0]
    ctx = UserContext(user_id=str(a.id), session_id=uuid4().hex, role="engineer", business_line="ia")
    await case_store.load_or_create_turn(ctx, "first", "黑屏", {"kind": "new"})
    case_id = await case_store.ensure_case(ctx, "first")
    await case_store.save_projection(case_id, {
        "revision": 1, "phase": "waiting", "pending": None,
        "slots": {"audio_during_blackout": {"status": "known", "values": ["声音连续"]}},
        "observations": [{"private_note": "未共享的个人观察"}],
    }, "first")
    draft = await case_store.create_case_draft(ctx, case_id, "draft", title="黑屏复测")
    return people, ctx.session_id, case_id, draft["draft_id"]


def headers(user, session="", version=1):
    return {"X-User-Id": str(user.id), "X-Session-Id": session, "X-Access-Version": str(version)}


async def test_frozen_copy_named_recipient_only_and_concurrent_replay():
    (a, b, outsider, ev, business, inactive), session, case, draft = await prepare()
    path = f"{BASE}/cases/{case}"
    share = f"{path}/drafts/{draft}/handoff"
    request = {"recipient_id": str(b.id), "recipient_version": 1, "source_revision": 1}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        choices = (await client.get(MAILBOX + "/recipients", headers=headers(a))).json()["data"]
        eligible = {u["recipient_id"] for u in choices}
        assert {str(b.id), str(outsider.id)} <= eligible
        assert eligible.isdisjoint({str(x.id) for x in (a, inactive, business, ev)})
        for bad in [ev, business, inactive]:
            r = await client.post(share, headers=headers(a, session), json={**request, "recipient_id": bad.id})
            assert r.status_code == 404
        for actor, sid, code in [(a, "different", 404), (outsider, session, 404), (business, session, 403)]:
            assert (await client.post(share, headers=headers(actor, sid), json=request)).status_code == code
        stale = await client.post(share, headers=headers(a, session), json={**request, "source_revision": 2})
        assert stale.status_code == 409

        copies = await asyncio.gather(*[
            client.post(share, headers=headers(a, session), json=request) for _ in range(3)
        ])
        receipt = copies[0].raise_for_status().json()["data"]
        assert all(r.raise_for_status().json()["data"] == receipt for r in copies)
        assert "声音连续" in receipt["draft"]["description"]
        assert case not in copies[0].text and "未共享的个人观察" not in copies[0].text
        assert set(receipt["draft"]) == {"title", "description", "severity"}
        assert "case_id" not in receipt and "evidence_snapshot" not in receipt
        assert (await client.post(share, headers=headers(a, session),
                                  json={**request, "recipient_id": outsider.id})).status_code == 409
        assert (await client.get(path, headers=headers(b, session))).status_code == 404
        assert (await client.get(MAILBOX, headers=headers(outsider), params={"folder": "inbox"})).json()["data"] == []
        own_case = (await client.get(path, headers=headers(a, session))).json()["data"]
        assert own_case["revision"] == 1 and own_case["drafts"][0]["status"] == "pending"

        decision = f"{MAILBOX}/{receipt['handoff_id']}/decision"
        returned = {"source_revision": 1, "status": "returned", "reason": "请补充显示链路复测时间窗"}
        for actor in (outsider, a):
            assert (await client.post(decision, headers=headers(actor), json=returned)).status_code == 404
        assert (await client.post(decision, headers=headers(b), json={**returned, "reason": "  "})).status_code == 422
        assert (await client.post(decision, headers=headers(b),
                                  json={**returned, "source_revision": 2})).status_code == 409
        decisions = await asyncio.gather(*[
            client.post(decision, headers=headers(b), json=returned) for _ in range(2)
        ])
        accepted_response = await client.post(decision, headers=headers(b),
                                              json={"source_revision": 1, "status": "accepted"})
        assert accepted_response.status_code == 409
        delivered = decisions[0].raise_for_status().json()["data"]
        assert decisions[1].raise_for_status().json()["data"] == delivered
        assert delivered["status"] == "returned" and delivered["reason"] == returned["reason"]
        for actor, folder in [(a, "outbox"), (b, "inbox")]:
            assert (await client.get(MAILBOX, headers=headers(actor), params={"folder": folder})).json()["data"] == [delivered]
    async with session_scope() as db:
        handoffs = (await db.scalars(select(AiDraftHandoff).filter_by(draft_id=draft))).all()
        assert len(handoffs) == 1
        assert (await db.get(AiIssueDraft, draft)).user_id == a.id


@pytest.mark.parametrize(("side", "change"), [
    ("sender", {"role_type": "business"}), ("sender", {"business_line": "ev"}),
    ("recipient", {"business_line": "ev"}), ("recipient", {"is_active": False}),
])
async def test_access_changes_revoke_both_ends_even_after_return_to_original_grant(side, change):
    people, session, case, draft = await prepare()
    a, b = people[:2]
    moved = a if side == "sender" else b
    share = f"{BASE}/cases/{case}/drafts/{draft}/handoff"
    request = {"recipient_id": str(b.id), "recipient_version": 1, "source_revision": 1}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        receipt = (await client.post(share, headers=headers(a, session), json=request)).raise_for_status().json()["data"]
        decision = f"{MAILBOX}/{receipt['handoff_id']}/decision"
        accept = {"status": "accepted", "source_revision": 1}
        async with session_scope() as db:
            await db.execute(update(User).where(User.id == moved.id).values(**change))
        # The participant whose grant did not change loses access to this copy as well.
        still_authorized, folder = (b, "inbox") if side == "sender" else (a, "outbox")
        assert (await client.get(MAILBOX, headers=headers(still_authorized),
                                 params={"folder": folder})).json()["data"] == []
        assert (await client.post(decision, headers=headers(b), json=accept)).status_code in (401, 403, 404)
        async with session_scope() as db:
            await db.execute(update(User).where(User.id == moved.id).values(
                is_active=True, role_type="engineer", business_line="ia"))
        a_version, b_version = (3, 1) if side == "sender" else (1, 3)
        for actor, folder, ver in [(a, "outbox", a_version), (b, "inbox", b_version)]:
            result = await client.get(MAILBOX, headers=headers(actor, version=ver), params={"folder": folder})
            assert result.raise_for_status().json()["data"] == []
        assert (await client.post(decision, headers=headers(b, version=b_version), json=accept)).status_code == 404
        assert (await client.post(share, headers=headers(a, session, a_version), json=request)).status_code == 404
        assert (await client.post(share, headers=headers(a, session, a_version),
                                  json={**request, "recipient_version": b_version})).status_code in (404, 409)
