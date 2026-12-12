# ============================================================
# 回合取消 + 自动分诊 outbox 测试
#
# 取消锁住的契约：
#   1. _tracked_turn 登记/清理本回合任务
#   2. /chat/cancel：锁存在 → publish 取消信号；无锁 → idle；
#      只能取消自己认证身份下的会话
#   3. 订阅器：消息里的 thread_id 命中本进程登记任务 → cancel
#
# outbox 锁住的契约：
#   4. enqueue：XADD 失败降级 create_task
#   5. 消费处理：done SET 幂等（重复投递只诊断一次）
# ============================================================

import asyncio
import json
import types

import pytest
from httpx import ASGITransport, AsyncClient

import src.api.routers.chat as chat_mod
import src.api.routers.webhook as wh_mod
from src.core.deps import UserContext, get_current_user


def _ctx(uid="u1") -> UserContext:
    return UserContext(user_id=uid, session_id="s1", role="engineer", business_line="ev")


# ── 1. 回合任务登记 ─────────────────────────────────────────────────────

async def test_tracked_turn_registers_and_clears():
    async with chat_mod._tracked_turn("u1:s1"):
        task = asyncio.current_task()
        assert chat_mod._running_turns["u1:s1"] is task
    assert "u1:s1" not in chat_mod._running_turns


async def test_tracked_turn_clears_on_exception():
    with pytest.raises(RuntimeError):
        async with chat_mod._tracked_turn("u1:s2"):
            raise RuntimeError("boom")
    assert "u1:s2" not in chat_mod._running_turns


# ── 2. /chat/cancel 端点 ────────────────────────────────────────────────

class _FakeRedisCancel:
    def __init__(self, lock_exists):
        self.kv = {f"chat_lock:{_ctx().thread_key('s1')}": "tok"} if lock_exists else {}
        self.published = []

    async def get(self, k):
        return self.kv.get(k)

    async def publish(self, channel, msg):
        self.published.append((channel, msg))


@pytest.fixture()
def _app(monkeypatch):
    from src.main import app

    fake = _FakeRedisCancel(lock_exists=True)

    class _ClientMod:
        @staticmethod
        async def get_redis_client():
            return fake

    import src.infra.redis_cache as rc_mod
    monkeypatch.setattr(rc_mod, "get_redis_client", _ClientMod.get_redis_client)

    app.dependency_overrides[get_current_user] = lambda: _ctx()
    yield app, fake
    app.dependency_overrides.clear()


async def test_cancel_publishes_when_running(_app):
    app, fake = _app
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as ac:
        r = await ac.post("/api/v1/chat/cancel", json={"session_id": "s1"})
    assert r.status_code == 200
    assert r.json()["data"]["status"] == "cancel_requested"
    # 广播的是认证身份拼出的 thread_id（只能取消自己的回合）
    assert fake.published == [(chat_mod.CANCEL_CHANNEL, _ctx().thread_key("s1"))]


async def test_cancel_idle_when_no_lock(monkeypatch):
    from src.main import app

    fake = _FakeRedisCancel(lock_exists=False)
    import src.infra.redis_cache as rc_mod

    async def _client():
        return fake

    monkeypatch.setattr(rc_mod, "get_redis_client", _client)
    app.dependency_overrides[get_current_user] = lambda: _ctx()
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://t") as ac:
            r = await ac.post("/api/v1/chat/cancel", json={"session_id": "s1"})
        assert r.json()["data"]["status"] == "idle"
        assert fake.published == []
    finally:
        app.dependency_overrides.clear()


# ── 3. 订阅器取消本进程任务 ─────────────────────────────────────────────

async def test_subscriber_cancels_registered_task():
    """登记的回合任务收到取消消息后 被 cancel（fencing 同款路径）。"""
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def _turn():
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    task = asyncio.create_task(_turn())
    await started.wait()
    chat_mod._running_turns["u9:s1"] = task
    try:
        # 直接调用订阅器的处理语义：命中本进程登记 → cancel
        await _dispatch_cancel("u9:s1")
        await asyncio.wait_for(cancelled.wait(), timeout=2)
    finally:
        chat_mod._running_turns.pop("u9:s1", None)
        task.cancel()  # 清理（已取消时是 no-op）


async def _dispatch_cancel(thread_id: str) -> None:
    """订阅器消息处理的最小内核（与 cancel_subscriber_loop 内联逻辑同款）。"""
    async with chat_mod._get_running_guard():
        task = chat_mod._running_turns.get(thread_id)
    if task is not None and not task.done():
        task.cancel()


# ── 4/5. 自动分诊 outbox ────────────────────────────────────────────────

async def test_enqueue_falls_back_to_create_task(monkeypatch):
    """Redis 不可用：降级进程内执行（不比 outbox 前的旧行为差）。"""
    called = []

    async def fake_triage(issue_no, data):
        called.append(issue_no)

    monkeypatch.setattr(wh_mod, "_auto_triage_new_issue", fake_triage)

    import src.infra.redis_cache as rc_mod

    async def boom():
        raise RuntimeError("redis down")

    monkeypatch.setattr(rc_mod, "get_redis_client", boom)

    await wh_mod.enqueue_auto_triage("ISS-1", {"description": "x"})
    await asyncio.sleep(0.05)   # create_task 让出调度
    assert called == ["ISS-1"]


async def test_process_outbox_entry_idempotent(monkeypatch):
    """done SET 去重：同一条 issue 的重复投递只诊断一次。"""
    called = []

    async def fake_triage(issue_no, data):
        called.append(issue_no)

    monkeypatch.setattr(wh_mod, "_auto_triage_new_issue", fake_triage)

    class _FakeSet:
        def __init__(self):
            self.seen = set()

        async def sadd(self, key, val):
            if val in self.seen:
                return 0
            self.seen.add(val)
            return 1

        async def expire(self, key, ttl):
            pass

    s = _FakeSet()
    payload = json.dumps({"description": "黑屏"})
    await wh_mod._process_outbox_entry(s, "ISS-1", payload)
    await wh_mod._process_outbox_entry(s, "ISS-1", payload)   # 重复投递
    assert called == ["ISS-1"]


async def test_process_outbox_entry_survives_bad_payload():
    """脏消息不炸消费循环（处理函数自兜底）。"""
    class _Set:
        async def sadd(self, k, v):
            return 1

        async def expire(self, k, t):
            pass

    # data 非法 JSON：_process_outbox_entry 应 warning 吞掉而非抛出
    await wh_mod._process_outbox_entry(_Set(), "ISS-2", "{bad json")
