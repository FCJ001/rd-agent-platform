# ============================================================
# 单图化百分比灰度测试（按用户稳定分桶放量）
#
# 锁住的契约：
#   1. 总闸关 = 全量旧路径（百分比无意义）
#   2. 总闸开 + 100% = 全量编排图（与旧「翻开关」等价）
#   3. 1-99% = 同一用户恒定落同一路径（sha256 稳定分桶，跨进程可复现）
#   4. 分桶有区分度（不是全员进或全员出）
# ============================================================

import src.api.routers.chat as chat_mod


def _set(monkeypatch, enabled, pct):
    monkeypatch.setattr(chat_mod.settings, "SUBGRAPH_TRIAGE_ENABLED", enabled)
    monkeypatch.setattr(chat_mod.settings, "SUBGRAPH_TRIAGE_ROLLOUT_PERCENT", pct)


def test_master_switch_off_always_legacy(monkeypatch):
    _set(monkeypatch, False, 100)
    assert chat_mod._use_subgraph("u1") is False
    assert chat_mod._use_subgraph("u2") is False


def test_full_rollout_when_100(monkeypatch):
    _set(monkeypatch, True, 100)
    assert chat_mod._use_subgraph("u1") is True
    assert chat_mod._use_subgraph("u2") is True


def test_zero_percent_nobody(monkeypatch):
    _set(monkeypatch, True, 0)
    assert chat_mod._use_subgraph("u1") is False


def test_user_bucket_is_stable(monkeypatch):
    """同一用户多次判定结果一致（分桶确定性），且与调用顺序无关。"""
    _set(monkeypatch, True, 50)
    results = {u: chat_mod._use_subgraph(u) for u in (f"user-{i}" for i in range(200))}
    again = {u: chat_mod._use_subgraph(u) for u in (f"user-{i}" for i in range(200))}
    assert results == again


def test_partial_rollout_splits_users(monkeypatch):
    """50% 放量必须真的把用户分成两半附近 —— 全员同侧 = 分桶失效。"""
    _set(monkeypatch, True, 50)
    users = [f"user-{i}" for i in range(200)]
    on = sum(1 for u in users if chat_mod._use_subgraph(u))
    assert 60 <= on <= 140, f"50% 分桶失衡: {on}/200"


def test_monotonic_rollout(monkeypatch):
    """放量只会单调放入：25% 命中的用户在 75% 必然仍命中（不踢已放量用户）。"""
    _set(monkeypatch, True, 25)
    users = [f"user-{i}" for i in range(100)]
    on_25 = {u for u in users if chat_mod._use_subgraph(u)}
    monkeypatch.setattr(chat_mod.settings, "SUBGRAPH_TRIAGE_ROLLOUT_PERCENT", 75)
    on_75 = {u for u in users if chat_mod._use_subgraph(u)}
    assert on_25 <= on_75


# ── 租户级限流（business_line 桶叠加）───────────────────────────────────

async def test_tenant_bucket_rejects_over_limit():
    from src.core.rate_limit import enforce_rate_limit

    class _FakeRedis:
        def __init__(self):
            self.kv = {}

        async def incr(self, k):
            self.kv[k] = self.kv.get(k, 0) + 1
            return self.kv[k]

        async def expire(self, k, s):
            pass

    from src.core.exceptions import BizException
    import pytest

    r = _FakeRedis()
    # 用户桶 limit=10，租户桶 limit=3：三个不同用户各一次后，租户桶爆
    for i in range(3):
        await enforce_rate_limit(
            r, "chat", f"u{i}", 10, 60, business_line="ev", tenant_limit=3,
        )
    with pytest.raises(BizException):
        await enforce_rate_limit(
            r, "chat", "u_new", 10, 60, business_line="ev", tenant_limit=3,
        )


async def test_tenant_bucket_disabled_without_line():
    """business_line 为空（客户/未挂线）只按用户桶限，不加租户桶。"""
    from src.core.rate_limit import enforce_rate_limit

    class _FakeRedis:
        def __init__(self):
            self.kv = {}

        async def incr(self, k):
            self.kv[k] = self.kv.get(k, 0) + 1
            return self.kv[k]

        async def expire(self, k, s):
            pass

    r = _FakeRedis()
    for i in range(5):
        await enforce_rate_limit(
            r, "chat", f"u{i}", 10, 60, business_line=None, tenant_limit=1,
        )
    # 没有租户键被创建
    assert not any(":line:" in k for k in r.kv)
