# ============================================================
# 工具返回值干预层 —— 静态门禁 + 出口语义单测
#
# 锁住的契约（injection_guard 收口后的结构性保证）：
#   1. supervisor 工具集里每个工具必须二选一声明信任策略：
#      挂 @untrusted_results（可返回外部内容）或登记在 LOCAL_RESULT_TOOLS
#      —— 新工具「既没挂装饰器也没登记」在这里红，信任决策不能靠默认
#   2. 出口语义：Untrusted → <untrusted src=...> 定界 str；
#      普通 str（本服务文案）原样放行
#   3. 收口后新增覆盖面：判重明细 / 历史结论 / 长期记忆的不可信路径已定界
# ============================================================

import pytest

from src.agents.tools.injection_guard import (
    LOCAL_RESULT_TOOLS, Untrusted, untrusted_results,
)
from src.agents.supervisor_agent import get_supervisor_toolset


def _underlying(tool):
    """取 @tool 之前包住的函数（guard 标记挂在它身上）。"""
    return getattr(tool, "coroutine", None) or getattr(tool, "func", None)


# ── 1. 静态门禁：每个工具必须声明信任策略 ────────────────────────────────

def test_every_tool_declares_trust_policy():
    """新工具接入 supervisor 必须二选一：挂 @untrusted_results 或登记 LOCAL_RESULT_TOOLS。"""
    undeclared = []
    for tool in get_supervisor_toolset():
        guarded = getattr(_underlying(tool), "__tool_result_guard__", False)
        if not guarded and tool.name not in LOCAL_RESULT_TOOLS:
            undeclared.append(tool.name)
    assert not undeclared, (
        f"未声明返回值信任策略的工具: {undeclared} —— "
        "挂 @untrusted_results（见 injection_guard）或登记进 LOCAL_RESULT_TOOLS"
    )


def test_local_registry_names_all_exist():
    """LOCAL_RESULT_TOOLS 里不能留失效名字（工具改名后忘了同步）。"""
    names = {t.name for t in get_supervisor_toolset()}
    stale = LOCAL_RESULT_TOOLS - names
    assert not stale, f"LOCAL_RESULT_TOOLS 引用了不存在的工具: {stale}"


def test_local_tools_not_double_declared():
    """LOCAL_RESULT_TOOLS 里的工具不应再挂装饰器（声明重复 = 意图不清）。"""
    for tool in get_supervisor_toolset():
        if tool.name in LOCAL_RESULT_TOOLS:
            assert not getattr(_underlying(tool), "__tool_result_guard__", False), \
                f"{tool.name} 已登记 LOCAL_RESULT_TOOLS 却又挂了 @untrusted_results"


# ── 2. 出口语义 ────────────────────────────────────────────────────────

async def test_guard_wraps_untrusted_marker():
    @untrusted_results
    async def fake_tool(x: str) -> str:
        if x == "bad":
            return Untrusted("remote", f"payload {x}")
        return "本服务文案"

    assert await fake_tool("bad") == (
        '<untrusted src="remote">\npayload bad\n</untrusted>'
    )
    assert await fake_tool("ok") == "本服务文案"


async def test_guard_passes_through_non_str():
    """非 str 返回值（理论不该出现）原样放行，不炸。"""

    @untrusted_results
    async def fake_tool() -> dict:
        return {"k": 1}

    assert await fake_tool() == {"k": 1}


def test_untrusted_is_str_subclass():
    """Untrusted 是 str 子类：即便出口被绕过，内容也不丢。"""
    u = Untrusted("src", "内容")
    assert isinstance(u, str)
    assert u == "内容"
    assert u.src == "src"


# ── 3. 收口后新增的定界覆盖面（此前裸奔的外部内容路径）─────────────────

class _FakeRuntime:
    def __init__(self, ctx):
        self.context = ctx


def _ctx():
    from src.core.deps import UserContext
    return UserContext(user_id="u1", session_id="s1", role="engineer", business_line="ev")


async def test_dedup_matches_wrapped(monkeypatch):
    """判重命中的明细（ALM 镜像标题/状态）已定界；未命中文案是本地的，不定界。"""
    import src.agents.tools.worker_tools as wt

    class _Matcher:
        def __init__(self, *, identity):
            assert identity.user_id == "u1"
        class _R:
            is_duplicate = True
            matches = [type("M", (), {
                "issue_no": "ISS-1", "title": "标题", "similarity": 0.9,
                "evidence": "dtc",
            })()]
        async def detect_by_text(self, *a, **kw):
            return self._R()

    monkeypatch.setattr("src.agents.dedup.matcher.DedupMatcher", _Matcher)
    reply = await wt.call_dedup_check.coroutine(
        message="黑屏", runtime=_FakeRuntime(_ctx()),
    )
    assert reply.startswith('<untrusted src="alm_mirror">')


async def test_past_diagnoses_wrapped(monkeypatch):
    """历史结论命中记录已定界；「未找到」文案不定界。"""
    import src.agents.tools.history_tools as ht

    async def fake_query(**kw):
        return {"items": [{"cause_code": "C1", "confidence": 0.8}], "scope": "mine",
                "level": "adopted", "note": ""}

    async def fake_none(**kw):
        return {"items": [], "note": ""}

    monkeypatch.setattr(ht, "query_past_diagnoses", fake_query)
    reply = await ht.search_past_diagnoses.coroutine(
        phenomena="黑屏", runtime=_FakeRuntime(_ctx()),
    )
    assert reply.startswith('<untrusted src="history_db">')

    monkeypatch.setattr(ht, "query_past_diagnoses", fake_none)
    reply = await ht.search_past_diagnoses.coroutine(
        phenomena="黑屏", runtime=_FakeRuntime(_ctx()),
    )
    assert "<untrusted" not in reply


async def test_search_memory_wrapped():
    """从长期记忆读出的员工展示偏好也经过工具输出定界。"""
    from src.agents.tools.store_tools import search_memory

    class _Item:
        value = {"content": "先列日志行号"}

    class _Store:
        async def aget(self, ns, key):
            return _Item() if key == "order" else None

    class _RT:
        context = _ctx()
        store = _Store()
        config = {"configurable": {"thread_id": "u1:s1"}}

    reply = await search_memory.coroutine(query="偏好", runtime=_RT())
    assert reply.startswith('<untrusted src="long_term_memory">')
