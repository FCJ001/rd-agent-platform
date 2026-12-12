from types import SimpleNamespace

import pytest
from langgraph.store.memory import InMemoryStore

from src.agents.tools.store_tools import save_memory, search_memory
from src.core.deps import UserContext


async def test_preferences_follow_employee_across_threads_and_never_adopt_case_facts():
    store = InMemoryStore()

    def runtime(uid, thread):
        return SimpleNamespace(context=UserContext(uid) if uid else None, store=store,
                               config={"configurable": {"thread_id": thread}})

    alice = runtime("7", "slot1:shared")
    bob = runtime("70", "slot1:shared")
    unknown = runtime("", "7:spoofed")
    await store.aput(("users", "slot1", "memories"), "old", {"content": "旧共用空间的车架号"})
    assert "无法确认" in await save_memory.coroutine("先列日志行号", unknown)
    assert "无法确认" in await search_memory.coroutine("偏好", unknown)
    assert "仅支持" in await save_memory.coroutine("本车黑屏，报告 L14", alice)
    assert "已记住" in await save_memory.coroutine("先列日志行号", alice)
    assert "没有已保存" in await search_memory.coroutine("偏好", bob)
    await save_memory.coroutine("先列排查建议", bob)
    await save_memory.coroutine("使用详细说明", alice)
    await save_memory.coroutine("使用简洁说明", alice)
    reply = await search_memory.coroutine("偏好", runtime("7", "slot1:new"))
    assert all(value in reply for value in ["先列日志行号", "使用简洁说明"])
    assert all(value not in reply for value in ["先列排查建议", "使用详细说明", "L14", "车架号"])
    assert "先列排查建议" in await search_memory.coroutine("偏好", bob)


@pytest.mark.integration
async def test_employee_preferences_with_milvus_lite(tmp_path):
    """Optional integration against the real Milvus store with deterministic vectors."""
    from uuid import uuid4

    from pymilvus import connections
    from src.infra.milvus_store import MilvusStore

    pytest.importorskip("milvus_lite.server_manager")

    class Embeddings:
        async def aembed_query(self, text):
            return [0.5] * 8

    alias = "preferences_" + uuid4().hex
    connections.connect(alias=alias, uri=str(tmp_path / "preferences.db"))
    try:
        store = MilvusStore(alias, Embeddings(), dims=8)
        a, b = [SimpleNamespace(context=UserContext(uid), store=store) for uid in ("7", "70")]
        await save_memory.coroutine("先列排查建议", a)
        assert "先列排查建议" in await search_memory.coroutine("偏好", a)
        assert "没有已保存" in await search_memory.coroutine("偏好", b)
        await save_memory.coroutine("先列日志行号", a)
        reply = await search_memory.coroutine("偏好", a)
        assert "先列日志行号" in reply and "先列排查建议" not in reply
    finally:
        connections.disconnect(alias)
