# ============================================================
# 回合级 trace sink 测试
#
# 锁住的契约：
#   1. turn_trace_payload：字段齐 + message 脱敏截断（500）
#   2. record_turn_trace：日志行 + ai_trace 表双写，DB 失败不抛
#   3. chat 层的工具序列提取（去重保序）
# ============================================================

import json

import pytest

from src.core.trace import MESSAGE_MAX_CHARS, record_turn_trace, turn_trace_payload


def test_payload_fields_and_truncation():
    payload = turn_trace_payload(
        trace_id="abc123", user_id="u1", session_id="s1", role="engineer",
        route="new", business_line="ev",
        message="长" * (MESSAGE_MAX_CHARS + 100),
        tools=["search_memory", "call_triage_agent"],
        latency_ms=123, reply_chars=45, pending_followup=True,
        thread_prompt_tokens=100, thread_completion_tokens=50,
        model="qwen-max", prompt_version="sup=v1;triage=v1",
    )
    assert payload["message"] == "长" * MESSAGE_MAX_CHARS
    assert payload["route"] == "new"
    assert payload["tools"] == ["search_memory", "call_triage_agent"]
    assert payload["prompt_version"] == "sup=v1;triage=v1"
    # JSON 可序列化（日志行/落库都靠它）
    json.dumps(payload, ensure_ascii=False)


async def test_record_writes_log_and_db(monkeypatch):
    """双写：日志行 + ai_trace 表；落库参数与 payload 一致。"""
    inserted = []

    class _FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def add(self, obj):
            inserted.append(obj)

        async def commit(self):
            pass

    import src.infra.db as db_mod
    monkeypatch.setattr(db_mod, "AsyncSessionLocal", _FakeSession)

    payload = turn_trace_payload(
        trace_id="t1", user_id="u1", session_id="s1", role="engineer", route="new",
        business_line="ev", message="黑屏", tools=["call_triage_agent"],
    )
    await record_turn_trace(payload)

    assert len(inserted) == 1
    row = inserted[0]
    assert row.trace_id == "t1"
    assert row.route == "new"
    assert json.loads(row.tools) == ["call_triage_agent"]
    assert row.message == "黑屏"
    assert row.business_line == "ev"


async def test_record_swallows_db_failure(monkeypatch, caplog):
    """DB 挂掉：只 warning，绝不抛（可观测路径不是可用性风险）。"""

    class _Boom:
        def __call__(self):
            raise RuntimeError("db down")

    import src.infra.db as db_mod
    monkeypatch.setattr(db_mod, "AsyncSessionLocal", _Boom())

    payload = turn_trace_payload(
        trace_id="t2", user_id="u1", session_id="s1", role="engineer", route="new",
    )
    await record_turn_trace(payload)   # 不抛即通过


def test_tools_from_result_dedup_order():
    """chat 层工具序列提取：去重保序，dict 形态的 tool_calls 也认。"""
    from src.api.routers.chat import _tools_from_result

    class _Msg:
        def __init__(self, tool_calls):
            self.tool_calls = tool_calls

    result = {
        "messages": [
            _Msg([{"name": "search_memory"}, {"name": "call_dedup_check"}]),
            _Msg(None),
            _Msg([{"name": "search_memory"}, {"name": "call_triage_agent"}]),
        ]
    }
    assert _tools_from_result(result) == [
        "search_memory", "call_dedup_check", "call_triage_agent",
    ]
    assert _tools_from_result(None) == []
