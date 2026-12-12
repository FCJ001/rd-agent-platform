# ============================================================
# LLM 输出护栏测试（校验失败 → 带反馈重试一次 → 耗尽降级）
#
# 锁住的契约：
#   1. parse_llm_json_content：markdown 块剥离 + 非 dict 拒绝
#   2. invoke_llm_json：首答不合规 → 反馈进 prompt 重试 → 次答合规即过
#   3. 重试耗尽抛 GuardrailExhausted（调用方走原降级分支）
#   4. 报告解析/分诊节点接入后：坏输出可被一次重试挽回，降级文案不变
# ============================================================

import pytest

from src.agents.guardrail import (
    GuardrailExhausted, invoke_llm_json, parse_llm_json_content,
    with_retry_feedback,
)


class _Resp:
    def __init__(self, content):
        self.content = content


# ── 1. JSON 块解析 ──────────────────────────────────────────────────────

def test_parse_plain_and_fenced_json():
    assert parse_llm_json_content('{"a": 1}') == {"a": 1}
    assert parse_llm_json_content('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_llm_json_content('前缀```{"a": 1}```后缀') == {"a": 1}


def test_parse_rejects_non_object():
    with pytest.raises(ValueError):
        parse_llm_json_content("[1, 2]")
    with pytest.raises(Exception):
        parse_llm_json_content("不是 JSON")


# ── 2. 带反馈重试 ───────────────────────────────────────────────────────

class _FakeLLM:
    """第 1 次返回坏输出，之后返回好输出；记录收到的 prompt。"""

    def __init__(self, bad, good):
        self.bad, self.good = bad, good
        self.calls: list[str] = []

    async def ainvoke(self, messages):
        self.calls.append(messages[-1].content)
        return _Resp(self.bad if len(self.calls) == 1 else self.good)


async def test_retry_recovers_with_feedback_in_prompt():
    llm = _FakeLLM(bad="```json\n[1,2]\n```", good='{"metrics": []}')
    parsed = await invoke_llm_json(llm, "原始 prompt", label="test")
    assert parsed == {"metrics": []}
    # 第一次：原始 prompt；第二次：带反馈的修正指令
    assert llm.calls[0] == "原始 prompt"
    assert "上一次输出不合规" in llm.calls[1]
    assert "JSON 数组" in llm.calls[1] or "不是 JSON 对象" in llm.calls[1]


async def test_exhausted_raises_after_retries():
    llm = _FakeLLM(bad="还是坏的", good="也轮不到")
    llm.ainvoke = lambda m: _Resp("坏")  # 恒坏
    import asyncio

    async def _always_bad(messages):
        return _Resp("坏")

    llm.ainvoke = _always_bad
    with pytest.raises(GuardrailExhausted):
        await invoke_llm_json(llm, "p", label="test", retries=1)


async def test_with_retry_feedback_passes_first_time():
    async def make_call(feedback):
        assert feedback is None
        return "raw"

    result = await with_retry_feedback(make_call, lambda r: {"ok": True}, label="x")
    assert result == {"ok": True}


# ── 4. 接入点行为 ───────────────────────────────────────────────────────

async def test_report_parse_degrades_after_exhaustion(monkeypatch):
    """报告解析：重试耗尽 → 原降级文案（不抛给用户 500）。"""
    import src.agents.report.parser as parser_mod

    class _AlwaysBad:
        async def ainvoke(self, messages):
            return _Resp("不是 JSON")

    monkeypatch.setattr(parser_mod, "_get_llm_json", lambda: _AlwaysBad())
    reply = await parser_mod.analyze_report("SOH 72%", "DTC扫描")
    assert reply == "无法解析报告内容，请确认报告格式。"


async def test_report_parse_recovers_on_retry(monkeypatch):
    """报告解析：首答坏、次答好 → 正常出解读（不再一坏即弃）。"""
    import src.agents.report.parser as parser_mod

    class _Flaky:
        def __init__(self):
            self.n = 0

        async def ainvoke(self, messages):
            self.n += 1
            if self.n == 1:
                return _Resp("抱歉，我无法把这份报告整理成要求的格式。")
            return _Resp('{"metrics": [], "summary": "全部正常"}')

    class _Chat:
        async def ainvoke(self, prompt):
            return _Resp("解读：一切正常")

    flaky = _Flaky()
    monkeypatch.setattr(parser_mod, "_get_llm_json", lambda: flaky)
    monkeypatch.setattr(parser_mod, "_get_llm_chat", lambda: _Chat())
    reply = await parser_mod.analyze_report("SOH 72%", "DTC扫描")
    assert "异常指标：0/0" in reply
    assert "一切正常" in reply
    assert flaky.n == 2   # 确实发生了带反馈的重试
