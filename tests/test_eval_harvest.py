# ============================================================
# 评测回填 + N 次重跑均值 —— 纯函数单测
#
# 锁住的契约：
#   1. harvest：trace 行 → 候选用例（回归快照标注 + needs_review）
#      及不采规则（无消息/零业务工具）
#   2. dedupe：消息归一去重 + id 重排
#   3. run_eval.run_single_case 的错误判定在多轮循环外仍然成立
#      （改 run_live_cases 不破坏案例断言语义 —— 用打桩 run_triage 验证）
# ============================================================

import json

from eval.harvest_routing_cases import build_case_from_row, dedupe_cases


def _row(message="车机黑屏了", tools=None, trace_id="t1"):
    return {
        "trace_id": trace_id,
        "message": message,
        "tools": json.dumps(tools if tools is not None else
                            ["search_memory", "call_triage_agent"]),
        "role": "engineer",
        "business_line": "ev",
    }


# ── 1. build_case_from_row ──────────────────────────────────────────────

def test_build_case_marks_snapshot_label():
    case = build_case_from_row(_row(), 3)
    assert case["id"] == "hv-003"
    # 记忆前奏不算业务工具；标注 = 当轮实际业务调用（回归快照）
    assert case["expect_tools"] == ["call_triage_agent"]
    assert case["needs_review"] is True
    assert case["source"] == "harvested"
    assert case["trace_id"] == "t1"


def test_build_case_skips_empty_message():
    assert build_case_from_row(_row(message="   "), 1) is None


def test_build_case_skips_preamble_only():
    """只有记忆前奏、零业务工具的回合不采（当轮可能是路由失败，宁缺毋滥）。"""
    assert build_case_from_row(_row(tools=["search_memory"]), 1) is None


def test_build_case_skips_broken_tools_json():
    assert build_case_from_row(_row(tools=None) | {"tools": "{bad"}, 1) is None


# ── 2. dedupe_cases ─────────────────────────────────────────────────────

def test_dedupe_by_normalized_message_and_renumber():
    a = build_case_from_row(_row(message="黑屏 怎么回事"), 1)
    b = build_case_from_row(_row(message="黑屏  怎么回事", trace_id="t2"), 2)  # 空格数不同
    c = build_case_from_row(_row(message="充电异常"), 3)
    out = dedupe_cases([a, b, c])
    assert len(out) == 2
    assert [x["id"] for x in out] == ["hv-001", "hv-002"]
    assert out[0]["message"] == "黑屏 怎么回事"


# ── 3. run_single_case 断言语义不回归 ───────────────────────────────────

async def test_run_single_case_assertions(monkeypatch):
    """多轮循环拆分后，单案例断言（现象命中/根因/收敛）语义原样保留。"""
    import eval.run_eval as re_eval

    class _State:
        class phase:
            value = "conclude"

        def __init__(self):
            from src.agents.triage.state import TriagePhase
            self.phase = TriagePhase.CONCLUDE
            self.confirmed_phenomena = ["中控屏显示异常"]
            self.denied_phenomena = []
            self.candidate_causes = [
                type("C", (), {"code": "BATTERY_FAIL"})(),
                type("C", (), {"code": "OTHER"})(),
            ]

    async def fake_run_triage(**kwargs):
        return "结论", _State()

    monkeypatch.setattr("src.agents.triage.graph.run_triage", fake_run_triage)

    case = {
        "id": "c1", "layer": "L2", "title": "t", "turns": ["黑屏"],
        "expect": {"expect_converged": True,
                   "expect_phenomena": ["中控屏"],
                   "expect_cause": ["BATTERY_FAIL"]},
    }
    r = await re_eval.run_single_case(case, deps=None, alias_map={})
    assert r["ok"] is True
    assert r["top1_hit"] is True
    assert r["top3_hit"] is True
    assert r["rounds_used"] == 1
