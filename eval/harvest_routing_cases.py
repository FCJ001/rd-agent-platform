# ============================================================
# L0 路由评测集回填：从线上 ai_trace 采样真实消息
#
# 为什么需要：手写 L0 用例会过拟合于「作者想到的问法」，真实流量分布
# 随时间漂移（架构文档 §4.3 承认「L0 集要定期从线上采样回填」）。
# ai_trace 表（v2 起带脱敏 message + 工具序列）让回填从手工抄日志变成
# 一条命令 —— CrewAI `replay` 思路：线上轨迹直接变成评测样本。
#
# 标注口径（★ 必须人审，不是直接生效）：
#   采样的 expect_tools = 当轮线上实际调用的业务工具 —— 这是「回归快照」
#   标注：今天的路由行为被固化为期望。若当轮路由本来就是错的，采进来
#   就把错误也固化了。所以产物写 needs_review=true，落在独立的
#   routing_cases_harvested.json，人工确认后按 id 合入 routing_cases.json。
#
# 用法（需要 DB，离线跑）：
#   python eval/harvest_routing_cases.py [--days 7] [--limit 200]
# ============================================================

import argparse
import asyncio
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

CASES_DIR = Path(__file__).resolve().parent / "cases"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 与 eval/run_routing_eval.py 同源的记忆前奏：不参与路由判定
PREAMBLE_TOOLS = {"search_memory", "save_memory"}


def build_case_from_row(row: dict, seq: int) -> dict | None:
    """一条 ai_trace 行 → L0 候选用例（纯函数，单测锚定）。

    row: {trace_id, message, tools(JSON str), role, business_line, created_at}
    返回 None = 该行不适合做用例（无消息 / 无工具调用记录）。
    """
    message = (row.get("message") or "").strip()
    if not message:
        return None
    try:
        tools = json.loads(row.get("tools") or "[]")
    except (TypeError, ValueError):
        tools = []
    business = [t for t in tools if t not in PREAMBLE_TOOLS]
    if not business:
        # 零业务工具调用的回合也可能是好样本（闲聊/纯问答），
        # 但自动标 expect_none_business 风险高（当轮可能是路由失败），
        # 不采 —— 宁缺毋滥
        return None

    return {
        "id": f"hv-{seq:03d}",
        "message": message,
        # 回归快照标注：当轮实际调用的业务工具（人审时校正）
        "expect_tools": sorted(set(business)),
        "source": "harvested",
        "needs_review": True,
        "trace_id": row.get("trace_id"),
        "role": row.get("role") or "engineer",
        "business_line": row.get("business_line") or "",
        "harvested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def dedupe_cases(cases: list[dict]) -> list[dict]:
    """按消息内容归一去重（同一条消息刷出 N 条 trace 只留一条）。"""
    seen: set[str] = set()
    out = []
    for c in cases:
        norm = hashlib.md5(" ".join(c["message"].split()).encode("utf-8")).hexdigest()
        if norm in seen:
            continue
        seen.add(norm)
        out.append(c)
    # 去重后重排 id，保证文件内 id 稳定紧凑
    for i, c in enumerate(out, 1):
        c["id"] = f"hv-{i:03d}"
    return out


async def harvest(days: int, limit: int, out_path: Path) -> int:
    """从 ai_trace 采样并写出入围文件，返回用例数。"""
    from sqlalchemy import text

    from src.infra.db import AsyncSessionLocal

    sql = text(
        """
        SELECT trace_id, message, tools, role, business_line
        FROM ai_trace
        WHERE route = 'new'
          AND message IS NOT NULL AND message <> ''
          AND tools IS NOT NULL AND tools <> '[]'
          AND created_at >= now() - make_interval(days => :days)
        ORDER BY created_at DESC
        LIMIT :limit
        """
    )
    async with AsyncSessionLocal() as db:
        rows = (await db.execute(sql, {"days": days, "limit": limit})).mappings().all()

    cases = []
    for i, row in enumerate(rows, 1):
        case = build_case_from_row(dict(row), i)
        if case:
            cases.append(case)
    cases = dedupe_cases(cases)

    out_path.write_text(
        json.dumps({"cases": cases}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"采样 {len(rows)} 行 → 去重后 {len(cases)} 条候选用例 → {out_path}")
    print("★ needs_review=true：当轮实际调用被固化为期望标注，人审后按 id 合入 routing_cases.json")
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description="L0 路由评测集线上回填")
    parser.add_argument("--days", type=int, default=7, help="采样窗口（天）")
    parser.add_argument("--limit", type=int, default=200, help="最多采样行数")
    parser.add_argument("--out", type=str, default=str(CASES_DIR / "routing_cases_harvested.json"))
    args = parser.parse_args()

    n = asyncio.run(harvest(args.days, args.limit, Path(args.out)))
    sys.exit(0 if n >= 0 else 1)


if __name__ == "__main__":
    main()
