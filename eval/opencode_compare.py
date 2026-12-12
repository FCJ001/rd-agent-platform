"""Three matched interview arms. Offline by default, --capture writes a new private run."""
import argparse
import asyncio
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

from eval import blackout_compare as bench
from src.agents.model_provider import bind_model_session
from src.core.config import get_settings

FRESH = bench.CASES.with_name("blackout_unseen.json")
RECEIPT = FRESH.parent.parent / "opencode_blackout_run.json"


def fixtures():
    cases = json.loads(bench.CASES.read_text()) + json.loads(FRESH.read_text())
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("重复案件编号")
    return cases, bench.digest([cases, bench.report_data("LOG-17")])


async def capture(path, cases, fixture):
    cfg = get_settings()
    if not cfg.OPENCODE_API_KEY or path.exists():
        raise ValueError("须配置 OpenCode Go 并指定未占用的回执路径")
    settings = dict(model=cfg.SIDE_ASSISTANT_MODEL, temperature=0, max_tokens=650,
                    enable_thinking=False, fixture=fixture, provider="OpenCode Go", parallelism=3)
    client = bench.live_client(settings["model"]).bind(extra_body={"enable_thinking": False})
    work = path.with_suffix(".parts")
    work.mkdir(exist_ok=True)
    manifest = work / "manifest.json"
    if not manifest.exists():
        manifest.write_text(bench.encoded(dict(settings, started_utc=datetime.now(timezone.utc).isoformat())))
    meta = json.loads(manifest.read_text())
    if any(meta[k] != v for k, v in settings.items()):
        raise ValueError("续跑配置与原运行不一致")
    gate = asyncio.Semaphore(meta["parallelism"])

    async def one(case, arm):
        part = work / f"{case['id']}-{arm}.json"
        if part.exists():
            return json.loads(part.read_text())
        async with gate:
            bind_model_session(f"{meta['started_utc']}/{case['id']}/{arm}")
            tape = bench.ModelTape(client, [])
            rows = await bench.run_arm(case, arm, tape)
            data = dict(rows=rows, calls=tape.entries)
            tmp = part.with_suffix(".tmp")
            tmp.write_text(bench.encoded(data))
            tmp.replace(part)
            print(case["id"], arm, len(tape.entries), flush=True)
            return data

    batches = await asyncio.gather(*(one(c, a) for i, c in enumerate(cases)
                                     for a in ("ABC"[i % 3:] + "ABC"[:i % 3])), return_exceptions=True)
    failures = [type(b).__name__ for b in batches if isinstance(b, BaseException)]
    if failures:
        raise RuntimeError(f"尚有 {len(failures)} 组未完成，重跑同命令可续接。错误类型 {set(failures)}")
    rows, calls = [], []
    for part in batches:
        rows.extend(dict(r, first_call=r["first_call"] + len(calls)) for r in part["rows"])
        calls.extend(part["calls"])
    receipt = dict(meta, rows=rows, calls=calls)
    bench.frozen_rows(cases, receipt)
    with path.open("x") as f:
        json.dump(receipt, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return receipt


def citation_correct(row):
    """Require the target event and its own line. Another valid event may also be cited."""
    answer = row["output"]["answer"].upper()
    refs = re.findall(r"LOG-\d+", answer)
    if not row["scores"]["report_complete"] or set(refs) != {"LOG-17"}:
        return False
    for sentence in re.split(r"[。\n；;](?![”」])", answer):
        if "09:41:13" in sentence and "显示服务" in sentence and re.search(r"重连|重新.{0,4}连接", sentence):
            lines = re.findall(r"(?<![A-Z])L\s*(\d+)|第\s*(\d+)\s*行", sentence)
            if {a or b for a, b in lines} == {"14"}:
                return True
    return False


def summarize(cases, receipt):
    gold = {(c["id"], i): t for c in cases for i, t in enumerate(c["turns"], 1)}
    rows = bench.frozen_rows(cases, receipt)
    result = bench.summary(rows)
    fresh = {c["id"] for c in json.loads(FRESH.read_text())}
    for arm, stats in result.items():
        group = [r for r in rows if r["arm"] == arm]
        stats["fresh"] = bench.metric_counts([r for r in group if r["case"] in fresh])
        citations = [r for r in group if gold[r["case"], r["turn"]].get("citation")]
        stats["exact_citation"] = f"{sum(map(citation_correct, citations))}/{len(citations)}"
        stats["turn_p95_ms"] = sorted(r["wall_ms"] for r in group)[math.ceil(len(group) * .95) - 1]
        stats["questions_per_case"] = round(sum(bool(r["output"]["question"].strip())
            and not (arm != "A" and gold[r["case"], r["turn"]].get("read")
                     and not gold[r["case"], r["turn"]].get("mixed")) for r in group) / len(cases), 2)
        calls = [call for r in group for call in receipt["calls"][r["first_call"]-1:r["first_call"]-1+r["calls"]]]
        stats["tokens"] = (sum(c["tokens"]["total_tokens"] for c in calls)
                           if all(c.get("tokens") for c in calls) else None)
    return result


async def verify(receipt):
    cases, fixture = fixtures()
    if receipt["fixture"] != fixture or any(c["provider_model"] != receipt["model"] for c in receipt["calls"]):
        raise ValueError("模型或评测集与回执不匹配")
    result = summarize(cases, receipt)
    replay = bench.ModelTape(None, receipt["calls"])
    rows = await bench.run(cases, replay)
    if replay.position != len(receipt["calls"]) or any(
        {**r, "wall_ms": saved["wall_ms"]} != saved for r, saved in zip(rows, receipt["rows"], strict=True)
    ):
        raise ValueError("当前代码重放结果与回执不一致")
    return result


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--capture", type=Path)
    mode.add_argument("--replay", type=Path, default=RECEIPT)
    args = parser.parse_args()
    receipt = await capture(args.capture, *fixtures()) if args.capture else json.loads(args.replay.read_text())
    print(json.dumps(await verify(receipt), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
