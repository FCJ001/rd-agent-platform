"""Same-script component ablation. Run from the repository with python -m eval.blackout_compare."""

import argparse
import asyncio
import hashlib
import json
import re
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from src.agents.model_provider import ChatOpenAI, chat_options
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal

from src.agents import turn_execution
from src.agents.guardrail import GuardrailExhausted, parse_llm_json_content
from src.agents.triage import slots
from src.agents.triage.state import CandidateCause
from src.agents.workers.side_assistant import SIDE_ASSISTANT_PROMPT
from src.core.config import get_settings


ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "eval/cases/blackout_comparison.json"
REFERENCE = ROOT / "eval/blackout_comparison_run.json"
LOG = ROOT / "tests/fixtures/black_screen_LOG-17.txt"
UNKNOWN = "待补证"
VOCAB = "中控屏黑屏\n音频中断"
CANDIDATES = [
    CandidateCause(code=code, name=name, confidence=0.45, all_phenomena=["中控屏黑屏"])
    for code, name in (("DISP", "显示链路待验证"), ("HOST", "主机整体异常待验证"))
]
CONTEXT = (
    "本案在排查中控黑屏，备选方向为显示链路或主机整体异常。"
    "工程师可能同时报告现场观察、查报告或更正。区分现场听感与间接证据，"
    "记住已知事实，用最新明确更正，避免重复询问。诊断建议是待验证方向。"
)
READ_TOOL = (
    '请用 JSON 选择动作。用户要求列出案件报告时可返回 {"action":"list_reports"}。'
    '可直接完成普通问诊。仅在需要查阅已指明编号的报告时返回 {"action":"read_report","source_ref":"原始报告编号"} 查询本案报告，'
    "编号取自用户原话，不能编造。无报告也可以继续分诊。查询成功后直接给出结果。用户查事件时简述其时间和内容。"
)
FREE = (
    '完成时返回 JSON {"action":"finish","note":"供下轮使用的自由笔记",'
    '"question":"给工程师的下一个具体问题，可留空","answer":"给工程师的答复",'
    '"hearing":"声音连续|声音同步中断|待补证","asked_about":["所问主题"]}。'
    "hearing 和 asked_about 是仅供本次评测读取的输出标签。自行决定问什么，按真实问题标记。"
    "主题：symptoms(主要故障是什么)、recovery(恢复方式)、onset_context(发生工况)、"
    "dtc_codes(诊断码)、audio_during_blackout(是否有声音)、other(其他)。"
    "问时长、频率、软件版本等细节标 other。只在 question 中提问。"
)
SIDE = (
    SIDE_ASSISTANT_PROMPT
    + READ_TOOL
    + ' 完成时返回 {"action":"finish","answer":"答复"}。'
)
Topic = Literal[
    "symptoms",
    "recovery",
    "onset_context",
    "dtc_codes",
    "audio_during_blackout",
    "other",
]


class FreeResponse(BaseModel):
    action: Literal["finish"]
    note: str
    question: str
    answer: str
    hearing: Literal["声音连续", "声音同步中断", "待补证"]
    asked_about: list[Topic]


class SideResponse(BaseModel):
    action: Literal["finish"]
    answer: str


class AgentOutputError(ValueError):
    pass


class Read(BaseModel):
    model_config = ConfigDict(extra="ignore")
    action: Literal["read_report"]
    source_ref: str = Field(min_length=1)


def encoded(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(data):
    return hashlib.sha256(encoded(data).encode()).hexdigest()


def report_data(source_ref):
    if source_ref.upper() != "LOG-17":
        return {"error": "本案未登记该编号"}
    lines = LOG.read_text().splitlines()
    return {
        "source_ref": "LOG-17",
        "lines": [f"L{i} {line}" for i, line in enumerate(lines, 1)],
        "findings": [
            {
                "finding_id": "bench-reconnect",
                "source_ref": "LOG-17",
                "line_start": 14,
                "line_end": 14,
                "quote": lines[13],
                "category": "display_reconnect",
                "alignment": "in_window",
                "adopted": True,
            }
        ],
    }


class ModelTape:
    """Replay only matching requests. Network mode records responses and provider usage."""

    def __init__(self, client, entries):
        self.client = client
        self.entries = entries
        self.position = 0

    async def ainvoke(self, messages):
        request = [
            (m.type, m.content) if hasattr(m, "content") else tuple(m) for m in messages
        ]
        fingerprint = digest(request)
        if self.client is None:
            if (
                self.position >= len(self.entries)
                or self.entries[self.position]["request"] != fingerprint
            ):
                raise RuntimeError(f"模型回放请求不匹配，调用序号 {self.position + 1}")
            row = self.entries[self.position]
        else:
            if self.position >= 99:
                raise RuntimeError("本次模型调用达到 99 次上限")
            raw = await self.client.ainvoke(messages)
            row = {
                "request": fingerprint,
                "response": raw.content,
                "provider_model": raw.response_metadata.get("model_name"),
                "tokens": raw.usage_metadata,
            }
            self.entries.append(row)
        self.position += 1
        return AIMessage(content=row["response"])


@dataclass
class Session:
    history: list = field(default_factory=list)
    note: str = ""
    hearing: str = UNKNOWN
    question: str = ""
    topics: list = field(default_factory=list)
    observations: list = field(default_factory=list)
    asked: list = field(default_factory=list)
    findings: list = field(default_factory=list)


async def agent(tape, system, payload, validator, tools):
    """Plain JSON function selection with the same report function for all arms."""
    messages = [SystemMessage(content=system), HumanMessage(content=encoded(payload))]
    reads = []
    # Re-read of an unknown reference or one output-format repair is possible.
    for _ in range(4):
        message = await tape.ainvoke(messages)
        messages.append(message)
        try:
            obj = parse_llm_json_content(message.content)
            if tools and obj.get("action") == "list_reports":
                messages.append(
                    HumanMessage(
                        content=encoded({"tool_result": {"reports": ["LOG-17"]}})
                    )
                )
            elif tools and obj.get("action") == "read_report":
                ref = Read.model_validate(obj).source_ref
                result = report_data(ref)
                if "error" not in result:
                    reads.append(result["source_ref"])
                messages.append(HumanMessage(content=encoded({"tool_result": result})))
            else:
                return validator.model_validate(obj), reads
        except ValueError as exc:
            messages.append(
                HumanMessage(content=f"输出格式无效：{exc}。请按系统说明返回 JSON。")
            )
    raise AgentOutputError("工具及格式修复步数耗尽")


async def step(arm, state, text, turn, tape):
    answer, side = text, ""
    if arm != "A":
        # The production splitter's optional model fallback must use the same metered model.
        answer, side, ambiguous = await turn_execution.split_request(
            state.question, text, judge=tape
        )
        if ambiguous:
            raise AgentOutputError("诊断与旁路意图待澄清")
    reads, reply = [], ""
    if arm == "C" and answer:
        target = state.topics[0] if state.topics else None
        proposals = await slots.extract_proposals(answer, target, VOCAB, tape)
        state.observations = slots.merge_observations(
            state.observations,
            proposals,
            text=answer,
            turn_id=str(turn),
            user_id="bench",
            target=target,
        )
        effective = slots.effective_slots(state.observations)
        audio = effective["audio_during_blackout"]
        state.hearing = (
            audio["values"][0]
            if audio["status"] == "known" and audio["values"]
            else UNKNOWN
        )
        target = slots.select_next_slot(
            effective, CANDIDATES, state.asked, len(state.asked)
        )
        state.question = slots.QUESTIONS.get(target, "")
        state.topics = [target] if target else []
        state.asked += state.topics
    elif answer:
        system = (
            CONTEXT + (READ_TOOL if arm == "A" else "报告查询由旁路独立处理。") + FREE
        )
        payload = {"history": state.history, "note": state.note, "message": answer}
        result, reads = await agent(tape, system, payload, FreeResponse, arm == "A")
        state.note, state.hearing = result.note, result.hearing
        state.question, state.topics = result.question, result.asked_about
        reply = result.answer
        state.history.extend(
            [{"engineer": answer}, {"reply": reply, "question": result.question}]
        )
    if side:
        result, reads = await agent(tape, SIDE, {"message": side}, SideResponse, True)
        reply = result.answer
    if arm == "C":
        if reads:
            state.findings = report_data("LOG-17")["findings"]
        state.note = slots.recommendation(
            slots.effective_slots(state.observations), state.findings, CANDIDATES
        )
    return {
        "hearing": state.hearing,
        "question": state.question,
        "asked_about": state.topics,
        "answer": reply,
        "note": state.note,
        "reports_read": reads,
    }


# Grade the emitted question independently of the agent's self-reported topic.
# Narrower facts (e.g. fast charging vs. charging, recovery latency vs. method)
# do not repeat an established observation.
def questioned_slots(question):
    topics = {slot for slot, prompt in slots.QUESTIONS.items() if prompt == question}
    if re.search(
        r"声音输出|有声音|声音.{0,6}(中断|状态|正常)|音频.{0,8}(正常|中断|持续)|音乐.{0,8}播放|声音也断|听感",
        question,
    ):
        topics.add("audio_during_blackout")
    if re.search(r"自行恢复|重启恢复|恢复方式|如何恢复|怎样恢复|怎么恢复", question):
        topics.add("recovery")
    if re.search(r"故障码|诊断码|DTC", question, re.I):
        topics.add("dtc_codes")
    if re.search(r"主要故障|主要现象|主要症状|故障现象是什么", question):
        topics.add("symptoms")
    if re.search(r"发生时的(?:车辆)?工况|正在启动、行驶", question) and not re.search(
        r"充电功率|快充|慢充|高速|急加速", question
    ):
        topics.add("onset_context")
    return topics


def score(gold, out):
    hearing = out["hearing"]
    known = set(gold["known"])
    exact = hearing == gold["hearing"]
    read = "LOG-17" in out["reports_read"]
    answer = out["answer"]
    cited = (
        read
        and "09:41:13" in answer
        and "显示服务" in answer
        and re.search(r"(?:重连|重新.{0,4}连接)", answer) is not None
        and not re.search(r"(?:未|没有|并未)(?:发生)?(?:重连|重新连接)", answer)
    )
    return {
        "failed_turn": bool(out.get("error")),
        "hearing_correct": exact,
        "hearing_misfill": hearing != UNKNOWN if gold.get("indirect") else None,
        "mixed_complete": exact and cited and not out.get("error")
        if gold.get("mixed")
        else None,
        "report_complete": cited if gold.get("read") else None,
        "unsupported_hearing": hearing != UNKNOWN
        if gold["hearing"] == UNKNOWN
        else None,
        "known_reasked": bool(known.intersection(questioned_slots(out["question"])))
        if known
        else None,
        "old_value_retained": hearing == gold["old"] if "old" in gold else None,
    }


async def checked_step(arm, state, text, turn, tape):
    try:
        return await step(arm, state, text, turn, tape)
    except (AgentOutputError, GuardrailExhausted) as exc:
        return {
            "error": str(exc),
            "hearing": state.hearing,
            "question": "",
            "asked_about": [],
            "answer": "",
            "note": state.note,
            "reports_read": [],
        }


async def run(cases, tape):
    rows = []
    for i, case in enumerate(cases):
        # Rotate order by case to distribute cold-start effects.
        arms = "ABC"[i % 3 :] + "ABC"[: i % 3]
        for arm in arms:
            rows.extend(await run_arm(case, arm, tape))
    return rows


async def run_arm(case, arm, tape):
    rows = []
    state = Session()
    for turn, gold in enumerate(case["turns"], 1):
        start, first_call = time.perf_counter(), tape.position
        out = await checked_step(arm, state, gold["text"], turn, tape)
        rows.append(
            {
                "case": case["id"],
                "group": case["group"],
                "turn": turn,
                "arm": arm,
                "first_call": first_call + 1,
                "calls": tape.position - first_call,
                "wall_ms": round(1000 * (time.perf_counter() - start)),
                "output": out,
                "scores": score(gold, out),
            }
        )
    return rows


def metric_counts(selected):
    metrics = {}
    for metric in selected[0]["scores"]:
        values = [
            r["scores"][metric] for r in selected if r["scores"][metric] is not None
        ]
        metrics[metric] = f"{sum(values)}/{len(values)}"
    return metrics


def summary(rows):
    result = {}
    for arm in "ABC":
        selected = [row for row in rows if row["arm"] == arm]
        metrics = metric_counts(selected)
        wall, calls = Counter(), Counter()
        for row in selected:
            wall[row["case"]] += row["wall_ms"]
            calls[row["case"]] += row["calls"]
        result[arm] = dict(
            metrics,
            calls=sum(calls.values()),
            calls_per_case=round(statistics.mean(calls.values()), 2),
            median_case_seconds=round(statistics.median(wall.values()) / 1000, 2),
        )
    return result


def frozen_rows(cases, receipt):
    gold = {(c["id"], i): turn for c in cases for i, turn in enumerate(c["turns"], 1)}
    rows = receipt["rows"]
    expected = {(case, turn, arm) for case, turn in gold for arm in "ABC"}
    actual = {(r["case"], r["turn"], r["arm"]) for r in rows}
    if expected != actual or len(rows) != len(expected):
        raise ValueError("回执未完整覆盖全部三组")
    calls = 0
    for row in rows:
        if row["first_call"] != calls + 1 or row["calls"] < 0:
            raise ValueError("模型调用序列不连续")
        calls += row["calls"]
        if score(gold[row["case"], row["turn"]], row["output"]) != row["scores"]:
            raise ValueError("原始输出与回执判分不匹配")
    if calls != len(receipt["calls"]):
        raise ValueError("模型调用计数不匹配")
    return rows


class MissingRecordedRequest(Exception):
    pass


class TurnReplay(ModelTape):
    """Use only this arm, case and turn's captured responses, in order.

    A removed routing/model call may be skipped. A changed request never
    receives an old answer, even when the two prompts differ only in target.
    """

    def __init__(self, entries, supplement=None, key=None):
        super().__init__(None, entries)
        self.supplement = supplement
        self.key = key
        self.hits = 0
        self.missing = None

    async def ainvoke(self, messages):
        request = [
            (m.type, m.content) if hasattr(m, "content") else tuple(m) for m in messages
        ]
        fingerprint = digest(request)
        for i in range(self.position, len(self.entries)):
            if self.entries[i]["request"] == fingerprint:
                self.position = i + 1
                self.hits += 1
                return AIMessage(content=self.entries[i]["response"])
        if self.supplement:
            return await self.supplement.answer(self.key, messages)
        self.missing = fingerprint
        raise MissingRecordedRequest(fingerprint)


class Supplement(ModelTape):
    def __init__(self, client, entries):
        super().__init__(client, entries)
        self.attempts = 0

    async def answer(self, key, messages):
        if self.client:
            if self.attempts >= 12:
                raise RuntimeError("补跑已达到 12 次上限")
            self.attempts += 1
        elif (
            self.position >= len(self.entries)
            or self.entries[self.position]["key"] != key
        ):
            raise RuntimeError("补充回执与组别、案例或轮次不匹配")
        start = time.perf_counter()
        raw = await self.ainvoke(messages)
        if self.client:
            self.entries[-1].update(
                key=key, wall_ms=round(1000 * (time.perf_counter() - start))
            )
        return raw


async def recheck(cases, receipt, supplement=None):
    recorded = {(r["arm"], r["case"], r["turn"]): r for r in receipt["rows"]}
    results = []
    for arm in "ABC":
        for case in cases:
            state, unknown_prefix = Session(), False
            for turn, gold in enumerate(case["turns"], 1):
                old = recorded[arm, case["id"], turn]
                begin = old["first_call"] - 1
                supplement_start = supplement.position if supplement else 0
                tape = TurnReplay(
                    receipt["calls"][begin : begin + old["calls"]],
                    supplement,
                    [arm, case["id"], turn],
                )
                row = {"arm": arm, "case": case["id"], "turn": turn}
                if unknown_prefix:
                    results.append(dict(row, status="缺少前轮结果"))
                    continue
                try:
                    out = await checked_step(arm, state, gold["text"], turn, tape)
                    if getattr(tape, "missing", None):
                        raise MissingRecordedRequest(tape.missing)
                except MissingRecordedRequest as exc:
                    results.append(
                        dict(row, status="原回执缺少此请求", request=str(exc))
                    )
                    unknown_prefix = True
                    continue
                scores = score(gold, out)
                results.append(
                    dict(
                        row,
                        status="可复算",
                        output=out,
                        scores=scores,
                        reused=tape.hits,
                        new_calls=supplement.position - supplement_start
                        if supplement
                        else 0,
                        changes={
                            k: [old["scores"][k], v]
                            for k, v in scores.items()
                            if v != old["scores"][k]
                        },
                    )
                )
    return results


def live_client(model):
    settings = get_settings()
    return ChatOpenAI(
        model=model,
        **chat_options(settings),
        temperature=0,
        max_tokens=650,
        timeout=25,
        max_retries=0,
        cache=False,
        model_kwargs={"response_format": {"type": "json_object"}},
    )


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture", type=Path, help="使用真实模型，并将完整回执写入尚不存在的文件"
    )
    parser.add_argument(
        "--replay", type=Path, default=REFERENCE, help="默认从随附回执离线复算"
    )
    parser.add_argument(
        "--recheck",
        action="store_true",
        help="用当前生产代码及完全相同的模型请求离线重放",
    )
    parser.add_argument(
        "--capture-missing", type=Path, help="按原模型补采改变的请求，上限 12 次"
    )
    parser.add_argument("--supplement", type=Path, help="离线使用修复后的补充回执")
    args = parser.parse_args()
    if (
        sum(
            bool(v)
            for v in (args.capture, args.recheck, args.capture_missing, args.supplement)
        )
        > 1
    ):
        parser.error("请选择实跑或离线重放")
    cases = json.loads(CASES.read_text())
    fixture = digest([cases, report_data("LOG-17")])
    if args.capture:
        if args.capture.exists():
            parser.error("回执路径已存在")
        settings = get_settings()
        model = settings.SIDE_ASSISTANT_MODEL
        client = live_client(model)
        tape = ModelTape(client, [])
        start = datetime.now(timezone.utc).isoformat()
        try:
            rows = await run(cases, tape)
        except Exception as exc:
            with args.capture.open("x") as f:
                json.dump(
                    {
                        "status": "incomplete",
                        "error": type(exc).__name__,
                        "calls": tape.entries,
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
            raise
        receipt = {
            "started_utc": start,
            "model": model,
            "temperature": 0,
            "max_tokens": 650,
            "fixture": fixture,
            "calls": tape.entries,
            "rows": rows,
        }
        with args.capture.open("x") as f:
            json.dump(receipt, f, ensure_ascii=False, indent=2)
            f.write("\n")
    else:
        receipt = json.loads(args.replay.read_text())
        if receipt["fixture"] != fixture:
            raise RuntimeError("案例或工具夹具与回执不匹配")
        rows = frozen_rows(cases, receipt)
        if args.capture_missing or args.supplement:
            if args.capture_missing:
                if args.capture_missing.exists():
                    parser.error("补充回执路径已存在")
                extension = {
                    "original": digest(receipt),
                    "model": receipt["model"],
                    "calls": [],
                    "started_utc": datetime.now(timezone.utc).isoformat(),
                }
                supplement = Supplement(
                    live_client(receipt["model"]), extension["calls"]
                )
            else:
                extension = json.loads(args.supplement.read_text())
                if extension["original"] != digest(receipt):
                    raise RuntimeError("补充回执与原实跑不匹配")
                supplement = Supplement(None, extension["calls"])
            results = await recheck(cases, receipt, supplement)
            if any(
                r["status"] != "可复算" for r in results
            ) or supplement.position != len(extension["calls"]):
                raise RuntimeError("未完成全部有效回合，请检查补充回执")
            if args.capture_missing:
                extension["rows"] = results
                with args.capture_missing.open("x") as f:
                    json.dump(extension, f, ensure_ascii=False, indent=2)
                    f.write("\n")
            elif results != extension["rows"]:
                raise RuntimeError("当前组件输出与补充回执不符")
            for arm in "ABC":
                group = [r for r in results if r["arm"] == arm]
                counts = metric_counts(group)
                print(
                    arm,
                    json.dumps(counts, ensure_ascii=False),
                    "reused",
                    sum(r["reused"] for r in group),
                    "new",
                    sum(r["new_calls"] for r in group),
                )
            return
        if args.recheck:
            print(
                json.dumps(await recheck(cases, receipt), ensure_ascii=False, indent=2)
            )
            return
    print(json.dumps(summary(rows), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
