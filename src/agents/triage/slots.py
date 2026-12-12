"""案件分诊的观察记录。只从有效观察投影槽值，保留更正前的原话。"""

import hashlib
import json
import re
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError, field_validator

from src.agents.llm_factory import RETRYABLE_EXCEPTIONS
from src.agents.guardrail import GuardrailExhausted, parse_llm_json_content, with_retry_feedback
from src.agents.observation_patterns import DENIED, OTHER_DISPLAY, is_console_blackout
from src.agents.triage.confidence import MAX_ROUNDS
from src.utils.dtc import extract_dtc_codes

SlotId = Literal["symptoms", "recovery", "audio_during_blackout", "onset_context", "dtc_codes"]
QUESTIONS = {
    "symptoms": "请描述这次试验中实际观察到的主要故障现象。",
    "audio_during_blackout": "黑屏时，声音也中断了吗？",
    "recovery": "黑屏后是自行恢复、重启恢复，还是一直未恢复？",
    "onset_context": "出现故障时，车辆正在启动、行驶，还是执行某项操作？",
    "dtc_codes": "这次试验是否扫描了故障码？扫描结果是什么？",
}
CONTINUOUS, INTERRUPTED = "声音连续", "声音同步中断"
SCAN_CLEAR = "已扫描且未发现故障码"
RECOVERY = {"自行恢复", "重启恢复", "仍未恢复"}
MULTI = {"symptoms", "dtc_codes"}
CORRECTION = re.compile(r"更正|纠正|改口|说错|记错|听错|刚才.{0,6}不对|实际是")
UNCERTAIN = re.compile(
    r"不清楚|不确定|记不准|无法确认|无法判断|不能确定|没注意|没有注意|不记得|记不清|好像|可能|没扫过|未扫描|没(?:有)?扫(?:描)?(?:码|过)?"
)
INDIRECT = re.compile(r"日志|心跳|报告|听说|据说|别人说|同事说|推测|猜测|另一辆|别的车|上次试验")
RECORDING = re.compile(r"(?:看|听|回放|复核|确认)(?:过|了)?(?:现场)?(?:录音|录像|视频)")
CLAUSE_BREAK = re.compile(r"[，,；;。！？\n]")
AUDIO_WORD = re.compile(r"声音|音乐|音频|音响|扬声器|听感")
_NOT_RECOVERED = re.compile(r"(?:重启|自行|自动|一直|仍|至今).{0,8}?(?:未|没(?:有)?)能?恢复")
_ONSET = re.compile(r"冷车启动|(?<!冷车)启动后|行驶中|充电时")
_BARE_HEARING = {"没断": CONTINUOUS, "没有中断": CONTINUOUS, "还在播": CONTINUOUS,
                 "断了": INTERRUPTED, "听不到了": INTERRUPTED}


class Proposal(BaseModel):
    slot_id: SlotId
    action: Literal["assert", "deny", "uncertain", "correct"] = "assert"
    values: list[str] = Field(default_factory=list, max_length=12)
    quote: str = Field(min_length=1, max_length=8000)

    @field_validator("values", mode="before")
    @classmethod
    def single_value(cls, value):
        return [value] if isinstance(value, str) and value.strip() else value


class Extracted(BaseModel):
    proposals: list[Proposal] = Field(max_length=30)


def stable_id(*parts):
    raw = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:32]


def _rules(text, target):
    """常见明确回答的确定性兜底；按分句保留出处，避免跨分句混淆否定。"""
    proposals = []
    for clause in filter(None, (s.strip() for s in CLAUSE_BREAK.split(text))):

        def add(slot, values, action="assert"):
            proposals.append(Proposal(slot_id=slot, action=action, values=values, quote=clause))

        if "黑屏" in clause and not re.search(r"是不是|是否", clause):
            for match in OTHER_DISPLAY.finditer(clause):
                device = match["device"]
                name = "仪表黑屏" if device.startswith("仪表") else device + "黑屏"
                denied = DENIED.search(match[0]) or re.search(r"(?:不是|并非|没有出现)$", clause[:match.start()])
                add("symptoms", [name], "deny" if denied else "assert")
            if "黑屏" in OTHER_DISPLAY.sub(" ", clause):
                add("symptoms", ["中控屏黑屏"], "assert" if is_console_blackout(clause) else "deny")
        if _NOT_RECOVERED.search(clause):
            add("recovery", ["仍未恢复"])
        elif re.search(r"重启.{0,6}(恢复|能好|就好|好了|正常)", clause):
            add("recovery", ["重启恢复"])
        elif re.search(r"(自行|自己|自动).{0,3}恢复", clause):
            add("recovery", ["自行恢复"])
        if target == "audio_during_blackout" and clause in _BARE_HEARING:
            add("audio_during_blackout", [_BARE_HEARING[clause]])
        elif AUDIO_WORD.search(clause) or target == "audio_during_blackout":
            if AUDIO_WORD.search(clause) and UNCERTAIN.search(clause):
                add("audio_during_blackout", [], "uncertain")
            elif re.search(
                r"(?:声音|音乐|音频|音响).{0,4}(?:连续|正常|一直在放|没(?:有)?断|没(?:有)?中断|从没断|继续播放|还在播)|(?:仍能|还能)听到(?:声音|音乐)",
                clause,
            ):
                add("audio_during_blackout", [CONTINUOUS])
            elif re.search(
                r"(?:声音|音乐|音频|音响).{0,3}(?:中断|断了|没了|停了)|(?:听不到|没有)(?:声音|音乐)|声画同步中断",
                clause,
            ):
                add("audio_during_blackout", [INTERRUPTED])
        codes = extract_dtc_codes(clause.upper())
        if codes:
            add("dtc_codes", codes)
        elif re.search(
            r"(?:已扫|扫过|扫描|诊断仪).{0,10}(?:无码|无故障码|没(?:有)?(?:发现|报)?故障码)", clause
        ):
            add("dtc_codes", [SCAN_CLEAR])
        elif "扫" in clause and UNCERTAIN.search(clause):
            add("dtc_codes", [], "uncertain")
        for condition in _ONSET.findall(clause):
            add("onset_context", [condition])
        if (
            target
            and not AUDIO_WORD.search(clause)
            and "扫" not in clause
            and re.fullmatch(
                r"(?:我|当时|这个)?(?:不清楚|不能确定|记不清|不确定|无法确认|没注意|不记得)(?:了|楚)?",
                clause,
            )
        ):
            add(target, [], "uncertain")
    return proposals


async def extract_proposals(text, target, vocabulary, model):
    rules = _rules(text, target)
    # One extraction for the entire utterance, including unsolicited observations.
    instruction = (
        '抽取本次车辆试验中由用户提供的事实。返回 JSON {"proposals":[{"slot_id":"...",'
        '"action":"assert|deny|uncertain|correct","values":["..."],"quote":"逐字连续原句"}]}。'
        "可填多槽。不采信从日志、其他车或他人推测的现场听感。quote 要包含否定和限定词。"
        f"可选槽 {list(QUESTIONS)}。audio_during_blackout 值仅声音连续或声音同步中断；"
        "recovery 仅自行恢复/重启恢复/仍未恢复；dtc_codes 为实报故障码或已扫描且未发现故障码。"
        "没扫、记不清、可能为 uncertain。否认声音中断等同 assert 声音连续。"
        "symptoms 优先使用词表的标准现象名。更正仅限用户明确改口。"
    )
    request = json.dumps(
        {"utterance": text, "requested_slot": target, "vocabulary": vocabulary}, ensure_ascii=False
    )

    async def call(feedback):
        prompt = instruction + (f" 上次格式错误：{feedback}" if feedback else "")
        return await model.ainvoke([SystemMessage(content=prompt), HumanMessage(content=request)])

    def parse(message):
        return Extracted.model_validate(parse_llm_json_content(message.content)).proposals

    try:
        predicted = await with_retry_feedback(call, parse, label="case_slots")
    except (GuardrailExhausted, *RETRYABLE_EXCEPTIONS):
        # Transport or malformed-JSON fallback is only valid for rules that cover
        # this utterance. Ambiguity stays retryable instead of inventing a fact.
        if not rules:
            raise
        predicted = []
    # Deterministic readings take precedence within the same clause/slot.
    return rules + [
        p
        for p in predicted
        if not any(r.slot_id == p.slot_id and (r.quote in p.quote or p.quote in r.quote) for r in rules)
    ]


def _checked(p, text, target):
    if p.quote not in text:
        return None
    clause = next((c for c in CLAUSE_BREAK.split(text) if p.quote in c), p.quote)
    action = p.action
    values = list(dict.fromkeys(v.strip() for v in p.values if v.strip() and len(v) <= 160))
    if action in ("assert", "correct"):
        # A shortened quote must not lose the device or negation in its clause.
        if p.slot_id == "symptoms" and "黑屏" in clause and not is_console_blackout(clause):
            values = [v for v in values if not is_console_blackout(v)]
        if p.slot_id == "recovery" and _NOT_RECOVERED.search(clause) and values != ["仍未恢复"]:
            return None
    if p.slot_id == "audio_during_blackout":
        if INDIRECT.search(text) and not (
            RECORDING.search(text) or re.search(r"我(?:当时|现场|亲耳).{0,6}(?:听|确认)", clause)
        ):
            return None
        if UNCERTAIN.search(clause):
            action = "uncertain"
        if action != "uncertain" and (len(values) != 1 or values[0] not in (CONTINUOUS, INTERRUPTED)):
            return None
        if action == "deny":
            values = [INTERRUPTED if values == [CONTINUOUS] else CONTINUOUS]
            action = "assert"
        if action != "uncertain":
            # A real quote about the screen can still be an invented report of sound.
            # Require a hearing statement of the same polarity in the cited words.
            supported = {v for r in _rules(p.quote, target) if r.slot_id == p.slot_id for v in r.values}
            if supported != set(values):
                return None
    if (
        p.slot_id == "recovery"
        and action != "uncertain"
        and (len(values) != 1 or values[0] not in RECOVERY)
    ):
        return None
    if p.slot_id == "dtc_codes" and action != "uncertain":
        codes = set(extract_dtc_codes(clause.upper()))
        values = [
            v
            for v in values
            if v in codes
            or (v == SCAN_CLEAR and not codes and "扫" in clause and not UNCERTAIN.search(clause))
        ]
    if action == "uncertain":
        return "uncertain", []
    if not values:
        return None
    return ("assert" if action == "correct" else action), values


def active_observations(observations):
    superseded = {oid for o in observations for oid in o["supersedes"]}
    return [o for o in observations if o["observation_id"] not in superseded]


def merge_observations(previous, proposals, *, text, turn_id, user_id, window="current", correction=False, target=None):
    rows = list(previous)
    ids = {o["observation_id"] for o in rows}
    for item in proposals:
        try:
            p = Proposal.model_validate(item)
        except ValidationError:
            continue
        checked = _checked(p, text, target)
        if not checked:
            continue
        action, values = checked
        oid = stable_id(turn_id, p.slot_id, action, values, p.quote, user_id, window)
        if oid in ids:
            continue
        replaces = []
        explicit_change = correction or bool(CORRECTION.search(text))
        if explicit_change or action != "uncertain":
            for old in active_observations(rows):
                same = (old["slot_id"], old["user_id"], old["window"]) == (p.slot_id, user_id, window)
                replacing = explicit_change and old["source_ref"] != turn_id
                if same and (old["action"] == "uncertain" or replacing):
                    replaces.append(old["observation_id"])
        rows.append(
            {
                "observation_id": oid,
                "slot_id": p.slot_id,
                "action": action,
                "values": values,
                "quote": p.quote,
                "source_type": "recording" if RECORDING.search(text) else "user",
                "source_ref": turn_id,
                "user_id": user_id,
                "window": window,
                "supersedes": replaces,
            }
        )
        ids.add(oid)
    return rows


def effective_slots(observations, window="current"):
    slots = {}
    active = [o for o in active_observations(observations) if o["window"] == window]
    for slot in QUESTIONS:
        rows = [o for o in active if o["slot_id"] == slot]
        positive = list(dict.fromkeys(v for o in rows if o["action"] == "assert" for v in o["values"]))
        negative = list(dict.fromkeys(v for o in rows if o["action"] == "deny" for v in o["values"]))
        conflict = bool(set(positive) & set(negative)) or (slot not in MULTI and len(positive) > 1)
        if slot == "dtc_codes" and SCAN_CLEAR in positive and len(positive) > 1:
            conflict = True
        status = "missing"
        if conflict:
            status = "conflict"
        elif positive or negative:
            status = "known"
        elif rows:
            status = "uncertain"
        slots[slot] = {
            "status": status,
            "values": positive,
            "denied_values": negative,
            "observation_ids": [o["observation_id"] for o in rows],
        }
    return slots


_AUDIO_SYMPTOMS = ("音频中断", "音响无声", "音频播放中断")


# Only observable, registered graph phenomena can distinguish a candidate. Do not
# mine repair advice such as "try rebooting" for evidence of actual recovery.
_BLACKOUT_SIGNAL_VALUES = {
    "recovery": {
        "重启恢复": "重启恢复",
        "重启后恢复": "重启恢复",
        "自行恢复": "自行恢复",
        "自动恢复": "自行恢复",
        "仍未恢复": "仍未恢复",
        "一直未恢复": "仍未恢复",
    },
    "onset_context": {
        "冷车启动": "冷车启动",
        "冷车启动时": "冷车启动",
        "启动后": "启动后",
        "行驶中": "行驶中",
        "行驶时": "行驶中",
        "充电时": "充电时",
    },
}
_BLACKOUT_NAME = re.compile(r"(?:中控屏?|车机|屏幕)?(?:偶发)?黑屏")


def _blackout_signal(phenomenon, slot_id):
    # Both "行驶中黑屏" and "中控屏黑屏（行驶中）" are case observations.
    context = _BLACKOUT_NAME.sub("", phenomenon).strip(" ，,、：:（）()时后")
    # Keep markers that themselves carry timing, e.g. 启动后 and 充电时.
    literal = _BLACKOUT_NAME.sub("", phenomenon).strip(" ，,、：:（）()")
    patterns = _BLACKOUT_SIGNAL_VALUES[slot_id]
    return patterns.get(literal) or patterns.get(context)


def _distinguishes_blackout_candidates(candidates, slot_id):
    signatures = []
    for cause in candidates:
        if slot_id == "dtc_codes":
            signature = {code.upper() for code in cause.dtc_matched if code}
        else:
            signature = {_blackout_signal(name, slot_id) for name in cause.all_phenomena}
            signature.discard(None)
        if signature:
            signatures.append(frozenset(signature))
    # A missing graph annotation is not a negative observation. Require actual
    # signatures for at least two competing causes, and one distinguishing value.
    return len(set(signatures)) > 1


def scoring_vocabulary(vocabulary):
    """Only canonical names used by the domain mapping are needed for evidence-only review."""
    registered = {line.split("、")[0] for line in vocabulary.splitlines()}
    return "\n".join(
        sorted(
            name
            for name in registered
            if name in ("中控屏黑屏", "中控屏显示异常", *_AUDIO_SYMPTOMS)
            or any(_blackout_signal(name, slot) for slot in _BLACKOUT_SIGNAL_VALUES)
        )
    )


def project_evidence(slots, vocabulary, findings):
    names = set(line.split("、")[0] for line in vocabulary.splitlines())
    symptoms = slots["symptoms"]

    def canonical(value):
        if value == "中控屏黑屏" and names and value not in names and "中控屏显示异常" in names:
            return "中控屏显示异常"
        return value

    confirmed = [canonical(x) for x in symptoms["values"]] if symptoms["status"] == "known" else []
    denied = [canonical(x) for x in symptoms["denied_values"]] if symptoms["status"] == "known" else []
    if any(map(is_console_blackout, symptoms["values"])):
        for slot_id in _BLACKOUT_SIGNAL_VALUES:
            fact = slots[slot_id]
            if fact["status"] == "known":
                confirmed.extend(
                    name for name in sorted(names) if _blackout_signal(name, slot_id) in fact["values"]
                )
    audio = slots["audio_during_blackout"]
    # Only map to a registered symptom when the KB actually contains this concept.
    audio_name = next((x for x in _AUDIO_SYMPTOMS if x in names), None)
    if audio_name and audio["status"] == "known":
        (confirmed if INTERRUPTED in audio["values"] else denied).append(audio_name)
    dtc = slots["dtc_codes"]
    codes = {v for v in dtc["values"] if v != SCAN_CLEAR} if dtc["status"] == "known" else set()
    # A verified scan can contribute DTC evidence, never driver-perceived audio.
    measured = {
        code
        for f in findings
        if f.get("category") == "dtc_code" and f.get("alignment") == "in_window" and f.get("adopted")
        for code in extract_dtc_codes(str(f.get("quote", "")).upper())
    }
    return {
        "confirmed_phenomena": list(dict.fromkeys(confirmed)),
        "denied_phenomena": list(dict.fromkeys(denied)),
        "dtc_codes": sorted(codes | measured),
        "phenomena_evidence": {v: "confirmed" for v in confirmed},
        "dtc_evidence": {v: ("instrument" if v in measured else "reported") for v in codes | measured},
    }


def select_next_slot(slots, candidates, asked, round_no):
    if round_no >= MAX_ROUNDS:
        return None
    for slot in QUESTIONS:
        if slots[slot]["status"] == "conflict" and asked.count(slot) < 2:
            return slot
    black = any(map(is_console_blackout, slots["symptoms"]["values"]))
    if slots["symptoms"]["status"] == "missing":
        return "symptoms"
    if black:
        audio_status = slots["audio_during_blackout"]["status"]
        if audio_status == "missing":
            return "audio_during_blackout"
        if audio_status != "known":
            return None
    if candidates:
        from src.agents.triage.confidence import check_convergence

        if check_convergence(candidates, round_no)[0]:
            return None
        if black:
            for slot_id in ("recovery", "dtc_codes", "onset_context"):
                if slots[slot_id]["status"] == "missing" and _distinguishes_blackout_candidates(
                    candidates, slot_id
                ):
                    return slot_id
            return None
        if (
            len({tuple(sorted(c.dtc_matched)) for c in candidates}) > 1
            and slots["dtc_codes"]["status"] == "missing"
        ):
            return "dtc_codes"
        for slot in ("onset_context", "recovery"):
            if slots[slot]["status"] == "missing":
                return slot
    return None


def recommendation(slots, findings, candidates, *, include_citation=True):
    conflicts = [name for name in QUESTIONS if slots[name]["status"] == "conflict"]
    if conflicts:
        return "观察存在冲突。请核对同次试验的原始记录和时间窗，保留待验证。"
    if any(map(is_console_blackout, slots["symptoms"]["values"])):
        audio = slots["audio_during_blackout"]
        if INTERRUPTED in audio["values"]:
            return "并查主机整体异常与音频链路（待验证）。请对齐音频输出、主机和显示服务的日志时间窗。"
        reconnect = next((f for f in findings if f.get("category") == "display_reconnect"
                          and f.get("alignment") == "in_window" and f.get("adopted")), None)
        if CONTINUOUS in audio["values"] and reconnect:
            if not include_citation:
                return "优先检查显示链路（待验证假设），复测并核对显示服务重连。"
            citation = str(reconnect.get("source_ref") or reconnect["finding_id"])
            if reconnect.get("line_start"):
                citation += f" 的 L{reconnect['line_start']} 行"
            return f"优先检查显示链路（待验证假设）。现场声音连续，显示服务重连记录见 {citation}。"
        return "补采音频与系统日志，记录同一时间窗内的听感与显示服务事件。"
    if candidates:
        return f"优先核查{candidates[0].name}（待验证假设），复测并补充原始记录。"
    return "现有信息不足以区分候选根因，请补充同次试验的复现条件与日志。"
