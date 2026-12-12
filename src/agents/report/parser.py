"""报告解析器：代码抽取 + judge 判定，LLM 只做人话翻译。"""

import math
import re

from langchain_openai import ChatOpenAI

from src.agents.report.standards import (
    judge, find_standard, Severity,
    METRIC_STANDARDS,
)
from src.agents.report.prompts import REPORT_PARSE_PROMPT, INTERPRET_PROMPT
from src.core.config import get_settings
from src.core.logger import logger
from src.utils.dtc import extract_dtc_codes

settings = get_settings()


def _get_llm_json() -> ChatOpenAI:
    from src.agents.llm_factory import build_chat_model
    return build_chat_model(temperature=0.3, timeout=30, json_mode=True)


def _get_llm_chat() -> ChatOpenAI:
    from src.agents.llm_factory import build_chat_model
    return build_chat_model(temperature=0.5, timeout=30)


def _parse_llm_json(response) -> dict:
    """统一实现见 agents/guardrail.parse_llm_json_content（保留薄封装供旧调用）。"""
    from src.agents.guardrail import parse_llm_json_content
    return parse_llm_json_content(response.content)


# Only explicit events from the registered source may become citable findings.
_EVENTS = (
    ("media_heartbeat", "媒体进程心跳", re.compile(
        r"(?:媒体(?:进程|服务)?|media(?:[ _-]?(?:process|service|player))?)[\s:：._=-]*(?:心跳|heartbeat)", re.I)),
    ("display_reconnect", "显示服务重连", re.compile(
        r"(?:显示(?:服务|链路)?|display(?:[ _-]?(?:service|link))?)[\s:：._=-]*(?:已)?(?:重连|reconnect(?:ed)?)", re.I)),
)
_NEGATED_EVENT = re.compile(r"未|没有|无(?:心跳|重连)|失败|超时|丢失|缺失|假设|如果|是否|失联|\b(?:no|not|missing|timeout|failed|false|lost|disabled|pending)\b", re.I)


def extract_findings(report_text: str) -> list[dict]:
    findings = []
    for line_no, line in enumerate(report_text.splitlines(), start=1):
        if _NEGATED_EVENT.search(line):
            continue
        for category, value, pattern in _EVENTS:
            if pattern.search(line):
                findings.append({"category": category, "value": value, "line_start": line_no,
                                 "line_end": line_no, "quote": line})
        if re.search(r"故障码|\bDTC\b", line, re.I):
            codes = [code for code in extract_dtc_codes(line.upper()) if code[0] in "PCBU"]
            if codes:
                findings.append({"category": "dtc_code", "value": "、".join(dict.fromkeys(codes)),
                                 "line_start": line_no, "line_end": line_no, "quote": line})
    return findings


async def analyze_report_structured(report_text: str, report_type: str = "DTC扫描") -> dict:
    findings = extract_findings(report_text)
    metrics_result = []
    evidence = "\n".join(f"L{f['line_start']} · {f['value']}：{f['quote']}" for f in findings)
    # Pure event logs have no threshold to interpret. Retain the numeric workflow for mixed reports.
    has_metric = any(s.metric_name.lower() in report_text.lower() for s in METRIC_STANDARDS)
    metric_unit = re.search(r"\d(?:\.\d+)?\s*(?:%|℃|°C|mV|kW|MΩ|ms\b|V\b|A\b)", report_text, re.I)
    if findings and report_type in ("日志", "黑屏日志", "事件日志") and not (has_metric or metric_unit):
        return {"summary": evidence, "findings": findings, "metrics": [], "abnormal_count": 0}
    # ── Step 1: LLM 抽取指标 (JSON mode，带护栏重试) ──
    llm_json = _get_llm_json()
    metric_keys = [s.metric_name for s in METRIC_STANDARDS]
    parse_prompt = REPORT_PARSE_PROMPT.format(
        report_text=report_text,
        report_type=report_type,
        metric_keys="、".join(metric_keys),
    )
    try:
        from src.agents.guardrail import GuardrailExhausted, invoke_llm_json
        parsed = await invoke_llm_json(llm_json, parse_prompt, label="report_parse")
    except GuardrailExhausted:
        return {"summary": evidence or "无法解析报告内容，请确认报告格式。", "findings": findings,
                "metrics": [], "abnormal_count": 0}

    metrics = parsed.get("metrics", [])
    report_summary = parsed.get("summary", "未知")

    # ── Step 2: judge() 逐项代码判定 ──
    judge_lines = []
    abnormal_count = 0
    related_causes: set[str] = set()

    for m in metrics:
        key = m.get("key", "")
        unit = m.get("unit", "")

        # ★ LLM 返回的数值不可信：可能是 "N/A"、"约0.09V"、None、""。
        #   直接 float() 会抛 ValueError，把整份报告的解读打断 —— 而报告里
        #   只要有一个指标抽成这样，用户拿到的是 500 而不是「其余指标正常」。
        #   取值失败就跳过该条并留痕，其余指标照常判定。
        try:
            value = float(m.get("value"))
            if not math.isfinite(value):
                raise ValueError("non-finite reading")
        except (TypeError, ValueError):
            logger.warning(f"[REPORT] 指标取值非数字，跳过 key={key!r} value={m.get('value')!r}")
            continue

        is_abnormal, severity = judge(key, value)
        standard = find_standard(key)

        metrics_result.append({"metric_key": key, "value": value, "unit": unit,
                               "normal": not is_abnormal, "severity": severity.value})
        if is_abnormal:
            abnormal_count += 1
            if standard and standard.related_cause_codes:
                related_causes.update(standard.related_cause_codes)

        label = "NORMAL" if severity == Severity.NORMAL else severity.value.upper()
        hint = standard.interpretation_hint if standard else ""
        source = standard.standard_source if standard else ""
        judge_lines.append(
            f"- [{label}] {key} = {value}{unit} "
            f"({'正常' if not is_abnormal else '异常'})"
            f"{' | ' + hint if hint and is_abnormal else ''}"
            f"{' | 依据: ' + source if source else ''}"
        )

    judge_results = "\n".join(judge_lines)

    # ── Step 3: LLM 汇总人话解读 (normal mode, no JSON) ──
    llm_chat = _get_llm_chat()
    interpret_prompt = INTERPRET_PROMPT.format(
        judge_results=judge_results,
        report_summary=report_summary,
        related_causes="、".join(related_causes) if related_causes else "无",
    )
    response = await llm_chat.ainvoke(interpret_prompt)
    interpretation = response.content

    # Prepend judge summary
    header = f"## 报告类型：{report_type}\n异常指标：{abnormal_count}/{len(metrics)}\n"
    summary = "\n".join(filter(None, [header, interpretation, evidence]))
    return {"summary": summary, "findings": findings,
            "metrics": metrics_result, "abnormal_count": abnormal_count}


async def analyze_report(report_text: str, report_type: str = "DTC扫描") -> str:
    return (await analyze_report_structured(report_text, report_type))["summary"]
