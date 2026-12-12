# ============================================================
# LLM 输出护栏：校验失败 → 带反馈重试一次 → 仍失败才降级
#
# 模式来源：本项目 graph_rag 的 NL2Cypher「校验驱动重试」（该处因交织
# Cypher 执行保持自实现），这里抽成通用能力（CrewAI task guardrail 的
# 精神：输出过校验器，失败带错误反馈重试，而不是直接丢弃）。
#
# 适用于：LLM 应该产出结构化输出（JSON/固定 schema）但偶发不合规的
# 场景 —— 解析失败直接降级等于把「可修复的失误」当成「能力缺失」。
# 一次带反馈的重试能挽回大部分 markdown 包裹/字段缺失/截断类失败，
# 成本是一次额外调用，且只在失败时发生。
#
# ★ 不适用于：结论类输出（conclude/interpret）—— 降级路径是话术兜底，
#   重试不会让「编造的根因」变得可信；也不改变既有 fail 语义：
#   重试耗尽后调用方仍走原来的降级分支。
# ============================================================

import json

from langchain_core.messages import SystemMessage

from src.core.logger import logger
from src.core.turn_meter import guardrail_attempt


class GuardrailExhausted(Exception):
    """重试耗尽仍不合规。调用方按原有降级路径处理（不是新错误类型）。"""


def parse_llm_json_content(content: str) -> dict:
    """从 LLM 文本响应中提取 JSON 对象（处理 markdown 代码块包裹）。

    graph/parser 里的 _parse_llm_json 统一到这里 —— 三份拷贝已经在
    「```json 前缀剥离」细节上各自漂过移。
    """
    text = (content or "").strip()
    if "```" in text:
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("输出不是 JSON 对象")
    return data


async def invoke_llm_json(
    llm, prompt: str, *, label: str, retries: int = 1,
) -> dict:
    """带护栏的 LLM JSON 调用（SystemMessage 单条形态，与分诊节点一致）。

    Args:
        llm: 已配置 response_format=json_object 的 ChatOpenAI
        prompt: 完整 system prompt
        label: 日志定位用（节点名/调用方名）
        retries: 校验失败后的重试次数（默认 1）

    Returns:
        解析成功的 dict。

    Raises:
        GuardrailExhausted: 重试耗尽 —— 调用方走原有降级分支。
    """
    async def make_call(feedback: str | None):
        extra = ""
        if feedback:
            extra = (
                f"\n\n上一次输出不合规：{feedback}\n"
                "请修正后重新输出，只输出一个合法的 JSON 对象，不要任何解释或代码块外的文字。"
            )
        return await llm.ainvoke([SystemMessage(content=prompt + extra)])

    def parse(response) -> dict:
        return parse_llm_json_content(response.content)

    return await with_retry_feedback(make_call, parse, label=label, retries=retries)


async def with_retry_feedback(make_call, parse, *, label: str, retries: int = 1):
    """护栏核心：make_call(反馈) → parse 校验/归一，失败重试，耗尽抛 GuardrailExhausted。

    Args:
        make_call: async (feedback: str | None) -> raw —— 反馈为 None 表示首次调用
        parse: raw -> 归一结果；raise 即视为不合规，str(exc) 作为下一轮反馈
    """
    feedback: str | None = None
    for attempt in range(retries + 1):
        with guardrail_attempt(attempt + 1):
            raw = await make_call(feedback)
        try:
            return parse(raw)
        except Exception as e:
            err = str(e) or type(e).__name__
            logger.warning(
                f"[GUARDRAIL] {label} 输出不合规 (attempt {attempt + 1}/{retries + 1}): {err}"
            )
            feedback = err
    raise GuardrailExhausted(f"{label} 重试 {retries} 次后仍不合规: {feedback}")
