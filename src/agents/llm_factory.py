# ============================================================
# 模型降级链：主模型可重试故障 → 备用小模型兜底
#
# 设计（AutoGen robust client / LiteLLM 路由思想的最小本地版）：
#   · ChatOpenAIWithFallback 仍是 BaseChatModel —— create_agent / ainvoke /
#     bind_tools 全兼容，调用方零改动；
#   · 只对【可重试的临时故障】降级：超时 / 限流 / 连接失败 / 5xx。
#     4xx（鉴权、参数错）不降级 —— 换模型也不会好，直接暴露问题；
#   · ★ 结论类节点（triage conclude）不接降级：模型降级换来的是更快地
#     拿到一份可能更差的结论，与「幻觉代价高」的约束冲突 —— 宁可按
#     失败降级矩阵提示用户稍后再试；
#   · v1 不覆盖 supervisor/orchestrator 的 create_agent 路由层：
#     路由失败已有 30s 超时 + 「服务繁忙」降级文案，且 create_agent
#     对包装模型的兼容性留待实测（见 docs 演进记录）。
# ============================================================

from typing import Optional

import openai
from src.agents.model_provider import ChatOpenAI, chat_options

from src.core.config import get_settings
from src.core.logger import logger
from src.core.turn_meter import observe_fallback

# 可重试的临时故障：换一个模型（或稍后）有理由成功
RETRYABLE_EXCEPTIONS = (
    openai.APITimeoutError,
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.InternalServerError,
)


class ChatOpenAIWithFallback(ChatOpenAI):
    """主模型临时故障时自动切到 fallback 模型的 ChatOpenAI。

    fallback=None 时行为与普通 ChatOpenAI 完全一致（不降级路径共用同一类）。
    """

    fallback: Optional[ChatOpenAI] = None

    def _should_fallback(self, exc: Exception) -> bool:
        if self.fallback is None or not get_settings().MODEL_FALLBACK_ENABLED:
            return False
        return isinstance(exc, RETRYABLE_EXCEPTIONS)

    # _primary_* 是主模型调用接缝：单测在这里注入「主模型故障/正常」，
    # 不必伪造 openai 客户端（ChatOpenAI._agenerate 的网络路径不可桩）。
    async def _primary_agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)

    def _primary_generate(self, messages, stop=None, run_manager=None, **kwargs):
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        try:
            return await self._primary_agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)
        except Exception as e:
            if not self._should_fallback(e):
                raise
            observe_fallback(run_manager, self.fallback.model_name, e)
            logger.warning(
                f"[LLM-FALLBACK] 主模型 {self.model_name} 临时故障"
                f"（{type(e).__name__}），降级到 {self.fallback.model_name}"
            )
            return await self.fallback._agenerate(
                messages, stop=stop, run_manager=run_manager, **kwargs,
            )

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        try:
            return self._primary_generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        except Exception as e:
            if not self._should_fallback(e):
                raise
            observe_fallback(run_manager, self.fallback.model_name, e)
            logger.warning(
                f"[LLM-FALLBACK] 主模型 {self.model_name} 临时故障"
                f"（{type(e).__name__}），降级到 {self.fallback.model_name}"
            )
            return self.fallback._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def build_chat_model(
    *, temperature: float, timeout: int, json_mode: bool = False,
    allow_fallback: bool = True, model: str | None = None,
) -> ChatOpenAI:
    """按项目惯例构造 ChatOpenAI，非结论场景挂备用模型。

    Args:
        json_mode: True 时带 response_format=json_object（extract/parse 类）
        allow_fallback: False = 结论类节点，主模型失败按原路径抛出（不降级）
    """
    settings = get_settings()
    kwargs = dict(
        model=model or settings.CHAT_MODEL,
        **chat_options(settings),
        temperature=temperature,
        timeout=timeout,
    )
    if json_mode:
        kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}

    fallback = None
    if allow_fallback and settings.MODEL_FALLBACK_ENABLED:
        fallback = ChatOpenAI(
            model=settings.FALLBACK_MODEL,
            **chat_options(settings),
            temperature=temperature,
            timeout=timeout,
            **({"model_kwargs": {"response_format": {"type": "json_object"}}} if json_mode else {}),
        )
    return ChatOpenAIWithFallback(fallback=fallback, **kwargs)
