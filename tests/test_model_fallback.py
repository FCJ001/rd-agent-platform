# ============================================================
# 模型降级链测试（主模型临时故障 → 备用小模型）
#
# 锁住的契约：
#   1. 可重试故障（超时/限流/连接/5xx）→ fallback 接管，正常返回
#   2. 4xx（鉴权/参数）不降级 —— 换模型也不会好，直接抛
#   3. allow_fallback=False（结论模型）/开关关闭 → 原样抛
#   4. build_chat_model 装配：json_mode 透传、关闭时不挂 fallback
# ============================================================

import httpx
import openai
import pytest
from langchain_core.messages import HumanMessage

from src.agents.llm_factory import ChatOpenAIWithFallback, build_chat_model


class _StubModel(ChatOpenAIWithFallback):
    """不走网络：_primary_agenerate 按脚本回放（raise 或返回固定内容）。

    桩在 _primary_* 接缝上 —— 那是被测降级逻辑（ChatOpenAIWithFallback._agenerate）
    调主模型的位置；直接覆写 _agenerate 会把被测逻辑一起替掉。
    """

    script: list = []

    async def _primary_agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        step = self.script.pop(0) if self.script else "默认回复"
        if isinstance(step, Exception):
            raise step
        if isinstance(step, tuple):   # ("ok", "文本") 形态取文本
            step = step[1]
        return _text(step)


def _text(t):
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    # pydantic 模型一律 kwargs 构造（位置参数在 langchain-core 1.x 会炸）
    return ChatResult(generations=[ChatGeneration(message=AIMessage(content=t))])


def _patch_flag(monkeypatch, enabled):
    """llm_factory 里的 get_settings 是模块级导入，patch 要钉在它身上。"""
    import types
    import src.agents.llm_factory as factory
    monkeypatch.setattr(
        factory, "get_settings",
        lambda: types.SimpleNamespace(MODEL_FALLBACK_ENABLED=enabled),
    )


def _primary(script):
    p = _StubModel(model="qwen-max", api_key="x")
    object.__setattr__(p, "script", list(script))
    return p


def _fallback():
    f = _StubModel(model="qwen-flash", api_key="x")
    object.__setattr__(f, "script", [("ok", "flash 兜底回复")])
    return f


def _timeout_err():
    return openai.APITimeoutError(request=httpx.Request("POST", "http://api"))


def _auth_err():
    # httpx.Response 必须带 request，openai 异常构造时会读 response.request
    return openai.AuthenticationError(
        message="bad key",
        response=httpx.Response(401, request=httpx.Request("POST", "http://api")),
        body=None,
    )


async def test_retryable_error_falls_back(monkeypatch):
    _patch_flag(monkeypatch, True)
    p = _primary([_timeout_err()])
    p.fallback = _fallback()
    out = await p.ainvoke([HumanMessage(content="hi")])
    assert out.content == "flash 兜底回复"


async def test_auth_error_does_not_fall_back(monkeypatch):
    """4xx 不是临时故障：换模型不会好，降级只会掩盖配置问题。"""
    _patch_flag(monkeypatch, True)
    p = _primary([_auth_err()])
    p.fallback = _fallback()
    with pytest.raises(openai.AuthenticationError):
        await p.ainvoke([HumanMessage(content="hi")])


async def test_no_fallback_model_reraises(monkeypatch):
    """结论模型（allow_fallback=False）：原样抛，由失败降级矩阵接管。"""
    _patch_flag(monkeypatch, True)
    p = _primary([_timeout_err()])   # fallback=None
    with pytest.raises(openai.APITimeoutError):
        await p.ainvoke([HumanMessage(content="hi")])


async def test_switch_off_reraises(monkeypatch):
    _patch_flag(monkeypatch, False)
    p = _primary([_timeout_err()])
    p.fallback = _fallback()
    with pytest.raises(openai.APITimeoutError):
        await p.ainvoke([HumanMessage(content="hi")])


def test_build_chat_model_wiring(monkeypatch):
    from src.agents import llm_factory
    from src.core.config import Settings
    settings = Settings(_env_file=None, OPENCODE_API_KEY="", OPENCODE_API_KEY_FILE="",
                        DASHSCOPE_API_KEY="test", FALLBACK_MODEL="qwen-flash")
    monkeypatch.setattr(llm_factory, "get_settings", lambda: settings)
    m = build_chat_model(temperature=0.3, timeout=30, json_mode=True)
    assert isinstance(m, ChatOpenAIWithFallback)
    assert m.fallback is not None
    assert m.fallback.model_name == "qwen-flash"
    assert m.model_kwargs.get("response_format") == {"type": "json_object"}

    conclude = build_chat_model(temperature=0.5, timeout=30, allow_fallback=False)
    assert conclude.fallback is None


def test_triage_conclude_llm_not_fallback():
    """结论模型必须不挂降级（红线：换小模型换不来可信结论）。"""
    from src.agents.triage.graph import _get_llm_conclude
    assert _get_llm_conclude().fallback is None
