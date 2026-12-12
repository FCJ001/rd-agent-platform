"""OpenCode Go configuration for cached chat clients and 1024-dimensional embeddings."""
from contextvars import ContextVar
from hashlib import sha256
from uuid import uuid4

from langchain_openai import ChatOpenAI as BaseChatOpenAI, OpenAIEmbeddings

from src.core.config import GO_URL

_session = ContextVar("opencode_session", default=None)


def bind_model_session(thread_key: str) -> None:
    # Do not transmit raw employee IDs or session names to the provider.
    _session.set(sha256(thread_key.encode()).hexdigest())


def _headers():
    return {"x-opencode-session": _session.get() or uuid4().hex, "User-Agent": "rd-agent-platform/1.0"}


class ChatOpenAI(BaseChatOpenAI):
    def _get_request_payload(self, *args, **kwargs):
        payload = super()._get_request_payload(*args, **kwargs)
        if self.openai_api_base == GO_URL:
            payload["extra_headers"] = {**(payload.get("extra_headers") or {}), **_headers()}
        return payload


def chat_options(settings):
    if settings.OPENCODE_API_KEY:
        return dict(api_key=settings.OPENCODE_API_KEY, base_url=GO_URL)
    return dict(api_key=settings.DASHSCOPE_API_KEY, base_url=settings.BASE_URL_CHAT)


class GoEmbeddings(OpenAIEmbeddings):
    @property
    def _invocation_params(self):
        return {**super()._invocation_params, "extra_headers": _headers(), "encoding_format": "float"}


def build_embeddings(settings, *, timeout=30, max_retries=2):
    if settings.OPENCODE_API_KEY:
        return GoEmbeddings(
            model=settings.EMBEDDING_MODEL, api_key=settings.OPENCODE_API_KEY,
            base_url="https://opencode.ai/inference/go/openai/v1", dimensions=1024,
            check_embedding_ctx_length=False, request_timeout=timeout, max_retries=max_retries,
        )
    from langchain_community.embeddings import DashScopeEmbeddings

    return DashScopeEmbeddings(model=settings.EMBEDDING_MODEL, dashscope_api_key=settings.DASHSCOPE_API_KEY)
