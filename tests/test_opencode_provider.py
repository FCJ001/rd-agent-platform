from langchain_core.messages import HumanMessage
from pydantic import SecretStr

from src.agents import llm_factory
from src.agents.model_provider import bind_model_session, build_embeddings
from src.core.config import GO_URL, Settings


def test_go_chat_embedding_and_fallback_use_only_private_provider(tmp_path, monkeypatch):
    secret = tmp_path / "only-local"
    secret.write_text("mock-private-value\n")
    cfg = Settings(_env_file=None, OPENCODE_API_KEY="", OPENCODE_API_KEY_FILE=str(secret),
                   BASE_URL_CHAT="https://wrong.example", DASHSCOPE_API_KEY="test-other")
    monkeypatch.setattr(llm_factory, "get_settings", lambda: cfg)
    model = llm_factory.build_chat_model(temperature=0, timeout=15, json_mode=True)
    embeddings = build_embeddings(cfg)
    assert cfg.SIDE_ASSISTANT_MODEL == model.model_name == "qwen3.8-flash"
    assert model.fallback.model_name == "glm-5.3-flash"
    assert model.openai_api_base == model.fallback.openai_api_base == GO_URL
    assert embeddings.openai_api_base == "https://opencode.ai/inference/go/openai/v1"
    assert embeddings.model == "qwen3-embedding-8b" and embeddings.dimensions == 1024
    for obj in (cfg, model, model.fallback, embeddings):
        assert "mock-private-value" not in repr(obj)
    assert model.openai_api_key == embeddings.openai_api_key == cfg.OPENCODE_API_KEY
    assert isinstance(cfg.OPENCODE_API_KEY, SecretStr)
    bind_model_session("employee7-case-1")
    payload = model._get_request_payload([HumanMessage(content="test")])
    headers = payload["extra_headers"]
    assert payload["response_format"] == {"type": "json_object"}
    assert "employee7" not in str(headers)
    assert headers == embeddings._invocation_params["extra_headers"]
    assert headers == model.fallback._get_request_payload("hi")["extra_headers"]
    bind_model_session("employee7-case-2")
    assert headers != model._get_request_payload("hi")["extra_headers"]


def test_explicit_key_overrides_key_file():
    cfg = Settings(_env_file=None, OPENCODE_API_KEY="explicit", OPENCODE_API_KEY_FILE="/unused")
    assert cfg.OPENCODE_API_KEY.get_secret_value() == "explicit"
