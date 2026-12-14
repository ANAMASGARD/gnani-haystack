from unittest.mock import patch

import pytest
from gnani.llm import AsyncGnaniLLMClient, GnaniLLMClient
from haystack import Pipeline
from haystack.dataclasses import ChatMessage
from openai.types.chat import ChatCompletion

from haystack_integrations.components.generators.gnani import GnaniChatGenerator


@pytest.fixture
def chat(monkeypatch):
    monkeypatch.setenv("GNANI_API_KEY", "private-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-key")
    generator = GnaniChatGenerator(generation_kwargs={"reasoning_effort": "none"})
    yield generator
    generator.close()


def test_configuration(chat):
    assert chat.client is None
    chat.warm_up()
    assert isinstance(chat.client, GnaniLLMClient)
    assert str(chat.client.base_url) == "https://api.vachana.ai/v1/"
    assert chat.client.api_key == "private-test-key"
    client = chat.client
    chat.warm_up()
    assert chat.client is client
    assert "private-test-key" not in str(chat.to_dict())


async def test_async_client(chat):
    await chat.warm_up_async()
    try:
        assert isinstance(chat.async_client, AsyncGnaniLLMClient)
        assert chat.async_client.api_key == "private-test-key"
        assert await chat.run_async([]) == {"replies": []}
    finally:
        await chat.close_async()
    assert chat.async_client is None


def test_pipeline_roundtrip(chat):
    pipeline = Pipeline()
    pipeline.add_component("chat", chat)
    restored = Pipeline.loads(pipeline.dumps()).get_component("chat")
    assert isinstance(restored, GnaniChatGenerator)
    assert restored.api_key.resolve_value() == "private-test-key"
    assert restored.generation_kwargs == chat.generation_kwargs


def test_message_conversion(chat):
    chat.warm_up()
    completion = ChatCompletion.model_validate(
        {
            "id": "response",
            "object": "chat.completion",
            "created": 1,
            "model": "evon-v3.5",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello"},
                    "finish_reason": "stop",
                }
            ],
        }
    )
    with patch.object(chat.client.chat.completions, "create", return_value=completion) as call:
        response = chat.run([ChatMessage.from_user("Hi")])
    assert response["replies"][0].text == "Hello"
    assert call.call_args.kwargs["model"] == "evon-v3.5"
    assert call.call_args.kwargs["stream"] is False


@pytest.mark.parametrize("options", [{"model": "wrong"}, {"generation_kwargs": {"n": 2}}])
def test_unsupported_settings(options):
    with pytest.raises(ValueError):
        GnaniChatGenerator(**options)


def test_no_openai_fallback(monkeypatch):
    monkeypatch.delenv("GNANI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-key")
    with pytest.raises(ValueError, match="GNANI_API_KEY"):
        GnaniChatGenerator().warm_up()
