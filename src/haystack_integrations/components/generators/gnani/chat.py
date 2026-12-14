from typing import Any

from haystack import component
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import StreamingCallbackT
from haystack.tools import ToolsType
from haystack.utils import Secret

from gnani.llm import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT,
    AsyncGnaniLLMClient,
    GnaniLLMClient,
)


@component
class GnaniChatGenerator(OpenAIChatGenerator):
    """Run Evon chat, streaming and tool calls with the Gnani SDK.

    Use generation_kwargs={"reasoning_effort": "none"} for quick spoken
    answers. The SDK accepts the service root or its versioned /v1 URL.
    """

    def __init__(
        self,
        *,
        api_key: Secret | None = None,
        model: str = DEFAULT_MODEL,
        api_base_url: str = DEFAULT_BASE_URL,
        generation_kwargs: dict[str, Any] | None = None,
        streaming_callback: StreamingCallbackT | None = None,
        tools: ToolsType | None = None,
        tools_strict: bool = False,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = 2,
    ) -> None:
        if model != "evon-v3.5":
            raise ValueError("Expected evon-v3.5")
        if (generation_kwargs or {}).get("n", 1) != 1:
            raise ValueError("Evon supports only n=1")
        OpenAIChatGenerator.__init__(
            self,
            api_key=api_key if api_key is not None else Secret.from_env_var("GNANI_API_KEY"),
            model=model,
            api_base_url=api_base_url,
            generation_kwargs=generation_kwargs,
            streaming_callback=streaming_callback,
            tools=tools,
            tools_strict=tools_strict,
            timeout=timeout,
            max_retries=max_retries,
        )

    def warm_up(self) -> None:
        """Create the SDK client lazily so pipeline loading needs no key."""
        if self.client is None:
            self.client = GnaniLLMClient(**self._client_kwargs())

    async def warm_up_async(self) -> None:
        """Initialize the asynchronous client on the serving event loop."""
        if self.async_client is None:
            self.async_client = AsyncGnaniLLMClient(**self._client_kwargs())

    def to_dict(self) -> dict[str, Any]:
        """Keep Haystack's tool and callback serialization, excluding OpenAI-only options."""
        data = OpenAIChatGenerator.to_dict(self)
        for key in ("organization", "http_client_kwargs", "include_rate_limit_headers"):
            data["init_parameters"].pop(key, None)
        return data
