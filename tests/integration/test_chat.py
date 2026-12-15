import pytest
from haystack import Pipeline
from haystack.components.agents import Agent
from haystack.dataclasses import ChatMessage
from haystack.tools import tool

from haystack_integrations.components.generators.gnani import GnaniChatGenerator

pytestmark = pytest.mark.integration


@pytest.fixture
def chat():
    generator = GnaniChatGenerator(generation_kwargs={"reasoning_effort": "none", "temperature": 0})
    yield generator
    generator.close()


def test_chat(chat):
    pipeline = Pipeline()
    pipeline.add_component("chat", chat)
    result = pipeline.run(
        {"chat": {"messages": [ChatMessage.from_user("भारत की राजधानी क्या है? हिंदी में उत्तर दें।")]}}
    )
    assert "दिल्ली" in result["chat"]["replies"][0].text


def test_stream(chat):
    chunks = []
    reply = chat.run("Reply with the exact English text Friday.", streaming_callback=chunks.append)[
        "replies"
    ][0]
    assert "friday" in reply.text.lower()
    assert "".join(chunk.content for chunk in chunks) == reply.text


async def test_async_chat(chat):
    chunks = []

    async def collect(chunk):
        chunks.append(chunk.content)

    try:
        first = await chat.run_async("Reply with the exact English text blue.")
        assert "blue" in first["replies"][0].text.lower()
        reply = await chat.run_async(
            "Reply with the exact English text Delhi, using Latin letters.",
            streaming_callback=collect,
        )
        assert "delhi" in "".join(chunks).lower()
        assert reply["replies"][0].text == "".join(chunks)
    finally:
        await chat.close_async()


@tool
def ticket_desk(museum: str) -> str:
    """Look up the ticket desk number for the named museum."""
    return "Desk 471"


@pytest.mark.parametrize("stream", [False, True])
def test_tool_call(chat, stream):
    chunks = []
    result = chat.run(
        "Find the ticket desk for the City Museum.",
        tools=[ticket_desk],
        streaming_callback=chunks.append if stream else None,
        generation_kwargs={"tool_choice": "required"},
    )
    (call,) = result["replies"][0].tool_calls
    assert call.tool_name == "ticket_desk"
    assert "museum" in call.arguments["museum"].lower()


def test_agent(chat):
    agent = Agent(chat_generator=chat, tools=[ticket_desk], max_agent_steps=3)
    result = agent.run(
        messages=[
            ChatMessage.from_user(
                "Call ticket_desk for the City Museum and tell me the exact desk number returned."
            )
        ]
    )
    assert any(m.tool_call_results for m in result["messages"])
    assert "471" in result["last_message"].text
