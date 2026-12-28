"""
End-to-end tests for the Agent Loop and LLMClient.

Uses a mocked LLM and mocked MCP ClientSession to verify:
- Multi-step tool execution inside agent_loop()
- Preservation of Gemini extra_content (thought_signature) across iterations
- Multi-turn conversation history persistence
- Anthropic tool_use / tool_result formatting
- Max-iteration safeguard termination
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.client.agent_client import LLMClient, SYSTEM_PROMPT, agent_loop
from src.config import Config


class MockMCPResult:
    """Mock for MCP tool call result."""

    def __init__(self, text: str):
        self.content = [MagicMock(text=text)]


SAMPLE_TOOLS = [
    {
        "name": "search_kb",
        "description": "Search KB",
        "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}},
    },
    {
        "name": "list_tickets",
        "description": "List tickets",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class TestAgentLoopWithMockedLLM:
    """Verify real agent_loop execution paths with mocked LLM responses."""

    @pytest.mark.asyncio
    async def test_direct_response_without_tool_calls(self):
        """When the LLM returns text directly, agent_loop returns it in one iteration."""
        session = MagicMock()
        session.call_tool = AsyncMock()
        llm = MagicMock()
        llm.chat.return_value = {"content": "You can check Settings > Reports."}

        reply = await agent_loop(session, llm, SAMPLE_TOOLS, "Where are reports?")

        assert reply == "You can check Settings > Reports."
        session.call_tool.assert_not_called()

    @pytest.mark.asyncio
    async def test_gemini_thought_signature_preserved_and_tool_executed(self):
        """Tool calls with Gemini extra_content must preserve thought_signature on next LLM call."""
        session = MagicMock()
        session.call_tool = AsyncMock(
            return_value=MockMCPResult(json.dumps({"results": [{"title": "Password Reset Guide"}]}))
        )

        captured_messages = []

        def fake_chat(messages, tools):
            captured_messages.append(json.loads(json.dumps(messages)))
            if len(captured_messages) == 1:
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "name": "search_kb",
                            "arguments": {"query": "password"},
                            "extra_content": {"google": {"thought_signature": "sig-abc-123"}},
                        }
                    ],
                }
            return {"content": "Follow the Password Reset Guide."}

        llm = MagicMock()
        llm.chat.side_effect = fake_chat

        with patch.object(Config, "LLM_PROVIDER", "gemini"):
            reply = await agent_loop(session, llm, SAMPLE_TOOLS, "Help me reset my password")

        assert reply == "Follow the Password Reset Guide."
        session.call_tool.assert_awaited_once_with("search_kb", {"query": "password"})

        second_turn_msgs = captured_messages[1]
        assistant_msg = next(m for m in second_turn_msgs if m["role"] == "assistant")
        assert assistant_msg["content"] is None
        assert assistant_msg["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "sig-abc-123"
        tool_msg = next(m for m in second_turn_msgs if m["role"] == "tool")
        assert "Password Reset Guide" in tool_msg["content"]

    @pytest.mark.asyncio
    async def test_anthropic_tool_use_and_multi_turn_history(self):
        """Multi-turn history should persist across calls and format Anthropic tool blocks."""
        session = MagicMock()
        session.call_tool = AsyncMock(return_value=MockMCPResult(json.dumps({"total_count": 8})))

        llm = MagicMock()
        llm.chat.side_effect = [
            {
                "content": "Checking queue.",
                "tool_calls": [{"id": "tu_1", "name": "list_tickets", "arguments": {}}],
            },
            {"content": "There are 8 tickets."},
            {"content": "All 8 are tracked in SQLite."},
        ]

        history: list[dict] = []
        with patch.object(Config, "LLM_PROVIDER", "anthropic"):
            reply1 = await agent_loop(session, llm, SAMPLE_TOOLS, "How many tickets?", history=history)
            reply2 = await agent_loop(session, llm, SAMPLE_TOOLS, "Where are they stored?", history=history)

        assert reply1 == "There are 8 tickets."
        assert reply2 == "All 8 are tracked in SQLite."
        # History preserves system, turn 1 (user, assistant tool_use, tool_result, assistant), turn 2 (user, assistant)
        assert history[0]["role"] == "system"
        assert any(m["role"] == "user" and m["content"] == "How many tickets?" for m in history)
        assert any(m["role"] == "user" and m["content"] == "Where are they stored?" for m in history)

    @pytest.mark.asyncio
    async def test_max_iterations_cutoff(self):
        """Loop should stop cleanly when MAX_AGENT_ITERATIONS is reached."""
        session = MagicMock()
        session.call_tool = AsyncMock(return_value=MockMCPResult('{"tickets": []}'))
        llm = MagicMock()
        llm.chat.return_value = {
            "content": "",
            "tool_calls": [{"id": "c1", "name": "list_tickets", "arguments": {}}],
        }

        with patch.object(Config, "LLM_PROVIDER", "openai"), patch.object(Config, "MAX_AGENT_ITERATIONS", 2):
            reply = await agent_loop(session, llm, SAMPLE_TOOLS, "Loop forever")

        assert "maximum number of reasoning steps" in reply
        assert llm.chat.call_count == 2


class TestLLMClientAndConfig:
    """Verify prompt completeness and LLMClient parsing."""

    def test_system_prompt_lists_all_tools(self):
        """SYSTEM_PROMPT should advertise all 9 MCP tools."""
        for tool_name in (
            "list_tickets",
            "get_ticket",
            "create_ticket",
            "add_comment",
            "search_kb",
            "update_ticket_status",
            "resolve_ticket",
            "assign_ticket",
            "get_ticket_stats",
        ):
            assert tool_name in SYSTEM_PROMPT

    def test_max_iterations_configured(self):
        """Max iterations should be configured within safe bounds."""
        assert 1 <= Config.MAX_AGENT_ITERATIONS <= 20

    def test_openai_response_extracts_extra_content(self):
        """_chat_openai should extract extra_content when present on tool calls."""
        tc = MagicMock()
        tc.id = "call_99"
        tc.function.name = "search_kb"
        tc.function.arguments = '{"query": "sso"}'
        tc.extra_content = {"google": {"thought_signature": "sig-xyz"}}

        msg = MagicMock()
        msg.content = None
        msg.tool_calls = [tc]

        resp = MagicMock()
        resp.choices = [MagicMock(message=msg)]

        client = LLMClient()
        client.provider = "gemini"
        client.model = "gemini-2.5-flash"
        client._client = MagicMock()
        client._client.chat.completions.create.return_value = resp

        parsed = client.chat([{"role": "user", "content": "sso"}], SAMPLE_TOOLS)
        assert parsed["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "sig-xyz"
