"""
Tests for the MCP Server protocol layer (tools, resources, templates, and prompts).

Verifies create_mcp_server() request handlers directly against an in-memory
seeded SQLite database as well as a live stdio subprocess handshake.
"""

import json
import sys

import mcp.types as types
import pytest
import pytest_asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from src.database.database import DatabaseManager
from src.database.seed import seed_database
from src.server.mcp_server import create_mcp_server
from src.services.kb_service import KBService
from src.services.ticket_service import TicketService


@pytest_asyncio.fixture
async def mcp_server():
    """Build a configured MCP Server instance backed by seeded in-memory SQLite."""
    db = DatabaseManager(":memory:")
    await db.initialize()
    await seed_database(db)
    server = create_mcp_server(TicketService(db), KBService(db))
    yield server
    await db.close()


class TestMCPServerTools:
    """Verify tool registration and routing via MCP request handlers."""

    @pytest.mark.asyncio
    async def test_list_tools_returns_all_12_tools(self, mcp_server):
        handler = mcp_server.request_handlers[types.ListToolsRequest]
        res = await handler(types.ListToolsRequest())
        tool_names = {t.name for t in res.root.tools}

        assert tool_names == {
            "list_tickets",
            "get_ticket",
            "create_ticket",
            "add_comment",
            "search_kb",
            "update_ticket_status",
            "resolve_ticket",
            "assign_ticket",
            "get_ticket_stats",
            "find_similar_tickets",
            "auto_triage_ticket",
            "promote_ticket_to_kb",
        }

    @pytest.mark.asyncio
    async def test_call_tool_routes_and_handles_unknown_tool(self, mcp_server):
        handler = mcp_server.request_handlers[types.CallToolRequest]

        ok_res = await handler(
            types.CallToolRequest(
                params=types.CallToolRequestParams(name="get_ticket_stats", arguments={})
            )
        )
        stats = json.loads(ok_res.root.content[0].text)
        assert stats["total_tickets"] == 8

        assign_res = await handler(
            types.CallToolRequest(
                params=types.CallToolRequestParams(
                    name="assign_ticket",
                    arguments={"ticket_id": "TKT-002", "assigned_to": "ui-team"},
                )
            )
        )
        assert json.loads(assign_res.root.content[0].text)["success"] is True

        bad_res = await handler(
            types.CallToolRequest(
                params=types.CallToolRequestParams(name="nonexistent_tool", arguments={})
            )
        )
        assert json.loads(bad_res.root.content[0].text)["error_code"] == "UNKNOWN_TOOL"


class TestMCPServerResourcesAndPrompts:
    """Verify MCP resources, resource templates, and prompt handlers."""

    @pytest.mark.asyncio
    async def test_list_and_read_resources(self, mcp_server):
        list_handler = mcp_server.request_handlers[types.ListResourcesRequest]
        resources_res = await list_handler(types.ListResourcesRequest())
        uris = {str(r.uri) for r in resources_res.root.resources}
        assert {"ticket://open/critical", "stats://summary", "kb://articles"} <= uris

        tmpl_handler = mcp_server.request_handlers[types.ListResourceTemplatesRequest]
        tmpls_res = await tmpl_handler(types.ListResourceTemplatesRequest())
        templates = {t.uriTemplate for t in tmpls_res.root.resourceTemplates}
        assert {"ticket://{ticket_id}", "kb://{article_id}"} <= templates

        read_handler = mcp_server.request_handlers[types.ReadResourceRequest]

        crit_res = await read_handler(
            types.ReadResourceRequest(params=types.ReadResourceRequestParams(uri="ticket://open/critical"))
        )
        crit_data = json.loads(crit_res.root.contents[0].text)
        assert crit_data["total_count"] >= 1

        summary_res = await read_handler(
            types.ReadResourceRequest(params=types.ReadResourceRequestParams(uri="stats://summary"))
        )
        assert json.loads(summary_res.root.contents[0].text)["total_tickets"] == 8

        kb_index_res = await read_handler(
            types.ReadResourceRequest(params=types.ReadResourceRequestParams(uri="kb://articles"))
        )
        assert json.loads(kb_index_res.root.contents[0].text)["total_count"] == 8

        ticket_res = await read_handler(
            types.ReadResourceRequest(params=types.ReadResourceRequestParams(uri="ticket://TKT-001"))
        )
        assert json.loads(ticket_res.root.contents[0].text)["ticket"]["id"] == "TKT-001"

        kb_res = await read_handler(
            types.ReadResourceRequest(params=types.ReadResourceRequestParams(uri="kb://KB-001"))
        )
        assert json.loads(kb_res.root.contents[0].text)["article"]["id"] == "KB-001"

    @pytest.mark.asyncio
    async def test_read_unknown_resource_raises(self, mcp_server):
        read_handler = mcp_server.request_handlers[types.ReadResourceRequest]
        with pytest.raises(ValueError):
            await read_handler(
                types.ReadResourceRequest(params=types.ReadResourceRequestParams(uri="ticket://TKT-MISSING"))
            )

    @pytest.mark.asyncio
    async def test_list_and_get_prompts(self, mcp_server):
        list_handler = mcp_server.request_handlers[types.ListPromptsRequest]
        prompts_res = await list_handler(types.ListPromptsRequest())
        names = {p.name for p in prompts_res.root.prompts}
        assert names == {"triage_ticket", "daily_standup_brief", "draft_customer_reply"}

        get_handler = mcp_server.request_handlers[types.GetPromptRequest]
        triage = await get_handler(
            types.GetPromptRequest(
                params=types.GetPromptRequestParams(name="triage_ticket", arguments={"ticket_id": "TKT-001"})
            )
        )
        assert "TKT-001" in triage.root.messages[0].content.text

        brief = await get_handler(
            types.GetPromptRequest(params=types.GetPromptRequestParams(name="daily_standup_brief"))
        )
        assert "get_ticket_stats" in brief.root.messages[0].content.text

        reply = await get_handler(
            types.GetPromptRequest(
                params=types.GetPromptRequestParams(
                    name="draft_customer_reply", arguments={"ticket_id": "TKT-005"}
                )
            )
        )
        assert "TKT-005" in reply.root.messages[0].content.text


class TestMCPServerStdioE2E:
    """Smoke-test real subprocess stdio transport end-to-end."""

    @pytest.mark.asyncio
    async def test_stdio_handshake_discovers_tools_resources_prompts(self):
        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "src.server.mcp_server"],
        )
        async with stdio_client(server_params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            resources = await session.list_resources()
            prompts = await session.list_prompts()

            assert len(tools.tools) == 12
            assert len(resources.resources) == 3
            assert len(prompts.prompts) == 3
