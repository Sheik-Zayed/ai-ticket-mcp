"""
MCP Server entry point for the AI-Powered Ticket Management system.

Registers 12 MCP tools, 5 MCP resources/templates, and 3 MCP prompts with the
official Python MCP SDK and serves them over stdio or Streamable HTTP transport.

Usage:
    python -m src.server.mcp_server
    python -m src.server.mcp_server --transport streamable-http --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import socket
import sys

# Add project root to sys.path so we can import src modules
# when launched from outside the project directory (like Claude Desktop does)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from mcp.server import Server
from mcp.server.lowlevel.helper_types import ReadResourceContents
from mcp.server.stdio import stdio_server
from mcp.types import (
    GetPromptResult,
    Prompt,
    PromptArgument,
    PromptMessage,
    Resource,
    ResourceTemplate,
    TextContent,
    Tool,
)

from src.config import Config, setup_logging
from src.database.database import DatabaseManager
from src.database.seed import seed_database
from src.server.tools.kb_tools import handle_search_kb
from src.server.tools.ticket_tools import (
    handle_add_comment,
    handle_assign_ticket,
    handle_auto_triage_ticket,
    handle_create_ticket,
    handle_find_similar_tickets,
    handle_get_ticket,
    handle_get_ticket_stats,
    handle_list_tickets,
    handle_promote_ticket_to_kb,
    handle_resolve_ticket,
    handle_update_ticket_status,
)
from src.services.kb_service import KBService
from src.services.ticket_service import TicketNotFoundError, TicketService

logger = setup_logging()

# ---------------------------------------------------------------------------
# Tool Schemas — defines all 9 MCP tools with JSON Schema input definitions
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS = [
    Tool(
        name="list_tickets",
        description=(
            "List all support tickets with optional filtering. "
            "Returns ticket summaries (ID, title, status, priority, category, assigned_to). "
            "Use this to get an overview of tickets or find specific ones."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["open", "in_progress", "resolved", "closed"],
                    "description": "Filter by ticket status",
                },
                "priority": {
                    "type": "string",
                    "enum": ["low", "medium", "high", "critical"],
                    "description": "Filter by priority level",
                },
                "category": {
                    "type": "string",
                    "enum": ["bug", "feature", "question", "other"],
                    "description": "Filter by ticket category",
                },
                "assigned_to": {
                    "type": "string",
                    "description": "Filter by assignee team or user",
                },
            },
            "required": [],
        },
    ),
    Tool(
        name="get_ticket",
        description=(
            "Retrieve the full details of a single support ticket by its ID, "
            "including all associated comments and audit history. Use this when you "
            "need the complete context of a specific ticket."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "ticket_id": {
                    "type": "string",
                    "description": "The unique ID of the ticket to retrieve (e.g., TKT-001)",
                },
            },
            "required": ["ticket_id"],
        },
    ),
    Tool(
        name="create_ticket",
        description=(
            "Create a new support ticket. Use this when a user reports an issue, "
            "requests a feature, or asks a question that needs tracking. "
            "Returns the newly created ticket with its generated ID."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "Brief summary of the issue (max 200 characters)",
                },
                "description": {
                    "type": "string",
                    "description": "Detailed description of the issue or request",
                },
                "priority": {
                    "type": "string",
                    "enum": ["low", "medium", "high", "critical"],
                    "description": "Priority level (default: medium)",
                },
                "category": {
                    "type": "string",
                    "enum": ["bug", "feature", "question", "other"],
                    "description": "Ticket category (default: other)",
                },
                "created_by": {
                    "type": "string",
                    "description": "Name or email of the ticket creator",
                },
            },
            "required": ["title", "description", "created_by"],
        },
    ),
    Tool(
        name="add_comment",
        description=(
            "Add a comment to an existing support ticket. Use this to append "
            "notes, updates, or responses to a ticket's conversation thread."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "ticket_id": {
                    "type": "string",
                    "description": "The ID of the ticket to comment on",
                },
                "author": {
                    "type": "string",
                    "description": "Name or identifier of the comment author",
                },
                "content": {
                    "type": "string",
                    "description": "The comment text to add",
                },
            },
            "required": ["ticket_id", "author", "content"],
        },
    ),
    Tool(
        name="search_kb",
        description=(
            "Search the knowledge base for articles matching a query. "
            "Uses full-text search with BM25 relevance ranking. Use this to find "
            "existing solutions, documentation, or FAQs before creating tickets."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query (natural language supported)",
                },
                "category": {
                    "type": "string",
                    "description": "Optional category filter for KB articles",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max results to return (default: 5, max: 20)",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    ),
    Tool(
        name="update_ticket_status",
        description=(
            "Update the status of an existing support ticket. "
            "Use this to move a ticket through its lifecycle stages."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "ticket_id": {
                    "type": "string",
                    "description": "The ID of the ticket to update",
                },
                "status": {
                    "type": "string",
                    "enum": ["Open", "In Progress", "Resolved", "Closed"],
                    "description": "The new status value",
                },
            },
            "required": ["ticket_id", "status"],
        },
    ),
    Tool(
        name="resolve_ticket",
        description=(
            "Automatically update a ticket's status to Resolved and record a "
            "resolution timestamp. Use this when an issue has been successfully addressed."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "ticket_id": {
                    "type": "string",
                    "description": "The ID of the ticket to resolve",
                },
            },
            "required": ["ticket_id"],
        },
    ),
    Tool(
        name="assign_ticket",
        description=(
            "Assign or reassign a support ticket to a team or engineer "
            "(e.g., support-team, backend-team, infra-team)."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "ticket_id": {
                    "type": "string",
                    "description": "The ID of the ticket to assign",
                },
                "assigned_to": {
                    "type": "string",
                    "description": "Name, team, or email of the assignee",
                },
                "assigned_by": {
                    "type": "string",
                    "description": "Optional identifier of who made the assignment (default: system)",
                },
            },
            "required": ["ticket_id", "assigned_to"],
        },
    ),
    Tool(
        name="get_ticket_stats",
        description=(
            "Get aggregated support queue metrics including ticket counts by status, "
            "priority, category, unassigned count, and average resolution time."
        ),
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    Tool(
        name="find_similar_tickets",
        description=(
            "Search existing tickets using semantic vector similarity to detect "
            "potential duplicates or find related historical incidents."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Issue title or description to match against existing tickets",
                },
                "open_only": {
                    "type": "boolean",
                    "description": "If true, only search open and in_progress tickets",
                    "default": False,
                },
                "limit": {
                    "type": "integer",
                    "description": "Max similar tickets to return (default: 3, max: 10)",
                    "default": 3,
                },
            },
            "required": ["query"],
        },
    ),
    Tool(
        name="auto_triage_ticket",
        description=(
            "Automatically analyze a ticket's text and historical matches to recommend "
            "or apply priority, category, assignee team, and related KB articles."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "ticket_id": {
                    "type": "string",
                    "description": "The ID of the ticket to triage",
                },
                "apply": {
                    "type": "boolean",
                    "description": "If true, update the ticket in the database and record an audit log",
                    "default": False,
                },
            },
            "required": ["ticket_id"],
        },
    ),
    Tool(
        name="promote_ticket_to_kb",
        description=(
            "Distill a resolved or investigated ticket and its comments into a "
            "new searchable Knowledge Base article (indexed in FTS5 and embeddings)."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "ticket_id": {
                    "type": "string",
                    "description": "The ID of the ticket to convert into a KB article",
                },
                "title": {
                    "type": "string",
                    "description": "Optional custom article title",
                },
                "category": {
                    "type": "string",
                    "description": "Optional custom KB category",
                },
                "tags": {
                    "type": "string",
                    "description": "Optional comma-separated tags",
                },
                "promoted_by": {
                    "type": "string",
                    "description": "Actor promoting the ticket (default: system)",
                },
            },
            "required": ["ticket_id"],
        },
    ),
]


# ---------------------------------------------------------------------------
# Server Factory (testable independently of stdio transport)
# ---------------------------------------------------------------------------


def create_mcp_server(ticket_service: TicketService, kb_service: KBService) -> Server:
    """Create and configure the MCP Server with tools, resources, and prompts."""
    server = Server("ticket-management-server")

    # --- Tools ---

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        """Return all available tool definitions."""
        return TOOL_DEFINITIONS

    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[TextContent]:
        """Route tool calls to the appropriate handler."""
        logger.info(f"Tool called: {name} with args: {arguments}")

        try:
            if name == "list_tickets":
                result = await handle_list_tickets(
                    ticket_service,
                    status=arguments.get("status"),
                    priority=arguments.get("priority"),
                    category=arguments.get("category"),
                    assigned_to=arguments.get("assigned_to"),
                )
            elif name == "get_ticket":
                result = await handle_get_ticket(
                    ticket_service,
                    ticket_id=arguments.get("ticket_id", ""),
                )
            elif name == "create_ticket":
                result = await handle_create_ticket(
                    ticket_service,
                    title=arguments.get("title", ""),
                    description=arguments.get("description", ""),
                    created_by=arguments.get("created_by", ""),
                    priority=arguments.get("priority", "medium"),
                    category=arguments.get("category", "other"),
                )
            elif name == "add_comment":
                result = await handle_add_comment(
                    ticket_service,
                    ticket_id=arguments.get("ticket_id", ""),
                    author=arguments.get("author", ""),
                    content=arguments.get("content", ""),
                )
            elif name == "search_kb":
                result = await handle_search_kb(
                    kb_service,
                    query=arguments.get("query", ""),
                    category=arguments.get("category"),
                    limit=arguments.get("limit", 5),
                )
            elif name == "update_ticket_status":
                result = await handle_update_ticket_status(
                    ticket_service,
                    ticket_id=arguments.get("ticket_id", ""),
                    status=arguments.get("status", ""),
                )
            elif name == "resolve_ticket":
                result = await handle_resolve_ticket(
                    ticket_service,
                    ticket_id=arguments.get("ticket_id", ""),
                )
            elif name == "assign_ticket":
                result = await handle_assign_ticket(
                    ticket_service,
                    ticket_id=arguments.get("ticket_id", ""),
                    assigned_to=arguments.get("assigned_to", ""),
                    assigned_by=arguments.get("assigned_by", "system"),
                )
            elif name == "get_ticket_stats":
                result = await handle_get_ticket_stats(ticket_service)
            elif name == "find_similar_tickets":
                result = await handle_find_similar_tickets(
                    ticket_service,
                    query=arguments.get("query", ""),
                    open_only=bool(arguments.get("open_only", False)),
                    limit=int(arguments.get("limit", 3)),
                )
            elif name == "auto_triage_ticket":
                result = await handle_auto_triage_ticket(
                    ticket_service,
                    kb_service,
                    ticket_id=arguments.get("ticket_id", ""),
                    apply=bool(arguments.get("apply", False)),
                )
            elif name == "promote_ticket_to_kb":
                result = await handle_promote_ticket_to_kb(
                    ticket_service,
                    kb_service,
                    ticket_id=arguments.get("ticket_id", ""),
                    title=arguments.get("title"),
                    category=arguments.get("category"),
                    tags=arguments.get("tags"),
                    promoted_by=arguments.get("promoted_by", "system"),
                )
            else:
                result = json.dumps(
                    {"error": f"Unknown tool: {name}", "error_code": "UNKNOWN_TOOL"}
                )

            return [TextContent(type="text", text=result)]

        except Exception as e:
            logger.exception(f"Unhandled error in tool {name}")
            error_msg = json.dumps({
                "error": "Internal server error",
                "error_code": "INTERNAL_ERROR",
                "details": str(e),
            })
            return [TextContent(type="text", text=error_msg)]

    # --- Resources & Templates ---

    @server.list_resources()
    async def list_resources() -> list[Resource]:
        """Expose static read-only support context resources."""
        return [
            Resource(
                uri="ticket://open/critical",
                name="Open Critical Tickets",
                description="Live list of all open critical-priority support tickets",
                mimeType="application/json",
            ),
            Resource(
                uri="stats://summary",
                name="Support Queue Summary",
                description="Aggregated ticket counts by status, priority, category, and resolution SLA metrics",
                mimeType="application/json",
            ),
            Resource(
                uri="kb://articles",
                name="Knowledge Base Index",
                description="Catalog of all available knowledge base articles",
                mimeType="application/json",
            ),
        ]

    @server.list_resource_templates()
    async def list_resource_templates() -> list[ResourceTemplate]:
        """Expose parameterized URI templates for individual tickets and KB articles."""
        return [
            ResourceTemplate(
                uriTemplate="ticket://{ticket_id}",
                name="Ticket Details",
                description="Full details, comments, and audit history for a specific ticket ID",
                mimeType="application/json",
            ),
            ResourceTemplate(
                uriTemplate="kb://{article_id}",
                name="Knowledge Base Article",
                description="Full un-truncated content of a specific knowledge base article",
                mimeType="application/json",
            ),
        ]

    @server.read_resource()
    async def read_resource(uri) -> list[ReadResourceContents]:
        """Read a static or templated MCP resource by URI."""
        uri_str = str(uri)

        if uri_str == "ticket://open/critical":
            res = await ticket_service.list_tickets(status="open", priority="critical")
            payload = json.dumps(res.model_dump(), indent=2, default=str)
            return [ReadResourceContents(content=payload, mime_type="application/json")]

        if uri_str == "stats://summary":
            stats = await ticket_service.get_ticket_stats()
            payload = json.dumps(stats.model_dump(), indent=2, default=str)
            return [ReadResourceContents(content=payload, mime_type="application/json")]

        if uri_str == "kb://articles":
            articles = await kb_service.list_articles()
            payload = json.dumps({"articles": articles, "total_count": len(articles)}, indent=2, default=str)
            return [ReadResourceContents(content=payload, mime_type="application/json")]

        if uri_str.startswith("ticket://"):
            ticket_id = uri_str.removeprefix("ticket://").strip("/")
            try:
                ticket = await ticket_service.get_ticket(ticket_id)
            except TicketNotFoundError as exc:
                raise ValueError(str(exc)) from exc
            payload = json.dumps({"ticket": ticket.model_dump()}, indent=2, default=str)
            return [ReadResourceContents(content=payload, mime_type="application/json")]

        if uri_str.startswith("kb://"):
            article_id = uri_str.removeprefix("kb://").strip("/")
            article = await kb_service.get_article(article_id)
            if article is None:
                raise ValueError(f"No KB article found with ID '{article_id}'")
            payload = json.dumps({"article": article}, indent=2, default=str)
            return [ReadResourceContents(content=payload, mime_type="application/json")]

        raise ValueError(f"Unknown resource URI: {uri_str}")

    # --- Prompts ---

    @server.list_prompts()
    async def list_prompts() -> list[Prompt]:
        """Expose reusable support workflow prompts."""
        return [
            Prompt(
                name="triage_ticket",
                description="Inspect a ticket, search the knowledge base, check for related tickets, and recommend priority/assignee.",
                arguments=[
                    PromptArgument(
                        name="ticket_id",
                        description="The ticket ID to triage (e.g., TKT-001)",
                        required=True,
                    )
                ],
            ),
            Prompt(
                name="daily_standup_brief",
                description="Generate a concise support queue standup report from live stats and open high/critical tickets.",
                arguments=[],
            ),
            Prompt(
                name="draft_customer_reply",
                description="Draft a helpful, polite customer response grounded in ticket history and matching KB articles.",
                arguments=[
                    PromptArgument(
                        name="ticket_id",
                        description="The ticket ID to draft a reply for",
                        required=True,
                    )
                ],
            ),
        ]

    @server.get_prompt()
    async def get_prompt(name: str, arguments: dict[str, str] | None) -> GetPromptResult:
        """Render a workflow prompt with optional live ticket context."""
        args = arguments or {}

        if name == "triage_ticket":
            ticket_id = args.get("ticket_id", "").strip()
            if not ticket_id:
                raise ValueError("Missing required prompt argument: ticket_id")
            text = (
                f"Please triage support ticket '{ticket_id}':\n"
                f"1. Call get_ticket(ticket_id='{ticket_id}') to inspect its description, comments, and history.\n"
                f"2. Call search_kb using key symptoms from the ticket to find relevant runbooks or guides.\n"
                f"3. Call list_tickets(status='open') to check for potential duplicates.\n"
                f"4. Recommend: (a) confirmed priority & category, (b) best team/owner via assign_ticket, "
                f"and (c) immediate next troubleshooting steps."
            )
            return GetPromptResult(
                description=f"Triage workflow for ticket {ticket_id}",
                messages=[PromptMessage(role="user", content=TextContent(type="text", text=text))],
            )

        if name == "daily_standup_brief":
            text = (
                "Generate today's support standup brief:\n"
                "1. Call get_ticket_stats() for overall queue health, unassigned count, and resolution metrics.\n"
                "2. Call list_tickets(status='open', priority='critical') and list_tickets(status='open', priority='high').\n"
                "3. Summarize: top blockers, unassigned tickets needing owners, and recommended priorities for today."
            )
            return GetPromptResult(
                description="Daily support standup summary workflow",
                messages=[PromptMessage(role="user", content=TextContent(type="text", text=text))],
            )

        if name == "draft_customer_reply":
            ticket_id = args.get("ticket_id", "").strip()
            if not ticket_id:
                raise ValueError("Missing required prompt argument: ticket_id")
            text = (
                f"Draft a clear, empathetic customer-facing reply for ticket '{ticket_id}':\n"
                f"1. Call get_ticket(ticket_id='{ticket_id}') to review the customer's question and prior comments.\n"
                f"2. Call search_kb to pull accurate step-by-step instructions if available.\n"
                f"3. Write a concise response ready to post via add_comment."
            )
            return GetPromptResult(
                description=f"Draft customer reply for ticket {ticket_id}",
                messages=[PromptMessage(role="user", content=TextContent(type="text", text=text))],
            )

        raise ValueError(f"Unknown prompt: {name}")

    return server


# ---------------------------------------------------------------------------
# Server Setup & Main
# ---------------------------------------------------------------------------


def _find_available_port(host: str, preferred_port: int, max_tries: int = 20) -> int:
    """Return preferred_port if bindable, otherwise the next available port."""
    for offset in range(max_tries):
        candidate = preferred_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, candidate))
                if offset > 0:
                    logger.warning(
                        f"Port {preferred_port} unavailable on {host}; switching to port {candidate}."
                    )
                return candidate
            except OSError:
                continue
    return preferred_port


class _MCPASGIHandler:
    """Callable ASGI wrapper so Starlette Route dispatches /mcp without 307 redirects."""

    def __init__(self, session_manager) -> None:
        self._session_manager = session_manager

    async def __call__(self, scope, receive, send) -> None:
        await self._session_manager.handle_request(scope, receive, send)


def build_streamable_http_app(
    ticket_service: TicketService,
    kb_service: KBService,
    json_response: bool = False,
):
    """Build a Starlette ASGI app serving MCP over Streamable HTTP at /mcp."""
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse, Response
    from starlette.routing import Route

    mcp_server = create_mcp_server(ticket_service, kb_service)
    session_manager = StreamableHTTPSessionManager(
        app=mcp_server,
        json_response=json_response,
    )
    mcp_handler = _MCPASGIHandler(session_manager)

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette):
        async with session_manager.run():
            yield

    async def root(_request):
        return JSONResponse({
            "name": "AI Ticket Management MCP Server",
            "status": "ok",
            "transport": "streamable-http",
            "endpoints": {
                "mcp": "/mcp",
                "health": "/health",
            },
            "capabilities": {
                "tools": len(TOOL_DEFINITIONS),
                "resources": 3,
                "resource_templates": 2,
                "prompts": 3,
            },
        })

    async def health(_request):
        return JSONResponse(
            {"status": "ok", "transport": "streamable-http", "tools": len(TOOL_DEFINITIONS)}
        )

    async def favicon(_request):
        return Response(status_code=204)

    return Starlette(
        routes=[
            Route("/", root, methods=["GET"]),
            Route("/health", health, methods=["GET"]),
            Route("/favicon.ico", favicon, methods=["GET"]),
            Route("/mcp", mcp_handler, methods=["GET", "POST", "DELETE"]),
            Route("/mcp/", mcp_handler, methods=["GET", "POST", "DELETE"]),
        ],
        lifespan=lifespan,
    )


async def run_server(
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Initialize the database, services, and start the MCP server."""
    db = DatabaseManager(Config.DATABASE_PATH)
    await db.initialize()

    # Seed with sample data if database is empty
    row = await db.fetch_one("SELECT COUNT(*) as cnt FROM tickets")
    if row and row["cnt"] == 0:
        logger.info("Database is empty — seeding with sample data...")
        counts = await seed_database(db)
        logger.info(f"Seeded: {counts}")

    ticket_service = TicketService(db)
    kb_service = KBService(db)

    try:
        if transport == "streamable-http":
            import uvicorn

            actual_port = _find_available_port(host, port)
            app = build_streamable_http_app(ticket_service, kb_service)
            logger.info(f"Starting MCP server (Streamable HTTP) on http://{host}:{actual_port}/mcp")
            config = uvicorn.Config(
                app, host=host, port=actual_port, log_level=Config.LOG_LEVEL.lower()
            )
            server_uv = uvicorn.Server(config)
            await server_uv.serve()
        else:
            server = create_mcp_server(ticket_service, kb_service)
            logger.info("Starting MCP server (stdio transport)...")
            async with stdio_server() as (read_stream, write_stream):
                await server.run(
                    read_stream,
                    write_stream,
                    server.create_initialization_options(),
                )
    finally:
        await db.close()


def main() -> None:
    """Entry point for the MCP server."""
    parser = argparse.ArgumentParser(description="AI Ticket Management MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP transport mode (default: stdio)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="HTTP host for streamable-http")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port for streamable-http")
    args, _ = parser.parse_known_args()

    try:
        asyncio.run(run_server(transport=args.transport, host=args.host, port=args.port))
    except KeyboardInterrupt:
        logger.info("Server stopped by user.")
    except Exception as e:
        logger.exception(f"Server failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
