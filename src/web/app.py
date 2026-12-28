"""
Web Dashboard & API Server for AI Ticket Management MCP.

Serves an interactive dark-mode support operations dashboard alongside REST APIs,
an embedded ReAct AI chat endpoint, and the MCP Streamable HTTP endpoint at /mcp.

Usage:
    python scripts/run_web.py
    python -m src.web.app
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import socket
import sys
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route

from src.client.agent_client import LLMClient, SYSTEM_PROMPT
from src.config import Config, setup_logging
from src.database.database import DatabaseManager
from src.database.models import CommentCreate, TicketCreate
from src.database.seed import seed_database
from src.server.mcp_server import TOOL_DEFINITIONS, create_mcp_server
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
from src.services.ticket_service import TicketNotFoundError, TicketService, ValidationError

logger = setup_logging()

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


async def _dispatch_tool_inprocess(
    ticket_service: TicketService,
    kb_service: KBService,
    name: str,
    arguments: dict[str, Any],
) -> str:
    """Execute an MCP tool handler directly in-process for the Web AI chat."""
    if name == "list_tickets":
        return await handle_list_tickets(
            ticket_service,
            status=arguments.get("status"),
            priority=arguments.get("priority"),
            category=arguments.get("category"),
            assigned_to=arguments.get("assigned_to"),
        )
    if name == "get_ticket":
        return await handle_get_ticket(ticket_service, ticket_id=arguments.get("ticket_id", ""))
    if name == "create_ticket":
        return await handle_create_ticket(
            ticket_service,
            title=arguments.get("title", ""),
            description=arguments.get("description", ""),
            created_by=arguments.get("created_by", "web-user"),
            priority=arguments.get("priority", "medium"),
            category=arguments.get("category", "other"),
        )
    if name == "add_comment":
        return await handle_add_comment(
            ticket_service,
            ticket_id=arguments.get("ticket_id", ""),
            author=arguments.get("author", "web-agent"),
            content=arguments.get("content", ""),
        )
    if name == "search_kb":
        return await handle_search_kb(
            kb_service,
            query=arguments.get("query", ""),
            category=arguments.get("category"),
            limit=int(arguments.get("limit", 5)),
        )
    if name == "update_ticket_status":
        return await handle_update_ticket_status(
            ticket_service,
            ticket_id=arguments.get("ticket_id", ""),
            status=arguments.get("status", ""),
        )
    if name == "resolve_ticket":
        return await handle_resolve_ticket(ticket_service, ticket_id=arguments.get("ticket_id", ""))
    if name == "assign_ticket":
        return await handle_assign_ticket(
            ticket_service,
            ticket_id=arguments.get("ticket_id", ""),
            assigned_to=arguments.get("assigned_to", ""),
            assigned_by=arguments.get("assigned_by", "web-agent"),
        )
    if name == "get_ticket_stats":
        return await handle_get_ticket_stats(ticket_service)
    if name == "find_similar_tickets":
        return await handle_find_similar_tickets(
            ticket_service,
            query=arguments.get("query", ""),
            open_only=bool(arguments.get("open_only", False)),
            limit=int(arguments.get("limit", 3)),
        )
    if name == "auto_triage_ticket":
        return await handle_auto_triage_ticket(
            ticket_service,
            kb_service,
            ticket_id=arguments.get("ticket_id", ""),
            apply=bool(arguments.get("apply", False)),
        )
    if name == "promote_ticket_to_kb":
        return await handle_promote_ticket_to_kb(
            ticket_service,
            kb_service,
            ticket_id=arguments.get("ticket_id", ""),
            title=arguments.get("title"),
            category=arguments.get("category"),
            tags=arguments.get("tags"),
            promoted_by=arguments.get("promoted_by", "web-agent"),
        )
    return json.dumps({"error": f"Unknown tool: {name}", "error_code": "UNKNOWN_TOOL"})


def create_web_app(
    ticket_service: Optional[TicketService] = None,
    kb_service: Optional[KBService] = None,
    db_path: Optional[str] = None,
) -> Starlette:
    """Create the Starlette web dashboard + REST + Streamable HTTP MCP application."""
    owns_db = ticket_service is None or kb_service is None
    db_holder: dict[str, Any] = {
        "db": None,
        "ticket_service": ticket_service,
        "kb_service": kb_service,
    }

    # Pre-create MCP server if services were injected (useful in tests)
    mcp_holder: dict[str, Any] = {"manager": None}
    if not owns_db:
        mcp_srv = create_mcp_server(ticket_service, kb_service)  # type: ignore[arg-type]
        mcp_holder["manager"] = StreamableHTTPSessionManager(app=mcp_srv)

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette):
        if owns_db:
            db = DatabaseManager(db_path or Config.DATABASE_PATH)
            await db.initialize()
            row = await db.fetch_one("SELECT COUNT(*) as cnt FROM tickets")
            if row and row["cnt"] == 0:
                await seed_database(db)
            db_holder["db"] = db
            db_holder["ticket_service"] = TicketService(db)
            db_holder["kb_service"] = KBService(db)
            mcp_srv = create_mcp_server(db_holder["ticket_service"], db_holder["kb_service"])
            mcp_holder["manager"] = StreamableHTTPSessionManager(app=mcp_srv)

        try:
            async with mcp_holder["manager"].run():
                yield
        finally:
            if owns_db and db_holder["db"] is not None:
                await db_holder["db"].close()

    def _ts() -> TicketService:
        return db_holder["ticket_service"]

    def _kbs() -> KBService:
        return db_holder["kb_service"]

    async def index(_request: Request) -> HTMLResponse:
        if STATIC_INDEX.exists():
            return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>AI Ticket Management MCP Dashboard</h1>")

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "tools": len(TOOL_DEFINITIONS)})

    async def api_stats(_request: Request) -> JSONResponse:
        stats = await _ts().get_ticket_stats()
        return JSONResponse(stats.model_dump())

    async def api_list_tickets(request: Request) -> JSONResponse:
        qp = request.query_params
        try:
            res = await _ts().list_tickets(
                status=qp.get("status") or None,
                priority=qp.get("priority") or None,
                category=qp.get("category") or None,
                assigned_to=qp.get("assigned_to") or None,
            )
            return JSONResponse(res.model_dump())
        except ValidationError as e:
            return JSONResponse({"error": str(e), "error_code": e.error_code}, status_code=400)

    async def api_similar_tickets(request: Request) -> JSONResponse:
        q = request.query_params.get("q", "").strip()
        if not q:
            return JSONResponse({"similar_tickets": [], "total_matches": 0})
        matches = await _ts().find_similar_tickets(q, open_only=True, threshold=0.22, limit=3)
        return JSONResponse({
            "similar_tickets": [m.model_dump() for m in matches],
            "total_matches": len(matches),
        })

    async def api_create_ticket(request: Request) -> JSONResponse:
        body = await request.json()
        try:
            data = TicketCreate(
                title=body.get("title", ""),
                description=body.get("description", ""),
                priority=body.get("priority", "medium"),
                category=body.get("category", "other"),
                created_by=body.get("created_by", "web-user"),
            )
            ticket = await _ts().create_ticket(data)
            similar = await _ts().find_similar_tickets(
                f"{data.title} {data.description}",
                exclude_ticket_id=ticket.id,
                open_only=True,
                threshold=0.35,
                limit=3,
            )
            return JSONResponse(
                {
                    "ticket": ticket.model_dump(),
                    "potential_duplicates": [m.model_dump() for m in similar],
                    "message": "Ticket created successfully",
                },
                status_code=201,
            )
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    async def api_get_ticket(request: Request) -> JSONResponse:
        ticket_id = request.path_params["ticket_id"]
        try:
            ticket = await _ts().get_ticket(ticket_id)
            return JSONResponse({"ticket": ticket.model_dump()})
        except TicketNotFoundError as e:
            return JSONResponse({"error": str(e), "error_code": e.error_code}, status_code=404)

    async def api_add_comment(request: Request) -> JSONResponse:
        ticket_id = request.path_params["ticket_id"]
        body = await request.json()
        try:
            comment = await _ts().add_comment(
                CommentCreate(
                    ticket_id=ticket_id,
                    author=body.get("author", "support-agent"),
                    content=body.get("content", ""),
                )
            )
            return JSONResponse({"comment": comment.model_dump()})
        except TicketNotFoundError as e:
            return JSONResponse({"error": str(e), "error_code": e.error_code}, status_code=404)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    async def api_update_status(request: Request) -> JSONResponse:
        ticket_id = request.path_params["ticket_id"]
        body = await request.json()
        try:
            res = await _ts().update_ticket_status(ticket_id, body.get("status", ""), changed_by="web-ui")
            return JSONResponse(res)
        except TicketNotFoundError as e:
            return JSONResponse({"error": str(e), "error_code": e.error_code}, status_code=404)
        except ValidationError as e:
            return JSONResponse({"error": str(e), "error_code": e.error_code}, status_code=400)

    async def api_assign_ticket(request: Request) -> JSONResponse:
        ticket_id = request.path_params["ticket_id"]
        body = await request.json()
        try:
            res = await _ts().assign_ticket(
                ticket_id, body.get("assigned_to", ""), assigned_by=body.get("assigned_by", "web-ui")
            )
            return JSONResponse(res)
        except TicketNotFoundError as e:
            return JSONResponse({"error": str(e), "error_code": e.error_code}, status_code=404)
        except ValidationError as e:
            return JSONResponse({"error": str(e), "error_code": e.error_code}, status_code=400)

    async def api_resolve_ticket(request: Request) -> JSONResponse:
        ticket_id = request.path_params["ticket_id"]
        try:
            res = await _ts().resolve_ticket(ticket_id, resolved_by="web-ui")
            return JSONResponse(res)
        except TicketNotFoundError as e:
            return JSONResponse({"error": str(e), "error_code": e.error_code}, status_code=404)
        except ValidationError as e:
            return JSONResponse({"error": str(e), "error_code": e.error_code}, status_code=400)

    async def api_auto_triage(request: Request) -> JSONResponse:
        ticket_id = request.path_params["ticket_id"]
        body = await request.json() if await request.body() else {}
        try:
            res = await _ts().auto_triage_ticket(
                ticket_id, kb_service=_kbs(), apply=bool(body.get("apply", True))
            )
            return JSONResponse(res.model_dump())
        except TicketNotFoundError as e:
            return JSONResponse({"error": str(e), "error_code": e.error_code}, status_code=404)

    async def api_promote_kb(request: Request) -> JSONResponse:
        ticket_id = request.path_params["ticket_id"]
        body = await request.json() if await request.body() else {}
        try:
            res = await _ts().promote_ticket_to_kb(
                ticket_id=ticket_id,
                kb_service=_kbs(),
                title=body.get("title"),
                category=body.get("category"),
                tags=body.get("tags"),
                promoted_by="web-ui",
            )
            return JSONResponse(res)
        except TicketNotFoundError as e:
            return JSONResponse({"error": str(e), "error_code": e.error_code}, status_code=404)

    async def api_kb_search(request: Request) -> JSONResponse:
        q = request.query_params.get("q", "").strip()
        category = request.query_params.get("category") or None
        if not q:
            articles = await _kbs().list_articles(category=category)
            return JSONResponse({"articles": articles, "results": [], "total_results": len(articles)})
        res = await _kbs().search(q, category=category, limit=8)
        return JSONResponse(res.model_dump())

    async def api_kb_get(request: Request) -> JSONResponse:
        article = await _kbs().get_article(request.path_params["article_id"])
        if article is None:
            return JSONResponse({"error": "KB article not found"}, status_code=404)
        return JSONResponse({"article": article})

    async def api_chat(request: Request) -> JSONResponse:
        body = await request.json()
        user_message = (body.get("message") or "").strip()
        if not user_message:
            return JSONResponse({"error": "Message cannot be empty"}, status_code=400)

        issues = Config.validate()
        if issues:
            msg = (
                f"LLM is not configured ({'; '.join(issues)}). "
                "Use the Tickets or KB tabs directly!"
            )
            return JSONResponse({"reply": msg})

        llm = LLMClient()
        llm.initialize()
        tools = [
            {"name": t.name, "description": t.description, "inputSchema": t.inputSchema}
            for t in TOOL_DEFINITIONS
        ]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]
        tool_trace: list[dict[str, Any]] = []

        for _ in range(Config.MAX_AGENT_ITERATIONS):
            response = await asyncio.to_thread(llm.chat, messages, tools)
            tool_calls = response.get("tool_calls", [])
            if not tool_calls:
                return JSONResponse({"reply": response.get("content", ""), "tool_calls": tool_trace})

            if Config.LLM_PROVIDER in ("openai", "gemini"):
                formatted_calls = []
                for tc in tool_calls:
                    item: dict[str, Any] = {
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"])},
                    }
                    if "extra_content" in tc:
                        item["extra_content"] = tc["extra_content"]
                    formatted_calls.append(item)
                messages.append({
                    "role": "assistant",
                    "content": response.get("content") or None,
                    "tool_calls": formatted_calls,
                })
            else:
                blocks = []
                if response.get("content"):
                    blocks.append({"type": "text", "text": response["content"]})
                for tc in tool_calls:
                    blocks.append({
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["name"],
                        "input": tc["arguments"],
                    })
                messages.append({"role": "assistant", "content": blocks})

            for tc in tool_calls:
                tool_trace.append({"name": tc["name"], "arguments": tc["arguments"]})
                result_text = await _dispatch_tool_inprocess(_ts(), _kbs(), tc["name"], tc["arguments"])
                if Config.LLM_PROVIDER in ("openai", "gemini"):
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result_text})
                else:
                    messages.append({
                        "role": "user",
                        "content": [{
                            "type": "tool_result",
                            "tool_use_id": tc["id"],
                            "content": result_text,
                        }],
                    })

        return JSONResponse({"reply": "Reached maximum reasoning iterations.", "tool_calls": tool_trace})

    class _MCPASGIHandler:
        async def __call__(self, scope, receive, send) -> None:
            await mcp_holder["manager"].handle_request(scope, receive, send)

    async def favicon(_request: Request) -> Response:
        return Response(status_code=204)

    mcp_handler = _MCPASGIHandler()

    routes = [
        Route("/", index, methods=["GET"]),
        Route("/favicon.ico", favicon, methods=["GET"]),
        Route("/api/health", health, methods=["GET"]),
        Route("/api/stats", api_stats, methods=["GET"]),
        Route("/api/tickets/similar", api_similar_tickets, methods=["GET"]),
        Route("/api/tickets", api_list_tickets, methods=["GET"]),
        Route("/api/tickets", api_create_ticket, methods=["POST"]),
        Route("/api/tickets/{ticket_id}", api_get_ticket, methods=["GET"]),
        Route("/api/tickets/{ticket_id}/comments", api_add_comment, methods=["POST"]),
        Route("/api/tickets/{ticket_id}/status", api_update_status, methods=["POST"]),
        Route("/api/tickets/{ticket_id}/assign", api_assign_ticket, methods=["POST"]),
        Route("/api/tickets/{ticket_id}/resolve", api_resolve_ticket, methods=["POST"]),
        Route("/api/tickets/{ticket_id}/triage", api_auto_triage, methods=["POST"]),
        Route("/api/tickets/{ticket_id}/promote-kb", api_promote_kb, methods=["POST"]),
        Route("/api/kb/search", api_kb_search, methods=["GET"]),
        Route("/api/kb/{article_id}", api_kb_get, methods=["GET"]),
        Route("/api/chat", api_chat, methods=["POST"]),
        Route("/mcp", mcp_handler, methods=["GET", "POST", "DELETE"]),
        Route("/mcp/", mcp_handler, methods=["GET", "POST", "DELETE"]),
    ]

    return Starlette(routes=routes, lifespan=lifespan)


def _find_available_port(host: str, preferred_port: int, max_tries: int = 20) -> int:
    """Return preferred_port if bindable, otherwise pick the next free port."""
    for offset in range(max_tries):
        candidate = preferred_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, candidate))
                if offset > 0:
                    logger.warning(
                        f"Port {preferred_port} unavailable on {host}; using port {candidate} instead."
                    )
                return candidate
            except OSError:
                continue
    return preferred_port


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="AI Ticket Management Web Dashboard")
    parser.add_argument("--host", default=Config.WEB_HOST, help="Bind host (default from WEB_HOST)")
    parser.add_argument(
        "--port", type=int, default=Config.WEB_PORT, help="Bind port (default from WEB_PORT)"
    )
    args, _ = parser.parse_known_args()

    actual_port = _find_available_port(args.host, args.port)
    app = create_web_app()
    logger.info(f"Starting AI Ticket Web Dashboard at http://{args.host}:{actual_port}")
    uvicorn.run(app, host=args.host, port=actual_port, log_level=Config.LOG_LEVEL.lower())


if __name__ == "__main__":
    main()
