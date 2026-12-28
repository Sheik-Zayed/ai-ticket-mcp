"""
Tests for Tier 2 features:
- EmbeddingService local semantic vectors & cosine similarity
- Hybrid KB Search (BM25 + Semantic RRF)
- Duplicate ticket detection (find_similar_tickets & create_ticket warning)
- Auto-triage classification & persistence
- Ticket-to-KB promotion
- Web Dashboard REST API & Streamable HTTP MCP ASGI app
"""

import json

import httpx
import pytest
import pytest_asyncio

from src.database.database import DatabaseManager
from src.database.models import TicketCreate
from src.database.seed import seed_database
from src.server.mcp_server import build_streamable_http_app
from src.server.tools.ticket_tools import (
    handle_auto_triage_ticket,
    handle_create_ticket,
    handle_find_similar_tickets,
    handle_promote_ticket_to_kb,
)
from src.services.embedding_service import EmbeddingService
from src.services.kb_service import KBService
from src.services.ticket_service import TicketService
from src.web.app import _find_available_port, create_web_app


@pytest_asyncio.fixture
async def tier2_services():
    """Seeded in-memory database with TicketService and KBService."""
    db = DatabaseManager(":memory:")
    await db.initialize()
    await seed_database(db)
    yield TicketService(db), KBService(db)
    await db.close()


class TestEmbeddingAndHybridSearch:
    """Verify semantic embeddings and hybrid BM25 + vector KB search."""

    def test_synonym_clustering_similarity(self):
        """Paraphrased support phrases should have stronger similarity than unrelated text."""
        v_login = EmbeddingService.embed_local("cannot sign in forgot credentials")
        v_kb = EmbeddingService.embed_local("Password Reset Guide login forgot password")
        v_unrelated = EmbeddingService.embed_local("Monthly PDF billing invoice pricing tiers")

        sim_related = EmbeddingService.cosine_similarity(v_login, v_kb)
        sim_unrelated = EmbeddingService.cosine_similarity(v_login, v_unrelated)
        assert sim_related > sim_unrelated
        assert sim_related > 0.25

    @pytest.mark.asyncio
    async def test_hybrid_search_finds_paraphrased_kb_article(self, tier2_services):
        """Paraphrased query should match relevant KB articles via hybrid RRF."""
        _, kb_svc = tier2_services
        res = await kb_svc.search("user cannot sign in with credentials", limit=3)

        assert res.total_results > 0
        top_ids = [r.id for r in res.results]
        assert "KB-001" in top_ids or "KB-002" in top_ids
        assert any(r.semantic_score > 0.0 for r in res.results)


class TestDuplicateDetectionAutoTriageAndPromotion:
    """Verify duplicate detection, auto-triage, and Ticket-to-KB promotion."""

    @pytest.mark.asyncio
    async def test_find_similar_and_duplicate_warning_on_create(self, tier2_services):
        """Creating a near-duplicate ticket should surface potential_duplicates."""
        ticket_svc, _ = tier2_services

        similar = await ticket_svc.find_similar_tickets(
            "Login page returning 500 internal server error", open_only=True
        )
        assert any(m.id == "TKT-001" for m in similar)

        created_json = await handle_create_ticket(
            ticket_svc,
            title="Login screen throws 500 error",
            description="Users get 500 internal server error on login after deployment",
            created_by="qa@example.com",
            priority="high",
            category="bug",
        )
        payload = json.loads(created_json)
        assert "potential_duplicates" in payload
        assert any(d["id"] == "TKT-001" for d in payload["potential_duplicates"])

    @pytest.mark.asyncio
    async def test_find_similar_tool_validation(self, tier2_services):
        """Blank query should return VALIDATION_ERROR."""
        ticket_svc, _ = tier2_services
        res = json.loads(await handle_find_similar_tickets(ticket_svc, query="   "))
        assert res["error_code"] == "VALIDATION_ERROR"

    @pytest.mark.asyncio
    async def test_auto_triage_suggest_and_apply(self, tier2_services):
        """Auto-triage should classify priority/category/assignee and persist when apply=True."""
        ticket_svc, kb_svc = tier2_services
        new_tkt = await ticket_svc.create_ticket(
            TicketCreate(
                title="Stripe payment webhook failing with 500 error",
                description="Production Stripe checkout webhooks are failing and breaking payments.",
                created_by="ops@example.com",
            )
        )

        res_json = await handle_auto_triage_ticket(
            ticket_svc, kb_svc, ticket_id=new_tkt.id, apply=True
        )
        res = json.loads(res_json)

        assert res["applied"] is True
        assert res["suggested_priority"] == "critical"
        assert res["suggested_category"] == "bug"
        assert res["suggested_assignee"] == "payments-team"

        updated = await ticket_svc.get_ticket(new_tkt.id)
        assert updated.priority == "critical"
        assert updated.assigned_to == "payments-team"
        assert any(h.action == "auto_triaged" for h in updated.history)

    @pytest.mark.asyncio
    async def test_promote_ticket_to_kb_makes_it_searchable(self, tier2_services):
        """Promoting a ticket should create a searchable KB article and log history."""
        ticket_svc, kb_svc = tier2_services
        res_json = await handle_promote_ticket_to_kb(
            ticket_svc, kb_svc, ticket_id="TKT-001", promoted_by="lead-sre"
        )
        res = json.loads(res_json)

        assert res["success"] is True
        article_id = res["article"]["id"]
        assert article_id.startswith("KB-")

        kb_search = await kb_svc.search("auth service connection pool 500")
        assert any(r.id == article_id for r in kb_search.results)

        updated_ticket = await ticket_svc.get_ticket("TKT-001")
        assert any(
            h.action == "promoted_to_kb" and h.new_value == article_id
            for h in updated_ticket.history
        )


class TestWebDashboardAndStreamableHTTP:
    """Verify Starlette Web Dashboard APIs and Streamable HTTP MCP ASGI app."""

    @pytest.mark.asyncio
    async def test_web_dashboard_endpoints(self, tier2_services):
        """REST API and HTML dashboard endpoints should work end-to-end."""
        ticket_svc, kb_svc = tier2_services
        app = create_web_app(ticket_service=ticket_svc, kb_service=kb_svc)

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                home = await client.get("/")
                assert home.status_code == 200
                assert "AI Ticket Management MCP" in home.text

                health = await client.get("/api/health")
                assert health.status_code == 200
                assert health.json()["tools"] == 12

                stats = await client.get("/api/stats")
                assert stats.status_code == 200
                assert stats.json()["total_tickets"] == 8

                similar = await client.get("/api/tickets/similar", params={"q": "login 500 error"})
                assert similar.status_code == 200
                assert similar.json()["total_matches"] >= 1

                created = await client.post(
                    "/api/tickets",
                    json={
                        "title": "Dashboard API test ticket",
                        "description": "Created via web dashboard API",
                        "priority": "medium",
                        "category": "question",
                        "created_by": "tester@example.com",
                    },
                )
                assert created.status_code == 201
                new_id = created.json()["ticket"]["id"]

                triaged = await client.post(f"/api/tickets/{new_id}/triage", json={"apply": True})
                assert triaged.status_code == 200
                assert triaged.json()["applied"] is True

                promoted = await client.post(f"/api/tickets/{new_id}/promote-kb", json={})
                assert promoted.status_code == 200
                assert promoted.json()["success"] is True

                kb_res = await client.get("/api/kb/search", params={"q": "password reset"})
                assert kb_res.status_code == 200
                assert kb_res.json()["total_results"] >= 1

    @pytest.mark.asyncio
    async def test_streamable_http_mcp_app_routes(self, tier2_services):
        """Streamable HTTP MCP server app should serve /, /health, and /favicon.ico cleanly."""
        ticket_svc, kb_svc = tier2_services
        http_app = build_streamable_http_app(ticket_svc, kb_svc)

        async with http_app.router.lifespan_context(http_app):
            transport = httpx.ASGITransport(app=http_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                root = await client.get("/")
                assert root.status_code == 200
                assert root.json()["endpoints"]["mcp"] == "/mcp"

                res = await client.get("/health")
                assert res.status_code == 200
                assert res.json()["transport"] == "streamable-http"
                assert res.json()["tools"] == 12

                fav = await client.get("/favicon.ico")
                assert fav.status_code == 204

    def test_find_available_port_skips_occupied_port(self):
        """Port helper should automatically advance when a port is already bound."""
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
            occupied.bind(("127.0.0.1", 0))
            busy_port = occupied.getsockname()[1]
            chosen = _find_available_port("127.0.0.1", busy_port, max_tries=10)
            assert chosen != busy_port
            assert busy_port < chosen < busy_port + 10
