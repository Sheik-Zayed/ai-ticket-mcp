# Architecture Reference

For a high-level visual overview and setup instructions, see [README.md](../README.md).
For tool, resource, and prompt schemas, see [api_contracts.md](api_contracts.md).

## Layered Architecture

1. **Client Layer (`src/client/`, `src/web/`, `client.py`)**
   - `agent_client.py`: Multi-turn ReAct agent supporting Gemini, OpenAI, and Anthropic, connecting over `stdio` via the MCP Python SDK.
   - `src/web/app.py`: Starlette Web Operations Dashboard + REST API + embedded AI Chat + Streamable HTTP `/mcp` mount.
   - `client.py`: Interactive menu-driven CLI client for direct MCP invocation without an LLM.
2. **MCP Protocol Layer (`src/server/`)**
   - `mcp_server.py`: Exposes **12 Tools**, **5 Resources/Templates**, and **3 Prompts** over `stdio` or `streamable-http`.
   - `tools/ticket_tools.py` & `tools/kb_tools.py`: Validate boundary arguments and serialize standardized JSON responses/errors.
3. **Service Layer (`src/services/`)**
   - `ticket_service.py`: Owns ticket lifecycle rules, status transitions, assignee tracking, audit logging (`ticket_history`), queue analytics (`get_ticket_stats`), semantic duplicate detection, auto-triage, and Ticket-to-KB promotion.
   - `kb_service.py`: Owns hybrid KB search combining SQLite FTS5 weighted BM25 + vector cosine similarity via Reciprocal Rank Fusion (RRF).
   - `embedding_service.py`: Deterministic 256-dim semantic embedder with synonym clustering and optional OpenAI/Gemini API embeddings.
4. **Data Layer (`src/database/`)**
   - `database.py`: Async `aiosqlite` manager with WAL mode, foreign keys, `CHECK` constraints, indexes, and FTS5 sync triggers.
   - `models.py`: Pydantic v2 domain and response models.
   - `seed.py`: Idempotent JSON sample-data seeder.

## Architecture Principles

1. **Clean Layered Architecture**: Client → MCP Protocol → Business Logic → Data Access
2. **Single Responsibility**: Each module owns one concern
3. **Fail-Fast Validation**: Pydantic + domain validation at tool/service boundaries
4. **Full Auditability**: Every ticket mutation writes an immutable entry to `ticket_history`
5. **Stateless Server**: No in-memory session state; all state persists in SQLite
