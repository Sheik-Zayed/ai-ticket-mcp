# Demo Script — Walkthrough Guide

This guide provides a step-by-step script for demonstrating the AI-Powered Ticket Management MCP Server.

---

## Pre-Demo Setup

```bash
# Ensure dependencies are installed
pip install -r requirements.txt

# Configure .env with your API key
cp .env.example .env
# Edit .env with your GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY

# Seed the database
python scripts/seed_db.py
```

---

## Demo Flow (5-7 minutes)

### 1. Introduction (30 seconds)
- Explain the project: MCP Server for AI-powered ticket management
- Highlight: 12 tools, 5 resources/templates, 3 prompts, hybrid BM25 + semantic search, multi-turn ReAct agent, and Web Operations Dashboard

### 2. Show Architecture (1 minute)
- Open README.md and show the architecture diagram
- Explain the 4-layer architecture (Client/Web → MCP Server → Services → SQLite)
- Show the folder structure

### 3. Launch the Agent or Web Dashboard (30 seconds)
```bash
python scripts/run_demo.py
# Or launch the interactive Web Dashboard + /mcp HTTP endpoint:
python scripts/run_web.py
```

### 4. Demo Scenario 1: Search Knowledge Base (1 minute)
```
👤 You: How do I reset my password?
```
- Agent searches KB → finds Password Reset Guide → provides steps

### 5. Demo Scenario 2: Create a Ticket (1 minute)
```
👤 You: I'm getting a timeout error when uploading files larger than 50MB. Please create a ticket for this.
```
- Agent creates a new ticket with appropriate priority and category

### 6. Demo Scenario 3: List and Filter Tickets (1 minute)
```
👤 You: Show me all open high-priority bugs
```
- Agent lists filtered tickets in a readable format

### 7. Demo Scenario 4: Multi-Tool Chain (1 minute)
```
👤 You: Add a note to ticket TKT-001 saying the issue has been reproduced in staging. Also check if there's any KB article about server errors.
```
- Agent chains: get_ticket → add_comment → search_kb

### 8. Run Tests (30 seconds)
```bash
pytest tests/ -v --tb=short
```
- Show all tests passing

### 9. Wrap-up (30 seconds)
- Summarize: MCP authoring, tool design, agent loop, SQLite, testing
- Reference AI_USAGE.md for transparency

---

## Key Talking Points

- **MCP Protocol**: 12 tools, 5 resources/templates, and 3 prompts over `stdio` or `streamable-http`
- **Hybrid Search**: SQLite FTS5 BM25 + semantic vectors fused with Reciprocal Rank Fusion (RRF)
- **AI Lifecycle**: Duplicate detection, `auto_triage_ticket`, `promote_ticket_to_kb`, and `ticket_history` audit trail
- **Error Handling**: Graceful error responses that the LLM can reason about
- **Clean Architecture**: Layered design makes each component testable independently
