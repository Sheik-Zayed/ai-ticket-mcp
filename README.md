# 🎫 AI-Powered Ticket Management MCP Server

> An MCP (Model Context Protocol) server that enables AI agents to manage support tickets, inspect audit trails, read live queue resources, and search a knowledge base—built with Python and SQLite.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/Sheik-Zayed/ai-ticket-mcp/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Features](#-features)
- [Quick Start](#-quick-start)
- [MCP Capabilities Reference](#-mcp-capabilities-reference)
- [Claude Desktop / MCP Host Setup](#-claude-desktop--mcp-host-setup)
- [Agent Loop Demo](#-agent-loop-demo)
- [Project Structure](#-project-structure)
- [Database Schema](#-database-schema)
- [Testing & Linting](#-testing--linting)
- [Sample Data](#-sample-data)
- [AI Usage Disclosure](#-ai-usage-disclosure)
- [License](#-license)

---

## 🔍 Overview

This project implements a full-featured **MCP Server** (`stdio` transport) backed by async SQLite (`aiosqlite` + FTS5) and paired with a multi-turn **ReAct AI Agent** supporting **Gemini**, **OpenAI**, and **Anthropic**.

| Concept | Implementation |
|---|---|
| **MCP Tools** | 12 tools covering ticket CRUD, comments, assignment, lifecycle, stats, hybrid KB search, duplicate detection, auto-triage, and KB promotion |
| **MCP Transports** | `stdio` (local subprocess/Claude Desktop) and `streamable-http` (`/mcp` remote endpoint) |
| **MCP Resources** | 3 static URIs + 2 dynamic URI templates (`ticket://{id}`, `kb://{id}`) |
| **MCP Prompts** | 3 reusable workflow prompts (`triage_ticket`, `daily_standup_brief`, `draft_customer_reply`) |
| **Agent & Web UI** | Multi-turn ReAct agent (Gemini/OpenAI/Anthropic) + Starlette Operations Dashboard |
| **Hybrid AI Search** | SQLite FTS5 weighted BM25 + 256-dim semantic vectors fused via Reciprocal Rank Fusion (RRF) |

---

## 🏗️ Architecture

```
┌───────────────────────────────────────────────────────────────────┐
│                         Client Layer                              │
│  ┌──────────┐    ┌─────────────────────┐    ┌──────────────────┐  │
│  │ Human    │───>│ AI Agent Client     │<──>│ LLM API          │  │
│  │ User     │    │ (Multi-turn ReAct)  │    │ (Gemini/OpenAI/  │  │
│  └──────────┘    └──────────┬──────────┘    │  Anthropic)      │  │
│                             │               └──────────────────┘  │
│                             │ stdio (JSON-RPC 2.0)                │
├─────────────────────────────┼─────────────────────────────────────┤
│                       MCP Server Layer                            │
│  ┌──────────────────────────┴──────────────────────────────────┐  │
│  │   9 Tools   │   5 Resources & Templates   │   3 Prompts     │  │
│  └──────┬──────────────────────┬───────────────────────────────┘  │
├─────────┼──────────────────────┼──────────────────────────────────┤
│         ▼   Service Layer      ▼                                  │
│  ┌───────────────────────┐  ┌──────────────────────────────────┐  │
│  │ TicketService         │  │ KBService                        │  │
│  │ (CRUD, Audit, Stats)  │  │ (FTS5 Weighted BM25 + Fallback)  │  │
│  └──────────┬────────────┘  └────────────────┬─────────────────┘  │
├─────────────┼────────────────────────────────┼────────────────────┤
│             ▼         Data Layer             ▼                    │
│  ┌─────────────────────────────────────────────────────────────┐  │
│  │           DatabaseManager (aiosqlite + WAL + FTS5)          │  │
│  │     tickets  |  comments  |  ticket_history  |  kb_articles │  │
│  └─────────────────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────┘
```

---

## ✨ Features

- **12 MCP Tools** including semantic duplicate detection (`find_similar_tickets`), `auto_triage_ticket`, and `promote_ticket_to_kb`
- **5 MCP Resources & Templates** + **3 MCP Prompts** implementing the full MCP capability surface
- **Hybrid Search (BM25 + Embeddings via RRF)** combining SQLite FTS5 keyword relevance with dense semantic vectors
- **Dual Transport** — `stdio` for local agents/Claude Desktop plus `streamable-http` (`/mcp`) for remote clients
- **Interactive Web Dashboard** (`scripts/run_web.py`) with live queue KPIs, duplicate warnings, hybrid KB search, and an embedded AI assistant
- **Immutable Audit Trail** (`ticket_history`) recording creations, assignments, status changes, auto-triage, KB promotions, and comments
- **Multi-Turn ReAct Agent** with conversation memory (`/clear` to reset) across **Gemini**, **OpenAI**, and **Anthropic**
- **Standalone CLI Client** (`client.py`) for direct non-LLM testing of all tools
- **CI Ready** with GitHub Actions (`pytest` + coverage + `ruff`) and a ready-to-use `claude_desktop_config.example.json`

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- An API key for Gemini, OpenAI, or Anthropic (for the AI Agent mode; `client.py` and the MCP server itself run without any API key)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/Sheik-Zayed/ai-ticket-mcp.git
cd ai-ticket-mcp

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env and add your API key
```

### Run the Demo

```bash
# Option 1: One-command AI Agent demo (seeds DB if empty + launches ReAct agent)
python scripts/run_demo.py

# Option 2: Web Operations Dashboard + Streamable HTTP MCP (/mcp)
python scripts/run_web.py

# Option 3: Streamable HTTP MCP Server only
python -m src.server.mcp_server --transport streamable-http --port 8000

# Option 4: Standalone menu-driven MCP client (no LLM required)
python client.py

# Option 5: Seed/reset database manually
python scripts/seed_db.py
```

---

## 🔧 MCP Capabilities Reference

### Tools (12)

| Tool | Description | Required Args | Optional Args |
|---|---|---|---|
| `list_tickets` | List/filter support tickets | — | `status`, `priority`, `category`, `assigned_to` |
| `get_ticket` | Get ticket details, comments & audit history | `ticket_id` | — |
| `create_ticket` | Create ticket + check potential duplicates | `title`, `description`, `created_by` | `priority`, `category` |
| `add_comment` | Add comment to a ticket | `ticket_id`, `author`, `content` | — |
| `search_kb` | Hybrid BM25 + semantic KB search | `query` | `category`, `limit` |
| `update_ticket_status` | Update a ticket's status | `ticket_id`, `status` | — |
| `resolve_ticket` | Resolve ticket & record `resolved_at` | `ticket_id` | — |
| `assign_ticket` | Assign/reassign ticket to a team or user | `ticket_id`, `assigned_to` | `assigned_by` |
| `get_ticket_stats` | Aggregated queue metrics & avg resolution time | — | — |
| `find_similar_tickets` | Semantic duplicate/related ticket search | `query` | `open_only`, `limit` |
| `auto_triage_ticket` | Auto-classify priority, category & assignee | `ticket_id` | `apply` |
| `promote_ticket_to_kb` | Distill ticket + comments into a KB article | `ticket_id` | `title`, `category`, `tags`, `promoted_by` |

### Resources & Templates (5)

- `ticket://open/critical` — Open critical tickets JSON
- `stats://summary` — Live support queue statistics JSON
- `kb://articles` — Knowledge base article catalog JSON
- `ticket://{ticket_id}` — Full ticket with comments and audit history
- `kb://{article_id}` — Full un-truncated KB article

### Prompts (3)

- `triage_ticket(ticket_id)` — Guided ticket triage, KB lookup, duplicate check, and assignment
- `daily_standup_brief` — Queue health and critical/high-priority blocker summary
- `draft_customer_reply(ticket_id)` — KB-grounded customer response drafting

See [docs/api_contracts.md](docs/api_contracts.md) for full JSON schemas and error codes.

---

## 🖥️ Claude Desktop / MCP Host Setup

Copy [claude_desktop_config.example.json](claude_desktop_config.example.json) into your MCP host config and set `cwd` to your local clone path (or point `command` to your `venv` Python binary).

---

## 🤖 Agent Loop Demo

The agent client uses a multi-turn **ReAct pattern** (Reasoning + Acting) with persistent conversation memory within a session (type `/clear` to reset):

```
👤 You: Show me all open high-priority tickets
🤖 Assistant: [Calls list_tickets] → Lists matching tickets...

👤 You: Assign the first one to backend-team and check the queue stats
🤖 Assistant: [Remembers ticket ID from previous turn → calls assign_ticket + get_ticket_stats]
```

---

## 📁 Project Structure

```
ai-ticket-mcp/
├── .github/workflows/ci.yml           # GitHub Actions CI (ruff + pytest)
├── src/
│   ├── server/
│   │   ├── mcp_server.py              # MCP Server (9 tools, 5 resources, 3 prompts)
│   │   └── tools/                     # Tool handler functions
│   ├── services/
│   │   ├── ticket_service.py          # Ticket CRUD, lifecycle, audit history, stats
│   │   └── kb_service.py              # FTS5 weighted BM25 search + LIKE fallback
│   ├── database/
│   │   ├── database.py                # Async SQLite + WAL + FTS5 triggers
│   │   ├── models.py                  # Pydantic v2 schemas
│   │   └── seed.py                    # Sample data loader
│   ├── client/
│   │   └── agent_client.py            # Multi-turn ReAct agent (Gemini/OpenAI/Anthropic)
│   └── config.py                      # Environment configuration
├── data/                              # Sample JSON seed data
├── sample_data/                       # Reproducible MCP tool input/output examples
├── scripts/                           # seed_db.py and run_demo.py
├── tests/                             # Unit, integration, server, and agent tests
├── client.py                          # Standalone non-LLM MCP CLI client
└── claude_desktop_config.example.json # Ready-to-use MCP host configuration
```

---

## 🗄️ Database Schema

- **`tickets`** — Core ticket records (`status`, `priority`, `category`, `assigned_to`, timestamps including `resolved_at`)
- **`comments`** — Ticket replies (`ON DELETE CASCADE`)
- **`ticket_history`** — Immutable audit trail (`created`, `status_changed`, `assigned`, `resolved`, `comment_added`)
- **`kb_articles` & `kb_articles_fts`** — Knowledge base articles kept in sync via SQLite `INSERT`/`UPDATE`/`DELETE` triggers

---

## 🧪 Testing & Linting

```bash
# Run full test suite with coverage
pytest tests/ -v --cov=src --cov-report=term-missing

# Lint code
ruff check src tests client.py scripts
```

---

## 📊 Sample Data

Includes **8 tickets**, **7 comments**, and **8 KB articles** in `data/`, plus static JSON input/output examples in `sample_data/`.

---

## 🤖 AI Usage Disclosure

See [AI_USAGE.md](AI_USAGE.md) for a transparent disclosure of how AI tools were used during development.

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
