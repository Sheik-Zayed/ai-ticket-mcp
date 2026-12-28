# 🧠 Key Prompts Used During Development

This document serves as a one-page notes file containing the most important prompts used with the AI assistant during the development of the AI-Powered Ticket Management MCP Server. It demonstrates the "prompt engineering" process that guided the project from concept to completion.

---

## Phase 1: Database & Schema Design
> "I want to build an AI-powered ticket management system using SQLite. Create a robust database schema with tables for `tickets`, `comments`, and `kb_articles`. The `kb_articles` table needs to support full-text search (FTS5) so the AI can look up solutions. Include constraints and standard columns like created_at. Write the Python code to initialize this using `aiosqlite`."

## Phase 2: Core MCP Server & Tools
> "Create a Python MCP server using the official SDK. I need 5 tools exposed: `list_tickets`, `get_ticket`, `create_ticket`, `add_comment`, and `search_kb`. Define strict JSON Schemas for the tool inputs. Implement the execution handlers for each tool so they securely query the SQLite database we just built."

## Phase 3: The ReAct Agent Loop
> "Write a custom Python client (`agent_client.py`) that connects to our MCP server as a subprocess using stdio. Implement a ReAct (Reasoning + Acting) loop where an LLM (OpenAI/Anthropic) can receive a user's natural language request, decide which MCP tools to call, execute them, and synthesize a final answer."

## Phase 4: Lifecycle Enhancements
> "The current server lacks full lifecycle management. Please implement two new tools: `update_ticket_status` (allowing open, in_progress, resolved, closed) and `resolve_ticket` (which auto-resolves and injects a `resolved_at` timestamp). Update the Pydantic models, SQLite schema via ALTER TABLE, and add Pytest test cases for the new logic."

## Phase 5: Demo & Client Consumption
> "Create a standalone `client.py` script that demonstrates consuming the MCP server natively without an LLM. It should launch the server, discover tools, create a ticket, list tickets, add a comment, and search the KB, printing the formatted JSON results sequentially for hackathon judging."

## Phase 6: Documentation & Sample Data
> "Generate a `sample_data/` directory. Inside, create `inputs/` and `outputs/` folders containing realistic JSON examples for all our tools to show judges exactly what the MCP server receives and returns. Also, create a comprehensive README and AI_USAGE.md detailing how this project was built."

---

### 💡 Tips for Reusing These Prompts
* **Context is Key:** Always provide the AI with the existing project structure before asking it to add new features (like in Phase 4).
* **Strict Constraints:** Notice how the prompts specify exact technologies (`aiosqlite`, `FTS5`, `stdio`) and expected outputs (strict JSON schemas) to prevent the AI from hallucinating unsupported libraries.
