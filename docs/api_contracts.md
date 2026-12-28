# API Contracts — MCP Server Reference

This document details the **12 Tools**, **5 Resources/Templates**, and **3 Prompts** exposed by the MCP server.

---

## Transport

| Property | Value |
|---|---|
| **Transports** | `stdio` (default) or `streamable-http` (`/mcp`) |
| **Protocol** | JSON-RPC 2.0 (MCP specification) |
| **Encoding** | UTF-8 |

---

## Tools (12)

### 1. `list_tickets`
List support tickets with optional filtering.
- **Input:** `status` (`open|in_progress|resolved|closed`), `priority` (`low|medium|high|critical`), `category` (`bug|feature|question|other`), `assigned_to` (string) — all optional.
- **Output:** `{ "tickets": [...], "total_count": N }`

### 2. `get_ticket`
Retrieve full ticket details, comments, and audit history.
- **Input:** `ticket_id` (required string, e.g. `TKT-001`).
- **Output:** `{ "ticket": { ..., "comments": [...], "history": [...] } }`

### 3. `create_ticket`
Create a new support ticket and log a `created` entry in `ticket_history`.
- **Input:** `title` (required, max 200 chars), `description` (required), `created_by` (required), `priority` (optional, default `medium`), `category` (optional, default `other`).
- **Output:** `{ "ticket": {...}, "message": "Ticket created successfully" }`

### 4. `add_comment`
Add a comment to an existing ticket, refresh `updated_at`, and log `comment_added` in `ticket_history`.
- **Input:** `ticket_id` (required), `author` (required), `content` (required).
- **Output:** `{ "comment": {...}, "message": "Comment added successfully" }`

### 5. `search_kb`
Search knowledge base articles using SQLite FTS5 weighted BM25 ranking (with stop-word filtering, prefix matching, and `LIKE` fallback).
- **Input:** `query` (required), `category` (optional), `limit` (optional integer, default `5`, max `20`).
- **Output:** `{ "results": [...], "total_results": N, "query": "..." }`

### 6. `update_ticket_status`
Update a ticket's status and record `status_changed` in `ticket_history`.
- **Input:** `ticket_id` (required), `status` (required: `Open`, `In Progress`, `Resolved`, `Closed`).
- **Output:** `{ "success": true, "message": "..." }`

### 7. `resolve_ticket`
Set status to `resolved`, inject `resolved_at`, and record `resolved` in `ticket_history`. Rejects already-closed tickets.
- **Input:** `ticket_id` (required).
- **Output:** `{ "success": true, "message": "..." }`

### 8. `assign_ticket`
Assign or reassign a ticket to a team/user and record `assigned` in `ticket_history`.
- **Input:** `ticket_id` (required), `assigned_to` (required), `assigned_by` (optional, default `system`).
- **Output:** `{ "success": true, "ticket_id": "...", "assigned_to": "...", "message": "..." }`

### 9. `get_ticket_stats`
Return aggregated queue health metrics.
- **Input:** none (`{}`).
- **Output:** `{ "total_tickets": N, "by_status": {...}, "by_priority": {...}, "by_category": {...}, "unassigned_count": N, "resolved_count": N, "avg_resolution_hours": float|null }`

### 10. `find_similar_tickets`
Search existing tickets using semantic vector similarity for duplicate detection.
- **Input:** `query` (required), `open_only` (optional boolean, default `false`), `limit` (optional integer, default `3`).
- **Output:** `{ "similar_tickets": [...], "total_matches": N, "query": "..." }`

### 11. `auto_triage_ticket`
Analyze a ticket's text and historical similar tickets to recommend (and optionally apply) priority, category, assignee, and related KB articles.
- **Input:** `ticket_id` (required), `apply` (optional boolean, default `false`).
- **Output:** `{ "ticket_id": "...", "suggested_priority": "...", "suggested_category": "...", "suggested_assignee": "...", "confidence": float, "reasoning": "...", "related_kb_articles": [...], "applied": bool }`

### 12. `promote_ticket_to_kb`
Distill a ticket and its comments into a new KB article indexed in FTS5 and embeddings.
- **Input:** `ticket_id` (required), `title` (optional), `category` (optional), `tags` (optional), `promoted_by` (optional).
- **Output:** `{ "success": true, "ticket_id": "...", "article": {...}, "message": "..." }`

---

## Resources & Templates (5)

| URI / Template | Kind | Description |
|---|---|---|
| `ticket://open/critical` | Static Resource | JSON list of open critical tickets |
| `stats://summary` | Static Resource | Live queue statistics JSON |
| `kb://articles` | Static Resource | Index of all KB articles |
| `ticket://{ticket_id}` | Resource Template | Full ticket JSON with comments & audit history |
| `kb://{article_id}` | Resource Template | Full un-truncated KB article JSON |

---

## Prompts (3)

| Prompt Name | Arguments | Purpose |
|---|---|---|
| `triage_ticket` | `ticket_id` (required) | Guided workflow to inspect a ticket, search KB, check duplicates, and assign |
| `daily_standup_brief` | — | Executive queue summary from `get_ticket_stats` and open high/critical tickets |
| `draft_customer_reply` | `ticket_id` (required) | Draft a KB-grounded response ready to post via `add_comment` |

---

## Error Response Format

```json
{
  "error": "Human-readable error message",
  "error_code": "TICKET_NOT_FOUND",
  "details": "Optional additional context"
}
```

| Code | Description |
|---|---|
| `VALIDATION_ERROR` | Invalid input data or disallowed state transition |
| `TICKET_NOT_FOUND` | Ticket ID does not exist |
| `INTERNAL_ERROR` | Unexpected server error |
| `UNKNOWN_TOOL` | Tool name not recognized |
