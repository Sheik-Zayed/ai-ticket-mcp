"""
Ticket Service — business logic for ticket and comment operations.

Handles creation, retrieval, listing, and commenting on support tickets.
All validation and domain rules live here; the database layer is data-only.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from src.database.database import DatabaseManager
from src.database.models import (
    AutoTriageResult,
    Comment,
    CommentCreate,
    SimilarTicketMatch,
    Ticket,
    TicketCategory,
    TicketCreate,
    TicketHistoryEntry,
    TicketListResponse,
    TicketPriority,
    TicketStatsResponse,
    TicketWithComments,
)
from src.services.embedding_service import EmbeddingService

logger = logging.getLogger("ticket_mcp.ticket_service")

# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------

VALID_STATUSES = {"open", "in_progress", "resolved", "closed"}
VALID_PRIORITIES = {"low", "medium", "high", "critical"}
VALID_CATEGORIES = {"bug", "feature", "question", "other"}


class TicketNotFoundError(Exception):
    """Raised when a ticket cannot be found by ID."""
    error_code = "TICKET_NOT_FOUND"


class ValidationError(Exception):
    """Raised when input validation fails."""
    error_code = "VALIDATION_ERROR"


# ---------------------------------------------------------------------------
# TicketService
# ---------------------------------------------------------------------------


class TicketService:
    """Business logic for ticket and comment management."""

    def __init__(
        self,
        db: DatabaseManager,
        embedding_service: Optional[EmbeddingService] = None,
    ) -> None:
        self.db = db
        self.embedder = embedding_service or EmbeddingService()

    async def _record_history(
        self,
        ticket_id: str,
        action: str,
        field_name: Optional[str] = None,
        old_value: Optional[str] = None,
        new_value: Optional[str] = None,
        changed_by: str = "system",
        created_at: Optional[str] = None,
    ) -> None:
        """Persist an audit log entry for a ticket lifecycle event."""
        history_id = f"HST-{uuid.uuid4().hex[:8]}"
        ts = created_at or datetime.now(timezone.utc).isoformat()
        await self.db.execute(
            """INSERT INTO ticket_history
               (id, ticket_id, action, field_name, old_value, new_value, changed_by, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (history_id, ticket_id, action, field_name, old_value, new_value, changed_by, ts),
        )

    # --- Ticket Operations ---

    async def create_ticket(self, data: TicketCreate) -> Ticket:
        """
        Create a new support ticket.

        Args:
            data: Validated ticket creation data.

        Returns:
            The newly created Ticket with generated ID and timestamps.

        Raises:
            ValidationError: If required fields are missing or invalid.
        """
        # Validate inputs
        if not data.title or not data.title.strip():
            raise ValidationError("Title is required and cannot be empty.")
        if not data.description or not data.description.strip():
            raise ValidationError("Description is required and cannot be empty.")
        if not data.created_by or not data.created_by.strip():
            raise ValidationError("created_by is required and cannot be empty.")

        ticket_id = f"TKT-{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc).isoformat()
        vec_json = self.embedder.serialize(
            self.embedder.embed(f"{data.title.strip()} {data.description.strip()}")
        )

        await self.db.execute(
            """INSERT INTO tickets
               (id, title, description, status, priority, category,
                created_by, assigned_to, created_at, updated_at, resolved_at, embedding)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                ticket_id,
                data.title.strip(),
                data.description.strip(),
                "open",
                data.priority.value,
                data.category.value,
                data.created_by.strip(),
                None,
                now,
                now,
                None,
                vec_json,
            ),
        )

        await self._record_history(
            ticket_id=ticket_id,
            action="created",
            field_name="status",
            old_value=None,
            new_value="open",
            changed_by=data.created_by.strip(),
            created_at=now,
        )

        logger.info(f"Created ticket {ticket_id}: {data.title}")

        return Ticket(
            id=ticket_id,
            title=data.title.strip(),
            description=data.description.strip(),
            status="open",
            priority=data.priority,
            category=data.category,
            created_by=data.created_by.strip(),
            assigned_to=None,
            created_at=now,
            updated_at=now,
            resolved_at=None,
        )

    async def get_ticket(self, ticket_id: str) -> TicketWithComments:
        """
        Retrieve a single ticket by ID, including all comments.

        Args:
            ticket_id: The ticket's unique identifier.

        Returns:
            TicketWithComments with the full ticket data and comment list.

        Raises:
            TicketNotFoundError: If no ticket exists with the given ID.
        """
        row = await self.db.fetch_one(
            "SELECT * FROM tickets WHERE id = ?", (ticket_id,)
        )
        if row is None:
            raise TicketNotFoundError(f"No ticket found with ID '{ticket_id}'")

        # Fetch associated comments and audit history
        comment_rows = await self.db.fetch_all(
            "SELECT * FROM comments WHERE ticket_id = ? ORDER BY created_at ASC",
            (ticket_id,),
        )
        comments = [Comment(**c) for c in comment_rows]

        history_rows = await self.db.fetch_all(
            "SELECT * FROM ticket_history WHERE ticket_id = ? ORDER BY created_at ASC",
            (ticket_id,),
        )
        history = [TicketHistoryEntry(**h) for h in history_rows]

        return TicketWithComments(**row, comments=comments, history=history)

    async def list_tickets(
        self,
        status: Optional[str] = None,
        priority: Optional[str] = None,
        category: Optional[str] = None,
        assigned_to: Optional[str] = None,
    ) -> TicketListResponse:
        """
        List tickets with optional filtering.

        Args:
            status: Filter by status (open, in_progress, resolved, closed).
            priority: Filter by priority (low, medium, high, critical).
            category: Filter by category (bug, feature, question, other).
            assigned_to: Filter by assignee identifier.

        Returns:
            TicketListResponse with matching tickets and total count.

        Raises:
            ValidationError: If a filter value is not in the allowed set.
        """
        # Validate filter values
        if status and status not in VALID_STATUSES:
            raise ValidationError(
                f"Invalid status '{status}'. Must be one of: {', '.join(VALID_STATUSES)}"
            )
        if priority and priority not in VALID_PRIORITIES:
            raise ValidationError(
                f"Invalid priority '{priority}'. Must be one of: {', '.join(VALID_PRIORITIES)}"
            )
        if category and category not in VALID_CATEGORIES:
            raise ValidationError(
                f"Invalid category '{category}'. Must be one of: {', '.join(VALID_CATEGORIES)}"
            )

        # Build dynamic query
        conditions: list[str] = []
        params: list[str] = []

        if status:
            conditions.append("status = ?")
            params.append(status)
        if priority:
            conditions.append("priority = ?")
            params.append(priority)
        if category:
            conditions.append("category = ?")
            params.append(category)
        if assigned_to:
            conditions.append("assigned_to = ?")
            params.append(assigned_to.strip())

        where_clause = f" WHERE {' AND '.join(conditions)}" if conditions else ""
        query = f"SELECT * FROM tickets{where_clause} ORDER BY created_at DESC"

        rows = await self.db.fetch_all(query, tuple(params))
        tickets = [Ticket(**row) for row in rows]

        return TicketListResponse(tickets=tickets, total_count=len(tickets))

    async def update_ticket_status(
        self, ticket_id: str, status: str, changed_by: str = "system"
    ) -> dict[str, Any]:
        """
        Update the status of a ticket.

        Args:
            ticket_id: The ticket's unique identifier.
            status: The new status. Will be mapped to lowercase database enum values.
            changed_by: Identifier of the actor making the change.

        Returns:
            Dict containing success status and message.

        Raises:
            ValidationError: If status is invalid.
            TicketNotFoundError: If ticket does not exist.
        """
        # Map input status to enum value
        status_map = {
            "open": "open",
            "in progress": "in_progress",
            "in_progress": "in_progress",
            "resolved": "resolved",
            "closed": "closed"
        }

        normalized_status = status_map.get(status.lower().strip())
        if not normalized_status:
            raise ValidationError(
                f"Invalid status '{status}'. Must be one of: Open, In Progress, Resolved, Closed."
            )

        # Verify ticket exists
        row = await self.db.fetch_one("SELECT id, status FROM tickets WHERE id = ?", (ticket_id,))
        if row is None:
            raise TicketNotFoundError(f"No ticket found with ID '{ticket_id}'")

        now = datetime.now(timezone.utc).isoformat()

        resolved_at_query = ", resolved_at = ?" if normalized_status == "resolved" else ""
        params = (
            (normalized_status, now, now, ticket_id)
            if normalized_status == "resolved"
            else (normalized_status, now, ticket_id)
        )

        await self.db.execute(
            f"UPDATE tickets SET status = ?, updated_at = ?{resolved_at_query} WHERE id = ?",
            params,
        )

        await self._record_history(
            ticket_id=ticket_id,
            action="status_changed",
            field_name="status",
            old_value=row["status"],
            new_value=normalized_status,
            changed_by=changed_by.strip() or "system",
            created_at=now,
        )

        logger.info(f"Updated ticket {ticket_id} status to {status}")
        return {"success": True, "message": f"Ticket {ticket_id} status updated to {status}"}

    async def resolve_ticket(
        self, ticket_id: str, resolved_by: str = "system"
    ) -> dict[str, Any]:
        """
        Automatically update the ticket status to Resolved and add a timestamp.

        Args:
            ticket_id: The ticket's unique identifier.
            resolved_by: Identifier of the actor resolving the ticket.

        Returns:
            Dict containing success status and message.

        Raises:
            TicketNotFoundError: If ticket does not exist.
            ValidationError: If ticket is already closed.
        """
        row = await self.db.fetch_one("SELECT id, status FROM tickets WHERE id = ?", (ticket_id,))
        if row is None:
            raise TicketNotFoundError(f"No ticket found with ID '{ticket_id}'")

        if row["status"] == "closed":
            raise ValidationError(f"Cannot resolve ticket {ticket_id} because it is already closed.")

        now = datetime.now(timezone.utc).isoformat()
        await self.db.execute(
            "UPDATE tickets SET status = 'resolved', updated_at = ?, resolved_at = ? WHERE id = ?",
            (now, now, ticket_id),
        )

        await self._record_history(
            ticket_id=ticket_id,
            action="resolved",
            field_name="status",
            old_value=row["status"],
            new_value="resolved",
            changed_by=resolved_by.strip() or "system",
            created_at=now,
        )

        logger.info(f"Resolved ticket {ticket_id}")
        return {"success": True, "message": f"Ticket {ticket_id} resolved successfully"}

    async def assign_ticket(
        self,
        ticket_id: str,
        assigned_to: str,
        assigned_by: str = "system",
    ) -> dict[str, Any]:
        """
        Assign or reassign a support ticket to a team or user.

        Args:
            ticket_id: The ticket's unique identifier.
            assigned_to: Assignee name, team, or email.
            assigned_by: Actor performing the assignment.

        Returns:
            Dict containing assignment confirmation and updated fields.

        Raises:
            ValidationError: If assigned_to is empty.
            TicketNotFoundError: If ticket does not exist.
        """
        if not assigned_to or not assigned_to.strip():
            raise ValidationError("assigned_to is required and cannot be empty.")

        row = await self.db.fetch_one(
            "SELECT id, assigned_to FROM tickets WHERE id = ?", (ticket_id,)
        )
        if row is None:
            raise TicketNotFoundError(f"No ticket found with ID '{ticket_id}'")

        assignee = assigned_to.strip()
        actor = assigned_by.strip() if assigned_by and assigned_by.strip() else "system"
        now = datetime.now(timezone.utc).isoformat()

        await self.db.execute(
            "UPDATE tickets SET assigned_to = ?, updated_at = ? WHERE id = ?",
            (assignee, now, ticket_id),
        )

        await self._record_history(
            ticket_id=ticket_id,
            action="assigned",
            field_name="assigned_to",
            old_value=row["assigned_to"],
            new_value=assignee,
            changed_by=actor,
            created_at=now,
        )

        logger.info(f"Assigned ticket {ticket_id} to {assignee}")
        return {
            "success": True,
            "ticket_id": ticket_id,
            "assigned_to": assignee,
            "message": f"Ticket {ticket_id} assigned to {assignee}",
        }

    async def get_ticket_stats(self) -> TicketStatsResponse:
        """Compute aggregated support queue metrics across all tickets."""
        rows = await self.db.fetch_all(
            "SELECT status, priority, category, assigned_to, created_at, resolved_at FROM tickets"
        )

        by_status: dict[str, int] = {}
        by_priority: dict[str, int] = {}
        by_category: dict[str, int] = {}
        unassigned_count = 0
        resolved_count = 0
        resolution_hours: list[float] = []

        for r in rows:
            st = r["status"]
            pr = r["priority"]
            cat = r["category"]
            by_status[st] = by_status.get(st, 0) + 1
            by_priority[pr] = by_priority.get(pr, 0) + 1
            by_category[cat] = by_category.get(cat, 0) + 1

            if not r["assigned_to"] or not str(r["assigned_to"]).strip():
                unassigned_count += 1

            if r["resolved_at"]:
                resolved_count += 1
                try:
                    created_dt = datetime.fromisoformat(r["created_at"])
                    resolved_dt = datetime.fromisoformat(r["resolved_at"])
                    if created_dt.tzinfo is None:
                        created_dt = created_dt.replace(tzinfo=timezone.utc)
                    if resolved_dt.tzinfo is None:
                        resolved_dt = resolved_dt.replace(tzinfo=timezone.utc)
                    diff_hours = max(0.0, (resolved_dt - created_dt).total_seconds() / 3600.0)
                    resolution_hours.append(diff_hours)
                except ValueError:
                    pass

        avg_hours = (
            round(sum(resolution_hours) / len(resolution_hours), 2)
            if resolution_hours
            else None
        )

        return TicketStatsResponse(
            total_tickets=len(rows),
            by_status=by_status,
            by_priority=by_priority,
            by_category=by_category,
            unassigned_count=unassigned_count,
            resolved_count=resolved_count,
            avg_resolution_hours=avg_hours,
        )

    async def ensure_ticket_embeddings(self) -> None:
        """Lazily compute and persist embeddings for tickets missing one."""
        rows = await self.db.fetch_all(
            "SELECT id, title, description FROM tickets WHERE embedding IS NULL"
        )
        for row in rows:
            vec = self.embedder.embed(f"{row['title']} {row['description']}")
            await self.db.execute(
                "UPDATE tickets SET embedding = ? WHERE id = ?",
                (self.embedder.serialize(vec), row["id"]),
            )

    async def find_similar_tickets(
        self,
        query_text: str,
        exclude_ticket_id: Optional[str] = None,
        open_only: bool = False,
        threshold: float = 0.25,
        limit: int = 3,
    ) -> list[SimilarTicketMatch]:
        """Find semantically similar tickets for duplicate detection or triage context."""
        if not query_text or not query_text.strip():
            return []

        await self.ensure_ticket_embeddings()
        if open_only:
            rows = await self.db.fetch_all(
                "SELECT id, title, status, priority, category, assigned_to, embedding "
                "FROM tickets WHERE status IN ('open', 'in_progress')"
            )
        else:
            rows = await self.db.fetch_all(
                "SELECT id, title, status, priority, category, assigned_to, embedding FROM tickets"
            )

        query_vec = self.embedder.embed(query_text.strip())
        matches: list[SimilarTicketMatch] = []

        for row in rows:
            if exclude_ticket_id and row["id"] == exclude_ticket_id:
                continue
            t_vec = self.embedder.deserialize(row.get("embedding"))
            if t_vec is None:
                continue
            sim = round(self.embedder.cosine_similarity(query_vec, t_vec), 4)
            if sim >= threshold:
                matches.append(
                    SimilarTicketMatch(
                        id=row["id"],
                        title=row["title"],
                        status=row["status"],
                        priority=row["priority"],
                        category=row["category"],
                        assigned_to=row.get("assigned_to"),
                        similarity_score=sim,
                    )
                )

        matches.sort(key=lambda m: m.similarity_score, reverse=True)
        return matches[: max(1, min(limit, 10))]

    async def auto_triage_ticket(
        self,
        ticket_id: str,
        kb_service: Any = None,
        apply: bool = False,
    ) -> AutoTriageResult:
        """
        Analyze a ticket's text and historical similar tickets to recommend
        (and optionally apply) priority, category, and assignee.
        """
        ticket = await self.get_ticket(ticket_id)
        text = f"{ticket.title} {ticket.description}".lower()

        # 1. Category inference
        if any(k in text for k in ("feature", "dark mode", "request", "add support", "enhancement", "would like")):
            suggested_category = TicketCategory.FEATURE
        elif any(k in text for k in ("how to", "where can i", "is this available", "question", "?")):
            suggested_category = TicketCategory.QUESTION
        elif any(k in text for k in ("error", "500", "crash", "timeout", "slow", "fail", "bug", "not working", "not received", "broken")):
            suggested_category = TicketCategory.BUG
        else:
            suggested_category = TicketCategory.OTHER

        # 2. Priority inference
        if any(k in text for k in ("500", "outage", "production down", "crash", "payment", "stripe", "security", "cannot boot", "fails to boot")):
            suggested_priority = TicketPriority.CRITICAL
            confidence = 0.88
            reason_parts = ["Detected critical impact/outage indicator"]
        elif any(k in text for k in ("timeout", "slow", "rate limit", "not received", "broken", "high latency")):
            suggested_priority = TicketPriority.HIGH
            confidence = 0.82
            reason_parts = ["Detected functional degradation/high-impact keyword"]
        elif suggested_category == TicketCategory.FEATURE:
            suggested_priority = TicketPriority.MEDIUM
            confidence = 0.78
            reason_parts = ["Feature enhancement request"]
        elif suggested_category == TicketCategory.QUESTION:
            suggested_priority = TicketPriority.LOW
            confidence = 0.80
            reason_parts = ["Informational/how-to inquiry"]
        else:
            suggested_priority = TicketPriority.MEDIUM
            confidence = 0.65
            reason_parts = ["Standard support item"]

        # 3. Assignee routing (domain rules + similar historical tickets)
        suggested_assignee = "support-team"
        if any(k in text for k in ("stripe", "payment", "billing", "invoice", "webhook")):
            suggested_assignee = "payments-team"
        elif any(k in text for k in ("redis", "ssl", "certificate", "load balancer", "cluster", "infrastructure", "replica")):
            suggested_assignee = "infra-team"
        elif any(k in text for k in ("ios", "android", "mobile")):
            suggested_assignee = "mobile-team"
        elif any(k in text for k in ("api", "database", "query", "auth service", "rate limiter", "500", "connection pool")):
            suggested_assignee = "backend-team"
        elif any(k in text for k in ("faq", "documentation", "docs")):
            suggested_assignee = "content-team"
        else:
            similar = await self.find_similar_tickets(
                f"{ticket.title} {ticket.description}",
                exclude_ticket_id=ticket_id,
                threshold=0.25,
                limit=3,
            )
            assigned_match = next((m for m in similar if m.assigned_to), None)
            if assigned_match and assigned_match.assigned_to:
                suggested_assignee = assigned_match.assigned_to
                reason_parts.append(f"Matched historical ticket {assigned_match.id}")

        # 4. Related KB articles
        related_kb: list[str] = []
        if kb_service is not None:
            kb_res = await kb_service.search(f"{ticket.title} {ticket.description}", limit=3)
            related_kb = [f"{r.id}: {r.title}" for r in kb_res.results]

        if apply:
            now = datetime.now(timezone.utc).isoformat()
            await self.db.execute(
                "UPDATE tickets SET priority = ?, category = ?, assigned_to = ?, updated_at = ? WHERE id = ?",
                (suggested_priority.value, suggested_category.value, suggested_assignee, now, ticket_id),
            )
            await self._record_history(
                ticket_id=ticket_id,
                action="auto_triaged",
                field_name="triage",
                old_value=f"{ticket.priority.value}/{ticket.category.value}/{ticket.assigned_to}",
                new_value=f"{suggested_priority.value}/{suggested_category.value}/{suggested_assignee}",
                changed_by="auto-triage",
                created_at=now,
            )

        return AutoTriageResult(
            ticket_id=ticket_id,
            suggested_priority=suggested_priority,
            suggested_category=suggested_category,
            suggested_assignee=suggested_assignee,
            confidence=confidence,
            reasoning="; ".join(reason_parts),
            related_kb_articles=related_kb,
            applied=apply,
        )

    async def promote_ticket_to_kb(
        self,
        ticket_id: str,
        kb_service: Any,
        title: Optional[str] = None,
        category: Optional[str] = None,
        tags: Optional[str] = None,
        promoted_by: str = "system",
    ) -> dict[str, Any]:
        """Distill a ticket and its resolution comments into a searchable KB article."""
        ticket = await self.get_ticket(ticket_id)

        article_title = title.strip() if title and title.strip() else f"Resolution Guide: {ticket.title}"
        article_category = (category or ticket.category.value or "troubleshooting").strip().lower()

        comment_notes = "\n".join(
            f"- {c.author}: {c.content}" for c in ticket.comments
        )
        article_content = (
            f"Problem Summary:\n{ticket.description}\n\n"
            f"Resolution & Investigation Notes (from {ticket.id}):\n"
            f"{comment_notes if comment_notes else 'Resolved by support team.'}"
        )

        if tags and tags.strip():
            article_tags = tags.strip()
        else:
            words = [w for w in ticket.title.lower().split() if len(w) > 3][:5]
            article_tags = ", ".join([ticket.category.value, *words])

        article = await kb_service.create_article(
            title=article_title,
            content=article_content,
            category=article_category,
            tags=article_tags,
        )

        await self._record_history(
            ticket_id=ticket_id,
            action="promoted_to_kb",
            field_name="kb_article_id",
            old_value=None,
            new_value=article["id"],
            changed_by=promoted_by.strip() or "system",
        )

        return {
            "success": True,
            "ticket_id": ticket_id,
            "article": article,
            "message": f"Ticket {ticket_id} promoted to KB article {article['id']}",
        }

    # --- Comment Operations ---

    async def add_comment(self, data: CommentCreate) -> Comment:
        """
        Add a comment to an existing ticket.

        Args:
            data: Validated comment creation data.

        Returns:
            The newly created Comment.

        Raises:
            TicketNotFoundError: If the referenced ticket does not exist.
            ValidationError: If required fields are missing.
        """
        if not data.content or not data.content.strip():
            raise ValidationError("Comment content is required and cannot be empty.")
        if not data.author or not data.author.strip():
            raise ValidationError("Comment author is required and cannot be empty.")

        # Verify ticket exists
        ticket = await self.db.fetch_one(
            "SELECT id FROM tickets WHERE id = ?", (data.ticket_id,)
        )
        if ticket is None:
            raise TicketNotFoundError(
                f"Cannot add comment: no ticket found with ID '{data.ticket_id}'"
            )

        comment_id = f"CMT-{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc).isoformat()

        await self.db.execute(
            """INSERT INTO comments (id, ticket_id, author, content, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (comment_id, data.ticket_id, data.author.strip(), data.content.strip(), now),
        )

        # Update ticket's updated_at timestamp
        await self.db.execute(
            "UPDATE tickets SET updated_at = ? WHERE id = ?",
            (now, data.ticket_id),
        )

        await self._record_history(
            ticket_id=data.ticket_id,
            action="comment_added",
            field_name="comment",
            old_value=None,
            new_value=comment_id,
            changed_by=data.author.strip(),
            created_at=now,
        )

        logger.info(f"Added comment {comment_id} to ticket {data.ticket_id}")

        return Comment(
            id=comment_id,
            ticket_id=data.ticket_id,
            author=data.author.strip(),
            content=data.content.strip(),
            created_at=now,
        )
