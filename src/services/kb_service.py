"""
Knowledge Base Service — full-text search over KB articles using SQLite FTS5.

Provides ranked search results using BM25 scoring with optional
category filtering and result limiting.
"""

from __future__ import annotations

import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from src.database.database import DatabaseManager
from src.database.models import KBSearchResponse, KBSearchResult
from src.services.embedding_service import EmbeddingService

logger = logging.getLogger("ticket_mcp.kb_service")

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "cannot",
    "could", "did", "do", "does", "for", "from", "get", "had", "has", "have",
    "how", "i", "if", "in", "into", "is", "it", "its", "me", "my", "no", "not",
    "of", "on", "or", "our", "so", "that", "the", "their", "them", "there",
    "these", "they", "this", "to", "us", "was", "we", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "you", "your",
}


class KBService:
    """Business logic for hybrid knowledge base search and article management."""

    # Maximum content length returned in search results (characters)
    MAX_CONTENT_LENGTH = 500
    # Minimum semantic cosine similarity required to surface a non-BM25 match
    MIN_SEMANTIC_THRESHOLD = 0.22

    def __init__(
        self,
        db: DatabaseManager,
        embedding_service: Optional[EmbeddingService] = None,
    ) -> None:
        self.db = db
        self.embedder = embedding_service or EmbeddingService()

    @staticmethod
    def _build_fts_query(raw_query: str) -> str:
        """
        Convert a natural-language query into a safe FTS5 OR + prefix query.

        Strips stop words when meaningful keywords remain so conversational
        prompts still match relevant articles even if filler words are absent.
        """
        tokens = re.findall(r"[a-zA-Z0-9]+", raw_query.lower())
        if not tokens:
            return ""

        filtered = [t for t in tokens if t not in _STOP_WORDS]
        terms = filtered if filtered else tokens

        seen: set[str] = set()
        unique_terms: list[str] = []
        for t in terms:
            if t not in seen:
                seen.add(t)
                unique_terms.append(t)

        parts = [f'"{t}"*' if len(t) >= 3 else f'"{t}"' for t in unique_terms]
        return " OR ".join(parts)

    async def ensure_embeddings(self) -> None:
        """Lazily compute and persist embeddings for KB articles missing one."""
        rows = await self.db.fetch_all(
            "SELECT id, title, content, tags FROM kb_articles WHERE embedding IS NULL"
        )
        for row in rows:
            text = f"{row['title']} {row.get('tags') or ''} {row['content']}"
            vec = self.embedder.embed(text)
            await self.db.execute(
                "UPDATE kb_articles SET embedding = ? WHERE id = ?",
                (self.embedder.serialize(vec), row["id"]),
            )

    async def search(
        self,
        query: str,
        category: Optional[str] = None,
        limit: int = 5,
    ) -> KBSearchResponse:
        """
        Hybrid search over KB articles combining FTS5 BM25 + semantic embeddings via RRF.

        Args:
            query: The search query string (supports natural language).
            category: Optional category filter.
            limit: Maximum number of results to return (default 5, max 20).

        Returns:
            KBSearchResponse with hybrid-ranked results and component scores.
        """
        limit = max(1, min(limit, 20))

        if not query or not query.strip():
            return KBSearchResponse(results=[], total_results=0, query=query or "")

        clean_query = query.strip()
        fts_query = self._build_fts_query(clean_query)

        if not fts_query:
            return KBSearchResponse(results=[], total_results=0, query=clean_query)

        # 1. Keyword search via SQLite FTS5 BM25
        bm25_rows: list[dict[str, Any]] = []
        try:
            if category:
                bm25_rows = await self.db.fetch_all(
                    """SELECT id, title, content, category, tags,
                              -bm25(kb_articles_fts, 0.0, 5.0, 1.0, 0.0, 3.0) AS bm25_score
                       FROM kb_articles_fts
                       WHERE kb_articles_fts MATCH ?
                         AND category = ?
                       ORDER BY bm25_score DESC
                       LIMIT ?""",
                    (fts_query, category, max(limit * 3, 20)),
                )
            else:
                bm25_rows = await self.db.fetch_all(
                    """SELECT id, title, content, category, tags,
                              -bm25(kb_articles_fts, 0.0, 5.0, 1.0, 0.0, 3.0) AS bm25_score
                       FROM kb_articles_fts
                       WHERE kb_articles_fts MATCH ?
                       ORDER BY bm25_score DESC
                       LIMIT ?""",
                    (fts_query, max(limit * 3, 20)),
                )
        except Exception as e:
            logger.warning(f"FTS5 search failed for query '{clean_query}': {e}. Falling back to LIKE.")
            bm25_rows = await self._fallback_search(clean_query, category, max(limit * 3, 20))
            for r in bm25_rows:
                r["bm25_score"] = 1.0 if r.get("relevance_score", 0.0) == 0.0 else r["relevance_score"]

        bm25_by_id: dict[str, tuple[int, float, dict[str, Any]]] = {}
        for rank_idx, row in enumerate(bm25_rows, start=1):
            bm25_by_id[row["id"]] = (rank_idx, float(row.get("bm25_score", 0.0)), row)

        # 2. Semantic vector search over stored KB embeddings
        await self.ensure_embeddings()
        if category:
            all_articles = await self.db.fetch_all(
                "SELECT id, title, content, category, tags, embedding FROM kb_articles WHERE category = ?",
                (category,),
            )
        else:
            all_articles = await self.db.fetch_all(
                "SELECT id, title, content, category, tags, embedding FROM kb_articles"
            )

        query_vec = self.embedder.embed(clean_query)
        semantic_candidates: list[tuple[float, dict[str, Any]]] = []
        for art in all_articles:
            art_vec = self.embedder.deserialize(art.get("embedding"))
            if art_vec is None:
                continue
            sim = self.embedder.cosine_similarity(query_vec, art_vec)
            semantic_candidates.append((sim, art))

        semantic_candidates.sort(key=lambda pair: pair[0], reverse=True)
        semantic_by_id: dict[str, tuple[int, float, dict[str, Any]]] = {}
        for rank_idx, (sim, art) in enumerate(semantic_candidates, start=1):
            if sim >= self.MIN_SEMANTIC_THRESHOLD or art["id"] in bm25_by_id:
                semantic_by_id[art["id"]] = (rank_idx, sim, art)

        # 3. Reciprocal Rank Fusion (RRF) combining BM25 + Semantic ranks
        candidate_ids = set(bm25_by_id.keys()) | set(semantic_by_id.keys())
        fused: list[tuple[float, float, float, dict[str, Any]]] = []
        rrf_k = 60.0

        for art_id in candidate_ids:
            bm25_rank, bm25_score, row_b = bm25_by_id.get(art_id, (None, 0.0, None))
            sem_rank, sem_score, row_s = semantic_by_id.get(art_id, (None, 0.0, None))
            row = row_b or row_s
            if row is None:
                continue

            rrf = 0.0
            if bm25_rank is not None:
                rrf += 1.0 / (rrf_k + bm25_rank)
            if sem_rank is not None and sem_score >= self.MIN_SEMANTIC_THRESHOLD:
                rrf += 1.0 / (rrf_k + sem_rank)

            # Scale RRF into an intuitive positive score boosted slightly by raw signals
            hybrid_score = round((rrf * 100.0) + (bm25_score * 0.1) + (sem_score * 2.0), 4)
            fused.append((hybrid_score, bm25_score, sem_score, row))

        fused.sort(key=lambda item: item[0], reverse=True)
        top_hits = fused[:limit]

        results = []
        for hybrid_score, bm25_score, sem_score, row in top_hits:
            content = row.get("content", "")
            if len(content) > self.MAX_CONTENT_LENGTH:
                content = content[: self.MAX_CONTENT_LENGTH] + "..."

            results.append(
                KBSearchResult(
                    id=row["id"],
                    title=row["title"],
                    content=content,
                    category=row["category"],
                    tags=row.get("tags"),
                    relevance_score=hybrid_score,
                    bm25_score=round(bm25_score, 4),
                    semantic_score=round(sem_score, 4),
                )
            )

        logger.info(f"KB hybrid search for '{clean_query}': {len(results)} results")

        return KBSearchResponse(
            results=results,
            total_results=len(results),
            query=clean_query,
        )

    async def create_article(
        self,
        title: str,
        content: str,
        category: str = "troubleshooting",
        tags: Optional[str] = None,
    ) -> dict[str, Any]:
        """Create a new KB article, index it in FTS5, and persist its embedding."""
        article_id = f"KB-{uuid.uuid4().hex[:8]}"
        now = datetime.now(timezone.utc).isoformat()
        clean_title = title.strip()
        clean_content = content.strip()
        clean_category = (category or "troubleshooting").strip().lower()
        clean_tags = tags.strip() if tags else None

        embed_text = f"{clean_title} {clean_tags or ''} {clean_content}"
        vec_json = self.embedder.serialize(self.embedder.embed(embed_text))

        await self.db.execute(
            """INSERT INTO kb_articles (id, title, content, category, tags, created_at, embedding)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (article_id, clean_title, clean_content, clean_category, clean_tags, now, vec_json),
        )

        logger.info(f"Created KB article {article_id}: {clean_title}")
        return {
            "id": article_id,
            "title": clean_title,
            "content": clean_content,
            "category": clean_category,
            "tags": clean_tags,
            "created_at": now,
        }

    async def list_articles(self, category: Optional[str] = None) -> list[dict[str, Any]]:
        """Return summary metadata for all knowledge base articles."""
        if category:
            return await self.db.fetch_all(
                "SELECT id, title, category, tags, created_at FROM kb_articles WHERE category = ? ORDER BY id ASC",
                (category,),
            )
        return await self.db.fetch_all(
            "SELECT id, title, category, tags, created_at FROM kb_articles ORDER BY id ASC"
        )

    async def get_article(self, article_id: str) -> Optional[dict[str, Any]]:
        """Return full knowledge base article by ID."""
        return await self.db.fetch_one(
            "SELECT id, title, content, category, tags, created_at FROM kb_articles WHERE id = ?",
            (article_id,),
        )

    async def _fallback_search(
        self,
        query: str,
        category: Optional[str],
        limit: int,
    ) -> list[dict]:
        """Fallback LIKE-based search when FTS5 query syntax is invalid."""
        like_pattern = f"%{query}%"

        if category:
            return await self.db.fetch_all(
                """SELECT id, title, content, category, tags, 0.0 AS relevance_score
                   FROM kb_articles
                   WHERE (title LIKE ? OR content LIKE ? OR tags LIKE ?)
                     AND category = ?
                   LIMIT ?""",
                (like_pattern, like_pattern, like_pattern, category, limit),
            )
        return await self.db.fetch_all(
            """SELECT id, title, content, category, tags, 0.0 AS relevance_score
               FROM kb_articles
               WHERE title LIKE ? OR content LIKE ? OR tags LIKE ?
               LIMIT ?""",
            (like_pattern, like_pattern, like_pattern, limit),
        )
