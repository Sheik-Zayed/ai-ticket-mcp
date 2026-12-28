"""
Embedding Service — deterministic local semantic embeddings with optional OpenAI/Gemini API support.

Produces L2-normalized dense vectors stored as JSON in SQLite so both
hybrid KB search (BM25 + Cosine + RRF) and duplicate ticket detection work
fast offline/in CI and optionally leverage cloud embedding models when configured.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from typing import Optional

from src.config import Config

logger = logging.getLogger("ticket_mcp.embedding")

VECTOR_DIM = 256

# Domain synonym clusters map common paraphrases onto shared semantic concepts
_SYNONYM_GROUPS: dict[str, str] = {
    "signin": "auth",
    "sign": "auth",
    "login": "auth",
    "logon": "auth",
    "authenticate": "auth",
    "authentication": "auth",
    "password": "credential",
    "passcode": "credential",
    "forgot": "reset",
    "recover": "reset",
    "recovery": "reset",
    "slow": "latency",
    "slowly": "latency",
    "lag": "latency",
    "sluggish": "latency",
    "performance": "latency",
    "timeout": "latency",
    "timed": "latency",
    "freeze": "crash",
    "freezes": "crash",
    "frozen": "crash",
    "hang": "crash",
    "hangs": "crash",
    "crash": "crash",
    "crashes": "crash",
    "crashing": "crash",
    "boot": "startup",
    "bootup": "startup",
    "power": "startup",
    "blank": "startup",
    "error": "failure",
    "fail": "failure",
    "fails": "failure",
    "failing": "failure",
    "broken": "failure",
    "500": "failure",
    "502": "failure",
    "503": "failure",
    "504": "failure",
    "export": "report",
    "download": "report",
    "csv": "report",
    "pdf": "report",
    "throttle": "ratelimit",
    "throttling": "ratelimit",
    "limiter": "ratelimit",
    "429": "ratelimit",
    "billing": "payment",
    "invoice": "payment",
    "checkout": "payment",
    "stripe": "payment",
    "subscription": "payment",
    "refund": "payment",
    "role": "permission",
    "roles": "permission",
    "permissions": "permission",
    "access": "permission",
    "saml": "sso",
    "okta": "sso",
    "azure": "sso",
}

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do",
    "for", "from", "has", "have", "how", "i", "if", "in", "is", "it", "me",
    "my", "of", "on", "or", "our", "so", "that", "the", "this", "to", "was",
    "we", "what", "when", "where", "why", "with", "you", "your",
}


class EmbeddingService:
    """Computes and compares dense text embeddings."""

    def __init__(self, provider: Optional[str] = None) -> None:
        self.provider = (provider or Config.EMBEDDING_PROVIDER).lower()
        self._api_client = None

    @staticmethod
    def _normalize_token(token: str) -> str:
        """Lightweight suffix stripping + synonym canonicalization."""
        if token in _SYNONYM_GROUPS:
            return _SYNONYM_GROUPS[token]
        for suffix in ("ing", "ed", "es", "s"):
            if len(token) > 4 and token.endswith(suffix):
                stem = token[: -len(suffix)]
                return _SYNONYM_GROUPS.get(stem, stem)
        return token

    @classmethod
    def embed_local(cls, text: str) -> list[float]:
        """Generate a deterministic 256-dim L2-normalized semantic vector."""
        if not text or not text.strip():
            return [0.0] * VECTOR_DIM

        raw_tokens = re.findall(r"[a-z0-9]+", text.lower())
        tokens = [
            cls._normalize_token(t)
            for t in raw_tokens
            if t not in _STOP_WORDS and len(t) >= 2
        ]
        if not tokens:
            tokens = [cls._normalize_token(t) for t in raw_tokens]

        vec = [0.0] * VECTOR_DIM

        def _add_feature(feat: str, weight: float) -> None:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % VECTOR_DIM
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        # Word unigrams (boosted if mapped to a canonical domain concept)
        for tok in tokens:
            _add_feature(f"w:{tok}", 2.0)

        # Word bigrams capture phrase context
        for i in range(len(tokens) - 1):
            _add_feature(f"b:{tokens[i]}_{tokens[i + 1]}", 1.5)

        # Character trigrams handle typos/subwords
        joined = " ".join(raw_tokens)
        for i in range(max(0, len(joined) - 2)):
            tri = joined[i : i + 3]
            if " " not in tri:
                _add_feature(f"c:{tri}", 0.35)

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return vec
        return [round(v / norm, 6) for v in vec]

    def embed(self, text: str) -> list[float]:
        """Compute embedding using configured provider, falling back safely to local."""
        if self.provider in ("openai", "gemini"):
            api_vec = self._embed_via_api(text)
            if api_vec is not None:
                return api_vec
        return self.embed_local(text)

    def _embed_via_api(self, text: str) -> Optional[list[float]]:
        """Attempt OpenAI or Gemini OpenAI-compat embeddings API."""
        try:
            if self._api_client is None:
                from openai import OpenAI

                if self.provider == "gemini" and Config.GEMINI_API_KEY:
                    self._api_client = OpenAI(
                        api_key=Config.GEMINI_API_KEY,
                        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                    )
                elif self.provider == "openai" and Config.OPENAI_API_KEY:
                    self._api_client = OpenAI(api_key=Config.OPENAI_API_KEY)
                else:
                    return None

            model = (
                "text-embedding-004"
                if self.provider == "gemini"
                else "text-embedding-3-small"
            )
            resp = self._api_client.embeddings.create(model=model, input=text[:4000])
            return [float(x) for x in resp.data[0].embedding]
        except Exception as e:
            logger.debug(f"API embedding failed ({self.provider}), using local embedder: {e}")
            return None

    @staticmethod
    def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
        """Compute cosine similarity between two equal-length vectors in [-1, 1]."""
        if not vec_a or not vec_b or len(vec_a) != len(vec_b):
            return 0.0
        dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return max(0.0, min(1.0, dot / (norm_a * norm_b)))

    @staticmethod
    def serialize(vec: list[float]) -> str:
        """Serialize embedding vector to compact JSON string."""
        return json.dumps(vec, separators=(",", ":"))

    @staticmethod
    def deserialize(raw: Optional[str]) -> Optional[list[float]]:
        """Deserialize stored JSON vector if valid."""
        if not raw:
            return None
        try:
            data = json.loads(raw)
            if isinstance(data, list) and data:
                return [float(x) for x in data]
        except Exception:
            return None
        return None
