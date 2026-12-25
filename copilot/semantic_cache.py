"""Production role-scoped semantic cache backed by RedisVL."""
from __future__ import annotations

import logging
import re

from redisvl.extensions.cache.llm import SemanticCache as RedisSemanticCache
from redisvl.query.filter import Tag

try:
    from redisvl.utils.vectorize import CustomVectorizer
except ImportError:
    from redisvl.utils.vectorize import CustomTextVectorizer as CustomVectorizer

logger = logging.getLogger(__name__)

# Bypass semantic cache for specific claim IDs (e.g., C-10492) to avoid false hits.
_CLAIM_ID_RE = re.compile(r"\bC-\d+\b", re.IGNORECASE)


class ProdSemanticCache:
    def __init__(
        self,
        redis_url: str,
        embed_fn,
        prompt_version: str = "v1",
        policy_version: str = "v1",
        distance_threshold: float = 0.05,
        ttl_seconds: int = 3600,
    ):
        self.prompt_version = prompt_version
        self.policy_version = policy_version
        vectorizer = CustomVectorizer(embed=embed_fn)
        self.cache = RedisSemanticCache(
            name="claims_copilot_cache",
            redis_url=redis_url,
            vectorizer=vectorizer,
            # Cosine distance <= 0.05 (~0.95+ similarity) for regulated policy lookups
            distance_threshold=distance_threshold,
            ttl=ttl_seconds,
            filterable_fields=[
                {"name": "role", "type": "tag"},
                {"name": "prompt_version", "type": "tag"},
                {"name": "policy_version", "type": "tag"},
            ],
        )

    def _is_cacheable_question(self, question: str) -> bool:
        return not bool(_CLAIM_ID_RE.search(question))

    def _filter(self, role: str):
        return (
            (Tag("role") == role)
            & (Tag("prompt_version") == self.prompt_version)
            & (Tag("policy_version") == self.policy_version)
        )

    def lookup(self, role: str, question: str) -> tuple[str, list[str]] | None:
        if not self._is_cacheable_question(question):
            return None
        try:
            hits = self.cache.check(
                prompt=question,
                filter_expression=self._filter(role),
                num_results=1,
            )
            if not hits:
                return None
            hit = hits[0]
            meta = hit.get("metadata") or {}
            tools_called = meta.get("tools_called", ["search_policy_docs"])
            return hit["response"], tools_called
        except Exception as exc:
            # Fail open: log and fall through to the LLM
            logger.warning("Semantic cache lookup failed: %s", exc)
            return None

    def store(
        self,
        role: str,
        question: str,
        answer: str,
        tools_called: list[str],
    ) -> None:
        if not self._is_cacheable_question(question):
            return
        # Only cache static policy/SOP answers; skip live metrics or claim lookups.
        if tools_called != ["search_policy_docs"]:
            return
        try:
            self.cache.store(
                prompt=question,
                response=answer,
                metadata={"tools_called": tools_called},
                filters={
                    "role": role,
                    "prompt_version": self.prompt_version,
                    "policy_version": self.policy_version,
                },
            )
        except Exception as exc:
            logger.warning("Semantic cache store failed: %s", exc)