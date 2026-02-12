"""Memory routing to specialized pools."""

import re
from typing import Optional

from .config import MemoryPool


class MemoryRouter:
    """Routes memories to appropriate pools based on content."""

    def __init__(self):
        """Initialize router with keyword patterns."""
        self.patterns = {
            MemoryPool.PREFERENCES: [
                r"\b(prefer|like|dislike|favorite|hate|enjoy|avoid)\b",
                r"\b(always|never|usually|typically)\s+\w+\s+(to|for)\b",
                r"\buser (prefers|likes|wants|needs)\b",
            ],
            MemoryPool.LESSONS: [
                r"\b(learned|lesson|pattern|mistake|success|failure)\b",
                r"\b(always|never|remember to|don't forget to)\b",
                r"\b(works well|doesn't work|best practice|avoid)\b",
                r"\b(next time|in the future|going forward)\b",
            ],
            MemoryPool.CONTEXT: [
                r"\b(current|now|today|this session|working on)\b",
                r"\b(task|project|goal|objective)\b",
                r"\b(in progress|ongoing|active)\b",
            ],
            # Facts is the default, so patterns are for explicit fact indicators
            MemoryPool.FACTS: [
                r"\b(is|are|was|were|has|have|will be)\b",
                r"\b(fact|information|knowledge|data)\b",
                r"\b(uses|built with|depends on|requires)\b",
            ],
        }

    def route_memory(self, content: str, explicit_pool: Optional[str] = None) -> MemoryPool:
        """Route memory to appropriate pool.

        Args:
            content: Memory content to route
            explicit_pool: Optional explicit pool override

        Returns:
            MemoryPool enum value
        """
        # Allow explicit override
        if explicit_pool:
            try:
                return MemoryPool(explicit_pool)
            except ValueError:
                pass  # Fall through to automatic routing

        # Score each pool based on pattern matches
        scores = {pool: 0 for pool in MemoryPool}
        content_lower = content.lower()

        for pool, patterns in self.patterns.items():
            for pattern in patterns:
                if re.search(pattern, content_lower):
                    scores[pool] += 1

        # Return pool with highest score, default to FACTS
        max_score = max(scores.values())
        if max_score > 0:
            for pool, score in scores.items():
                if score == max_score:
                    return pool

        # Default to FACTS
        return MemoryPool.FACTS


# Global router instance
router = MemoryRouter()
