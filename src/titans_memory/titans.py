"""TITANS metrics calculations.

Implements surprise-based learning, decay, usefulness, and retrieval weight.
"""

from datetime import datetime
from typing import Dict, List, Optional

import numpy as np

from .config import config


class TitansMetrics:
    """TITANS metrics calculator."""

    def __init__(self):
        """Initialize metrics calculator."""
        self.past_surprise = 0.0

    def calculate_surprise(
        self,
        content: str,
        existing_memories: List[Dict],
        embeddings: Optional[List[np.ndarray]] = None,
    ) -> float:
        """Calculate surprise score for new content.

        Surprise = 1 - max_similarity with existing memories
        Updated with momentum: past_surprise = eta * past_surprise + (1 - eta) * surprise

        Args:
            content: New content to evaluate
            existing_memories: List of existing memories with embeddings
            embeddings: Optional precomputed embeddings

        Returns:
            Surprise score (0.0-1.0), where 1.0 is maximum surprise
        """
        if not existing_memories:
            # First memory is maximally surprising
            surprise = 1.0
        else:
            # Calculate similarity with existing memories
            # In practice, this would use actual embeddings
            # For now, use a simple heuristic based on content overlap
            max_similarity = 0.0
            content_lower = content.lower()

            for memory in existing_memories:
                # mem0ai uses "memory" key, not "content"
                # Handle both string and dict formats
                if isinstance(memory, str):
                    mem_content = memory.lower()
                else:
                    mem_content = (memory.get("memory") or memory.get("content") or "").lower()
                # Simple word overlap similarity
                content_words = set(content_lower.split())
                mem_words = set(mem_content.split())
                if content_words and mem_words:
                    overlap = len(content_words & mem_words)
                    total = len(content_words | mem_words)
                    similarity = overlap / total if total > 0 else 0.0
                    max_similarity = max(max_similarity, similarity)

            surprise = 1.0 - max_similarity

        # Update past surprise with momentum
        eta = config.surprise_momentum
        self.past_surprise = eta * self.past_surprise + (1 - eta) * surprise

        return surprise

    def calculate_decay(self, days_since_access: float) -> float:
        """Calculate time-based decay factor.

        decay = exp(-decay_rate * days_since_access)

        Args:
            days_since_access: Number of days since last access

        Returns:
            Decay factor (0.0-1.0), where 1.0 is no decay
        """
        return np.exp(-config.decay_rate * days_since_access)

    def calculate_usefulness(self, times_successful: int, times_applied: int) -> float:
        """Calculate usefulness score.

        usefulness = times_successful / times_applied

        Args:
            times_successful: Number of successful uses
            times_applied: Total number of times applied

        Returns:
            Usefulness score (0.0-1.0), where 1.0 is always useful
        """
        if times_applied == 0:
            return 0.0
        return times_successful / times_applied

    def calculate_retrieval_weight(self, memory: Dict) -> float:
        """Calculate retrieval weight for ranking.

        retrieval_weight = usefulness * decay * surprise_boost
        where surprise_boost = 1 + surprise_score

        Args:
            memory: Memory dict with TITANS metadata

        Returns:
            Retrieval weight for ranking
        """
        metadata = memory.get("metadata", {})

        # Get TITANS metrics
        times_successful = metadata.get("times_successful", 0)
        times_applied = metadata.get("times_applied", 0)
        surprise_score = metadata.get("surprise_score", 0.0)
        last_accessed_at = metadata.get("last_accessed_at")

        # Calculate components
        usefulness = self.calculate_usefulness(times_successful, times_applied)

        # Calculate decay
        if last_accessed_at:
            if isinstance(last_accessed_at, str):
                last_accessed = datetime.fromisoformat(last_accessed_at)
            else:
                last_accessed = last_accessed_at
            days_since = (datetime.now() - last_accessed).total_seconds() / 86400
            decay = self.calculate_decay(days_since)
        else:
            decay = 1.0

        # Surprise boost
        surprise_boost = 1.0 + surprise_score

        # Calculate final weight
        retrieval_weight = usefulness * decay * surprise_boost

        return retrieval_weight

    def get_days_since_creation(self, created_at: datetime) -> float:
        """Get number of days since memory creation.

        Args:
            created_at: Creation timestamp

        Returns:
            Number of days since creation
        """
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at)
        return (datetime.now() - created_at).total_seconds() / 86400

    def is_forgetting_candidate(self, memory: Dict) -> bool:
        """Check if memory is a candidate for forgetting.

        Criteria:
        - status == "active"
        - times_applied >= min_times_applied
        - age >= min_age_days
        - retrieval_weight <= demote_threshold

        Args:
            memory: Memory dict with TITANS metadata

        Returns:
            True if candidate for forgetting
        """
        metadata = memory.get("metadata", {})

        # Check status
        if metadata.get("status") != "active":
            return False

        # Check times applied
        times_applied = metadata.get("times_applied", 0)
        if times_applied < config.min_times_applied:
            return False

        # Check age
        created_at = metadata.get("created_at")
        if created_at:
            age_days = self.get_days_since_creation(created_at)
            if age_days < config.min_age_days:
                return False

        # Check retrieval weight
        retrieval_weight = self.calculate_retrieval_weight(memory)
        if retrieval_weight > config.demote_threshold:
            return False

        return True

    def reset_past_surprise(self):
        """Reset past surprise (e.g., on context change)."""
        self.past_surprise = 0.0


# Global metrics instance
metrics = TitansMetrics()
