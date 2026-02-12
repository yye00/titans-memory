"""Memory backend using mem0ai with TITANS metadata."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from mem0 import Memory

from .config import config
from .routing import router
from .titans import metrics


class TitansMemory:
    """Memory management with TITANS enhancements."""

    def __init__(self):
        """Initialize mem0ai Memory client with TITANS."""
        # Initialize mem0 with configuration
        self.memory = Memory.from_config(config.mem0_config)
        self.user_id = "default_user"  # Can be customized per session

    def add_memory(
        self,
        content: str,
        pool: Optional[str] = None,
        metadata: Optional[Dict] = None,
    ) -> Dict:
        """Add memory with TITANS metrics.

        Args:
            content: Memory content
            pool: Optional explicit pool (facts, preferences, lessons, context)
            metadata: Optional additional metadata

        Returns:
            Memory dict with TITANS metadata
        """
        # Route to appropriate pool
        memory_pool = router.route_memory(content, explicit_pool=pool)

        # Get existing memories for surprise calculation (without updating access stats)
        existing = self.get_all_memories()

        # Calculate surprise score
        surprise_score = metrics.calculate_surprise(content, existing)

        # Create TITANS metadata
        now = datetime.now().isoformat()
        titans_metadata = {
            "pool": memory_pool.value,
            "surprise_score": surprise_score,
            "past_surprise": metrics.past_surprise,
            "times_applied": 0,
            "times_successful": 0,
            "usefulness_score": 0.0,
            "status": "active",
            "created_at": now,
            "last_accessed_at": now,
        }

        # Merge with any additional metadata
        if metadata:
            titans_metadata.update(metadata)

        # Add to mem0
        result = self.memory.add(
            content,
            user_id=self.user_id,
            metadata=titans_metadata,
        )

        return {
            "id": result.get("id"),
            "content": content,
            "metadata": titans_metadata,
        }

    def search_memories(
        self,
        query: str,
        pool: Optional[str] = None,
        limit: int = 10,
        include_archived: bool = False,
    ) -> List[Dict]:
        """Search memories with TITANS ranking.

        Args:
            query: Search query
            pool: Optional pool filter
            limit: Maximum results
            include_archived: Whether to include archived memories

        Returns:
            List of memories ranked by retrieval_weight
        """
        # Search with mem0
        search_result = self.memory.search(
            query,
            user_id=self.user_id,
            limit=limit * 2,  # Get more to filter and rank
        )
        # mem0ai v1.1+ returns {"results": [...]} but v1.0 returns a list directly
        if isinstance(search_result, dict) and "results" in search_result:
            results = search_result["results"]
        else:
            results = search_result if isinstance(search_result, list) else []

        # Filter and rank with TITANS
        filtered = []
        for result in results:
            metadata = result.get("metadata", {})

            # Filter by pool
            if pool and metadata.get("pool") != pool:
                continue

            # Filter archived unless requested
            if not include_archived and metadata.get("status") == "archived":
                continue

            filtered.append(result)

        # Calculate retrieval weights and sort
        for memory in filtered:
            weight = metrics.calculate_retrieval_weight(memory)
            memory["retrieval_weight"] = weight

        # Sort by retrieval weight descending
        filtered.sort(key=lambda m: m.get("retrieval_weight", 0.0), reverse=True)

        # Update access stats for returned memories (in-memory only for now)
        # Note: mem0's update() doesn't support metadata-only updates
        now = datetime.now().isoformat()
        for memory in filtered[:limit]:
            metadata = memory.get("metadata", {})
            metadata["last_accessed_at"] = now
            metadata["times_applied"] = metadata.get("times_applied", 0) + 1

        return filtered[:limit]

    def get_memory(self, memory_id: str) -> Optional[Dict]:
        """Get memory by ID.

        Args:
            memory_id: Memory ID

        Returns:
            Memory dict or None if not found
        """
        try:
            result = self.memory.get(memory_id)
            return result
        except Exception:
            return None

    def update_memory(
        self,
        memory_id: str,
        content: Optional[str] = None,
        metadata: Optional[Dict] = None,
    ) -> Dict:
        """Update memory content or metadata.

        Args:
            memory_id: Memory ID
            content: Optional new content
            metadata: Optional metadata updates

        Returns:
            Updated memory dict
        """
        update_data = {}
        if content is not None:
            update_data["data"] = content
        if metadata is not None:
            update_data["metadata"] = metadata

        result = self.memory.update(memory_id, **update_data)
        return result

    def delete_memory(self, memory_id: str) -> bool:
        """Delete memory.

        Args:
            memory_id: Memory ID

        Returns:
            True if deleted successfully
        """
        try:
            self.memory.delete(memory_id)
            return True
        except Exception:
            return False

    def get_all_memories(self, user_id: Optional[str] = None) -> List[Dict]:
        """Get all memories for user.

        Args:
            user_id: Optional user ID (defaults to current user)

        Returns:
            List of all memories
        """
        uid = user_id or self.user_id
        result = self.memory.get_all(user_id=uid)
        # mem0ai v1.1+ returns {"results": [...]} but v1.0 returns a list directly
        if isinstance(result, dict) and "results" in result:
            return result["results"]
        return result if isinstance(result, list) else []

    def record_feedback(self, memory_id: str, success: bool) -> Dict:
        """Record feedback on memory usefulness.

        Args:
            memory_id: Memory ID
            success: Whether the memory was useful

        Returns:
            Updated memory dict
        """
        memory = self.get_memory(memory_id)
        if not memory:
            raise ValueError(f"Memory {memory_id} not found")

        metadata = memory.get("metadata", {})

        # Update counts
        metadata["times_applied"] = metadata.get("times_applied", 0) + 1
        if success:
            metadata["times_successful"] = metadata.get("times_successful", 0) + 1

        # Recalculate usefulness
        times_applied = metadata["times_applied"]
        times_successful = metadata["times_successful"]
        metadata["usefulness_score"] = metrics.calculate_usefulness(
            times_successful, times_applied
        )

        # Update memory
        return self.update_memory(memory_id, metadata=metadata)

    def demote_memory(self, memory_id: str) -> Dict:
        """Demote memory (reduce priority).

        Args:
            memory_id: Memory ID

        Returns:
            Updated memory dict
        """
        memory = self.get_memory(memory_id)
        if not memory:
            raise ValueError(f"Memory {memory_id} not found")

        metadata = memory.get("metadata", {})
        metadata["status"] = "demoted"
        metadata["demoted_at"] = datetime.now().isoformat()

        return self.update_memory(memory_id, metadata=metadata)

    def archive_memory(self, memory_id: str) -> Dict:
        """Archive memory (remove from active search).

        Args:
            memory_id: Memory ID

        Returns:
            Updated memory dict
        """
        memory = self.get_memory(memory_id)
        if not memory:
            raise ValueError(f"Memory {memory_id} not found")

        metadata = memory.get("metadata", {})
        metadata["status"] = "archived"
        metadata["archived_at"] = datetime.now().isoformat()

        return self.update_memory(memory_id, metadata=metadata)

    def get_forgetting_candidates(self, threshold: Optional[float] = None) -> List[Dict]:
        """Get memories that are candidates for forgetting.

        Args:
            threshold: Optional threshold override (default: demote_threshold)

        Returns:
            List of candidate memories sorted by retrieval_weight
        """
        threshold = threshold or config.demote_threshold

        # Get all active memories
        all_memories = self.get_all_memories()

        candidates = []
        for memory in all_memories:
            if metrics.is_forgetting_candidate(memory):
                weight = metrics.calculate_retrieval_weight(memory)
                if weight <= threshold:
                    memory["retrieval_weight"] = weight
                    candidates.append(memory)

        # Sort by retrieval weight ascending (worst first)
        candidates.sort(key=lambda m: m.get("retrieval_weight", 0.0))

        return candidates

    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics.

        Returns:
            Statistics dict with pool counts, status counts, averages
        """
        all_memories = self.get_all_memories()

        stats = {
            "total": len(all_memories),
            "by_pool": {},
            "by_status": {},
            "avg_surprise": 0.0,
            "avg_usefulness": 0.0,
        }

        total_surprise = 0.0
        total_usefulness = 0.0
        count_with_usefulness = 0

        for memory in all_memories:
            metadata = memory.get("metadata", {})

            # Count by pool
            pool = metadata.get("pool", "unknown")
            stats["by_pool"][pool] = stats["by_pool"].get(pool, 0) + 1

            # Count by status
            status = metadata.get("status", "active")
            stats["by_status"][status] = stats["by_status"].get(status, 0) + 1

            # Accumulate for averages
            total_surprise += metadata.get("surprise_score", 0.0)
            usefulness = metadata.get("usefulness_score", 0.0)
            if usefulness > 0:
                total_usefulness += usefulness
                count_with_usefulness += 1

        # Calculate averages
        if len(all_memories) > 0:
            stats["avg_surprise"] = total_surprise / len(all_memories)
        if count_with_usefulness > 0:
            stats["avg_usefulness"] = total_usefulness / count_with_usefulness

        return stats


# Global memory instance - lazy initialization
titans_memory = None


def get_titans_memory() -> TitansMemory:
    """Get or create the global TitansMemory instance."""
    global titans_memory
    if titans_memory is None:
        titans_memory = TitansMemory()
    return titans_memory
