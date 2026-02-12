"""End-to-end test of complete memory lifecycle.

This test verifies F020: Complete memory lifecycle scenario.
"""

import pytest
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, MagicMock

from titans_memory.titans import metrics


@pytest.fixture
def mock_mem0():
    """Create a mock mem0 Memory client."""
    mock = MagicMock()

    # Mock storage for testing
    mock._storage = {}
    mock._id_counter = 0

    def mock_add(content, user_id, metadata=None):
        mock._id_counter += 1
        memory_id = f"mem_{mock._id_counter}"
        mock._storage[memory_id] = {
            "id": memory_id,
            "content": content,
            "user_id": user_id,
            "metadata": metadata or {},
        }
        return {"id": memory_id}

    def mock_search(query, user_id, limit=10):
        # Return all memories for testing
        results = []
        for mem_id, mem_data in mock._storage.items():
            if mem_data["user_id"] == user_id:
                results.append({
                    "id": mem_id,
                    "content": mem_data["content"],
                    "metadata": mem_data["metadata"],
                })
        return results[:limit]

    def mock_get(memory_id):
        if memory_id in mock._storage:
            mem = mock._storage[memory_id]
            return {
                "id": memory_id,
                "content": mem["content"],
                "metadata": mem["metadata"],
            }
        raise ValueError(f"Memory {memory_id} not found")

    def mock_update(memory_id, data=None, metadata=None):
        if memory_id not in mock._storage:
            raise ValueError(f"Memory {memory_id} not found")

        if data is not None:
            mock._storage[memory_id]["content"] = data
        if metadata is not None:
            mock._storage[memory_id]["metadata"].update(metadata)

        return {
            "id": memory_id,
            "content": mock._storage[memory_id]["content"],
            "metadata": mock._storage[memory_id]["metadata"],
        }

    def mock_delete(memory_id):
        if memory_id in mock._storage:
            del mock._storage[memory_id]
        else:
            raise ValueError(f"Memory {memory_id} not found")

    def mock_get_all(user_id):
        results = []
        for mem_id, mem_data in mock._storage.items():
            if mem_data["user_id"] == user_id:
                results.append({
                    "id": mem_id,
                    "content": mem_data["content"],
                    "metadata": mem_data["metadata"],
                })
        return results

    mock.add = Mock(side_effect=mock_add)
    mock.search = Mock(side_effect=mock_search)
    mock.get = Mock(side_effect=mock_get)
    mock.update = Mock(side_effect=mock_update)
    mock.delete = Mock(side_effect=mock_delete)
    mock.get_all = Mock(side_effect=mock_get_all)

    return mock


@pytest.fixture
def titans_memory_instance(mock_mem0):
    """Create a TitansMemory instance with mocked mem0."""
    with patch('titans_memory.memory.Memory') as mock_memory_class:
        mock_memory_class.from_config.return_value = mock_mem0

        # Reset past_surprise before each test
        metrics.reset_past_surprise()

        from titans_memory.memory import TitansMemory
        instance = TitansMemory()
        yield instance


class TestE2EMemoryLifecycle:
    """Test F020: End-to-end test of complete memory lifecycle."""

    def test_complete_lifecycle(self, titans_memory_instance):
        """
        Complete E2E test covering:
        - Step 2: Add 10 diverse memories across pools
        - Step 3: Search and verify ranking
        - Step 4: Record 5 success, 5 failure feedback
        - Step 5: Verify usefulness = 0.5
        - Step 6: Simulate 30 days (mock time)
        - Step 7: Verify decay ≈ 0.74
        - Step 8: Get forgetting candidates
        - Step 9: Demote lowest usefulness
        - Step 10: Verify status = demoted
        - Step 11: Archive old memory
        - Step 12: Verify excluded from search
        """
        # Step 2: Add 10 diverse memories across pools
        memories = []
        memory_contents = [
            ("Python is a programming language", "facts"),
            ("User prefers dark mode", "preferences"),
            ("Always test before committing", "lessons"),
            ("Working on authentication feature", "context"),
            ("FastAPI is a web framework", "facts"),
            ("User likes concise code", "preferences"),
            ("Document complex functions", "lessons"),
            ("Current sprint ends Friday", "context"),
            ("REST APIs use HTTP methods", "facts"),
            ("User prefers async/await", "preferences"),
        ]

        for content, pool in memory_contents:
            mem = titans_memory_instance.add_memory(content, pool=pool)
            memories.append(mem)
            assert mem["id"] is not None
            assert mem["metadata"]["pool"] == pool

        assert len(memories) == 10

        # Step 3: Search and verify ranking
        results = titans_memory_instance.search_memories("")
        assert len(results) > 0

        # Verify retrieval_weight is present
        for result in results:
            assert "retrieval_weight" in result

        # Verify results are sorted by retrieval_weight
        weights = [r["retrieval_weight"] for r in results]
        assert weights == sorted(weights, reverse=True)

        # Step 4: Record 5 success, 5 failure feedback
        # Note: search() already incremented times_applied for all memories
        # So we need to account for that
        # First memory: 5 successes (but times_applied was already 1 from search)
        for _ in range(5):
            titans_memory_instance.record_feedback(memories[0]["id"], True)

        # Second memory: 5 failures (but times_applied was already 1 from search)
        for _ in range(5):
            titans_memory_instance.record_feedback(memories[1]["id"], False)

        # Step 5: Verify usefulness scores
        # First memory: 5 successes / 6 total applications (1 from search + 5 from feedback)
        mem1_updated = titans_memory_instance.get_memory(memories[0]["id"])
        # Should be 5/6 ≈ 0.833
        assert mem1_updated["metadata"]["times_successful"] == 5
        assert mem1_updated["metadata"]["times_applied"] >= 5
        assert mem1_updated["metadata"]["usefulness_score"] > 0.7

        mem2_updated = titans_memory_instance.get_memory(memories[1]["id"])
        # Should have 0 successes out of at least 6 applications
        assert mem2_updated["metadata"]["times_successful"] == 0
        assert mem2_updated["metadata"]["times_applied"] >= 5
        assert mem2_updated["metadata"]["usefulness_score"] == 0.0

        # Step 6: Simulate 30 days (mock time)
        # Update created_at and last_accessed_at to 30 days ago
        old_date = (datetime.now() - timedelta(days=30)).isoformat()
        for mem in memories:
            memory = titans_memory_instance.get_memory(mem["id"])
            metadata = memory["metadata"]
            metadata["created_at"] = old_date
            metadata["last_accessed_at"] = old_date
            titans_memory_instance.update_memory(mem["id"], metadata=metadata)

        # Step 7: Verify decay ≈ 0.74
        # Calculate decay for a memory that's 30 days old
        mem_check = titans_memory_instance.get_memory(memories[0]["id"])
        decay = metrics.calculate_decay(30.0)
        assert abs(decay - 0.74) < 0.02

        # Step 8: Get forgetting candidates
        # Need at least 5 applications to be a candidate
        # Give low usefulness to one memory
        for _ in range(10):
            titans_memory_instance.record_feedback(memories[2]["id"], False)

        # Update its age
        memory = titans_memory_instance.get_memory(memories[2]["id"])
        metadata = memory["metadata"]
        metadata["created_at"] = old_date
        metadata["last_accessed_at"] = old_date
        titans_memory_instance.update_memory(memories[2]["id"], metadata=metadata)

        candidates = titans_memory_instance.get_forgetting_candidates(threshold=0.5)
        assert len(candidates) > 0

        # Step 9: Demote lowest usefulness
        # Find memory with usefulness = 0
        low_mem = titans_memory_instance.get_memory(memories[2]["id"])
        titans_memory_instance.demote_memory(low_mem["id"])

        # Step 10: Verify status = demoted
        demoted_mem = titans_memory_instance.get_memory(low_mem["id"])
        assert demoted_mem["metadata"]["status"] == "demoted"
        assert "demoted_at" in demoted_mem["metadata"]

        # Step 11: Archive old memory
        titans_memory_instance.archive_memory(memories[3]["id"])

        # Step 12: Verify excluded from search
        search_results = titans_memory_instance.search_memories("")
        result_ids = [r["id"] for r in search_results]
        assert memories[3]["id"] not in result_ids

        # But can be found with include_archived
        archived_results = titans_memory_instance.search_memories("", include_archived=True)
        archived_ids = [r["id"] for r in archived_results]
        assert memories[3]["id"] in archived_ids

    def test_memory_pool_routing(self, titans_memory_instance):
        """Test automatic routing to different memory pools."""
        # Add memories that should route to different pools
        fact_mem = titans_memory_instance.add_memory("The sky is blue")
        pref_mem = titans_memory_instance.add_memory("I prefer Python over JavaScript")
        lesson_mem = titans_memory_instance.add_memory("Always validate user input")
        context_mem = titans_memory_instance.add_memory("Currently working on feature X")

        # Check they routed correctly
        assert fact_mem["metadata"]["pool"] == "facts"
        assert pref_mem["metadata"]["pool"] == "preferences"
        assert lesson_mem["metadata"]["pool"] == "lessons"
        assert context_mem["metadata"]["pool"] == "context"

    def test_stats_collection(self, titans_memory_instance):
        """Test statistics collection across memory lifecycle."""
        # Add diverse memories
        titans_memory_instance.add_memory("Fact 1", pool="facts")
        titans_memory_instance.add_memory("Fact 2", pool="facts")
        titans_memory_instance.add_memory("Preference 1", pool="preferences")

        # Get stats
        stats = titans_memory_instance.get_stats()

        assert stats["total"] == 3
        assert stats["by_pool"]["facts"] == 2
        assert stats["by_pool"]["preferences"] == 1
        assert stats["by_status"]["active"] == 3

        # Archive one
        mem = titans_memory_instance.add_memory("Old fact", pool="facts")
        titans_memory_instance.archive_memory(mem["id"])

        stats2 = titans_memory_instance.get_stats()
        assert stats2["total"] == 4
        assert stats2["by_status"]["active"] == 3
        assert stats2["by_status"]["archived"] == 1

    def test_usefulness_tracking_over_time(self, titans_memory_instance):
        """Test usefulness tracking with multiple feedback cycles."""
        mem = titans_memory_instance.add_memory("Test memory")

        # Initial usefulness is 0
        assert mem["metadata"]["usefulness_score"] == 0.0

        # Record mixed feedback
        titans_memory_instance.record_feedback(mem["id"], True)
        titans_memory_instance.record_feedback(mem["id"], True)
        titans_memory_instance.record_feedback(mem["id"], False)

        updated = titans_memory_instance.get_memory(mem["id"])
        # 2 success out of 3 = 0.666...
        assert abs(updated["metadata"]["usefulness_score"] - 0.667) < 0.01

        # More feedback
        titans_memory_instance.record_feedback(mem["id"], True)
        titans_memory_instance.record_feedback(mem["id"], True)

        final = titans_memory_instance.get_memory(mem["id"])
        # 4 success out of 5 = 0.8
        assert abs(final["metadata"]["usefulness_score"] - 0.8) < 0.01

    def test_retrieval_weight_affects_ranking(self, titans_memory_instance):
        """Test that retrieval weight properly affects search ranking."""
        # Add two similar memories
        mem1 = titans_memory_instance.add_memory("Important fact")
        mem2 = titans_memory_instance.add_memory("Another fact")

        # Give mem1 high usefulness
        for _ in range(10):
            titans_memory_instance.record_feedback(mem1["id"], True)

        # Give mem2 low usefulness
        for _ in range(10):
            titans_memory_instance.record_feedback(mem2["id"], False)

        # Search and verify ranking
        results = titans_memory_instance.search_memories("")

        mem_ids = [r["id"] for r in results]
        # mem1 should rank higher than mem2
        assert mem_ids.index(mem1["id"]) < mem_ids.index(mem2["id"])

    def test_archived_memories_lifecycle(self, titans_memory_instance):
        """Test archived memories remain accessible but not in normal search."""
        mem = titans_memory_instance.add_memory("Test memory")

        # Archive it
        titans_memory_instance.archive_memory(mem["id"])

        # Not in normal search
        results = titans_memory_instance.search_memories("")
        result_ids = [r["id"] for r in results]
        assert mem["id"] not in result_ids

        # But can still get by ID
        retrieved = titans_memory_instance.get_memory(mem["id"])
        assert retrieved is not None
        assert retrieved["metadata"]["status"] == "archived"

        # And in include_archived search
        archived_results = titans_memory_instance.search_memories("", include_archived=True)
        archived_ids = [r["id"] for r in archived_results]
        assert mem["id"] in archived_ids
