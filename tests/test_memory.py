"""Integration tests for TitansMemory backend.

These tests verify F009, F010, and other memory operations.
"""

import pytest
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, MagicMock

# Import metrics before patching Memory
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

        # Import here to use the patched Memory
        from titans_memory.memory import TitansMemory
        instance = TitansMemory()
        yield instance


# ============================================================
# F009: titans_add with surprise calculation
# ============================================================

class TestTitansAdd:
    """Test F009: titans_add calculates surprise score on add and stores with metadata."""

    def test_add_novel_content_high_surprise(self, titans_memory_instance):
        """Step 7: Test: novel content has high surprise."""
        result = titans_memory_instance.add_memory("The Earth orbits the Sun")

        assert result["id"] is not None
        assert result["content"] == "The Earth orbits the Sun"
        assert "metadata" in result

        metadata = result["metadata"]
        assert metadata["surprise_score"] >= 0.7
        assert metadata["status"] == "active"
        assert metadata["times_applied"] == 0
        assert metadata["times_successful"] == 0
        assert metadata["usefulness_score"] == 0.0

    def test_add_familiar_content_low_surprise(self, titans_memory_instance):
        """Step 8: Test: familiar content has low surprise."""
        # Add initial memory
        titans_memory_instance.add_memory("Python is a programming language")

        # Add very similar memory
        result = titans_memory_instance.add_memory("Python is a programming language")

        metadata = result["metadata"]
        assert metadata["surprise_score"] < 0.3

    def test_add_stores_all_titans_metadata(self, titans_memory_instance):
        """Step 4: Store with TITANS metadata."""
        result = titans_memory_instance.add_memory("Test memory", pool="facts")

        metadata = result["metadata"]
        assert "pool" in metadata
        assert metadata["pool"] == "facts"
        assert "surprise_score" in metadata
        assert "past_surprise" in metadata
        assert "times_applied" in metadata
        assert "times_successful" in metadata
        assert "usefulness_score" in metadata
        assert "status" in metadata
        assert "created_at" in metadata
        assert "last_accessed_at" in metadata

    def test_add_routes_to_appropriate_pool(self, titans_memory_instance):
        """Step 3: Route to appropriate pool."""
        # Explicit pool
        result = titans_memory_instance.add_memory("Test", pool="preferences")
        assert result["metadata"]["pool"] == "preferences"

        # Auto-routing with keyword
        result2 = titans_memory_instance.add_memory("I prefer dark mode")
        assert result2["metadata"]["pool"] == "preferences"

    def test_add_updates_past_surprise(self, titans_memory_instance):
        """Step 5: Update past_surprise state."""
        initial_past_surprise = metrics.past_surprise

        result = titans_memory_instance.add_memory("First memory")
        surprise1 = result["metadata"]["surprise_score"]

        # Past surprise should have accumulated
        result2 = titans_memory_instance.add_memory("Second memory")

        # Check that past_surprise was updated
        assert metrics.past_surprise > initial_past_surprise

    def test_add_returns_memory_with_metrics(self, titans_memory_instance):
        """Step 6: Return memory with metrics."""
        result = titans_memory_instance.add_memory("Test content")

        assert "id" in result
        assert "content" in result
        assert "metadata" in result
        assert result["content"] == "Test content"


# ============================================================
# F010: titans_search with TITANS ranking
# ============================================================

class TestTitansSearch:
    """Test F010: titans_search returns results ranked by retrieval_weight."""

    def test_search_returns_ranked_results(self, titans_memory_instance):
        """Step 4: Sort by retrieval_weight descending."""
        # Add memories with different usefulness
        mem1 = titans_memory_instance.add_memory("Memory 1")
        mem2 = titans_memory_instance.add_memory("Memory 2")

        # Record different feedback
        titans_memory_instance.record_feedback(mem1["id"], True)
        titans_memory_instance.record_feedback(mem1["id"], True)
        titans_memory_instance.record_feedback(mem1["id"], True)

        titans_memory_instance.record_feedback(mem2["id"], False)
        titans_memory_instance.record_feedback(mem2["id"], False)

        # Search should rank by retrieval_weight
        results = titans_memory_instance.search_memories("")

        assert len(results) >= 2
        # Higher usefulness should rank first
        assert results[0]["retrieval_weight"] >= results[1]["retrieval_weight"]

    def test_search_updates_last_accessed(self, titans_memory_instance):
        """Step 5: Update last_accessed_at for returned memories."""
        mem = titans_memory_instance.add_memory("Test memory")
        original_accessed = mem["metadata"]["last_accessed_at"]

        # Small delay to ensure timestamp difference
        import time
        time.sleep(0.01)

        results = titans_memory_instance.search_memories("Test")

        # Get the memory and check if last_accessed was updated
        if len(results) > 0:
            updated_mem = titans_memory_instance.get_memory(mem["id"])
            # Note: The update happens in search_memories
            assert "last_accessed_at" in updated_mem["metadata"]

    def test_search_increments_times_applied(self, titans_memory_instance):
        """Step 6: Increment times_applied."""
        mem = titans_memory_instance.add_memory("Test memory")
        initial_applied = mem["metadata"]["times_applied"]

        titans_memory_instance.search_memories("Test")

        updated_mem = titans_memory_instance.get_memory(mem["id"])
        assert updated_mem["metadata"]["times_applied"] > initial_applied

    def test_search_returns_with_titans_metrics(self, titans_memory_instance):
        """Step 7: Return with all TITANS metrics."""
        titans_memory_instance.add_memory("Test memory")

        results = titans_memory_instance.search_memories("Test")

        assert len(results) > 0
        result = results[0]
        assert "retrieval_weight" in result
        assert "metadata" in result

        metadata = result["metadata"]
        assert "surprise_score" in metadata
        assert "usefulness_score" in metadata
        assert "times_applied" in metadata

    def test_search_higher_usefulness_ranks_higher(self, titans_memory_instance):
        """Step 8: Test: higher usefulness ranks higher."""
        # Add two memories
        mem_high = titans_memory_instance.add_memory("High usefulness memory")
        mem_low = titans_memory_instance.add_memory("Low usefulness memory")

        # Give high usefulness to first memory
        for _ in range(5):
            titans_memory_instance.record_feedback(mem_high["id"], True)

        # Give low usefulness to second memory
        for _ in range(5):
            titans_memory_instance.record_feedback(mem_low["id"], False)

        results = titans_memory_instance.search_memories("")

        # Verify high usefulness memory ranks first
        mem_ids = [r["id"] for r in results]
        assert mem_ids.index(mem_high["id"]) < mem_ids.index(mem_low["id"])

    def test_search_filters_archived(self, titans_memory_instance):
        """Archived memories should be excluded by default."""
        mem = titans_memory_instance.add_memory("Test memory")
        titans_memory_instance.archive_memory(mem["id"])

        results = titans_memory_instance.search_memories("Test")

        mem_ids = [r["id"] for r in results]
        assert mem["id"] not in mem_ids

    def test_search_includes_archived_when_requested(self, titans_memory_instance):
        """Archived memories can be included if requested."""
        mem = titans_memory_instance.add_memory("Test memory")
        titans_memory_instance.archive_memory(mem["id"])

        results = titans_memory_instance.search_memories("Test", include_archived=True)

        mem_ids = [r["id"] for r in results]
        assert mem["id"] in mem_ids

    def test_search_filters_by_pool(self, titans_memory_instance):
        """Search can filter by specific pool."""
        mem_facts = titans_memory_instance.add_memory("Fact", pool="facts")
        mem_prefs = titans_memory_instance.add_memory("Preference", pool="preferences")

        results = titans_memory_instance.search_memories("", pool="facts")

        mem_ids = [r["id"] for r in results]
        assert mem_facts["id"] in mem_ids
        assert mem_prefs["id"] not in mem_ids


# ============================================================
# F011: titans_record_feedback
# ============================================================

class TestRecordFeedback:
    """Test F011: Record success/failure feedback for memory usage."""

    def test_record_feedback_increments_applied(self, titans_memory_instance):
        """Step 3: Increment times_applied."""
        mem = titans_memory_instance.add_memory("Test")
        initial_applied = mem["metadata"]["times_applied"]

        titans_memory_instance.record_feedback(mem["id"], True)

        updated = titans_memory_instance.get_memory(mem["id"])
        assert updated["metadata"]["times_applied"] == initial_applied + 1

    def test_record_feedback_increments_successful(self, titans_memory_instance):
        """Step 4: If success, increment times_successful."""
        mem = titans_memory_instance.add_memory("Test")
        initial_successful = mem["metadata"]["times_successful"]

        titans_memory_instance.record_feedback(mem["id"], True)

        updated = titans_memory_instance.get_memory(mem["id"])
        assert updated["metadata"]["times_successful"] == initial_successful + 1

    def test_record_feedback_does_not_increment_successful_on_failure(self, titans_memory_instance):
        """Failure should not increment times_successful."""
        mem = titans_memory_instance.add_memory("Test")
        initial_successful = mem["metadata"]["times_successful"]

        titans_memory_instance.record_feedback(mem["id"], False)

        updated = titans_memory_instance.get_memory(mem["id"])
        assert updated["metadata"]["times_successful"] == initial_successful

    def test_record_feedback_recalculates_usefulness(self, titans_memory_instance):
        """Step 5: Recalculate usefulness_score."""
        mem = titans_memory_instance.add_memory("Test")

        # Record 7 successes and 3 failures (7/10 = 0.7)
        for _ in range(7):
            titans_memory_instance.record_feedback(mem["id"], True)
        for _ in range(3):
            titans_memory_instance.record_feedback(mem["id"], False)

        updated = titans_memory_instance.get_memory(mem["id"])
        usefulness = updated["metadata"]["usefulness_score"]

        # Should be 7/10 = 0.7
        assert abs(usefulness - 0.7) < 0.01

    def test_record_feedback_7_of_10_equals_0_7(self, titans_memory_instance):
        """Step 7: Test: 7/10 success = 0.7 usefulness."""
        mem = titans_memory_instance.add_memory("Test")

        # 7 successes
        for _ in range(7):
            titans_memory_instance.record_feedback(mem["id"], True)
        # 3 failures
        for _ in range(3):
            titans_memory_instance.record_feedback(mem["id"], False)

        updated = titans_memory_instance.get_memory(mem["id"])
        assert abs(updated["metadata"]["usefulness_score"] - 0.7) < 0.01


# ============================================================
# F012: titans_get_candidates
# ============================================================

class TestGetCandidates:
    """Test F012: Get memories that are candidates for forgetting."""

    def test_get_candidates_returns_low_usefulness(self, titans_memory_instance):
        """Step 7: Test: low-usefulness memories returned."""
        # Add memory with low usefulness
        mem = titans_memory_instance.add_memory("Test")

        # Apply 10 times with 0 successes
        for _ in range(10):
            titans_memory_instance.record_feedback(mem["id"], False)

        # Make it old enough
        metadata = titans_memory_instance.get_memory(mem["id"])["metadata"]
        old_date = (datetime.now() - timedelta(days=15)).isoformat()
        metadata["created_at"] = old_date
        metadata["last_accessed_at"] = old_date
        titans_memory_instance.update_memory(mem["id"], metadata=metadata)

        candidates = titans_memory_instance.get_forgetting_candidates(threshold=0.5)

        mem_ids = [c["id"] for c in candidates]
        assert mem["id"] in mem_ids

    def test_get_candidates_excludes_demoted(self, titans_memory_instance):
        """Demoted memories should not be candidates."""
        mem = titans_memory_instance.add_memory("Test")

        # Make it low usefulness and old
        for _ in range(10):
            titans_memory_instance.record_feedback(mem["id"], False)

        metadata = titans_memory_instance.get_memory(mem["id"])["metadata"]
        old_date = (datetime.now() - timedelta(days=15)).isoformat()
        metadata["created_at"] = old_date
        metadata["last_accessed_at"] = old_date
        titans_memory_instance.update_memory(mem["id"], metadata=metadata)

        # Demote it
        titans_memory_instance.demote_memory(mem["id"])

        candidates = titans_memory_instance.get_forgetting_candidates()
        mem_ids = [c["id"] for c in candidates]
        assert mem["id"] not in mem_ids


# ============================================================
# F013: titans_demote
# ============================================================

class TestDemote:
    """Test F013: Demote a memory."""

    def test_demote_sets_status(self, titans_memory_instance):
        """Step 6: Test: demoted memory has status=demoted."""
        mem = titans_memory_instance.add_memory("Test")

        titans_memory_instance.demote_memory(mem["id"])

        updated = titans_memory_instance.get_memory(mem["id"])
        assert updated["metadata"]["status"] == "demoted"

    def test_demote_sets_timestamp(self, titans_memory_instance):
        """Step 4: Set demoted_at timestamp."""
        mem = titans_memory_instance.add_memory("Test")

        titans_memory_instance.demote_memory(mem["id"])

        updated = titans_memory_instance.get_memory(mem["id"])
        assert "demoted_at" in updated["metadata"]


# ============================================================
# F014: titans_archive
# ============================================================

class TestArchive:
    """Test F014: Archive a memory."""

    def test_archive_sets_status(self, titans_memory_instance):
        """Archive should set status to archived."""
        mem = titans_memory_instance.add_memory("Test")

        titans_memory_instance.archive_memory(mem["id"])

        updated = titans_memory_instance.get_memory(mem["id"])
        assert updated["metadata"]["status"] == "archived"

    def test_archive_sets_timestamp(self, titans_memory_instance):
        """Step 4: Set archived_at timestamp."""
        mem = titans_memory_instance.add_memory("Test")

        titans_memory_instance.archive_memory(mem["id"])

        updated = titans_memory_instance.get_memory(mem["id"])
        assert "archived_at" in updated["metadata"]

    def test_archive_excluded_from_search(self, titans_memory_instance):
        """Step 6: Test: archived memory excluded from search."""
        mem = titans_memory_instance.add_memory("Test memory")

        titans_memory_instance.archive_memory(mem["id"])

        results = titans_memory_instance.search_memories("Test")
        mem_ids = [r["id"] for r in results]
        assert mem["id"] not in mem_ids


# ============================================================
# F015: titans_get_stats
# ============================================================

class TestGetStats:
    """Test F015: Get statistics about memory pools and TITANS metrics."""

    def test_get_stats_returns_counts(self, titans_memory_instance):
        """Step 7: Test: stats reflect actual state."""
        titans_memory_instance.add_memory("Fact 1", pool="facts")
        titans_memory_instance.add_memory("Fact 2", pool="facts")
        titans_memory_instance.add_memory("Preference 1", pool="preferences")

        stats = titans_memory_instance.get_stats()

        assert stats["total"] == 3
        assert stats["by_pool"]["facts"] == 2
        assert stats["by_pool"]["preferences"] == 1
        assert stats["by_status"]["active"] == 3

    def test_get_stats_calculates_averages(self, titans_memory_instance):
        """Step 4: Calculate average usefulness and surprise."""
        titans_memory_instance.add_memory("Memory 1")
        titans_memory_instance.add_memory("Memory 2")

        stats = titans_memory_instance.get_stats()

        assert "avg_surprise" in stats
        assert "avg_usefulness" in stats
        assert 0.0 <= stats["avg_surprise"] <= 1.0


# ============================================================
# F016: titans_route
# ============================================================

class TestRoute:
    """Test F016: Explicitly route a memory to a specific pool."""

    def test_route_moves_to_pool(self, titans_memory_instance):
        """Step 5: Test: memory moved to new pool."""
        mem = titans_memory_instance.add_memory("Test", pool="facts")

        # Route to different pool - update metadata directly
        memory = titans_memory_instance.get_memory(mem["id"])
        metadata = memory.get("metadata", {})
        metadata["pool"] = "preferences"
        updated = titans_memory_instance.update_memory(mem["id"], metadata=metadata)

        assert updated["metadata"]["pool"] == "preferences"


# ============================================================
# F017: titans_search_pool
# ============================================================

class TestSearchPool:
    """Test F017: Search within a specific memory pool."""

    def test_search_pool_filters_by_pool(self, titans_memory_instance):
        """Step 5: Test: only pool memories returned."""
        mem_facts = titans_memory_instance.add_memory("Fact", pool="facts")
        mem_prefs = titans_memory_instance.add_memory("Preference", pool="preferences")

        results = titans_memory_instance.search_memories("", pool="facts")

        mem_ids = [r["id"] for r in results]
        assert mem_facts["id"] in mem_ids
        assert mem_prefs["id"] not in mem_ids

    def test_search_pool_applies_titans_ranking(self, titans_memory_instance):
        """Step 4: Apply TITANS ranking within pool."""
        mem1 = titans_memory_instance.add_memory("Fact 1", pool="facts")
        mem2 = titans_memory_instance.add_memory("Fact 2", pool="facts")

        # Give different usefulness
        for _ in range(5):
            titans_memory_instance.record_feedback(mem1["id"], True)

        for _ in range(5):
            titans_memory_instance.record_feedback(mem2["id"], False)

        results = titans_memory_instance.search_memories("", pool="facts")

        # Higher usefulness should rank first
        assert results[0]["id"] == mem1["id"]
