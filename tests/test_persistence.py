"""Tests for F022: Persistence validation.

Tests that memories survive server restart (simulated by recreating TitansMemory instance).
"""

import pytest
from datetime import datetime
from unittest.mock import Mock, patch
from titans_memory.memory import TitansMemory


class TestPersistence:
    """Test persistence across server restarts."""

    @pytest.fixture
    def mock_mem0(self):
        """Create a mock mem0 Memory client with in-memory persistence."""
        # This simulates mem0ai's persistence by keeping state across instance recreation
        storage = {}

        def create_mock_memory(config=None):
            # Accept config parameter (ignored in mock)
            mock = Mock()

            def add(content, user_id=None, metadata=None):
                memory_id = f"mem_{len(storage) + 1}"
                storage[memory_id] = {
                    "id": memory_id,
                    "content": content,
                    "user_id": user_id,
                    "metadata": metadata or {},
                }
                return {"id": memory_id}

            def get(memory_id):
                if memory_id in storage:
                    return storage[memory_id]
                raise ValueError(f"Memory {memory_id} not found")

            def search(query, user_id=None, limit=10):
                # Simple search: return all memories
                return list(storage.values())[:limit]

            def get_all(user_id=None):
                return list(storage.values())

            def update(memory_id, data=None, metadata=None):
                if memory_id not in storage:
                    raise ValueError(f"Memory {memory_id} not found")
                if data:
                    storage[memory_id]["content"] = data
                if metadata:
                    storage[memory_id]["metadata"] = metadata
                return storage[memory_id]

            def delete(memory_id):
                if memory_id in storage:
                    del storage[memory_id]

            mock.add = add
            mock.get = get
            mock.search = search
            mock.get_all = get_all
            mock.update = update
            mock.delete = delete

            return mock

        return create_mock_memory

    def test_persistence_across_instance_recreation(self, mock_mem0):
        """Test that memories survive TitansMemory instance recreation.

        This simulates server restart by:
        1. Creating TitansMemory instance
        2. Adding memory
        3. Destroying instance
        4. Creating new TitansMemory instance
        5. Verifying memory exists
        """
        with patch("titans_memory.memory.Memory.from_config", side_effect=mock_mem0):
            # Step 1: Create first instance and add memory
            memory1 = TitansMemory()

            # Step 2: Add memory
            content = "User prefers Python over JavaScript"
            result = memory1.add_memory(content, pool="preferences")
            memory_id = result["id"]

            # Verify memory was added
            assert memory_id is not None
            assert result["content"] == content
            assert result["metadata"]["pool"] == "preferences"

            # Step 3: Destroy first instance (simulates server stop)
            del memory1

            # Step 4: Create new instance (simulates server start)
            memory2 = TitansMemory()

            # Step 5: Search for memory
            results = memory2.search_memories("Python JavaScript")

            # Verify memory exists with all TITANS metrics
            assert len(results) > 0
            found = False
            for mem in results:
                if mem["id"] == memory_id:
                    found = True
                    assert mem["content"] == content
                    metadata = mem["metadata"]
                    assert metadata["pool"] == "preferences"
                    assert "surprise_score" in metadata
                    assert "times_applied" in metadata
                    assert "usefulness_score" in metadata
                    assert "status" in metadata
                    break

            assert found, "Memory not found after instance recreation"

    def test_persistence_preserves_titans_metadata(self, mock_mem0):
        """Test that all TITANS metadata survives instance recreation."""
        with patch("titans_memory.memory.Memory.from_config", side_effect=mock_mem0):
            # Create first instance
            memory1 = TitansMemory()

            # Add memory
            result = memory1.add_memory(
                "Always run pytest before committing",
                pool="lessons"
            )
            memory_id = result["id"]

            # Record feedback to update metrics
            memory1.record_feedback(memory_id, success=True)
            memory1.record_feedback(memory_id, success=True)
            memory1.record_feedback(memory_id, success=False)

            # Get current state
            mem_before = memory1.get_memory(memory_id)
            metadata_before = mem_before["metadata"]

            # Destroy and recreate
            del memory1
            memory2 = TitansMemory()

            # Get memory from new instance
            mem_after = memory2.get_memory(memory_id)
            metadata_after = mem_after["metadata"]

            # Verify all TITANS metadata preserved
            assert metadata_after["pool"] == metadata_before["pool"]
            assert metadata_after["surprise_score"] == metadata_before["surprise_score"]
            assert metadata_after["times_applied"] == metadata_before["times_applied"]
            assert metadata_after["times_successful"] == metadata_before["times_successful"]
            assert metadata_after["usefulness_score"] == metadata_before["usefulness_score"]
            assert metadata_after["status"] == metadata_before["status"]

    def test_persistence_preserves_lifecycle_states(self, mock_mem0):
        """Test that memory lifecycle states (demoted, archived) survive restart."""
        with patch("titans_memory.memory.Memory.from_config", side_effect=mock_mem0):
            # Create first instance
            memory1 = TitansMemory()

            # Add three memories
            mem1 = memory1.add_memory("Memory 1", pool="facts")
            mem2 = memory1.add_memory("Memory 2", pool="facts")
            mem3 = memory1.add_memory("Memory 3", pool="facts")

            # Demote first memory
            memory1.demote_memory(mem1["id"])

            # Archive second memory
            memory1.archive_memory(mem2["id"])

            # Third stays active

            # Destroy and recreate
            del memory1
            memory2 = TitansMemory()

            # Verify states preserved
            m1 = memory2.get_memory(mem1["id"])
            assert m1["metadata"]["status"] == "demoted"
            assert "demoted_at" in m1["metadata"]

            m2 = memory2.get_memory(mem2["id"])
            assert m2["metadata"]["status"] == "archived"
            assert "archived_at" in m2["metadata"]

            m3 = memory2.get_memory(mem3["id"])
            assert m3["metadata"]["status"] == "active"

    def test_persistence_with_multiple_pools(self, mock_mem0):
        """Test that memories in different pools survive restart."""
        with patch("titans_memory.memory.Memory.from_config", side_effect=mock_mem0):
            # Create first instance
            memory1 = TitansMemory()

            # Add memories to different pools
            memories = [
                memory1.add_memory("Fact 1", pool="facts"),
                memory1.add_memory("Preference 1", pool="preferences"),
                memory1.add_memory("Lesson 1", pool="lessons"),
                memory1.add_memory("Context 1", pool="context"),
            ]

            # Destroy and recreate
            del memory1
            memory2 = TitansMemory()

            # Verify all pools preserved
            for mem in memories:
                retrieved = memory2.get_memory(mem["id"])
                assert retrieved is not None
                assert retrieved["metadata"]["pool"] == mem["metadata"]["pool"]

    def test_persistence_stats_accurate_after_restart(self, mock_mem0):
        """Test that stats are accurate after restart."""
        with patch("titans_memory.memory.Memory.from_config", side_effect=mock_mem0):
            # Create first instance
            memory1 = TitansMemory()

            # Add diverse memories
            memory1.add_memory("Fact 1", pool="facts")
            memory1.add_memory("Fact 2", pool="facts")
            memory1.add_memory("Preference 1", pool="preferences")
            m4 = memory1.add_memory("Lesson 1", pool="lessons")

            # Demote one
            memory1.demote_memory(m4["id"])

            # Get stats before restart
            stats_before = memory1.get_stats()

            # Destroy and recreate
            del memory1
            memory2 = TitansMemory()

            # Get stats after restart
            stats_after = memory2.get_stats()

            # Verify stats match
            assert stats_after["total"] == stats_before["total"]
            assert stats_after["by_pool"] == stats_before["by_pool"]
            assert stats_after["by_status"] == stats_before["by_status"]
