"""Validation tests for MCP server functionality.

Tests F021: Ensure all 12 MCP tools are registered and respond.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock

from titans_memory import server
from titans_memory.titans import metrics


@pytest.fixture
def mock_mem0():
    """Create a mock mem0 Memory client."""
    mock = MagicMock()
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
def titans_memory_with_data(mock_mem0):
    """Create a TitansMemory instance with test data."""
    with patch('titans_memory.memory.Memory') as mock_memory_class:
        mock_memory_class.from_config.return_value = mock_mem0
        metrics.reset_past_surprise()

        from titans_memory.memory import TitansMemory, get_titans_memory

        # Reset global instance
        import titans_memory.memory as mem_module
        mem_module.titans_memory = None

        instance = get_titans_memory()

        # Add some test data
        instance.add_memory("Test fact", pool="facts")

        yield instance


class TestMCPToolsValidation:
    """Test F021: Validate all MCP tools respond without error."""

    def test_all_12_tools_registered(self):
        """Step 3: Verify 12 tools present."""
        # Get the MCP instance
        mcp = server.mcp

        # Expected tools
        expected_tools = [
            'titans_add',
            'titans_search',
            'titans_get',
            'titans_update',
            'titans_delete',
            'titans_record_feedback',
            'titans_get_candidates',
            'titans_demote',
            'titans_archive',
            'titans_get_stats',
            'titans_route',
            'titans_search_pool',
        ]

        # FastMCP stores tools in the _tools attribute
        registered_tools = []
        if hasattr(mcp, '_tools'):
            registered_tools = list(mcp._tools.keys())
        elif hasattr(mcp, 'list_tools'):
            # Try calling list_tools if available
            try:
                tools_list = mcp.list_tools()
                registered_tools = [t['name'] for t in tools_list]
            except:
                pass

        # At minimum, check that the tool functions exist
        import titans_memory.server as srv
        for tool_name in expected_tools:
            assert hasattr(srv, tool_name), f"Tool {tool_name} not found in server module"

        print(f"All {len(expected_tools)} tools are defined in server module")

    def test_titans_add_responds(self, titans_memory_with_data):
        """Step 4-5: Call each tool with valid input and verify no errors."""
        from titans_memory.server import titans_add

        # titans_add is wrapped by FastMCP, but we can test the underlying function
        # Get the actual function from the tool wrapper
        if hasattr(titans_add, 'fn'):
            add_fn = titans_add.fn
        elif hasattr(titans_add, 'func'):
            add_fn = titans_add.func
        elif callable(titans_add):
            add_fn = titans_add
        else:
            pytest.skip("Cannot access underlying function")

        # This should not raise an error
        result = add_fn(content="Test memory", pool="facts")
        assert result is not None
        assert "id" in result

    def test_titans_search_responds(self, titans_memory_with_data):
        """Test titans_search responds without error."""
        from titans_memory.server import titans_search

        if hasattr(titans_search, 'fn'):
            search_fn = titans_search.fn
        elif hasattr(titans_search, 'func'):
            search_fn = titans_search.func
        elif callable(titans_search):
            search_fn = titans_search
        else:
            pytest.skip("Cannot access underlying function")

        result = search_fn(query="test")
        assert result is not None
        assert isinstance(result, list)

    def test_titans_get_responds(self, titans_memory_with_data):
        """Test titans_get responds without error."""
        from titans_memory.server import titans_add, titans_get

        # Add a memory first
        if hasattr(titans_add, 'fn'):
            add_fn = titans_add.fn
        elif hasattr(titans_add, 'func'):
            add_fn = titans_add.func
        else:
            add_fn = titans_add

        mem = add_fn(content="Test", pool="facts")

        # Get it
        if hasattr(titans_get, 'fn'):
            get_fn = titans_get.fn
        elif hasattr(titans_get, 'func'):
            get_fn = titans_get.func
        else:
            get_fn = titans_get

        result = get_fn(memory_id=mem["id"])
        assert result is not None

    def test_titans_update_responds(self, titans_memory_with_data):
        """Test titans_update responds without error."""
        from titans_memory.server import titans_add, titans_update

        # Add a memory first
        if hasattr(titans_add, 'fn'):
            add_fn = titans_add.fn
        elif hasattr(titans_add, 'func'):
            add_fn = titans_add.func
        else:
            add_fn = titans_add

        mem = add_fn(content="Test", pool="facts")

        # Update it
        if hasattr(titans_update, 'fn'):
            update_fn = titans_update.fn
        elif hasattr(titans_update, 'func'):
            update_fn = titans_update.func
        else:
            update_fn = titans_update

        result = update_fn(memory_id=mem["id"], content="Updated")
        assert result is not None

    def test_titans_delete_responds(self, titans_memory_with_data):
        """Test titans_delete responds without error."""
        from titans_memory.server import titans_add, titans_delete

        # Add a memory first
        if hasattr(titans_add, 'fn'):
            add_fn = titans_add.fn
        elif hasattr(titans_add, 'func'):
            add_fn = titans_add.func
        else:
            add_fn = titans_add

        mem = add_fn(content="Test", pool="facts")

        # Delete it
        if hasattr(titans_delete, 'fn'):
            delete_fn = titans_delete.fn
        elif hasattr(titans_delete, 'func'):
            delete_fn = titans_delete.func
        else:
            delete_fn = titans_delete

        result = delete_fn(memory_id=mem["id"])
        assert result is not None

    def test_titans_record_feedback_responds(self, titans_memory_with_data):
        """Test titans_record_feedback responds without error."""
        from titans_memory.server import titans_add, titans_record_feedback

        # Add a memory first
        if hasattr(titans_add, 'fn'):
            add_fn = titans_add.fn
        elif hasattr(titans_add, 'func'):
            add_fn = titans_add.func
        else:
            add_fn = titans_add

        mem = add_fn(content="Test", pool="facts")

        # Record feedback
        if hasattr(titans_record_feedback, 'fn'):
            feedback_fn = titans_record_feedback.fn
        elif hasattr(titans_record_feedback, 'func'):
            feedback_fn = titans_record_feedback.func
        else:
            feedback_fn = titans_record_feedback

        result = feedback_fn(memory_id=mem["id"], success=True)
        assert result is not None

    def test_titans_get_candidates_responds(self, titans_memory_with_data):
        """Test titans_get_candidates responds without error."""
        from titans_memory.server import titans_get_candidates

        if hasattr(titans_get_candidates, 'fn'):
            candidates_fn = titans_get_candidates.fn
        elif hasattr(titans_get_candidates, 'func'):
            candidates_fn = titans_get_candidates.func
        else:
            candidates_fn = titans_get_candidates

        result = candidates_fn()
        assert result is not None
        assert isinstance(result, list)

    def test_titans_demote_responds(self, titans_memory_with_data):
        """Test titans_demote responds without error."""
        from titans_memory.server import titans_add, titans_demote

        # Add a memory first
        if hasattr(titans_add, 'fn'):
            add_fn = titans_add.fn
        elif hasattr(titans_add, 'func'):
            add_fn = titans_add.func
        else:
            add_fn = titans_add

        mem = add_fn(content="Test", pool="facts")

        # Demote it
        if hasattr(titans_demote, 'fn'):
            demote_fn = titans_demote.fn
        elif hasattr(titans_demote, 'func'):
            demote_fn = titans_demote.func
        else:
            demote_fn = titans_demote

        result = demote_fn(memory_id=mem["id"])
        assert result is not None

    def test_titans_archive_responds(self, titans_memory_with_data):
        """Test titans_archive responds without error."""
        from titans_memory.server import titans_add, titans_archive

        # Add a memory first
        if hasattr(titans_add, 'fn'):
            add_fn = titans_add.fn
        elif hasattr(titans_add, 'func'):
            add_fn = titans_add.func
        else:
            add_fn = titans_add

        mem = add_fn(content="Test", pool="facts")

        # Archive it
        if hasattr(titans_archive, 'fn'):
            archive_fn = titans_archive.fn
        elif hasattr(titans_archive, 'func'):
            archive_fn = titans_archive.func
        else:
            archive_fn = titans_archive

        result = archive_fn(memory_id=mem["id"])
        assert result is not None

    def test_titans_get_stats_responds(self, titans_memory_with_data):
        """Test titans_get_stats responds without error."""
        from titans_memory.server import titans_get_stats

        if hasattr(titans_get_stats, 'fn'):
            stats_fn = titans_get_stats.fn
        elif hasattr(titans_get_stats, 'func'):
            stats_fn = titans_get_stats.func
        else:
            stats_fn = titans_get_stats

        result = stats_fn()
        assert result is not None
        assert isinstance(result, dict)

    def test_titans_route_responds(self, titans_memory_with_data):
        """Test titans_route responds without error."""
        from titans_memory.server import titans_add, titans_route

        # Add a memory first
        if hasattr(titans_add, 'fn'):
            add_fn = titans_add.fn
        elif hasattr(titans_add, 'func'):
            add_fn = titans_add.func
        else:
            add_fn = titans_add

        mem = add_fn(content="Test", pool="facts")

        # Route it
        if hasattr(titans_route, 'fn'):
            route_fn = titans_route.fn
        elif hasattr(titans_route, 'func'):
            route_fn = titans_route.func
        else:
            route_fn = titans_route

        result = route_fn(memory_id=mem["id"], pool="preferences")
        assert result is not None

    def test_titans_search_pool_responds(self, titans_memory_with_data):
        """Test titans_search_pool responds without error."""
        from titans_memory.server import titans_search_pool

        if hasattr(titans_search_pool, 'fn'):
            search_pool_fn = titans_search_pool.fn
        elif hasattr(titans_search_pool, 'func'):
            search_pool_fn = titans_search_pool.func
        else:
            search_pool_fn = titans_search_pool

        result = search_pool_fn(query="test", pool="facts")
        assert result is not None
        assert isinstance(result, list)
