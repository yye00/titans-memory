"""FastMCP server for TITANS Memory."""

import logging

from fastmcp import FastMCP

from . import __version__
from .memory import get_titans_memory

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastMCP server
mcp = FastMCP("TITANS Memory")


@mcp.tool()
def titans_add(content: str, pool: str = None, metadata: dict = None) -> dict:
    """Add a memory with TITANS surprise calculation.

    Args:
        content: Memory content to store
        pool: Optional pool (facts, preferences, lessons, context)
        metadata: Optional additional metadata

    Returns:
        Memory with TITANS metrics
    """
    logger.info(f"Adding memory to pool: {pool or 'auto'}")
    return get_titans_memory().add_memory(content, pool=pool, metadata=metadata)


@mcp.tool()
def titans_search(query: str, pool: str = None, limit: int = 10) -> list:
    """Search memories with TITANS ranking.

    Args:
        query: Search query
        pool: Optional pool filter
        limit: Maximum results

    Returns:
        List of memories ranked by retrieval_weight
    """
    logger.info(f"Searching memories: {query}")
    return get_titans_memory().search_memories(query, pool=pool, limit=limit)


@mcp.tool()
def titans_get(memory_id: str) -> dict:
    """Get memory by ID.

    Args:
        memory_id: Memory ID

    Returns:
        Memory dict or None
    """
    return get_titans_memory().get_memory(memory_id)


@mcp.tool()
def titans_update(memory_id: str, content: str = None, metadata: dict = None) -> dict:
    """Update memory content or metadata.

    Args:
        memory_id: Memory ID
        content: Optional new content
        metadata: Optional metadata updates

    Returns:
        Updated memory
    """
    return get_titans_memory().update_memory(memory_id, content=content, metadata=metadata)


@mcp.tool()
def titans_delete(memory_id: str) -> bool:
    """Delete memory by ID.

    Args:
        memory_id: Memory ID

    Returns:
        True if deleted successfully
    """
    return get_titans_memory().delete_memory(memory_id)


@mcp.tool()
def titans_record_feedback(memory_id: str, success: bool) -> dict:
    """Record success/failure feedback for a memory.

    Args:
        memory_id: Memory ID
        success: Whether the memory was useful

    Returns:
        Updated memory with new usefulness score
    """
    return get_titans_memory().record_feedback(memory_id, success)


@mcp.tool()
def titans_get_candidates(threshold: float = None) -> list:
    """Get memories that are candidates for forgetting.

    Args:
        threshold: Optional threshold override (default: 0.3)

    Returns:
        List of candidate memories sorted by retrieval_weight
    """
    return get_titans_memory().get_forgetting_candidates(threshold)


@mcp.tool()
def titans_demote(memory_id: str) -> dict:
    """Demote a memory (reduce priority, keep accessible).

    Args:
        memory_id: Memory ID

    Returns:
        Updated memory with status=demoted
    """
    return get_titans_memory().demote_memory(memory_id)


@mcp.tool()
def titans_archive(memory_id: str) -> dict:
    """Archive a memory (remove from active search).

    Args:
        memory_id: Memory ID

    Returns:
        Updated memory with status=archived
    """
    return get_titans_memory().archive_memory(memory_id)


@mcp.tool()
def titans_get_stats() -> dict:
    """Get statistics about memory pools and TITANS metrics.

    Returns:
        Statistics dict with counts and averages
    """
    return get_titans_memory().get_stats()


@mcp.tool()
def titans_route(memory_id: str, pool: str) -> dict:
    """Explicitly route a memory to a specific pool.

    Args:
        memory_id: Memory ID
        pool: Target pool (facts, preferences, lessons, context)

    Returns:
        Updated memory
    """
    memory = get_titans_memory().get_memory(memory_id)
    if not memory:
        raise ValueError(f"Memory {memory_id} not found")

    metadata = memory.get("metadata", {})
    metadata["pool"] = pool

    return get_titans_memory().update_memory(memory_id, metadata=metadata)


@mcp.tool()
def titans_search_pool(query: str, pool: str, limit: int = 10) -> list:
    """Search within a specific memory pool.

    Args:
        query: Search query
        pool: Pool to search (facts, preferences, lessons, context)
        limit: Maximum results

    Returns:
        List of memories from pool ranked by retrieval_weight
    """
    return get_titans_memory().search_memories(query, pool=pool, limit=limit)


def main():
    """Run the MCP server."""
    logger.info(f"Starting TITANS Memory MCP Server v{__version__}")
    mcp.run()


if __name__ == "__main__":
    main()
