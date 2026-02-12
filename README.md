# TITANS Memory MCP Server

A TITANS-enhanced memory layer for AI agents built on mem0ai. Implements surprise-based learning, intelligent forgetting, and memory routing based on the TITANS paper and follow-up research (MoM, LM2, M+).

## Key Features

- **Surprise-based memorization**: Memorable = unexpected
- **Past surprise momentum**: Context-aware learning
- **Usefulness tracking**: Success/failure feedback
- **Time-based decay**: Forgetting old unused memories
- **Memory routing**: Specialized pools (facts, preferences, lessons, context)
- **Forgetting lifecycle**: active → demoted → archived

## Quick Start

```bash
# Run the setup script
./init.sh

# Start the MCP server
uv run titans-memory

# Run tests
uv run pytest
```

## Architecture

```
src/titans_memory/
├── __init__.py        # Package initialization
├── server.py          # FastMCP server entry point
├── tools.py           # MCP tool definitions (12 tools)
├── memory.py          # mem0ai wrapper with TITANS
├── titans.py          # TITANS metrics calculations
├── routing.py         # Memory pool routing
└── config.py          # Configuration management
```

## TITANS Metrics

- **surprise_score**: Gradient-based surprise on add (0.0-1.0)
- **past_surprise**: Accumulated surprise momentum
- **usefulness_score**: times_successful / times_applied
- **decay_factor**: exp(-decay_rate × days_since_access)
- **retrieval_weight**: usefulness × decay × surprise_boost
- **status**: active | demoted | archived

## Memory Pools

- **facts**: Factual knowledge
- **preferences**: User preferences
- **lessons**: Learned patterns
- **context**: Session context

## MCP Tools (12 total)

### Core Operations
- `titans_add`: Add memory with surprise calculation
- `titans_search`: Search with TITANS ranking
- `titans_get`: Get memory by ID
- `titans_update`: Update memory content
- `titans_delete`: Delete memory

### TITANS-Specific
- `titans_record_feedback`: Record success/failure
- `titans_get_candidates`: Get forgetting candidates
- `titans_demote`: Demote memory
- `titans_archive`: Archive memory
- `titans_get_stats`: Get statistics

### Routing
- `titans_route`: Route to specific pool
- `titans_search_pool`: Search within pool

## Configuration

Configuration via environment variables (see `.env`):

```bash
TITANS_DECAY_RATE=0.01
TITANS_SURPRISE_MOMENTUM=0.7
TITANS_DEMOTE_THRESHOLD=0.3
TITANS_ARCHIVE_THRESHOLD=0.15
TITANS_PURGE_THRESHOLD=0.05
```

## LLM Configuration

Uses Claude Sonnet 4 via Claude Code Max Pro OAuth. No separate API key required for Max Pro subscribers.

## Development

```bash
# Install dependencies
uv sync

# Run tests with coverage
uv run pytest --cov=src/titans_memory --cov-report=term-missing

# Format code
uv run ruff format src/

# Lint code
uv run ruff check src/
```

## Performance Targets

- Add memory: < 500ms
- Search (100 memories): < 200ms
- Server startup: < 3s

## License

MIT

## References

- TITANS paper: Surprise-based learning and memory
- MoM: Mixture of Memories
- LM2: Long-term Memory Management
- M+: Memory Plus extensions
