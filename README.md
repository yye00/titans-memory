# TITANS Memory MCP Server

A TITANS-enhanced memory layer for AI agents built on mem0ai. Implements surprise-based learning, intelligent forgetting, and memory routing based on the TITANS paper.

## Status: ✅ Production Ready

- **Version:** 0.1.0
- **Tests:** 88/88 passing
- **Backend:** OpenAI (gpt-4o-mini + text-embedding-3-small)

## Quick Start

### Prerequisites
- Python 3.11+
- OpenAI API key

### Installation

```bash
cd titans-memory
uv sync
```

### Running the Server

```bash
export OPENAI_API_KEY="your-key-here"
uv run titans-memory
```

### Claude Desktop Integration

Add to `~/.claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "titans-memory": {
      "command": "uv",
      "args": ["--directory", "/path/to/titans-memory", "run", "titans-memory"],
      "env": {
        "OPENAI_API_KEY": "your-key-here"
      }
    }
  }
}
```

## MCP Tools (12 total)

### Core Operations
| Tool | Description |
|------|-------------|
| `titans_add` | Add memory with surprise calculation |
| `titans_search` | Search with TITANS ranking |
| `titans_get` | Get memory by ID |
| `titans_update` | Update memory content |
| `titans_delete` | Delete memory |

### TITANS-Specific
| Tool | Description |
|------|-------------|
| `titans_record_feedback` | Record success/failure feedback |
| `titans_get_candidates` | Get forgetting candidates |
| `titans_demote` | Demote memory (reduce priority) |
| `titans_archive` | Archive memory (remove from search) |
| `titans_get_stats` | Get statistics |

### Routing
| Tool | Description |
|------|-------------|
| `titans_route` | Route to specific pool |
| `titans_search_pool` | Search within pool |

## TITANS Metrics

- **surprise_score** (0.0-1.0): How novel/unexpected the memory is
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

## Architecture

```
src/titans_memory/
├── __init__.py        # Package initialization
├── server.py          # FastMCP server (12 MCP tools)
├── memory.py          # mem0ai wrapper with TITANS
├── titans.py          # TITANS metrics calculations
├── routing.py         # Memory pool routing
└── config.py          # Configuration management
```

## Configuration

Environment variables:

```bash
# Required
OPENAI_API_KEY=sk-...

# Optional TITANS parameters (defaults shown)
TITANS_DECAY_RATE=0.01
TITANS_SURPRISE_MOMENTUM=0.7
TITANS_DEMOTE_THRESHOLD=0.3
TITANS_ARCHIVE_THRESHOLD=0.15
```

## Development

```bash
# Install with dev dependencies
uv sync --dev

# Run tests
uv run pytest tests/ -v

# Run specific test file
uv run pytest tests/test_titans.py -v
```

## Test Coverage

| Category | Tests |
|----------|-------|
| TITANS Metrics | 26 |
| Memory Operations | 31 |
| End-to-End | 6 |
| Tool Validation | 13 |
| Persistence | 5 |
| Performance | 7 |
| **Total** | **88** |

## License

MIT

## References

- [TITANS Paper](https://arxiv.org/abs/2501.00663) - Test-Time Training for Memory
- [mem0ai](https://github.com/mem0ai/mem0) - Memory backend
- [FastMCP](https://gofastmcp.com) - MCP server framework
