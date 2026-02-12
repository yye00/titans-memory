#!/bin/bash
set -e

echo "================================================"
echo "TITANS Memory MCP Server - Development Setup"
echo "================================================"

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo "❌ uv not found. Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.cargo/bin:$PATH"
fi

echo "✅ uv found"

# Install dependencies
echo ""
echo "📦 Installing dependencies..."
uv sync

echo ""
echo "✅ Dependencies installed"

# Check for .env file
if [ ! -f .env ]; then
    echo ""
    echo "⚠️  No .env file found. Creating from template..."
    cat > .env << 'EOF'
# TITANS Memory Configuration
TITANS_DECAY_RATE=0.01
TITANS_SURPRISE_MOMENTUM=0.7
TITANS_DEMOTE_THRESHOLD=0.3
TITANS_ARCHIVE_THRESHOLD=0.15
TITANS_PURGE_THRESHOLD=0.05

# mem0ai will use Claude via OAuth from Claude Code session
# No separate ANTHROPIC_API_KEY needed for Max Pro subscribers
EOF
    echo "✅ Created .env file with defaults"
fi

echo ""
echo "================================================"
echo "✅ Setup Complete!"
echo "================================================"
echo ""
echo "To run the MCP server:"
echo "  uv run titans-memory"
echo ""
echo "To run tests:"
echo "  uv run pytest"
echo ""
echo "To run tests with coverage:"
echo "  uv run pytest --cov=src/titans_memory --cov-report=term-missing"
echo ""
echo "MCP Server Info:"
echo "  - Server uses FastMCP framework"
echo "  - Memory backend: mem0ai"
echo "  - LLM: Claude Sonnet 4 (via OAuth)"
echo "  - 12 MCP tools available"
echo ""
echo "Memory Pools:"
echo "  - facts: Factual knowledge"
echo "  - preferences: User preferences"
echo "  - lessons: Learned patterns"
echo "  - context: Session context"
echo ""
echo "================================================"
