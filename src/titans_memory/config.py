"""Configuration management for TITANS Memory."""

import os
from enum import Enum
from typing import Dict

from pydantic import BaseModel, Field


class MemoryPool(str, Enum):
    """Memory pool types."""

    FACTS = "facts"
    PREFERENCES = "preferences"
    LESSONS = "lessons"
    CONTEXT = "context"


class TitansConfig(BaseModel):
    """TITANS configuration parameters."""

    # TITANS learning parameters
    decay_rate: float = Field(
        default=0.01,
        description="Exponential decay rate for time-based forgetting",
    )
    surprise_momentum: float = Field(
        default=0.7,
        description="Momentum factor (eta) for past surprise accumulation",
    )

    # Forgetting thresholds
    demote_threshold: float = Field(
        default=0.3,
        description="Retrieval weight threshold for demotion",
    )
    archive_threshold: float = Field(
        default=0.15,
        description="Retrieval weight threshold for archival",
    )
    purge_threshold: float = Field(
        default=0.05,
        description="Retrieval weight threshold for permanent deletion",
    )

    # Minimum usage for forgetting candidates
    min_times_applied: int = Field(
        default=5,
        description="Minimum times_applied before considering for forgetting",
    )
    min_age_days: int = Field(
        default=14,
        description="Minimum age in days before considering for forgetting",
    )

    # Memory pools
    memory_pools: Dict[str, str] = Field(
        default_factory=lambda: {
            "facts": "Factual knowledge",
            "preferences": "User preferences",
            "lessons": "Learned patterns",
            "context": "Session context",
        }
    )

    # mem0ai configuration
    mem0_config: Dict = Field(
        default_factory=lambda: {
            "llm": {
                "provider": "ollama",
                "config": {
                    "model": "qwen2.5:1.5b",
                    "ollama_base_url": "http://localhost:11434",
                },
            },
            "embedder": {
                "provider": "fastembed",
                "config": {
                    "model": "BAAI/bge-small-en-v1.5",
                },
            },
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": "titans_memory",
                    "embedding_model_dims": 384,  # bge-small-en-v1.5 dimension
                    "path": "/tmp/titans_qdrant",
                },
            },
        }
    )

    @classmethod
    def from_env(cls) -> "TitansConfig":
        """Load configuration from environment variables."""
        return cls(
            decay_rate=float(os.getenv("TITANS_DECAY_RATE", "0.01")),
            surprise_momentum=float(os.getenv("TITANS_SURPRISE_MOMENTUM", "0.7")),
            demote_threshold=float(os.getenv("TITANS_DEMOTE_THRESHOLD", "0.3")),
            archive_threshold=float(os.getenv("TITANS_ARCHIVE_THRESHOLD", "0.15")),
            purge_threshold=float(os.getenv("TITANS_PURGE_THRESHOLD", "0.05")),
            min_times_applied=int(os.getenv("TITANS_MIN_TIMES_APPLIED", "5")),
            min_age_days=int(os.getenv("TITANS_MIN_AGE_DAYS", "14")),
        )


# Global configuration instance
config = TitansConfig.from_env()
