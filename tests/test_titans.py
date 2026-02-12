"""Unit tests for TITANS metrics calculations.

Tests for surprise, decay, usefulness, and retrieval_weight calculations.
"""

from datetime import datetime, timedelta

import numpy as np
import pytest

from titans_memory.titans import TitansMetrics


@pytest.fixture
def metrics():
    """Create a fresh TitansMetrics instance for each test."""
    return TitansMetrics()


class TestCalculateSurprise:
    """Tests for calculate_surprise method."""

    def test_novel_content_high_surprise(self, metrics):
        """Test that novel content has high surprise (> 0.7)."""
        # First memory should have maximum surprise
        existing_memories = []
        content = "The quantum computer achieved 1000 qubit operation"

        surprise = metrics.calculate_surprise(content, existing_memories)

        assert surprise == 1.0, "First memory should have maximum surprise"
        assert surprise > 0.7, f"Novel content should have surprise > 0.7, got {surprise}"

    def test_novel_content_with_unrelated_memories(self, metrics):
        """Test that content unrelated to existing memories has high surprise."""
        existing_memories = [
            {"content": "User prefers Python over JavaScript"},
            {"content": "Always run pytest before committing"},
        ]
        content = "The quantum computer achieved 1000 qubit operation"

        surprise = metrics.calculate_surprise(content, existing_memories)

        assert surprise > 0.7, f"Unrelated content should have surprise > 0.7, got {surprise}"

    def test_familiar_content_low_surprise(self, metrics):
        """Test that familiar content has low surprise (< 0.3)."""
        # Use very similar content with high word overlap
        existing_memories = [
            {"content": "User prefers Python programming"},
            {"content": "User prefers Python coding"},
        ]
        content = "User prefers Python programming"

        surprise = metrics.calculate_surprise(content, existing_memories)

        assert surprise < 0.3, f"Familiar content should have surprise < 0.3, got {surprise}"

    def test_identical_content_zero_surprise(self, metrics):
        """Test that identical content has very low surprise."""
        existing_memories = [
            {"content": "User prefers Python over JavaScript"},
        ]
        content = "User prefers Python over JavaScript"

        surprise = metrics.calculate_surprise(content, existing_memories)

        # With Jaccard similarity, identical content should give 0 surprise
        assert surprise == 0.0, f"Identical content should have surprise = 0.0, got {surprise}"

    def test_past_surprise_momentum(self, metrics):
        """Test that past surprise accumulates with momentum."""
        # Reset to ensure clean state
        metrics.reset_past_surprise()
        assert metrics.past_surprise == 0.0

        # Add a high surprise memory
        metrics.calculate_surprise("Quantum computing breakthrough", [])
        first_past_surprise = metrics.past_surprise

        # Should be non-zero after first surprise
        assert first_past_surprise > 0.0, "Past surprise should accumulate"

        # Add another memory, past surprise should update with momentum
        metrics.calculate_surprise("Neural network architecture", [])
        second_past_surprise = metrics.past_surprise

        assert second_past_surprise != first_past_surprise, "Past surprise should update"


class TestCalculateDecay:
    """Tests for calculate_decay method."""

    def test_decay_30_days(self, metrics):
        """Test decay factor after 30 days ≈ 0.74."""
        days = 30
        decay = metrics.calculate_decay(days)

        # exp(-0.01 * 30) ≈ 0.7408
        expected = np.exp(-0.01 * 30)

        assert abs(decay - expected) < 0.01, f"Expected ≈{expected}, got {decay}"
        assert abs(decay - 0.74) < 0.01, f"30 days decay should be ≈0.74, got {decay}"

    def test_decay_90_days(self, metrics):
        """Test decay factor after 90 days ≈ 0.41."""
        days = 90
        decay = metrics.calculate_decay(days)

        # exp(-0.01 * 90) ≈ 0.4066
        expected = np.exp(-0.01 * 90)

        assert abs(decay - expected) < 0.01, f"Expected ≈{expected}, got {decay}"
        assert abs(decay - 0.41) < 0.01, f"90 days decay should be ≈0.41, got {decay}"

    def test_decay_0_days(self, metrics):
        """Test decay factor at 0 days = 1.0 (no decay)."""
        decay = metrics.calculate_decay(0)
        assert decay == 1.0, f"No time passed should mean no decay, got {decay}"

    def test_decay_1_day(self, metrics):
        """Test decay factor after 1 day."""
        decay = metrics.calculate_decay(1)
        expected = np.exp(-0.01)

        assert abs(decay - expected) < 0.001, f"Expected {expected}, got {decay}"
        assert decay > 0.99, "1 day should have minimal decay"

    def test_decay_decreases_with_time(self, metrics):
        """Test that decay decreases as time increases."""
        decay_10 = metrics.calculate_decay(10)
        decay_20 = metrics.calculate_decay(20)
        decay_30 = metrics.calculate_decay(30)

        assert decay_10 > decay_20 > decay_30, "Decay should decrease with time"


class TestCalculateUsefulness:
    """Tests for calculate_usefulness method."""

    def test_usefulness_7_of_10(self, metrics):
        """Test usefulness with 7/10 success = 0.7."""
        times_successful = 7
        times_applied = 10

        usefulness = metrics.calculate_usefulness(times_successful, times_applied)

        assert usefulness == 0.7, f"7/10 should be 0.7, got {usefulness}"

    def test_usefulness_perfect(self, metrics):
        """Test usefulness with 10/10 success = 1.0."""
        usefulness = metrics.calculate_usefulness(10, 10)
        assert usefulness == 1.0, "Perfect success should be 1.0"

    def test_usefulness_zero(self, metrics):
        """Test usefulness with 0/10 success = 0.0."""
        usefulness = metrics.calculate_usefulness(0, 10)
        assert usefulness == 0.0, "No success should be 0.0"

    def test_usefulness_no_applications(self, metrics):
        """Test usefulness with no applications = 0.0."""
        usefulness = metrics.calculate_usefulness(0, 0)
        assert usefulness == 0.0, "No applications should be 0.0"

    def test_usefulness_single_success(self, metrics):
        """Test usefulness with 1/1 success = 1.0."""
        usefulness = metrics.calculate_usefulness(1, 1)
        assert usefulness == 1.0, "Single success should be 1.0"

    def test_usefulness_range(self, metrics):
        """Test that usefulness is always in range [0.0, 1.0]."""
        test_cases = [
            (0, 1), (1, 2), (5, 10), (10, 10), (0, 100), (50, 100), (100, 100)
        ]

        for successful, applied in test_cases:
            usefulness = metrics.calculate_usefulness(successful, applied)
            assert 0.0 <= usefulness <= 1.0, f"Usefulness should be in [0,1], got {usefulness}"


class TestCalculateRetrievalWeight:
    """Tests for calculate_retrieval_weight method."""

    def test_retrieval_weight_formula(self, metrics):
        """Test retrieval_weight = usefulness * decay * surprise_boost."""
        # Create a memory with known values
        now = datetime.now()
        past_date = now - timedelta(days=30)

        memory = {
            "metadata": {
                "times_successful": 7,
                "times_applied": 10,
                "surprise_score": 0.8,
                "last_accessed_at": past_date.isoformat(),
            }
        }

        weight = metrics.calculate_retrieval_weight(memory)

        # Calculate expected values
        usefulness = 0.7  # 7/10
        decay = np.exp(-0.01 * 30)  # ≈ 0.74
        surprise_boost = 1.0 + 0.8  # 1.8
        expected = usefulness * decay * surprise_boost

        assert abs(weight - expected) < 0.01, f"Expected {expected}, got {weight}"

    def test_retrieval_weight_no_usage(self, metrics):
        """Test retrieval weight with no usage (usefulness = 0)."""
        memory = {
            "metadata": {
                "times_successful": 0,
                "times_applied": 0,
                "surprise_score": 0.8,
                "last_accessed_at": datetime.now().isoformat(),
            }
        }

        weight = metrics.calculate_retrieval_weight(memory)

        # usefulness = 0, so weight should be 0
        assert weight == 0.0, f"No usage should give weight 0, got {weight}"

    def test_retrieval_weight_perfect_recent(self, metrics):
        """Test retrieval weight with perfect usefulness and recent access."""
        memory = {
            "metadata": {
                "times_successful": 10,
                "times_applied": 10,
                "surprise_score": 1.0,
                "last_accessed_at": datetime.now().isoformat(),
            }
        }

        weight = metrics.calculate_retrieval_weight(memory)

        # usefulness = 1.0, decay ≈ 1.0, surprise_boost = 2.0
        # weight ≈ 2.0
        assert weight > 1.5, f"Perfect recent memory should have high weight, got {weight}"

    def test_retrieval_weight_old_memory(self, metrics):
        """Test that old memories have lower weight due to decay."""
        now = datetime.now()

        recent_memory = {
            "metadata": {
                "times_successful": 7,
                "times_applied": 10,
                "surprise_score": 0.5,
                "last_accessed_at": (now - timedelta(days=1)).isoformat(),
            }
        }

        old_memory = {
            "metadata": {
                "times_successful": 7,
                "times_applied": 10,
                "surprise_score": 0.5,
                "last_accessed_at": (now - timedelta(days=90)).isoformat(),
            }
        }

        recent_weight = metrics.calculate_retrieval_weight(recent_memory)
        old_weight = metrics.calculate_retrieval_weight(old_memory)

        assert recent_weight > old_weight, "Recent memory should have higher weight than old"

    def test_retrieval_weight_no_last_accessed(self, metrics):
        """Test retrieval weight when last_accessed_at is missing."""
        memory = {
            "metadata": {
                "times_successful": 5,
                "times_applied": 10,
                "surprise_score": 0.5,
            }
        }

        weight = metrics.calculate_retrieval_weight(memory)

        # Should use decay = 1.0 when last_accessed_at is missing
        usefulness = 0.5
        surprise_boost = 1.5
        expected = usefulness * 1.0 * surprise_boost

        assert abs(weight - expected) < 0.01, f"Expected {expected}, got {weight}"


class TestIsForgettingCandidate:
    """Tests for is_forgetting_candidate method."""

    def test_active_low_weight_is_candidate(self, metrics):
        """Test that active memory with low weight is a candidate."""
        now = datetime.now()
        old_date = now - timedelta(days=30)

        memory = {
            "metadata": {
                "status": "active",
                "times_applied": 10,
                "times_successful": 0,  # Low usefulness
                "surprise_score": 0.1,
                "created_at": old_date.isoformat(),
                "last_accessed_at": old_date.isoformat(),
            }
        }

        is_candidate = metrics.is_forgetting_candidate(memory)

        assert is_candidate, "Low weight active memory should be forgetting candidate"

    def test_demoted_not_candidate(self, metrics):
        """Test that demoted memory is not a candidate."""
        now = datetime.now()
        old_date = now - timedelta(days=30)

        memory = {
            "metadata": {
                "status": "demoted",
                "times_applied": 10,
                "times_successful": 0,
                "surprise_score": 0.1,
                "created_at": old_date.isoformat(),
                "last_accessed_at": old_date.isoformat(),
            }
        }

        is_candidate = metrics.is_forgetting_candidate(memory)

        assert not is_candidate, "Demoted memory should not be forgetting candidate"

    def test_too_few_applications_not_candidate(self, metrics):
        """Test that memory with too few applications is not a candidate."""
        now = datetime.now()
        old_date = now - timedelta(days=30)

        memory = {
            "metadata": {
                "status": "active",
                "times_applied": 3,  # Below min_times_applied (5)
                "times_successful": 0,
                "surprise_score": 0.1,
                "created_at": old_date.isoformat(),
                "last_accessed_at": old_date.isoformat(),
            }
        }

        is_candidate = metrics.is_forgetting_candidate(memory)

        assert not is_candidate, "Memory with too few applications should not be candidate"

    def test_too_young_not_candidate(self, metrics):
        """Test that too young memory is not a candidate."""
        now = datetime.now()
        recent_date = now - timedelta(days=5)  # Less than min_age_days (14)

        memory = {
            "metadata": {
                "status": "active",
                "times_applied": 10,
                "times_successful": 0,
                "surprise_score": 0.1,
                "created_at": recent_date.isoformat(),
                "last_accessed_at": recent_date.isoformat(),
            }
        }

        is_candidate = metrics.is_forgetting_candidate(memory)

        assert not is_candidate, "Too young memory should not be candidate"


class TestResetPastSurprise:
    """Tests for reset_past_surprise method."""

    def test_reset_past_surprise(self, metrics):
        """Test that reset_past_surprise resets to 0.0."""
        # Build up some past surprise
        metrics.calculate_surprise("Novel content here", [])
        assert metrics.past_surprise > 0.0, "Should have accumulated surprise"

        # Reset
        metrics.reset_past_surprise()
        assert metrics.past_surprise == 0.0, "Past surprise should be reset to 0.0"
