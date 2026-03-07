"""Tests for Confidence Router."""
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.core.router import ConfidenceRouter, RoutingDecision, EntropyScorer, ConsistencySampler


class TestEntropyScorer:
    def test_high_confidence_text(self):
        scorer = EntropyScorer()
        text = "The result is specifically 42. This is confirmed and verified by established research."
        score = scorer.score(text)
        assert score > 0.7

    def test_low_confidence_text(self):
        scorer = EntropyScorer()
        text = "Maybe perhaps it could possibly be something, I'm not sure, it might be uncertain."
        score = scorer.score(text)
        assert score < 0.7

    def test_empty_text(self):
        scorer = EntropyScorer()
        score = scorer.score("")
        assert 0.0 <= score <= 1.0

    def test_short_text_penalized(self):
        scorer = EntropyScorer()
        short = scorer.score("Yes.")
        normal = scorer.score("The answer is definitively yes, confirmed by multiple sources and verified independently.")
        assert short < normal


class TestConsistencySampler:
    def test_identical_responses(self):
        sampler = ConsistencySampler()
        responses = ["The answer is 42.", "The answer is 42.", "The answer is 42."]
        score = sampler.score(responses)
        assert score == 1.0

    def test_different_responses(self):
        sampler = ConsistencySampler()
        responses = ["Apples are red.", "Bananas are yellow.", "Grapes are purple."]
        score = sampler.score(responses)
        assert score < 0.5

    def test_single_response(self):
        sampler = ConsistencySampler()
        score = sampler.score(["Only one response."])
        assert score == 0.5


class TestConfidenceRouter:
    def test_high_confidence_routes_pass_through(self):
        router = ConfidenceRouter(enable_consistency=False)
        result = router.route("The result is specifically and definitively confirmed. Verified and established precisely.")
        assert result.decision == RoutingDecision.PASS_THROUGH

    def test_low_confidence_routes_fallback(self):
        router = ConfidenceRouter(enable_consistency=False)
        result = router.route("Maybe perhaps possibly uncertain, I'm not sure, it might be, could be, hard to say, unclear, approximately.")
        assert result.decision in [RoutingDecision.FALLBACK, RoutingDecision.HUMAN_REVIEW, RoutingDecision.REJECT]

    def test_routing_stats(self):
        router = ConfidenceRouter(enable_consistency=False)
        router.route("Definitely confirmed and verified.")
        router.route("Maybe uncertain possibly.")
        stats = router.get_routing_stats()
        assert stats["total"] == 2

    def test_clear_log(self):
        router = ConfidenceRouter(enable_consistency=False)
        router.route("Test")
        router.clear_log()
        assert router.get_routing_stats()["total"] == 0

    def test_custom_thresholds(self):
        router = ConfidenceRouter(high_threshold=0.9, low_threshold=0.7, enable_consistency=False)
        result = router.route("A moderately confident response with some specific details.")
        assert result.confidence.composite_score >= 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
