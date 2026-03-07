"""
Confidence Router — The Core Routing Engine

Routes LLM outputs based on confidence scores.

Routing logic:
- HIGH confidence (≥0.8): Pass through to the user
- MEDIUM confidence (0.5-0.8): Route to human review
- LOW confidence (<0.5): Route to fallback model or reject

This is not about filtering bad outputs. It's about giving every output
the appropriate level of oversight based on measured uncertainty.
"""

import math
import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Callable
from datetime import datetime, timezone


class RoutingDecision(Enum):
    PASS_THROUGH = "pass_through"    # High confidence → show to user
    HUMAN_REVIEW = "human_review"    # Medium confidence → needs human check
    FALLBACK = "fallback"            # Low confidence → try another model
    REJECT = "reject"                # Very low confidence → don't show


@dataclass
class ConfidenceScore:
    """Composite confidence score from multiple signal sources."""
    entropy_score: float = 0.0       # From token-level entropy (0=certain, 1=uncertain)
    consistency_score: float = 0.0   # From self-consistency sampling (0=inconsistent, 1=consistent)
    composite_score: float = 0.0     # Weighted combination
    method: str = "ensemble"
    details: dict = field(default_factory=dict)

    @property
    def confidence_level(self) -> str:
        if self.composite_score >= 0.8:
            return "HIGH"
        elif self.composite_score >= 0.5:
            return "MEDIUM"
        else:
            return "LOW"


@dataclass
class RoutingResult:
    """The result of routing an LLM output through the confidence engine."""
    original_output: str
    confidence: ConfidenceScore
    decision: RoutingDecision
    reason: str
    routed_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    fallback_output: Optional[str] = None


class EntropyScorer:
    """
    Token-level entropy scoring for measuring output uncertainty.
    
    Higher entropy = more uncertainty = lower confidence.
    Simulated in MVP — production would use logprobs from the LLM API.
    """

    def __init__(self, vocab_sensitivity: float = 0.5):
        self.vocab_sensitivity = vocab_sensitivity

    def score(self, text: str) -> float:
        """Score confidence based on simulated entropy analysis.
        
        In production: Use OpenAI logprobs or token-level probability distributions.
        In MVP: Heuristic-based uncertainty estimation using linguistic markers.
        """
        uncertainty_markers = [
            "perhaps", "maybe", "might", "could", "possibly", "uncertain",
            "unclear", "it seems", "it appears", "approximately", "roughly",
            "I think", "I believe", "not sure", "potentially",
            "may or may not", "hard to say", "difficult to determine",
        ]

        confidence_markers = [
            "definitely", "certainly", "clearly", "specifically", "exactly",
            "precisely", "confirmed", "verified", "established", "proven",
            "undoubtedly", "unquestionably",
        ]

        text_lower = text.lower()
        word_count = max(len(text.split()), 1)

        # Count uncertainty markers
        uncertainty_count = sum(1 for marker in uncertainty_markers if marker in text_lower)
        confidence_count = sum(1 for marker in confidence_markers if marker in text_lower)

        # Normalize
        uncertainty_ratio = uncertainty_count / (word_count / 50)  # per 50 words
        confidence_ratio = confidence_count / (word_count / 50)

        # Base score: 1.0 = fully confident
        base_score = 1.0 - min(uncertainty_ratio * 0.15, 0.5) + min(confidence_ratio * 0.1, 0.2)

        # Penalize very short responses (often uncertain)
        if word_count < 10:
            base_score *= 0.7

        # Penalize responses with many hedging phrases
        if uncertainty_count > 3:
            base_score *= 0.6

        return max(0.0, min(1.0, base_score))


class ConsistencySampler:
    """
    Self-consistency scoring via multiple generations.
    
    The idea: If you ask the LLM the same question N times with
    high temperature and get similar answers, it's probably right.
    If answers vary wildly, it's uncertain.
    """

    def __init__(self, n_samples: int = 3):
        self.n_samples = n_samples

    def score(self, responses: list) -> float:
        """Score consistency across multiple LLM responses.
        
        Uses text similarity heuristic (MVP).
        Production: semantic embedding similarity.
        """
        if len(responses) < 2:
            return 0.5  # Can't measure consistency with 1 response

        # Simple overlap-based consistency
        similarities = []
        for i in range(len(responses)):
            for j in range(i + 1, len(responses)):
                sim = self._text_similarity(responses[i], responses[j])
                similarities.append(sim)

        return sum(similarities) / len(similarities) if similarities else 0.5

    def _text_similarity(self, text_a: str, text_b: str) -> float:
        """Simple word-overlap similarity (Jaccard)."""
        words_a = set(text_a.lower().split())
        words_b = set(text_b.lower().split())

        if not words_a or not words_b:
            return 0.0

        intersection = words_a & words_b
        union = words_a | words_b

        return len(intersection) / len(union)

    def generate_samples(self, llm_client, prompt: str, system_prompt: str = "") -> list:
        """Generate N samples for consistency checking."""
        responses = []
        for _ in range(self.n_samples):
            response = llm_client.generate(prompt, system_prompt, temperature=0.8)
            responses.append(response.content)
        return responses


class ConfidenceRouter:
    """
    The main routing engine.
    
    Intercepts LLM outputs, scores confidence, and routes accordingly.
    Drop-in middleware for any LLM pipeline.
    """

    def __init__(
        self,
        high_threshold: float = 0.8,
        low_threshold: float = 0.5,
        entropy_weight: float = 0.4,
        consistency_weight: float = 0.6,
        enable_consistency: bool = True,
    ):
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.entropy_weight = entropy_weight
        self.consistency_weight = consistency_weight
        self.enable_consistency = enable_consistency

        self.entropy_scorer = EntropyScorer()
        self.consistency_sampler = ConsistencySampler()

        self._routing_log = []

    def route(self, output: str, additional_responses: list = None) -> RoutingResult:
        """Route an LLM output based on confidence scoring."""

        # Entropy score (always available)
        entropy = self.entropy_scorer.score(output)

        # Consistency score (needs multiple responses)
        if self.enable_consistency and additional_responses:
            all_responses = [output] + additional_responses
            consistency = self.consistency_sampler.score(all_responses)
        else:
            consistency = entropy  # Fallback to entropy if no consistency data
            
        # Composite score
        composite = (
            self.entropy_weight * entropy +
            self.consistency_weight * consistency
        )

        confidence = ConfidenceScore(
            entropy_score=entropy,
            consistency_score=consistency,
            composite_score=composite,
            details={
                "entropy_weight": self.entropy_weight,
                "consistency_weight": self.consistency_weight,
                "high_threshold": self.high_threshold,
                "low_threshold": self.low_threshold,
            },
        )

        # Make routing decision
        if composite >= self.high_threshold:
            decision = RoutingDecision.PASS_THROUGH
            reason = f"High confidence ({composite:.2f} ≥ {self.high_threshold}) — safe to show"
        elif composite >= self.low_threshold:
            decision = RoutingDecision.HUMAN_REVIEW
            reason = f"Medium confidence ({composite:.2f}) — needs human verification"
        elif composite >= 0.2:
            decision = RoutingDecision.FALLBACK
            reason = f"Low confidence ({composite:.2f} < {self.low_threshold}) — try fallback model"
        else:
            decision = RoutingDecision.REJECT
            reason = f"Very low confidence ({composite:.2f}) — reject output"

        result = RoutingResult(
            original_output=output,
            confidence=confidence,
            decision=decision,
            reason=reason,
        )

        self._routing_log.append(result)
        return result

    def get_routing_stats(self) -> dict:
        """Get statistics from routing history."""
        if not self._routing_log:
            return {"total": 0}

        decisions = [r.decision.value for r in self._routing_log]
        scores = [r.confidence.composite_score for r in self._routing_log]

        return {
            "total": len(self._routing_log),
            "pass_through": decisions.count("pass_through"),
            "human_review": decisions.count("human_review"),
            "fallback": decisions.count("fallback"),
            "reject": decisions.count("reject"),
            "avg_confidence": sum(scores) / len(scores),
            "min_confidence": min(scores),
            "max_confidence": max(scores),
        }

    def clear_log(self):
        """Clear the routing log."""
        self._routing_log = []
