"""
Agent 5: Verification Agent.
Independently verifies results using statistical hypothesis tests and bootstrap confidence bounds.
"""

from typing import List, Tuple
from proofloop.schemas import (
    ResearchHypothesis,
    StatisticalVerificationResult,
    AdversarialTestResult,
    EvidenceVerdict
)
from proofloop.engine.verifier import StatisticalVerifier
from proofloop.config import ProofLoopConfig, DEFAULT_CONFIG


class VerificationAgent:
    """Computes statistical significance and final evidence reliability score."""

    def __init__(self, config: ProofLoopConfig = DEFAULT_CONFIG):
        self.verifier = StatisticalVerifier(config=config)

    def verify(
        self,
        hypothesis: ResearchHypothesis,
        baseline_scores: List[float],
        challenger_scores: List[float],
        adversarial_tests: List[AdversarialTestResult]
    ) -> Tuple[StatisticalVerificationResult, EvidenceVerdict]:
        """Calculates statistical bounds and renders an official evidence verdict."""
        stat_res = self.verifier.perform_statistical_verification(
            hypothesis, baseline_scores, challenger_scores
        )
        verdict = self.verifier.assess_evidence_and_verdict(
            hypothesis, adversarial_tests, stat_res
        )
        return stat_res, verdict
