"""
Multi-Agent Architecture for PROOFLOOP AI.
The 7 collaborative research agents:
1. Hypothesis Agent: Formulates testable, falsifiable claims.
2. Experiment Agent: Configures experimental setup, datasets, and baseline/challenger models.
3. Execution Agent: Trains and evaluates ML models deterministically.
4. Adversarial Agent: Deploys stress tests, seed perturbations, and leakage checks.
5. Verification Agent: Computes bootstrap confidence intervals and statistical tests.
6. Evidence Agent: Compiles provenance graph, hashes, and evidence records.
7. Orchestrator Agent: Directs the autonomous self-verification feedback loop.
"""

from .orchestrator import ProofLoopOrchestrator
from .hypothesis_agent import HypothesisAgent
from .experiment_agent import ExperimentAgent
from .execution_agent import ExecutionAgent
from .adversarial_agent import AdversarialAgent
from .verification_agent import VerificationAgent
from .evidence_agent import EvidenceAgent

__all__ = [
    "ProofLoopOrchestrator",
    "HypothesisAgent",
    "ExperimentAgent",
    "ExecutionAgent",
    "AdversarialAgent",
    "VerificationAgent",
    "EvidenceAgent"
]
