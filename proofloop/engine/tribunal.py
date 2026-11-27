"""
Independent Verification Tribunal for PROOFLOOP AI.
Convenes 3 independent statistical/methodological judges:
1. Judge 1 (Frequentist Inference Tribunal): Holm-Bonferroni, paired t-test, Exact Sign-Flip & Bootstrap CI
2. Judge 2 (Sequential & Conformal Uncertainty Judge): POPPER E-value >= 1/alpha, P(Superiority) & Conformal UQ
3. Judge 3 (Adversarial, Leakage & Causal Judge): 18-vector leakage, causal stratification, placebo & shortcuts
Emits structured TribunalVerdictSummary with quorum status, safety veto, and dissenting notes.
"""

from __future__ import annotations

from typing import List, Optional

from proofloop.config import DEFAULT_CONFIG, ProofLoopConfig
from proofloop.schemas import (
    AdversarialTestResult,
    ResearchHypothesis,
    StatisticalVerificationResult,
    TribunalJudgeVote,
    TribunalVerdictSummary,
    UncertaintyQuantificationResult,
)


class VerificationTribunal:
    """3-Judge Independent Scientific Quorum Tribunal."""

    def __init__(self, config: ProofLoopConfig = DEFAULT_CONFIG):
        self.config = config

    def deliberate(
        self,
        hypothesis: ResearchHypothesis,
        adversarial_tests: List[AdversarialTestResult],
        stat_result: StatisticalVerificationResult,
        uncertainty: Optional[UncertaintyQuantificationResult] = None,
    ) -> TribunalVerdictSummary:
        """Evaluates evidence across 3 independent judges and renders quorum status."""
        votes: List[TribunalJudgeVote] = []
        dissent: List[str] = []

        # ------------------------------------------------------------------
        # Judge 1: Frequentist Inference Tribunal
        # ------------------------------------------------------------------
        p_val = stat_result.p_value
        holm_p = stat_result.holm_adjusted_p_value
        sf_p = stat_result.sign_flip_p_value
        delta = stat_result.mean_difference
        ci_ok = not stat_result.ci_crosses_zero

        if stat_result.is_statistically_significant and ci_ok and delta >= hypothesis.expected_margin * 0.75:
            j1_vote = "ENDORSE"
            j1_conf = round(min(0.99, 0.78 + max(0.0, 0.20 * (1.0 - (holm_p or 0.01) / self.config.alpha_significance))), 3)
            j1_rat = (
                f"Delta={delta:+.4f} exceeds baseline reliably (t-test p={p_val:.2e}, Holm p={holm_p or 1.0:.2e}, "
                f"CI=[{stat_result.bootstrap_ci_lower:.4f}, {stat_result.bootstrap_ci_upper:.4f}])."
            )
        elif delta <= 0 or (stat_result.ci_crosses_zero and (p_val is None or p_val >= self.config.alpha_significance)):
            j1_vote = "REJECT"
            j1_conf = 0.88 if delta <= 0 else 0.72
            j1_rat = (
                f"Null not rejected: Delta={delta:+.4f}, 95% CI crosses zero={stat_result.ci_crosses_zero}, "
                f"p={p_val:.3e}." if p_val is not None else "Insufficient parametric variance."
            )
        else:
            j1_vote = "ABSTAIN"
            j1_conf = 0.55
            j1_rat = f"Borderline effect (Delta={delta:+.4f} vs margin {hypothesis.expected_margin:.4f}, p={p_val})."

        votes.append(TribunalJudgeVote(
            judge_id="J1_FREQUENTIST",
            judge_name="Frequentist Inference Judge",
            vote=j1_vote,
            confidence=j1_conf,
            rationale=j1_rat,
            key_metrics={"mean_delta": round(delta, 4), "p_value": p_val, "holm_p": holm_p, "sign_flip_p": sf_p},
        ))

        # ------------------------------------------------------------------
        # Judge 2: Sequential E-Value & Uncertainty Judge
        # ------------------------------------------------------------------
        e_val = stat_result.e_value_final
        e_thresh = stat_result.e_value_threshold
        p_sup = stat_result.probability_of_superiority
        emp_cov = uncertainty.empirical_coverage if uncertainty else 0.95
        cov_ok = emp_cov >= 0.78

        if stat_result.e_value_supports_claim and p_sup >= 0.85 and cov_ok:
            j2_vote = "ENDORSE"
            j2_conf = round(min(0.99, 0.75 + 0.24 * p_sup), 3)
            j2_rat = (
                f"Anytime-valid E-value={e_val:.1f} >= {e_thresh:.0f}, P(Challenger>Baseline)={p_sup*100:.1f}%, "
                f"Conformal coverage={emp_cov*100:.1f}%."
            )
        elif e_val < 2.0 or delta <= 0:
            j2_vote = "REJECT"
            j2_conf = 0.86
            j2_rat = f"Sequential E-value collapsed ({e_val:.2f} < {e_thresh:.0f}); probabilistic superiority={p_sup*100:.1f}%."
        else:
            j2_vote = "ABSTAIN"
            j2_conf = 0.58
            j2_rat = f"E-value ({e_val:.2f}) or conformal coverage ({emp_cov*100:.1f}%) below full sequential certainty."

        votes.append(TribunalJudgeVote(
            judge_id="J2_SEQUENTIAL",
            judge_name="Sequential E-Value & Conformal UQ Judge",
            vote=j2_vote,
            confidence=j2_conf,
            rationale=j2_rat,
            key_metrics={
                "e_value_final": round(e_val, 2),
                "e_value_threshold": e_thresh,
                "prob_superiority": round(p_sup, 4),
                "conformal_coverage": round(emp_cov, 4),
            },
        ))

        # ------------------------------------------------------------------
        # Judge 3: Adversarial, Leakage & Causal Judge
        # ------------------------------------------------------------------
        failed = [t for t in adversarial_tests if not t.passed]
        critical_failed = [t for t in failed if t.severity == "CRITICAL"]
        high_failed = [t for t in failed if t.severity == "HIGH"]
        causal_failed = [t for t in failed if t.category == "CAUSAL"]

        veto_triggered = bool(len(critical_failed) > 0)
        if veto_triggered:
            j3_vote = "REJECT"
            j3_conf = 0.98
            j3_rat = f"SAFETY VETO: Critical flaw(s) caught: {', '.join(t.test_name for t in critical_failed)}."
        elif len(high_failed) >= 1 or len(causal_failed) >= 1 or len(failed) >= 3:
            j3_vote = "REJECT"
            j3_conf = 0.85
            j3_rat = f"Robustness/Causal concerns raised across {len(failed)} audit vectors: {', '.join(t.test_name for t in failed[:3])}."
        elif len(failed) == 0:
            j3_vote = "ENDORSE"
            j3_conf = 0.96
            j3_rat = f"Clean sweep across all {len(adversarial_tests)} adversarial, leakage, causal, and calibration audits."
        else:
            # 1 minor MEDIUM/LOW warning without CRITICAL/HIGH failures
            j3_vote = "ENDORSE"
            j3_conf = 0.72
            j3_rat = f"Passed core safety/causal checks with {len(failed)} minor warning ({failed[0].test_name})."

        votes.append(TribunalJudgeVote(
            judge_id="J3_ADVERSARIAL_CAUSAL",
            judge_name="Adversarial, Leakage & Causal Integrity Judge",
            vote=j3_vote,
            confidence=j3_conf,
            rationale=j3_rat,
            key_metrics={
                "passed_audits": len(adversarial_tests) - len(failed),
                "total_audits": len(adversarial_tests),
                "critical_failures": len(critical_failed),
                "causal_failures": len(causal_failed),
            },
        ))

        # Quorum resolution
        endorse_cnt = sum(1 for v in votes if v.vote == "ENDORSE")
        reject_cnt = sum(1 for v in votes if v.vote == "REJECT")
        abstain_cnt = sum(1 for v in votes if v.vote == "ABSTAIN")

        for v in votes:
            if v.vote != "ENDORSE":
                dissent.append(f"{v.judge_name} voted {v.vote}: {v.rationale}")

        if veto_triggered:
            quorum_status = "SAFETY_VETOED"
        elif endorse_cnt == 3:
            quorum_status = "UNANIMOUS_ENDORSE"
        elif endorse_cnt >= 2 and reject_cnt <= 1:
            quorum_status = "MAJORITY_ENDORSE"
        elif reject_cnt >= 2:
            quorum_status = "REJECTED"
        else:
            quorum_status = "SPLIT_INCONCLUSIVE"

        return TribunalVerdictSummary(
            quorum_status=quorum_status,
            endorse_count=endorse_cnt,
            reject_count=reject_cnt,
            abstain_count=abstain_cnt,
            veto_triggered=veto_triggered,
            dissenting_notes=dissent,
            votes=votes,
        )
