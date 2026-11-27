"""
Independent Statistical Verifier and Evidence Scorer for PROOFLOOP AI.
Combines hypothesis tests (Paired t-test, Wilcoxon signed-rank test),
95% Bootstrap Confidence Intervals, Sequential E-Value Accumulation (POPPER),
Sub-Hypothesis Trees, and 32-Point REFORMS Compliance Grading.
"""

import hashlib
import numpy as np
from typing import List, Dict, Any, Optional
from scipy import stats

from proofloop.schemas import (
    ResearchHypothesis,
    ModelEvaluationResult,
    AdversarialTestResult,
    StatisticalVerificationResult,
    EvidenceVerdict,
    VerdictStatus,
    ScoreAuditItem
)
from proofloop.config import ProofLoopConfig, DEFAULT_CONFIG
from proofloop.core.metrics import MetricsCalculator
from proofloop.engine.academic_rigor import AcademicRigorEngine
from proofloop.engine.tribunal import VerificationTribunal
from proofloop.engine.uncertainty import UncertaintyEngine
from proofloop.engine.reproducibility import build_execution_manifest


class StatisticalVerifier:
    """Verifies empirical evidence and computes reproducible verdicts."""

    def __init__(self, config: ProofLoopConfig = DEFAULT_CONFIG):
        self.config = config
        self.academic = AcademicRigorEngine(config=config)
        self.tribunal = VerificationTribunal(config=config)

    def perform_statistical_verification(
        self,
        hypothesis: ResearchHypothesis,
        baseline_scores: List[float],
        challenger_scores: List[float]
    ) -> StatisticalVerificationResult:
        """Runs Paired t-test, Wilcoxon, 95% Bootstrap CI, Cohen's d, and Sequential E-Value."""
        b_arr, c_arr = np.array(baseline_scores), np.array(challenger_scores)
        deltas = c_arr - b_arr

        b_mean = float(np.mean(b_arr))
        c_mean = float(np.mean(c_arr))
        mean_diff = float(np.mean(deltas))

        t_stat, p_val = None, None
        if len(deltas) >= 3 and np.std(deltas) > 1e-9:
            try:
                res = stats.ttest_rel(c_arr, b_arr)
                t_stat = float(res.statistic)
                p_val = float(res.pvalue)
            except Exception:
                t_stat, p_val = None, None

        w_stat, w_pval = None, None
        if len(deltas) >= 5 and np.any(np.abs(deltas) > 1e-9):
            try:
                w_res = stats.wilcoxon(c_arr, b_arr)
                w_stat = float(w_res.statistic)
                w_pval = float(w_res.pvalue)
            except Exception:
                w_stat, w_pval = None, None

        rng = np.random.RandomState(self.config.default_seed)
        n = len(deltas)
        if n > 1:
            boot_means = rng.choice(deltas, size=(self.config.bootstrap_samples, n), replace=True).mean(axis=1)
            alpha = 100.0 - self.config.bootstrap_ci_percentile
            ci_lower = float(np.percentile(boot_means, alpha / 2.0))
            ci_upper = float(np.percentile(boot_means, 100.0 - (alpha / 2.0)))
            ci_crosses_zero = bool(ci_lower <= 0.0 <= ci_upper or ci_upper <= 0.0)
            boot_list = boot_means.tolist()
        else:
            boot_list = [mean_diff]
            ci_lower, ci_upper = mean_diff, mean_diff
            ci_crosses_zero = bool(mean_diff <= 0.0)

        sample_hist = [round(x, 5) for x in boot_list[::max(1, len(boot_list) // 40)]]
        cohens_d = MetricsCalculator.compute_cohens_d(baseline_scores, challenger_scores)
        cohens_dz = MetricsCalculator.cohens_dz(deltas)
        sign_flip = MetricsCalculator.sign_flip_test(deltas, seed=self.config.default_seed)
        holm = MetricsCalculator.holm_bonferroni({
            "paired_t": p_val,
            "wilcoxon": w_pval,
            "sign_flip": sign_flip["p_value"],
        })
        holm_adj_p = max(holm.values()) if holm else (p_val if p_val is not None else 1.0)
        superiority = MetricsCalculator.probability_of_superiority(deltas, seed=self.config.default_seed)
        consistency = MetricsCalculator.sign_consistency(deltas)
        delta_sd = float(np.std(deltas, ddof=1)) if n > 1 else 0.0
        mde = MetricsCalculator.mde_paired(delta_sd, n, alpha=self.config.alpha_significance)
        power = MetricsCalculator.achieved_power(mean_diff, delta_sd, n, alpha=self.config.alpha_significance)
        per_seed = [
            {
                "seed": int(self.config.adversarial_seeds[idx]) if idx < len(self.config.adversarial_seeds) else idx + 1,
                "baseline": round(float(b), 5),
                "challenger": round(float(c), 5),
                "delta": round(float(d), 5),
            }
            for idx, (b, c, d) in enumerate(zip(baseline_scores, challenger_scores, deltas))
        ]

        is_reg = hypothesis.task_type.value in ("regression", "time_series")
        e_final, e_thresh, e_supports, e_traj = self.academic.compute_sequential_e_values(
            seeds=self.config.adversarial_seeds[:len(baseline_scores)],
            baseline_scores=baseline_scores,
            challenger_scores=challenger_scores,
            is_regression=is_reg
        )

        is_significant = bool(
            p_val is not None and
            p_val < self.config.alpha_significance and
            not ci_crosses_zero and
            mean_diff >= self.config.min_effect_size
        )

        return StatisticalVerificationResult(
            metric=hypothesis.target_metric,
            baseline_mean=b_mean,
            challenger_mean=c_mean,
            mean_difference=mean_diff,
            paired_t_statistic=t_stat,
            p_value=p_val,
            wilcoxon_statistic=w_stat,
            wilcoxon_p_value=w_pval,
            is_statistically_significant=is_significant,
            bootstrap_ci_lower=ci_lower,
            bootstrap_ci_upper=ci_upper,
            ci_crosses_zero=ci_crosses_zero,
            cohens_d=cohens_d,
            bootstrap_distribution_sample=sample_hist,
            sign_flip_p_value=round(float(sign_flip["p_value"]), 8),
            sign_flip_method=sign_flip["method"],
            holm_adjusted_p_value=round(float(holm_adj_p), 8),
            cohens_dz=round(float(cohens_dz), 6),
            probability_of_superiority=round(float(superiority), 4),
            sign_consistency=round(float(consistency), 4),
            mde_80pct_power=round(float(mde), 5) if mde is not None else None,
            achieved_power=round(float(power), 4),
            per_seed_deltas=per_seed,
            e_value_final=e_final,
            e_value_threshold=e_thresh,
            e_value_supports_claim=e_supports,
            e_value_trajectory=e_traj
        )

    def assess_evidence_and_verdict(
        self,
        hypothesis: ResearchHypothesis,
        adversarial_tests: List[AdversarialTestResult],
        stat_result: StatisticalVerificationResult,
        baseline_eval: Optional[ModelEvaluationResult] = None,
        challenger_eval: Optional[ModelEvaluationResult] = None,
        dataset_metadata: Optional[Dict[str, Any]] = None,
        iteration: int = 1,
        remediation_notes: Optional[str] = None,
        uncertainty: Optional[Any] = None,
        challenger_params: Optional[Dict[str, Any]] = None,
        scaler_strategy: str = "standard",
        dataset_flags: Optional[Dict[str, Any]] = None,
    ) -> EvidenceVerdict:
        """Integrates adversarial/causal audits, conformal UQ, 3-judge tribunal, E-values, Sub-Hypotheses, and REFORMS."""
        score = 100.0
        failures = []
        findings = []
        audit: List[ScoreAuditItem] = [
            ScoreAuditItem(reason="Base Scientific Credibility Score", delta=100.0, category="BASE")
        ]

        critical_failure = False

        for test in adversarial_tests:
            if not test.passed:
                failures.append(f"{test.test_name}: {test.failure_reason}")
                if test.severity == "CRITICAL":
                    critical_failure = True
                    penalty = -40.0
                elif test.severity == "HIGH":
                    penalty = -20.0
                else:
                    penalty = -10.0
                score += penalty
                audit.append(ScoreAuditItem(reason=f"Failed {test.test_name}", delta=penalty, category=test.category))
            else:
                findings.append(f"Passed: {test.test_name}")

        if stat_result.ci_crosses_zero:
            score -= 20.0
            failures.append("Bootstrap Confidence Interval crosses zero (95% CI contains 0.0 or negative effect).")
            audit.append(ScoreAuditItem(reason="95% Bootstrap CI crosses zero", delta=-20.0, category="STATISTICAL"))
        else:
            findings.append(f"Bootstrap 95% CI strictly positive: [{stat_result.bootstrap_ci_lower:.4f}, {stat_result.bootstrap_ci_upper:.4f}]")

        if stat_result.p_value is not None:
            if stat_result.mean_difference <= 0:
                score -= 15.0
                failures.append(f"Challenger did not outperform baseline on average (mean delta={stat_result.mean_difference:+.4f}).")
                audit.append(ScoreAuditItem(reason="Non-positive mean difference vs baseline", delta=-15.0, category="STATISTICAL"))
            elif stat_result.p_value >= self.config.alpha_significance:
                score -= 15.0
                failures.append(f"Not statistically significant: p-value ({stat_result.p_value:.4f}) >= {self.config.alpha_significance}")
                audit.append(ScoreAuditItem(reason=f"p-value >= {self.config.alpha_significance}", delta=-15.0, category="STATISTICAL"))
            else:
                findings.append(f"Statistically significant improvement: p-value = {stat_result.p_value:.4e} < {self.config.alpha_significance}")

        if stat_result.e_value_supports_claim:
            findings.append(f"POPPER Sequential E-Value = {stat_result.e_value_final:.2f} >= {stat_result.e_value_threshold:.1f}")
        else:
            score -= 8.0
            failures.append(f"Sequential E-value ({stat_result.e_value_final:.2f}) below anytime-valid threshold ({stat_result.e_value_threshold:.1f}).")
            audit.append(ScoreAuditItem(reason="Sequential E-value below 1/alpha threshold", delta=-8.0, category="STATISTICAL"))

        if stat_result.mean_difference < hypothesis.expected_margin:
            score -= 10.0
            failures.append(
                f"Effect size ({stat_result.mean_difference:.4f}) did not meet hypothesized margin ({hypothesis.expected_margin:.4f})."
            )
            audit.append(ScoreAuditItem(reason="Effect size below hypothesized margin", delta=-10.0, category="EFFECT_SIZE"))

        reliability_score = max(0.0, min(100.0, score))

        if uncertainty is not None:
            uncertainty = UncertaintyEngine.calibrate_verdict_band(uncertainty, round(reliability_score, 1))

        tribunal_summary = self.tribunal.deliberate(
            hypothesis=hypothesis,
            adversarial_tests=adversarial_tests,
            stat_result=stat_result,
            uncertainty=uncertainty,
        )

        has_integrity_flaw = any(
            not t.passed and (t.category == "LEAKAGE" or "Permutation" in t.test_name)
            for t in adversarial_tests
        )
        baseline_won = stat_result.mean_difference < 0 and not stat_result.is_statistically_significant

        if critical_failure or tribunal_summary.veto_triggered or reliability_score < 40.0:
            verdict = VerdictStatus.FALSIFIED
            if has_integrity_flaw:
                stop_reason = "critical_leakage_or_integrity_flaw"
                recommendation = (
                    "HYPOTHESIS REJECTED / FALSIFIED: Experimental evidence failed under adversarial or leakage testing. "
                    "The apparent performance gain is unreplicable, leaked, or fragile under stress."
                )
            elif baseline_won:
                stop_reason = "challenger_outperformed_by_baseline"
                recommendation = (
                    f"CLAIM REFUTED ({hypothesis.challenger_model} vs {hypothesis.baseline_model}): No leakage detected, "
                    f"but baseline outperformed challenger across splits (delta={stat_result.mean_difference:+.4f})."
                )
            else:
                stop_reason = "reliability_score_below_falsification_floor"
                recommendation = (
                    "HYPOTHESIS FALSIFIED: Combined adversarial stability, calibration, and statistical checks "
                    "dropped reliability below the acceptance threshold."
                )
        elif reliability_score >= 70.0 and stat_result.is_statistically_significant and tribunal_summary.quorum_status in ("UNANIMOUS_ENDORSE", "MAJORITY_ENDORSE"):
            verdict = VerdictStatus.SUPPORTED
            stop_reason = "resolved_statistically_and_adversarially"
            recommendation = (
                f"HYPOTHESIS ACCEPTED ({tribunal_summary.quorum_status.replace('_', ' ')}): Survived 18-vector "
                f"adversarial, causal, and leakage audits with statistically significant outperformance (p < 0.05)."
            )
        else:
            verdict = VerdictStatus.INCONCLUSIVE
            stop_reason = "marginal_or_underpowered_or_flagged_diagnostics"
            recommendation = (
                "HYPOTHESIS INCONCLUSIVE: Marginal evidence observed, or Tribunal quorum was split due to statistical "
                "power, conformal uncertainty, causal, or calibration warnings."
            )

        from proofloop.core.canonical import build_hash_ledger

        fingerprint_content = f"{hypothesis.id}:iter{iteration}:{hypothesis.statement}:{stat_result.mean_difference}:{reliability_score}"
        fingerprint = hashlib.sha256(fingerprint_content.encode("utf-8")).hexdigest()[:16]

        # Sub-Hypotheses & REFORMS 32-Point Checklist
        sub_hyps = []
        reforms_score, reforms_total, reforms_list = 0, 32, []
        if baseline_eval is not None and challenger_eval is not None:
            sub_hyps = self.academic.evaluate_sub_hypotheses(
                hypothesis, baseline_eval, challenger_eval, stat_result, adversarial_tests
            )
            reforms_score, reforms_total, reforms_list = self.academic.evaluate_reforms_checklist(
                hypothesis, dataset_metadata or {}, baseline_eval, challenger_eval,
                adversarial_tests, stat_result, fingerprint
            )

        manifest = build_execution_manifest(
            hypothesis=hypothesis,
            dataset_metadata=dataset_metadata or {},
            config=self.config,
            challenger_params=challenger_params,
            scaler_strategy=scaler_strategy,
            dataset_flags=dataset_flags,
        )

        ledger_records = [
            {
                "kind": "hypothesis",
                "label": hypothesis.id,
                "payload": {
                    "statement": hypothesis.statement,
                    "baseline": hypothesis.baseline_model,
                    "challenger": hypothesis.challenger_model,
                    "dataset": hypothesis.dataset_name,
                    "metric": hypothesis.target_metric,
                    "margin": hypothesis.expected_margin,
                },
            },
            {
                "kind": "statistics",
                "label": "paired_verification",
                "payload": {
                    "mean_difference": stat_result.mean_difference,
                    "p_value": stat_result.p_value,
                    "wilcoxon_p_value": stat_result.wilcoxon_p_value,
                    "sign_flip_p_value": stat_result.sign_flip_p_value,
                    "holm_adjusted_p_value": stat_result.holm_adjusted_p_value,
                    "e_value_final": stat_result.e_value_final,
                    "cohens_dz": stat_result.cohens_dz,
                },
            },
            {
                "kind": "challenges",
                "label": f"{len(adversarial_tests)}_vector_battery",
                "payload": [
                    {"test": t.test_name, "passed": t.passed, "severity": t.severity}
                    for t in adversarial_tests
                ],
            },
            {
                "kind": "tribunal",
                "label": tribunal_summary.quorum_status,
                "payload": {
                    "quorum_status": tribunal_summary.quorum_status,
                    "endorse_count": tribunal_summary.endorse_count,
                    "reject_count": tribunal_summary.reject_count,
                    "abstain_count": tribunal_summary.abstain_count,
                    "veto_triggered": tribunal_summary.veto_triggered,
                    "conformal_coverage": uncertainty.empirical_coverage if uncertainty else None,
                    "verdict_confidence": uncertainty.verdict_confidence if uncertainty else None,
                },
            },
            {
                "kind": "verdict",
                "label": f"iter_{iteration}_{verdict.value}",
                "payload": {
                    "verdict": verdict.value,
                    "reliability_score": round(reliability_score, 1),
                    "reforms_score": reforms_score,
                    "stop_reason": stop_reason,
                },
            },
        ]
        hash_ledger, hash_chain_root = build_hash_ledger(ledger_records)

        return EvidenceVerdict(
            hypothesis_id=hypothesis.id,
            hypothesis_statement=hypothesis.statement,
            verdict=verdict,
            evidence_reliability_score=round(reliability_score, 1),
            score_audit=audit,
            key_findings=findings,
            adversarial_failures=failures,
            statistical_summary={
                "mean_difference": stat_result.mean_difference,
                "p_value": stat_result.p_value,
                "wilcoxon_p_value": stat_result.wilcoxon_p_value,
                "sign_flip_p_value": stat_result.sign_flip_p_value,
                "holm_adjusted_p_value": stat_result.holm_adjusted_p_value,
                "bootstrap_ci": [stat_result.bootstrap_ci_lower, stat_result.bootstrap_ci_upper],
                "cohens_d": stat_result.cohens_d,
                "cohens_dz": stat_result.cohens_dz,
                "probability_of_superiority": stat_result.probability_of_superiority,
                "mde_80pct_power": stat_result.mde_80pct_power,
                "achieved_power": stat_result.achieved_power,
                "e_value_final": stat_result.e_value_final,
            },
            sub_hypotheses=sub_hyps,
            reforms_score=reforms_score,
            reforms_total=reforms_total,
            reforms_checklist=reforms_list,
            reproducibility_fingerprint=fingerprint,
            recommendation=recommendation,
            stop_reason=stop_reason,
            hash_chain_root=hash_chain_root,
            hash_ledger=hash_ledger,
            iteration=iteration,
            remediation_notes=remediation_notes,
            uncertainty=uncertainty,
            tribunal=tribunal_summary,
            execution_manifest=manifest,
        )
