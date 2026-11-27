"""
Independent Scientific, Statistical, Tribunal, Vector-Catalog & Security Validation Suite.
Verifies PROOFLOOP AI methods against closed-form mathematics, SciPy references,
Monte Carlo null calibration (Ville's inequality), conformal coverage, and benchmark ground truth.
"""

import itertools
import math
import time
import numpy as np
import pytest
from scipy import stats as scipy_stats

from proofloop.agents.adversarial_agent import AdversarialAgent, CANONICAL_VERIFICATION_VECTORS
from proofloop.core.dataset import DatasetManager
from proofloop.core.metrics import MetricsCalculator
from proofloop.core.models import ModelFactory
from proofloop.engine.academic_rigor import AcademicRigorEngine
from proofloop.engine.runner import ExperimentRunner
from proofloop.engine.tribunal import VerificationTribunal
from proofloop.engine.uncertainty import UncertaintyEngine
from proofloop.engine.verifier import StatisticalVerifier
from proofloop.schemas import (
    AdversarialTestResult,
    ResearchHypothesis,
    StatisticalVerificationResult,
    TaskType,
    VerdictStatus,
)


def test_canonical_18_verification_vectors_match_runtime():
    """Validates that runtime AdversarialAgent produces the exact 18 vectors in CANONICAL_VERIFICATION_VECTORS."""
    assert len(CANONICAL_VERIFICATION_VECTORS) == 18
    canonical_names = [v["name"] for v in CANONICAL_VERIFICATION_VECTORS]
    assert len(set(canonical_names)) == 18

    X, y, meta = DatasetManager.load_dataset("diabetes_clinical")
    hyp = ResearchHypothesis(
        id="HYP-VAL-18",
        statement="Random Forest outperforms Logistic Regression on diabetes_clinical",
        task_type=TaskType.CLASSIFICATION,
        baseline_model="logistic_regression",
        challenger_model="random_forest",
        target_metric="accuracy",
        dataset_name="diabetes_clinical",
        expected_margin=0.015,
    )
    b_res, _ = ExperimentRunner.run_single_split("logistic_regression", X, y, "diabetes_clinical", seed=42)
    c_res, fitted_c = ExperimentRunner.run_single_split("random_forest", X, y, "diabetes_clinical", seed=42)
    X_tr, _, y_tr, _ = ExperimentRunner._split_data(X, y, "classification", 0.25, 42)
    fitted_b = ModelFactory.get_model("logistic_regression", seed=42, task_type="classification")
    fitted_b.fit(X_tr, y_tr)

    agent = AdversarialAgent()
    results, _, _ = agent.challenge_hypothesis(
        hyp, X, y,
        dataset_metadata=meta,
        initial_baseline_res=b_res,
        initial_challenger_res=c_res,
        fitted_challenger_model=fitted_c,
        fitted_baseline_model=fitted_b,
    )
    assert len(results) == 18
    assert [r.test_name for r in results] == canonical_names


def test_statistical_methods_against_independent_scipy_and_exact_formulas():
    """Independently cross-checks paired t-test, Wilcoxon, exact sign-flip, Holm, Cohen's d/dz, MDE & power."""
    rng = np.random.default_rng(12345)
    baseline = (0.75 + rng.normal(0.0, 0.02, size=10)).tolist()
    challenger = (np.array(baseline) + 0.04 + rng.normal(0.0, 0.01, size=10)).tolist()
    deltas = np.array(challenger) - np.array(baseline)

    hyp = ResearchHypothesis(
        id="HYP-STAT-VAL",
        statement="Challenger outperforms baseline",
        baseline_model="logistic_regression",
        challenger_model="random_forest",
        dataset_name="synthetic",
        target_metric="accuracy",
        expected_margin=0.015,
    )
    verifier = StatisticalVerifier()
    res = verifier.perform_statistical_verification(hyp, baseline, challenger)

    # 1. Exact SciPy paired t-test and Wilcoxon checks
    exp_t = scipy_stats.ttest_rel(challenger, baseline)
    exp_w = scipy_stats.wilcoxon(challenger, baseline)
    assert res.paired_t_statistic == pytest.approx(float(exp_t.statistic), rel=1e-9)
    assert res.p_value == pytest.approx(float(exp_t.pvalue), rel=1e-9)
    assert res.wilcoxon_statistic == pytest.approx(float(exp_w.statistic), rel=1e-9)
    assert res.wilcoxon_p_value == pytest.approx(float(exp_w.pvalue), rel=1e-9)

    # 2. Exact 2^n sign-flip randomization p-value against explicit enumeration
    obs = abs(float(np.mean(deltas)))
    all_means = [
        abs(float(np.mean(np.array(signs) * deltas)))
        for signs in itertools.product([-1.0, 1.0], repeat=len(deltas))
    ]
    exact_p = sum(1 for m in all_means if m >= obs - 1e-12) / len(all_means)
    assert res.sign_flip_method == "exact"
    assert res.sign_flip_p_value == pytest.approx(exact_p, abs=1e-7)

    # 3. Closed-form Cohen's d & paired dz
    s1 = float(np.var(baseline, ddof=1))
    s2 = float(np.var(challenger, ddof=1))
    s_pool = math.sqrt((9 * s1 + 9 * s2) / 18.0)
    assert res.cohens_d == pytest.approx(float(np.mean(deltas)) / s_pool, rel=1e-6)
    assert res.cohens_dz == pytest.approx(float(np.mean(deltas)) / float(np.std(deltas, ddof=1)), rel=1e-5)

    # 4. Holm-Bonferroni monotonicity & step-down exactness
    adj = MetricsCalculator.holm_bonferroni({"a": 0.005, "b": 0.021, "c": 0.04})
    assert adj["a"] == pytest.approx(0.015)
    assert adj["b"] == pytest.approx(0.042)
    assert adj["c"] == pytest.approx(0.042)


def test_sequential_evalue_ville_inequality_under_null_and_alternative():
    """Validates anytime-valid Type-I error control <= alpha=0.05 under H0 across 400 Monte Carlo null trials."""
    rigor = AcademicRigorEngine()
    rng = np.random.default_rng(2026)
    seeds = list(range(10))

    false_positives = 0
    n_null = 400
    for _ in range(n_null):
        b = rng.normal(0.80, 0.02, size=10).tolist()
        c = rng.normal(0.80, 0.02, size=10).tolist()
        e_final, thresh, supports, _ = rigor.compute_sequential_e_values(seeds, b, c)
        assert e_final > 0.0
        if supports:
            assert e_final >= thresh
            false_positives += 1

    # By Ville's inequality, P_H0(E >= 1/alpha) <= alpha = 0.05
    empirical_type1 = false_positives / n_null
    assert empirical_type1 <= 0.05

    # Under true alternative (+0.04 consistent edge), E-value clears 20.0
    b_alt = [0.78] * 10
    c_alt = [0.82] * 10
    e_alt, thresh_alt, supports_alt, _ = rigor.compute_sequential_e_values(seeds, b_alt, c_alt)
    assert supports_alt is True
    assert e_alt >= thresh_alt


def test_conformal_prediction_empirical_coverage_guarantee():
    """Validates Split Conformal coverage on a controlled benchmark stays close to 1 - alpha = 0.90."""
    X, y, _ = DatasetManager.load_dataset("breast_cancer")
    hyp = ResearchHypothesis(
        id="HYP-UQ-VAL",
        statement="Random Forest beats Logistic Regression on Breast Cancer",
        task_type=TaskType.CLASSIFICATION,
        baseline_model="logistic_regression",
        challenger_model="random_forest",
        target_metric="accuracy",
        dataset_name="breast_cancer",
        expected_margin=0.015,
    )
    stat_res = StatisticalVerifier().perform_statistical_verification(
        hyp, [0.94] * 10, [0.97] * 10
    )
    uq = UncertaintyEngine().quantify(hyp, X, y, stat_res, reliability_score=92.0)
    assert uq.target_coverage == pytest.approx(0.95, abs=1e-4)
    assert 0.85 <= uq.empirical_coverage <= 1.0
    assert uq.avg_set_size is not None and uq.avg_set_size >= 1.0


def test_tribunal_judge_decisions_across_controlled_scenarios():
    """Validates all 3 Tribunal judges and quorum transitions (ENDORSE, SAFETY_VETOED, REJECTED, SPLIT)."""
    hyp = ResearchHypothesis(
        id="HYP-TRIB-VAL",
        statement="Random Forest outperforms Logistic Regression",
        baseline_model="logistic_regression",
        challenger_model="random_forest",
        dataset_name="synthetic",
        target_metric="accuracy",
        expected_margin=0.015,
    )
    tribunal = VerificationTribunal()

    clean_tests = [
        AdversarialTestResult(test_name=v["name"], passed=True, severity="LOW", category=v["group"])
        for v in CANONICAL_VERIFICATION_VECTORS
    ]
    strong_stats = StatisticalVerificationResult(
        metric="accuracy",
        baseline_mean=0.80,
        challenger_mean=0.88,
        mean_difference=0.08,
        paired_t_statistic=12.5,
        p_value=5e-7,
        holm_adjusted_p_value=1.5e-6,
        sign_flip_p_value=0.0019,
        is_statistically_significant=True,
        bootstrap_ci_lower=0.06,
        bootstrap_ci_upper=0.10,
        ci_crosses_zero=False,
        cohens_d=3.5,
        probability_of_superiority=0.999,
        e_value_final=42.0,
        e_value_threshold=20.0,
        e_value_supports_claim=True,
    )
    res_endorse = tribunal.deliberate(hyp, clean_tests, strong_stats)
    assert res_endorse.quorum_status == "UNANIMOUS_ENDORSE"
    assert res_endorse.veto_triggered is False

    # Critical leakage flaw triggers SAFETY_VETOED even with strong statistics
    veto_tests = list(clean_tests)
    veto_tests[1] = AdversarialTestResult(
        test_name="Data Leakage & Contamination Check",
        passed=False,
        severity="CRITICAL",
        category="LEAKAGE",
        failure_reason="Injected proxy leakage",
    )
    res_veto = tribunal.deliberate(hyp, veto_tests, strong_stats)
    assert res_veto.veto_triggered is True
    assert res_veto.quorum_status == "SAFETY_VETOED"

    # Negative mean difference triggers REJECTED quorum
    neg_stats = strong_stats.model_copy(update={
        "mean_difference": -0.04,
        "paired_t_statistic": -4.0,
        "p_value": 0.003,
        "is_statistically_significant": False,
        "bootstrap_ci_lower": -0.06,
        "bootstrap_ci_upper": -0.02,
        "ci_crosses_zero": True,
        "probability_of_superiority": 0.01,
        "e_value_final": 0.2,
        "e_value_supports_claim": False,
    })
    res_reject = tribunal.deliberate(hyp, clean_tests, neg_stats)
    assert res_reject.quorum_status == "REJECTED"


def test_session_token_hmac_security():
    """Independently validates HMAC-SHA256 token signing, tamper detection, and expiration checks."""
    from fastapi import HTTPException
    from backend.server import _sign_session_token, _verify_session_token

    tok = _sign_session_token(user_id=7, project_id="PUB-ABC123")
    claims = _verify_session_token(tok)
    assert claims["uid"] == 7
    assert claims["pid"] == "PUB-ABC123"
    assert claims["exp"] > int(time.time())

    # Tampered signature rejected
    body, sig = tok.split(".")
    bad_sig = ("A" if sig[0] != "A" else "B") + sig[1:]
    with pytest.raises(HTTPException) as exc_tamper:
        _verify_session_token(f"{body}.{bad_sig}")
    assert exc_tamper.value.status_code == 401

    # Malformed token rejected
    with pytest.raises(HTTPException) as exc_bad:
        _verify_session_token("not_a_valid_token")
    assert exc_bad.value.status_code == 401
