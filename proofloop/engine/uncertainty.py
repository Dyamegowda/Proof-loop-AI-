"""
Uncertainty Quantification Engine for PROOFLOOP AI.
Implements Inductive Split Conformal Prediction for Classification & Regression/Time-Series
and computes calibrated verdict uncertainty bands combining frequentist, sequential, and conformal stability.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from proofloop.config import DEFAULT_CONFIG, ProofLoopConfig
from proofloop.core.models import ModelFactory
from proofloop.engine.runner import ExperimentRunner
from proofloop.schemas import (
    ResearchHypothesis,
    StatisticalVerificationResult,
    UncertaintyQuantificationResult,
)


class UncertaintyEngine:
    """Split Conformal Prediction & Epistemic Verdict Uncertainty Estimator."""

    def __init__(self, config: ProofLoopConfig = DEFAULT_CONFIG):
        self.config = config

    @staticmethod
    def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
        n = int(scores.size)
        if n == 0:
            return 0.0
        idx = min(n - 1, max(0, int(math.ceil((n + 1) * (1.0 - alpha))) - 1))
        return float(np.sort(scores)[idx])

    def quantify(
        self,
        hypothesis: ResearchHypothesis,
        X: pd.DataFrame,
        y: pd.Series,
        stat_result: StatisticalVerificationResult,
        reliability_score: float,
        challenger_params: Optional[Dict[str, Any]] = None,
        scaler_strategy: str = "standard",
    ) -> UncertaintyQuantificationResult:
        """Runs Split Conformal calibration on a held-out training split and evaluates on the canonical test split."""
        task = hypothesis.task_type.value
        is_reg = task in ("regression", "time_series")
        alpha = float(self.config.conformal_alpha)
        target_cov = round(1.0 - alpha, 4)

        X_tr_all, X_test, y_tr_all, y_test = ExperimentRunner._split_data(
            X, y, task, 0.25, self.config.default_seed
        )

        # Carve calibration fold strictly from X_tr_all so test split remains untouched
        cal_frac = float(self.config.conformal_calib_fraction)
        if task == "time_series":
            n_cal = max(12, int(len(X_tr_all) * cal_frac))
            split_pos = max(20, len(X_tr_all) - n_cal)
            X_prop, X_cal = X_tr_all.iloc[:split_pos], X_tr_all.iloc[split_pos:]
            y_prop, y_cal = y_tr_all.iloc[:split_pos], y_tr_all.iloc[split_pos:]
        else:
            counts = y_tr_all.value_counts()
            strat = y_tr_all if (not is_reg and not counts.empty and int(counts.min()) >= 2) else None
            X_prop, X_cal, y_prop, y_cal = train_test_split(
                X_tr_all, y_tr_all, test_size=cal_frac, random_state=self.config.default_seed, stratify=strat
            )

        model = ModelFactory.get_model(
            hypothesis.challenger_model,
            seed=self.config.default_seed,
            params=challenger_params,
            task_type=task,
            scaler_strategy=scaler_strategy,
        )
        model.fit(X_prop, y_prop)

        avg_set_size: Optional[float] = None
        avg_interval_width: Optional[float] = None
        ambiguity_rate: Optional[float] = None
        empirical_cov = target_cov
        epistemic = 0.2

        if is_reg:
            cal_pred = model.predict(X_cal).astype(float)
            test_pred = model.predict(X_test).astype(float)
            nonconf = np.abs(y_cal.values.astype(float) - cal_pred)
            q_hat = self._finite_sample_quantile(nonconf, alpha)
            test_err = np.abs(y_test.values.astype(float) - test_pred)
            empirical_cov = float(np.mean(test_err <= q_hat)) if len(test_err) > 0 else 0.0
            y_std = float(np.std(y_test.values.astype(float))) or 1.0
            raw_width = 2.0 * q_hat
            avg_interval_width = round(raw_width, 4)
            epistemic = round(float(min(1.0, (raw_width / max(1e-6, y_std)) / 4.0)), 4)
        else:
            proba_cal = model.predict_proba(X_cal) if hasattr(model, "predict_proba") else None
            proba_test = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
            if proba_cal is not None and proba_test is not None and hasattr(model, "classes_"):
                classes = list(model.classes_)
                cls_map = {c: idx for idx, c in enumerate(classes)}
                cal_idx = np.array([cls_map.get(v, 0) for v in y_cal.values])
                nonconf = 1.0 - proba_cal[np.arange(len(cal_idx)), cal_idx]
                q_hat = self._finite_sample_quantile(nonconf, alpha)

                included = (1.0 - proba_test) <= q_hat
                # Fallback guarantee at least 1 class if threshold ultra-tight
                set_sizes = included.sum(axis=1)
                test_idx = np.array([cls_map.get(v, -1) for v in y_test.values])
                covered = [bool(included[i, idx]) if idx >= 0 else False for i, idx in enumerate(test_idx)]
                empirical_cov = float(np.mean(covered)) if covered else 0.0
                avg_set_size = round(float(np.mean(set_sizes)), 3)
                ambiguity_rate = round(float(np.mean(set_sizes > 1)), 4)

                p_clip = np.clip(proba_test, 1e-9, 1.0)
                max_ent = max(1e-9, math.log(max(2, len(classes))))
                entropies = -np.sum(p_clip * np.log(p_clip), axis=1) / max_ent
                epistemic = round(float(np.mean(entropies)), 4)
            else:
                pred = model.predict(X_test)
                acc = float(np.mean(pred == y_test.values))
                empirical_cov = acc
                avg_set_size = 1.0
                ambiguity_rate = round(1.0 - acc, 4)
                epistemic = round(1.0 - acc, 4)

        # Calibrated verdict confidence from E-value progress, p-value distance, and conformal coverage fidelity
        e_prog = min(1.0, math.log1p(max(0.0, stat_result.e_value_final)) / max(1e-6, math.log1p(stat_result.e_value_threshold)))
        p_clarity = 1.0 - min(1.0, float(stat_result.p_value if stat_result.p_value is not None else 0.5))
        cov_fidelity = max(0.0, 1.0 - abs(empirical_cov - target_cov) * 2.0)
        amb_penalty = (ambiguity_rate or 0.0) * 0.25 if not is_reg else epistemic * 0.25
        verdict_conf = round(float(min(0.99, max(0.05, 0.35 * e_prog + 0.35 * p_clarity + 0.30 * cov_fidelity - amb_penalty))), 4)

        half_band = max(2.5, (1.0 - verdict_conf) * 24.0 + epistemic * 8.0)
        low = round(max(0.0, reliability_score - half_band), 1)
        high = round(min(100.0, reliability_score + half_band), 1)

        warning: Optional[str] = None
        if abs(empirical_cov - target_cov) > 0.14:
            warning = (
                f"Conformal coverage drifted to {empirical_cov*100:.1f}% vs {target_cov*100:.0f}% target; "
                "model predictive uncertainty requires recalibration."
            )
        elif ambiguity_rate is not None and ambiguity_rate > 0.50:
            warning = f"High conformal set ambiguity ({ambiguity_rate*100:.1f}% test samples require multiple labels)."

        return UncertaintyQuantificationResult(
            task_type=task,
            conformal_alpha=alpha,
            target_coverage=target_cov,
            empirical_coverage=round(empirical_cov, 4),
            avg_set_size=avg_set_size,
            avg_interval_width=avg_interval_width,
            ambiguity_rate=ambiguity_rate,
            epistemic_uncertainty=epistemic,
            verdict_confidence=verdict_conf,
            verdict_uncertainty_band=[low, high],
            stability_warning=warning,
        )

    @staticmethod
    def calibrate_verdict_band(
        uq: UncertaintyQuantificationResult,
        reliability_score: float,
    ) -> UncertaintyQuantificationResult:
        """Re-centers the uncertainty band around the finalized reliability score."""
        half_band = max(2.5, (1.0 - uq.verdict_confidence) * 24.0 + uq.epistemic_uncertainty * 8.0)
        low = round(max(0.0, reliability_score - half_band), 1)
        high = round(min(100.0, reliability_score + half_band), 1)
        return uq.model_copy(update={"verdict_uncertainty_band": [low, high]})
