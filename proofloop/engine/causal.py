"""
Causal Reasoning Engine for PROOFLOOP AI.
Distinguishes genuine causal/structural predictive signal from spurious confounding:
1. Confounder Stratification & Simpson's Paradox Audit
2. Causal Placebo Perturbation & Conditional Residual Signal Check
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, r2_score

from proofloop.config import DEFAULT_CONFIG, ProofLoopConfig
from proofloop.schemas import AdversarialTestResult, ResearchHypothesis


class CausalReasoningEngine:
    """Runs causal intervention, confounder stratification, and spurious correlation audits."""

    def __init__(self, config: ProofLoopConfig = DEFAULT_CONFIG):
        self.config = config

    @staticmethod
    def _feature_target_corrs(X: pd.DataFrame, y: pd.Series) -> List[tuple]:
        y_num = y.values.astype(float) if pd.api.types.is_numeric_dtype(y) else pd.factorize(y)[0].astype(float)
        corrs = []
        for col in X.columns:
            vals = pd.to_numeric(X[col], errors="coerce").fillna(0.0).values.astype(float)
            if np.std(vals) > 1e-9 and np.std(y_num) > 1e-9:
                c = float(np.corrcoef(vals, y_num)[0, 1])
                corrs.append((str(col), 0.0 if np.isnan(c) else abs(c)))
            else:
                corrs.append((str(col), 0.0))
        corrs.sort(key=lambda kv: kv[1], reverse=True)
        return corrs

    def audit_confounder_stratification(
        self,
        hypothesis: ResearchHypothesis,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        baseline_model: Any,
        challenger_model: Any,
    ) -> AdversarialTestResult:
        """
        Tests whether challenger's overall advantage holds within confounder quantile strata
        (detecting Simpson's Paradox reversals caused by nuisance variables).
        """
        task = hypothesis.task_type.value
        is_reg = task in ("regression", "time_series")
        b_pred = baseline_model.predict(X_test)
        c_pred = challenger_model.predict(X_test)
        y_arr = y_test.values

        def _score(y_sub: np.ndarray, p_sub: np.ndarray) -> float:
            if is_reg:
                if np.std(y_sub) < 1e-9:
                    return 0.0
                return float(r2_score(y_sub, p_sub))
            return float(accuracy_score(y_sub, p_sub))

        overall_b = _score(y_arr, b_pred)
        overall_c = _score(y_arr, c_pred)
        overall_delta = overall_c - overall_b

        corrs = self._feature_target_corrs(X_test, y_test)
        # Skip suspected raw leakage names so this focuses on legitimate confounding covariates
        candidates = [c for c, r in corrs if not str(c).startswith("txt_hash_") and r < 0.90][:2]
        if not candidates:
            candidates = [c for c, _ in corrs[:2]]

        strata_reports: List[Dict[str, Any]] = []
        reversal_count = 0

        for col in candidates:
            vals = pd.to_numeric(X_test[col], errors="coerce").fillna(0.0)
            if vals.nunique() < 4:
                continue
            try:
                q33, q67 = np.percentile(vals, [33.3, 66.7])
                if q67 <= q33:
                    continue
                masks = [
                    ("Q1 (Low)", vals <= q33),
                    ("Q2 (Mid)", (vals > q33) & (vals <= q67)),
                    ("Q3 (High)", vals > q67),
                ]
            except Exception:
                continue

            for label, mask in masks:
                n_sub = int(mask.sum())
                if n_sub < 12:
                    continue
                y_sub = y_arr[mask]
                if not is_reg and len(np.unique(y_sub)) < 2:
                    continue
                if is_reg and np.std(y_sub) < 1e-9:
                    continue
                sb = _score(y_sub, b_pred[mask])
                sc = _score(y_sub, c_pred[mask])
                s_delta = sc - sb
                reversed_dir = bool(overall_delta > 0.015 and s_delta < -0.015)
                if reversed_dir:
                    reversal_count += 1
                strata_reports.append({
                    "confounder": col,
                    "stratum": label,
                    "samples": n_sub,
                    "baseline_score": round(sb, 4),
                    "challenger_score": round(sc, 4),
                    "stratum_delta": round(s_delta, 4),
                    "reversed": reversed_dir,
                })

        valid_strata = len(strata_reports)
        reversal_rate = (reversal_count / valid_strata) if valid_strata > 0 else 0.0
        simpson_reversal = bool(
            valid_strata >= 3
            and overall_delta > 0.015
            and reversal_rate >= self.config.causal_stratum_reversal_limit
        )
        passed = not simpson_reversal

        return AdversarialTestResult(
            test_name="Causal Confounder Stratification Audit",
            passed=passed,
            severity="HIGH" if not passed else "LOW",
            category="CAUSAL",
            details={
                "overall_delta": round(overall_delta, 4),
                "valid_strata_evaluated": valid_strata,
                "reversed_strata": reversal_count,
                "reversal_rate": round(reversal_rate, 4),
                "strata": strata_reports[:8],
            },
            failure_reason=(
                f"Simpson's Paradox confounding detected: challenger gained {overall_delta:+.4f} overall "
                f"but reversed in {reversal_count}/{valid_strata} confounder strata."
            ) if not passed else None,
        )

    def audit_placebo_and_partial_signal(
        self,
        hypothesis: ResearchHypothesis,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        fitted_challenger: Any,
        baseline_model: Any,
    ) -> AdversarialTestResult:
        """
        Do-Intervention / Placebo Permutation Check & Conditional Residual Lift:
        Randomizes weakly correlated non-causal tail features to verify challenger predictions
        do not depend on spurious noise variables, and checks conditional gain over baseline.
        """
        task = hypothesis.task_type.value
        is_reg = task in ("regression", "time_series")
        clean_pred = fitted_challenger.predict(X_test)
        base_pred = baseline_model.predict(X_test)
        y_num = y_test.values.astype(float) if pd.api.types.is_numeric_dtype(y_test) else pd.factorize(y_test)[0].astype(float)

        corrs = self._feature_target_corrs(X_train, y_train)
        weak_cols = [c for c, r in corrs if r < 0.12 and not str(c).startswith("txt_hash_")]
        placebo_cols = weak_cols[-3:] if weak_cols else []

        rng = np.random.RandomState(self.config.default_seed)
        flip_rates: List[float] = []

        if placebo_cols:
            for rep in range(3):
                X_int = X_test.copy()
                for col in placebo_cols:
                    X_int[col] = rng.permutation(X_int[col].values)
                int_pred = fitted_challenger.predict(X_int)
                if is_reg:
                    y_std = float(np.std(y_num)) or 1.0
                    shift = float(np.mean(np.abs(int_pred - clean_pred) > 0.35 * y_std))
                    flip_rates.append(shift)
                else:
                    flip_rates.append(float(np.mean(int_pred != clean_pred)))
        mean_flip_rate = float(np.mean(flip_rates)) if flip_rates else 0.0

        # Conditional gain over baseline on held-out test split
        if is_reg:
            base_err = np.abs(y_num - base_pred.astype(float))
            chal_err = np.abs(y_num - clean_pred.astype(float))
            improved_mask = chal_err < base_err
            cond_gain_rate = float(np.mean(improved_mask))
        else:
            b_ok = (base_pred == y_test.values).astype(float)
            c_ok = (clean_pred == y_test.values).astype(float)
            cond_gain_rate = float(np.mean(c_ok - b_ok))

        passed = bool(mean_flip_rate <= self.config.causal_placebo_max_flip_rate)

        return AdversarialTestResult(
            test_name="Causal Placebo & Spurious Intervention Audit",
            passed=passed,
            severity="HIGH" if not passed else "LOW",
            category="CAUSAL",
            details={
                "placebo_columns_perturbed": placebo_cols,
                "mean_prediction_flip_rate": round(mean_flip_rate, 4),
                "max_allowed_flip_rate": self.config.causal_placebo_max_flip_rate,
                "conditional_residual_gain_rate": round(cond_gain_rate, 4),
                "status": (
                    "Model robust under placebo interventions on non-causal covariates."
                    if placebo_cols and passed
                    else ("No low-correlation placebo covariates available; conditional gain logged." if not placebo_cols else "Flagged spurious sensitivity.")
                ),
            },
            failure_reason=(
                f"Spurious non-causal sensitivity: permuting weak placebo features {placebo_cols} "
                f"flipped {mean_flip_rate*100:.1f}% of test predictions (limit {self.config.causal_placebo_max_flip_rate*100:.0f}%)."
            ) if not passed else None,
        )
