"""
Metrics and Statistical Utilities for PROOFLOOP AI.
Calculates:
- Binary & Multiclass Classification Metrics + Probability Calibration (Brier Score, ECE, Bins)
- Regression & Time-Series Metrics (R2, RMSE, MAE, Residual Heteroscedasticity)
- Vectorized Bootstrap Confidence Intervals and Cohen's d Effect Sizes
"""

import math
import numpy as np
from typing import Dict, Any, List, Tuple, Optional, Sequence
from scipy import stats as scipy_stats
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
    r2_score,
    mean_squared_error,
    mean_absolute_error,
)


class MetricsCalculator:
    """Computes multidimensional evaluation metrics, calibration curves, and statistical intervals."""

    @staticmethod
    def compute_calibration_metrics(
        y_true: np.ndarray,
        y_proba: np.ndarray,
        n_bins: int = 10
    ) -> Tuple[float, float, List[Dict[str, Any]]]:
        """
        Computes Brier Score, Expected Calibration Error (ECE), and 10-bin calibration curve.
        Supports both binary and multiclass probabilities cleanly.
        """
        unique_classes = np.unique(y_true)
        is_binary = len(unique_classes) == 2

        if is_binary and y_proba.ndim == 2 and y_proba.shape[1] >= 2:
            pos_lbl = unique_classes[1]
            y_bin = (y_true == pos_lbl).astype(float)
            probs = y_proba[:, 1]
            brier = float(brier_score_loss(y_bin, probs))
            confidences = probs
            outcomes = y_bin
        elif y_proba.ndim == 2:
            # Multiclass top-class confidence calibration & multiclass Brier score
            class_to_idx = {c: idx for idx, c in enumerate(unique_classes)}
            one_hot = np.zeros_like(y_proba)
            for i, val in enumerate(y_true):
                idx = class_to_idx.get(val, 0)
                if idx < y_proba.shape[1]:
                    one_hot[i, idx] = 1.0
            brier = float(np.mean(np.sum((y_proba - one_hot) ** 2, axis=1)))
            pred_idx = np.argmax(y_proba, axis=1)
            confidences = np.max(y_proba, axis=1)
            outcomes = (pred_idx == np.array([class_to_idx.get(v, -1) for v in y_true])).astype(float)
        else:
            probs = np.clip(y_proba.ravel(), 0.0, 1.0)
            y_bin = (y_true == unique_classes[-1]).astype(float)
            brier = float(brier_score_loss(y_bin, probs))
            confidences = probs
            outcomes = y_bin

        edges = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        bins_data: List[Dict[str, Any]] = []
        total_n = max(1, len(confidences))

        for b in range(n_bins):
            lo, hi = edges[b], edges[b + 1]
            if b == n_bins - 1:
                mask = (confidences >= lo) & (confidences <= hi)
            else:
                mask = (confidences >= lo) & (confidences < hi)
            cnt = int(np.sum(mask))
            if cnt > 0:
                mean_pred = float(np.mean(confidences[mask]))
                frac_pos = float(np.mean(outcomes[mask]))
                ece += (cnt / total_n) * abs(mean_pred - frac_pos)
                bins_data.append({
                    "bin_lower": round(float(lo), 2),
                    "bin_upper": round(float(hi), 2),
                    "mean_predicted_prob": round(mean_pred, 4),
                    "fraction_of_positives": round(frac_pos, 4),
                    "count": cnt
                })

        return brier, float(ece), bins_data

    @staticmethod
    def compute_classification_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray = None
    ) -> Dict[str, Any]:
        """Calculates binary and multiclass classification metrics + probability calibration."""
        unique_classes = np.unique(y_true)
        is_binary = len(unique_classes) == 2
        is_multiclass = len(unique_classes) > 2

        acc = float(accuracy_score(y_true, y_pred))
        bal_acc = float(balanced_accuracy_score(y_true, y_pred))
        if is_binary:
            pos_lbl = unique_classes[1]
            prec = float(precision_score(y_true, y_pred, average="binary", pos_label=pos_lbl, zero_division=0))
            rec = float(recall_score(y_true, y_pred, average="binary", pos_label=pos_lbl, zero_division=0))
            f1 = float(f1_score(y_true, y_pred, average="binary", pos_label=pos_lbl, zero_division=0))
        else:
            prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
            rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
            f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

        roc_auc = None
        brier_score = None
        ece = None
        calibration_bins: List[Dict[str, Any]] = []

        if y_proba is not None:
            try:
                if is_multiclass:
                    roc_auc = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted"))
                else:
                    prob_col = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
                    roc_auc = float(roc_auc_score(y_true, prob_col))
            except Exception:
                roc_auc = None

            try:
                brier_score, ece, calibration_bins = MetricsCalculator.compute_calibration_metrics(y_true, y_proba)
            except Exception:
                brier_score, ece, calibration_bins = None, None, []

        cm = confusion_matrix(y_true, y_pred).tolist()

        return {
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "roc_auc": roc_auc,
            "brier_score": brier_score,
            "ece": ece,
            "calibration_bins": calibration_bins,
            "confusion_matrix": cm
        }

    @staticmethod
    def compute_regression_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, Any]:
        """Calculates regression and time-series metrics + residual heteroscedasticity ratio."""
        r2 = float(r2_score(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))

        # Residual heteroscedasticity check: compare error variance on upper vs lower predicted halves
        residuals = np.abs(y_true - y_pred)
        median_pred = np.median(y_pred)
        low_res = residuals[y_pred <= median_pred]
        high_res = residuals[y_pred > median_pred]
        if len(low_res) > 2 and len(high_res) > 2:
            v1 = float(np.var(low_res)) + 1e-9
            v2 = float(np.var(high_res)) + 1e-9
            hetero_ratio = float(max(v1, v2) / min(v1, v2))
        else:
            hetero_ratio = 1.0

        return {
            "r2_score": r2,
            "rmse": rmse,
            "mae": mae,
            "neg_rmse": -rmse,
            "neg_mae": -mae,
            "residual_heteroscedasticity_ratio": hetero_ratio
        }

    @staticmethod
    def bootstrap_metric_difference(
        baseline_scores: List[float],
        challenger_scores: List[float],
        n_bootstraps: int = 1000,
        ci_level: float = 95.0,
        seed: int = 42
    ) -> Tuple[float, float, float, bool]:
        """Computes vectorized non-parametric Bootstrap Confidence Interval."""
        rng = np.random.RandomState(seed)
        deltas = np.array(challenger_scores, dtype=float) - np.array(baseline_scores, dtype=float)
        mean_diff = float(np.mean(deltas))

        if len(deltas) <= 1:
            return mean_diff, mean_diff, mean_diff, (mean_diff <= 0.0)

        samples = rng.choice(deltas, size=(n_bootstraps, len(deltas)), replace=True)
        bootstrap_means = samples.mean(axis=1)

        alpha = 100.0 - ci_level
        ci_lower = float(np.percentile(bootstrap_means, alpha / 2.0))
        ci_upper = float(np.percentile(bootstrap_means, 100.0 - (alpha / 2.0)))
        crosses_zero = bool(ci_lower <= 0.0 <= ci_upper or ci_upper <= 0.0)

        return mean_diff, ci_lower, ci_upper, crosses_zero

    @staticmethod
    def compute_cohens_d(group1: List[float], group2: List[float]) -> float:
        """Computes Cohen's d effect size between challenger (group2) and baseline (group1)."""
        x1, x2 = np.array(group1, dtype=float), np.array(group2, dtype=float)
        n1, n2 = len(x1), len(x2)
        if n1 <= 1 or n2 <= 1:
            return 0.0
        s1, s2 = np.var(x1, ddof=1), np.var(x2, ddof=1)
        if s1 == 0 and s2 == 0:
            return 0.0
        s_pooled = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
        if s_pooled == 0:
            return 0.0
        return float((np.mean(x2) - np.mean(x1)) / s_pooled)

    @staticmethod
    def cohens_dz(diffs: Sequence[float]) -> float:
        """Paired standardised effect size (mean difference / SD of paired differences)."""
        arr = np.asarray(list(diffs), dtype=float)
        arr = arr[~np.isnan(arr)]
        if arr.size < 2:
            return 0.0
        sd = float(arr.std(ddof=1))
        return 0.0 if sd == 0 else float(arr.mean() / sd)

    @staticmethod
    def probability_of_superiority(diffs: Sequence[float], n_boot: int = 2000, seed: int = 42) -> float:
        """Bootstrap P(mean paired difference > 0)."""
        arr = np.asarray(list(diffs), dtype=float)
        arr = arr[~np.isnan(arr)]
        if arr.size == 0:
            return 0.5
        rng = np.random.default_rng(seed)
        boots = arr[rng.integers(0, arr.size, size=(n_boot, arr.size))].mean(axis=1)
        return float(np.mean(boots > 0))

    @staticmethod
    def sign_consistency(diffs: Sequence[float], tolerance: float = 0.0) -> float:
        """Fraction of paired folds/seeds strictly supporting positive improvement."""
        arr = np.asarray(list(diffs), dtype=float)
        arr = arr[~np.isnan(arr)]
        if arr.size == 0:
            return 0.0
        return float(np.sum(arr > tolerance) / arr.size)

    @staticmethod
    def mde_paired(sd: float, n: int, alpha: float = 0.05, power: float = 0.80) -> Optional[float]:
        """Minimum detectable paired effect at the requested power level."""
        if n < 2 or sd <= 0:
            return None
        z_alpha = float(scipy_stats.norm.ppf(1.0 - alpha / 2.0))
        z_beta = float(scipy_stats.norm.ppf(power))
        return float((z_alpha + z_beta) * sd / math.sqrt(n))

    @staticmethod
    def achieved_power(effect: float, sd: float, n: int, alpha: float = 0.05) -> float:
        """Approximate achieved statistical power for a paired comparison."""
        if n < 2 or sd <= 0:
            return 0.0
        z = abs(effect) * math.sqrt(n) / sd
        return float(scipy_stats.norm.cdf(z - float(scipy_stats.norm.ppf(1.0 - alpha / 2.0))))

    @staticmethod
    def folds_needed(sd: float, effect: float, alpha: float = 0.05, power: float = 0.80) -> Optional[int]:
        if effect <= 0 or sd <= 0:
            return None
        z_alpha = float(scipy_stats.norm.ppf(1.0 - alpha / 2.0))
        z_beta = float(scipy_stats.norm.ppf(power))
        return int(math.ceil(((z_alpha + z_beta) * sd / effect) ** 2))

    @staticmethod
    def sign_flip_test(diffs: Sequence[float], n_resamples: int = 20000, seed: int = 42) -> Dict[str, Any]:
        """
        Exact sign-flip randomisation test (enumerates full 2^n space when n <= 16).
        Weak distributional assumption (symmetry under null) without requiring normality.
        """
        arr = np.asarray(list(diffs), dtype=float)
        arr = arr[~np.isnan(arr)]
        n = int(arr.size)
        if n < 2 or np.allclose(arr, 0):
            return {"statistic": 0.0, "p_value": 1.0, "n": n, "method": "exact"}
        observed = abs(float(arr.mean()))
        if n <= 16:
            signs = np.array(np.meshgrid(*[[-1.0, 1.0]] * n)).T.reshape(-1, n)
            null = np.abs((signs * arr).mean(axis=1))
            p_val = float(np.mean(null >= observed - 1e-12))
            method = "exact"
        else:
            rng = np.random.default_rng(seed)
            signs = rng.choice([-1.0, 1.0], size=(n_resamples, n))
            null = np.abs((signs * arr).mean(axis=1))
            p_val = float((np.sum(null >= observed) + 1) / (n_resamples + 1))
            method = "monte_carlo"
        return {"statistic": round(float(arr.mean()), 6), "p_value": p_val, "n": n, "method": method}

    @staticmethod
    def holm_bonferroni(p_values: Dict[str, Optional[float]]) -> Dict[str, float]:
        """Holm-Bonferroni step-down multiplicity correction across correlated tests."""
        items = [(name, float(p)) for name, p in p_values.items() if p is not None and not math.isnan(float(p))]
        if not items:
            return {}
        items.sort(key=lambda kv: kv[1])
        m = len(items)
        adjusted: Dict[str, float] = {}
        running = 0.0
        for rank, (name, p) in enumerate(items):
            val = min(1.0, (m - rank) * p)
            running = max(running, val)
            adjusted[name] = float(running)
        return adjusted
