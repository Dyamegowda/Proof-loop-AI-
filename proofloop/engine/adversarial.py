"""
Adversarial Self-Verification Engine (ASVL) for PROOFLOOP AI.
Implements core falsification attacks across Classification, Regression, and Time-Series:
1. Seed / Horizon Fragility Attack
2. Data Leakage & Feature Contamination Detector
3. Permutation / Label-Shuffle Memorization Sanity Check
4. Gaussian Noise Perturbation Stress Test
5. Overfitting & Generalization Gap Audit
6. Class Imbalance & Majority-Class Trap Check (Classification)
7. Counterexample & Targeted Boundary Stress Extraction
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional
from sklearn.metrics import r2_score
from proofloop.schemas import ResearchHypothesis, AdversarialTestResult, ModelEvaluationResult
from proofloop.config import ProofLoopConfig, DEFAULT_CONFIG
from proofloop.core.models import ModelFactory
from proofloop.core.metrics import MetricsCalculator
from proofloop.engine.runner import ExperimentRunner


class AdversarialEngine:
    """Executes the core ASVL falsification attacks."""

    def __init__(self, config: ProofLoopConfig = DEFAULT_CONFIG):
        self.config = config

    @staticmethod
    def _extract_metric(res: ModelEvaluationResult, metric: str, task_type: str) -> float:
        val = getattr(res, metric, None)
        if val is not None:
            return float(val)
        if task_type in ("regression", "time_series"):
            return float(res.r2_score if res.r2_score is not None else res.test_score)
        return float(res.accuracy)

    def attack_seed_fragility(
        self,
        hypothesis: ResearchHypothesis,
        X: pd.DataFrame,
        y: pd.Series,
        challenger_params: Optional[Dict[str, Any]] = None,
        scaler_strategy: str = "standard",
        initial_baseline_res: Optional[ModelEvaluationResult] = None,
        initial_challenger_res: Optional[ModelEvaluationResult] = None
    ) -> Tuple[AdversarialTestResult, List[float], List[float], List[float], List[float]]:
        """Challenge 1: Seed / Horizon Fragility Attack across 10 independent splits."""
        task = hypothesis.task_type.value
        baseline_scores = []
        challenger_scores = []
        challenger_train_scores = []
        challenger_bal_scores = []
        per_seed_records = []
        reversals = 0

        for seed in self.config.adversarial_seeds:
            if (
                seed == self.config.default_seed
                and initial_baseline_res is not None
                and initial_challenger_res is not None
            ):
                b_res = initial_baseline_res
                c_res = initial_challenger_res
            else:
                b_res, _ = ExperimentRunner.run_single_split(
                    hypothesis.baseline_model, X, y, hypothesis.dataset_name,
                    seed=seed, task_type=task
                )
                c_res, _ = ExperimentRunner.run_single_split(
                    hypothesis.challenger_model, X, y, hypothesis.dataset_name,
                    seed=seed, model_params=challenger_params, task_type=task, scaler_strategy=scaler_strategy
                )

            b_val = self._extract_metric(b_res, hypothesis.target_metric, task)
            c_val = self._extract_metric(c_res, hypothesis.target_metric, task)

            baseline_scores.append(b_val)
            challenger_scores.append(c_val)
            challenger_train_scores.append(float(c_res.train_score))
            challenger_bal_scores.append(float(c_res.balanced_accuracy))

            per_seed_records.append({
                "seed": seed,
                "baseline": round(b_val, 4),
                "challenger": round(c_val, 4),
                "delta": round(c_val - b_val, 4)
            })

            if c_val < b_val:
                reversals += 1

        deltas = np.array(challenger_scores) - np.array(baseline_scores)
        mean_delta = float(np.mean(deltas))
        std_delta = float(np.std(deltas))
        reversal_rate = reversals / len(self.config.adversarial_seeds)
        scale_factor = 1.0
        if task in ("regression", "time_series"):
            scale_factor = max(2.5, abs(float(np.mean(baseline_scores))) * 0.15)
        elif len(X) <= 250:
            scale_factor = 1.4
        max_std = self.config.max_acceptable_seed_std * scale_factor

        passed = bool(reversal_rate <= 0.20 and mean_delta > 0 and std_delta <= max_std)
        if mean_delta < 0 and reversal_rate > 0.60:
            # Legitimate baseline superiority rather than random variance
            severity = "HIGH"
        else:
            severity = "CRITICAL" if reversal_rate > 0.40 and mean_delta > -self.config.min_effect_size else "HIGH" if not passed else "LOW"

        failure_reason = None
        if not passed:
            if reversal_rate > 0.20:
                failure_reason = f"Challenger was outperformed by baseline in {reversals}/{len(self.config.adversarial_seeds)} splits ({reversal_rate*100:.1f}% reversals)."
            elif std_delta > max_std:
                failure_reason = f"Excessive performance variance across splits (std={std_delta:.4f} > max={max_std:.4f})."
            elif mean_delta <= 0:
                failure_reason = f"Average advantage across splits is non-positive ({mean_delta:.4f})."

        result = AdversarialTestResult(
            test_name="Seed & Split Fragility Attack",
            passed=passed,
            severity=severity,
            category="ADVERSARIAL",
            details={
                "tested_seeds": self.config.adversarial_seeds,
                "per_seed_records": per_seed_records,
                "baseline_mean": float(np.mean(baseline_scores)),
                "challenger_mean": float(np.mean(challenger_scores)),
                "mean_delta": mean_delta,
                "std_delta": std_delta,
                "reversal_count": reversals,
                "reversal_rate": reversal_rate
            },
            failure_reason=failure_reason
        )

        return result, baseline_scores, challenger_scores, challenger_train_scores, challenger_bal_scores

    def attack_data_leakage(
        self,
        X: pd.DataFrame,
        y: pd.Series
    ) -> AdversarialTestResult:
        """Challenge 2: Data Leakage & Feature Contamination Detector."""
        issues = []
        suspicious_features = []

        dup_count = int(X.duplicated().sum())
        dup_ratio = dup_count / max(1, len(X))
        if dup_ratio > self.config.max_duplicate_ratio:
            issues.append(f"High duplicate row frequency: {dup_count} rows ({dup_ratio*100:.2f}%) are exact duplicates.")

        y_numeric = y.values.astype(float) if pd.api.types.is_numeric_dtype(y) else pd.factorize(y)[0].astype(float)
        correlations = {}

        for col in X.columns:
            if pd.api.types.is_numeric_dtype(X[col]):
                feat_vals = X[col].values
                if np.std(feat_vals) > 1e-9:
                    corr = float(np.corrcoef(feat_vals, y_numeric)[0, 1])
                    if not np.isnan(corr):
                        correlations[col] = round(abs(corr), 4)
                        if abs(corr) >= self.config.leakage_correlation_threshold:
                            suspicious_features.append({"feature": col, "correlation": round(corr, 4)})

        if suspicious_features:
            feat_str = ", ".join(f"{f['feature']} (r={f['correlation']})" for f in suspicious_features)
            issues.append(f"Suspicious feature-target leakage detected: {feat_str}")

        top_corrs = sorted(correlations.items(), key=lambda kv: kv[1], reverse=True)[:6]
        passed = len(issues) == 0
        severity = "CRITICAL" if suspicious_features else "HIGH" if not passed else "LOW"

        return AdversarialTestResult(
            test_name="Data Leakage & Contamination Check",
            passed=passed,
            severity=severity,
            category="LEAKAGE",
            details={
                "duplicate_count": dup_count,
                "duplicate_ratio": dup_ratio,
                "suspicious_features": suspicious_features,
                "flagged_column_names": [f["feature"] for f in suspicious_features],
                "top_correlations": [{"feature": k, "abs_corr": v} for k, v in top_corrs],
                "max_observed_correlation": max(correlations.values()) if correlations else 0.0
            },
            failure_reason="; ".join(issues) if issues else None
        )

    def attack_permutation_sanity(
        self,
        hypothesis: ResearchHypothesis,
        X: pd.DataFrame,
        y: pd.Series,
        challenger_params: Optional[Dict[str, Any]] = None,
        scaler_strategy: str = "standard"
    ) -> AdversarialTestResult:
        """
        Challenge 3: Label / Target Permutation Sanity Check.
        Uses balanced_accuracy on classification tasks so majority-class priors on
        imbalanced datasets (e.g., 87% ham / 13% spam) do not falsely trigger leakage alarms.
        """
        task = hypothesis.task_type.value
        is_reg = task in ("regression", "time_series")
        n_classes = max(2, int(y.nunique())) if not is_reg else 2
        chance_level = 0.0 if is_reg else (1.0 / n_classes)

        scores = []
        raw_metric_scores = []
        for r in range(self.config.permutation_rounds):
            rng = np.random.RandomState(self.config.default_seed + r)
            y_shuffled = pd.Series(rng.permutation(y.values), index=y.index)
            res, _ = ExperimentRunner.run_single_split(
                hypothesis.challenger_model,
                X,
                y_shuffled,
                hypothesis.dataset_name,
                seed=self.config.default_seed + r,
                model_params=challenger_params,
                task_type=task,
                scaler_strategy=scaler_strategy
            )
            if is_reg:
                scores.append(self._extract_metric(res, "r2_score", task))
                raw_metric_scores.append(self._extract_metric(res, hypothesis.target_metric, task))
            else:
                # balanced_accuracy == 1/n_classes under random labels regardless of class imbalance
                scores.append(float(res.balanced_accuracy))
                raw_metric_scores.append(self._extract_metric(res, hypothesis.target_metric, task))

        mean_perm_score = float(np.mean(scores))
        max_perm_score = float(np.max(scores))
        threshold = 0.20 if is_reg else min(self.config.permutation_max_score, chance_level + 0.15)
        passed = bool(max_perm_score <= threshold)
        severity = "CRITICAL" if not passed else "LOW"

        failure_reason = None
        if not passed:
            metric_label = "R²" if is_reg else "balanced accuracy"
            failure_reason = (
                f"Model achieved suspiciously high {metric_label} ({max_perm_score:.4f}) on completely shuffled targets! "
                f"Threshold is <= {threshold:.4f} (chance={chance_level:.2f}). Indicates leakage or memorization."
            )

        return AdversarialTestResult(
            test_name="Label Permutation Sanity Check",
            passed=passed,
            severity=severity,
            category="ADVERSARIAL",
            details={
                "evaluation_basis": "r2_score" if is_reg else "balanced_accuracy",
                "chance_level": round(chance_level, 4),
                "round_scores": [round(s, 4) for s in scores],
                "raw_target_metric_scores": [round(s, 4) for s in raw_metric_scores],
                "shuffled_metric_score": mean_perm_score,
                "max_shuffled_score": max_perm_score,
                "threshold": round(threshold, 4)
            },
            failure_reason=failure_reason
        )

    def attack_noise_perturbation(
        self,
        hypothesis: ResearchHypothesis,
        X: pd.DataFrame,
        y: pd.Series,
        challenger_params: Optional[Dict[str, Any]] = None,
        scaler_strategy: str = "standard",
        fitted_model: Optional[Any] = None,
        clean_res: Optional[ModelEvaluationResult] = None
    ) -> AdversarialTestResult:
        """Challenge 4: Gaussian Noise Stress Test."""
        task = hypothesis.task_type.value
        is_reg = task in ("regression", "time_series")
        drops = {}
        curve = []
        passed = True
        failure_reasons = []

        X_train, X_test, y_train, y_test = ExperimentRunner._split_data(
            X, y, task, 0.25, self.config.default_seed
        )

        if fitted_model is None:
            fitted_model = ModelFactory.get_model(
                hypothesis.challenger_model, seed=self.config.default_seed,
                params=challenger_params, task_type=task, scaler_strategy=scaler_strategy
            )
            fitted_model.fit(X_train, y_train)

        if clean_res is not None:
            clean_score = self._extract_metric(clean_res, "r2_score" if is_reg else hypothesis.target_metric, task)
        else:
            cp = fitted_model.predict(X_test)
            if is_reg:
                clean_score = float(r2_score(y_test.values, cp))
            else:
                proba = fitted_model.predict_proba(X_test) if hasattr(fitted_model, "predict_proba") else None
                m = MetricsCalculator.compute_classification_metrics(y_test.values, cp, proba)
                clean_score = float(m.get(hypothesis.target_metric) or m["accuracy"])

        curve.append({"sigma": 0.0, "score": round(clean_score, 4), "drop": 0.0})
        col_stds = X_train.std().replace(0, 1.0).values

        for sigma in self.config.noise_sigma_levels:
            rng = np.random.RandomState(self.config.default_seed)
            noise = rng.normal(0, sigma, size=X_test.shape) * col_stds
            X_test_noisy = pd.DataFrame(X_test.values + noise, columns=X_test.columns, index=X_test.index)

            np_pred = fitted_model.predict(X_test_noisy)
            if is_reg:
                noisy_score = float(r2_score(y_test.values, np_pred))
            else:
                proba = fitted_model.predict_proba(X_test_noisy) if hasattr(fitted_model, "predict_proba") else None
                m = MetricsCalculator.compute_classification_metrics(y_test.values, np_pred, proba)
                noisy_score = float(m.get(hypothesis.target_metric) or m["accuracy"])

            drop = clean_score - noisy_score
            drops[f"sigma_{sigma}"] = {"score": round(noisy_score, 4), "drop": round(drop, 4)}
            curve.append({"sigma": sigma, "score": round(noisy_score, 4), "drop": round(drop, 4)})

            max_drop = self.config.max_acceptable_noise_drop * (1.5 if is_reg else 1.0)
            if sigma == self.config.noise_sigma_levels[0] and drop > max_drop:
                passed = False
                failure_reasons.append(
                    f"Catastrophic performance cliff under mild standardized noise (sigma={sigma}): dropped by {drop*100:.1f}%."
                )

        return AdversarialTestResult(
            test_name="Gaussian Noise Perturbation Stress Test",
            passed=passed,
            severity="MEDIUM" if not passed else "LOW",
            category="ADVERSARIAL",
            details={
                "clean_score": clean_score,
                "perturbation_responses": drops,
                "degradation_curve": curve
            },
            failure_reason="; ".join(failure_reasons) if failure_reasons else None
        )

    def attack_overfitting_gap(
        self,
        challenger_train_scores: List[float],
        challenger_test_scores: List[float],
        task_type: str = "classification"
    ) -> AdversarialTestResult:
        """Challenge 5: Overfitting & Generalization Gap Attack."""
        mean_train = float(np.mean(challenger_train_scores))
        mean_test = float(np.mean(challenger_test_scores))
        gap = mean_train - mean_test
        limit = self.config.max_overfit_gap * (1.8 if task_type in ("regression", "time_series") else 1.0)
        passed = bool(gap <= limit)

        return AdversarialTestResult(
            test_name="Overfitting & Generalization Gap Audit",
            passed=passed,
            severity="HIGH" if not passed else "LOW",
            category="ADVERSARIAL",
            details={
                "mean_train_score": round(mean_train, 4),
                "mean_test_score": round(mean_test, 4),
                "generalization_gap": round(gap, 4),
                "max_allowed_gap": limit
            },
            failure_reason=(
                f"Severe overfitting detected: train score ({mean_train:.4f}) exceeds test score ({mean_test:.4f}) "
                f"by {gap*100:.1f}% (limit {limit*100:.1f}%)."
            ) if not passed else None
        )

    def attack_class_imbalance_trap(
        self,
        challenger_acc_scores: List[float],
        challenger_bal_scores: List[float],
        y: pd.Series,
        task_type: str = "classification"
    ) -> AdversarialTestResult:
        """Challenge 6: Class Imbalance & Majority-Class Illusion Trap (Classification only)."""
        if task_type in ("regression", "time_series"):
            return AdversarialTestResult(
                test_name="Class Imbalance & Majority Trap Check",
                passed=True,
                severity="LOW",
                category="ADVERSARIAL",
                details={"status": "Skipped (regression/time-series task)."},
                failure_reason=None
            )

        mean_acc = float(np.mean(challenger_acc_scores))
        mean_bal = float(np.mean(challenger_bal_scores))
        gap = mean_acc - mean_bal
        class_ratios = y.value_counts(normalize=True)
        minority_ratio = float(class_ratios.min())
        passed = bool(gap <= self.config.max_imbalance_gap)

        return AdversarialTestResult(
            test_name="Class Imbalance & Majority Trap Check",
            passed=passed,
            severity="HIGH" if not passed else "LOW",
            category="ADVERSARIAL",
            details={
                "mean_accuracy": round(mean_acc, 4),
                "mean_balanced_accuracy": round(mean_bal, 4),
                "imbalance_gap": round(gap, 4),
                "minority_class_ratio": round(minority_ratio, 4)
            },
            failure_reason=(
                f"Majority-class accuracy illusion: raw accuracy ({mean_acc:.4f}) exceeds balanced accuracy ({mean_bal:.4f}) "
                f"by {gap*100:.1f}% (minority class is {minority_ratio*100:.1f}% of dataset)."
            ) if not passed else None
        )

    def attack_counterexamples(
        self,
        hypothesis: ResearchHypothesis,
        X: pd.DataFrame,
        y: pd.Series,
        challenger_params: Optional[Dict[str, Any]] = None,
        scaler_strategy: str = "standard",
        fitted_model: Optional[Any] = None
    ) -> AdversarialTestResult:
        """Challenge 7: Adversarial Counterexample Generation & Targeted Boundary Stress."""
        task = hypothesis.task_type.value
        is_reg = task in ("regression", "time_series")
        X_train, X_test, y_train, y_test = ExperimentRunner._split_data(
            X, y, task, 0.25, self.config.default_seed
        )
        if fitted_model is None:
            fitted_model = ModelFactory.get_model(
                hypothesis.challenger_model, seed=self.config.default_seed,
                params=challenger_params, task_type=task, scaler_strategy=scaler_strategy
            )
            fitted_model.fit(X_train, y_train)

        preds = fitted_model.predict(X_test)
        y_arr = y_test.values
        counterexamples = []
        high_conf_errors = 0

        if is_reg:
            errors = np.abs(y_arr.astype(float) - preds.astype(float))
            order = np.argsort(-errors)[:5]
            for pos_idx in order:
                row_vals = X_test.iloc[pos_idx].to_dict()
                top_feats = {k: round(float(v), 3) for k, v in list(row_vals.items())[:4]}
                counterexamples.append({
                    "sample_index": int(X_test.index[pos_idx]),
                    "true_label": round(float(y_arr[pos_idx]), 3),
                    "predicted_label": round(float(preds[pos_idx]), 3),
                    "confidence": round(float(errors[pos_idx]), 3),
                    "key_features": top_feats
                })
        else:
            proba = fitted_model.predict_proba(X_test) if hasattr(fitted_model, "predict_proba") else None
            for pos_idx in range(len(X_test)):
                if preds[pos_idx] != y_arr[pos_idx]:
                    conf = float(np.max(proba[pos_idx])) if proba is not None else 0.5
                    if conf >= 0.85:
                        high_conf_errors += 1
                    row_vals = X_test.iloc[pos_idx].to_dict()
                    top_feats = {k: round(float(v), 3) for k, v in list(row_vals.items())[:4]}
                    counterexamples.append({
                        "sample_index": int(X_test.index[pos_idx]),
                        "true_label": int(y_arr[pos_idx]) if pd.api.types.is_numeric_dtype(y_arr) else str(y_arr[pos_idx]),
                        "predicted_label": int(preds[pos_idx]) if isinstance(preds[pos_idx], (int, float, np.integer, np.floating)) else str(preds[pos_idx]),
                        "confidence": round(conf, 4),
                        "key_features": top_feats
                    })
            counterexamples.sort(key=lambda c: c["confidence"], reverse=True)

        top_counterexamples = counterexamples[:5]

        # Targeted perturbation along highest-correlated features
        y_num = y_train.values.astype(float) if pd.api.types.is_numeric_dtype(y_train) else pd.factorize(y_train)[0].astype(float)
        feat_scores = []
        for col in X_train.columns:
            vals = X_train[col].values
            if np.std(vals) > 1e-9:
                c = abs(float(np.corrcoef(vals, y_num)[0, 1]))
                feat_scores.append((col, 0.0 if np.isnan(c) else c))
        feat_scores.sort(key=lambda x: x[1], reverse=True)
        top_cols = [c for c, _ in feat_scores[:3]]

        X_adv_plus = X_test.copy()
        X_adv_minus = X_test.copy()
        for col in top_cols:
            col_std = float(X_train[col].std()) or 1.0
            X_adv_plus[col] = X_adv_plus[col] + 0.5 * col_std
            X_adv_minus[col] = X_adv_minus[col] - 0.5 * col_std

        if is_reg:
            y_std = float(np.std(y_train.values)) or 1.0
            shift = np.maximum(
                np.abs(fitted_model.predict(X_adv_plus) - preds),
                np.abs(fitted_model.predict(X_adv_minus) - preds)
            )
            targeted_flip_rate = float(np.mean(shift > 0.75 * y_std))
            passed = bool(targeted_flip_rate <= 0.55)
        else:
            flips_plus = (fitted_model.predict(X_adv_plus) != preds)
            flips_minus = (fitted_model.predict(X_adv_minus) != preds)
            targeted_flip_rate = float(np.mean(flips_plus | flips_minus))
            high_conf_error_rate = high_conf_errors / max(1, len(X_test))
            passed = bool(targeted_flip_rate <= 0.45 and high_conf_error_rate <= 0.15)

        failure_reason = None
        if not passed:
            failure_reason = (
                f"Decision boundary vulnerability: targeted top-feature shift disrupted {targeted_flip_rate*100:.1f}% "
                f"of test predictions."
            )

        return AdversarialTestResult(
            test_name="Counterexample & Boundary Stress Extraction",
            passed=passed,
            severity="MEDIUM" if not passed else "LOW",
            category="ADVERSARIAL",
            details={
                "total_test_samples": len(X_test),
                "total_misclassified": len(counterexamples),
                "high_confidence_errors": high_conf_errors,
                "targeted_flip_rate": round(targeted_flip_rate, 4),
                "targeted_features": top_cols,
                "top_counterexamples": top_counterexamples
            },
            failure_reason=failure_reason
        )
