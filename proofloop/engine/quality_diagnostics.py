"""
ML Quality, Bias, Calibration, Drift & Structural Leakage Diagnostics (Category B + Temporal/Group Audits).
Inspired by Giskard, Deepchecks, Evidently AI, and Kapoor & Narayanan (Patterns 2023).
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, GroupKFold, TimeSeriesSplit, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, r2_score

from proofloop.schemas import AdversarialTestResult, ResearchHypothesis, ModelEvaluationResult
from proofloop.config import ProofLoopConfig, DEFAULT_CONFIG
from proofloop.core.models import ModelFactory


class QualityDiagnosticsEngine:
    """Runs ML quality, calibration, drift, slice-bias, shortcut, and structural leakage audits."""

    def __init__(self, config: ProofLoopConfig = DEFAULT_CONFIG):
        self.config = config

    def audit_subgroup_slices(
        self,
        hypothesis: ResearchHypothesis,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        fitted_model: Any
    ) -> AdversarialTestResult:
        """
        Category B #7: Subgroup & Demographic Slice Vulnerability Scanner (Giskard-style).
        Evaluates performance across quantile slices of leading features to catch hidden slice failures.
        """
        preds = fitted_model.predict(X_test)
        y_arr = y_test.values
        is_reg = hypothesis.task_type.value in ("regression", "time_series")

        overall = float(r2_score(y_arr, preds)) if is_reg else float(accuracy_score(y_arr, preds))

        # Select up to 3 top-correlated numeric features for slicing
        y_num = y_arr.astype(float) if pd.api.types.is_numeric_dtype(y_arr) else pd.factorize(y_arr)[0].astype(float)
        corrs = []
        for col in X_test.columns:
            vals = X_test[col].values.astype(float)
            if np.std(vals) > 1e-9:
                c = abs(float(np.corrcoef(vals, y_num)[0, 1]))
                if not np.isnan(c):
                    corrs.append((col, c))
        corrs.sort(key=lambda x: x[1], reverse=True)
        slice_cols = [c for c, _ in corrs[:3]]

        slices_info: List[Dict[str, Any]] = []
        worst_drop = 0.0
        worst_slice_desc = None

        for col in slice_cols:
            vals = X_test[col]
            if vals.nunique() < 3:
                continue
            try:
                q33, q67 = np.percentile(vals, [33.3, 66.7])
                masks = [
                    ("Bottom 33%", vals <= q33),
                    ("Middle 34%", (vals > q33) & (vals <= q67)),
                    ("Top 33%", vals > q67),
                ]
            except Exception:
                continue

            for label, mask in masks:
                n_slice = int(mask.sum())
                if n_slice < 10:
                    continue
                y_sub = y_arr[mask]
                p_sub = preds[mask]
                if is_reg and np.std(y_sub) < 1e-9:
                    continue
                slice_score = float(r2_score(y_sub, p_sub)) if is_reg else float(accuracy_score(y_sub, p_sub))
                drop = overall - slice_score
                slices_info.append({
                    "feature": col,
                    "slice": label,
                    "samples": n_slice,
                    "score": round(slice_score, 4),
                    "drop_vs_overall": round(drop, 4)
                })
                if drop > worst_drop:
                    worst_drop = drop
                    worst_slice_desc = f"{col} [{label}] ({n_slice} samples): {slice_score:.4f} vs overall {overall:.4f}"

        passed = bool(worst_drop <= self.config.max_subgroup_drop)
        return AdversarialTestResult(
            test_name="Subgroup & Slice Vulnerability Scan",
            passed=passed,
            severity="HIGH" if not passed else "LOW",
            category="QUALITY_DIAGNOSTIC",
            details={
                "overall_score": round(overall, 4),
                "worst_drop": round(worst_drop, 4),
                "max_allowed_drop": self.config.max_subgroup_drop,
                "slices": sorted(slices_info, key=lambda s: s["drop_vs_overall"], reverse=True)[:8]
            },
            failure_reason=(
                f"Subgroup bias vulnerability detected in {worst_slice_desc} (drop {worst_drop*100:.1f}% > {self.config.max_subgroup_drop*100:.1f}%)."
            ) if not passed else None
        )

    @staticmethod
    def _compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
        """Calculates Population Stability Index (PSI) between reference and target distributions."""
        try:
            quantiles = np.linspace(0, 100, bins + 1)
            edges = np.unique(np.percentile(expected, quantiles))
            if len(edges) < 3:
                return 0.0
            exp_cnt, _ = np.histogram(expected, bins=edges)
            act_cnt, _ = np.histogram(actual, bins=edges)
            exp_pct = np.clip(exp_cnt / max(1, len(expected)), 1e-4, 1.0)
            act_pct = np.clip(act_cnt / max(1, len(actual)), 1e-4, 1.0)
            return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
        except Exception:
            return 0.0

    def audit_covariate_drift(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        task_type: str = "classification"
    ) -> AdversarialTestResult:
        """
        Category B #8: Train-Test Distribution & Covariate Drift Detector (Deepchecks/Evidently-style).
        Runs two-sample KS tests, PSI, and Wasserstein distances across numeric columns.
        Chronological index/trend columns in time_series tasks are excluded from drift failure alarms.
        """
        drifted_features = []
        feature_drift_rows = []
        max_psi = 0.0
        time_index_hints = ("trend", "timestamp", "time", "date", "index", "step")

        for col in X_train.columns:
            tr = X_train[col].values.astype(float)
            te = X_test[col].values.astype(float)
            if np.std(tr) < 1e-9 and np.std(te) < 1e-9:
                continue
            if task_type == "time_series" and any(k in str(col).lower() for k in time_index_hints):
                continue
            ks_res = stats.ks_2samp(tr, te)
            psi = self._compute_psi(tr, te)
            std_scale = float(np.std(tr)) or 1.0
            w_dist = float(stats.wasserstein_distance(tr, te) / std_scale)

            max_psi = max(max_psi, psi)
            is_drifted = bool(psi >= self.config.max_psi_drift and ks_res.pvalue < self.config.min_ks_pvalue)
            if is_drifted:
                drifted_features.append(col)

            feature_drift_rows.append({
                "feature": col,
                "ks_pvalue": round(float(ks_res.pvalue), 4),
                "psi": round(psi, 4),
                "norm_wasserstein": round(w_dist, 4),
                "drifted": is_drifted
            })

        feature_drift_rows.sort(key=lambda r: r["psi"], reverse=True)
        drift_ratio = len(drifted_features) / max(1, len(feature_drift_rows))
        max_psi_limit = 0.85 if task_type == "time_series" else 0.60
        passed = bool(drift_ratio <= 0.25 and max_psi < max_psi_limit)

        return AdversarialTestResult(
            test_name="Train-Test Covariate Drift (KS / PSI / Wasserstein)",
            passed=passed,
            severity="MEDIUM" if not passed else "LOW",
            category="QUALITY_DIAGNOSTIC",
            details={
                "drifted_feature_count": len(drifted_features),
                "drifted_features": drifted_features,
                "max_psi": round(max_psi, 4),
                "feature_reports": feature_drift_rows[:8]
            },
            failure_reason=(
                f"Train-test covariate drift detected on {len(drifted_features)} feature(s) "
                f"(max PSI={max_psi:.3f}, features={drifted_features[:3]})."
            ) if not passed else None
        )

    def audit_preprocessing_leakage(
        self,
        hypothesis: ResearchHypothesis,
        X: pd.DataFrame,
        y: pd.Series,
        challenger_params: Optional[Dict[str, Any]] = None
    ) -> AdversarialTestResult:
        """
        Category B #9: Preprocessing Leakage Simulator ('Clean vs Naive Global-Scaled Pipeline').
        Quantifies how much apparent score inflation occurs if preprocessing is fit across all X before splitting.
        """
        is_reg = hypothesis.task_type.value in ("regression", "time_series")
        task = hypothesis.task_type.value
        counts = y.value_counts()
        strat = y if (not is_reg and not counts.empty and int(counts.min()) >= 2) else None

        # 1. Clean isolated split
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.25, random_state=self.config.default_seed,
            stratify=strat
        )
        clean_model = ModelFactory.get_model(
            hypothesis.challenger_model, seed=self.config.default_seed,
            params=challenger_params, task_type=task
        )
        clean_model.fit(X_tr, y_tr)
        clean_pred = clean_model.predict(X_te)
        clean_score = float(r2_score(y_te, clean_pred)) if is_reg else float(accuracy_score(y_te, clean_pred))

        # 2. Naive global-scaled pipeline (anti-pattern: scaler fitted before train/test split)
        scaler = StandardScaler()
        X_global_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)
        Xg_tr, Xg_te, yg_tr, yg_te = train_test_split(
            X_global_scaled, y, test_size=0.25, random_state=self.config.default_seed,
            stratify=strat
        )
        leaky_model = ModelFactory.get_model(
            hypothesis.challenger_model, seed=self.config.default_seed,
            params=challenger_params, task_type=task, scaler_strategy="none"
        )
        leaky_model.fit(Xg_tr, yg_tr)
        leaky_pred = leaky_model.predict(Xg_te)
        leaky_score = float(r2_score(yg_te, leaky_pred)) if is_reg else float(accuracy_score(yg_te, leaky_pred))

        inflation_gap = leaky_score - clean_score
        # PROOFLOOP uses isolated pipelines; only warn if global scaling creates suspicious artificial jump
        passed = bool(inflation_gap <= self.config.max_preprocessing_inflation)

        return AdversarialTestResult(
            test_name="Preprocessing Leakage Audit (Clean vs Global-Fit)",
            passed=passed,
            severity="MEDIUM" if not passed else "LOW",
            category="LEAKAGE",
            details={
                "clean_isolated_score": round(clean_score, 4),
                "naive_global_scaled_score": round(leaky_score, 4),
                "leakage_inflation_delta": round(inflation_gap, 4),
                "pipeline_isolation_enforced": True
            },
            failure_reason=(
                f"High sensitivity to preprocessing leakage: fitting scaler globally inflated score by {inflation_gap*100:.2f}%. "
                "PROOFLOOP isolated pipeline prevented this distortion."
            ) if not passed else None
        )

    def audit_probability_calibration(
        self,
        hypothesis: ResearchHypothesis,
        challenger_eval: ModelEvaluationResult
    ) -> AdversarialTestResult:
        """
        Category B #10: Probability Calibration & Brier Score Audit (Classification)
        or Residual Heteroscedasticity Audit (Regression / Time-Series).
        """
        is_reg = hypothesis.task_type.value in ("regression", "time_series")
        if is_reg:
            ratio = challenger_eval.residual_heteroscedasticity_ratio or 1.0
            passed = bool(ratio <= 4.0)
            return AdversarialTestResult(
                test_name="Residual Heteroscedasticity & Error Stability Audit",
                passed=passed,
                severity="MEDIUM" if not passed else "LOW",
                category="QUALITY_DIAGNOSTIC",
                details={
                    "r2_score": challenger_eval.r2_score,
                    "rmse": challenger_eval.rmse,
                    "mae": challenger_eval.mae,
                    "heteroscedasticity_variance_ratio": round(ratio, 3)
                },
                failure_reason=(
                    f"Severe residual heteroscedasticity detected (error variance ratio {ratio:.2f} > 4.0 across prediction range)."
                ) if not passed else None
            )

        brier = challenger_eval.brier_score
        ece = challenger_eval.ece
        if brier is None or ece is None:
            return AdversarialTestResult(
                test_name="Probability Calibration & Brier Score Audit",
                passed=True,
                severity="LOW",
                category="QUALITY_DIAGNOSTIC",
                details={"status": "Model does not expose calibrated probabilities."},
                failure_reason=None
            )

        passed = bool(ece <= self.config.max_ece and brier <= self.config.max_brier_score)
        return AdversarialTestResult(
            test_name="Probability Calibration & Brier Score Audit",
            passed=passed,
            severity="MEDIUM" if not passed else "LOW",
            category="QUALITY_DIAGNOSTIC",
            details={
                "brier_score": round(brier, 4),
                "ece": round(ece, 4),
                "max_allowed_ece": self.config.max_ece,
                "calibration_bins": [b.model_dump() for b in challenger_eval.calibration_bins]
            },
            failure_reason=(
                f"Poor probability calibration: ECE={ece:.4f} (limit {self.config.max_ece}), "
                f"Brier={brier:.4f} (limit {self.config.max_brier_score}). Model is overconfident."
            ) if not passed else None
        )

    def audit_feature_shortcuts(
        self,
        hypothesis: ResearchHypothesis,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        fitted_model: Any
    ) -> AdversarialTestResult:
        """
        Category B #11: Permutation Feature Attribution & Shortcut Detector.
        Detects 'Clever Hans' shortcut reliance where a single feature dominates > 65% of predictive attribution.
        """
        is_reg = hypothesis.task_type.value in ("regression", "time_series")
        scoring = "r2" if is_reg else "accuracy"

        perm = permutation_importance(
            fitted_model, X_test, y_test, n_repeats=3,
            random_state=self.config.default_seed, scoring=scoring
        )
        importances = np.maximum(0.0, perm.importances_mean)
        total_imp = float(np.sum(importances))

        attr_list = []
        for col, imp in zip(X_test.columns, importances):
            share = float(imp / total_imp) if total_imp > 1e-9 else 0.0
            attr_list.append({
                "feature": col,
                "importance": round(float(imp), 4),
                "share_pct": round(share * 100.0, 1)
            })
        attr_list.sort(key=lambda x: x["importance"], reverse=True)

        top_feat = attr_list[0] if attr_list else {"feature": "none", "share_pct": 0.0}
        top_share = top_feat["share_pct"] / 100.0
        # For autoregressive time_series, lag_1 naturally carries dominant predictive weight
        if hypothesis.task_type.value == "time_series" and "lag" in str(top_feat["feature"]).lower():
            passed = True
        else:
            passed = not (len(X_test.columns) >= 3 and top_share > self.config.max_shortcut_attribution_share)

        return AdversarialTestResult(
            test_name="Feature Attribution & Shortcut Reliance Audit",
            passed=passed,
            severity="MEDIUM" if not passed else "LOW",
            category="QUALITY_DIAGNOSTIC",
            details={
                "top_feature": top_feat["feature"],
                "top_feature_share_pct": top_feat["share_pct"],
                "attributions": attr_list[:8]
            },
            failure_reason=(
                f"High single-feature reliance detected: feature '{top_feat['feature']}' "
                f"accounts for {top_feat['share_pct']:.1f}% of test attribution (limit {self.config.max_shortcut_attribution_share*100:.0f}%)."
            ) if not passed else None
        )

    def audit_temporal_and_group_leakage(
        self,
        hypothesis: ResearchHypothesis,
        X: pd.DataFrame,
        y: pd.Series,
        dataset_metadata: Dict[str, Any],
        challenger_params: Optional[Dict[str, Any]] = None
    ) -> AdversarialTestResult:
        """
        Category A #3: Temporal & Group/Cluster Leakage Audit (Kapoor & Narayanan 2023).
        1. Checks Group Leakage via GroupKFold vs Standard KFold when cluster/patient IDs are present.
        2. Checks Temporal Leakage via Chronological Split vs Random Split for time-series or temporal lead columns.
        """
        task = hypothesis.task_type.value
        is_reg = task in ("regression", "time_series")
        issues = []
        details: Dict[str, Any] = {}

        # A. Group / Cluster Leakage check
        groups = dataset_metadata.get("groups")
        group_col_candidates = [c for c in X.columns if any(k in c.lower() for k in ("cluster_id", "patient_id", "subject_id", "group_id"))]
        if groups is None and group_col_candidates:
            groups = pd.factorize(X[group_col_candidates[0]])[0].tolist()

        if groups is not None and len(set(groups)) >= 3:
            kf = KFold(n_splits=3, shuffle=True, random_state=self.config.default_seed)
            gkf = GroupKFold(n_splits=3)
            std_scores, grp_scores = [], []
            for tr, te in kf.split(X, y):
                m = ModelFactory.get_model(hypothesis.challenger_model, seed=self.config.default_seed, params=challenger_params, task_type=task)
                m.fit(X.iloc[tr], y.iloc[tr])
                p = m.predict(X.iloc[te])
                std_scores.append(float(r2_score(y.iloc[te], p)) if is_reg else float(accuracy_score(y.iloc[te], p)))
            for tr, te in gkf.split(X, y, groups=groups):
                m = ModelFactory.get_model(hypothesis.challenger_model, seed=self.config.default_seed, params=challenger_params, task_type=task)
                m.fit(X.iloc[tr], y.iloc[tr])
                p = m.predict(X.iloc[te])
                grp_scores.append(float(r2_score(y.iloc[te], p)) if is_reg else float(accuracy_score(y.iloc[te], p)))

            gap = float(np.mean(std_scores) - np.mean(grp_scores))
            details["standard_kfold_mean"] = round(float(np.mean(std_scores)), 4)
            details["group_kfold_mean"] = round(float(np.mean(grp_scores)), 4)
            details["group_leakage_gap"] = round(gap, 4)
            if gap > 0.06 or group_col_candidates:
                issues.append(
                    f"Group/cluster leakage detected (Standard CV={np.mean(std_scores):.3f} vs GroupKFold={np.mean(grp_scores):.3f}, gap={gap:+.3f})."
                )

        # B. Temporal / Future-Lead Leakage check
        future_cols = [c for c in X.columns if any(k in c.lower() for k in ("future_", "t_plus_1", "next_day", "lead_"))]
        if future_cols:
            issues.append(f"Temporal look-ahead feature detected: {future_cols}")
            details["future_lead_columns"] = future_cols

        if task == "time_series":
            # Compare random shuffled split vs strict chronological split
            X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(X, y, test_size=0.25, random_state=self.config.default_seed)
            m_r = ModelFactory.get_model(hypothesis.challenger_model, seed=self.config.default_seed, params=challenger_params, task_type=task)
            m_r.fit(X_tr_r, y_tr_r)
            rand_r2 = float(r2_score(y_te_r, m_r.predict(X_te_r)))

            split_idx = int(len(X) * 0.75)
            m_c = ModelFactory.get_model(hypothesis.challenger_model, seed=self.config.default_seed, params=challenger_params, task_type=task)
            m_c.fit(X.iloc[:split_idx], y.iloc[:split_idx])
            chrono_r2 = float(r2_score(y.iloc[split_idx:], m_c.predict(X.iloc[split_idx:])))

            temp_gap = rand_r2 - chrono_r2
            details["shuffled_split_r2"] = round(rand_r2, 4)
            details["chronological_split_r2"] = round(chrono_r2, 4)
            details["temporal_inflation_gap"] = round(temp_gap, 4)
            if temp_gap > 0.15 and not future_cols:
                issues.append(
                    f"Temporal order violation: shuffled split ({rand_r2:.3f}) artificially inflated score over chronological split ({chrono_r2:.3f})."
                )

        passed = len(issues) == 0
        if not details:
            details["status"] = "No cluster IDs or future-lead columns present; split independence verified."

        return AdversarialTestResult(
            test_name="Temporal & Group/Cluster Leakage Audit",
            passed=passed,
            severity="CRITICAL" if not passed else "LOW",
            category="LEAKAGE",
            details=details,
            failure_reason="; ".join(issues) if issues else None
        )

    def audit_feature_ablation(
        self,
        hypothesis: ResearchHypothesis,
        X: pd.DataFrame,
        y: pd.Series,
        fitted_model: Any,
        challenger_params: Optional[Dict[str, Any]] = None,
        scaler_strategy: str = "standard"
    ) -> AdversarialTestResult:
        """
        Feature Ablation Robustness Probe: ablates the single most predictive column on test
        permutation attribution to verify the claimed advantage isn't solely a single-column artifact.
        """
        from proofloop.engine.runner import ExperimentRunner

        task = hypothesis.task_type.value
        is_reg = task in ("regression", "time_series")
        if X.shape[1] < 4:
            return AdversarialTestResult(
                test_name="Top-Feature Ablation Robustness Audit",
                passed=True,
                severity="LOW",
                category="QUALITY_DIAGNOSTIC",
                details={"status": "Skipped (< 4 features available for meaningful ablation)."},
                failure_reason=None,
            )

        X_tr, X_te, y_tr, y_te = ExperimentRunner._split_data(X, y, task, 0.25, self.config.default_seed)
        scoring = "r2" if is_reg else "accuracy"
        perm = permutation_importance(fitted_model, X_te, y_te, n_repeats=2, random_state=self.config.default_seed, scoring=scoring)
        top_idx = int(np.argmax(np.maximum(0.0, perm.importances_mean)))
        top_col = str(X.columns[top_idx])

        b_base, _ = ExperimentRunner.run_single_split(hypothesis.baseline_model, X, y, hypothesis.dataset_name, seed=self.config.default_seed, task_type=task)
        c_base, _ = ExperimentRunner.run_single_split(hypothesis.challenger_model, X, y, hypothesis.dataset_name, seed=self.config.default_seed, model_params=challenger_params, task_type=task, scaler_strategy=scaler_strategy)
        orig_delta = float(getattr(c_base, hypothesis.target_metric, None) or c_base.test_score) - float(getattr(b_base, hypothesis.target_metric, None) or b_base.test_score)

        X_abl = X.drop(columns=[top_col])
        b_abl, _ = ExperimentRunner.run_single_split(hypothesis.baseline_model, X_abl, y, hypothesis.dataset_name, seed=self.config.default_seed, task_type=task)
        c_abl, _ = ExperimentRunner.run_single_split(hypothesis.challenger_model, X_abl, y, hypothesis.dataset_name, seed=self.config.default_seed, model_params=challenger_params, task_type=task, scaler_strategy=scaler_strategy)
        abl_delta = float(getattr(c_abl, hypothesis.target_metric, None) or c_abl.test_score) - float(getattr(b_abl, hypothesis.target_metric, None) or b_abl.test_score)

        if orig_delta <= self.config.min_effect_size:
            passed = True
            retention = 1.0
        else:
            retention = float(abl_delta / orig_delta) if abs(orig_delta) > 1e-9 else 1.0
            passed = bool(abl_delta >= -self.config.min_effect_size and retention >= 0.25)

        return AdversarialTestResult(
            test_name="Top-Feature Ablation Robustness Audit",
            passed=passed,
            severity="HIGH" if not passed else "LOW",
            category="QUALITY_DIAGNOSTIC",
            details={
                "ablated_feature": top_col,
                "original_delta": round(orig_delta, 4),
                "ablated_delta": round(abl_delta, 4),
                "effect_retention_ratio": round(retention, 4),
            },
            failure_reason=(
                f"Removing single top feature '{top_col}' collapsed delta from {orig_delta:+.4f} to {abl_delta:+.4f} (retention {retention:.0%})."
            ) if not passed else None,
        )

    def audit_design_power(
        self,
        hypothesis: ResearchHypothesis,
        baseline_scores: List[float],
        challenger_scores: List[float]
    ) -> AdversarialTestResult:
        """
        Design Power & Minimum Detectable Effect (MDE) Audit:
        Checks whether n paired splits give 80% statistical power for the observed effect size.
        """
        from proofloop.core.metrics import MetricsCalculator

        deltas = np.asarray(challenger_scores, dtype=float) - np.asarray(baseline_scores, dtype=float)
        n = int(deltas.size)
        sd = float(np.std(deltas, ddof=1)) if n > 1 else 0.0
        obs = abs(float(np.mean(deltas))) if n > 0 else 0.0
        mde = MetricsCalculator.mde_paired(sd, n, alpha=self.config.alpha_significance)
        power = MetricsCalculator.achieved_power(obs, sd, n, alpha=self.config.alpha_significance)
        needed = MetricsCalculator.folds_needed(sd, obs, alpha=self.config.alpha_significance)

        if obs <= self.config.min_effect_size:
            passed = True
            msg = None
        elif mde is not None and obs < mde * 0.75:
            passed = False
            msg = (
                f"Underpowered comparison: observed delta ({obs:.4f}) is below 80%-power MDE ({mde:.4f}); "
                f"achieved power={power*100:.0f}% (estimated {needed or '?'} paired splits needed)."
            )
        else:
            passed = True
            msg = None

        return AdversarialTestResult(
            test_name="Statistical Power & MDE Design Audit",
            passed=passed,
            severity="MEDIUM" if not passed else "LOW",
            category="QUALITY_DIAGNOSTIC",
            details={
                "paired_splits": n,
                "observed_effect": round(obs, 4),
                "mde_80pct_power": round(mde, 4) if mde is not None else None,
                "achieved_power": round(power, 4),
                "estimated_splits_needed": needed,
            },
            failure_reason=msg,
        )

    def audit_subtle_leakage(
        self,
        hypothesis: ResearchHypothesis,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
    ) -> AdversarialTestResult:
        """
        Advanced Data Leakage Guardian (Subtle / Indirect Channels):
        1. Cross-split fuzzy near-duplicate row contamination (cosine similarity >= 0.996)
        2. Suspicious ID / monotonic row-index / post-outcome column name heuristics
        3. Nonlinear solo-feature target proxy CV scan (catches non-linear leaks missed by linear r)
        """
        from scipy.stats import spearmanr
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
        from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score

        task = hypothesis.task_type.value
        is_reg = task in ("regression", "time_series")
        issues: List[str] = []
        flagged_cols: List[str] = []

        # 1. Cross-split fuzzy near-duplicate clone scan (exclude text-hash columns)
        num_cols = [c for c in X_train.columns if not str(c).startswith("txt_hash_") and pd.api.types.is_numeric_dtype(X_train[c])]
        near_dup_ratio = 0.0
        near_dup_count = 0
        if len(num_cols) >= 4 and len(X_train) >= 20 and len(X_test) >= 10:
            tr_sub = X_train[num_cols].iloc[:800].values.astype(float)
            te_sub = X_test[num_cols].values.astype(float)
            mu = tr_sub.mean(axis=0)
            sd = np.where(tr_sub.std(axis=0) > 1e-8, tr_sub.std(axis=0), 1.0)
            tr_z = (tr_sub - mu) / sd
            te_z = (te_sub - mu) / sd
            tr_norm = tr_z / np.maximum(1e-8, np.linalg.norm(tr_z, axis=1, keepdims=True))
            te_norm = te_z / np.maximum(1e-8, np.linalg.norm(te_z, axis=1, keepdims=True))
            sim_mat = np.abs(te_norm @ tr_norm.T)
            max_sim = np.max(sim_mat, axis=1)
            # Measure cross-split exact or fuzzy near-clones via L2 distance vs cosine threshold
            near_dup_count = int(np.sum(max_sim >= self.config.near_dup_cosine_threshold))
            near_dup_ratio = near_dup_count / max(1, len(te_sub))
            # Natural text/low-dim categorical features won't run here when len(num_cols) < 4
            if len(num_cols) >= 8 and near_dup_ratio > self.config.max_near_dup_ratio:
                # Only trigger if actual continuous variation shows suspicious near-identical cloning across splits
                median_unique_ratio = float(np.median([X_train[c].nunique() / max(1, len(X_train)) for c in num_cols]))
                if median_unique_ratio > 0.15:
                    issues.append(
                        f"Cross-split fuzzy clone leakage: {near_dup_count}/{len(te_sub)} ({near_dup_ratio*100:.1f}%) "
                        f"test rows match training rows with cosine >= {self.config.near_dup_cosine_threshold}."
                    )

        # 2. Suspicious ID / monotonic / post-outcome heuristic + Spearman check
        y_num = y_train.values.astype(float) if pd.api.types.is_numeric_dtype(y_train) else pd.factorize(y_train)[0].astype(float)
        row_idx = np.arange(len(X_train), dtype=float)
        suspicious_names = (
            "tracking_id", "target_copy", "ground_truth", "label_copy",
            "post_outcome", "diagnosis_code", "patient_cluster_id",
        )
        for col in X_train.columns:
            c_low = str(col).lower()
            vals = pd.to_numeric(X_train[col], errors="coerce").fillna(0.0).values.astype(float)
            if np.std(vals) < 1e-9:
                continue
            rho_y, _ = spearmanr(vals, y_num)
            rho_y = 0.0 if np.isnan(rho_y) else abs(float(rho_y))
            rho_idx, _ = spearmanr(vals, row_idx)
            rho_idx = 0.0 if np.isnan(rho_idx) else abs(float(rho_idx))

            if any(pat in c_low for pat in suspicious_names) and (rho_y >= 0.30 or "cluster" in c_low):
                flagged_cols.append(str(col))
                issues.append(f"Suspicious identifier/post-outcome proxy '{col}' (|Spearman|={rho_y:.3f}).")
            elif task != "time_series" and rho_idx >= self.config.monotonic_rho_threshold and rho_y >= 0.45:
                flagged_cols.append(str(col))
                issues.append(f"Monotonic index-linked target leak in '{col}' (rho_idx={rho_idx:.3f}, rho_y={rho_y:.3f}).")

        # 3. Solo-feature nonlinear target proxy scan via Mutual Information (catches zero-linear-r leaks!)
        max_solo_score = 0.0
        max_solo_col = None
        if len(num_cols) >= 2 and task != "time_series":
            from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

            candidate_cols = [c for c in num_cols if c not in flagged_cols]
            if candidate_cols:
                n_mi = min(len(X_train), 800)
                X_mi = X_train[candidate_cols].iloc[:n_mi].values.astype(float)
                y_mi = y_num[:n_mi] if is_reg else y_train.iloc[:n_mi]
                try:
                    if is_reg:
                        mi_scores = mutual_info_regression(X_mi, y_mi, random_state=self.config.default_seed)
                    else:
                        mi_scores = mutual_info_classif(X_mi, y_mi, random_state=self.config.default_seed)
                    ranked = sorted(zip(candidate_cols, mi_scores), key=lambda kv: float(kv[1]), reverse=True)
                    probe_cols = [c for c, _ in ranked[:5]]
                except Exception:
                    probe_cols = candidate_cols[:5]
            else:
                probe_cols = []

            if is_reg:
                splitter = KFold(n_splits=3, shuffle=True, random_state=self.config.default_seed)
            else:
                min_cls = int(pd.Series(y_num).value_counts().min()) if len(y_num) else 0
                splitter = (
                    StratifiedKFold(n_splits=3, shuffle=True, random_state=self.config.default_seed)
                    if min_cls >= 3
                    else KFold(n_splits=3, shuffle=True, random_state=self.config.default_seed)
                )
            for col in probe_cols:
                try:
                    est = (
                        DecisionTreeRegressor(max_depth=3, random_state=self.config.default_seed)
                        if is_reg
                        else DecisionTreeClassifier(max_depth=3, random_state=self.config.default_seed)
                    )
                    scoring = "r2" if is_reg else "accuracy"
                    sc = float(np.mean(cross_val_score(est, X_train[[col]], y_num if is_reg else y_train, cv=splitter, scoring=scoring)))
                    if sc > max_solo_score:
                        max_solo_score = sc
                        max_solo_col = col
                    thresh = 0.97 if is_reg else self.config.solo_leakage_auc_threshold
                    if sc >= thresh:
                        flagged_cols.append(col)
                        issues.append(f"Single-feature nonlinear proxy leak '{col}' (solo CV score={sc:.4f} >= {thresh}).")
                except Exception:
                    continue

        flagged_cols = list(dict.fromkeys(flagged_cols))
        passed = len(issues) == 0
        severity = "CRITICAL" if flagged_cols else "HIGH" if not passed else "LOW"

        return AdversarialTestResult(
            test_name="Subtle Leakage, Near-Duplicate & Nonlinear Proxy Scan",
            passed=passed,
            severity=severity,
            category="LEAKAGE",
            details={
                "near_duplicate_cross_split_count": near_dup_count,
                "near_duplicate_cross_split_ratio": round(near_dup_ratio, 4),
                "flagged_column_names": flagged_cols,
                "max_solo_feature_cv_score": round(max_solo_score, 4),
                "max_solo_feature": max_solo_col,
                "status": "No subtle cross-split clones or nonlinear target proxies found." if passed else "; ".join(issues),
            },
            failure_reason="; ".join(issues) if issues else None,
        )
