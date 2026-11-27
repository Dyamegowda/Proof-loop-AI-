"""
Research Memory & Adaptive Experiment Intelligence Engine for PROOFLOOP AI.
1. Indexes every completed verification into ResearchMemoryRecord with dataset
   meta-features (imbalance ratio, linear separability, flaw signatures).
2. Learns from previous runs and recommends the next highest-value experiment
   (model pair, metric, Bayesian GP-EI, Tree Search, or remediation) via UCB-style scoring.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy.orm import Session

from proofloop.core.dataset import DatasetManager
from proofloop.database.models import ExperimentRecord, HypothesisRecord, ProjectRecord, ResearchMemoryRecord


CLASSIFICATION_CANDIDATES = [
    "random_forest",
    "gradient_boosting",
    "extra_trees",
    "hist_gradient_boosting",
    "svm",
    "mlp",
]

REGRESSION_CANDIDATES = [
    "random_forest",
    "gradient_boosting",
    "extra_trees",
    "hist_gradient_boosting",
    "svm",
]


class ResearchMemoryEngine:
    """Episodic research memory and adaptive next-experiment recommender."""

    @staticmethod
    def compute_dataset_profile(X: pd.DataFrame, y: pd.Series, task_type: str = "classification") -> Dict[str, Any]:
        """Extracts lightweight dataset meta-features (sample/feature shape, imbalance, linear separability)."""
        n_samples, n_features = int(X.shape[0]), int(X.shape[1])
        is_reg = task_type in ("regression", "time_series")

        imb_ratio = 0.5
        if not is_reg:
            counts = y.value_counts(normalize=True)
            imb_ratio = float(counts.min()) if not counts.empty else 0.5

        X_probe = X.iloc[:min(len(X), 900)]
        y_probe = y.iloc[:min(len(y), 900)]
        lin_sep = 0.5
        try:
            est = Pipeline([
                ("scaler", StandardScaler()),
                ("m", Ridge(alpha=1.0) if is_reg else LogisticRegression(max_iter=300, random_state=42)),
            ])
            scoring = "r2" if is_reg else "accuracy"
            sc = cross_val_score(est, X_probe, y_probe, cv=3, scoring=scoring)
            lin_sep = round(float(np.mean(sc)), 4)
        except Exception:
            lin_sep = 0.5

        return {
            "n_samples": n_samples,
            "n_features": n_features,
            "imbalance_ratio": round(imb_ratio, 4),
            "linear_separability": lin_sep,
        }

    @staticmethod
    def record_experiment_memory(
        db: Session,
        exp_rec: ExperimentRecord,
        pipeline_out: Dict[str, Any],
    ) -> ResearchMemoryRecord:
        """Persists or updates an episodic memory entry for an experiment."""
        hyp = pipeline_out["hypothesis"]
        meta = pipeline_out.get("dataset_metadata", {})
        stat_res = pipeline_out["statistical_result"]
        verdict = pipeline_out["verdict"]
        challenges = pipeline_out.get("adversarial_tests", [])

        flaws = [t.test_name for t in challenges if not t.passed]
        remed_cols: List[str] = list(meta.get("dropped_columns") or [])
        manifest = verdict.execution_manifest.model_dump() if verdict.execution_manifest else {}
        best_params = manifest.get("challenger_params") or {}

        profile = meta.get("memory_profile") or {
            "n_samples": int(meta.get("samples", 0)),
            "n_features": int(meta.get("features", 0)),
            "imbalance_ratio": float(meta.get("imbalance_ratio", 0.5)) if meta.get("imbalance_ratio") else 0.5,
            "linear_separability": float(meta.get("linear_separability", 0.5)),
        }

        delta = float(stat_res.mean_difference)
        v_str = verdict.verdict.value
        if v_str == "SUPPORTED":
            insight = (
                f"{hyp.challenger_model} beat {hyp.baseline_model} on {hyp.dataset_name} "
                f"({hyp.target_metric} delta={delta:+.4f}, score={verdict.evidence_reliability_score}/100)."
            )
        elif flaws:
            insight = (
                f"{v_str} on {hyp.dataset_name}: flagged {', '.join(flaws[:3])} "
                f"(delta={delta:+.4f}, score={verdict.evidence_reliability_score}/100)."
            )
        else:
            insight = (
                f"{hyp.challenger_model} vs {hyp.baseline_model} returned {v_str} on {hyp.dataset_name} "
                f"(delta={delta:+.4f}); explore alternative family or Bayesian tuning."
            )

        existing = db.query(ResearchMemoryRecord).filter(ResearchMemoryRecord.experiment_id == exp_rec.id).first()
        if existing:
            existing.challenger_model = hyp.challenger_model
            existing.mean_delta = delta
            existing.verdict = v_str
            existing.reliability_score = float(verdict.evidence_reliability_score)
            existing.flaws_json = flaws
            existing.remediated_columns_json = remed_cols
            existing.best_params_json = best_params
            existing.insight_summary = insight
            db.flush()
            return existing

        rec = ResearchMemoryRecord(
            experiment_id=exp_rec.id,
            dataset_key=hyp.dataset_name,
            task_type=hyp.task_type.value,
            n_samples=int(profile.get("n_samples", 0)),
            n_features=int(profile.get("n_features", 0)),
            imbalance_ratio=float(profile.get("imbalance_ratio", 0.5)),
            linear_separability=float(profile.get("linear_separability", 0.5)),
            baseline_model=hyp.baseline_model,
            challenger_model=hyp.challenger_model,
            target_metric=hyp.target_metric,
            mean_delta=delta,
            verdict=v_str,
            reliability_score=float(verdict.evidence_reliability_score),
            flaws_json=flaws,
            remediated_columns_json=remed_cols,
            best_params_json=best_params,
            insight_summary=insight,
        )
        db.add(rec)
        db.flush()
        return rec

    @staticmethod
    def _ensure_memory_backfill(db: Session, dataset_id: str, project_ids: Optional[List[str]] = None) -> List[ResearchMemoryRecord]:
        base_q = (
            db.query(ResearchMemoryRecord)
            .filter(ResearchMemoryRecord.dataset_key == dataset_id)
        )
        if project_ids:
            user_exp_ids = [
                eid[0] for eid in
                db.query(ExperimentRecord.id)
                .join(HypothesisRecord, ExperimentRecord.hypothesis_id == HypothesisRecord.id)
                .filter(HypothesisRecord.project_id.in_(project_ids))
                .all()
            ]
            if user_exp_ids:
                base_q = base_q.filter(ResearchMemoryRecord.experiment_id.in_(user_exp_ids))
            else:
                return []
        rows = base_q.order_by(ResearchMemoryRecord.created_at.desc()).all()
        if rows:
            return rows

        # Backfill legacy ExperimentRecords for this dataset if ResearchMemoryRecord is empty
        exp_q = db.query(ExperimentRecord)
        if project_ids:
            exp_q = (
                exp_q.join(HypothesisRecord, ExperimentRecord.hypothesis_id == HypothesisRecord.id)
                .filter(HypothesisRecord.project_id.in_(project_ids))
            )
        exps = exp_q.order_by(ExperimentRecord.created_at.desc()).all()
        backfilled: List[ResearchMemoryRecord] = []
        for e in exps:
            if not e.hypothesis or e.hypothesis.dataset_key != dataset_id:
                continue
            flaws = [c.test_name for c in e.challenges if not c.passed]
            delta = float(e.verification.mean_difference) if e.verification else 0.0
            m = ResearchMemoryRecord(
                experiment_id=e.id,
                dataset_key=dataset_id,
                task_type=(e.config_json or {}).get("task_type", "classification"),
                n_samples=int(e.dataset.n_samples) if e.dataset else 0,
                n_features=int(e.dataset.n_features) if e.dataset else 0,
                imbalance_ratio=0.5,
                linear_separability=0.5,
                baseline_model=e.hypothesis.baseline_model,
                challenger_model=e.hypothesis.challenger_model,
                target_metric=e.hypothesis.target_metric,
                mean_delta=delta,
                verdict=e.verdict,
                reliability_score=float(e.reliability_score),
                flaws_json=flaws,
                remediated_columns_json=[],
                best_params_json={},
                insight_summary=(
                    f"{e.hypothesis.challenger_model} vs {e.hypothesis.baseline_model}: "
                    f"{e.verdict} (score={e.reliability_score}/100, delta={delta:+.4f})."
                ),
            )
            db.add(m)
            backfilled.append(m)
        if backfilled:
            db.commit()
        return backfilled

    @staticmethod
    def recommend_next_experiment(
        db: Session,
        dataset_id: str,
        preferred_metric: Optional[str] = None,
        project_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Selects the optimal next experiment configuration from dataset profile + episodic Research Memory."""
        rows = ResearchMemoryEngine._ensure_memory_backfill(db, dataset_id, project_ids=project_ids)

        try:
            X, y, meta = DatasetManager.load_dataset(dataset_id)
            task_raw = meta.get("task", "classification")
            task_type = "regression" if task_raw == "regression" else "time_series" if task_raw == "time_series" else "classification"
            profile = ResearchMemoryEngine.compute_dataset_profile(X, y, task_type=task_type)
        except Exception:
            task_type = rows[0].task_type if rows else "classification"
            profile = {
                "n_samples": rows[0].n_samples if rows else 0,
                "n_features": rows[0].n_features if rows else 0,
                "imbalance_ratio": rows[0].imbalance_ratio if rows else 0.5,
                "linear_separability": rows[0].linear_separability if rows else 0.5,
            }

        is_reg = task_type in ("regression", "time_series")
        default_base = "ridge" if is_reg else "logistic_regression"
        candidates = REGRESSION_CANDIDATES if is_reg else CLASSIFICATION_CANDIDATES

        # Check imbalance / metric alignment
        if preferred_metric:
            rec_metric = preferred_metric
        elif is_reg:
            rec_metric = "r2_score"
        elif profile["imbalance_ratio"] < 0.25:
            rec_metric = "balanced_accuracy"
        else:
            rec_metric = "accuracy"

        tried_counts: Dict[str, int] = {m: 0 for m in candidates}
        model_best_score: Dict[str, float] = {}
        flaw_history: List[str] = []
        for r in rows:
            tried_counts[r.challenger_model] = tried_counts.get(r.challenger_model, 0) + 1
            prev = model_best_score.get(r.challenger_model, -1.0)
            if r.reliability_score > prev:
                model_best_score[r.challenger_model] = r.reliability_score
            flaw_history.extend(r.flaws_json or [])

        # Prior knowledge from similar datasets across entire memory store
        all_rows = db.query(ResearchMemoryRecord).filter(ResearchMemoryRecord.task_type == task_type).all()
        global_wins: Dict[str, int] = {}
        global_runs: Dict[str, int] = {}
        for r in all_rows:
            global_runs[r.challenger_model] = global_runs.get(r.challenger_model, 0) + 1
            if r.verdict == "SUPPORTED":
                global_wins[r.challenger_model] = global_wins.get(r.challenger_model, 0) + 1

        # Case 1: Recent leakage/imbalance flaw without remediation -> advise auto-remediated rerun
        latest = rows[0] if rows else None
        latest_flaws = set(latest.flaws_json or []) if latest else set()
        needs_remediation = any("Leakage" in f or "Imbalance" in f for f in latest_flaws)
        if latest and latest.verdict == "FALSIFIED" and needs_remediation and not (latest.remediated_columns_json):
            return {
                "dataset_id": dataset_id,
                "task_type": task_type,
                "recommended_baseline": latest.baseline_model,
                "recommended_challenger": latest.challenger_model,
                "recommended_metric": rec_metric,
                "bayes_opt": True,
                "tree_search": False,
                "auto_remediate": True,
                "confidence": 0.88,
                "rationale": (
                    f"Latest run on '{dataset_id}' failed due to remediable data flaws ({', '.join(list(latest_flaws)[:2])}). "
                    f"Re-verify '{latest.challenger_model}' with Auto-Remediation + Bayesian GP-EI enabled."
                ),
                "history_count": len(rows),
                "dataset_profile": profile,
                "precedents": [
                    {
                        "experiment_id": r.experiment_id,
                        "pair": f"{r.challenger_model} vs {r.baseline_model}",
                        "verdict": r.verdict,
                        "score": r.reliability_score,
                        "mean_delta": round(r.mean_delta, 4),
                        "insight": r.insight_summary,
                    }
                    for r in rows[:4]
                ],
            }

        # Case 2: UCB1 exploration-exploitation across untried or higher-capacity model families
        total_n = max(1, len(rows))
        best_choice = candidates[0]
        best_ucb = -1e9
        for cand in candidates:
            n_c = tried_counts.get(cand, 0)
            g_win_rate = (global_wins.get(cand, 0) + 0.5) / (global_runs.get(cand, 0) + 1.0)
            prior = 0.72 * g_win_rate + (0.15 if profile["linear_separability"] > 0.85 and cand in ("svm", "hist_gradient_boosting") else 0.08)
            exploit = (model_best_score.get(cand, prior * 100.0) / 100.0)
            explore = math.sqrt(1.4 * math.log(total_n + 1.0) / (n_c + 0.5))
            ucb = exploit + 0.45 * explore
            if ucb > best_ucb:
                best_ucb = ucb
                best_choice = cand

        use_tree = len(rows) >= 2 and latest is not None and latest.verdict == "INCONCLUSIVE"
        use_bayes = (not use_tree) and (tried_counts.get(best_choice, 0) >= 1 or len(rows) >= 1)

        if len(rows) == 0:
            rationale = (
                f"No prior runs on '{dataset_id}' (linear baseline CV={profile['linear_separability']:.2f}, "
                f"minority ratio={profile['imbalance_ratio']:.2f}). Recommending '{best_choice}' vs '{default_base}' "
                f"optimizing '{rec_metric}'."
            )
        else:
            rationale = (
                f"Based on {len(rows)} past run(s) on '{dataset_id}', '{best_choice}' offers the highest UCB information gain "
                f"(untried/global prior={global_wins.get(best_choice, 0)}/{global_runs.get(best_choice, 0)} wins"
                f"{', imbalanced target -> ' + rec_metric if profile['imbalance_ratio'] < 0.25 and not is_reg else ''})."
            )

        return {
            "dataset_id": dataset_id,
            "task_type": task_type,
            "recommended_baseline": default_base,
            "recommended_challenger": best_choice,
            "recommended_metric": rec_metric,
            "bayes_opt": use_bayes,
            "tree_search": use_tree,
            "auto_remediate": True,
            "confidence": round(min(0.95, 0.62 + 0.05 * len(rows)), 2),
            "rationale": rationale,
            "history_count": len(rows),
            "dataset_profile": profile,
            "precedents": [
                {
                    "experiment_id": r.experiment_id,
                    "pair": f"{r.challenger_model} vs {r.baseline_model}",
                    "verdict": r.verdict,
                    "score": r.reliability_score,
                    "mean_delta": round(r.mean_delta, 4),
                    "insight": r.insight_summary,
                }
                for r in rows[:4]
            ],
        }
