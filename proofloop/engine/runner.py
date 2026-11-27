"""
Execution Engine for PROOFLOOP AI.
Runs controlled, reproducible ML experiments across Classification, Regression,
and Time-Series Forecasting with strict split & pipeline isolation.
"""

import time
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional
from sklearn.model_selection import StratifiedKFold, KFold, TimeSeriesSplit, train_test_split
from sklearn.metrics import r2_score

from proofloop.schemas import ModelEvaluationResult, CalibrationBin
from proofloop.core.models import ModelFactory
from proofloop.core.metrics import MetricsCalculator


class ExperimentRunner:
    """Executes controlled ML experiments with strict reproducibility and isolation."""

    @staticmethod
    def _split_data(
        X: pd.DataFrame,
        y: pd.Series,
        task_type: str,
        test_size: float,
        seed: int
    ):
        if task_type == "time_series":
            # Chronological split (never shuffle future into past); vary split ratio slightly by seed for multi-horizon audit
            offset = ((seed % 7) - 3) * 0.02
            ratio = min(0.35, max(0.15, test_size + offset))
            split_idx = max(20, int(len(X) * (1.0 - ratio)))
            return X.iloc[:split_idx], X.iloc[split_idx:], y.iloc[:split_idx], y.iloc[split_idx:]
        elif task_type == "regression":
            return train_test_split(X, y, test_size=test_size, random_state=seed)
        else:
            # Stratify safely only when every class has at least 2 members
            counts = y.value_counts()
            strat = y if (not counts.empty and int(counts.min()) >= 2) else None
            return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=strat)

    @staticmethod
    def run_single_split(
        model_name: str,
        X: pd.DataFrame,
        y: pd.Series,
        dataset_name: str,
        test_size: float = 0.25,
        seed: int = 42,
        model_params: Optional[Dict[str, Any]] = None,
        task_type: str = "classification",
        scaler_strategy: str = "standard"
    ) -> Tuple[ModelEvaluationResult, Any]:
        """Runs a single train/test evaluation across Classification, Regression, or Time-Series."""
        X_train, X_test, y_train, y_test = ExperimentRunner._split_data(X, y, task_type, test_size, seed)

        model = ModelFactory.get_model(
            model_name, seed=seed, params=model_params, task_type=task_type, scaler_strategy=scaler_strategy
        )
        start_time = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = time.perf_counter() - start_time

        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)

        if task_type in ("regression", "time_series"):
            train_r2 = float(r2_score(y_train.values, train_pred))
            rm = MetricsCalculator.compute_regression_metrics(y_test.values, test_pred)
            result = ModelEvaluationResult(
                model_name=model_name,
                dataset_name=dataset_name,
                task_type=task_type,
                seed=seed,
                train_score=train_r2,
                test_score=rm["r2_score"],
                r2_score=rm["r2_score"],
                rmse=rm["rmse"],
                mae=rm["mae"],
                neg_rmse=rm["neg_rmse"],
                neg_mae=rm["neg_mae"],
                residual_heteroscedasticity_ratio=rm["residual_heteroscedasticity_ratio"],
                fit_time_seconds=fit_time
            )
            return result, model

        proba = None
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(X_test)
            except Exception:
                proba = None

        metrics = MetricsCalculator.compute_classification_metrics(y_test.values, test_pred, proba)
        train_acc = float(np.mean(train_pred == y_train.values))

        result = ModelEvaluationResult(
            model_name=model_name,
            dataset_name=dataset_name,
            task_type=task_type,
            seed=seed,
            train_score=train_acc,
            test_score=metrics["accuracy"],
            accuracy=metrics["accuracy"],
            balanced_accuracy=metrics["balanced_accuracy"],
            precision=metrics["precision"],
            recall=metrics["recall"],
            f1_score=metrics["f1_score"],
            roc_auc=metrics["roc_auc"],
            brier_score=metrics["brier_score"],
            ece=metrics["ece"],
            calibration_bins=[CalibrationBin(**b) for b in metrics.get("calibration_bins", [])],
            confusion_matrix=metrics["confusion_matrix"],
            fit_time_seconds=fit_time
        )

        return result, model

    @staticmethod
    def run_kfold(
        model_name: str,
        X: pd.DataFrame,
        y: pd.Series,
        n_splits: int = 5,
        seed: int = 42,
        metric: str = "accuracy",
        model_params: Optional[Dict[str, Any]] = None,
        task_type: str = "classification",
        scaler_strategy: str = "standard"
    ) -> Dict[str, Any]:
        """Runs StratifiedKFold (classification), KFold (regression), or TimeSeriesSplit (time-series)."""
        if task_type == "time_series":
            splitter = TimeSeriesSplit(n_splits=n_splits)
        elif task_type == "regression":
            splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        else:
            counts = y.value_counts()
            min_cls = int(counts.min()) if not counts.empty else 0
            if min_cls >= 2:
                splitter = StratifiedKFold(n_splits=min(n_splits, min_cls), shuffle=True, random_state=seed)
            else:
                splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

        fold_scores = []
        models = []

        for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y)):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            model = ModelFactory.get_model(
                model_name, seed=seed + fold, params=model_params, task_type=task_type, scaler_strategy=scaler_strategy
            )
            model.fit(X_train, y_train)
            test_pred = model.predict(X_test)

            if task_type in ("regression", "time_series"):
                rm = MetricsCalculator.compute_regression_metrics(y_test.values, test_pred)
                val = rm.get(metric)
                fold_scores.append(float(val if val is not None else rm["r2_score"]))
            else:
                proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
                m = MetricsCalculator.compute_classification_metrics(y_test.values, test_pred, proba)
                val = m.get(metric)
                fold_scores.append(float(val if val is not None else m["accuracy"]))
            models.append(model)

        return {
            "model_name": model_name,
            "metric": metric,
            "seed": seed,
            "fold_scores": fold_scores,
            "mean": float(np.mean(fold_scores)),
            "std": float(np.std(fold_scores)),
            "min": float(np.min(fold_scores)),
            "max": float(np.max(fold_scores))
        }
