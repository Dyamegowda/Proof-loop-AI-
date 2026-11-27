"""
Agent 1: Hypothesis Agent.
Formalizes plain-language research ideas into structured, falsifiable scientific hypotheses
across Classification, Regression, and Time-Series tasks.
"""

import re
import uuid
from typing import Optional
from proofloop.schemas import ResearchHypothesis, HypothesisType, TaskType


class HypothesisAgent:
    """Creates structured, testable hypotheses with explicit task types, target metrics, and margins."""

    MODEL_ALIASES = {
        "random forest": "random_forest",
        "rf": "random_forest",
        "logistic regression": "logistic_regression",
        "ridge": "ridge",
        "linear regression": "linear_regression",
        "logreg": "logistic_regression",
        "lr": "logistic_regression",
        "gradient boosting": "gradient_boosting",
        "gbm": "gradient_boosting",
        "gb": "gradient_boosting",
        "svm": "svm",
        "svr": "svm",
        "support vector": "svm",
        "svc": "svm",
        "decision tree": "decision_tree",
        "dt": "decision_tree",
        "extra trees": "extra_trees",
        "et": "extra_trees",
        "hist gradient boosting": "hist_gradient_boosting",
        "histgbm": "hist_gradient_boosting",
        "knn": "knn",
        "k-nearest": "knn",
        "naive bayes": "naive_bayes",
        "mlp": "mlp",
        "neural network": "mlp",
    }

    DATASET_ALIASES = {
        "diabetes progression": ("diabetes_progression", TaskType.REGRESSION),
        "disease progression": ("diabetes_progression", TaskType.REGRESSION),
        "progression": ("diabetes_progression", TaskType.REGRESSION),
        "housing": ("diabetes_progression", TaskType.REGRESSION),
        "time series": ("clinical_timeseries", TaskType.TIME_SERIES),
        "timeseries": ("clinical_timeseries", TaskType.TIME_SERIES),
        "forecast": ("clinical_timeseries", TaskType.TIME_SERIES),
        "icu": ("clinical_timeseries", TaskType.TIME_SERIES),
        "breast cancer": ("breast_cancer", TaskType.CLASSIFICATION),
        "cancer": ("breast_cancer", TaskType.CLASSIFICATION),
        "diabetes": ("diabetes_clinical", TaskType.CLASSIFICATION),
        "wine": ("wine", TaskType.CLASSIFICATION),
        "synthetic": ("synthetic", TaskType.CLASSIFICATION),
        "clinical": ("diabetes_clinical", TaskType.CLASSIFICATION),
    }

    METRIC_ALIASES = {
        "r2": "r2_score",
        "r-squared": "r2_score",
        "rmse": "neg_rmse",
        "mae": "neg_mae",
        "f1": "f1_score",
        "f1-score": "f1_score",
        "f1_score": "f1_score",
        "roc": "roc_auc",
        "auc": "roc_auc",
        "roc_auc": "roc_auc",
        "balanced accuracy": "balanced_accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "accuracy": "accuracy",
    }

    @staticmethod
    def formulate_hypothesis(
        statement: str,
        baseline_model: str,
        challenger_model: str,
        dataset_name: str,
        target_metric: str = "accuracy",
        expected_margin: float = 0.015,
        task_type: TaskType = TaskType.CLASSIFICATION,
        hypothesis_id: Optional[str] = None
    ) -> ResearchHypothesis:
        """Constructs a validated ResearchHypothesis object."""
        h_id = hypothesis_id or f"HYP-{uuid.uuid4().hex[:8].upper()}"

        return ResearchHypothesis(
            id=h_id,
            statement=statement,
            hypothesis_type=HypothesisType.MODEL_COMPARISON,
            task_type=task_type,
            baseline_model=baseline_model,
            challenger_model=challenger_model,
            target_metric=target_metric,
            dataset_name=dataset_name,
            expected_margin=expected_margin
        )

    @classmethod
    def parse_natural_language(cls, query: str) -> ResearchHypothesis:
        """Parses a plain-English research claim across classification, regression, or time-series."""
        text = query.lower()

        found_models = []
        for phrase, canonical in sorted(cls.MODEL_ALIASES.items(), key=lambda x: len(x[0]), reverse=True):
            for match in re.finditer(r"\b" + re.escape(phrase) + r"\b", text):
                found_models.append((match.start(), canonical))

        found_models.sort(key=lambda x: x[0])
        ordered_unique = []
        for _, m in found_models:
            if m not in ordered_unique:
                ordered_unique.append(m)

        dataset, task = "breast_cancer", TaskType.CLASSIFICATION
        for kw, (ds, tk) in cls.DATASET_ALIASES.items():
            if kw in text:
                dataset, task = ds, tk
                break

        default_base = "ridge" if task in (TaskType.REGRESSION, TaskType.TIME_SERIES) else "logistic_regression"
        challenger = ordered_unique[0] if len(ordered_unique) >= 1 else "random_forest"
        baseline = ordered_unique[1] if len(ordered_unique) >= 2 else (
            default_base if challenger != default_base else "decision_tree"
        )

        metric = "r2_score" if task in (TaskType.REGRESSION, TaskType.TIME_SERIES) else "accuracy"
        for kw, met in cls.METRIC_ALIASES.items():
            if kw in text:
                metric = met
                break

        return cls.formulate_hypothesis(
            statement=query.strip(),
            baseline_model=baseline,
            challenger_model=challenger,
            dataset_name=dataset,
            target_metric=metric,
            task_type=task,
            expected_margin=0.015
        )
