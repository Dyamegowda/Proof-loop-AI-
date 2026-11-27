"""
Agent 3: Execution Agent.
Runs ML model training and evaluation in strict isolation across Classification, Regression, and Time-Series.
"""

from typing import Tuple, Dict, Any, Optional
import pandas as pd
from proofloop.schemas import ResearchHypothesis, ModelEvaluationResult
from proofloop.engine.runner import ExperimentRunner


class ExecutionAgent:
    """Executes standard baseline and challenger experiments."""

    @staticmethod
    def execute_standard_comparison(
        hypothesis: ResearchHypothesis,
        X: pd.DataFrame,
        y: pd.Series,
        seed: int = 42,
        challenger_params: Optional[Dict[str, Any]] = None,
        scaler_strategy: str = "standard"
    ) -> Tuple[ModelEvaluationResult, ModelEvaluationResult]:
        """Trains both models on an identical split and collects evaluation metrics."""
        b_res, c_res, _ = ExecutionAgent.execute_with_model(
            hypothesis, X, y, seed=seed, challenger_params=challenger_params, scaler_strategy=scaler_strategy
        )
        return b_res, c_res

    @staticmethod
    def execute_with_model(
        hypothesis: ResearchHypothesis,
        X: pd.DataFrame,
        y: pd.Series,
        seed: int = 42,
        challenger_params: Optional[Dict[str, Any]] = None,
        scaler_strategy: str = "standard"
    ) -> Tuple[ModelEvaluationResult, ModelEvaluationResult, Any]:
        """Trains both models and returns the fitted challenger estimator for ASVL reuse."""
        b_res, c_res, _, c_model = ExecutionAgent.execute_with_models(
            hypothesis, X, y, seed=seed, challenger_params=challenger_params, scaler_strategy=scaler_strategy
        )
        return b_res, c_res, c_model

    @staticmethod
    def execute_with_models(
        hypothesis: ResearchHypothesis,
        X: pd.DataFrame,
        y: pd.Series,
        seed: int = 42,
        challenger_params: Optional[Dict[str, Any]] = None,
        scaler_strategy: str = "standard"
    ) -> Tuple[ModelEvaluationResult, ModelEvaluationResult, Any, Any]:
        """Trains both models and returns fitted baseline and challenger estimators."""
        task = hypothesis.task_type.value
        b_res, b_model = ExperimentRunner.run_single_split(
            hypothesis.baseline_model, X, y, hypothesis.dataset_name, seed=seed, task_type=task
        )
        c_res, c_model = ExperimentRunner.run_single_split(
            hypothesis.challenger_model,
            X,
            y,
            hypothesis.dataset_name,
            seed=seed,
            model_params=challenger_params,
            task_type=task,
            scaler_strategy=scaler_strategy
        )
        return b_res, c_res, b_model, c_model
