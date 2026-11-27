"""
Agent 2: Experiment Agent.
Selects and prepares datasets, performs controlled hyperparameter search,
and executes Progressive Agentic Experiment Tree-Search (The AI Scientist-v2 style).
"""

from typing import Tuple, Dict, Any, Optional, List
import numpy as np
import pandas as pd
from scipy.stats import norm, qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from proofloop.core.dataset import DatasetManager
from proofloop.core.models import ModelFactory, BAYESIAN_PARAM_SPACES
from proofloop.engine.runner import ExperimentRunner
from proofloop.schemas import ResearchHypothesis, TreeSearchNode


class ExperimentAgent:
    """Prepares and validates the experimental data pipeline and tree-search exploration."""

    @staticmethod
    def prepare_dataset(
        hypothesis: ResearchHypothesis,
        inject_leakage: bool = False,
        noise_level: float = 0.0,
        imbalance_ratio: Optional[float] = None,
        group_leakage: bool = False,
        temporal_leakage: bool = False,
        drop_columns: Optional[List[str]] = None,
        deduplicate: bool = False
    ) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
        """Loads and prepares the dataset requested by the hypothesis."""
        return DatasetManager.load_dataset(
            name=hypothesis.dataset_name,
            leakage=inject_leakage,
            noise_level=noise_level,
            imbalance_ratio=imbalance_ratio,
            group_leakage=group_leakage,
            temporal_leakage=temporal_leakage,
            drop_columns=drop_columns,
            deduplicate=deduplicate
        )

    @staticmethod
    def select_controlled_configuration(
        model_name: str,
        X: pd.DataFrame,
        y: pd.Series,
        metric: str = "accuracy",
        seed: int = 42,
        task_type: str = "classification"
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Controlled Hyperparameter Search using isolated 3-fold CV."""
        candidates = ModelFactory.get_candidate_grid(model_name, task_type=task_type)
        trials = []
        best_params = candidates[0] if candidates else {}
        best_score = -1e9

        for cfg in candidates:
            cv_res = ExperimentRunner.run_kfold(
                model_name=model_name,
                X=X,
                y=y,
                n_splits=3,
                seed=seed,
                metric=metric,
                model_params=cfg,
                task_type=task_type
            )
            mean_val = float(cv_res["mean"])
            trials.append({
                "params": cfg,
                "cv_mean": round(mean_val, 4),
                "cv_std": round(float(cv_res["std"]), 4)
            })
            if mean_val > best_score:
                best_score = mean_val
                best_params = cfg

        return best_params, trials

    @staticmethod
    def _decode_bayesian_vector(vector: np.ndarray, space: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        params: Dict[str, Any] = {}
        for value, (name, spec) in zip(vector, space.items()):
            v = float(np.clip(value, 0.0, 1.0))
            kind = spec["type"]
            if kind == "log":
                lo, hi = np.log(spec["low"]), np.log(spec["high"])
                params[name] = float(round(float(np.exp(lo + v * (hi - lo))), 6))
            elif kind == "int":
                lo, hi = int(spec["low"]), int(spec["high"])
                params[name] = int(round(lo + v * (hi - lo)))
            elif kind == "float":
                params[name] = float(round(spec["low"] + v * (spec["high"] - spec["low"]), 6))
            elif kind == "choice":
                vals = spec["values"]
                params[name] = vals[min(len(vals) - 1, int(v * len(vals)))]
        return params

    @staticmethod
    def run_bayesian_tuning(
        model_name: str,
        X: pd.DataFrame,
        y: pd.Series,
        metric: str = "accuracy",
        seed: int = 42,
        task_type: str = "classification",
        budget: int = 8,
        n_init: int = 4
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Budgeted Bayesian hyperparameter optimization using a Matern-5/2 Gaussian Process
        surrogate + Expected Improvement acquisition over a Latin Hypercube initial design.
        Runs inside isolated training CV folds only.
        """
        canon = ModelFactory.canonical_model_key(model_name)
        space = BAYESIAN_PARAM_SPACES.get(canon, {})
        if not space:
            return ExperimentAgent.select_controlled_configuration(model_name, X, y, metric, seed, task_type)

        rng = np.random.default_rng(seed)
        dim = len(space)
        budget = max(budget, n_init + 1)
        design = qmc.LatinHypercube(d=dim, seed=seed).random(n_init)

        trials: List[Dict[str, Any]] = []
        vectors: List[np.ndarray] = []
        scores: List[float] = []

        def evaluate(cfg: Dict[str, Any]) -> Tuple[float, float]:
            cv = ExperimentRunner.run_kfold(
                model_name=model_name,
                X=X,
                y=y,
                n_splits=3,
                seed=seed,
                metric=metric,
                model_params=cfg,
                task_type=task_type
            )
            return float(cv["mean"]), float(cv["std"])

        for row in design:
            cfg = ExperimentAgent._decode_bayesian_vector(row, space)
            mean_val, std_val = evaluate(cfg)
            trials.append({"phase": "lhs_init", "params": cfg, "cv_mean": round(mean_val, 4), "cv_std": round(std_val, 4)})
            vectors.append(row)
            scores.append(mean_val)

        best_idx = int(np.argmax(scores))
        best_score = scores[best_idx]
        best_params = trials[best_idx]["params"]

        while len(trials) < budget:
            X_obs = np.asarray(vectors, dtype=float)
            y_obs = np.asarray(scores, dtype=float)
            kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
                length_scale=np.ones(dim), length_scale_bounds=(0.05, 50.0), nu=2.5
            ) + WhiteKernel(1e-4, (1e-6, 1e-1))
            surrogate = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=1, random_state=seed)
            try:
                surrogate.fit(X_obs, y_obs)
                candidates = rng.random((1024, dim))
                local = np.clip(vectors[best_idx] + rng.normal(0, 0.08, size=(256, dim)), 0.0, 1.0)
                candidates = np.vstack([candidates, local])
                mu, sigma = surrogate.predict(candidates, return_std=True)
                sigma = np.maximum(sigma, 1e-9)
                imp = mu - best_score - 0.01
                z = imp / sigma
                ei = imp * norm.cdf(z) + sigma * norm.pdf(z)
                next_vec = candidates[int(np.argmax(ei))]
            except Exception:
                next_vec = rng.random(dim)

            cfg = ExperimentAgent._decode_bayesian_vector(next_vec, space)
            mean_val, std_val = evaluate(cfg)
            trials.append({"phase": "gp_ei", "params": cfg, "cv_mean": round(mean_val, 4), "cv_std": round(std_val, 4)})
            vectors.append(next_vec)
            scores.append(mean_val)
            if mean_val > best_score:
                best_score = mean_val
                best_params = cfg
                best_idx = len(trials) - 1

        return best_params, trials

    @staticmethod
    def run_progressive_tree_search(
        hypothesis: ResearchHypothesis,
        X: pd.DataFrame,
        y: pd.Series,
        seed: int = 42
    ) -> Tuple[str, str, Dict[str, Any], List[TreeSearchNode]]:
        """
        Category A #5: Progressive Agentic Experiment Tree-Search (The AI Scientist-v2).
        Depth 1: Screens candidate model families on 3-fold CV and prunes bottom performers.
        Depth 2: Branches surviving top candidates across scaler strategies and hyperparameter configs.
        Returns (best_model, best_scaler, best_params, tree_nodes).
        """
        task = hypothesis.task_type.value
        metric = hypothesis.target_metric
        candidate_models = list(dict.fromkeys([
            hypothesis.challenger_model,
            "random_forest",
            "gradient_boosting",
            "svm"
        ]))

        depth1_nodes: List[TreeSearchNode] = []
        for idx, m_name in enumerate(candidate_models):
            cv_res = ExperimentRunner.run_kfold(
                model_name=m_name, X=X, y=y, n_splits=3, seed=seed, metric=metric, task_type=task
            )
            depth1_nodes.append(TreeSearchNode(
                node_id=f"N1-{idx+1}",
                parent_id="ROOT",
                depth=1,
                model_name=m_name,
                scaler_strategy="standard",
                params={},
                cv_mean=round(float(cv_res["mean"]), 4),
                cv_std=round(float(cv_res["std"]), 4),
                status="SURVIVED"
            ))

        # Keep top 2 families; prune weaker branches
        depth1_nodes.sort(key=lambda n: n.cv_mean, reverse=True)
        for n in depth1_nodes[2:]:
            n.status = "PRUNED"

        survivors = depth1_nodes[:2]
        depth2_nodes: List[TreeSearchNode] = []
        scalers = ["standard", "robust"]

        node_counter = 1
        for parent in survivors:
            grid = ModelFactory.get_candidate_grid(parent.model_name, task_type=task)[:2]
            for sc in scalers:
                for cfg in grid:
                    cv_res = ExperimentRunner.run_kfold(
                        model_name=parent.model_name,
                        X=X,
                        y=y,
                        n_splits=3,
                        seed=seed,
                        metric=metric,
                        model_params=cfg,
                        task_type=task,
                        scaler_strategy=sc
                    )
                    depth2_nodes.append(TreeSearchNode(
                        node_id=f"N2-{node_counter}",
                        parent_id=parent.node_id,
                        depth=2,
                        model_name=parent.model_name,
                        scaler_strategy=sc,
                        params=cfg,
                        cv_mean=round(float(cv_res["mean"]), 4),
                        cv_std=round(float(cv_res["std"]), 4),
                        status="SURVIVED"
                    ))
                    node_counter += 1

        depth2_nodes.sort(key=lambda n: n.cv_mean, reverse=True)
        best_node = depth2_nodes[0]
        best_node.status = "SELECTED"
        for n in depth2_nodes[2:]:
            n.status = "PRUNED"

        all_nodes = depth1_nodes + depth2_nodes
        return best_node.model_name, best_node.scaler_strategy, best_node.params, all_nodes
