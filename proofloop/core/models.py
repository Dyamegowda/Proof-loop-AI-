"""
Model Registry for PROOFLOOP AI.
Supports Classification, Regression, and Time-Series Forecasting estimators wrapped
in strict Scikit-Learn Pipelines to isolate preprocessing transforms to training folds only.
"""

from typing import Dict, Any, Optional, List
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression, Ridge, BayesianRidge
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler


#: Continuous / log / int / choice search spaces for Matern-5/2 GP Bayesian Optimization
BAYESIAN_PARAM_SPACES: Dict[str, Dict[str, Dict[str, Any]]] = {
    "logistic_regression": {"C": {"type": "log", "low": 0.05, "high": 50.0}},
    "ridge": {"alpha": {"type": "log", "low": 0.05, "high": 50.0}},
    "random_forest": {
        "n_estimators": {"type": "int", "low": 60, "high": 220},
        "max_depth": {"type": "int", "low": 3, "high": 16},
        "min_samples_leaf": {"type": "int", "low": 1, "high": 6},
    },
    "extra_trees": {
        "n_estimators": {"type": "int", "low": 60, "high": 220},
        "max_depth": {"type": "int", "low": 3, "high": 16},
        "min_samples_leaf": {"type": "int", "low": 1, "high": 6},
    },
    "gradient_boosting": {
        "n_estimators": {"type": "int", "low": 50, "high": 180},
        "learning_rate": {"type": "log", "low": 0.02, "high": 0.25},
        "max_depth": {"type": "int", "low": 2, "high": 5},
    },
    "hist_gradient_boosting": {
        "learning_rate": {"type": "log", "low": 0.02, "high": 0.25},
        "max_leaf_nodes": {"type": "int", "low": 15, "high": 63},
    },
    "svm": {"C": {"type": "log", "low": 0.2, "high": 25.0}},
    "knn": {"n_neighbors": {"type": "int", "low": 3, "high": 19}},
    "decision_tree": {"max_depth": {"type": "int", "low": 2, "high": 12}},
    "mlp": {"alpha": {"type": "log", "low": 0.0001, "high": 0.05}},
}


class ModelFactory:
    """Provides standardized, reproducible Scikit-Learn models across all task types."""

    @staticmethod
    def _get_scaler(scaler_strategy: str):
        if scaler_strategy == "robust":
            return RobustScaler()
        if scaler_strategy == "none":
            return "passthrough"
        return StandardScaler()

    @staticmethod
    def canonical_model_key(model_name: str) -> str:
        name = model_name.lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "lr": "logistic_regression",
            "logreg": "logistic_regression",
            "linear_regression": "ridge",
            "rf": "random_forest",
            "et": "extra_trees",
            "dt": "decision_tree",
            "svc": "svm",
            "svr": "svm",
            "svm_rbf": "svm",
            "support_vector_machine": "svm",
            "gb": "gradient_boosting",
            "gbm": "gradient_boosting",
            "hgb": "hist_gradient_boosting",
            "histgb": "hist_gradient_boosting",
            "k_nearest_neighbors": "knn",
            "knearest": "knn",
            "gaussian_nb": "naive_bayes",
            "nb": "naive_bayes",
            "neural_network": "mlp",
        }
        return aliases.get(name, name)

    @staticmethod
    def get_candidate_grid(model_name: str, task_type: str = "classification") -> List[Dict[str, Any]]:
        """Returns controlled candidate configurations for ExperimentAgent hyperparameter search."""
        name = ModelFactory.canonical_model_key(model_name)
        if name in ["logistic_regression", "ridge"]:
            return [{"C": 0.25, "alpha": 0.5}, {"C": 1.0, "alpha": 1.0}, {"C": 4.0, "alpha": 5.0}]
        if name in ["random_forest", "extra_trees"]:
            return [
                {"n_estimators": 80, "max_depth": 6},
                {"n_estimators": 100, "max_depth": None},
                {"n_estimators": 140, "max_depth": 10},
            ]
        if name == "decision_tree":
            return [{"max_depth": 3}, {"max_depth": 5}, {"max_depth": 8}]
        if name == "svm":
            return [{"C": 0.5}, {"C": 1.0}, {"C": 2.5}]
        if name in ["gradient_boosting", "hist_gradient_boosting"]:
            return [
                {"n_estimators": 80, "learning_rate": 0.05},
                {"n_estimators": 100, "learning_rate": 0.1},
                {"n_estimators": 120, "learning_rate": 0.15},
            ]
        if name == "knn":
            return [{"n_neighbors": 3}, {"n_neighbors": 7}, {"n_neighbors": 13}]
        if name == "mlp":
            return [{"alpha": 0.0001}, {"alpha": 0.001}, {"alpha": 0.01}]
        return [{}]

    @staticmethod
    def get_model(
        model_name: str,
        seed: int = 42,
        params: Optional[Dict[str, Any]] = None,
        task_type: str = "classification",
        scaler_strategy: str = "standard"
    ) -> BaseEstimator:
        """
        Instantiates a Classification or Regression model wrapped inside a clean Pipeline.
        """
        name = ModelFactory.canonical_model_key(model_name)
        cfg = params or {}
        class_weight = cfg.get("class_weight", None)
        is_reg = task_type in ("regression", "time_series")
        scaler = ModelFactory._get_scaler(scaler_strategy)

        if name in ["logistic_regression", "ridge"]:
            if is_reg:
                return Pipeline([
                    ("scaler", StandardScaler() if scaler == "passthrough" else scaler),
                    ("regressor", Ridge(alpha=float(cfg.get("alpha", 1.0)), random_state=seed))
                ])
            return Pipeline([
                ("scaler", StandardScaler() if scaler == "passthrough" else scaler),
                ("classifier", LogisticRegression(
                    C=float(cfg.get("C", 1.0)),
                    random_state=seed,
                    max_iter=1000,
                    solver="lbfgs",
                    class_weight=class_weight,
                ))
            ])

        elif name == "random_forest":
            if is_reg:
                est = RandomForestRegressor(
                    n_estimators=int(cfg.get("n_estimators", 100)),
                    random_state=seed,
                    max_depth=cfg.get("max_depth", 8),
                    min_samples_leaf=int(cfg.get("min_samples_leaf", 3)),
                    n_jobs=1
                )
            else:
                est = RandomForestClassifier(
                    n_estimators=int(cfg.get("n_estimators", 100)),
                    random_state=seed,
                    max_depth=cfg.get("max_depth", None),
                    min_samples_leaf=int(cfg.get("min_samples_leaf", 1)),
                    class_weight=class_weight,
                    n_jobs=1
                )
            return est if scaler == "passthrough" else Pipeline([("scaler", scaler), ("estimator", est)])

        elif name == "extra_trees":
            if is_reg:
                est = ExtraTreesRegressor(
                    n_estimators=int(cfg.get("n_estimators", 100)),
                    random_state=seed,
                    max_depth=cfg.get("max_depth", None),
                    min_samples_leaf=int(cfg.get("min_samples_leaf", 1)),
                    n_jobs=1
                )
            else:
                est = ExtraTreesClassifier(
                    n_estimators=int(cfg.get("n_estimators", 100)),
                    random_state=seed,
                    max_depth=cfg.get("max_depth", None),
                    min_samples_leaf=int(cfg.get("min_samples_leaf", 1)),
                    class_weight=class_weight,
                    n_jobs=1
                )
            return est if scaler == "passthrough" else Pipeline([("scaler", scaler), ("estimator", est)])

        elif name == "decision_tree":
            if is_reg:
                return DecisionTreeRegressor(random_state=seed, max_depth=cfg.get("max_depth", 5))
            return DecisionTreeClassifier(random_state=seed, max_depth=cfg.get("max_depth", 5), class_weight=class_weight)

        elif name == "svm":
            if is_reg:
                return Pipeline([
                    ("scaler", StandardScaler() if scaler == "passthrough" else scaler),
                    ("regressor", SVR(C=float(cfg.get("C", 1.0)), kernel="rbf"))
                ])
            return Pipeline([
                ("scaler", StandardScaler() if scaler == "passthrough" else scaler),
                ("classifier", CalibratedClassifierCV(
                    estimator=SVC(C=float(cfg.get("C", 1.0)), kernel="rbf", random_state=seed, class_weight=class_weight),
                    cv=3,
                    method="sigmoid"
                ))
            ])

        elif name == "gradient_boosting":
            if is_reg:
                return GradientBoostingRegressor(
                    n_estimators=int(cfg.get("n_estimators", 100)),
                    random_state=seed,
                    max_depth=int(cfg.get("max_depth", 3)),
                    learning_rate=float(cfg.get("learning_rate", 0.1))
                )
            return GradientBoostingClassifier(
                n_estimators=int(cfg.get("n_estimators", 100)),
                random_state=seed,
                max_depth=int(cfg.get("max_depth", 3)),
                learning_rate=float(cfg.get("learning_rate", 0.1))
            )

        elif name == "hist_gradient_boosting":
            if is_reg:
                return HistGradientBoostingRegressor(
                    max_iter=int(cfg.get("n_estimators", 150)),
                    max_leaf_nodes=int(cfg.get("max_leaf_nodes", 31)),
                    learning_rate=float(cfg.get("learning_rate", 0.1)),
                    random_state=seed
                )
            return HistGradientBoostingClassifier(
                max_iter=int(cfg.get("n_estimators", 150)),
                max_leaf_nodes=int(cfg.get("max_leaf_nodes", 31)),
                learning_rate=float(cfg.get("learning_rate", 0.1)),
                class_weight=class_weight,
                random_state=seed
            )

        elif name == "knn":
            est = KNeighborsRegressor(n_neighbors=int(cfg.get("n_neighbors", 7))) if is_reg else KNeighborsClassifier(n_neighbors=int(cfg.get("n_neighbors", 7)))
            return Pipeline([("scaler", StandardScaler() if scaler == "passthrough" else scaler), ("estimator", est)])

        elif name == "naive_bayes":
            est = BayesianRidge() if is_reg else GaussianNB()
            return Pipeline([("scaler", StandardScaler() if scaler == "passthrough" else scaler), ("estimator", est)])

        elif name == "mlp":
            if is_reg:
                est = MLPRegressor(hidden_layer_sizes=(32,), alpha=float(cfg.get("alpha", 0.001)), max_iter=350, random_state=seed)
            else:
                est = MLPClassifier(hidden_layer_sizes=(32,), alpha=float(cfg.get("alpha", 0.001)), max_iter=350, early_stopping=True, random_state=seed)
            return Pipeline([("scaler", StandardScaler() if scaler == "passthrough" else scaler), ("estimator", est)])

        else:
            raise ValueError(
                f"Unknown model '{model_name}'. Available: logistic_regression, ridge, random_forest, "
                "extra_trees, decision_tree, svm, gradient_boosting, hist_gradient_boosting, knn, naive_bayes, mlp"
            )
