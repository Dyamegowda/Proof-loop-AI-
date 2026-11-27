"""
Agent 4: Adversarial Agent.
Deploys the 7 core ASVL falsification vectors + 6 ML Quality, Calibration, Drift & Structural Leakage diagnostics.
"""

from typing import List, Tuple, Dict, Any, Optional
import pandas as pd
from proofloop.schemas import ResearchHypothesis, AdversarialTestResult, ModelEvaluationResult
from proofloop.core.models import ModelFactory
from proofloop.engine.adversarial import AdversarialEngine
from proofloop.engine.causal import CausalReasoningEngine
from proofloop.engine.quality_diagnostics import QualityDiagnosticsEngine
from proofloop.engine.runner import ExperimentRunner
from proofloop.config import ProofLoopConfig, DEFAULT_CONFIG


class AdversarialAgent:
    """Manages the complete 18-vector Adversarial, Causal, Leakage & Quality Verification Battery."""

    def __init__(self, config: ProofLoopConfig = DEFAULT_CONFIG):
        self.engine = AdversarialEngine(config=config)
        self.causal = CausalReasoningEngine(config=config)
        self.quality = QualityDiagnosticsEngine(config=config)
        self.config = config

    def challenge_hypothesis(
        self,
        hypothesis: ResearchHypothesis,
        X: pd.DataFrame,
        y: pd.Series,
        dataset_metadata: Optional[Dict[str, Any]] = None,
        challenger_params: Optional[Dict[str, Any]] = None,
        scaler_strategy: str = "standard",
        initial_baseline_res: Optional[ModelEvaluationResult] = None,
        initial_challenger_res: Optional[ModelEvaluationResult] = None,
        fitted_challenger_model: Optional[Any] = None,
        fitted_baseline_model: Optional[Any] = None
    ) -> Tuple[List[AdversarialTestResult], List[float], List[float]]:
        """Executes all ASVL falsification attacks and ML quality diagnostics."""
        task = hypothesis.task_type.value
        test_results: List[AdversarialTestResult] = []

        # 1. Seed & Split Fragility Attack
        seed_res, b_scores, c_scores, c_train_scores, c_bal_scores = self.engine.attack_seed_fragility(
            hypothesis, X, y,
            challenger_params=challenger_params,
            scaler_strategy=scaler_strategy,
            initial_baseline_res=initial_baseline_res,
            initial_challenger_res=initial_challenger_res
        )
        test_results.append(seed_res)

        # 2. Data Leakage & Contamination Attack
        test_results.append(self.engine.attack_data_leakage(X, y))

        # 3. Temporal & Group/Cluster Leakage Audit (Category A #3)
        test_results.append(self.quality.audit_temporal_and_group_leakage(
            hypothesis, X, y, dataset_metadata or {}, challenger_params=challenger_params
        ))

        # 4. Preprocessing Leakage Simulator (Category B #9)
        test_results.append(self.quality.audit_preprocessing_leakage(
            hypothesis, X, y, challenger_params=challenger_params
        ))

        # 5. Label Permutation Sanity Check
        test_results.append(self.engine.attack_permutation_sanity(
            hypothesis, X, y, challenger_params=challenger_params, scaler_strategy=scaler_strategy
        ))

        # 6. Noise Perturbation Stress Test
        test_results.append(self.engine.attack_noise_perturbation(
            hypothesis, X, y,
            challenger_params=challenger_params,
            scaler_strategy=scaler_strategy,
            fitted_model=fitted_challenger_model,
            clean_res=initial_challenger_res
        ))

        # 7. Overfitting & Generalization Gap Audit
        test_results.append(self.engine.attack_overfitting_gap(c_train_scores, c_scores, task_type=task))

        # 8. Class Imbalance & Majority Trap Check
        test_results.append(self.engine.attack_class_imbalance_trap(c_scores, c_bal_scores, y, task_type=task))

        # 9. Counterexample & Boundary Stress Extraction
        test_results.append(self.engine.attack_counterexamples(
            hypothesis, X, y,
            challenger_params=challenger_params,
            scaler_strategy=scaler_strategy,
            fitted_model=fitted_challenger_model
        ))

        # Prepare canonical split for slice, drift, calibration, subtle leakage, and causal audits
        X_train, X_test, y_train, y_test = ExperimentRunner._split_data(
            X, y, task, 0.25, self.config.default_seed
        )

        # 10. Subgroup & Slice Vulnerability Scan (Category B #7)
        if fitted_challenger_model is not None:
            test_results.append(self.quality.audit_subgroup_slices(hypothesis, X_test, y_test, fitted_challenger_model))

        # 11. Train-Test Covariate Drift (KS / PSI / Wasserstein) (Category B #8)
        test_results.append(self.quality.audit_covariate_drift(X_train, X_test, task_type=task))

        # 12. Probability Calibration & Brier / Residual Heteroscedasticity Audit (Category B #10)
        if initial_challenger_res is not None:
            test_results.append(self.quality.audit_probability_calibration(hypothesis, initial_challenger_res))

        # 13. Feature Attribution & Clever-Hans Shortcut Reliance (Category B #11)
        if fitted_challenger_model is not None:
            test_results.append(self.quality.audit_feature_shortcuts(hypothesis, X_test, y_test, fitted_challenger_model))

        # 14. Top-Feature Ablation Robustness Probe
        if fitted_challenger_model is not None:
            test_results.append(self.quality.audit_feature_ablation(
                hypothesis, X, y, fitted_challenger_model,
                challenger_params=challenger_params,
                scaler_strategy=scaler_strategy,
            ))

        # 15. Design Power & Minimum Detectable Effect (MDE) Audit
        test_results.append(self.quality.audit_design_power(hypothesis, b_scores, c_scores))

        # 16. Subtle Leakage, Near-Duplicate & Nonlinear Proxy Scan
        test_results.append(self.quality.audit_subtle_leakage(hypothesis, X_train, X_test, y_train))

        # Ensure baseline & challenger estimators are ready for causal audits
        if fitted_challenger_model is None:
            fitted_challenger_model = ModelFactory.get_model(
                hypothesis.challenger_model, seed=self.config.default_seed,
                params=challenger_params, task_type=task, scaler_strategy=scaler_strategy
            )
            fitted_challenger_model.fit(X_train, y_train)
        if fitted_baseline_model is None:
            fitted_baseline_model = ModelFactory.get_model(
                hypothesis.baseline_model, seed=self.config.default_seed, task_type=task
            )
            fitted_baseline_model.fit(X_train, y_train)

        # 17. Causal Confounder Stratification & Simpson's Paradox Audit
        test_results.append(self.causal.audit_confounder_stratification(
            hypothesis, X_test, y_test, fitted_baseline_model, fitted_challenger_model
        ))

        # 18. Causal Placebo & Spurious Feature Intervention Audit
        test_results.append(self.causal.audit_placebo_and_partial_signal(
            hypothesis, X_train, X_test, y_train, y_test, fitted_challenger_model, fitted_baseline_model
        ))

        return test_results, b_scores, c_scores
