"""
Global configuration and default parameters for PROOFLOOP AI.
Controls random seeds, significance levels, attack thresholds, E-value rules,
calibration/drift tolerances, and verification settings.
"""

from pydantic import BaseModel
from typing import List


class ProofLoopConfig(BaseModel):
    # Reproducibility
    default_seed: int = 42
    adversarial_seeds: List[int] = [42, 7, 13, 99, 123, 2024, 777, 314, 888, 999]

    # Statistical Verification & Sequential E-Values
    alpha_significance: float = 0.05       # 95% confidence level (E >= 1/alpha = 20.0)
    bootstrap_samples: int = 1000          # Number of bootstrap resamples
    bootstrap_ci_percentile: float = 95.0  # 95% Confidence Interval
    min_effect_size: float = 0.01          # Minimum meaningful delta
    e_value_calibrator_kappa: float = 0.5  # Shafer / Vovk-Wang p-to-e calibrator parameter

    # Adversarial Attack Thresholds
    max_acceptable_seed_std: float = 0.045
    noise_sigma_levels: List[float] = [0.05, 0.15, 0.30]
    max_acceptable_noise_drop: float = 0.12
    max_overfit_gap: float = 0.15
    max_imbalance_gap: float = 0.12

    # Data Leakage & Drift Thresholds
    leakage_correlation_threshold: float = 0.96
    max_duplicate_ratio: float = 0.02
    near_dup_cosine_threshold: float = 0.996
    max_near_dup_ratio: float = 0.12
    monotonic_rho_threshold: float = 0.96
    solo_leakage_auc_threshold: float = 0.985
    max_psi_drift: float = 0.25            # PSI >= 0.25 indicates significant distribution shift
    min_ks_pvalue: float = 0.01            # KS test p < 0.01 signals train-test shift
    max_preprocessing_inflation: float = 0.03

    # Calibration, Subgroups & Shortcut Attribution Thresholds
    max_ece: float = 0.12                  # Expected Calibration Error limit
    max_brier_score: float = 0.22
    max_subgroup_drop: float = 0.18        # Max acceptable subgroup accuracy drop below mean
    max_shortcut_attribution_share: float = 0.85  # Single feature share > 85% warns of shortcut

    # Uncertainty Quantification (Split Conformal Prediction) & Causal Reasoning
    conformal_alpha: float = 0.05
    conformal_calib_fraction: float = 0.20
    causal_placebo_max_flip_rate: float = 0.18
    causal_stratum_reversal_limit: float = 0.50

    # Permutation Sanity Check
    permutation_rounds: int = 2
    permutation_max_score: float = 0.65    # Compared against balanced_accuracy (chance = 0.50 binary)

    # Autonomous Feedback Loop
    max_remediation_iterations: int = 2


DEFAULT_CONFIG = ProofLoopConfig()
