"""
Pydantic data schemas defining Hypotheses, Task Types (Classification, Regression, Time-Series),
Experiment Evaluations, Adversarial Attacks, E-Values, Sub-Hypotheses, REFORMS Checklist,
Calibration/Drift/Subgroup Diagnostics, and Evidence Verdicts.
"""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class VerdictStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    FALSIFIED = "FALSIFIED"
    INCONCLUSIVE = "INCONCLUSIVE"


class HypothesisType(str, Enum):
    MODEL_COMPARISON = "MODEL_COMPARISON"
    FEATURE_IMPORTANCE = "FEATURE_IMPORTANCE"
    NOISE_ROBUSTNESS = "NOISE_ROBUSTNESS"


class TaskType(str, Enum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    TIME_SERIES = "time_series"


class ResearchHypothesis(BaseModel):
    id: str = Field(..., description="Unique identifier for the hypothesis")
    statement: str = Field(..., description="Plain-language research statement")
    hypothesis_type: HypothesisType = Field(default=HypothesisType.MODEL_COMPARISON)
    task_type: TaskType = Field(default=TaskType.CLASSIFICATION)
    baseline_model: str = Field(..., description="E.g., logistic_regression or ridge")
    challenger_model: str = Field(..., description="E.g., random_forest")
    target_metric: str = Field(default="accuracy", description="accuracy, f1_score, roc_auc, r2_score, neg_rmse")
    dataset_name: str = Field(..., description="Dataset under test")
    expected_margin: float = Field(default=0.015, description="Expected minimum improvement margin")


class CalibrationBin(BaseModel):
    bin_lower: float
    bin_upper: float
    mean_predicted_prob: float
    fraction_of_positives: float
    count: int


class ModelEvaluationResult(BaseModel):
    model_name: str
    dataset_name: str
    task_type: str = "classification"
    seed: int
    train_score: float
    test_score: float
    # Classification metrics
    accuracy: float = 0.0
    balanced_accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    roc_auc: Optional[float] = None
    brier_score: Optional[float] = None
    ece: Optional[float] = None
    calibration_bins: List[CalibrationBin] = Field(default_factory=list)
    confusion_matrix: List[List[int]] = Field(default_factory=list)
    # Regression / Time-Series metrics
    r2_score: Optional[float] = None
    rmse: Optional[float] = None
    mae: Optional[float] = None
    neg_rmse: Optional[float] = None
    neg_mae: Optional[float] = None
    residual_heteroscedasticity_ratio: Optional[float] = None
    fit_time_seconds: float = 0.0


class AdversarialTestResult(BaseModel):
    test_name: str = Field(..., description="Name of adversarial vector or quality diagnostic")
    passed: bool = Field(..., description="True if the hypothesis survived the adversarial challenge")
    severity: str = Field(..., description="LOW, MEDIUM, HIGH, CRITICAL")
    category: str = Field(default="ADVERSARIAL", description="ADVERSARIAL, QUALITY_DIAGNOSTIC, LEAKAGE")
    details: Dict[str, Any] = Field(default_factory=dict)
    failure_reason: Optional[str] = None


class EValueStep(BaseModel):
    step: int
    seed: int
    delta: float
    local_p_value: float
    e_value: float
    cumulative_e_value: float


class StatisticalVerificationResult(BaseModel):
    metric: str
    baseline_mean: float
    challenger_mean: float
    mean_difference: float
    paired_t_statistic: Optional[float] = None
    p_value: Optional[float] = None
    wilcoxon_statistic: Optional[float] = None
    wilcoxon_p_value: Optional[float] = None
    is_statistically_significant: bool
    bootstrap_ci_lower: float
    bootstrap_ci_upper: float
    ci_crosses_zero: bool
    cohens_d: float
    bootstrap_distribution_sample: List[float] = Field(default_factory=list)
    # Multiplicity-adjusted & Exact Permutation Inference (Sign-Flip, Holm-Bonferroni, MDE Power)
    sign_flip_p_value: Optional[float] = None
    sign_flip_method: str = "exact"
    holm_adjusted_p_value: Optional[float] = None
    cohens_dz: float = 0.0
    probability_of_superiority: float = 0.5
    sign_consistency: float = 0.0
    mde_80pct_power: Optional[float] = None
    achieved_power: float = 0.0
    per_seed_deltas: List[Dict[str, Any]] = Field(default_factory=list)
    # POPPER ICML 2025 Sequential E-Value Accumulation
    e_value_final: float = 1.0
    e_value_threshold: float = 20.0
    e_value_supports_claim: bool = False
    e_value_trajectory: List[EValueStep] = Field(default_factory=list)


class SubHypothesisNode(BaseModel):
    id: str
    title: str
    criterion: str
    observed_value: str
    passed: bool
    rationale: str


class ReformsChecklistItem(BaseModel):
    item_id: int
    module: str
    question: str
    status: str  # PASS, WARN, FAIL
    evidence: str


class TreeSearchNode(BaseModel):
    node_id: str
    parent_id: Optional[str] = None
    depth: int
    model_name: str
    scaler_strategy: str
    params: Dict[str, Any] = Field(default_factory=dict)
    cv_mean: float
    cv_std: float
    status: str  # SURVIVED, PRUNED, SELECTED


class AgentStepLog(BaseModel):
    agent_name: str
    step_order: int
    action: str
    status: str = "COMPLETED"
    duration_ms: float = 0.0
    summary: str
    details: Dict[str, Any] = Field(default_factory=dict)


class ScoreAuditItem(BaseModel):
    reason: str
    delta: float
    category: str


class UncertaintyQuantificationResult(BaseModel):
    task_type: str
    conformal_alpha: float = 0.05
    target_coverage: float = 0.95
    empirical_coverage: float = 0.0
    avg_set_size: Optional[float] = None
    avg_interval_width: Optional[float] = None
    ambiguity_rate: Optional[float] = None
    epistemic_uncertainty: float = 0.0
    verdict_confidence: float = 0.5
    verdict_uncertainty_band: List[float] = Field(default_factory=lambda: [0.0, 100.0])
    stability_warning: Optional[str] = None


class TribunalJudgeVote(BaseModel):
    judge_id: str
    judge_name: str
    vote: str  # ENDORSE, REJECT, ABSTAIN
    confidence: float
    rationale: str
    key_metrics: Dict[str, Any] = Field(default_factory=dict)


class TribunalVerdictSummary(BaseModel):
    quorum_status: str  # UNANIMOUS_ENDORSE, MAJORITY_ENDORSE, SAFETY_VETOED, SPLIT_INCONCLUSIVE, REJECTED
    endorse_count: int = 0
    reject_count: int = 0
    abstain_count: int = 0
    veto_triggered: bool = False
    dissenting_notes: List[str] = Field(default_factory=list)
    votes: List[TribunalJudgeVote] = Field(default_factory=list)


class ExecutionManifest(BaseModel):
    code_version: str = "2.0.0"
    array_fingerprint: str = ""
    dataset_name: str = ""
    task_type: str = "classification"
    baseline_model: str
    challenger_model: str
    challenger_params: Optional[Dict[str, Any]] = None
    scaler_strategy: str = "standard"
    seeds: List[int] = Field(default_factory=list)
    target_metric: str = "accuracy"
    expected_margin: float = 0.015
    dataset_flags: Dict[str, Any] = Field(default_factory=dict)
    environment: Dict[str, str] = Field(default_factory=dict)


class EvidenceVerdict(BaseModel):
    hypothesis_id: str
    hypothesis_statement: str
    verdict: VerdictStatus
    evidence_reliability_score: float = Field(..., description="Score from 0.0 to 100.0")
    score_audit: List[ScoreAuditItem] = Field(default_factory=list)
    key_findings: List[str] = Field(default_factory=list)
    adversarial_failures: List[str] = Field(default_factory=list)
    statistical_summary: Dict[str, Any] = Field(default_factory=dict)
    sub_hypotheses: List[SubHypothesisNode] = Field(default_factory=list)
    reforms_score: int = 0
    reforms_total: int = 32
    reforms_checklist: List[ReformsChecklistItem] = Field(default_factory=list)
    reproducibility_fingerprint: str
    recommendation: str
    stop_reason: str = ""
    hash_chain_root: str = ""
    hash_ledger: List[Dict[str, Any]] = Field(default_factory=list)
    iteration: int = 1
    remediation_notes: Optional[str] = None
    uncertainty: Optional[UncertaintyQuantificationResult] = None
    tribunal: Optional[TribunalVerdictSummary] = None
    execution_manifest: Optional[ExecutionManifest] = None
