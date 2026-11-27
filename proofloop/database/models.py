"""
SQLAlchemy ORM Models implementing the 10-table PROOFLOOP AI Research Schema:
Users, Projects, Datasets, Hypotheses, Experiments, Model_results,
Challenges, Verifications, Evidence, Reports.
"""

from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    Boolean,
    Text,
    DateTime,
    ForeignKey,
    JSON,
)
from sqlalchemy.orm import relationship
from .session import Base


def utcnow():
    return datetime.now(timezone.utc)


class UserRecord(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(64), unique=True, nullable=False)
    full_name = Column(String(128), nullable=False)
    email = Column(String(128), unique=True, nullable=False)
    role = Column(String(64), default="Researcher")
    created_at = Column(DateTime, default=utcnow)

    projects = relationship("ProjectRecord", back_populates="owner")


class ProjectRecord(Base):
    __tablename__ = "projects"

    id = Column(String(32), primary_key=True, index=True)
    name = Column(String(200), nullable=False)
    description = Column(Text, default="")
    owner_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    created_at = Column(DateTime, default=utcnow)

    owner = relationship("UserRecord", back_populates="projects")
    hypotheses = relationship("HypothesisRecord", back_populates="project", cascade="all, delete-orphan")


class DatasetRecord(Base):
    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, index=True)
    dataset_key = Column(String(100), nullable=False, index=True)
    display_name = Column(String(200), nullable=False)
    task_type = Column(String(64), default="binary_classification")
    n_samples = Column(Integer, default=0)
    n_features = Column(Integer, default=0)
    has_injected_leakage = Column(Boolean, default=False)
    injected_noise_level = Column(Float, default=0.0)
    metadata_json = Column(JSON, default=dict)
    created_at = Column(DateTime, default=utcnow)


class HypothesisRecord(Base):
    __tablename__ = "hypotheses"

    id = Column(String(32), primary_key=True, index=True)
    project_id = Column(String(32), ForeignKey("projects.id"), nullable=True)
    statement = Column(Text, nullable=False)
    hypothesis_type = Column(String(64), default="MODEL_COMPARISON")
    baseline_model = Column(String(64), nullable=False)
    challenger_model = Column(String(64), nullable=False)
    target_metric = Column(String(64), default="accuracy")
    expected_margin = Column(Float, default=0.015)
    dataset_key = Column(String(100), nullable=False)
    created_at = Column(DateTime, default=utcnow)

    project = relationship("ProjectRecord", back_populates="hypotheses")
    experiments = relationship("ExperimentRecord", back_populates="hypothesis", cascade="all, delete-orphan")


class ExperimentRecord(Base):
    __tablename__ = "experiments"

    id = Column(String(48), primary_key=True, index=True)
    hypothesis_id = Column(String(32), ForeignKey("hypotheses.id"), nullable=False)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=True)
    iteration = Column(Integer, default=1)
    auto_remediated = Column(Boolean, default=False)
    status = Column(String(32), default="COMPLETED")
    verdict = Column(String(32), nullable=False, index=True)
    reliability_score = Column(Float, nullable=False)
    reproducibility_fingerprint = Column(String(64), nullable=False)
    recommendation = Column(Text, default="")
    config_json = Column(JSON, default=dict)
    created_at = Column(DateTime, default=utcnow)

    hypothesis = relationship("HypothesisRecord", back_populates="experiments")
    dataset = relationship("DatasetRecord")
    model_results = relationship("ModelResultRecord", back_populates="experiment", cascade="all, delete-orphan")
    challenges = relationship("ChallengeRecord", back_populates="experiment", cascade="all, delete-orphan")
    verification = relationship("VerificationRecord", back_populates="experiment", uselist=False, cascade="all, delete-orphan")
    evidence = relationship("EvidenceRecord", back_populates="experiment", uselist=False, cascade="all, delete-orphan")
    report = relationship("ReportRecord", back_populates="experiment", uselist=False, cascade="all, delete-orphan")
    human_reviews = relationship("HumanReviewRecord", back_populates="experiment", cascade="all, delete-orphan")


class ModelResultRecord(Base):
    __tablename__ = "model_results"

    id = Column(Integer, primary_key=True, index=True)
    experiment_id = Column(String(48), ForeignKey("experiments.id"), nullable=False)
    role = Column(String(32), nullable=False)  # baseline or challenger
    model_name = Column(String(64), nullable=False)
    seed = Column(Integer, default=42)
    train_score = Column(Float, nullable=False)
    test_score = Column(Float, nullable=False)
    accuracy = Column(Float, nullable=False)
    balanced_accuracy = Column(Float, nullable=False)
    precision = Column(Float, nullable=False)
    recall = Column(Float, nullable=False)
    f1_score = Column(Float, nullable=False)
    roc_auc = Column(Float, nullable=True)
    confusion_matrix = Column(JSON, default=list)
    fit_time_seconds = Column(Float, default=0.0)

    experiment = relationship("ExperimentRecord", back_populates="model_results")


class ChallengeRecord(Base):
    __tablename__ = "challenges"

    id = Column(Integer, primary_key=True, index=True)
    experiment_id = Column(String(48), ForeignKey("experiments.id"), nullable=False)
    test_name = Column(String(128), nullable=False)
    passed = Column(Boolean, nullable=False)
    severity = Column(String(32), nullable=False)
    failure_reason = Column(Text, nullable=True)
    details_json = Column(JSON, default=dict)

    experiment = relationship("ExperimentRecord", back_populates="challenges")


class VerificationRecord(Base):
    __tablename__ = "verifications"

    id = Column(Integer, primary_key=True, index=True)
    experiment_id = Column(String(48), ForeignKey("experiments.id"), nullable=False, unique=True)
    metric = Column(String(64), nullable=False)
    baseline_mean = Column(Float, nullable=False)
    challenger_mean = Column(Float, nullable=False)
    mean_difference = Column(Float, nullable=False)
    paired_t_statistic = Column(Float, nullable=True)
    p_value = Column(Float, nullable=True)
    wilcoxon_statistic = Column(Float, nullable=True)
    wilcoxon_p_value = Column(Float, nullable=True)
    is_statistically_significant = Column(Boolean, nullable=False)
    bootstrap_ci_lower = Column(Float, nullable=False)
    bootstrap_ci_upper = Column(Float, nullable=False)
    ci_crosses_zero = Column(Boolean, nullable=False)
    cohens_d = Column(Float, nullable=False)
    bootstrap_sample_json = Column(JSON, default=list)

    experiment = relationship("ExperimentRecord", back_populates="verification")


class EvidenceRecord(Base):
    __tablename__ = "evidence"

    id = Column(Integer, primary_key=True, index=True)
    experiment_id = Column(String(48), ForeignKey("experiments.id"), nullable=False, unique=True)
    agent_trace_json = Column(JSON, default=list)
    score_audit_json = Column(JSON, default=list)
    key_findings_json = Column(JSON, default=list)
    adversarial_failures_json = Column(JSON, default=list)
    iterations_history_json = Column(JSON, default=list)
    extra_json = Column(JSON, default=dict)
    artifact_file_path = Column(String(256), default="")

    experiment = relationship("ExperimentRecord", back_populates="evidence")


class ReportRecord(Base):
    __tablename__ = "reports"

    id = Column(Integer, primary_key=True, index=True)
    experiment_id = Column(String(48), ForeignKey("experiments.id"), nullable=False, unique=True)
    title = Column(String(256), nullable=False)
    markdown_content = Column(Text, nullable=False)
    latex_content = Column(Text, default="")
    html_content = Column(Text, default="")
    created_at = Column(DateTime, default=utcnow)

    experiment = relationship("ExperimentRecord", back_populates="report")


class GraphNodeRecord(Base):
    __tablename__ = "graph_nodes"

    id = Column(String(128), primary_key=True, index=True)
    node_type = Column(String(48), nullable=False, index=True)
    label = Column(String(256), nullable=False)
    dataset_key = Column(String(100), nullable=True, index=True)
    properties_json = Column(JSON, default=dict)
    created_at = Column(DateTime, default=utcnow)


class GraphEdgeRecord(Base):
    __tablename__ = "graph_edges"

    id = Column(Integer, primary_key=True, index=True)
    source_id = Column(String(128), ForeignKey("graph_nodes.id"), nullable=False, index=True)
    target_id = Column(String(128), ForeignKey("graph_nodes.id"), nullable=False, index=True)
    relation = Column(String(64), nullable=False, index=True)
    weight = Column(Float, default=1.0)
    dataset_key = Column(String(100), nullable=True, index=True)
    experiment_id = Column(String(48), nullable=True, index=True)
    properties_json = Column(JSON, default=dict)
    created_at = Column(DateTime, default=utcnow)


class ResearchMemoryRecord(Base):
    __tablename__ = "research_memory"

    id = Column(Integer, primary_key=True, index=True)
    experiment_id = Column(String(48), ForeignKey("experiments.id"), nullable=False, index=True)
    dataset_key = Column(String(100), nullable=False, index=True)
    task_type = Column(String(64), default="classification")
    n_samples = Column(Integer, default=0)
    n_features = Column(Integer, default=0)
    imbalance_ratio = Column(Float, default=0.5)
    linear_separability = Column(Float, default=0.5)
    baseline_model = Column(String(64), nullable=False)
    challenger_model = Column(String(64), nullable=False)
    target_metric = Column(String(64), default="accuracy")
    mean_delta = Column(Float, default=0.0)
    verdict = Column(String(32), nullable=False)
    reliability_score = Column(Float, default=0.0)
    flaws_json = Column(JSON, default=list)
    remediated_columns_json = Column(JSON, default=list)
    best_params_json = Column(JSON, default=dict)
    insight_summary = Column(Text, default="")
    created_at = Column(DateTime, default=utcnow)


class HumanReviewRecord(Base):
    __tablename__ = "human_reviews"

    id = Column(Integer, primary_key=True, index=True)
    experiment_id = Column(String(48), ForeignKey("experiments.id"), nullable=False, index=True)
    reviewer_name = Column(String(128), nullable=False)
    reviewer_email = Column(String(128), nullable=False)
    action = Column(String(48), nullable=False)  # ENDORSED, REJECTED, NEEDS_REVISION, INTERVENE_APPROVED, INTERVENE_SKIPPED
    rationale = Column(Text, default="")
    modifications_json = Column(JSON, default=dict)
    ledger_hash = Column(String(64), default="")
    created_at = Column(DateTime, default=utcnow)

    experiment = relationship("ExperimentRecord", back_populates="human_reviews")
