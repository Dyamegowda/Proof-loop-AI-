"""
Database package for PROOFLOOP AI (SQLAlchemy ORM).
Supports PostgreSQL in production via DATABASE_URL and SQLite out-of-the-box locally.
"""

from .session import engine, SessionLocal, get_db, init_db
from .models import (
    Base,
    UserRecord,
    ProjectRecord,
    DatasetRecord,
    HypothesisRecord,
    ExperimentRecord,
    ModelResultRecord,
    ChallengeRecord,
    VerificationRecord,
    EvidenceRecord,
    ReportRecord,
    GraphNodeRecord,
    GraphEdgeRecord,
    ResearchMemoryRecord,
    HumanReviewRecord,
)

__all__ = [
    "engine",
    "SessionLocal",
    "get_db",
    "init_db",
    "Base",
    "UserRecord",
    "ProjectRecord",
    "DatasetRecord",
    "HypothesisRecord",
    "ExperimentRecord",
    "ModelResultRecord",
    "ChallengeRecord",
    "VerificationRecord",
    "EvidenceRecord",
    "ReportRecord",
    "GraphNodeRecord",
    "GraphEdgeRecord",
    "ResearchMemoryRecord",
    "HumanReviewRecord",
]
