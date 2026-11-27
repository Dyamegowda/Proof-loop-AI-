"""
SQLAlchemy Engine & Session Configuration.
Automatically uses PostgreSQL if DATABASE_URL is provided, else falls back to local SQLite.
"""

import os
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker, declarative_base

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./proofloop_research.db")

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """FastAPI dependency yielding a scoped DB session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Creates all database tables if they do not exist, runs safe column migrations, and seeds defaults."""
    from .models import UserRecord, ProjectRecord
    Base.metadata.create_all(bind=engine)

    # Safe backwards-compatible migrations for existing local DBs
    insp = inspect(engine)
    with engine.begin() as conn:
        exp_cols = {c["name"] for c in insp.get_columns("experiments")}
        if "status" not in exp_cols:
            conn.execute(text("ALTER TABLE experiments ADD COLUMN status VARCHAR(32) DEFAULT 'COMPLETED'"))
        ev_cols = {c["name"] for c in insp.get_columns("evidence")}
        if "extra_json" not in ev_cols:
            conn.execute(text("ALTER TABLE evidence ADD COLUMN extra_json JSON"))
        rep_cols = {c["name"] for c in insp.get_columns("reports")}
        if "latex_content" not in rep_cols:
            conn.execute(text("ALTER TABLE reports ADD COLUMN latex_content TEXT DEFAULT ''"))
        if "html_content" not in rep_cols:
            conn.execute(text("ALTER TABLE reports ADD COLUMN html_content TEXT DEFAULT ''"))

    db = SessionLocal()
    try:
        user = db.query(UserRecord).filter(UserRecord.username == "researcher").first()
        if not user:
            user = UserRecord(
                username="researcher",
                full_name="Lead AI Researcher",
                email="researcher@proofloop.ai",
                role="Principal Investigator"
            )
            db.add(user)
            db.commit()
            db.refresh(user)

        proj = db.query(ProjectRecord).filter(ProjectRecord.id == "PROJ-CORE-01").first()
        if not proj:
            proj = ProjectRecord(
                id="PROJ-CORE-01",
                name="ML Reproducibility & Adversarial Falsification Suite",
                description="Primary workspace evaluating classification hypotheses under PROOFLOOP ASVL.",
                owner_id=user.id
            )
            db.add(proj)
            db.commit()
    finally:
        db.close()
