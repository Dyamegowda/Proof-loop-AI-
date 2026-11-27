"""
FastAPI REST API Backend for PROOFLOOP AI.
Exposes full-stack endpoints for:
- Dashboard analytics & project management
- Dataset Laboratory (built-in inspection + CSV upload)
- Natural-language Hypothesis formulation
- Autonomous 7-Agent ASVL Pipeline execution with SQLAlchemy persistence
- Evidence Provenance, Statistical Verification & Markdown Report Export
- Live Standard ML vs PROOFLOOP ASVL Benchmark Runner
"""

import os
import json
from contextlib import asynccontextmanager
from typing import Dict, Any, List, Optional

from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from proofloop.schemas import HypothesisType, ResearchHypothesis, TaskType
from proofloop.agents.hypothesis_agent import HypothesisAgent
from proofloop.agents.orchestrator import ProofLoopOrchestrator
from proofloop.core.dataset import DatasetManager, CUSTOM_DATASETS_DIR
from proofloop.engine.memory import ResearchMemoryEngine
from proofloop.engine.knowledge_graph import KnowledgeGraphEngine
from proofloop.engine.reproducibility import ReproducibilityEngine
from proofloop.database import (
    init_db,
    get_db,
    ProjectRecord,
    ExperimentRecord,
    HypothesisRecord,
    ResearchMemoryRecord,
)
from proofloop.database.models import UserRecord
from proofloop.database.crud import (
    persist_pipeline_result,
    serialize_experiment_detail,
    record_human_decision,
    apply_human_intervention_update,
    delete_experiment_cascade,
)
from benchmark.run_benchmark import run_comprehensive_benchmark


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="PROOFLOOP AI - Autonomous Research Verification API",
    description="Autonomous Hypothesis Testing, Falsification & Evidence Verification Platform",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

orchestrator = ProofLoopOrchestrator()


# ------------------------------------------------------------------
# Publisher Session Helpers
# ------------------------------------------------------------------

def _get_publisher_project_id(request: Request) -> Optional[str]:
    """Extracts publisher project id from request header for data isolation."""
    return request.headers.get("x-publisher-project-id") or None


def _get_user_project_ids(db: Session, project_id: Optional[str]) -> List[str]:
    """Returns list of project ids owned by the same user who owns project_id."""
    if not project_id:
        return []
    proj = db.query(ProjectRecord).filter(ProjectRecord.id == project_id).first()
    if not proj or not proj.owner_id:
        return [project_id]
    user_projects = db.query(ProjectRecord.id).filter(ProjectRecord.owner_id == proj.owner_id).all()
    return [p[0] for p in user_projects]


# ------------------------------------------------------------------
# Request Schemas
# ------------------------------------------------------------------

class ProjectCreate(BaseModel):
    name: str
    description: str = ""


class PublisherLoginRequest(BaseModel):
    full_name: str = Field(..., min_length=2)
    email: str = Field(..., min_length=4)
    organization: str = "Independent Editorial Board"
    access_code: str = ""


class ParseHypothesisRequest(BaseModel):
    query: str


class ExperimentRunRequest(BaseModel):
    statement: str = Field(..., min_length=5)
    task_type: str = "classification"
    baseline_model: str = "logistic_regression"
    challenger_model: str = "random_forest"
    dataset_name: str = "breast_cancer"
    target_metric: str = "accuracy"
    expected_margin: float = 0.015
    project_id: str = "PROJ-CORE-01"
    inject_leakage: bool = False
    noise_level: float = 0.0
    imbalance_ratio: Optional[float] = None
    group_leakage: bool = False
    temporal_leakage: bool = False
    auto_remediate: bool = False
    review_before_remediate: bool = False
    auto_tune: bool = False
    bayes_opt: bool = False
    tree_search: bool = False


class AdaptiveRecommendRequest(BaseModel):
    dataset_id: str
    preferred_metric: Optional[str] = None


class HumanDecisionRequest(BaseModel):
    decision: str = Field(..., pattern="^(ENDORSED|REJECTED|NEEDS_REVISION)$")
    rationale: str = ""
    reviewer_name: str = "Publisher"
    reviewer_email: str = "publisher@proofloop.ai"


class HumanInterventionRequest(BaseModel):
    action: str = Field(..., pattern="^(APPROVE|SKIP)$")
    drop_columns: Optional[List[str]] = None
    deduplicate: Optional[bool] = None
    class_weight: Optional[str] = None
    reviewer_name: str = "Publisher"
    reviewer_email: str = "publisher@proofloop.ai"
    rationale: str = ""


class BenchmarkRequest(BaseModel):
    trials_per_scenario: int = Field(default=2, ge=1, le=10)


# ------------------------------------------------------------------
# Health & Dashboard Endpoints
# ------------------------------------------------------------------

@app.get("/api/v1/health")
def health():
    return {
        "platform": "PROOFLOOP AI",
        "description": "Autonomous Hypothesis Testing, Falsification and Evidence Verification Platform",
        "signature_innovation": "Adversarial Self-Verification Loop (ASVL)",
        "version": "1.0.0",
        "status": "online"
    }


@app.post("/api/v1/auth/publisher/login")
def publisher_login(req: PublisherLoginRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Authenticates or provisions a Publisher / Principal Investigator session in SQLAlchemy."""
    import hashlib
    email_norm = req.email.strip().lower()
    if "@" not in email_norm:
        raise HTTPException(status_code=400, detail="Please provide a valid publisher email address.")

    user = db.query(UserRecord).filter(UserRecord.email == email_norm).first()
    role_str = f"Publisher · {req.organization.strip() or 'Editorial Board'}"
    if not user:
        base_uname = "".join(ch for ch in email_norm.split("@")[0] if ch.isalnum() or ch in ("_", "-"))[:40] or "publisher"
        uname = base_uname
        if db.query(UserRecord).filter(UserRecord.username == uname).first():
            uname = f"{base_uname}_{os.urandom(2).hex()}"
        user = UserRecord(
            username=uname,
            full_name=req.full_name.strip(),
            email=email_norm,
            role=role_str[:64],
        )
        db.add(user)
        db.commit()
        db.refresh(user)
    else:
        user.full_name = req.full_name.strip()
        user.role = role_str[:64]
        db.commit()
        db.refresh(user)

    proj = db.query(ProjectRecord).filter(ProjectRecord.owner_id == user.id).first()
    if not proj:
        proj_id = f"PUB-{hashlib.sha1(email_norm.encode('utf-8')).hexdigest()[:6].upper()}"
        existing = db.query(ProjectRecord).filter(ProjectRecord.id == proj_id).first()
        if existing:
            proj = existing
        else:
            proj = ProjectRecord(
                id=proj_id,
                name=f"{req.organization.strip() or user.full_name} Verification Desk",
                description=f"Publisher audit workspace owned by {user.full_name} ({email_norm}).",
                owner_id=user.id,
            )
            db.add(proj)
            db.commit()
            db.refresh(proj)

    token = hashlib.sha256(f"{user.id}:{email_norm}:{user.role}".encode("utf-8")).hexdigest()[:24]
    return {
        "user_id": user.id,
        "username": user.username,
        "full_name": user.full_name,
        "email": user.email,
        "organization": req.organization.strip() or "Editorial Board",
        "role": user.role,
        "default_project_id": proj.id,
        "session_token": token,
    }


@app.get("/api/v1/dashboard")
def get_dashboard(request: Request, db: Session = Depends(get_db)) -> Dict[str, Any]:
    pub_project = _get_publisher_project_id(request)
    project_ids = _get_user_project_ids(db, pub_project) if pub_project else []

    if project_ids:
        projects = db.query(ProjectRecord).filter(ProjectRecord.id.in_(project_ids)).all()
        experiments = (
            db.query(ExperimentRecord)
            .join(HypothesisRecord, ExperimentRecord.hypothesis_id == HypothesisRecord.id)
            .filter(HypothesisRecord.project_id.in_(project_ids))
            .order_by(ExperimentRecord.created_at.desc())
            .all()
        )
    else:
        projects = db.query(ProjectRecord).all()
        experiments = db.query(ExperimentRecord).order_by(ExperimentRecord.created_at.desc()).all()

    total_exp = len(experiments)
    supported = sum(1 for e in experiments if e.verdict == "SUPPORTED")
    falsified = sum(1 for e in experiments if e.verdict == "FALSIFIED")
    inconclusive = sum(1 for e in experiments if e.verdict == "INCONCLUSIVE")
    avg_score = round(sum(e.reliability_score for e in experiments) / total_exp, 1) if total_exp else 0.0

    recent = [serialize_experiment_detail(e) for e in experiments[:50]]

    return {
        "summary": {
            "total_projects": len(projects),
            "total_experiments": total_exp,
            "supported_count": supported,
            "falsified_count": falsified,
            "inconclusive_count": inconclusive,
            "falsification_rate": round((falsified / total_exp) * 100, 1) if total_exp else 0.0,
            "avg_reliability_score": avg_score,
        },
        "projects": [
            {
                "id": p.id,
                "name": p.name,
                "description": p.description,
                "created_at": p.created_at.isoformat() if p.created_at else None,
                "hypothesis_count": len(p.hypotheses)
            }
            for p in projects
        ],
        "recent_experiments": recent
    }


# ------------------------------------------------------------------
# Projects Endpoints
# ------------------------------------------------------------------

@app.get("/api/v1/projects")
def list_projects(request: Request, db: Session = Depends(get_db)):
    pub_project = _get_publisher_project_id(request)
    project_ids = _get_user_project_ids(db, pub_project) if pub_project else []
    if project_ids:
        projects = db.query(ProjectRecord).filter(ProjectRecord.id.in_(project_ids)).all()
    else:
        projects = db.query(ProjectRecord).all()
    return [
        {
            "id": p.id,
            "name": p.name,
            "description": p.description,
            "created_at": p.created_at.isoformat() if p.created_at else None
        }
        for p in projects
    ]


@app.post("/api/v1/projects")
def create_project(req: ProjectCreate, db: Session = Depends(get_db)):
    proj_id = f"PROJ-{os.urandom(3).hex().upper()}"
    proj = ProjectRecord(id=proj_id, name=req.name, description=req.description)
    db.add(proj)
    db.commit()
    db.refresh(proj)
    return {"id": proj.id, "name": proj.name, "description": proj.description}


# ------------------------------------------------------------------
# Dataset Laboratory Endpoints
# ------------------------------------------------------------------

@app.get("/api/v1/datasets")
def list_datasets():
    return {"datasets": DatasetManager.list_available_datasets()}


@app.get("/api/v1/datasets/{dataset_id}/inspect")
def inspect_dataset(
    dataset_id: str,
    leakage: bool = False,
    noise_level: float = 0.0,
    imbalance_ratio: Optional[float] = None
):
    try:
        return DatasetManager.inspect_dataset(
            dataset_id,
            leakage=leakage,
            noise_level=noise_level,
            imbalance_ratio=imbalance_ratio
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/datasets/upload")
async def upload_csv_dataset(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")
    os.makedirs(CUSTOM_DATASETS_DIR, exist_ok=True)
    safe_name = os.path.basename(file.filename).replace(" ", "_")
    dest_path = os.path.join(CUSTOM_DATASETS_DIR, safe_name)
    content = await file.read()
    with open(dest_path, "wb") as f:
        f.write(content)
    try:
        info = DatasetManager.inspect_dataset(f"csv:{safe_name}")
        return {"dataset_id": f"csv:{safe_name}", "filename": safe_name, "inspection": info}
    except Exception as e:
        os.remove(dest_path)
        raise HTTPException(status_code=400, detail=f"Invalid CSV dataset: {e}")


# ------------------------------------------------------------------
# Hypothesis Formulation & Execution Endpoints
# ------------------------------------------------------------------

@app.post("/api/v1/hypotheses/parse")
def parse_hypothesis(req: ParseHypothesisRequest):
    hyp = HypothesisAgent.parse_natural_language(req.query)
    return hyp.model_dump()


@app.post("/api/v1/experiments/run")
def run_experiment(req: ExperimentRunRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Executes the full 7-agent ASVL pipeline, saves to DB, and returns full audit trail."""
    try:
        task_enum = TaskType(req.task_type)
    except ValueError:
        task_enum = TaskType.CLASSIFICATION

    hyp = HypothesisAgent.formulate_hypothesis(
        statement=req.statement,
        baseline_model=req.baseline_model,
        challenger_model=req.challenger_model,
        dataset_name=req.dataset_name,
        target_metric=req.target_metric,
        expected_margin=req.expected_margin,
        task_type=task_enum
    )

    try:
        pipeline_out = orchestrator.run_pipeline(
            hyp,
            inject_leakage=req.inject_leakage,
            noise_level=req.noise_level,
            imbalance_ratio=req.imbalance_ratio,
            group_leakage=req.group_leakage,
            temporal_leakage=req.temporal_leakage,
            auto_remediate=req.auto_remediate,
            review_before_remediate=req.review_before_remediate,
            auto_tune=req.auto_tune,
            bayes_opt=req.bayes_opt,
            tree_search=req.tree_search,
            verbose=False
        )
        exp_rec = persist_pipeline_result(
            db=db,
            pipeline_out=pipeline_out,
            project_id=req.project_id,
            inject_leakage=req.inject_leakage,
            noise_level=req.noise_level,
            imbalance_ratio=req.imbalance_ratio,
            group_leakage=req.group_leakage,
            temporal_leakage=req.temporal_leakage,
            auto_remediate=req.auto_remediate,
            review_before_remediate=req.review_before_remediate,
            auto_tune=req.auto_tune,
            bayes_opt=req.bayes_opt,
            tree_search=req.tree_search
        )
        return serialize_experiment_detail(exp_rec)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/experiments")
def list_experiments(request: Request, db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    pub_project = _get_publisher_project_id(request)
    project_ids = _get_user_project_ids(db, pub_project) if pub_project else []
    if project_ids:
        experiments = (
            db.query(ExperimentRecord)
            .join(HypothesisRecord, ExperimentRecord.hypothesis_id == HypothesisRecord.id)
            .filter(HypothesisRecord.project_id.in_(project_ids))
            .order_by(ExperimentRecord.created_at.desc())
            .all()
        )
    else:
        experiments = db.query(ExperimentRecord).order_by(ExperimentRecord.created_at.desc()).all()
    return [serialize_experiment_detail(e) for e in experiments]


@app.get("/api/v1/experiments/{experiment_id}")
def get_experiment(experiment_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return serialize_experiment_detail(exp)


@app.delete("/api/v1/experiments/{experiment_id}")
def delete_experiment(experiment_id: str, db: Session = Depends(get_db)):
    exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")
    delete_experiment_cascade(db, exp)
    return {"deleted": experiment_id}


# ------------------------------------------------------------------
# Adaptive Experiment Intelligence, Research Memory, Knowledge Graph,
# Reproducibility Replay & Human Researcher Control Endpoints
# ------------------------------------------------------------------

@app.post("/api/v1/adaptive/recommend")
def recommend_next_experiment(req: AdaptiveRecommendRequest, request: Request, db: Session = Depends(get_db)) -> Dict[str, Any]:
    pub_project = _get_publisher_project_id(request)
    project_ids = _get_user_project_ids(db, pub_project) if pub_project else []
    return ResearchMemoryEngine.recommend_next_experiment(
        db=db,
        dataset_id=req.dataset_id,
        preferred_metric=req.preferred_metric,
        project_ids=project_ids or None,
    )


@app.get("/api/v1/memory/{dataset_id}")
def get_research_memory(dataset_id: str, request: Request, db: Session = Depends(get_db)) -> Dict[str, Any]:
    pub_project = _get_publisher_project_id(request)
    project_ids = _get_user_project_ids(db, pub_project) if pub_project else []

    base_q = db.query(ResearchMemoryRecord).filter(ResearchMemoryRecord.dataset_key == dataset_id)
    if project_ids:
        # Filter memory records to only those from the user's experiments
        user_exp_ids = [
            eid[0] for eid in
            db.query(ExperimentRecord.id)
            .join(HypothesisRecord, ExperimentRecord.hypothesis_id == HypothesisRecord.id)
            .filter(HypothesisRecord.project_id.in_(project_ids))
            .all()
        ]
        if user_exp_ids:
            base_q = base_q.filter(ResearchMemoryRecord.experiment_id.in_(user_exp_ids))
        else:
            base_q = base_q.filter(ResearchMemoryRecord.experiment_id == "__none__")
    rows = base_q.order_by(ResearchMemoryRecord.created_at.desc()).limit(20).all()
    return {
        "dataset_id": dataset_id,
        "count": len(rows),
        "records": [
            {
                "experiment_id": r.experiment_id,
                "baseline_model": r.baseline_model,
                "challenger_model": r.challenger_model,
                "target_metric": r.target_metric,
                "mean_delta": r.mean_delta,
                "verdict": r.verdict,
                "reliability_score": r.reliability_score,
                "flaws": r.flaws_json or [],
                "linear_separability": r.linear_separability,
                "imbalance_ratio": r.imbalance_ratio,
                "insight": r.insight_summary,
            }
            for r in rows
        ],
    }


@app.get("/api/v1/knowledge-graph")
def get_knowledge_graph(dataset_id: Optional[str] = None, request: Request = None, db: Session = Depends(get_db)) -> Dict[str, Any]:
    pub_project = _get_publisher_project_id(request) if request else None
    project_ids = _get_user_project_ids(db, pub_project) if pub_project else []
    return KnowledgeGraphEngine.query_knowledge_graph(db=db, dataset_id=dataset_id, project_ids=project_ids or None)


@app.post("/api/v1/experiments/{experiment_id}/replay")
def replay_experiment_endpoint(experiment_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")
    try:
        return ReproducibilityEngine.replay_experiment(exp, orchestrator=orchestrator)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/experiments/{experiment_id}/decision")
def submit_human_decision(
    experiment_id: str,
    req: HumanDecisionRequest,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")
    updated = record_human_decision(
        db=db,
        exp_rec=exp,
        action=req.decision,
        reviewer_name=req.reviewer_name,
        reviewer_email=req.reviewer_email,
        rationale=req.rationale,
    )
    return serialize_experiment_detail(updated)


@app.post("/api/v1/experiments/{experiment_id}/intervene")
def intervene_experiment(
    experiment_id: str,
    req: HumanInterventionRequest,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
    if not exp or not exp.hypothesis:
        raise HTTPException(status_code=404, detail="Experiment not found")

    if req.action == "SKIP":
        updated = record_human_decision(
            db=db,
            exp_rec=exp,
            action="INTERVENE_SKIPPED",
            reviewer_name=req.reviewer_name,
            reviewer_email=req.reviewer_email,
            rationale=req.rationale or "Publisher kept Iteration-1 results without auto-remediation.",
        )
        return serialize_experiment_detail(updated)

    cfg = dict(exp.config_json or {})
    extra = dict((exp.evidence.extra_json if exp.evidence else None) or {})
    proposal = dict(extra.get("proposed_remediation") or {})

    drop_cols = req.drop_columns if req.drop_columns is not None else proposal.get("drop_columns", [])
    dedupe = req.deduplicate if req.deduplicate is not None else bool(proposal.get("deduplicate", False))
    cls_weight = req.class_weight if req.class_weight is not None else proposal.get("class_weight")

    try:
        task_enum = TaskType(cfg.get("task_type", "classification"))
    except ValueError:
        task_enum = TaskType.CLASSIFICATION
    try:
        hyp_type_enum = HypothesisType(exp.hypothesis.hypothesis_type)
    except ValueError:
        hyp_type_enum = HypothesisType.MODEL_COMPARISON

    hyp = ResearchHypothesis(
        id=exp.hypothesis.id,
        statement=exp.hypothesis.statement,
        hypothesis_type=hyp_type_enum,
        task_type=task_enum,
        baseline_model=exp.hypothesis.baseline_model,
        challenger_model=exp.hypothesis.challenger_model,
        target_metric=exp.hypothesis.target_metric,
        expected_margin=float(exp.hypothesis.expected_margin),
        dataset_name=exp.hypothesis.dataset_key,
    )
    iter2_out = orchestrator.run_intervention_iteration(
        hypothesis=hyp,
        config=cfg,
        drop_columns=drop_cols,
        deduplicate=dedupe,
        class_weight=cls_weight,
        reviewer_name=req.reviewer_name,
        rationale=req.rationale,
    )
    updated = apply_human_intervention_update(
        db=db,
        exp_rec=exp,
        iter2_out=iter2_out,
        reviewer_name=req.reviewer_name,
        reviewer_email=req.reviewer_email,
        rationale=req.rationale,
        modifications={
            "drop_columns": drop_cols,
            "deduplicate": dedupe,
            "class_weight": cls_weight,
        },
    )
    return serialize_experiment_detail(updated)


@app.get("/api/v1/reports/{experiment_id}/markdown", response_class=PlainTextResponse)
def export_markdown_report(experiment_id: str, db: Session = Depends(get_db)):
    exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
    if not exp or not exp.report:
        raise HTTPException(status_code=404, detail="Report not found")
    return exp.report.markdown_content


@app.get("/api/v1/reports/{experiment_id}/latex", response_class=PlainTextResponse)
def export_latex_report(experiment_id: str, db: Session = Depends(get_db)):
    exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
    if not exp or not exp.report:
        raise HTTPException(status_code=404, detail="Report not found")
    return exp.report.latex_content or ""


@app.get("/api/v1/reports/{experiment_id}/html", response_class=HTMLResponse)
def export_html_report(experiment_id: str, db: Session = Depends(get_db)):
    exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
    if not exp or not exp.report:
        raise HTTPException(status_code=404, detail="Report not found")
    return exp.report.html_content or ""


# ------------------------------------------------------------------
# Benchmark & Legacy Endpoints
# ------------------------------------------------------------------

@app.post("/api/v1/benchmark/run")
def execute_benchmark(req: BenchmarkRequest) -> Dict[str, Any]:
    return run_comprehensive_benchmark(n_trials_per_scenario=req.trials_per_scenario, verbose=False)


@app.post("/api/v1/verify")
def verify_hypothesis_compat(req: ExperimentRunRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    return run_experiment(req, db=db)


@app.get("/api/v1/runs")
def list_runs(runs_dir: str = "experiments/runs") -> List[Dict[str, Any]]:
    if not os.path.exists(runs_dir):
        return []
    runs = []
    for fname in os.listdir(runs_dir):
        if fname.endswith(".json"):
            fpath = os.path.join(runs_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    runs.append({"file": fname, "verdict": data.get("verdict", {})})
            except Exception:
                continue
    return runs


FRONTEND_DIST = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend", "dist")
if os.path.exists(os.path.join(FRONTEND_DIST, "index.html")):
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
else:
    @app.get("/")
    def fallback_root():
        return health()
