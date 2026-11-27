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

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from contextlib import asynccontextmanager
from typing import Dict, Any, List, Optional, Tuple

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

# Per-process cryptographic secret fallback if PROOFLOOP_SESSION_SECRET is not set
_SESSION_SECRET: bytes = (
    os.environ.get("PROOFLOOP_SESSION_SECRET") or secrets.token_urlsafe(32)
).encode("utf-8")
_SESSION_TTL_SECONDS = int(os.environ.get("PROOFLOOP_SESSION_TTL", "86400"))


# ------------------------------------------------------------------
# Cryptographic Session Token & Access Helpers
# ------------------------------------------------------------------

def _sign_session_token(user_id: int, project_id: str) -> str:
    """Issues an HMAC-SHA256 signed, nonce-backed, time-bounded session token."""
    now = int(time.time())
    payload = {
        "uid": int(user_id),
        "pid": str(project_id),
        "iat": now,
        "exp": now + _SESSION_TTL_SECONDS,
        "jti": secrets.token_hex(12),
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    b64_payload = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = hmac.new(_SESSION_SECRET, b64_payload.encode("ascii"), hashlib.sha256).digest()
    b64_sig = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return f"{b64_payload}.{b64_sig}"


def _verify_session_token(token: str) -> Dict[str, Any]:
    """Verifies HMAC signature (constant-time) and expiration of a Bearer session token."""
    parts = token.split(".")
    if len(parts) != 2:
        raise HTTPException(status_code=401, detail="Malformed session token.")
    b64_payload, b64_sig = parts
    expected_sig = hmac.new(_SESSION_SECRET, b64_payload.encode("ascii"), hashlib.sha256).digest()
    expected_b64 = base64.urlsafe_b64encode(expected_sig).decode("ascii").rstrip("=")
    if not hmac.compare_digest(b64_sig, expected_b64):
        raise HTTPException(status_code=401, detail="Invalid session token signature.")
    try:
        padded = b64_payload + "=" * (-len(b64_payload) % 4)
        claims = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except Exception:
        raise HTTPException(status_code=401, detail="Corrupted session token payload.")
    if int(claims.get("exp", 0)) < int(time.time()):
        raise HTTPException(status_code=401, detail="Session token has expired.")
    return claims


def _resolve_auth_context(request: Optional[Request], db: Optional[Session] = None) -> Tuple[Optional[int], Optional[str]]:
    """
    Extracts verified (user_id, project_id) strictly from a signed Authorization: Bearer token.
    Never trusts unsigned client-supplied user/project headers.
    """
    if request is None:
        return None, None
    auth_hdr = request.headers.get("authorization") or ""
    if not auth_hdr.strip():
        return None, None
    if not auth_hdr.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Authorization header must use Bearer token scheme.")
    token = auth_hdr[7:].strip()
    if not token:
        raise HTTPException(status_code=401, detail="Missing Bearer token.")
    claims = _verify_session_token(token)
    uid = int(claims["uid"])
    pid = str(claims.get("pid") or "") or None
    if db is not None and pid is None:
        proj = db.query(ProjectRecord).filter(ProjectRecord.owner_id == uid).first()
        pid = proj.id if proj else None
    return uid, pid


def _get_publisher_project_id(request: Request) -> Optional[str]:
    """Returns verified project_id from Bearer token if authenticated."""
    _, pid = _resolve_auth_context(request)
    return pid


def _get_publisher_user_id(request: Request, db: Optional[Session] = None) -> Optional[int]:
    """Returns verified user_id from Bearer token if authenticated."""
    uid, _ = _resolve_auth_context(request, db)
    return uid


def _get_user_project_ids(
    db: Session,
    project_id: Optional[str],
    user_id: Optional[int] = None,
) -> List[str]:
    """Returns list of project ids owned by the authenticated user."""
    if user_id is not None:
        user_projects = db.query(ProjectRecord.id).filter(ProjectRecord.owner_id == user_id).all()
        ids = [p[0] for p in user_projects]
        if ids:
            return ids
    if not project_id:
        return []
    proj = db.query(ProjectRecord).filter(ProjectRecord.id == project_id).first()
    if not proj or not proj.owner_id:
        return [project_id]
    user_projects = db.query(ProjectRecord.id).filter(ProjectRecord.owner_id == proj.owner_id).all()
    return [p[0] for p in user_projects]


def _provision_publisher_session(
    db: Session,
    email: str,
    full_name: str,
    organization: str = "Google Workspace",
    auth_provider: str = "google",
    avatar_url: str = "",
) -> Dict[str, Any]:
    """Finds or creates a UserRecord and dedicated ProjectRecord and returns a signed HMAC session token."""
    email_norm = email.strip().lower()
    if "@" not in email_norm:
        raise HTTPException(status_code=400, detail="Please provide a valid email address.")

    clean_name = (full_name or email_norm.split("@")[0]).strip()
    org_name = (organization or "Google Account").strip()
    role_str = f"Google · {org_name}" if auth_provider == "google" else f"Researcher · {org_name}"

    user = db.query(UserRecord).filter(UserRecord.email == email_norm).first()
    if not user:
        base_uname = "".join(ch for ch in email_norm.split("@")[0] if ch.isalnum() or ch in ("_", "-"))[:40] or "researcher"
        uname = base_uname
        if db.query(UserRecord).filter(UserRecord.username == uname).first():
            uname = f"{base_uname}_{secrets.token_hex(2)}"
        user = UserRecord(
            username=uname,
            full_name=clean_name,
            email=email_norm,
            role=role_str[:64],
        )
        db.add(user)
        db.commit()
        db.refresh(user)
    else:
        user.full_name = clean_name
        user.role = role_str[:64]
        db.commit()
        db.refresh(user)

    proj = db.query(ProjectRecord).filter(ProjectRecord.owner_id == user.id).first()
    if not proj:
        proj_id = f"PUB-{hashlib.sha1(email_norm.encode('utf-8')).hexdigest()[:6].upper()}"
        existing = db.query(ProjectRecord).filter(ProjectRecord.id == proj_id).first()
        if existing:
            if not existing.owner_id:
                existing.owner_id = user.id
                db.commit()
            proj = existing
        else:
            proj = ProjectRecord(
                id=proj_id,
                name=f"{clean_name} Workspace",
                description=f"Isolated research workspace owned by {clean_name} ({email_norm}).",
                owner_id=user.id,
            )
            db.add(proj)
            db.commit()
            db.refresh(proj)

    token = _sign_session_token(user.id, proj.id)
    return {
        "user_id": user.id,
        "username": user.username,
        "full_name": user.full_name,
        "email": user.email,
        "organization": org_name,
        "role": user.role,
        "avatar_url": avatar_url,
        "auth_provider": auth_provider,
        "default_project_id": proj.id,
        "session_token": token,
    }


def _assert_experiment_access(db: Session, request: Request, exp: ExperimentRecord) -> None:
    """Ensures an authenticated user can only access or modify experiments in their own projects."""
    user_id = _get_publisher_user_id(request, db)
    pub_project = _get_publisher_project_id(request)
    if not user_id and not pub_project:
        return
    project_ids = _get_user_project_ids(db, pub_project, user_id=user_id)
    exp_proj = exp.hypothesis.project_id if exp.hypothesis else None
    if project_ids and exp_proj not in project_ids:
        raise HTTPException(status_code=404, detail="Experiment not found")


# ------------------------------------------------------------------
# Request Schemas
# ------------------------------------------------------------------

class ProjectCreate(BaseModel):
    name: str
    description: str = ""


class GoogleLoginRequest(BaseModel):
    credential: Optional[str] = None
    email: Optional[str] = None
    full_name: Optional[str] = None
    avatar_url: Optional[str] = ""
    client_id: Optional[str] = None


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


@app.get("/api/v1/auth/config")
def get_auth_config() -> Dict[str, Any]:
    """Returns Google OAuth client configuration if set in the environment."""
    return {
        "google_client_id": os.environ.get("GOOGLE_CLIENT_ID", "").strip(),
    }


@app.post("/api/v1/auth/google")
def google_login(req: GoogleLoginRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Authenticates via Google Identity Services JWT credential or local dev Google profile."""
    configured_cid = os.environ.get("GOOGLE_CLIENT_ID", "").strip()

    if req.credential:
        if not configured_cid:
            raise HTTPException(
                status_code=503,
                detail="Server GOOGLE_CLIENT_ID must be configured to verify Google OAuth tokens.",
            )
        import httpx
        try:
            resp = httpx.get(
                "https://oauth2.googleapis.com/tokeninfo",
                params={"id_token": req.credential},
                timeout=10.0,
            )
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Failed to contact Google verification service: {e}")

        if resp.status_code != 200:
            raise HTTPException(status_code=401, detail="Invalid or expired Google Sign-In token.")

        claims = resp.json()
        if claims.get("aud") != configured_cid:
            raise HTTPException(status_code=401, detail="Google token audience mismatch.")
        if str(claims.get("email_verified", "false")).lower() != "true":
            raise HTTPException(status_code=401, detail="Google account email is not verified.")

        email = str(claims.get("email") or "").strip().lower()
        full_name = str(claims.get("name") or claims.get("given_name") or email.split("@")[0]).strip()
        avatar_url = str(claims.get("picture") or "").strip()
        hd = str(claims.get("hd") or "").strip()
        return _provision_publisher_session(
            db=db,
            email=email,
            full_name=full_name,
            organization=hd or "Google Account",
            auth_provider="google",
            avatar_url=avatar_url,
        )

    # Local dev/test fallback only when server GOOGLE_CLIENT_ID is unset and dev auth is allowed
    if configured_cid or os.environ.get("PROOFLOOP_ALLOW_DEV_AUTH", "true").lower() == "false":
        raise HTTPException(status_code=401, detail="Verified Google OAuth credential token is required.")

    if not req.email or "@" not in req.email:
        raise HTTPException(status_code=400, detail="Please enter a valid Google email address.")

    email_norm = req.email.strip().lower()
    domain = email_norm.split("@")[-1]
    org = "Google Account" if domain in ("gmail.com", "googlemail.com") else domain
    return _provision_publisher_session(
        db=db,
        email=email_norm,
        full_name=(req.full_name or email_norm.split("@")[0]).strip(),
        organization=org,
        auth_provider="google",
        avatar_url=req.avatar_url or "",
    )


@app.get("/api/v1/dashboard")
def get_dashboard(request: Request, db: Session = Depends(get_db)) -> Dict[str, Any]:
    user_id = _get_publisher_user_id(request, db)
    pub_project = _get_publisher_project_id(request)
    project_ids = _get_user_project_ids(db, pub_project, user_id=user_id) if (pub_project or user_id) else []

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
    user_id = _get_publisher_user_id(request, db)
    pub_project = _get_publisher_project_id(request)
    project_ids = _get_user_project_ids(db, pub_project, user_id=user_id) if (pub_project or user_id) else []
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
def create_project(req: ProjectCreate, request: Request, db: Session = Depends(get_db)):
    user_id = _get_publisher_user_id(request, db)
    proj_id = f"PROJ-{os.urandom(3).hex().upper()}"
    proj = ProjectRecord(id=proj_id, name=req.name, description=req.description, owner_id=user_id)
    db.add(proj)
    db.commit()
    db.refresh(proj)
    return {"id": proj.id, "name": proj.name, "description": proj.description}


# ------------------------------------------------------------------
# Dataset Laboratory Endpoints
# ------------------------------------------------------------------

@app.get("/api/v1/datasets")
def list_datasets(request: Request, db: Session = Depends(get_db)):
    user_id = _get_publisher_user_id(request, db)
    return {"datasets": DatasetManager.list_available_datasets(user_id=user_id)}


@app.get("/api/v1/datasets/{dataset_id}/inspect")
def inspect_dataset(
    dataset_id: str,
    request: Request,
    leakage: bool = False,
    noise_level: float = 0.0,
    imbalance_ratio: Optional[float] = None,
    db: Session = Depends(get_db),
):
    user_id = _get_publisher_user_id(request, db)
    try:
        return DatasetManager.inspect_dataset(
            dataset_id,
            leakage=leakage,
            noise_level=noise_level,
            imbalance_ratio=imbalance_ratio,
            user_id=user_id,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/datasets/upload")
async def upload_csv_dataset(request: Request, file: UploadFile = File(...), db: Session = Depends(get_db)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")
    user_id = _get_publisher_user_id(request, db)
    safe_name = os.path.basename(file.filename).replace(" ", "_")
    if user_id is not None:
        target_dir = DatasetManager.get_user_csv_dir(user_id)
        dataset_id = f"csv:u{int(user_id)}:{safe_name}"
    else:
        target_dir = CUSTOM_DATASETS_DIR
        dataset_id = f"csv:{safe_name}"

    os.makedirs(target_dir, exist_ok=True)
    dest_path = os.path.join(target_dir, safe_name)
    content = await file.read()
    with open(dest_path, "wb") as f:
        f.write(content)
    try:
        info = DatasetManager.inspect_dataset(dataset_id, user_id=user_id)
        return {"dataset_id": dataset_id, "filename": safe_name, "inspection": info}
    except Exception as e:
        if os.path.exists(dest_path):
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
def run_experiment(req: ExperimentRunRequest, request: Request, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Executes the full 7-agent ASVL pipeline, saves to DB, and returns full audit trail."""
    user_id = _get_publisher_user_id(request, db)
    pub_project = _get_publisher_project_id(request)
    project_ids = _get_user_project_ids(db, pub_project, user_id=user_id) if (pub_project or user_id) else []

    csv_owner = DatasetManager.parse_user_csv_owner(req.dataset_name)
    if csv_owner is not None and user_id is not None and int(csv_owner) != int(user_id):
        raise HTTPException(status_code=403, detail="Access denied: dataset belongs to another account.")

    effective_project_id = req.project_id
    if project_ids and effective_project_id not in project_ids:
        effective_project_id = project_ids[0]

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
            project_id=effective_project_id,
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
    user_id = _get_publisher_user_id(request, db)
    pub_project = _get_publisher_project_id(request)
    project_ids = _get_user_project_ids(db, pub_project, user_id=user_id) if (pub_project or user_id) else []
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
def get_experiment(experiment_id: str, request: Request, db: Session = Depends(get_db)) -> Dict[str, Any]:
    exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")
    _assert_experiment_access(db, request, exp)
    return serialize_experiment_detail(exp)


@app.delete("/api/v1/experiments/{experiment_id}")
def delete_experiment(experiment_id: str, request: Request, db: Session = Depends(get_db)):
    exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")
    _assert_experiment_access(db, request, exp)
    delete_experiment_cascade(db, exp)
    return {"deleted": experiment_id}


# ------------------------------------------------------------------
# Adaptive Experiment Intelligence, Research Memory, Knowledge Graph,
# Reproducibility Replay & Human Researcher Control Endpoints
# ------------------------------------------------------------------

@app.post("/api/v1/adaptive/recommend")
def recommend_next_experiment(req: AdaptiveRecommendRequest, request: Request, db: Session = Depends(get_db)) -> Dict[str, Any]:
    user_id = _get_publisher_user_id(request, db)
    pub_project = _get_publisher_project_id(request)
    project_ids = _get_user_project_ids(db, pub_project, user_id=user_id) if (pub_project or user_id) else []
    return ResearchMemoryEngine.recommend_next_experiment(
        db=db,
        dataset_id=req.dataset_id,
        preferred_metric=req.preferred_metric,
        project_ids=project_ids or None,
    )


@app.get("/api/v1/memory/{dataset_id}")
def get_research_memory(dataset_id: str, request: Request, db: Session = Depends(get_db)) -> Dict[str, Any]:
    user_id = _get_publisher_user_id(request, db)
    pub_project = _get_publisher_project_id(request)
    project_ids = _get_user_project_ids(db, pub_project, user_id=user_id) if (pub_project or user_id) else []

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
    user_id = _get_publisher_user_id(request, db) if request else None
    pub_project = _get_publisher_project_id(request) if request else None
    project_ids = _get_user_project_ids(db, pub_project, user_id=user_id) if (pub_project or user_id) else []
    return KnowledgeGraphEngine.query_knowledge_graph(db=db, dataset_id=dataset_id, project_ids=project_ids or None)


@app.post("/api/v1/experiments/{experiment_id}/replay")
def replay_experiment_endpoint(experiment_id: str, request: Request, db: Session = Depends(get_db)) -> Dict[str, Any]:
    exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")
    _assert_experiment_access(db, request, exp)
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
    request: Request,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")
    _assert_experiment_access(db, request, exp)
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
    request: Request,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
    if not exp or not exp.hypothesis:
        raise HTTPException(status_code=404, detail="Experiment not found")
    _assert_experiment_access(db, request, exp)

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
def export_markdown_report(experiment_id: str, request: Request, db: Session = Depends(get_db)):
    exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
    if not exp or not exp.report:
        raise HTTPException(status_code=404, detail="Report not found")
    _assert_experiment_access(db, request, exp)
    return exp.report.markdown_content


@app.get("/api/v1/reports/{experiment_id}/latex", response_class=PlainTextResponse)
def export_latex_report(experiment_id: str, request: Request, db: Session = Depends(get_db)):
    exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
    if not exp or not exp.report:
        raise HTTPException(status_code=404, detail="Report not found")
    _assert_experiment_access(db, request, exp)
    return exp.report.latex_content or ""


@app.get("/api/v1/reports/{experiment_id}/html", response_class=HTMLResponse)
def export_html_report(experiment_id: str, request: Request, db: Session = Depends(get_db)):
    exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == experiment_id).first()
    if not exp or not exp.report:
        raise HTTPException(status_code=404, detail="Report not found")
    _assert_experiment_access(db, request, exp)
    return exp.report.html_content or ""


# ------------------------------------------------------------------
# Benchmark & Legacy Endpoints
# ------------------------------------------------------------------

@app.post("/api/v1/benchmark/run")
def execute_benchmark(req: BenchmarkRequest) -> Dict[str, Any]:
    return run_comprehensive_benchmark(n_trials_per_scenario=req.trials_per_scenario, verbose=False)


@app.post("/api/v1/verify")
def verify_hypothesis_compat(req: ExperimentRunRequest, request: Request, db: Session = Depends(get_db)) -> Dict[str, Any]:
    return run_experiment(req, request=request, db=db)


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
