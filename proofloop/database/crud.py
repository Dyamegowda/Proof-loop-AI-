"""
Persistence helpers for saving and querying PROOFLOOP AI runs across all 10 tables.
"""

import uuid
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session

from .models import (
    ProjectRecord,
    DatasetRecord,
    HypothesisRecord,
    ExperimentRecord,
    ModelResultRecord,
    ChallengeRecord,
    VerificationRecord,
    EvidenceRecord,
    ReportRecord,
    GraphEdgeRecord,
    ResearchMemoryRecord,
    HumanReviewRecord,
)
from proofloop.core.canonical import GENESIS_HASH, evidence_hash, json_safe
from proofloop.engine.memory import ResearchMemoryEngine
from proofloop.engine.knowledge_graph import KnowledgeGraphEngine


def _build_extra_payload(pipeline_out: Dict[str, Any]) -> Dict[str, Any]:
    verdict = pipeline_out["verdict"]
    stat_res = pipeline_out["statistical_result"]
    b_res = pipeline_out["baseline_result"]
    c_res = pipeline_out["challenger_result"]
    tree_search_nodes = pipeline_out.get("tree_search_nodes", [])

    return {
        "sign_flip_p_value": stat_res.sign_flip_p_value,
        "sign_flip_method": stat_res.sign_flip_method,
        "holm_adjusted_p_value": stat_res.holm_adjusted_p_value,
        "cohens_dz": stat_res.cohens_dz,
        "probability_of_superiority": stat_res.probability_of_superiority,
        "sign_consistency": stat_res.sign_consistency,
        "mde_80pct_power": stat_res.mde_80pct_power,
        "achieved_power": stat_res.achieved_power,
        "per_seed_deltas": stat_res.per_seed_deltas,
        "e_value_final": stat_res.e_value_final,
        "e_value_threshold": stat_res.e_value_threshold,
        "e_value_supports_claim": stat_res.e_value_supports_claim,
        "e_value_trajectory": [step.model_dump() for step in stat_res.e_value_trajectory],
        "stop_reason": verdict.stop_reason,
        "hash_chain_root": verdict.hash_chain_root,
        "hash_ledger": verdict.hash_ledger,
        "sub_hypotheses": [sh.model_dump() for sh in verdict.sub_hypotheses],
        "reforms_score": verdict.reforms_score,
        "reforms_total": verdict.reforms_total,
        "reforms_checklist": [r.model_dump() for r in verdict.reforms_checklist],
        "tree_search_nodes": tree_search_nodes,
        "uncertainty": verdict.uncertainty.model_dump() if verdict.uncertainty else None,
        "tribunal": verdict.tribunal.model_dump() if verdict.tribunal else None,
        "execution_manifest": verdict.execution_manifest.model_dump() if verdict.execution_manifest else None,
        "proposed_remediation": pipeline_out.get("proposed_remediation"),
        "model_extras": {
            "baseline": {
                "brier_score": b_res.brier_score,
                "ece": b_res.ece,
                "calibration_bins": [b.model_dump() for b in b_res.calibration_bins],
                "r2_score": b_res.r2_score,
                "rmse": b_res.rmse,
                "mae": b_res.mae,
                "residual_heteroscedasticity_ratio": b_res.residual_heteroscedasticity_ratio,
            },
            "challenger": {
                "brier_score": c_res.brier_score,
                "ece": c_res.ece,
                "calibration_bins": [b.model_dump() for b in c_res.calibration_bins],
                "r2_score": c_res.r2_score,
                "rmse": c_res.rmse,
                "mae": c_res.mae,
                "residual_heteroscedasticity_ratio": c_res.residual_heteroscedasticity_ratio,
            },
        },
    }


def _append_human_ledger_block(
    ev: EvidenceRecord,
    action: str,
    reviewer_name: str,
    reviewer_email: str,
    rationale: str,
    modifications: Optional[Dict[str, Any]] = None,
) -> str:
    """Appends an immutable human governance block onto the SHA-256 evidence hash ledger."""
    extra = dict(ev.extra_json or {})
    ledger: List[Dict[str, Any]] = list(extra.get("hash_ledger") or [])
    prev_hash = ledger[-1]["hash"] if ledger else GENESIS_HASH
    payload = json_safe({
        "action": action,
        "reviewer": reviewer_name,
        "email": reviewer_email,
        "rationale": rationale,
        "modifications": modifications or {},
    })
    digest = evidence_hash("human_review", action, payload, prev_hash)
    ledger.append({
        "seq": len(ledger) + 1,
        "kind": "human_review",
        "label": action,
        "payload": payload,
        "prev_hash": prev_hash,
        "hash": digest,
    })
    extra["hash_ledger"] = ledger
    extra["hash_chain_root"] = digest
    ev.extra_json = extra
    return digest


def persist_pipeline_result(
    db: Session,
    pipeline_out: Dict[str, Any],
    project_id: str = "PROJ-CORE-01",
    inject_leakage: bool = False,
    noise_level: float = 0.0,
    imbalance_ratio: Optional[float] = None,
    group_leakage: bool = False,
    temporal_leakage: bool = False,
    auto_remediate: bool = False,
    review_before_remediate: bool = False,
    auto_tune: bool = False,
    bayes_opt: bool = False,
    tree_search: bool = False
) -> ExperimentRecord:
    """Persists the full output of ProofLoopOrchestrator.run_pipeline() into SQLAlchemy."""
    hyp = pipeline_out["hypothesis"]
    meta = pipeline_out.get("dataset_metadata", {})
    b_res = pipeline_out["baseline_result"]
    c_res = pipeline_out["challenger_result"]
    challenges = pipeline_out["adversarial_tests"]
    stat_res = pipeline_out["statistical_result"]
    verdict = pipeline_out["verdict"]
    trace = pipeline_out.get("agent_trace", [])
    markdown_report = pipeline_out.get("markdown_report", "")
    latex_report = pipeline_out.get("latex_report", "")
    html_report = pipeline_out.get("html_report", "")
    tree_search_nodes = pipeline_out.get("tree_search_nodes", [])
    evidence_path = pipeline_out.get("evidence_path", "")

    proj = db.query(ProjectRecord).filter(ProjectRecord.id == project_id).first()
    if not proj:
        proj = ProjectRecord(id=project_id, name=f"Project {project_id}", description="Research project")
        db.add(proj)
        db.flush()

    hyp_rec = db.query(HypothesisRecord).filter(HypothesisRecord.id == hyp.id).first()
    if not hyp_rec:
        hyp_rec = HypothesisRecord(
            id=hyp.id,
            project_id=proj.id,
            statement=hyp.statement,
            hypothesis_type=hyp.hypothesis_type.value,
            baseline_model=hyp.baseline_model,
            challenger_model=hyp.challenger_model,
            target_metric=hyp.target_metric,
            expected_margin=hyp.expected_margin,
            dataset_key=hyp.dataset_name
        )
        db.add(hyp_rec)
        db.flush()

    ds_rec = DatasetRecord(
        dataset_key=hyp.dataset_name,
        display_name=meta.get("name", hyp.dataset_name),
        task_type=meta.get("task", hyp.task_type.value),
        n_samples=int(meta.get("samples", 0)),
        n_features=int(meta.get("features", 0)),
        has_injected_leakage=bool(inject_leakage),
        injected_noise_level=float(noise_level),
        metadata_json=meta
    )
    db.add(ds_rec)
    db.flush()

    exp_id = f"EXP-{uuid.uuid4().hex[:10].upper()}"
    exp_rec = ExperimentRecord(
        id=exp_id,
        hypothesis_id=hyp_rec.id,
        dataset_id=ds_rec.id,
        iteration=verdict.iteration,
        auto_remediated=(verdict.iteration > 1),
        status="AWAITING_REVIEW" if pipeline_out.get("awaiting_human_review") else "COMPLETED",
        verdict=verdict.verdict.value,
        reliability_score=verdict.evidence_reliability_score,
        reproducibility_fingerprint=verdict.reproducibility_fingerprint,
        recommendation=verdict.recommendation,
        config_json={
            "task_type": hyp.task_type.value,
            "inject_leakage": inject_leakage,
            "noise_level": noise_level,
            "imbalance_ratio": imbalance_ratio,
            "group_leakage": group_leakage,
            "temporal_leakage": temporal_leakage,
            "auto_remediate": auto_remediate,
            "review_before_remediate": review_before_remediate,
            "auto_tune": auto_tune,
            "bayes_opt": bayes_opt,
            "tree_search": tree_search
        }
    )
    db.add(exp_rec)
    db.flush()

    for role, mres in [("baseline", b_res), ("challenger", c_res)]:
        db.add(ModelResultRecord(
            experiment_id=exp_id,
            role=role,
            model_name=mres.model_name,
            seed=mres.seed,
            train_score=mres.train_score,
            test_score=mres.test_score,
            accuracy=mres.accuracy,
            balanced_accuracy=mres.balanced_accuracy,
            precision=mres.precision,
            recall=mres.recall,
            f1_score=mres.f1_score,
            roc_auc=mres.roc_auc,
            confusion_matrix=mres.confusion_matrix,
            fit_time_seconds=mres.fit_time_seconds
        ))

    for ch in challenges:
        db.add(ChallengeRecord(
            experiment_id=exp_id,
            test_name=ch.test_name,
            passed=ch.passed,
            severity=ch.severity,
            failure_reason=ch.failure_reason,
            details_json={"category": ch.category, **ch.details}
        ))

    db.add(VerificationRecord(
        experiment_id=exp_id,
        metric=stat_res.metric,
        baseline_mean=stat_res.baseline_mean,
        challenger_mean=stat_res.challenger_mean,
        mean_difference=stat_res.mean_difference,
        paired_t_statistic=stat_res.paired_t_statistic,
        p_value=stat_res.p_value,
        wilcoxon_statistic=stat_res.wilcoxon_statistic,
        wilcoxon_p_value=stat_res.wilcoxon_p_value,
        is_statistically_significant=stat_res.is_statistically_significant,
        bootstrap_ci_lower=stat_res.bootstrap_ci_lower,
        bootstrap_ci_upper=stat_res.bootstrap_ci_upper,
        ci_crosses_zero=stat_res.ci_crosses_zero,
        cohens_d=stat_res.cohens_d,
        bootstrap_sample_json=stat_res.bootstrap_distribution_sample
    ))

    iter_summaries = []
    for it in pipeline_out.get("iterations_history", []):
        iter_summaries.append({
            "iteration": it["iteration"],
            "verdict": it["verdict"].verdict.value,
            "reliability_score": it["verdict"].evidence_reliability_score,
            "remediation_notes": it["verdict"].remediation_notes,
            "mean_difference": it["statistical_result"].mean_difference,
            "passed_attacks": sum(1 for a in it["adversarial_tests"] if a.passed),
            "total_attacks": len(it["adversarial_tests"]),
            "fingerprint": it["verdict"].reproducibility_fingerprint
        })

    extra_payload = _build_extra_payload(pipeline_out)

    db.add(EvidenceRecord(
        experiment_id=exp_id,
        agent_trace_json=[step.model_dump() for step in trace],
        score_audit_json=[item.model_dump() for item in verdict.score_audit],
        key_findings_json=verdict.key_findings,
        adversarial_failures_json=verdict.adversarial_failures,
        iterations_history_json=iter_summaries,
        extra_json=extra_payload,
        artifact_file_path=evidence_path
    ))

    db.add(ReportRecord(
        experiment_id=exp_id,
        title=f"Verification Report: {hyp.id}",
        markdown_content=markdown_report,
        latex_content=latex_report,
        html_content=html_report
    ))

    db.flush()
    ResearchMemoryEngine.record_experiment_memory(db, exp_rec, pipeline_out)
    KnowledgeGraphEngine.sync_experiment_to_graph(db, exp_rec)

    db.commit()
    db.refresh(exp_rec)
    return exp_rec


def record_human_decision(
    db: Session,
    exp_rec: ExperimentRecord,
    action: str,
    reviewer_name: str,
    reviewer_email: str,
    rationale: str = "",
    modifications: Optional[Dict[str, Any]] = None,
) -> ExperimentRecord:
    """Records a publisher sign-off/override or skip decision and seals it into the SHA-256 hash ledger."""
    ledger_hash = ""
    if exp_rec.evidence is not None:
        ledger_hash = _append_human_ledger_block(
            exp_rec.evidence,
            action=action,
            reviewer_name=reviewer_name,
            reviewer_email=reviewer_email,
            rationale=rationale,
            modifications=modifications,
        )
        if action in ("INTERVENE_SKIPPED", "ENDORSED", "REJECTED", "NEEDS_REVISION") and exp_rec.status == "AWAITING_REVIEW":
            exp_rec.status = "COMPLETED"
            extra = dict(exp_rec.evidence.extra_json or {})
            extra["proposed_remediation"] = None
            exp_rec.evidence.extra_json = extra

    db.add(HumanReviewRecord(
        experiment_id=exp_rec.id,
        reviewer_name=reviewer_name,
        reviewer_email=reviewer_email,
        action=action,
        rationale=rationale,
        modifications_json=modifications or {},
        ledger_hash=ledger_hash,
    ))
    db.flush()
    KnowledgeGraphEngine.sync_experiment_to_graph(db, exp_rec)
    db.commit()
    db.refresh(exp_rec)
    return exp_rec


def apply_human_intervention_update(
    db: Session,
    exp_rec: ExperimentRecord,
    iter2_out: Dict[str, Any],
    reviewer_name: str,
    reviewer_email: str,
    rationale: str = "",
    modifications: Optional[Dict[str, Any]] = None,
) -> ExperimentRecord:
    """Transitions a paused AWAITING_REVIEW experiment to Iteration 2 after publisher approval."""
    hyp = iter2_out["hypothesis"]
    b_res = iter2_out["baseline_result"]
    c_res = iter2_out["challenger_result"]
    challenges = iter2_out["adversarial_tests"]
    stat_res = iter2_out["statistical_result"]
    verdict = iter2_out["verdict"]
    trace = iter2_out.get("agent_trace", [])

    exp_rec.iteration = verdict.iteration
    exp_rec.auto_remediated = True
    exp_rec.status = "COMPLETED"
    exp_rec.verdict = verdict.verdict.value
    exp_rec.reliability_score = verdict.evidence_reliability_score
    exp_rec.reproducibility_fingerprint = verdict.reproducibility_fingerprint
    exp_rec.recommendation = verdict.recommendation

    # Replace single-iteration model_results & challenges cleanly with Iteration 2 results
    db.query(ModelResultRecord).filter(ModelResultRecord.experiment_id == exp_rec.id).delete()
    for role, mres in [("baseline", b_res), ("challenger", c_res)]:
        db.add(ModelResultRecord(
            experiment_id=exp_rec.id,
            role=role,
            model_name=mres.model_name,
            seed=mres.seed,
            train_score=mres.train_score,
            test_score=mres.test_score,
            accuracy=mres.accuracy,
            balanced_accuracy=mres.balanced_accuracy,
            precision=mres.precision,
            recall=mres.recall,
            f1_score=mres.f1_score,
            roc_auc=mres.roc_auc,
            confusion_matrix=mres.confusion_matrix,
            fit_time_seconds=mres.fit_time_seconds,
        ))

    db.query(ChallengeRecord).filter(ChallengeRecord.experiment_id == exp_rec.id).delete()
    for ch in challenges:
        db.add(ChallengeRecord(
            experiment_id=exp_rec.id,
            test_name=ch.test_name,
            passed=ch.passed,
            severity=ch.severity,
            failure_reason=ch.failure_reason,
            details_json={"category": ch.category, **ch.details},
        ))

    if exp_rec.verification:
        ver = exp_rec.verification
        ver.metric = stat_res.metric
        ver.baseline_mean = stat_res.baseline_mean
        ver.challenger_mean = stat_res.challenger_mean
        ver.mean_difference = stat_res.mean_difference
        ver.paired_t_statistic = stat_res.paired_t_statistic
        ver.p_value = stat_res.p_value
        ver.wilcoxon_statistic = stat_res.wilcoxon_statistic
        ver.wilcoxon_p_value = stat_res.wilcoxon_p_value
        ver.is_statistically_significant = stat_res.is_statistically_significant
        ver.bootstrap_ci_lower = stat_res.bootstrap_ci_lower
        ver.bootstrap_ci_upper = stat_res.bootstrap_ci_upper
        ver.ci_crosses_zero = stat_res.ci_crosses_zero
        ver.cohens_d = stat_res.cohens_d
        ver.bootstrap_sample_json = stat_res.bootstrap_distribution_sample

    if exp_rec.evidence:
        ev = exp_rec.evidence
        hist = list(ev.iterations_history_json or [])
        hist.append({
            "iteration": verdict.iteration,
            "verdict": verdict.verdict.value,
            "reliability_score": verdict.evidence_reliability_score,
            "remediation_notes": verdict.remediation_notes,
            "mean_difference": stat_res.mean_difference,
            "passed_attacks": sum(1 for a in challenges if a.passed),
            "total_attacks": len(challenges),
            "fingerprint": verdict.reproducibility_fingerprint,
        })
        ev.iterations_history_json = hist
        ev.agent_trace_json = [step.model_dump() for step in trace]
        ev.score_audit_json = [item.model_dump() for item in verdict.score_audit]
        ev.key_findings_json = verdict.key_findings
        ev.adversarial_failures_json = verdict.adversarial_failures
        ev.artifact_file_path = iter2_out.get("evidence_path", ev.artifact_file_path)
        new_extra = _build_extra_payload(iter2_out)
        new_extra["proposed_remediation"] = None
        ev.extra_json = new_extra

        ledger_hash = _append_human_ledger_block(
            ev,
            action="INTERVENE_APPROVED",
            reviewer_name=reviewer_name,
            reviewer_email=reviewer_email,
            rationale=rationale,
            modifications=modifications,
        )
    else:
        ledger_hash = ""

    if exp_rec.report:
        exp_rec.report.markdown_content = iter2_out.get("markdown_report", "")
        exp_rec.report.latex_content = iter2_out.get("latex_report", "")
        exp_rec.report.html_content = iter2_out.get("html_report", "")

    db.add(HumanReviewRecord(
        experiment_id=exp_rec.id,
        reviewer_name=reviewer_name,
        reviewer_email=reviewer_email,
        action="INTERVENE_APPROVED",
        rationale=rationale,
        modifications_json=modifications or {},
        ledger_hash=ledger_hash,
    ))
    db.flush()
    ResearchMemoryEngine.record_experiment_memory(db, exp_rec, iter2_out)
    KnowledgeGraphEngine.sync_experiment_to_graph(db, exp_rec)
    db.commit()
    db.refresh(exp_rec)
    return exp_rec


def delete_experiment_cascade(db: Session, exp_rec: ExperimentRecord) -> None:
    """Safely removes dependent ResearchMemory and KnowledgeGraph edges before deleting experiment."""
    db.query(ResearchMemoryRecord).filter(ResearchMemoryRecord.experiment_id == exp_rec.id).delete()
    db.query(GraphEdgeRecord).filter(GraphEdgeRecord.experiment_id == exp_rec.id).delete()
    db.delete(exp_rec)
    db.commit()


def serialize_experiment_detail(exp: ExperimentRecord) -> Dict[str, Any]:
    """Converts an ExperimentRecord and all related rows into a complete API payload."""
    hyp = exp.hypothesis
    ds = exp.dataset
    ver = exp.verification
    ev = exp.evidence
    rep = exp.report
    extra = (ev.extra_json if ev and ev.extra_json else {}) or {}
    model_extras = extra.get("model_extras", {})

    return {
        "experiment_id": exp.id,
        "created_at": exp.created_at.isoformat() if exp.created_at else None,
        "iteration": exp.iteration,
        "auto_remediated": exp.auto_remediated,
        "status": exp.status or "COMPLETED",
        "proposed_remediation": extra.get("proposed_remediation"),
        "human_reviews": [
            {
                "id": hr.id,
                "action": hr.action,
                "reviewer_name": hr.reviewer_name,
                "reviewer_email": hr.reviewer_email,
                "rationale": hr.rationale,
                "modifications": hr.modifications_json,
                "ledger_hash": hr.ledger_hash,
                "created_at": hr.created_at.isoformat() if hr.created_at else None,
            }
            for hr in (exp.human_reviews or [])
        ],
        "config": exp.config_json,
        "hypothesis": {
            "id": hyp.id,
            "project_id": hyp.project_id,
            "statement": hyp.statement,
            "task_type": (exp.config_json or {}).get("task_type", ds.task_type if ds else "classification"),
            "baseline_model": hyp.baseline_model,
            "challenger_model": hyp.challenger_model,
            "target_metric": hyp.target_metric,
            "expected_margin": hyp.expected_margin,
            "dataset_name": hyp.dataset_key
        } if hyp else {},
        "dataset": {
            "key": ds.dataset_key,
            "display_name": ds.display_name,
            "task_type": ds.task_type,
            "samples": ds.n_samples,
            "features": ds.n_features,
            "has_injected_leakage": ds.has_injected_leakage,
            "injected_noise_level": ds.injected_noise_level,
            "metadata": ds.metadata_json
        } if ds else {},
        "model_results": [
            {
                "role": mr.role,
                "model_name": mr.model_name,
                "seed": mr.seed,
                "train_score": mr.train_score,
                "test_score": mr.test_score,
                "accuracy": mr.accuracy,
                "balanced_accuracy": mr.balanced_accuracy,
                "precision": mr.precision,
                "recall": mr.recall,
                "f1_score": mr.f1_score,
                "roc_auc": mr.roc_auc,
                "confusion_matrix": mr.confusion_matrix,
                "fit_time_seconds": mr.fit_time_seconds,
                **(model_extras.get(mr.role, {}))
            }
            for mr in exp.model_results
        ],
        "adversarial_tests": [
            {
                "test_name": ch.test_name,
                "category": (ch.details_json or {}).get("category", "ADVERSARIAL"),
                "passed": ch.passed,
                "severity": ch.severity,
                "failure_reason": ch.failure_reason,
                "details": ch.details_json
            }
            for ch in exp.challenges
        ],
        "statistical_verification": {
            "metric": ver.metric,
            "baseline_mean": ver.baseline_mean,
            "challenger_mean": ver.challenger_mean,
            "mean_difference": ver.mean_difference,
            "paired_t_statistic": ver.paired_t_statistic,
            "p_value": ver.p_value,
            "wilcoxon_statistic": ver.wilcoxon_statistic,
            "wilcoxon_p_value": ver.wilcoxon_p_value,
            "is_statistically_significant": ver.is_statistically_significant,
            "bootstrap_ci_lower": ver.bootstrap_ci_lower,
            "bootstrap_ci_upper": ver.bootstrap_ci_upper,
            "ci_crosses_zero": ver.ci_crosses_zero,
            "cohens_d": ver.cohens_d,
            "bootstrap_distribution_sample": ver.bootstrap_sample_json,
            "sign_flip_p_value": extra.get("sign_flip_p_value"),
            "sign_flip_method": extra.get("sign_flip_method", "exact"),
            "holm_adjusted_p_value": extra.get("holm_adjusted_p_value"),
            "cohens_dz": extra.get("cohens_dz", 0.0),
            "probability_of_superiority": extra.get("probability_of_superiority", 0.5),
            "sign_consistency": extra.get("sign_consistency", 0.0),
            "mde_80pct_power": extra.get("mde_80pct_power"),
            "achieved_power": extra.get("achieved_power", 0.0),
            "per_seed_deltas": extra.get("per_seed_deltas", []),
            "e_value_final": extra.get("e_value_final", 1.0),
            "e_value_threshold": extra.get("e_value_threshold", 20.0),
            "e_value_supports_claim": extra.get("e_value_supports_claim", False),
            "e_value_trajectory": extra.get("e_value_trajectory", []),
        } if ver else {},
        "verdict": {
            "verdict": exp.verdict,
            "evidence_reliability_score": exp.reliability_score,
            "reproducibility_fingerprint": exp.reproducibility_fingerprint,
            "recommendation": exp.recommendation,
            "stop_reason": extra.get("stop_reason", ""),
            "hash_chain_root": extra.get("hash_chain_root", ""),
            "hash_ledger": extra.get("hash_ledger", []),
            "score_audit": ev.score_audit_json if ev else [],
            "key_findings": ev.key_findings_json if ev else [],
            "adversarial_failures": ev.adversarial_failures_json if ev else [],
            "sub_hypotheses": extra.get("sub_hypotheses", []),
            "reforms_score": extra.get("reforms_score", 0),
            "reforms_total": extra.get("reforms_total", 32),
            "reforms_checklist": extra.get("reforms_checklist", []),
            "uncertainty": extra.get("uncertainty"),
            "tribunal": extra.get("tribunal"),
            "execution_manifest": extra.get("execution_manifest"),
        },
        "evidence": {
            "agent_trace": ev.agent_trace_json if ev else [],
            "iterations_history": ev.iterations_history_json if ev else [],
            "tree_search_nodes": extra.get("tree_search_nodes", []),
            "artifact_file_path": ev.artifact_file_path if ev else ""
        },
        "report_markdown": rep.markdown_content if rep else "",
        "report_latex": rep.latex_content if rep else "",
        "report_html": rep.html_content if rep else ""
    }
