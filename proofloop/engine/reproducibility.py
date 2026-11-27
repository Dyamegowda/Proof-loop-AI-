"""
Reproducibility Engine for PROOFLOOP AI.
Captures canonical ExecutionManifests (dataset array fingerprint, exact seed schedule,
model hyperparameters, scaler strategy, and software environment versions) and enables
deterministic one-click replay verification via POST /api/v1/experiments/{id}/replay.
"""

from __future__ import annotations

import importlib.metadata
import platform
import time
from typing import Any, Dict, List, Optional

from proofloop.config import DEFAULT_CONFIG, ProofLoopConfig
from proofloop.core.canonical import array_fingerprint, content_hash
from proofloop.schemas import (
    ExecutionManifest,
    HypothesisType,
    ResearchHypothesis,
    TaskType,
)


def _pkg_version(pkg: str) -> str:
    try:
        return importlib.metadata.version(pkg)
    except Exception:
        return "unknown"


def environment_fingerprint() -> Dict[str, str]:
    """Captures exact runtime and core scientific library versions."""
    return {
        "proofloop": "2.0.0",
        "python": platform.python_version(),
        "platform": platform.system(),
        "numpy": _pkg_version("numpy"),
        "pandas": _pkg_version("pandas"),
        "scipy": _pkg_version("scipy"),
        "scikit_learn": _pkg_version("scikit-learn"),
    }


def build_execution_manifest(
    hypothesis: ResearchHypothesis,
    dataset_metadata: Dict[str, Any],
    config: ProofLoopConfig = DEFAULT_CONFIG,
    challenger_params: Optional[Dict[str, Any]] = None,
    scaler_strategy: str = "standard",
    dataset_flags: Optional[Dict[str, Any]] = None,
) -> ExecutionManifest:
    """Constructs a canonical ExecutionManifest for deterministic replay."""
    flags = dict(dataset_flags or {})
    if "array_fingerprint" in dataset_metadata:
        arr_fp = str(dataset_metadata["array_fingerprint"])
    else:
        arr_fp = str(dataset_metadata.get("sha256", ""))

    return ExecutionManifest(
        code_version="2.0.0",
        array_fingerprint=arr_fp,
        dataset_name=hypothesis.dataset_name,
        task_type=hypothesis.task_type.value,
        baseline_model=hypothesis.baseline_model,
        challenger_model=hypothesis.challenger_model,
        challenger_params=challenger_params or dataset_metadata.get("auto_tuned_params") or (dataset_metadata.get("tree_search_winner") or {}).get("params"),
        scaler_strategy=scaler_strategy,
        seeds=list(config.adversarial_seeds),
        target_metric=hypothesis.target_metric,
        expected_margin=float(hypothesis.expected_margin),
        dataset_flags=flags,
        environment=environment_fingerprint(),
    )


class ReproducibilityEngine:
    """Deterministic experiment re-execution and hash-root verification engine."""

    @staticmethod
    def replay_experiment(exp_rec: Any, orchestrator: Any = None) -> Dict[str, Any]:
        """
        Re-executes an archived experiment cleanly using its recorded ExecutionManifest
        and verifies metric delta parity and cryptographic hash-ledger equivalence.
        """
        from proofloop.agents.orchestrator import ProofLoopOrchestrator

        if orchestrator is None:
            orchestrator = ProofLoopOrchestrator()

        hyp_rec = exp_rec.hypothesis
        ev_rec = exp_rec.evidence
        ver_rec = exp_rec.verification
        cfg = dict(exp_rec.config_json or {})
        extra = dict((ev_rec.extra_json if ev_rec else None) or {})
        manifest_raw = dict(extra.get("execution_manifest") or {})

        if not hyp_rec:
            raise ValueError(f"Experiment '{exp_rec.id}' is missing hypothesis metadata and cannot be replayed.")

        task_str = manifest_raw.get("task_type") or cfg.get("task_type") or "classification"
        try:
            task_enum = TaskType(task_str)
        except ValueError:
            task_enum = TaskType.CLASSIFICATION

        try:
            hyp_type_enum = HypothesisType(hyp_rec.hypothesis_type)
        except ValueError:
            hyp_type_enum = HypothesisType.MODEL_COMPARISON

        # Use the exact challenger model chosen if Tree-Search switched challenger during original run
        resolved_challenger = manifest_raw.get("challenger_model") or hyp_rec.challenger_model
        resolved_baseline = manifest_raw.get("baseline_model") or hyp_rec.baseline_model
        resolved_metric = manifest_raw.get("target_metric") or hyp_rec.target_metric

        replay_hyp = ResearchHypothesis(
            id=hyp_rec.id,
            statement=hyp_rec.statement,
            hypothesis_type=hyp_type_enum,
            task_type=task_enum,
            baseline_model=resolved_baseline,
            challenger_model=resolved_challenger,
            target_metric=resolved_metric,
            dataset_name=hyp_rec.dataset_key,
            expected_margin=float(manifest_raw.get("expected_margin", hyp_rec.expected_margin)),
        )

        flags = dict(manifest_raw.get("dataset_flags") or {})
        inject_leakage = bool(flags.get("inject_leakage", cfg.get("inject_leakage", False)))
        noise_level = float(flags.get("noise_level", cfg.get("noise_level", 0.0)))
        imbalance_ratio = flags.get("imbalance_ratio", cfg.get("imbalance_ratio", None))
        group_leakage = bool(flags.get("group_leakage", cfg.get("group_leakage", False)))
        temporal_leakage = bool(flags.get("temporal_leakage", cfg.get("temporal_leakage", False)))
        drop_columns = flags.get("drop_columns")
        deduplicate = bool(flags.get("deduplicate", False))
        class_weight = flags.get("class_weight")
        pinned_params = manifest_raw.get("challenger_params")
        pinned_scaler = manifest_raw.get("scaler_strategy", "standard")

        # Pull previous remediation note if Iteration >= 2
        remediation_notes = None
        if ev_rec and ev_rec.iterations_history_json:
            for item in ev_rec.iterations_history_json:
                if int(item.get("iteration", 1)) == int(exp_rec.iteration):
                    remediation_notes = item.get("remediation_notes")
                    break

        t0 = time.perf_counter()
        replay_out = orchestrator._run_single_iteration(
            hypothesis=replay_hyp,
            inject_leakage=inject_leakage,
            noise_level=noise_level,
            imbalance_ratio=imbalance_ratio,
            group_leakage=group_leakage,
            temporal_leakage=temporal_leakage,
            drop_columns=drop_columns,
            deduplicate=deduplicate,
            class_weight=class_weight,
            auto_tune=False,
            bayes_opt=False,
            tree_search=False,
            iteration=int(exp_rec.iteration or 1),
            remediation_notes=remediation_notes,
            verbose=False,
            override_params=pinned_params,
            override_scaler=pinned_scaler,
            dataset_flags=flags,
        )
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        replay_verdict = replay_out["verdict"]
        replay_stat = replay_out["statistical_result"]
        replay_manifest = replay_verdict.execution_manifest.model_dump() if replay_verdict.execution_manifest else {}

        # Compare against stored automated ledger root (excluding appended post-hoc human_review blocks)
        stored_ledger: List[Dict[str, Any]] = list(extra.get("hash_ledger") or [])
        auto_blocks = [blk for blk in stored_ledger if blk.get("kind") != "human_review"]
        original_auto_root = auto_blocks[-1]["hash"] if auto_blocks else str(extra.get("hash_chain_root", ""))
        replay_root = replay_verdict.hash_chain_root

        original_delta = float(ver_rec.mean_difference) if ver_rec else 0.0
        replay_delta = float(replay_stat.mean_difference)
        delta_diff = abs(replay_delta - original_delta)

        original_fp = manifest_raw.get("array_fingerprint", "")
        replay_fp = replay_manifest.get("array_fingerprint", "")
        fingerprint_match = bool(original_fp and replay_fp and original_fp == replay_fp)

        exact_delta_match = bool(delta_diff <= 1e-6)
        verdict_match = bool(replay_verdict.verdict.value == exp_rec.verdict)
        exact_root_match = bool(original_auto_root and replay_root and original_auto_root == replay_root)

        if exact_delta_match and exact_root_match and verdict_match:
            status = "EXACT_MATCH"
        elif exact_delta_match and verdict_match:
            status = "METRIC_MATCH_LEDGER_DRIFT"
        else:
            status = "DRIFT_DETECTED"

        current_env = environment_fingerprint()
        stored_env = manifest_raw.get("environment") or current_env
        env_match = (
            stored_env.get("scikit_learn") == current_env.get("scikit_learn")
            and stored_env.get("numpy") == current_env.get("numpy")
        )

        return {
            "experiment_id": exp_rec.id,
            "hypothesis_id": hyp_rec.id,
            "dataset_name": hyp_rec.dataset_key,
            "status": status,
            "exact_delta_match": exact_delta_match,
            "exact_root_match": exact_root_match,
            "fingerprint_match": fingerprint_match,
            "verdict_match": verdict_match,
            "environment_match": env_match,
            "original_verdict": exp_rec.verdict,
            "replay_verdict": replay_verdict.verdict.value,
            "original_score": float(exp_rec.reliability_score),
            "replay_score": float(replay_verdict.evidence_reliability_score),
            "original_delta": round(original_delta, 6),
            "replay_delta": round(replay_delta, 6),
            "delta_diff": round(delta_diff, 8),
            "original_root": original_auto_root,
            "replay_root": replay_root,
            "original_fingerprint": original_fp,
            "replay_fingerprint": replay_fp,
            "manifest": replay_manifest,
            "environment": current_env,
            "replay_duration_ms": duration_ms,
        }
