"""
Agent 7: Orchestrator Agent.
Coordinates all 7 research agents, executes the Adversarial Self-Verification Loop (ASVL),
Progressive Experiment Tree-Search, 18-vector Adversarial/Quality/Causal Battery,
Sequential E-Values, REFORMS 32-Point Audit, and Autonomous Remediation Loops.
"""

import time
from typing import Dict, Any, Optional, List

from proofloop.schemas import (
    ResearchHypothesis,
    AgentStepLog,
    TaskType,
    TreeSearchNode,
    VerdictStatus
)
from proofloop.config import ProofLoopConfig, DEFAULT_CONFIG
from proofloop.agents.experiment_agent import ExperimentAgent
from proofloop.agents.execution_agent import ExecutionAgent
from proofloop.agents.adversarial_agent import AdversarialAgent
from proofloop.agents.verification_agent import VerificationAgent
from proofloop.agents.evidence_agent import EvidenceAgent
from proofloop.engine.reporter import ResearchReporter
from proofloop.engine.uncertainty import UncertaintyEngine
from proofloop.engine.memory import ResearchMemoryEngine


class ProofLoopOrchestrator:
    """Central Coordinator for PROOFLOOP AI."""

    def __init__(self, config: ProofLoopConfig = DEFAULT_CONFIG):
        self.config = config
        self.adversarial_agent = AdversarialAgent(config=config)
        self.verification_agent = VerificationAgent(config=config)
        self.uncertainty_engine = UncertaintyEngine(config=config)

    def _run_single_iteration(
        self,
        hypothesis: ResearchHypothesis,
        inject_leakage: bool,
        noise_level: float,
        imbalance_ratio: Optional[float],
        group_leakage: bool,
        temporal_leakage: bool,
        drop_columns: Optional[List[str]],
        deduplicate: bool,
        class_weight: Optional[str],
        auto_tune: bool,
        bayes_opt: bool,
        tree_search: bool,
        iteration: int,
        remediation_notes: Optional[str],
        verbose: bool,
        override_params: Optional[Dict[str, Any]] = None,
        override_scaler: Optional[str] = None,
        dataset_flags: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        agent_trace: List[AgentStepLog] = []

        # Step 1: Hypothesis Agent
        t0 = time.perf_counter()
        agent_trace.append(AgentStepLog(
            agent_name="01. Hypothesis Agent",
            step_order=1,
            action="Formalize Research Claim",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            summary=f"Formalized claim '{hypothesis.id}' ({hypothesis.task_type.value}) comparing {hypothesis.challenger_model} vs {hypothesis.baseline_model} on {hypothesis.dataset_name}.",
            details=hypothesis.model_dump()
        ))

        # Step 2: Experiment Agent loads dataset + aligns task type + optional GP Bayesian Tuning / CV search / Tree Search
        t0 = time.perf_counter()
        X, y, meta = ExperimentAgent.prepare_dataset(
            hypothesis,
            inject_leakage=inject_leakage,
            noise_level=noise_level,
            imbalance_ratio=imbalance_ratio,
            group_leakage=group_leakage,
            temporal_leakage=temporal_leakage,
            drop_columns=drop_columns,
            deduplicate=deduplicate
        )
        # Auto-sync task_type if dataset specifies regression or time_series
        ds_task = meta.get("task", "classification")
        if ds_task in ("regression", "time_series"):
            hypothesis.task_type = TaskType(ds_task)
            if hypothesis.target_metric in ("accuracy", "f1_score", "roc_auc", "balanced_accuracy"):
                hypothesis.target_metric = "r2_score"
            if hypothesis.baseline_model == "logistic_regression":
                hypothesis.baseline_model = "ridge"

        # Dataset meta-feature profile for Research Memory
        meta["memory_profile"] = ResearchMemoryEngine.compute_dataset_profile(
            X, y, task_type=hypothesis.task_type.value
        )

        challenger_params: Optional[Dict[str, Any]] = dict(override_params) if override_params else None
        scaler_strategy = override_scaler or "standard"
        tree_nodes: List[TreeSearchNode] = []
        search_summary = ""

        if override_params is not None or override_scaler is not None:
            search_summary = f" Replayed pinned configuration ({scaler_strategy}, {challenger_params or 'defaults'})."
        elif tree_search:
            best_model, scaler_strategy, challenger_params, tree_nodes = ExperimentAgent.run_progressive_tree_search(
                hypothesis, X, y, seed=self.config.default_seed
            )
            hypothesis.challenger_model = best_model
            meta["tree_search_winner"] = {"model": best_model, "scaler": scaler_strategy, "params": challenger_params}
            meta["tree_search_nodes"] = [n.model_dump() for n in tree_nodes]
            search_summary = f" Tree-Search selected {best_model} ({scaler_strategy}, {challenger_params})."
        elif bayes_opt:
            challenger_params, trials = ExperimentAgent.run_bayesian_tuning(
                hypothesis.challenger_model, X, y,
                metric=hypothesis.target_metric,
                seed=self.config.default_seed,
                task_type=hypothesis.task_type.value
            )
            meta["auto_tuned_params"] = challenger_params
            meta["tuning_trials"] = trials
            meta["tuning_method"] = "matern52_gp_expected_improvement"
            search_summary = f" Bayesian GP-EI selected params {challenger_params}."
        elif auto_tune:
            challenger_params, trials = ExperimentAgent.select_controlled_configuration(
                hypothesis.challenger_model, X, y,
                metric=hypothesis.target_metric,
                seed=self.config.default_seed,
                task_type=hypothesis.task_type.value
            )
            meta["auto_tuned_params"] = challenger_params
            meta["tuning_trials"] = trials
            meta["tuning_method"] = "cv_grid_search"
            search_summary = f" Selected CV-tuned params {challenger_params}."

        if class_weight:
            challenger_params = dict(challenger_params or {})
            challenger_params["class_weight"] = class_weight
            meta["remediated_class_weight"] = class_weight

        search_tag = (
            " + Tree Search" if tree_search
            else " + Bayesian GP Search" if bayes_opt
            else " + Config Search" if auto_tune
            else ""
        )
        remed_parts = []
        if drop_columns:
            remed_parts.append(f"Dropped leaked columns: {drop_columns}")
        if deduplicate and meta.get("deduplicated_rows"):
            remed_parts.append(f"Removed {meta['deduplicated_rows']} duplicate rows")
        if class_weight:
            remed_parts.append(f"Applied class_weight={class_weight}")
        remed_str = (" " + "; ".join(remed_parts) + ".") if remed_parts else ""

        agent_trace.append(AgentStepLog(
            agent_name="02. Experiment Agent",
            step_order=2,
            action="Prepare Isolated Pipeline" + search_tag,
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            summary=f"Loaded {meta.get('name')} ({X.shape[0]} rows x {X.shape[1]} features)." + remed_str + search_summary,
            details={k: v for k, v in meta.items() if k != "groups"}
        ))

        # Step 3: Execution Agent trains & evaluates baseline vs challenger
        t0 = time.perf_counter()
        b_res, c_res, b_model, c_model = ExecutionAgent.execute_with_models(
            hypothesis, X, y,
            seed=self.config.default_seed,
            challenger_params=challenger_params,
            scaler_strategy=scaler_strategy
        )
        b_score = getattr(b_res, hypothesis.target_metric, None)
        c_score = getattr(c_res, hypothesis.target_metric, None)
        b_disp = b_score if b_score is not None else b_res.test_score
        c_disp = c_score if c_score is not None else c_res.test_score

        agent_trace.append(AgentStepLog(
            agent_name="03. Execution Agent",
            step_order=3,
            action="Execute Single-Split Benchmark",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            summary=f"Baseline {b_res.model_name}: {b_disp:.4f} | Challenger {c_res.model_name}: {c_disp:.4f}.",
            details={"baseline": b_res.model_dump(), "challenger": c_res.model_dump()}
        ))
        if verbose and hypothesis.task_type == TaskType.CLASSIFICATION:
            ResearchReporter.print_baseline_vs_challenger(b_res, c_res, hypothesis.target_metric)

        # Step 4: Adversarial Agent launches full 18-vector ASVL, Causal & Quality Diagnostic battery
        t0 = time.perf_counter()
        adversarial_tests, b_scores, c_scores = self.adversarial_agent.challenge_hypothesis(
            hypothesis, X, y,
            dataset_metadata=meta,
            challenger_params=challenger_params,
            scaler_strategy=scaler_strategy,
            initial_baseline_res=b_res,
            initial_challenger_res=c_res,
            fitted_challenger_model=c_model,
            fitted_baseline_model=b_model,
        )
        passed_cnt = sum(1 for t in adversarial_tests if t.passed)
        agent_trace.append(AgentStepLog(
            agent_name="04. Adversarial Agent",
            step_order=4,
            action=f"Deploy {len(adversarial_tests)}-Vector ASVL, Causal & Quality Battery",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            summary=f"Executed {len(adversarial_tests)} adversarial, causal & quality audits ({passed_cnt} passed, {len(adversarial_tests) - passed_cnt} flagged).",
            details={"passed": passed_cnt, "total": len(adversarial_tests)}
        ))
        if verbose:
            ResearchReporter.print_adversarial_results(adversarial_tests)

        # Step 5: Verification Agent runs Statistics, Conformal UQ, 3-Judge Tribunal, E-Values & REFORMS
        t0 = time.perf_counter()
        stat_res = self.verification_agent.verifier.perform_statistical_verification(
            hypothesis, b_scores, c_scores
        )
        uq_res = self.uncertainty_engine.quantify(
            hypothesis, X, y,
            stat_result=stat_res,
            reliability_score=75.0,
            challenger_params=challenger_params,
            scaler_strategy=scaler_strategy,
        )
        resolved_flags = dict(dataset_flags or {})
        resolved_flags.update({
            "inject_leakage": inject_leakage,
            "noise_level": noise_level,
            "imbalance_ratio": imbalance_ratio,
            "group_leakage": group_leakage,
            "temporal_leakage": temporal_leakage,
            "drop_columns": drop_columns,
            "deduplicate": deduplicate,
            "class_weight": class_weight,
        })
        clean_meta = {k: v for k, v in meta.items() if k != "groups"}
        verdict = self.verification_agent.verifier.assess_evidence_and_verdict(
            hypothesis, adversarial_tests, stat_res,
            baseline_eval=b_res,
            challenger_eval=c_res,
            dataset_metadata=clean_meta,
            iteration=iteration,
            remediation_notes=remediation_notes,
            uncertainty=uq_res,
            challenger_params=challenger_params,
            scaler_strategy=scaler_strategy,
            dataset_flags=resolved_flags,
        )
        trib_q = verdict.tribunal.quorum_status if verdict.tribunal else "N/A"
        agent_trace.append(AgentStepLog(
            agent_name="05. Verification Agent",
            step_order=5,
            action="Tribunal, Conformal UQ, E-Value & REFORMS Verification",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            summary=(
                f"Delta: {stat_res.mean_difference:+.4f}, E-Value: {stat_result_str(stat_res)}, "
                f"Tribunal: {trib_q}, Coverage: {uq_res.empirical_coverage*100:.1f}%, "
                f"REFORMS: {verdict.reforms_score}/{verdict.reforms_total}, "
                f"Verdict: {verdict.verdict.value} ({verdict.evidence_reliability_score}/100)."
            ),
            details={
                "verdict": verdict.verdict.value,
                "score": verdict.evidence_reliability_score,
                "e_value": stat_res.e_value_final,
                "tribunal_quorum": trib_q,
                "conformal_coverage": uq_res.empirical_coverage,
            }
        ))
        if verbose:
            ResearchReporter.print_statistical_verification(stat_res)
            ResearchReporter.print_final_verdict(verdict)

        # Step 6: Evidence Agent builds Markdown + LaTeX + HTML reports & saves JSON provenance
        t0 = time.perf_counter()
        markdown_report = EvidenceAgent.generate_markdown_report(
            hypothesis, b_res, c_res, adversarial_tests, stat_res, verdict, clean_meta
        )
        latex_report = EvidenceAgent.generate_latex_report(
            hypothesis, b_res, c_res, adversarial_tests, stat_res, verdict, clean_meta
        )
        html_report = EvidenceAgent.generate_html_report(
            hypothesis, b_res, c_res, adversarial_tests, stat_res, verdict, clean_meta
        )
        saved_file = EvidenceAgent.save_run(
            verdict,
            metadata={
                "dataset_metadata": clean_meta,
                "baseline_eval": b_res.model_dump(),
                "challenger_eval": c_res.model_dump(),
                "adversarial_tests": [t.model_dump() for t in adversarial_tests],
                "statistical_result": stat_res.model_dump(),
                "markdown_report": markdown_report,
                "latex_report": latex_report,
                "html_report": html_report
            }
        )
        agent_trace.append(AgentStepLog(
            agent_name="06. Evidence Agent",
            step_order=6,
            action="Archive Provenance, Hash Ledger, Markdown, LaTeX & HTML",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            summary=f"Generated SHA-256 fingerprint {verdict.reproducibility_fingerprint}, Hash Root {verdict.hash_chain_root[:12]}, REFORMS audit, LaTeX & HTML dossier.",
            details={"evidence_path": saved_file, "hash_chain_root": verdict.hash_chain_root}
        ))

        return {
            "iteration": iteration,
            "hypothesis": hypothesis,
            "dataset_metadata": clean_meta,
            "baseline_result": b_res,
            "challenger_result": c_res,
            "adversarial_tests": adversarial_tests,
            "statistical_result": stat_res,
            "verdict": verdict,
            "evidence_path": saved_file,
            "markdown_report": markdown_report,
            "latex_report": latex_report,
            "html_report": html_report,
            "tree_search_nodes": [n.model_dump() for n in tree_nodes],
            "agent_trace": agent_trace
        }

    def run_pipeline(
        self,
        hypothesis: ResearchHypothesis,
        inject_leakage: bool = False,
        noise_level: float = 0.0,
        imbalance_ratio: Optional[float] = None,
        group_leakage: bool = False,
        temporal_leakage: bool = False,
        auto_remediate: bool = False,
        review_before_remediate: bool = False,
        auto_tune: bool = False,
        bayes_opt: bool = False,
        tree_search: bool = False,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """Runs the autonomous 7-agent verification pipeline (with optional mid-loop human review)."""
        if verbose:
            ResearchReporter.print_hypothesis_header(hypothesis)

        iter1 = self._run_single_iteration(
            hypothesis=hypothesis,
            inject_leakage=inject_leakage,
            noise_level=noise_level,
            imbalance_ratio=imbalance_ratio,
            group_leakage=group_leakage,
            temporal_leakage=temporal_leakage,
            drop_columns=None,
            deduplicate=False,
            class_weight=None,
            auto_tune=auto_tune,
            bayes_opt=bayes_opt,
            tree_search=tree_search,
            iteration=1,
            remediation_notes=None,
            verbose=verbose
        )

        iterations_history = [iter1]
        final_result = iter1
        final_result["awaiting_human_review"] = False
        final_result["proposed_remediation"] = None

        if auto_remediate and iter1["verdict"].verdict in (VerdictStatus.FALSIFIED, VerdictStatus.INCONCLUSIVE):
            flagged_cols: List[str] = []
            need_dedupe = False
            need_class_weight = False
            for t in iter1["adversarial_tests"]:
                flagged_cols.extend(t.details.get("flagged_column_names", []))
                flagged_cols.extend(t.details.get("future_lead_columns", []))
                if not t.passed and (t.details.get("duplicate_count", 0) > 0 or t.details.get("near_duplicate_cross_split_count", 0) > 0):
                    need_dedupe = True
                if not t.passed and "imbalance" in t.test_name.lower():
                    need_class_weight = True
            flagged_cols = list(dict.fromkeys(flagged_cols))

            actions_taken: List[str] = []
            if flagged_cols:
                actions_taken.append(f"strip leaked column(s) {flagged_cols}")
            if need_dedupe:
                actions_taken.append("remove duplicate rows")
            if need_class_weight:
                actions_taken.append("rebalance class_weight='balanced'")

            if actions_taken:
                proposal = {
                    "drop_columns": flagged_cols,
                    "deduplicate": need_dedupe,
                    "class_weight": "balanced" if need_class_weight else None,
                    "actions": actions_taken,
                }
                if review_before_remediate:
                    iter1["agent_trace"].append(AgentStepLog(
                        agent_name="07. Orchestrator Agent",
                        step_order=7,
                        action="Pause for Human Researcher Control",
                        duration_ms=0.8,
                        summary=(
                            f"Detected remediable flaws ({', '.join(actions_taken)}). "
                            "Paused before Iteration 2 awaiting Publisher review and approval."
                        ),
                        details=proposal,
                    ))
                    final_result["awaiting_human_review"] = True
                    final_result["proposed_remediation"] = proposal
                    final_result["iterations_history"] = iterations_history
                    return final_result

                note = (
                    f"Orchestrator Feedback Loop detected remediable flaws in Iteration 1: "
                    f"{', '.join(actions_taken)}. Applying protocol amendment and re-verifying cleanly."
                )
                iter1["agent_trace"].append(AgentStepLog(
                    agent_name="07. Orchestrator Agent",
                    step_order=7,
                    action="Trigger ASVL Feedback Remediation Loop",
                    duration_ms=1.0,
                    summary=note,
                    details={
                        "remediated_columns": flagged_cols,
                        "deduplicated": need_dedupe,
                        "class_weight": "balanced" if need_class_weight else None,
                    }
                ))
                iter2 = self._run_single_iteration(
                    hypothesis=hypothesis,
                    inject_leakage=inject_leakage,
                    noise_level=noise_level,
                    imbalance_ratio=imbalance_ratio,
                    group_leakage=group_leakage,
                    temporal_leakage=temporal_leakage,
                    drop_columns=flagged_cols or None,
                    deduplicate=need_dedupe,
                    class_weight="balanced" if need_class_weight else None,
                    auto_tune=auto_tune,
                    bayes_opt=bayes_opt,
                    tree_search=tree_search,
                    iteration=2,
                    remediation_notes=note,
                    verbose=verbose
                )
                iterations_history.append(iter2)
                final_result = iter2
                final_result["awaiting_human_review"] = False
                final_result["proposed_remediation"] = None

        if len(iterations_history) == 1:
            final_result["agent_trace"].append(AgentStepLog(
                agent_name="07. Orchestrator Agent",
                step_order=7,
                action="Finalize Autonomous Verdict",
                duration_ms=0.5,
                summary=f"Pipeline completed in 1 iteration. Final Verdict: {final_result['verdict'].verdict.value}.",
                details={"verdict": final_result["verdict"].verdict.value}
            ))

        final_result["iterations_history"] = iterations_history
        return final_result

    def run_intervention_iteration(
        self,
        hypothesis: ResearchHypothesis,
        config: Dict[str, Any],
        drop_columns: Optional[List[str]],
        deduplicate: bool,
        class_weight: Optional[str],
        reviewer_name: str,
        rationale: str = "",
    ) -> Dict[str, Any]:
        """Executes Iteration 2 after explicit Human Researcher approval/editing."""
        actions = []
        if drop_columns:
            actions.append(f"strip columns {drop_columns}")
        if deduplicate:
            actions.append("remove duplicate rows")
        if class_weight:
            actions.append(f"apply class_weight={class_weight}")
        note = (
            f"Human Researcher Control ({reviewer_name}) approved Iteration-2 protocol repair: "
            f"{', '.join(actions) if actions else 're-verify clean split'}."
            + (f" Rationale: {rationale}" if rationale else "")
        )
        return self._run_single_iteration(
            hypothesis=hypothesis,
            inject_leakage=bool(config.get("inject_leakage", False)),
            noise_level=float(config.get("noise_level", 0.0)),
            imbalance_ratio=config.get("imbalance_ratio"),
            group_leakage=bool(config.get("group_leakage", False)),
            temporal_leakage=bool(config.get("temporal_leakage", False)),
            drop_columns=drop_columns or None,
            deduplicate=bool(deduplicate),
            class_weight=class_weight,
            auto_tune=bool(config.get("auto_tune", False)),
            bayes_opt=bool(config.get("bayes_opt", False)),
            tree_search=bool(config.get("tree_search", False)),
            iteration=2,
            remediation_notes=note,
            verbose=False,
        )


def stat_result_str(stat_res) -> str:
    return f"{stat_res.e_value_final:.2f}"
