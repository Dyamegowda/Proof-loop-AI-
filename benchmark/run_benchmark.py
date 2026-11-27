"""
Quantitative Benchmark Suite for PROOFLOOP AI vs Conventional ML Workflows.
Evaluates:
1. False Acceptance Rate (FAR): % of flawed hypotheses accepted as true.
2. False Rejection Rate (FRR): % of sound hypotheses incorrectly rejected.
3. Flaw Detection Sensitivity: % of planted experimental flaws caught by ASVL.
4. Verification Time Overhead: Standard ML vs PROOFLOOP ASVL execution time.
"""

import time
from typing import Dict, Any, List
from rich.console import Console
from rich.table import Table

from proofloop.schemas import ResearchHypothesis, VerdictStatus
from proofloop.agents.orchestrator import ProofLoopOrchestrator
from proofloop.engine.runner import ExperimentRunner
from proofloop.core.dataset import DatasetManager

console = Console()


def run_comprehensive_benchmark(
    n_trials_per_scenario: int = 3,
    verbose: bool = True
) -> Dict[str, Any]:
    """Runs a controlled benchmark across diverse valid and flawed experimental scenarios."""
    orchestrator = ProofLoopOrchestrator()

    scenarios = [
        {
            "id": "valid_diabetes",
            "name": "Sound Non-Linear Claim (Diabetes Risk)",
            "dataset": "diabetes_clinical",
            "baseline": "logistic_regression",
            "challenger": "random_forest",
            "leakage": False,
            "noise": 0.0,
            "imbalance": None,
            "ground_truth_valid": True
        },
        {
            "id": "valid_synthetic",
            "name": "Sound Ensemble Claim (Clean Synthetic)",
            "dataset": "synthetic",
            "baseline": "logistic_regression",
            "challenger": "gradient_boosting",
            "leakage": False,
            "noise": 0.0,
            "imbalance": None,
            "ground_truth_valid": True
        },
        {
            "id": "flawed_leakage",
            "name": "Planted Data Leakage (Proxy Target)",
            "dataset": "synthetic",
            "baseline": "decision_tree",
            "challenger": "gradient_boosting",
            "leakage": True,
            "noise": 0.0,
            "imbalance": None,
            "ground_truth_valid": False
        },
        {
            "id": "flawed_noise",
            "name": "Severe Sensor Noise Cliff",
            "dataset": "synthetic",
            "baseline": "logistic_regression",
            "challenger": "decision_tree",
            "leakage": False,
            "noise": 0.80,
            "imbalance": None,
            "ground_truth_valid": False
        },
        {
            "id": "flawed_imbalance",
            "name": "Class Imbalance Accuracy Trap (6% Minority)",
            "dataset": "synthetic",
            "baseline": "decision_tree",
            "challenger": "random_forest",
            "leakage": False,
            "noise": 0.0,
            "imbalance": 0.06,
            "ground_truth_valid": False
        }
    ]

    results = {
        "standard_ml": {"accepted": 0, "rejected": 0, "false_accepts": 0, "false_rejects": 0, "total_time_s": 0.0},
        "proofloop_asvl": {"accepted": 0, "rejected": 0, "false_accepts": 0, "false_rejects": 0, "total_time_s": 0.0},
        "scenario_breakdown": []
    }

    if verbose:
        console.print("[bold cyan]Running PROOFLOOP Quantitative Benchmark Suite...[/bold cyan]\n")

    for sc in scenarios:
        sc_std_err = 0
        sc_asvl_err = 0

        for t in range(n_trials_per_scenario):
            hyp = ResearchHypothesis(
                id=f"BENCH-{sc['id'][:6].upper()}-{t}",
                statement=f"Benchmark Trial {t}: {sc['name']}",
                baseline_model=sc["baseline"],
                challenger_model=sc["challenger"],
                target_metric="accuracy",
                dataset_name=sc["dataset"],
                expected_margin=0.015
            )

            # 1. Standard ML evaluation (single split, simple accuracy >= baseline or > baseline)
            t0 = time.perf_counter()
            X, y, _ = DatasetManager.load_dataset(
                sc["dataset"],
                leakage=sc["leakage"],
                noise_level=sc["noise"],
                imbalance_ratio=sc["imbalance"],
                random_state=42 + t
            )
            b_eval, _ = ExperimentRunner.run_single_split(sc["baseline"], X, y, sc["dataset"], seed=42 + t)
            c_eval, _ = ExperimentRunner.run_single_split(sc["challenger"], X, y, sc["dataset"], seed=42 + t)
            results["standard_ml"]["total_time_s"] += (time.perf_counter() - t0)

            standard_accepted = (c_eval.accuracy >= b_eval.accuracy and c_eval.accuracy > 0.65)
            if standard_accepted:
                results["standard_ml"]["accepted"] += 1
                if not sc["ground_truth_valid"]:
                    results["standard_ml"]["false_accepts"] += 1
                    sc_std_err += 1
            else:
                results["standard_ml"]["rejected"] += 1
                if sc["ground_truth_valid"]:
                    results["standard_ml"]["false_rejects"] += 1
                    sc_std_err += 1

            # 2. PROOFLOOP ASVL workflow
            t1 = time.perf_counter()
            pipe_out = orchestrator.run_pipeline(
                hyp,
                inject_leakage=sc["leakage"],
                noise_level=sc["noise"],
                imbalance_ratio=sc["imbalance"],
                verbose=False
            )
            results["proofloop_asvl"]["total_time_s"] += (time.perf_counter() - t1)
            asvl_verdict = pipe_out["verdict"].verdict

            if asvl_verdict == VerdictStatus.SUPPORTED:
                results["proofloop_asvl"]["accepted"] += 1
                if not sc["ground_truth_valid"]:
                    results["proofloop_asvl"]["false_accepts"] += 1
                    sc_asvl_err += 1
            else:
                results["proofloop_asvl"]["rejected"] += 1
                if sc["ground_truth_valid"]:
                    results["proofloop_asvl"]["false_rejects"] += 1
                    sc_asvl_err += 1

        results["scenario_breakdown"].append({
            "scenario": sc["name"],
            "ground_truth": "VALID" if sc["ground_truth_valid"] else "FLAWED",
            "trials": n_trials_per_scenario,
            "standard_ml_errors": sc_std_err,
            "proofloop_errors": sc_asvl_err,
        })

    total_experiments = len(scenarios) * n_trials_per_scenario
    total_flawed = sum(n_trials_per_scenario for sc in scenarios if not sc["ground_truth_valid"])
    total_valid = sum(n_trials_per_scenario for sc in scenarios if sc["ground_truth_valid"])

    std_far = round((results["standard_ml"]["false_accepts"] / total_flawed) * 100, 1) if total_flawed else 0.0
    asvl_far = round((results["proofloop_asvl"]["false_accepts"] / total_flawed) * 100, 1) if total_flawed else 0.0
    std_frr = round((results["standard_ml"]["false_rejects"] / total_valid) * 100, 1) if total_valid else 0.0
    asvl_frr = round((results["proofloop_asvl"]["false_rejects"] / total_valid) * 100, 1) if total_valid else 0.0

    std_caught = total_flawed - results["standard_ml"]["false_accepts"]
    asvl_caught = total_flawed - results["proofloop_asvl"]["false_accepts"]

    results["summary"] = {
        "total_trials": total_experiments,
        "total_flawed_trials": total_flawed,
        "total_valid_trials": total_valid,
        "standard_ml_far_pct": std_far,
        "proofloop_asvl_far_pct": asvl_far,
        "standard_ml_frr_pct": std_frr,
        "proofloop_asvl_frr_pct": asvl_frr,
        "standard_ml_detection_rate_pct": round((std_caught / total_flawed) * 100, 1) if total_flawed else 0.0,
        "proofloop_asvl_detection_rate_pct": round((asvl_caught / total_flawed) * 100, 1) if total_flawed else 0.0,
        "standard_ml_avg_time_s": round(results["standard_ml"]["total_time_s"] / total_experiments, 3),
        "proofloop_asvl_avg_time_s": round(results["proofloop_asvl"]["total_time_s"] / total_experiments, 3),
    }

    if verbose:
        table = Table(title="🏆 Comparative Benchmark: Standard ML vs PROOFLOOP ASVL")
        table.add_column("Evaluation Metric", style="bold")
        table.add_column("Standard ML Workflow", justify="right")
        table.add_column("PROOFLOOP ASVL (Proposed)", justify="right", style="bold green")

        table.add_row("Total Trials Evaluated", str(total_experiments), str(total_experiments))
        table.add_row("False Acceptance Rate (FAR)", f"{std_far:.1f}%", f"{asvl_far:.1f}%")
        table.add_row("False Rejection Rate (FRR)", f"{std_frr:.1f}%", f"{asvl_frr:.1f}%")
        table.add_row("Planted Flaw Detection Rate", f"{std_caught}/{total_flawed}", f"{asvl_caught}/{total_flawed}")
        table.add_row("Avg Compute Time / Claim", f"{results['summary']['standard_ml_avg_time_s']:.3f}s", f"{results['summary']['proofloop_asvl_avg_time_s']:.3f}s")
        console.print(table)

    return results


if __name__ == "__main__":
    run_comprehensive_benchmark(n_trials_per_scenario=2, verbose=True)
