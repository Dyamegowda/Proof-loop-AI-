"""
Unified Command-Line Interface for PROOFLOOP AI.

Usage:
    python -m proofloop.cli serve --port 8000
    python -m proofloop.cli run --statement "Random Forest outperforms Logistic Regression on breast cancer."
    python -m proofloop.cli benchmark --trials 2
    python -m proofloop.cli datasets
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from proofloop.agents.hypothesis_agent import HypothesisAgent
from proofloop.agents.orchestrator import ProofLoopOrchestrator
from proofloop.core.dataset import DatasetManager
from proofloop.schemas import TaskType


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    print(f"Starting PROOFLOOP AI Server on http://{args.host}:{args.port}")
    uvicorn.run(
        "backend.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level,
    )
    return 0


def cmd_datasets(_args: argparse.Namespace) -> int:
    datasets = DatasetManager.list_available_datasets()
    for ds in datasets:
        print(f"{ds['id']:22s} | {ds['task']:14s} | {ds['samples']:4d} rows x {ds['features']:2d} cols | {ds['name']}")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from benchmark.run_benchmark import run_comprehensive_benchmark
    summary = run_comprehensive_benchmark(n_trials_per_scenario=args.trials, verbose=not args.quiet)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    if args.statement and not (args.dataset and args.baseline and args.challenger):
        hyp = HypothesisAgent.parse_natural_language(args.statement)
        if args.dataset:
            hyp.dataset_name = args.dataset
        if args.baseline:
            hyp.baseline_model = args.baseline
        if args.challenger:
            hyp.challenger_model = args.challenger
        if args.metric:
            hyp.target_metric = args.metric
        if args.margin is not None:
            hyp.expected_margin = args.margin
    else:
        hyp = HypothesisAgent.formulate_hypothesis(
            statement=args.statement or f"{args.challenger} outperforms {args.baseline} on {args.dataset}.",
            baseline_model=args.baseline or "logistic_regression",
            challenger_model=args.challenger or "random_forest",
            dataset_name=args.dataset or "breast_cancer",
            target_metric=args.metric or "accuracy",
            expected_margin=args.margin if args.margin is not None else 0.015,
            task_type=TaskType(args.task_type),
        )

    orchestrator = ProofLoopOrchestrator()
    out = orchestrator.run_pipeline(
        hyp,
        inject_leakage=args.leakage,
        noise_level=args.noise,
        imbalance_ratio=args.imbalance,
        group_leakage=args.group_leakage,
        temporal_leakage=args.temporal_leakage,
        auto_remediate=args.auto_remediate,
        auto_tune=args.auto_tune,
        bayes_opt=args.bayes_opt,
        tree_search=args.tree_search,
        verbose=not args.quiet,
    )

    verdict = out["verdict"]
    stat = out["statistical_result"]
    print(f"\nVERDICT: {verdict.verdict.value} ({verdict.evidence_reliability_score:.1f}/100)")
    print(f"DELTA: {stat.mean_difference:+.4f} | Holm p={stat.holm_adjusted_p_value} | E-value={stat.e_value_final:.2f}")
    print(f"REFORMS: {verdict.reforms_score}/{verdict.reforms_total} | Ledger Root: {verdict.hash_chain_root[:16]}...")

    if args.report_dir:
        rdir = Path(args.report_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / f"{hyp.id}.md").write_text(out["markdown_report"], encoding="utf-8")
        (rdir / f"{hyp.id}.tex").write_text(out["latex_report"], encoding="utf-8")
        (rdir / f"{hyp.id}.html").write_text(out["html_report"], encoding="utf-8")
        print(f"Reports exported to {rdir.resolve()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="proofloop", description="PROOFLOOP AI Unified Verification CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Run FastAPI + React web application")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.add_argument("--log-level", default="info")
    p_serve.set_defaults(func=cmd_serve)

    p_ds = sub.add_parser("datasets", help="List built-in and custom CSV datasets")
    p_ds.set_defaults(func=cmd_datasets)

    p_bench = sub.add_parser("benchmark", help="Run Standard ML vs PROOFLOOP ASVL benchmark")
    p_bench.add_argument("--trials", type=int, default=2)
    p_bench.add_argument("--quiet", action="store_true")
    p_bench.add_argument("--json-out", default=None)
    p_bench.set_defaults(func=cmd_benchmark)

    p_run = sub.add_parser("run", help="Verify an empirical ML research claim end-to-end")
    p_run.add_argument("--statement", default=None, help="Natural-language research claim")
    p_run.add_argument("--dataset", default=None)
    p_run.add_argument("--baseline", default=None)
    p_run.add_argument("--challenger", default=None)
    p_run.add_argument("--metric", default=None)
    p_run.add_argument("--task-type", default="classification", choices=["classification", "regression", "time_series"])
    p_run.add_argument("--margin", type=float, default=None)
    p_run.add_argument("--leakage", action="store_true")
    p_run.add_argument("--noise", type=float, default=0.0)
    p_run.add_argument("--imbalance", type=float, default=None)
    p_run.add_argument("--group-leakage", action="store_true")
    p_run.add_argument("--temporal-leakage", action="store_true")
    p_run.add_argument("--auto-remediate", action="store_true")
    p_run.add_argument("--auto-tune", action="store_true")
    p_run.add_argument("--bayes-opt", action="store_true")
    p_run.add_argument("--tree-search", action="store_true")
    p_run.add_argument("--report-dir", default=None)
    p_run.add_argument("--quiet", action="store_true")
    p_run.set_defaults(func=cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
