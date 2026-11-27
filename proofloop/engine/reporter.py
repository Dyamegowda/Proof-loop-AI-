"""
Reporting and Visualization Engine for PROOFLOOP AI.
Generates rich terminal outputs, markdown research summaries, and structured JSON artifacts.
"""

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from typing import List

from proofloop.schemas import (
    ResearchHypothesis,
    ModelEvaluationResult,
    AdversarialTestResult,
    StatisticalVerificationResult,
    EvidenceVerdict,
    VerdictStatus
)

console = Console()


class ResearchReporter:
    """Renders comprehensive, research-grade experiment evaluations."""

    @staticmethod
    def print_hypothesis_header(hypothesis: ResearchHypothesis):
        """Prints the initial research claim."""
        content = (
            f"[bold cyan]Hypothesis ID:[/bold cyan] {hypothesis.id}\n"
            f"[bold cyan]Research Claim:[/bold cyan] [italic]{hypothesis.statement}[/italic]\n"
            f"[bold cyan]Baseline Model:[/bold cyan] {hypothesis.baseline_model}\n"
            f"[bold cyan]Challenger Model:[/bold cyan] {hypothesis.challenger_model}\n"
            f"[bold cyan]Target Metric:[/bold cyan] {hypothesis.target_metric}\n"
            f"[bold cyan]Dataset:[/bold cyan] {hypothesis.dataset_name}"
        )
        console.print(Panel(content, title="🔬 PROOFLOOP AI: Research Hypothesis", border_style="cyan"))

    @staticmethod
    def print_baseline_vs_challenger(
        b_res: ModelEvaluationResult, 
        c_res: ModelEvaluationResult,
        target_metric: str
    ):
        """Prints single-split comparison table."""
        table = Table(title="📊 Standard ML Workflow Evaluation (Single Split)")
        table.add_column("Model", style="bold")
        table.add_column("Accuracy", justify="right")
        table.add_column("Balanced Acc", justify="right")
        table.add_column("Precision", justify="right")
        table.add_column("Recall", justify="right")
        table.add_column("F1-Score", justify="right")
        table.add_column("ROC-AUC", justify="right")
        table.add_column("Fit Time", justify="right")

        for res in [b_res, c_res]:
            auc_str = f"{res.roc_auc:.4f}" if res.roc_auc else "N/A"
            table.add_row(
                res.model_name,
                f"{res.accuracy:.4f}",
                f"{res.balanced_accuracy:.4f}",
                f"{res.precision:.4f}",
                f"{res.recall:.4f}",
                f"{res.f1_score:.4f}",
                auc_str,
                f"{res.fit_time_seconds:.3f}s"
            )

        console.print(table)

        c_val = getattr(c_res, target_metric)
        b_val = getattr(b_res, target_metric)
        delta = (c_val if c_val is not None else c_res.accuracy) - (b_val if b_val is not None else b_res.accuracy)
        color = "green" if delta > 0 else "red"
        console.print(f"[{color}]Standard Pipeline Delta ({target_metric}): {delta:+.4f} (Challenger vs Baseline)[/{color}]\n")

    @staticmethod
    def print_adversarial_results(results: List[AdversarialTestResult]):
        """Prints Adversarial Self-Verification results."""
        table = Table(title="⚔️ Adversarial Self-Verification Loop (ASVL) Attacks")
        table.add_column("Attack Vector", style="bold")
        table.add_column("Severity", justify="center")
        table.add_column("Status", justify="center")
        table.add_column("Details & Failure Explanation")

        for test in results:
            if test.passed:
                status_text = "[bold green]SURVIVED (PASS)[/bold green]"
            else:
                status_text = "[bold red]FAILED (CAUGHT)[/bold red]"

            severity_style = {
                "CRITICAL": "[bold red]CRITICAL[/bold red]",
                "HIGH": "[yellow]HIGH[/yellow]",
                "MEDIUM": "[cyan]MEDIUM[/cyan]",
                "LOW": "[dim]LOW[/dim]"
            }.get(test.severity, test.severity)

            details_str = test.failure_reason if not test.passed else "Survived attack within acceptable bounds."
            table.add_row(test.test_name, severity_style, status_text, details_str)

        console.print(table)

    @staticmethod
    def print_statistical_verification(stat: StatisticalVerificationResult):
        """Prints statistical testing & bootstrap results."""
        table = Table(title="📐 Independent Statistical Verification")
        table.add_column("Parameter", style="bold cyan")
        table.add_column("Value", justify="right")
        table.add_column("Scientific Assessment")

        table.add_row(
            "Mean Metric Difference",
            f"{stat.mean_difference:+.4f}",
            "Challenger advantage over Baseline"
        )
        table.add_row(
            "Paired t-test p-value",
            f"{stat.p_value:.4e}" if stat.p_value is not None else "N/A",
            "[green]Significant (p < 0.05)[/green]" if stat.is_statistically_significant else "[red]Not Significant (p >= 0.05)[/red]"
        )
        table.add_row(
            "95% Bootstrap CI",
            f"[{stat.bootstrap_ci_lower:.4f}, {stat.bootstrap_ci_upper:.4f}]",
            "[red]Interval crosses 0 (Null cannot be rejected)[/red]" if stat.ci_crosses_zero else "[green]Strictly positive effect[/green]"
        )
        table.add_row(
            "Cohen's d Effect Size",
            f"{stat.cohens_d:.4f}",
            "Large effect" if abs(stat.cohens_d) > 0.8 else "Medium/Small effect"
        )

        console.print(table)

    @staticmethod
    def print_final_verdict(verdict: EvidenceVerdict):
        """Prints the final verdict card with reliability score."""
        color_map = {
            VerdictStatus.SUPPORTED: "green",
            VerdictStatus.FALSIFIED: "red",
            VerdictStatus.INCONCLUSIVE: "yellow"
        }
        v_color = color_map[verdict.verdict]

        score_bar = "█" * int(verdict.evidence_reliability_score / 5) + "░" * (20 - int(verdict.evidence_reliability_score / 5))

        content = (
            f"[bold]Final Verdict:[/bold] [{v_color} bold]{verdict.verdict.value}[/{v_color} bold]\n"
            f"[bold]Evidence Reliability Score:[/bold] [{v_color}]{verdict.evidence_reliability_score:.1f}/100.0 [dim][{score_bar}][/dim][/{v_color}]\n"
            f"[bold]Reproducibility Fingerprint:[/bold] [italic dim]{verdict.reproducibility_fingerprint}[/italic dim]\n\n"
            f"[bold]Decision Rationale:[/bold]\n{verdict.recommendation}\n"
        )

        if verdict.adversarial_failures:
            content += "\n[bold red]Identified Flaws / Vulnerabilities:[/bold red]\n"
            for failure in verdict.adversarial_failures:
                content += f" • [red]{failure}[/red]\n"

        console.print(Panel(content, title="🏆 PROOFLOOP AI: Official Evidence Verdict", border_style=v_color))
