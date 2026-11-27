"""
Interactive Demonstration of PROOFLOOP AI.
Demonstrates three contrasting scenarios:
1. Case A: Legitimate Research Claim (Diabetes Risk: Random Forest > Logistic Regression -> SUPPORTED)
2. Case B: Flawed Claim with Data Leakage (Standard ML blindly reports ~99.8% accuracy; ASVL catches the flaw -> FALSIFIED)
3. Case C: Autonomous ASVL Remediation Feedback Loop (Strips leaked feature and re-verifies honestly)
"""

from proofloop.schemas import ResearchHypothesis
from proofloop.agents.orchestrator import ProofLoopOrchestrator
from rich.console import Console

console = Console()


def run_demonstration():
    orchestrator = ProofLoopOrchestrator()

    console.rule("[bold magenta]PROOFLOOP AI: AUTONOMOUS RESEARCH VERIFICATION ENGINE[/bold magenta]")
    console.print(
        "\n[bold white]PROOFLOOP AI[/bold white] is an autonomous hypothesis testing and falsification platform.\n"
        "Unlike conventional ML workflows that only check if a model trains and tests well,\n"
        "PROOFLOOP deploys the [bold cyan]Adversarial Self-Verification Loop (ASVL)[/bold cyan] to attempt\n"
        "to actively disprove every claim before accepting it.\n"
    )

    # -------------------------------------------------------------
    # SCENARIO 1: Legitimate Research Hypothesis (Clinical Diabetes)
    # -------------------------------------------------------------
    console.rule("[bold green]SCENARIO 1: Legitimate Research Claim (Clinical Diabetes)[/bold green]")
    hyp1 = ResearchHypothesis(
        id="HYP-DIAB-001",
        statement="Random Forest outperforms Logistic Regression at predicting clinical diabetes risk due to non-linear feature interactions.",
        baseline_model="logistic_regression",
        challenger_model="random_forest",
        target_metric="accuracy",
        dataset_name="diabetes_clinical",
        expected_margin=0.015
    )
    res1 = orchestrator.run_pipeline(hyp1, inject_leakage=False, verbose=True)

    # -------------------------------------------------------------
    # SCENARIO 2: Flawed Claim with Injected Data Leakage + Feedback Remediation
    # -------------------------------------------------------------
    console.print("\n\n")
    console.rule("[bold red]SCENARIO 2: Planted Data Leakage Flaw + ASVL Feedback Loop[/bold red]")
    console.print(
        "[yellow]A subtle leaked feature ('patient_tracking_id_proxy') is injected into the dataset.\n"
        "Standard ML blindly celebrates ~99.9% accuracy. PROOFLOOP catches the leakage in Iteration 1\n"
        "and autonomously triggers Iteration 2 (Remediation Loop) after stripping the leaked column![/yellow]\n"
    )

    hyp2 = ResearchHypothesis(
        id="HYP-LEAK-002",
        statement="Gradient Boosting achieves near-perfect predictive accuracy on clinical tracking data.",
        baseline_model="logistic_regression",
        challenger_model="gradient_boosting",
        target_metric="accuracy",
        dataset_name="synthetic",
        expected_margin=0.02
    )
    res2 = orchestrator.run_pipeline(hyp2, inject_leakage=True, auto_remediate=True, verbose=True)

    # Summary Comparison
    console.rule("[bold cyan]SUMMARY OF COMPARATIVE FINDINGS[/bold cyan]")
    iter1_verdict = res2["iterations_history"][0]["verdict"]
    iter2_verdict = res2["verdict"]
    console.print(
        f"• Scenario 1 ({hyp1.id}): PROOFLOOP ASVL Verdict: [bold green]{res1['verdict'].verdict.value}[/bold green] "
        f"(Reliability: {res1['verdict'].evidence_reliability_score:.1f}/100)\n"
        f"• Scenario 2 ({hyp2.id} Iter 1): Standard ML fooled (~99.8%) | ASVL caught leakage -> [bold red]{iter1_verdict.verdict.value}[/bold red] "
        f"(Reliability: {iter1_verdict.evidence_reliability_score:.1f}/100)\n"
        f"• Scenario 2 ({hyp2.id} Iter 2 - Remediated): Cleaned dataset re-evaluated -> [bold cyan]{iter2_verdict.verdict.value}[/bold cyan] "
        f"(Reliability: {iter2_verdict.evidence_reliability_score:.1f}/100)\n"
    )
    console.print("[bold green]✔ Demonstration complete. Provenance records saved in experiments/runs/[/bold green]\n")


if __name__ == "__main__":
    run_demonstration()
