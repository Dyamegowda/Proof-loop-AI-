"""
Agent 6: Evidence Agent.
Maintains the complete provenance audit trail, saves experiment logs,
and exports Markdown & publication-grade ICML/NeurIPS LaTeX (.tex) manuscripts.
"""

import html
import json
import os
from datetime import datetime, timezone
from typing import Dict, Any, List
from proofloop.schemas import (
    EvidenceVerdict,
    ResearchHypothesis,
    ModelEvaluationResult,
    AdversarialTestResult,
    StatisticalVerificationResult
)


class EvidenceAgent:
    """Manages immutable evidence logs and exportable Markdown & LaTeX research manuscripts."""

    @staticmethod
    def save_run(
        verdict: EvidenceVerdict,
        metadata: Dict[str, Any],
        output_dir: str = "experiments/runs"
    ) -> str:
        """Saves a timestamped JSON evidence record."""
        os.makedirs(output_dir, exist_ok=True)
        filename = f"{verdict.hypothesis_id}_{verdict.reproducibility_fingerprint}.json"
        filepath = os.path.join(output_dir, filename)

        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "verdict": verdict.model_dump(),
            "metadata": metadata
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        return filepath

    @staticmethod
    def _escape_tex(text: str) -> str:
        """Escapes LaTeX reserved characters safely."""
        replacements = [
            ("\\", "\\textbackslash{}"),
            ("_", "\\_"),
            ("%", "\\%"),
            ("&", "\\&"),
            ("#", "\\#"),
            ("$", "\\$"),
        ]
        out = str(text)
        for old, new in replacements:
            out = out.replace(old, new)
        return out

    @staticmethod
    def generate_markdown_report(
        hypothesis: ResearchHypothesis,
        baseline_eval: ModelEvaluationResult,
        challenger_eval: ModelEvaluationResult,
        adversarial_tests: List[AdversarialTestResult],
        stat_result: StatisticalVerificationResult,
        verdict: EvidenceVerdict,
        dataset_metadata: Dict[str, Any]
    ) -> str:
        """Generates a publication-ready Markdown research verification report."""
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        p_str = f"{stat_result.p_value:.4e}" if stat_result.p_value is not None else "N/A"
        w_str = f"{stat_result.wilcoxon_p_value:.4e}" if stat_result.wilcoxon_p_value is not None else "N/A"
        is_reg = hypothesis.task_type.value in ("regression", "time_series")

        lines = [
            f"# PROOFLOOP AI Verification Report: `{hypothesis.id}`",
            "",
            f"**Generated:** {now_str}  ",
            f"**Reproducibility Fingerprint (SHA-256):** `{verdict.reproducibility_fingerprint}`  ",
            f"**Official Verdict:** **{verdict.verdict.value}**  ",
            f"**Evidence Reliability Score:** **{verdict.evidence_reliability_score:.1f} / 100.0**  ",
            f"**REFORMS Compliance Score:** **{verdict.reforms_score} / {verdict.reforms_total}**",
            "",
            "---",
            "",
            "## 1. Research Hypothesis",
            f"> {hypothesis.statement}",
            "",
            f"- **Task Type:** `{hypothesis.task_type.value}`",
            f"- **Dataset:** `{dataset_metadata.get('name', hypothesis.dataset_name)}` ({dataset_metadata.get('samples', '?')} samples, {dataset_metadata.get('features', '?')} features)",
            f"- **Baseline Model:** `{hypothesis.baseline_model}`",
            f"- **Challenger Model:** `{hypothesis.challenger_model}`",
            f"- **Target Metric:** `{hypothesis.target_metric}` (Minimum Expected Margin: `{hypothesis.expected_margin:.4f}`)",
            f"- **ASVL Iteration:** `{verdict.iteration}`",
        ]

        if verdict.remediation_notes:
            lines.append(f"- **Autonomous Remediation Note:** {verdict.remediation_notes}")

        lines.extend(["", "## 2. Standard Single-Split Model Comparison", ""])
        if is_reg:
            lines.extend([
                "| Model | R2 Score | RMSE | MAE | Residual Ratio | Fit Time |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
                f"| `{baseline_eval.model_name}` | {baseline_eval.r2_score:.4f} | {baseline_eval.rmse:.4f} | {baseline_eval.mae:.4f} | {baseline_eval.residual_heteroscedasticity_ratio:.2f} | {baseline_eval.fit_time_seconds:.3f}s |",
                f"| `{challenger_eval.model_name}` | {challenger_eval.r2_score:.4f} | {challenger_eval.rmse:.4f} | {challenger_eval.mae:.4f} | {challenger_eval.residual_heteroscedasticity_ratio:.2f} | {challenger_eval.fit_time_seconds:.3f}s |",
            ])
        else:
            lines.extend([
                "| Model | Accuracy | Balanced Acc | F1-Score | ROC-AUC | Brier | ECE | Fit Time |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                f"| `{baseline_eval.model_name}` | {baseline_eval.accuracy:.4f} | {baseline_eval.balanced_accuracy:.4f} | {baseline_eval.f1_score:.4f} | {f'{baseline_eval.roc_auc:.4f}' if baseline_eval.roc_auc else 'N/A'} | {f'{baseline_eval.brier_score:.4f}' if baseline_eval.brier_score is not None else 'N/A'} | {f'{baseline_eval.ece:.4f}' if baseline_eval.ece is not None else 'N/A'} | {baseline_eval.fit_time_seconds:.3f}s |",
                f"| `{challenger_eval.model_name}` | {challenger_eval.accuracy:.4f} | {challenger_eval.balanced_accuracy:.4f} | {challenger_eval.f1_score:.4f} | {f'{challenger_eval.roc_auc:.4f}' if challenger_eval.roc_auc else 'N/A'} | {f'{challenger_eval.brier_score:.4f}' if challenger_eval.brier_score is not None else 'N/A'} | {f'{challenger_eval.ece:.4f}' if challenger_eval.ece is not None else 'N/A'} | {challenger_eval.fit_time_seconds:.3f}s |",
            ])

        if verdict.sub_hypotheses:
            lines.extend([
                "",
                "## 3. Sub-Hypothesis Decomposition Tree",
                "",
                "| ID | Sub-Claim | Observed | Status |",
                "| :--- | :--- | :--- | :---: |",
            ])
            for sh in verdict.sub_hypotheses:
                lines.append(f"| `{sh.id}` | {sh.title} | {sh.observed_value} | **{'PASS' if sh.passed else 'FAIL'}** |")

        lines.extend([
            "",
            "## 4. Adversarial Self-Verification & Quality Diagnostic Battery",
            "",
            "| Audit Vector | Category | Severity | Status | Observation |",
            "| :--- | :---: | :---: | :---: | :--- |",
        ])

        for t in adversarial_tests:
            status = "SURVIVED" if t.passed else "CAUGHT FLAW"
            obs = "Survived within acceptable tolerance." if t.passed else (t.failure_reason or "Failed threshold")
            lines.append(f"| {t.test_name} | {t.category} | {t.severity} | **{status}** | {obs} |")

        lines.extend([
            "",
            "## 5. Independent Statistical & Sequential E-Value Verification",
            f"- **Mean Difference ($\\Delta$):** `{stat_result.mean_difference:+.4f}`",
            f"- **95% Bootstrap Confidence Interval:** `[{stat_result.bootstrap_ci_lower:.4f}, {stat_result.bootstrap_ci_upper:.4f}]` (Crosses Zero: `{stat_result.ci_crosses_zero}`)",
            f"- **Paired Student's t-test p-value:** `{p_str}`",
            f"- **Wilcoxon Signed-Rank p-value:** `{w_str}`",
            f"- **Cohen's d Effect Size:** `{stat_result.cohens_d:.4f}`",
            f"- **POPPER Sequential E-Value ($E_{{final}}$):** `{stat_result.e_value_final:.2f}` (Threshold $\\ge {stat_result.e_value_threshold:.1f}$: `{stat_result.e_value_supports_claim}`)",
        ])

        if verdict.uncertainty is not None:
            uq = verdict.uncertainty
            lines.extend([
                "",
                "## 6. Conformal Uncertainty Quantification & Epistemic Band",
                f"- **Conformal Target Coverage:** `{uq.target_coverage*100:.0f}%` | **Empirical Coverage:** `{uq.empirical_coverage*100:.1f}%`",
                f"- **Epistemic Uncertainty Index:** `{uq.epistemic_uncertainty:.4f}` | **Calibrated Verdict Confidence:** `{uq.verdict_confidence*100:.1f}%`",
                f"- **Verdict Reliability Interval:** `[{uq.verdict_uncertainty_band[0]:.1f}, {uq.verdict_uncertainty_band[1]:.1f}] / 100`",
            ])
            if uq.avg_set_size is not None:
                lines.append(f"- **Avg Prediction Set Size:** `{uq.avg_set_size}` (Ambiguity Rate: `{(uq.ambiguity_rate or 0)*100:.1f}%`)")

        if verdict.tribunal is not None:
            tr = verdict.tribunal
            lines.extend([
                "",
                "## 7. Independent 3-Judge Verification Tribunal",
                f"- **Quorum Decision:** `{tr.quorum_status}` (`{tr.endorse_count}` Endorse / `{tr.reject_count}` Reject / `{tr.abstain_count}` Abstain | Safety Veto: `{tr.veto_triggered}`)",
                "",
                "| Judge | Vote | Confidence | Rationale |",
                "| :--- | :---: | :---: | :--- |",
            ])
            for v in tr.votes:
                lines.append(f"| {v.judge_name} | **{v.vote}** | {v.confidence*100:.0f}% | {v.rationale} |")

        lines.extend([
            "",
            "## 8. Evidence Reliability Audit & Recommendation",
            "",
            f"**Decision Rationale:** {verdict.recommendation}",
            "",
            "| Audit Entry | Category | Score Impact |",
            "| :--- | :---: | :---: |",
        ])

        for item in verdict.score_audit:
            lines.append(f"| {item.reason} | {item.category} | `{item.delta:+.1f}` |")

        return "\n".join(lines)

    @staticmethod
    def generate_latex_report(
        hypothesis: ResearchHypothesis,
        baseline_eval: ModelEvaluationResult,
        challenger_eval: ModelEvaluationResult,
        adversarial_tests: List[AdversarialTestResult],
        stat_result: StatisticalVerificationResult,
        verdict: EvidenceVerdict,
        dataset_metadata: Dict[str, Any]
    ) -> str:
        """Category A #6: Generates a compilable ICML/NeurIPS-style LaTeX manuscript + BibTeX."""
        esc = EvidenceAgent._escape_tex
        p_str = f"{stat_result.p_value:.3e}" if stat_result.p_value is not None else "N/A"
        w_str = f"{stat_result.wilcoxon_p_value:.3e}" if stat_result.wilcoxon_p_value is not None else "N/A"
        ds_name = esc(dataset_metadata.get("name", hypothesis.dataset_name))
        is_reg = hypothesis.task_type.value in ("regression", "time_series")

        attack_rows = []
        for t in adversarial_tests:
            st_lbl = "\\textbf{PASS}" if t.passed else "\\textcolor{red}{\\textbf{FAIL}}"
            attack_rows.append(f"{esc(t.test_name)} & {esc(t.category)} & {esc(t.severity)} & {st_lbl} \\\\")

        if is_reg:
            metric_table = (
                "Model & $R^2$ & RMSE & MAE & Fit Time (s) \\\\\n\\midrule\n"
                f"{esc(baseline_eval.model_name)} & {baseline_eval.r2_score:.4f} & {baseline_eval.rmse:.4f} & {baseline_eval.mae:.4f} & {baseline_eval.fit_time_seconds:.3f} \\\\\n"
                f"{esc(challenger_eval.model_name)} & {challenger_eval.r2_score:.4f} & {challenger_eval.rmse:.4f} & {challenger_eval.mae:.4f} & {challenger_eval.fit_time_seconds:.3f} \\\\"
            )
        else:
            b_ece = f"{baseline_eval.ece:.4f}" if baseline_eval.ece is not None else "N/A"
            c_ece = f"{challenger_eval.ece:.4f}" if challenger_eval.ece is not None else "N/A"
            metric_table = (
                "Model & Accuracy & Bal. Acc & F1 & ECE & Fit Time (s) \\\\\n\\midrule\n"
                f"{esc(baseline_eval.model_name)} & {baseline_eval.accuracy:.4f} & {baseline_eval.balanced_accuracy:.4f} & {baseline_eval.f1_score:.4f} & {b_ece} & {baseline_eval.fit_time_seconds:.3f} \\\\\n"
                f"{esc(challenger_eval.model_name)} & {challenger_eval.accuracy:.4f} & {challenger_eval.balanced_accuracy:.4f} & {challenger_eval.f1_score:.4f} & {c_ece} & {challenger_eval.fit_time_seconds:.3f} \\\\"
            )

        latex = f"""\\documentclass[11pt,twocolumn]{{article}}
\\usepackage{{booktabs,amsmath,amssymb,xcolor,geometry}}
\\geometry{{margin=0.8in}}
\\title{{Automated Adversarial Falsification Report: {esc(hypothesis.id)}}}
\\author{{PROOFLOOP AI Autonomous Verification System}}
\\date{{\\today}}

\\begin{{document}}
\\maketitle

\\begin{{abstract}}
We evaluate the empirical machine learning hypothesis: ``\\textit{{{esc(hypothesis.statement)}}}'' on the {ds_name} benchmark ({dataset_metadata.get('samples', '?')} samples, {dataset_metadata.get('features', '?')} features) using the PROOFLOOP Adversarial Self-Verification Loop (ASVL). Combining {len(adversarial_tests)} adversarial, leakage, drift, calibration, and slice-fairness audits with sequential $e$-value accumulation \\cite{{popper2025}} and 32-point REFORMS compliance grading \\cite{{reforms2024}}, the claim receives the official verdict \\textbf{{{esc(verdict.verdict.value)}}} (Reliability Score: {verdict.evidence_reliability_score:.1f}/100, REFORMS: {verdict.reforms_score}/{verdict.reforms_total}, Fingerprint: \\texttt{{{esc(verdict.reproducibility_fingerprint)}}}).
\\end{{abstract}}

\\section{{Hypothesis and Experimental Setup}}
We compare challenger \\texttt{{{esc(hypothesis.challenger_model)}}} against baseline \\texttt{{{esc(hypothesis.baseline_model)}}} under task type \\texttt{{{esc(hypothesis.task_type.value)}}} optimizing \\texttt{{{esc(hypothesis.target_metric)}}} with minimum margin $\\delta_{{\\min}} = {hypothesis.expected_margin:.4f}$. Preprocessing pipelines are isolated per training fold to eliminate global scaling contamination \\cite{{kapoor2023leakage}}.

\\section{{Single-Split Benchmark Results}}
\\begin{{table}}[h]
\\centering
\\small
\\begin{{tabular}}{{lcccc{'c' if not is_reg else ''}}}
\\toprule
{metric_table}
\\bottomrule
\\end{{tabular}}
\\caption{{Isolated single-split performance comparison on {ds_name}.}}
\\end{{table}}

\\section{{Inferential Statistics and Sequential E-Values}}
Across $N={len(stat_result.e_value_trajectory)}$ independent splits:
\\begin{{itemize}}
    \\item Mean Difference: $\\bar{{\\Delta}} = {stat_result.mean_difference:+.4f}$
    \\item 95\\% Bootstrap Confidence Interval: $[{stat_result.bootstrap_ci_lower:.4f}, {stat_result.bootstrap_ci_upper:.4f}]$
    \\item Paired $t$-test: $p = {p_str}$; Wilcoxon signed-rank: $p = {w_str}$
    \\item Standardized Effect Size: Cohen's $d = {stat_result.cohens_d:.4f}$
    \\item Anytime-Valid Sequential $E$-Value: $E_{{\\text{{final}}}} = {stat_result.e_value_final:.2f}$ (threshold $1/\\alpha = {stat_result.e_value_threshold:.1f}$)
\\end{{itemize}}

\\section{{Adversarial Self-Verification Audit}}
\\begin{{table}}[h]
\\centering
\\scriptsize
\\begin{{tabular}}{{llcc}}
\\toprule
Audit Vector & Category & Severity & Status \\\\
\\midrule
{chr(10).join(attack_rows)}
\\bottomrule
\\end{{tabular}}
\\caption{{Multi-vector ASVL, data-quality, and REFORMS compliance audit.}}
\\end{{table}}

\\section{{Conclusion and Provenance}}
{esc(verdict.recommendation)}

\\begin{{thebibliography}}{{4}}
\\bibitem{{popper2025}} K. Huang et al., ``POPPER: Automated Hypothesis Validation with Agentic Sequential Falsifications,'' \\textit{{ICML}}, 2025.
\\bibitem{{sakana2025}} Sakana AI et al., ``The AI Scientist-v2: Workshop-Level Automated Scientific Discovery via Agentic Tree Search,'' \\textit{{arXiv:2504.08066}}, 2025.
\\bibitem{{kapoor2023leakage}} S. Kapoor and A. Narayanan, ``Leakage and the Reproducibility Crisis in Machine-Learning-Based Science,'' \\textit{{Patterns}}, 2023.
\\bibitem{{reforms2024}} S. Kapoor et al., ``REFORMS: Consensus-based Recommendations for Machine-learning-based Science,'' \\textit{{Science Advances}}, 2024.
\\end{{thebibliography}}

\\end{{document}}
"""
        return latex

    @staticmethod
    def generate_html_report(
        hypothesis: ResearchHypothesis,
        baseline_eval: ModelEvaluationResult,
        challenger_eval: ModelEvaluationResult,
        adversarial_tests: List[AdversarialTestResult],
        stat_result: StatisticalVerificationResult,
        verdict: EvidenceVerdict,
        dataset_metadata: Dict[str, Any]
    ) -> str:
        """Generates a self-contained print-ready HTML verification dossier."""
        esc = lambda v: html.escape("" if v is None else str(v))
        v_str = verdict.verdict.value
        accent = {
            "SUPPORTED": "#1f7a5c",
            "FALSIFIED": "#a83232",
            "INCONCLUSIVE": "#9a6a12",
        }.get(v_str, "#444")
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        is_reg = hypothesis.task_type.value in ("regression", "time_series")

        p_str = f"{stat_result.p_value:.3e}" if stat_result.p_value is not None else "N/A"
        w_str = f"{stat_result.wilcoxon_p_value:.3e}" if stat_result.wilcoxon_p_value is not None else "N/A"
        sf_str = f"{stat_result.sign_flip_p_value:.3e}" if stat_result.sign_flip_p_value is not None else "N/A"
        h_str = f"{stat_result.holm_adjusted_p_value:.3e}" if stat_result.holm_adjusted_p_value is not None else "N/A"
        mde_str = f"{stat_result.mde_80pct_power:.4f}" if stat_result.mde_80pct_power is not None else "N/A"

        if is_reg:
            metric_pairs = [
                ("R2 Score", baseline_eval.r2_score, challenger_eval.r2_score),
                ("RMSE", baseline_eval.rmse, challenger_eval.rmse),
                ("MAE", baseline_eval.mae, challenger_eval.mae),
                ("Heteroscedasticity Ratio", baseline_eval.residual_heteroscedasticity_ratio, challenger_eval.residual_heteroscedasticity_ratio),
            ]
        else:
            metric_pairs = [
                ("Accuracy", baseline_eval.accuracy, challenger_eval.accuracy),
                ("Balanced Accuracy", baseline_eval.balanced_accuracy, challenger_eval.balanced_accuracy),
                ("F1 Score", baseline_eval.f1_score, challenger_eval.f1_score),
                ("ROC AUC", baseline_eval.roc_auc, challenger_eval.roc_auc),
                ("ECE (Calibration)", baseline_eval.ece, challenger_eval.ece),
                ("Brier Score", baseline_eval.brier_score, challenger_eval.brier_score),
            ]

        metric_rows = ""
        for label, b_v, c_v in metric_pairs:
            b_disp = f"{b_v:.4f}" if b_v is not None else "N/A"
            c_disp = f"{c_v:.4f}" if c_v is not None else "N/A"
            diff = f"{(c_v - b_v):+.4f}" if (b_v is not None and c_v is not None) else "—"
            metric_rows += f"<tr><td>{esc(label)}</td><td class='num'>{b_disp}</td><td class='num'>{c_disp}</td><td class='num'>{diff}</td></tr>"

        probe_rows = ""
        for t in adversarial_tests:
            st = "PASS" if t.passed else "FAIL"
            cls = "tag-pass" if t.passed else f"tag-{t.severity.lower()}"
            detail = esc(t.failure_reason or t.details.get("status", "Verified within bounds"))
            probe_rows += (
                f"<tr><td>{esc(t.test_name)}</td><td>{esc(t.category)}</td>"
                f"<td class='{cls}'>{st}</td><td>{esc(t.severity)}</td><td>{detail}</td></tr>"
            )

        reforms_items = "".join(
            f"<li><span class='code'>{esc(r.module)} #{r.item_id}</span> <strong>[{esc(r.status)}]</strong> {esc(r.question)} — {esc(r.evidence)}</li>"
            for r in verdict.reforms_checklist[:12]
        )

        return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>PROOFLOOP AI Dossier — {esc(hypothesis.id)}</title>
<style>
  body {{ font-family: "Segoe UI", system-ui, -apple-system, sans-serif; margin: 0; background: #f3f2ee; color: #16181c; }}
  .page {{ max-width: 920px; margin: 0 auto; background: #fff; padding: 48px 56px; }}
  h1 {{ font-size: 24px; margin: 4px 0 12px; letter-spacing: -0.02em; }}
  h2 {{ font-size: 13px; text-transform: uppercase; letter-spacing: 0.08em; color: #5a6068; margin: 28px 0 10px; border-bottom: 1px solid #e2e0da; padding-bottom: 5px; }}
  .meta {{ color: #6a7078; font-size: 11.5px; font-family: ui-monospace, Consolas, monospace; }}
  .verdict {{ border-left: 4px solid {accent}; background: #faf9f6; padding: 16px 20px; margin: 18px 0; }}
  .verdict .label {{ font-size: 20px; font-weight: 700; color: {accent}; }}
  .stats {{ display: flex; gap: 22px; flex-wrap: wrap; margin-top: 10px; font-size: 12px; color: #4a5058; }}
  .stats b {{ display: block; font-size: 16px; color: #16181c; font-variant-numeric: tabular-nums; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin: 8px 0; }}
  th, td {{ text-align: left; padding: 7px 8px; border-bottom: 1px solid #eceae4; vertical-align: top; }}
  th {{ color: #5a6068; font-size: 11px; text-transform: uppercase; }}
  .num {{ text-align: right; font-family: ui-monospace, Consolas, monospace; }}
  .tag-pass {{ color: #1f7a5c; font-weight: 600; }}
  .tag-critical, .tag-high {{ color: #a83232; font-weight: 700; }}
  .tag-medium {{ color: #9a6a12; font-weight: 600; }}
  .code {{ font-family: ui-monospace, Consolas, monospace; font-size: 11px; background: #f1efe9; padding: 1px 5px; border-radius: 2px; }}
  ul {{ margin: 6px 0; padding-left: 18px; font-size: 12.5px; line-height: 1.55; }}
  @media print {{ body {{ background: #fff; }} .page {{ padding: 0; max-width: none; }} }}
</style></head><body><div class="page">
<div class="meta">PROOFLOOP AI · EVIDENCE DOSSIER · {esc(hypothesis.id)} · {now_str} · SHA-256 {esc(verdict.reproducibility_fingerprint)}</div>
<h1>{esc(hypothesis.statement)}</h1>
<div class="verdict">
  <div class="label">{esc(v_str)}</div>
  <p style="margin:6px 0 0;font-size:13.5px">{esc(verdict.recommendation)}</p>
  <div class="stats">
    <div>Reliability<b>{verdict.evidence_reliability_score:.1f} / 100</b></div>
    <div>Mean Delta<b>{stat_result.mean_difference:+.4f}</b></div>
    <div>95% CI<b>[{stat_result.bootstrap_ci_lower:.4f}, {stat_result.bootstrap_ci_upper:.4f}]</b></div>
    <div>Holm p<b>{h_str}</b></div>
    <div>Sign-Flip p<b>{sf_str}</b></div>
    <div>E-Value<b>{stat_result.e_value_final:.2f} / {stat_result.e_value_threshold:.0f}</b></div>
    <div>MDE (80%)<b>{mde_str}</b></div>
    <div>REFORMS<b>{verdict.reforms_score} / {verdict.reforms_total}</b></div>
  </div>
</div>
<h2>1. Experimental Protocol</h2>
<p style="font-size:13px">Task: <span class="code">{esc(hypothesis.task_type.value)}</span> · Dataset: <strong>{esc(dataset_metadata.get('name', hypothesis.dataset_name))}</strong> ({esc(dataset_metadata.get('samples'))} rows × {esc(dataset_metadata.get('features'))} cols) · Baseline: <span class="code">{esc(hypothesis.baseline_model)}</span> vs Challenger: <span class="code">{esc(hypothesis.challenger_model)}</span> · Target Metric: <span class="code">{esc(hypothesis.target_metric)}</span> · Stop Reason: <span class="code">{esc(verdict.stop_reason or 'completed')}</span></p>
<h2>2. Single-Split Performance</h2>
<table><thead><tr><th>Metric</th><th class="num">Baseline</th><th class="num">Challenger</th><th class="num">Delta</th></tr></thead><tbody>{metric_rows}</tbody></table>
<h2>3. Inferential Statistics</h2>
<p style="font-size:13px">Paired t p={p_str} · Wilcoxon p={w_str} · Sign-Flip p={sf_str} ({esc(stat_result.sign_flip_method)}) · Holm-Bonferroni p={h_str} · Cohen's d={stat_result.cohens_d:.3f} (dz={stat_result.cohens_dz:.3f}) · P(challenger &gt; baseline)={stat_result.probability_of_superiority:.1%} · Power={stat_result.achieved_power:.1%}</p>
<h2>4. Adversarial &amp; Quality Audit ({len(adversarial_tests)} Vectors)</h2>
<table><thead><tr><th>Vector</th><th>Category</th><th>Status</th><th>Severity</th><th>Finding</th></tr></thead><tbody>{probe_rows}</tbody></table>
<h2>5. REFORMS Checklist (Sample)</h2>
<ul>{reforms_items or '<li>Checklist recorded in JSON payload.</li>'}</ul>
<h2>6. Tamper-Evident Hash Ledger</h2>
<p class="meta">CHAIN ROOT {esc(verdict.hash_chain_root)} · {len(verdict.hash_ledger)} linked SHA-256 blocks</p>
</div></body></html>"""
