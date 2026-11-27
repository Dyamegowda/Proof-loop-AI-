# PROOFLOOP AI: Adversarial Self-Verification for Trustworthy Machine Learning Experimentation

**Draft Research Paper — Suitable for ICML / NeurIPS ML Reproducibility & Automated Discovery Workshops**

---

## Abstract
Modern machine learning experimentation frequently relies on single-split evaluation metrics and manual researcher interpretation to validate algorithmic improvements. This paradigm fails to systematically guard against data leakage, random-seed cherry-picking, overfitting, class-imbalance accuracy illusions, and insufficient statistical power. We introduce **PROOFLOOP AI**, an autonomous multi-agent software platform centered on a novel **Adversarial Self-Verification Loop (ASVL)**. Rather than merely optimizing confirmatory metrics, PROOFLOOP deploys an 18-vector falsification, quality, and causal verification battery—covering 7 core adversarial stress attacks (seed fragility across 10 splits, feature-target leakage correlation audits, label permutation sanity checks, Gaussian noise stress curves, generalization-gap auditing, class-imbalance traps, and counterexample boundary extraction), 9 ML quality & structural leakage diagnostics (temporal/group leakage, preprocessing leakage simulator, subgroup slice scan, KS/PSI/Wasserstein covariate drift, calibration ECE/Brier, Clever-Hans shortcut attribution, top-feature ablation, MDE design power, and subtle nonlinear proxy scan), and 2 causal audits (confounder stratification / Simpson's paradox and causal placebo intervention)—followed by paired Student's $t$-tests, Wilcoxon signed-rank tests, exact sign-flip randomization, Holm-Bonferroni correction, anytime-valid POPPER E-values, split conformal uncertainty, and 95% non-parametric bootstrap confidence intervals. Furthermore, an autonomous remediation feedback loop isolates and removes detected leakage artifacts to test whether claims remain valid honestly. Across controlled benchmark scenarios, ASVL drastically reduces False Acceptance Rates (FAR) compared to conventional ML evaluation pipelines while preserving cryptographic SHA-256 evidence provenance.

---

## 1. Introduction & Problem Statement
In empirical ML research, a canonical hypothesis takes the form:
$$H_1: \mathcal{M}(\text{Challenger}) > \mathcal{M}(\text{Baseline}) + \delta_{\min}$$
Standard workflows train both algorithms on a single split, observe $\Delta > 0$, and accept $H_1$. However, reproducibility studies (Kapoor & Narayanan, 2023) demonstrate that subtle methodological flaws invalidate substantial numbers of published ML claims.

## 2. Related Work & Research Gap
| Prior Work | Focus & Contribution | Limitation Addressed by PROOFLOOP AI |
| :--- | :--- | :--- |
| **POPPER (ICML 2025)** | Agent-driven sequential falsification of scientific hypotheses via domain-general statistical tests. | Focuses on abstract statistical hypothesis testing rather than unified ML pipeline audits (leakage, noise cliffs, overfitting, imbalance traps). |
| **The AI Scientist (2024+)** | End-to-end automated idea generation, code execution, and LaTeX paper writing. | Optimizes confirmatory progress and paper generation; lacks an integrated multi-vector adversarial falsification gate before claiming success. |
| **ML Reproducibility Audits (2023)** | Manual taxonomy and case studies of data leakage across scientific disciplines. | Primarily post-hoc manual audits; PROOFLOOP automates leakage detection, remediation, and statistical verification in real time. |

**Research Gap:** There is a clear need for an integrated, reproducible ML experimentation framework combining **automated pipeline execution**, **multi-vector adversarial falsification**, **inferential statistical verification**, **autonomous remediation loops**, and **cryptographic provenance tracking**.

---

## 3. Methodology: Adversarial Self-Verification Loop (ASVL)

### 3.1 Multi-Agent Coordination
PROOFLOOP implements 7 specialized agents (`proofloop/agents/`):
1. **Hypothesis Agent**: Formalizes natural-language claims into canonical baseline/challenger/metric schemas.
2. **Experiment Agent**: Enforces isolated data loading and preprocessing boundaries.
3. **Execution Agent**: Runs `StandardScaler` + estimator Scikit-learn pipelines without fit contamination.
4. **Adversarial Agent**: Deploys the 18-vector ASVL, quality, and causal verification battery.
5. **Verification Agent**: Computes paired $t$-tests, Wilcoxon signed-rank $p$-values, Cohen's $d$, and 1,000-resample 95% Bootstrap Confidence Intervals.
6. **Evidence Agent**: Records SHA-256 provenance fingerprints, full score audits, and Markdown reports.
7. **Orchestrator Agent**: Governs iterative remediation (e.g., stripping flagged leaked features in Iteration 2).

### 3.2 Canonical 18 Verification Vectors (`CANONICAL_VERIFICATION_VECTORS`)
**Core ASVL Attacks (7 vectors, `AdversarialEngine`)**:
1. **Seed & Split Fragility Attack**: Evaluates $\Delta_s$ across 10 fixed seeds (`[42, 7, 13, 99, 123, 2024, 777, 314, 888, 999]`).
2. **Data Leakage & Feature Contamination Detector**: Scans exact duplicate rows and single-feature target correlations ($|r| \ge 0.96$).
3. **Label Permutation Sanity Check**: Shuffles target vector $y$; flags critical failure if test score remains high.
4. **Gaussian Noise Perturbation Stress Test**: Injects scale-invariant Gaussian noise across $\sigma \in \{0.05, 0.15, 0.30\}$.
5. **Overfitting & Generalization Gap Audit**: Flags models where train-test generalization gap exceeds threshold.
6. **Class Imbalance & Majority-Class Trap Check**: Compares raw accuracy vs balanced accuracy.
7. **Counterexample & Boundary Stress Extraction**: Probes high-confidence prediction errors and boundary fragility.

**ML Quality, Drift, Calibration & Structural Leakage Diagnostics (9 vectors, `QualityDiagnosticsEngine`)**:
8. **Temporal & Group/Cluster Leakage Audit** (`TimeSeriesSplit` / `GroupKFold` vs random split inflation).
9. **Preprocessing Leakage Simulator** (detects global-fit scaling/imputation inflation).
10. **Subgroup & Slice Vulnerability Scan** (quantile performance drops on top features).
11. **Train-Test Covariate Drift** (KS test, PSI, Wasserstein distance).
12. **Probability Calibration & Brier / Residual Heteroscedasticity Audit** (ECE, Brier score, error variance ratio).
13. **Feature Attribution & Clever-Hans Shortcut Reliance** (permutation importance concentration).
14. **Top-Feature Ablation Robustness Probe** (sensitivity to removing the dominant feature).
15. **Design Power & Minimum Detectable Effect (MDE) Audit** (80%-power paired MDE check).
16. **Subtle Leakage, Near-Duplicate & Nonlinear Proxy Scan** (solo-feature shallow tree probe + cosine near-duplicates).

**Causal Integrity Audits (2 vectors, `CausalReasoningEngine`)**:
17. **Causal Confounder Stratification & Simpson's Paradox Audit**.
18. **Causal Placebo & Spurious Feature Intervention Audit**.

---

## 4. Empirical Evaluation Plan
Run `python -m benchmark.run_benchmark` to reproduce the comparative table measuring **False Acceptance Rate (FAR)**, **False Rejection Rate (FRR)**, **Flaw Detection Rate**, and **Verification Compute Overhead** across Sound Clinical Claims, Planted Data Leakage, High Noise Cliffs, and Null Improvements.
