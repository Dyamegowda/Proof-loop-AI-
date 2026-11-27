<div align="center">

# 🔬 PROOFLOOP AI
### Autonomous Hypothesis Testing, Falsification & Evidence Verification Platform
**100% Software-Based • Machine Learning & Data Science Research • Adversarial Self-Verification**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Architecture: Multi-Agent](https://img.shields.io/badge/Architecture-7--Agent_Autonomous-purple.svg)]()
[![Innovation: ASVL](https://img.shields.io/badge/Innovation-Adversarial_Self--Verification-red.svg)]()

</div>

---

## 💡 What is PROOFLOOP AI?

In conventional Machine Learning research, a scientist poses a hypothesis:
> *"Our new algorithm achieves higher accuracy than the baseline model."*

Standard workflows train the model on a single train-test split, compute metrics, celebrate high accuracy, and publish the result. 

**The fatal flaw:** These workflows fail to systematically uncover **data leakage, random seed cherry-picking, noise fragility, class imbalance exploitation, and statistical insignificance**.

**PROOFLOOP AI** inverts this paradigm with our proposed **Adversarial Self-Verification Loop (ASVL)**:
> **"An AI system must never accept its own conclusion without first attempting to disprove it."**

---

## ⚡ The Signature Innovation: Adversarial Self-Verification Loop (ASVL)

Instead of seeking purely confirmatory evidence, PROOFLOOP AI subjects every research claim to a multi-stage falsification battery:

```
[ Research Hypothesis ]
          │
          ▼
 [ 01. ML Pipeline Execution ] ──► Standard single-split training & baseline comparison
          │
          ▼
 [ 02. Adversarial, Quality & Causal Battery (18 Vectors) ]
    ├─ Core ASVL (7): Seed/Horizon Fragility, Data/Duplicate Leakage, Label Permutation, Noise Stress, Overfitting Gap, Class Imbalance, Counterexamples
    ├─ Quality & Structural Leakage (9): Temporal & GroupKFold Leakage, Preprocessing Simulator, Subgroup Slice Scan, KS/PSI/Wasserstein Drift, Calibration ECE/Brier & Heteroscedasticity, Clever-Hans Shortcut Attribution, Top-Feature Ablation, MDE Power Design Audit, Subtle/Nonlinear Proxy Scan
    └─ Causal Integrity (2): Confounder Stratification (Simpson's Paradox), Placebo & Spurious Feature Intervention
          │
          ▼
 [ 03. Independent Statistical & Cryptographic Verification ]
    ├─ Paired Student's t-test + Wilcoxon Signed-Rank + Exact Sign-Flip Randomization Test
    ├─ Holm-Bonferroni Step-Down Multiplicity Correction & 80%-Power MDE Analysis
    ├─ 95% Non-Parametric Bootstrap CI, Cohen's d / dz, & P(Challenger > Baseline)
    ├─ Anytime-Valid POPPER Sequential E-Value Accumulation (1/α = 20.0)
    └─ 32-Point REFORMS Compliance Grader & Tamper-Evident SHA-256 Hash-Chained Ledger
          │
          ▼
 [ 04. Official Evidence Verdict ]
    ├── SUPPORTED     (Reliability Score >= 70, strictly positive CI, p < 0.05)
    ├── FALSIFIED     (Caught by data leakage, seed fragility, or memorization)
    └── INCONCLUSIVE  (CI crosses zero, marginal variance, low power)
```

---

## 🏛️ Multi-Agent Architecture

PROOFLOOP AI is powered by 7 coordinated research agents:

| Agent | Role | Function |
| :--- | :--- | :--- |
| **01. Hypothesis Agent** | Theorist | Converts research claims into structured, testable hypotheses. |
| **02. Experiment Agent** | Lab Director | Selects datasets, controls preprocessing, and schedules runs. |
| **03. Execution Agent** | Engineer | Runs Scikit-Learn pipelines in strict isolation. |
| **04. Adversarial Agent** | Critic / Red Team | Deploys systematic falsification attacks. |
| **05. Verification Agent** | Statistician | Computes Bootstrap CIs, paired t-tests, and Cohen's d. |
| **06. Evidence Agent** | Archivist | Generates cryptographic SHA-256 fingerprints and immutable JSON logs. |
| **07. Orchestrator Agent** | Principal Investigator | Governs the loop and renders the final scientific verdict. |

---

## 🚀 Quick Start

### 1. Installation
```powershell
# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 2. Launch Full-Stack Web Platform (React + FastAPI)
```powershell
# One-click PowerShell launcher (Backend :8000 + React Dashboard :5173)
.\start_proofloop.ps1
```
Or serve both API & built React UI directly via FastAPI at `http://127.0.0.1:8000`:
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

### 3. Unified CLI & Terminal Demonstration
```powershell
.\.venv\Scripts\python.exe -m proofloop.cli datasets
.\.venv\Scripts\python.exe -m proofloop.cli run --statement "Random Forest outperforms Logistic Regression on diabetes clinical data" --bayes-opt
.\.venv\Scripts\python.exe demo.py
```
Runs across built-in/custom CSV benchmarks, controlled Bayes GP-EI / Sakana Tree-Search, the 18-vector falsification & causal battery, and multi-strategy autonomous remediation (stripping leaked columns, deduplicating rows, rebalancing class weights). Also exports `.md`, `.tex` (ICML/NeurIPS LaTeX), and standalone print-ready `.html` dossiers.

### 4. Run Benchmark & Automated Tests
```powershell
.\.venv\Scripts\python.exe -m benchmark.run_benchmark
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

---

## 📊 Observed Scientific Benchmark Results

Across 10 controlled trials spanning Sound Clinical/Synthetic claims and Flawed claims (Data Leakage, High Sensor Noise, Class Imbalance Trap):
- **Standard ML False Acceptance Rate (FAR)**: `66.7%` (4/6 flawed trials accepted; 33.3% detection)
- **PROOFLOOP ASVL False Acceptance Rate (FAR)**: `0.0%` (`6/6` planted flaws caught, `100.0%` detection; `0.0%` false rejections on 4 valid trials)
- **Avg Verification Overhead**: `12.666s` per claim for the full 18-vector + causal + conformal battery (vs `0.598s` single-split evaluation)
- **Reproducibility Fingerprint**: Cryptographic SHA-256 traceability for every verdict.

---

## 🛣️ Research & Product Roadmap

- [x] **Phase 1: Core ML Execution Engine** (Dataset isolation, Scikit-learn pipelines)
- [x] **Phase 2: Adversarial Self-Verification Loop (ASVL)** (18-vector falsification, quality & causal battery)
- [x] **Phase 3: Statistical Verification Engine** (95% Bootstrap CI, paired t-tests, Wilcoxon, Cohen's d)
- [x] **Phase 4: 7-Agent Orchestrator** (Autonomous remediation feedback loop)
- [x] **Phase 5: Benchmark Suite & Reproducibility Audit**
- [x] **Phase 6: FastAPI REST API & 10-Table SQLAlchemy Database**
- [x] **Phase 7: React Interactive Research Dashboard & SVG Lab Charts**
- [x] **Phase 8: Docker Compose, Paper Draft & Documentation** (`documentation/`)
