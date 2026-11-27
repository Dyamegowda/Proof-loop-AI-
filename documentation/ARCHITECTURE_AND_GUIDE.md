# PROOFLOOP AI — Beginner-Friendly Complete Architecture & Viva Guide

Welcome to **PROOFLOOP AI**! Every single file in this repository was engineered so you can understand every line, explain it clearly to hackathon judges, professors, or technical interviewers, and extend it toward a real startup.

---

## 1. Plain-English Overview: Why Does PROOFLOOP Exist?

Imagine you train a Random Forest model on a medical dataset and get **99.8% accuracy**.  
An ordinary ML pipeline stops right there and celebrates.  
**PROOFLOOP AI asks:** *"Wait—did the model genuinely learn medicine, or did it cheat?"*

PROOFLOOP acts like a ruthless peer reviewer built directly into software:
1. It tests your claim across **10 different random train/test splits** (Seed Fragility).
2. It scans every column to see if a feature accidentally **leaked the answer** (Data Leakage).
3. It **scrambles the labels** randomly—if your model still scores high, something is broken (Permutation Sanity).
4. It injects **realistic noise** to see if performance collapses (Gaussian Noise Stress).
5. It checks whether the model memorized the training data (**Overfitting Gap**).
6. It compares raw Accuracy vs Balanced Accuracy (**Class Imbalance Trap**).
7. Finally, it computes real inferential statistics (**Paired t-test**, **Wilcoxon test**, **95% Bootstrap Confidence Interval**, and **Cohen's d**) and prints a transparent **0–100 Evidence Reliability Score**.

---

## 2. File-by-File Code Guide

| Folder / File | What It Does (Simple Explanation) |
| :--- | :--- |
| `proofloop/config.py` | Central settings: random seeds, significance threshold ($\alpha = 0.05$), noise levels, and leakage thresholds. |
| `proofloop/schemas.py` | Pydantic contracts defining exact data shapes for Hypotheses, Adversarial Attacks, Stats, and Verdicts. |
| `proofloop/core/dataset.py` | Loads built-in benchmarks (`breast_cancer`, `diabetes_clinical`, `wine`, `synthetic`) or user CSVs in `datasets/`. Can inject flaws (leakage/noise/imbalance) for testing. |
| `proofloop/core/models.py` | Builds Scikit-Learn pipelines (`StandardScaler` inside `Pipeline` so scaling never leaks test statistics into training!). |
| `proofloop/core/metrics.py` | Computes Accuracy, Balanced Accuracy, Precision, Recall, F1, ROC-AUC, Bootstrap CI, and Cohen's d. |
| `proofloop/engine/runner.py` | Executes single splits and Stratified K-Fold evaluations cleanly and measures fit time. |
| `proofloop/engine/adversarial.py` | Core falsification engine: runs the 7 core ASVL attacks (augmented to 18 total vectors by `quality_diagnostics.py` and `causal.py` in `AdversarialAgent`). |
| `proofloop/engine/verifier.py` | Runs Paired t-test + Wilcoxon + Bootstrap CI and deducts points transparently in the **Score Audit**. |
| `proofloop/agents/` | The **7 Research Agents**: `HypothesisAgent`, `ExperimentAgent`, `ExecutionAgent`, `AdversarialAgent`, `VerificationAgent`, `EvidenceAgent`, and `ProofLoopOrchestrator`. |
| `proofloop/database/` | 10-table SQLAlchemy database schema (`users`, `projects`, `datasets`, `hypotheses`, `experiments`, `model_results`, `challenges`, `verifications`, `evidence`, `reports`). Works with SQLite locally and PostgreSQL in Docker/cloud. |
| `backend/server.py` | FastAPI REST backend powering CSV uploads, hypothesis parsing, pipeline runs, DB queries, benchmarks, and Markdown export. |
| `frontend/src/App.jsx` | Interactive React research dashboard with 7 dedicated laboratory tabs and SVG charts. |
| `demo.py` | Terminal showcase comparing a valid diabetes experiment vs a leaked experiment with auto-remediation. |
| `benchmark/run_benchmark.py` | Scientific benchmark proving PROOFLOOP's lower False Acceptance Rate compared to ordinary ML. |

---

## 3. How to Run Everything

### Option A: Terminal Demo & Benchmark
```powershell
.\.venv\Scripts\python.exe demo.py
.\.venv\Scripts\python.exe -m benchmark.run_benchmark
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

### Option B: Full-Stack Web App (FastAPI + React Dashboard)
Run the one-click launcher:
```powershell
.\start_proofloop.ps1
```
Or open two terminals:
- Terminal 1 (Backend): `.\.venv\Scripts\python.exe -m uvicorn backend.server:app --reload`
- Terminal 2 (Frontend): `npm --prefix frontend run dev`

Then visit **http://localhost:5173** in your browser!

---

## 4. Hackathon & Interview Pitch (30-Second Script)
> "Standard ML workflows only check *if* a model scores well—they blindly accept 99% accuracy even when caused by data leakage, lucky random seeds, or imbalanced classes. We built **PROOFLOOP AI**, a 7-agent autonomous research verification platform powered by an **Adversarial Self-Verification Loop (ASVL)**. Before accepting any hypothesis, our system tries to falsify it across 18 adversarial, quality, and causal verification vectors and verifies improvements with 95% Bootstrap Confidence Intervals, sequential E-values, and paired hypothesis tests—cutting false experimental acceptance rates down to 0% with full SHA-256 provenance."
