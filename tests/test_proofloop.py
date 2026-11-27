"""
Comprehensive Test Suite for PROOFLOOP AI.
Tests datasets, natural-language hypothesis parsing, 18-vector ASVL & causal audits,
statistical verification, autonomous remediation feedback loops, SQLAlchemy DB, and FastAPI endpoints.
"""

import os
import pytest
from fastapi.testclient import TestClient

from proofloop.schemas import ResearchHypothesis, VerdictStatus
from proofloop.core.dataset import DatasetManager
from proofloop.core.models import ModelFactory
from proofloop.agents.hypothesis_agent import HypothesisAgent
from proofloop.agents.orchestrator import ProofLoopOrchestrator
from proofloop.engine.adversarial import AdversarialEngine
from proofloop.engine.verifier import StatisticalVerifier


def test_dataset_loader_and_inspection():
    X, y, meta = DatasetManager.load_dataset("breast_cancer")
    assert len(X) == 569
    assert X.shape[1] == 30
    assert meta["task"] == "binary_classification"

    Xd, yd, metad = DatasetManager.load_dataset("diabetes_clinical")
    assert len(Xd) == 768
    assert Xd.shape[1] == 8
    assert "glucose" in Xd.columns

    diag = DatasetManager.inspect_dataset("synthetic", leakage=True)
    assert diag["metadata"]["has_injected_leakage"] is True
    assert any(f["suspicious_leakage"] for f in diag["feature_stats"])


def test_natural_language_hypothesis_parser():
    hyp = HypothesisAgent.parse_natural_language(
        "Random Forest outperforms Logistic Regression on diabetes prediction using F1-score"
    )
    assert hyp.challenger_model == "random_forest"
    assert hyp.baseline_model == "logistic_regression"
    assert hyp.dataset_name == "diabetes_clinical"
    assert hyp.target_metric == "f1_score"


def test_model_factory():
    for name in [
        "logistic_regression",
        "random_forest",
        "extra_trees",
        "decision_tree",
        "svm",
        "gradient_boosting",
        "hist_gradient_boosting",
        "knn",
        "naive_bayes",
        "mlp",
    ]:
        m = ModelFactory.get_model(name)
        assert m is not None


def test_canonical_hash_ledger_and_stats():
    from proofloop.core.canonical import build_hash_ledger, evidence_hash, GENESIS_HASH
    from proofloop.core.metrics import MetricsCalculator

    records = [
        {"kind": "hypothesis", "label": "h1", "payload": {"margin": 0.015, "n": 10}},
        {"kind": "verdict", "label": "v1", "payload": {"score": 92.5, "ok": True}},
    ]
    chain, root = build_hash_ledger(records)
    assert len(chain) == 2
    assert chain[0]["prev_hash"] == GENESIS_HASH
    assert chain[1]["prev_hash"] == chain[0]["hash"]
    assert chain[1]["hash"] == root
    # Recomputing independently matches
    recomputed = evidence_hash("verdict", "v1", {"score": 92.5, "ok": True}, chain[0]["hash"])
    assert recomputed == root

    sf = MetricsCalculator.sign_flip_test([0.05, 0.04, 0.06, 0.05, 0.03, 0.04])
    assert sf["method"] == "exact"
    assert sf["p_value"] < 0.05
    adj = MetricsCalculator.holm_bonferroni({"paired_t": 0.01, "wilcoxon": 0.03, "sign_flip": 0.02})
    assert adj["paired_t"] == pytest.approx(0.03)
    assert adj["sign_flip"] == pytest.approx(0.04)
    assert adj["wilcoxon"] == pytest.approx(0.04)


def test_bayesian_tuning_and_cli():
    from proofloop.cli import main as cli_main
    from proofloop.agents.experiment_agent import ExperimentAgent

    X, y, _ = DatasetManager.load_dataset("diabetes_clinical")
    best_params, trials = ExperimentAgent.run_bayesian_tuning(
        "random_forest", X, y, metric="accuracy", seed=42, budget=6, n_init=3
    )
    assert len(trials) == 6
    assert "n_estimators" in best_params
    assert cli_main(["datasets"]) == 0


def test_non_zero_indexed_binary_metrics():
    import numpy as np
    from proofloop.core.metrics import MetricsCalculator

    y_true = np.array([2, 5, 2, 5, 2, 5])
    y_pred = np.array([2, 5, 5, 5, 2, 2])
    res = MetricsCalculator.compute_classification_metrics(y_true, y_pred)
    assert 0.0 <= res["precision"] <= 1.0
    assert 0.0 <= res["f1_score"] <= 1.0


def test_adversarial_attacks_battery():
    engine = AdversarialEngine()

    # 1. Clean vs leaked detection
    X_clean, y_clean, _ = DatasetManager.load_dataset("synthetic", leakage=False)
    assert engine.attack_data_leakage(X_clean, y_clean).passed is True

    X_leaked, y_leaked, _ = DatasetManager.load_dataset("synthetic", leakage=True)
    res_leaked = engine.attack_data_leakage(X_leaked, y_leaked)
    assert res_leaked.passed is False
    assert res_leaked.severity == "CRITICAL"
    assert "patient_tracking_id_proxy" in res_leaked.details["flagged_column_names"]

    # 2. Overfitting & Imbalance traps
    overfit_res = engine.attack_overfitting_gap([0.99, 0.99], [0.70, 0.72])
    assert overfit_res.passed is False

    imbalance_res = engine.attack_class_imbalance_trap([0.95, 0.96], [0.52, 0.50], y_clean)
    assert imbalance_res.passed is False

    # 3. Imbalanced Label Permutation Sanity Check must use balanced_accuracy (not false-positive raw accuracy)
    X_imb, y_imb, _ = DatasetManager.load_dataset("synthetic", imbalance_ratio=0.10)
    hyp_imb = HypothesisAgent.formulate_hypothesis(
        "RF beats LR on imbalanced data", "logistic_regression", "random_forest", "synthetic", "accuracy"
    )
    perm_res = engine.attack_permutation_sanity(hyp_imb, X_imb, y_imb)
    assert perm_res.passed is True
    assert perm_res.details["evaluation_basis"] == "balanced_accuracy"


def test_statistical_verifier():
    verifier = StatisticalVerifier()
    hyp = ResearchHypothesis(
        id="TEST-001",
        statement="RF > LR",
        baseline_model="logistic_regression",
        challenger_model="random_forest",
        target_metric="accuracy",
        dataset_name="breast_cancer"
    )
    baseline_scores = [0.90, 0.91, 0.89, 0.90, 0.91, 0.90, 0.89, 0.91]
    challenger_scores = [0.96, 0.95, 0.97, 0.96, 0.95, 0.96, 0.97, 0.96]

    stat_res = verifier.perform_statistical_verification(hyp, baseline_scores, challenger_scores)
    assert stat_res.mean_difference > 0
    assert stat_res.ci_crosses_zero is False
    assert stat_res.p_value is not None and stat_res.p_value < 0.05
    assert stat_res.wilcoxon_p_value is not None and stat_res.wilcoxon_p_value < 0.05
    assert stat_res.sign_flip_p_value is not None and stat_res.sign_flip_p_value < 0.05
    assert stat_res.holm_adjusted_p_value is not None and stat_res.holm_adjusted_p_value < 0.05
    assert stat_res.mde_80pct_power is not None and stat_res.mde_80pct_power > 0
    assert stat_res.probability_of_superiority > 0.9
    assert stat_res.e_value_final >= stat_res.e_value_threshold
    assert stat_res.e_value_supports_claim is True
    assert len(stat_res.e_value_trajectory) == len(baseline_scores)


def test_regression_and_temporal_group_leakage():
    orch = ProofLoopOrchestrator()

    # 1. Regression benchmark
    hyp_reg = HypothesisAgent.parse_natural_language("Random Forest outperforms Ridge on diabetes progression")
    assert hyp_reg.dataset_name == "diabetes_progression"
    out_reg = orch.run_pipeline(hyp_reg, verbose=False)
    assert out_reg["baseline_result"].r2_score is not None
    assert out_reg["challenger_result"].rmse is not None
    assert out_reg["verdict"].reforms_total == 32
    assert len(out_reg["verdict"].sub_hypotheses) == 4

    # 2. Time-Series with Temporal Future-Lead Leakage
    hyp_ts = HypothesisAgent.parse_natural_language("Random Forest forecasts ICU glucose time series")
    out_ts = orch.run_pipeline(hyp_ts, temporal_leakage=True, verbose=False)
    temp_test = next(t for t in out_ts["adversarial_tests"] if "Temporal & Group" in t.test_name)
    assert temp_test.passed is False
    assert temp_test.severity == "CRITICAL"

    # 3. Group / Cluster Leakage Audit
    hyp_grp = HypothesisAgent.formulate_hypothesis(
        statement="RF outperforms LR with cluster bleed",
        baseline_model="logistic_regression",
        challenger_model="random_forest",
        dataset_name="synthetic"
    )
    out_grp = orch.run_pipeline(hyp_grp, group_leakage=True, verbose=False)
    grp_test = next(t for t in out_grp["adversarial_tests"] if "Temporal & Group" in t.test_name)
    assert grp_test.passed is False


def test_orchestrator_remediation_feedback_loop():
    orch = ProofLoopOrchestrator()
    hyp = HypothesisAgent.formulate_hypothesis(
        statement="GBM beats LR on synthetic data",
        baseline_model="logistic_regression",
        challenger_model="gradient_boosting",
        dataset_name="synthetic",
        hypothesis_id="HYP-TEST-LOOP"
    )
    out = orch.run_pipeline(hyp, inject_leakage=True, auto_remediate=True, verbose=False)
    assert len(out["iterations_history"]) == 2
    assert out["iterations_history"][0]["verdict"].verdict == VerdictStatus.FALSIFIED
    assert out["verdict"].iteration == 2
    assert out["verdict"].remediation_notes is not None


def test_fastapi_endpoints():
    from backend.server import app
    with TestClient(app) as client:
        r_health = client.get("/api/v1/health")
        assert r_health.status_code == 200
        assert r_health.json()["platform"] == "PROOFLOOP AI"

        r_ds = client.get("/api/v1/datasets")
        assert r_ds.status_code == 200
        assert len(r_ds.json()["datasets"]) >= 4

        r_parse = client.post("/api/v1/hypotheses/parse", json={"query": "Gradient Boosting outperforms SVM on wine"})
        assert r_parse.status_code == 200
        assert r_parse.json()["challenger_model"] == "gradient_boosting"

        r_run = client.post("/api/v1/experiments/run", json={
            "statement": "Random Forest beats Logistic Regression on diabetes risk",
            "baseline_model": "logistic_regression",
            "challenger_model": "random_forest",
            "dataset_name": "diabetes_clinical",
            "target_metric": "accuracy",
            "expected_margin": 0.01
        })
        assert r_run.status_code == 200
        data = r_run.json()
        assert "experiment_id" in data
        assert len(data["adversarial_tests"]) == 18
        assert len(data["evidence"]["agent_trace"]) >= 6
        assert data["verdict"]["reforms_total"] == 32
        assert len(data["verdict"]["sub_hypotheses"]) == 4
        assert len(data["verdict"]["hash_ledger"]) == 5
        assert len(data["verdict"]["hash_chain_root"]) == 64
        assert data["verdict"]["tribunal"]["quorum_status"] in ("UNANIMOUS_ENDORSE", "MAJORITY_ENDORSE")
        assert 0.7 <= data["verdict"]["uncertainty"]["empirical_coverage"] <= 1.0
        assert data["verdict"]["execution_manifest"]["code_version"] == "2.0.0"

        # Deterministic Replay & Adaptive Recommender & Knowledge Graph & Publisher Sign-Off
        exp_id = data["experiment_id"]
        r_rep = client.post(f"/api/v1/experiments/{exp_id}/replay")
        assert r_rep.status_code == 200
        rep_json = r_rep.json()
        assert rep_json["exact_delta_match"] is True
        assert rep_json["exact_root_match"] is True
        assert rep_json["verdict_match"] is True

        r_rec = client.post("/api/v1/adaptive/recommend", json={"dataset_id": "diabetes_clinical"})
        assert r_rec.status_code == 200
        assert "recommended_challenger" in r_rec.json()

        r_kg = client.get("/api/v1/knowledge-graph?dataset_id=diabetes_clinical")
        assert r_kg.status_code == 200
        assert r_kg.json()["stats"]["node_count"] >= 3
        assert r_kg.json()["stats"]["edge_count"] >= 3

        r_dec = client.post(f"/api/v1/experiments/{exp_id}/decision", json={
            "decision": "ENDORSED",
            "rationale": "Clean verification verified across 3 judges.",
            "reviewer_name": "Dr. Test Publisher",
            "reviewer_email": "pytest.publisher@proofloop.ai",
        })
        assert r_dec.status_code == 200
        dec_data = r_dec.json()
        assert len(dec_data["verdict"]["hash_ledger"]) == 6
        assert dec_data["verdict"]["hash_ledger"][-1]["kind"] == "human_review"
        assert dec_data["human_reviews"][-1]["action"] == "ENDORSED"

        # Test multiclass roc_auc + Progressive Tree-Search + custom CSV
        r_wine = client.post("/api/v1/experiments/run", json={
            "statement": "Tree Search discovers best classifier on Wine ROC-AUC",
            "baseline_model": "decision_tree",
            "challenger_model": "random_forest",
            "dataset_name": "wine",
            "target_metric": "roc_auc",
            "tree_search": True
        })
        assert r_wine.status_code == 200
        wine_data = r_wine.json()
        assert len(wine_data["evidence"]["tree_search_nodes"]) >= 4

        r_csv = client.get("/api/v1/datasets/csv:heart_risk_sample.csv/inspect")
        assert r_csv.status_code == 200
        assert r_csv.json()["rows"] == 200

        # Test uploading a Windows-1252 / Latin-1 encoded CSV (non-UTF8 bytes)
        cp1252_rows = ["patient_note,glucose,bmi,target\n"]
        for i in range(40):
            note = "Café \u201celevated\u201d" if i % 2 == 0 else "Normal \u2013 steady"
            cp1252_rows.append(f"{note},{90 + i*2},{22 + (i % 10)},{1 if i % 2 == 0 else 0}\n")
        cp1252_bytes = "".join(cp1252_rows).encode("cp1252")
        r_up = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("cp1252_test_temp.csv", cp1252_bytes, "text/csv")}
        )
        assert r_up.status_code == 200
        assert r_up.json()["inspection"]["rows"] == 40
        temp_csv = os.path.join("datasets", "cp1252_test_temp.csv")
        if os.path.exists(temp_csv):
            os.remove(temp_csv)

        exp_id = data["experiment_id"]
        r_md = client.get(f"/api/v1/reports/{exp_id}/markdown")
        assert r_md.status_code == 200
        assert "PROOFLOOP AI Verification Report" in r_md.text

        r_tex = client.get(f"/api/v1/reports/{exp_id}/latex")
        assert r_tex.status_code == 200
        assert "\\documentclass" in r_tex.text

        r_html = client.get(f"/api/v1/reports/{exp_id}/html")
        assert r_html.status_code == 200
        assert "PROOFLOOP AI · EVIDENCE DOSSIER" in r_html.text

        # Clean up test records from DB
        assert client.delete(f"/api/v1/experiments/{exp_id}").status_code == 200
        assert client.delete(f"/api/v1/experiments/{wine_data['experiment_id']}").status_code == 200


def test_messy_unnamed_text_csv_schema():
    """Ensures CSVs with trailing sparse Unnamed:* columns and free text (like Kaggle spam.csv) load cleanly."""
    fname = "_tmp_messy_spam_test.csv"
    fpath = os.path.join("datasets", fname)
    lines = ["v1,v2,Unnamed: 2,Unnamed: 3,Unnamed: 4\n"]
    for i in range(60):
        lbl = "spam" if i % 4 == 0 else "ham"
        msg = f"FREE prize urgent claim code {i} call now!!" if lbl == "spam" else f"Hey meeting at {i % 12} tomorrow ok"
        extra = f",extra{i},overflow{i},tail{i}" if i < 3 else ",,,"
        lines.append(f'{lbl},"{msg}"{extra}\n')
    try:
        with open(fpath, "w", encoding="latin-1") as f:
            f.writelines(lines)
        info = DatasetManager.inspect_dataset(f"csv:{fname}")
        assert info["rows"] == 60
        assert info["metadata"]["target_column"] == "v1"
        assert info["columns"] == 22  # 6 lexical stats + 16 hashed n-gram features
        X, y, meta = DatasetManager.load_dataset(f"csv:{fname}")
        assert len(X) == 60
        assert y.nunique() == 2
        assert meta["target_column"] == "v1"
    finally:
        if os.path.exists(fpath):
            os.remove(fpath)


def test_upgraded_causal_subtle_leakage_and_human_intervention():
    """Tests nonlinear subtle leakage detection and mid-loop human intervention pause & approve flow."""
    import numpy as np
    from backend.server import app
    from proofloop.engine.quality_diagnostics import QualityDiagnosticsEngine

    # 1. Nonlinear proxy leak (quadratic in y so linear Pearson r ~ 0, but solo CV tree hits >0.99)
    X_clean, y_clean, _ = DatasetManager.load_dataset("synthetic", leakage=False)
    X_nl = X_clean.copy()
    rng = np.random.RandomState(7)
    # Encode binary class into non-linear even/odd parity so linear r ~ 0 while depth-3 stump separates cleanly
    X_nl["nonlinear_secret_parity"] = np.where(y_clean.values == 1, rng.choice([-2.0, 2.0], size=len(y_clean)), rng.normal(0.0, 0.05, size=len(y_clean)))
    hyp = HypothesisAgent.formulate_hypothesis(
        "RF beats LR with nonlinear proxy", "logistic_regression", "random_forest", "synthetic"
    )
    qd = QualityDiagnosticsEngine()
    subtle = qd.audit_subtle_leakage(hyp, X_nl.iloc[:600], X_nl.iloc[600:], y_clean.iloc[:600])
    assert subtle.passed is False
    assert "nonlinear_secret_parity" in subtle.details["flagged_column_names"]

    # 2. Human-in-the-loop mid-loop pause + intervention approval
    with TestClient(app) as client:
        r_pause = client.post("/api/v1/experiments/run", json={
            "statement": "GBM beats LR on leaked data with human pause",
            "baseline_model": "logistic_regression",
            "challenger_model": "gradient_boosting",
            "dataset_name": "synthetic",
            "inject_leakage": True,
            "auto_remediate": True,
            "review_before_remediate": True,
        })
        assert r_pause.status_code == 200
        paused = r_pause.json()
        assert paused["status"] == "AWAITING_REVIEW"
        assert paused["verdict"]["tribunal"]["veto_triggered"] is True
        assert "patient_tracking_id_proxy" in paused["proposed_remediation"]["drop_columns"]

        exp_id = paused["experiment_id"]
        r_int = client.post(f"/api/v1/experiments/{exp_id}/intervene", json={
            "action": "APPROVE",
            "drop_columns": paused["proposed_remediation"]["drop_columns"],
            "reviewer_name": "Dr. Test Reviewer",
            "reviewer_email": "reviewer@proofloop.ai",
            "rationale": "Strip leaked proxy and re-verify cleanly.",
        })
        assert r_int.status_code == 200
        resumed = r_int.json()
        assert resumed["status"] == "COMPLETED"
        assert resumed["iteration"] == 2
        assert len(resumed["evidence"]["iterations_history"]) == 2
        assert client.delete(f"/api/v1/experiments/{exp_id}").status_code == 200


def test_google_login_and_multi_account_isolation():
    """Ensures separate Google accounts have isolated dashboards, experiments, graphs, and uploaded CSV datasets."""
    import shutil
    from backend.server import app
    from proofloop.core.dataset import DatasetManager

    with TestClient(app) as client:
        r_cfg = client.get("/api/v1/auth/config")
        assert r_cfg.status_code == 200
        assert "google_client_id" in r_cfg.json()

        r_alice = client.post("/api/v1/auth/google", json={
            "email": "alice.isolation.test@gmail.com",
            "full_name": "Alice Researcher",
        })
        assert r_alice.status_code == 200
        alice = r_alice.json()
        assert alice["auth_provider"] == "google"
        assert "." in alice["session_token"]  # Signed HMAC token format: payload.sig
        headers_alice = {
            "Authorization": f"Bearer {alice['session_token']}",
        }

        r_bob = client.post("/api/v1/auth/google", json={
            "email": "bob.isolation.test@gmail.com",
            "full_name": "Bob Reviewer",
        })
        assert r_bob.status_code == 200
        bob = r_bob.json()
        assert bob["user_id"] != alice["user_id"]
        assert bob["default_project_id"] != alice["default_project_id"]
        headers_bob = {
            "Authorization": f"Bearer {bob['session_token']}",
        }

        # Security check: forged/tampered Bearer tokens must fail with 401
        assert client.get(
            "/api/v1/dashboard",
            headers={"Authorization": f"Bearer {alice['session_token'][:-4]}AAAA"},
        ).status_code == 401
        # Security check: legacy insecure publisher/login endpoint is removed
        assert client.post("/api/v1/auth/publisher/login", json={
            "full_name": "Attacker",
            "email": "attacker@example.com",
            "access_code": "wrong",
        }).status_code in (404, 405)

        # Alice uploads a private CSV
        csv_lines = ["f1,f2,target\n"] + [
            f"{i * 0.1},{i % 5},{i % 2}\n" for i in range(40)
        ]
        r_up = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("alice_private_test.csv", "".join(csv_lines).encode("utf-8"), "text/csv")},
            headers=headers_alice,
        )
        assert r_up.status_code == 200
        alice_ds_id = r_up.json()["dataset_id"]
        assert alice_ds_id.startswith(f"csv:u{alice['user_id']}:")

        # Alice sees her CSV, Bob does NOT
        ds_alice = [d["id"] for d in client.get("/api/v1/datasets", headers=headers_alice).json()["datasets"]]
        ds_bob = [d["id"] for d in client.get("/api/v1/datasets", headers=headers_bob).json()["datasets"]]
        assert alice_ds_id in ds_alice
        assert alice_ds_id not in ds_bob
        assert "diabetes_clinical" in ds_alice
        assert "diabetes_clinical" in ds_bob

        # Bob cannot inspect Alice's private CSV
        r_bob_inspect = client.get(f"/api/v1/datasets/{alice_ds_id}/inspect", headers=headers_bob)
        assert r_bob_inspect.status_code == 404

        # Alice runs an experiment
        r_exp = client.post(
            "/api/v1/experiments/run",
            json={
                "statement": "Random Forest beats Logistic Regression on Alice private CSV",
                "baseline_model": "logistic_regression",
                "challenger_model": "random_forest",
                "dataset_name": alice_ds_id,
                "target_metric": "accuracy",
                "project_id": alice["default_project_id"],
            },
            headers=headers_alice,
        )
        assert r_exp.status_code == 200
        alice_exp_id = r_exp.json()["experiment_id"]

        # Alice sees 1 experiment; Bob sees 0
        dash_alice = client.get("/api/v1/dashboard", headers=headers_alice).json()
        dash_bob = client.get("/api/v1/dashboard", headers=headers_bob).json()
        assert any(e["experiment_id"] == alice_exp_id for e in dash_alice["recent_experiments"])
        assert all(e["experiment_id"] != alice_exp_id for e in dash_bob["recent_experiments"])

        # Bob cannot read Alice's experiment directly or see it in Knowledge Graph
        assert client.get(f"/api/v1/experiments/{alice_exp_id}", headers=headers_bob).status_code == 404
        kg_bob = client.get(f"/api/v1/knowledge-graph?dataset_id={alice_ds_id}", headers=headers_bob).json()
        assert kg_bob["stats"]["edge_count"] == 0

        # Cleanup
        assert client.delete(f"/api/v1/experiments/{alice_exp_id}", headers=headers_alice).status_code == 200
        alice_dir = DatasetManager.get_user_csv_dir(alice["user_id"])
        if os.path.exists(alice_dir):
            shutil.rmtree(alice_dir, ignore_errors=True)
