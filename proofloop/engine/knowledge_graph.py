"""
Evidence Knowledge Graph Engine for PROOFLOOP AI.
Connects Datasets <-> Claims <-> Models <-> Implicated Features <-> Flaw Audits <-> Verdicts <-> Human Sign-Offs
inside SQLAlchemy tables (`graph_nodes`, `graph_edges`) and produces layered coordinates for UI SVG rendering.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

from proofloop.database.models import (
    ExperimentRecord,
    GraphEdgeRecord,
    GraphNodeRecord,
    HumanReviewRecord,
    HypothesisRecord,
    ProjectRecord,
)


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.:-]+", "_", str(text).strip())[:72]


class KnowledgeGraphEngine:
    """Persists and queries the cross-experiment provenance & causal knowledge graph."""

    @staticmethod
    def _upsert_node(
        db: Session,
        node_id: str,
        node_type: str,
        label: str,
        dataset_key: Optional[str],
        properties: Optional[Dict[str, Any]] = None,
    ) -> GraphNodeRecord:
        existing = db.query(GraphNodeRecord).filter(GraphNodeRecord.id == node_id).first()
        if existing:
            merged = dict(existing.properties_json or {})
            merged.update(properties or {})
            existing.label = label[:256]
            existing.properties_json = merged
            return existing
        node = GraphNodeRecord(
            id=node_id,
            node_type=node_type,
            label=label[:256],
            dataset_key=dataset_key,
            properties_json=properties or {},
        )
        db.add(node)
        db.flush()
        return node

    @staticmethod
    def _add_edge(
        db: Session,
        source_id: str,
        target_id: str,
        relation: str,
        dataset_key: Optional[str],
        experiment_id: str,
        weight: float = 1.0,
        properties: Optional[Dict[str, Any]] = None,
    ):
        db.add(GraphEdgeRecord(
            source_id=source_id,
            target_id=target_id,
            relation=relation,
            weight=weight,
            dataset_key=dataset_key,
            experiment_id=experiment_id,
            properties_json=properties or {},
        ))

    @staticmethod
    def sync_experiment_to_graph(db: Session, exp_rec: ExperimentRecord) -> None:
        """Indexes an experiment and its hypotheses, models, flaws, features, and human reviews into the Graph."""
        hyp = exp_rec.hypothesis
        if not hyp:
            return
        ds_key = hyp.dataset_key
        exp_id = exp_rec.id

        # Remove prior edges owned by this experiment_id so re-runs / interventions stay atomic
        db.query(GraphEdgeRecord).filter(GraphEdgeRecord.experiment_id == exp_id).delete()

        ds_id = f"ds:{_slug(ds_key)}"
        claim_id = f"claim:{_slug(hyp.id)}"
        base_id = f"model:{_slug(hyp.baseline_model)}"
        chal_id = f"model:{_slug(hyp.challenger_model)}"
        verdict_id = f"verdict:{_slug(exp_id)}"

        KnowledgeGraphEngine._upsert_node(
            db, ds_id, "Dataset",
            exp_rec.dataset.display_name if exp_rec.dataset else ds_key,
            ds_key,
            {"samples": exp_rec.dataset.n_samples if exp_rec.dataset else 0, "features": exp_rec.dataset.n_features if exp_rec.dataset else 0},
        )
        KnowledgeGraphEngine._upsert_node(
            db, claim_id, "Claim", f"{hyp.id}: {hyp.statement[:72]}",
            ds_key, {"metric": hyp.target_metric, "statement": hyp.statement},
        )
        KnowledgeGraphEngine._upsert_node(db, base_id, "Model", hyp.baseline_model, None, {"role": "baseline"})
        KnowledgeGraphEngine._upsert_node(db, chal_id, "Model", hyp.challenger_model, None, {"role": "challenger"})
        KnowledgeGraphEngine._upsert_node(
            db, verdict_id, "Verdict",
            f"{exp_rec.verdict} ({exp_rec.reliability_score}/100)",
            ds_key,
            {
                "experiment_id": exp_id,
                "verdict": exp_rec.verdict,
                "score": exp_rec.reliability_score,
                "iteration": exp_rec.iteration,
                "mean_delta": round(float(exp_rec.verification.mean_difference), 4) if exp_rec.verification else 0.0,
            },
        )

        KnowledgeGraphEngine._add_edge(db, claim_id, ds_id, "TESTED_ON", ds_key, exp_id)
        KnowledgeGraphEngine._add_edge(db, chal_id, claim_id, "EVALUATED_IN", ds_key, exp_id)
        KnowledgeGraphEngine._add_edge(db, chal_id, base_id, "COMPARED_AGAINST", ds_key, exp_id,
                                       weight=abs(float(exp_rec.verification.mean_difference)) if exp_rec.verification else 1.0)
        KnowledgeGraphEngine._add_edge(db, claim_id, verdict_id, "YIELDED_VERDICT", ds_key, exp_id)

        # Link implicated flaws and features
        for ch in exp_rec.challenges:
            details = ch.details_json or {}
            if not ch.passed:
                flaw_id = f"flaw:{_slug(ds_key)}:{_slug(ch.test_name)}"
                KnowledgeGraphEngine._upsert_node(
                    db, flaw_id, "ChallengeFailure", ch.test_name, ds_key, {"severity": ch.severity}
                )
                KnowledgeGraphEngine._add_edge(db, verdict_id, flaw_id, "FLAGGED_BY", ds_key, exp_id)

                for col in (details.get("flagged_column_names") or []) + (details.get("future_lead_columns") or []):
                    feat_id = f"feat:{_slug(ds_key)}:{_slug(col)}"
                    KnowledgeGraphEngine._upsert_node(db, feat_id, "Feature", str(col), ds_key, {"leaked": True})
                    KnowledgeGraphEngine._add_edge(db, flaw_id, feat_id, "IMPLICATES", ds_key, exp_id)

            # Top causal / attributed feature
            top_feat = details.get("top_feature")
            if top_feat and top_feat != "none":
                feat_id = f"feat:{_slug(ds_key)}:{_slug(top_feat)}"
                KnowledgeGraphEngine._upsert_node(db, feat_id, "Feature", str(top_feat), ds_key, {"attributed": True})
                KnowledgeGraphEngine._add_edge(db, claim_id, feat_id, "RELIES_ON", ds_key, exp_id)

        # Human reviews
        for hr in exp_rec.human_reviews:
            rev_id = f"human:{_slug(hr.reviewer_email)}"
            KnowledgeGraphEngine._upsert_node(db, rev_id, "HumanReviewer", hr.reviewer_name, None, {"email": hr.reviewer_email})
            KnowledgeGraphEngine._add_edge(db, rev_id, verdict_id, f"HUMAN_{hr.action}", ds_key, exp_id, properties={"rationale": hr.rationale})

        db.flush()

    @staticmethod
    def query_knowledge_graph(db: Session, dataset_id: Optional[str] = None, project_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """Returns graph nodes and edges with precomputed layered coordinates for clean SVG display."""
        # Backfill any unsynced experiments cleanly
        exp_q = db.query(ExperimentRecord)
        if project_ids:
            exp_q = (
                exp_q.join(HypothesisRecord, ExperimentRecord.hypothesis_id == HypothesisRecord.id)
                .filter(HypothesisRecord.project_id.in_(project_ids))
            )
        exps = exp_q.all()
        synced_exps = {r[0] for r in db.query(GraphEdgeRecord.experiment_id).distinct().all() if r[0]}
        dirty = False
        for e in exps:
            if e.id not in synced_exps:
                KnowledgeGraphEngine.sync_experiment_to_graph(db, e)
                dirty = True
        if dirty:
            db.commit()

        edge_q = db.query(GraphEdgeRecord)
        if project_ids:
            # Only show edges from the user's experiments
            user_exp_ids = [e.id for e in exps]
            if user_exp_ids:
                edge_q = edge_q.filter(GraphEdgeRecord.experiment_id.in_(user_exp_ids))
            else:
                edge_q = edge_q.filter(GraphEdgeRecord.experiment_id == "__none__")
        if dataset_id:
            edge_q = edge_q.filter(GraphEdgeRecord.dataset_key == dataset_id)
        edges = edge_q.order_by(GraphEdgeRecord.id.desc()).limit(120).all()

        node_ids = set()
        for e in edges:
            node_ids.add(e.source_id)
            node_ids.add(e.target_id)
        if not node_ids and dataset_id:
            # Show dataset node even before first experiment
            ds_nodes = db.query(GraphNodeRecord).filter(GraphNodeRecord.dataset_key == dataset_id).all()
            nodes = ds_nodes
        elif node_ids:
            nodes = db.query(GraphNodeRecord).filter(GraphNodeRecord.id.in_(list(node_ids))).all()
        else:
            nodes = []

        # Deterministic column layout by node_type for crystal-clear SVG visualization
        col_order = {
            "Dataset": 0,
            "Feature": 1,
            "Model": 1,
            "Claim": 2,
            "Verdict": 3,
            "ChallengeFailure": 4,
            "HumanReviewer": 4,
        }
        buckets: Dict[int, List[GraphNodeRecord]] = {i: [] for i in range(5)}
        for n in nodes:
            col = col_order.get(n.node_type, 2)
            buckets[col].append(n)

        svg_w, svg_h = 880, 380
        col_x = [85, 255, 445, 635, 795]
        laid_out_nodes: List[Dict[str, Any]] = []
        for col, items in buckets.items():
            items.sort(key=lambda n: (n.node_type, n.id))
            count = len(items)
            for idx, n in enumerate(items):
                y = svg_h / 2.0 if count == 1 else (48.0 + idx * ((svg_h - 96.0) / max(1, count - 1)))
                laid_out_nodes.append({
                    "id": n.id,
                    "node_type": n.node_type,
                    "label": n.label,
                    "dataset_key": n.dataset_key,
                    "properties": n.properties_json or {},
                    "x": round(col_x[col], 1),
                    "y": round(y, 1),
                })

        return {
            "dataset_id": dataset_id,
            "nodes": laid_out_nodes,
            "edges": [
                {
                    "id": e.id,
                    "source": e.source_id,
                    "target": e.target_id,
                    "relation": e.relation,
                    "experiment_id": e.experiment_id,
                    "properties": e.properties_json or {},
                }
                for e in edges
            ],
            "stats": {
                "node_count": len(laid_out_nodes),
                "edge_count": len(edges),
            },
        }
