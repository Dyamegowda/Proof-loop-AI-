import React, { useState } from 'react';
import { Network, RefreshCw } from 'lucide-react';

const NODE_COLORS = {
  Dataset: { fill: '#eff6ff', stroke: '#2563eb', text: '#1d4ed8' },
  Model: { fill: '#f0fdfa', stroke: '#0f766e', text: '#0f766e' },
  Feature: { fill: '#fffbeb', stroke: '#d97706', text: '#92400e' },
  Claim: { fill: '#f5f3ff', stroke: '#6f49d8', text: '#5b21b6' },
  Verdict: { fill: '#f0fdf4', stroke: '#2f855a', text: '#166534' },
  ChallengeFailure: { fill: '#fef2f2', stroke: '#d94b38', text: '#991b1b' },
  HumanReviewer: { fill: '#f3f4f6', stroke: '#111827', text: '#111827' },
};

function getNodeColors(node) {
  if (node.node_type === 'Feature' && node.properties?.leaked) {
    return { fill: '#fef2f2', stroke: '#d94b38', text: '#991b1b' };
  }
  if (node.node_type === 'Verdict') {
    const v = node.properties?.verdict;
    if (v === 'FALSIFIED') return { fill: '#fef2f2', stroke: '#d94b38', text: '#991b1b' };
    if (v === 'INCONCLUSIVE') return { fill: '#fffbeb', stroke: '#d97706', text: '#92400e' };
  }
  return NODE_COLORS[node.node_type] || { fill: '#f9fafb', stroke: '#6b7280', text: '#374151' };
}

export function KnowledgeGraphView({ graph, onRefresh, scopeAll, onToggleScope, activeDatasetId }) {
  const [selectedNodeId, setSelectedNodeId] = useState(null);

  const nodes = graph?.nodes || [];
  const edges = graph?.edges || [];
  const nodeMap = {};
  nodes.forEach((n) => {
    nodeMap[n.id] = n;
  });

  const selectedNode = selectedNodeId ? nodeMap[selectedNodeId] : null;
  const connectedEdges = selectedNode
    ? edges.filter((e) => e.source === selectedNode.id || e.target === selectedNode.id)
    : [];

  return (
    <div className="card" style={{ marginBottom: 20 }}>
      <div className="card-header-flex">
        <div className="card-title">
          <Network size={17} color="#6f49d8" />
          Evidence Knowledge Graph ({scopeAll ? 'All Lab Datasets' : `Dataset: ${activeDatasetId}`})
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
          <span className="tool-pill tool-pill-neutral">
            {nodes.length} Nodes · {edges.length} Edges
          </span>
          <button
            type="button"
            className={`btn ${scopeAll ? 'btn-primary' : ''}`}
            onClick={onToggleScope}
            style={{ padding: '6px 12px', fontSize: 12 }}
          >
            {scopeAll ? `Lock to ${activeDatasetId}` : 'Show Cross-Dataset Links'}
          </button>
          <button
            type="button"
            className="btn"
            onClick={onRefresh}
            style={{ padding: '6px 10px', fontSize: 12 }}
          >
            <RefreshCw size={13} /> Refresh
          </button>
        </div>
      </div>

      {nodes.length === 0 ? (
        <div className="empty-chart">
          Run at least one verification experiment to populate Evidence Knowledge Graph nodes and lineage edges.
        </div>
      ) : (
        <div className="kg-layout">
          <div className="kg-canvas-wrap">
            <svg viewBox="0 0 880 380" className="responsive-svg" style={{ minHeight: 300 }}>
              <defs>
                <marker id="kg-arrow" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">
                  <polygon points="0 0, 8 3, 0 6" fill="#9ca3af" />
                </marker>
                <marker id="kg-arrow-active" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">
                  <polygon points="0 0, 8 3, 0 6" fill="#2563eb" />
                </marker>
              </defs>

              {['Dataset', 'Features & Models', 'Research Claims', 'Verdicts', 'Flaws & Reviewers'].map((hdr, idx) => {
                const colX = [85, 255, 445, 635, 795][idx];
                return (
                  <text key={hdr} x={colX} y="20" textAnchor="middle" fill="#9ca3af" fontSize="10" fontWeight="700">
                    {hdr.toUpperCase()}
                  </text>
                );
              })}

              {edges.map((e, idx) => {
                const src = nodeMap[e.source];
                const dst = nodeMap[e.target];
                if (!src || !dst) return null;
                const isLit = selectedNode && (e.source === selectedNode.id || e.target === selectedNode.id);
                const stroke = isLit ? '#2563eb' : e.relation.includes('FLAGGED') || e.relation.includes('IMPLICATES') ? '#f87171' : '#cbd5e1';
                return (
                  <g key={e.id ?? idx}>
                    <line
                      x1={src.x}
                      y1={src.y}
                      x2={dst.x}
                      y2={dst.y}
                      stroke={stroke}
                      strokeWidth={isLit ? 2.4 : 1.4}
                      strokeDasharray={e.relation.startsWith('HUMAN_') ? '4 3' : undefined}
                      markerEnd={isLit ? 'url(#kg-arrow-active)' : 'url(#kg-arrow)'}
                    />
                  </g>
                );
              })}

              {nodes.map((n) => {
                const pal = getNodeColors(n);
                const isSel = selectedNodeId === n.id;
                const shortLbl = n.label.length > 22 ? `${n.label.slice(0, 20)}…` : n.label;
                return (
                  <g
                    key={n.id}
                    style={{ cursor: 'pointer' }}
                    onClick={() => setSelectedNodeId(isSel ? null : n.id)}
                  >
                    <rect
                      x={n.x - 66}
                      y={n.y - 18}
                      width="132"
                      height="36"
                      rx="10"
                      fill={pal.fill}
                      stroke={isSel ? '#111827' : pal.stroke}
                      strokeWidth={isSel ? 2.5 : 1.5}
                    />
                    <text
                      x={n.x}
                      y={n.y - 3}
                      textAnchor="middle"
                      fill={pal.text}
                      fontSize="8.5"
                      fontWeight="700"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {n.node_type.toUpperCase()}
                    </text>
                    <text x={n.x} y={n.y + 11} textAnchor="middle" fill="#111827" fontSize="10" fontWeight="600">
                      {shortLbl}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          <div className="kg-inspector">
            <div style={{ fontWeight: 700, fontSize: 13, marginBottom: 8 }}>
              {selectedNode ? `${selectedNode.node_type}: ${selectedNode.label}` : 'Click any Graph Node'}
            </div>
            {selectedNode ? (
              <>
                <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 8 }}>
                  ID: {selectedNode.id}
                </div>
                {Object.keys(selectedNode.properties || {}).length > 0 && (
                  <pre className="kg-props mono">{JSON.stringify(selectedNode.properties, null, 2)}</pre>
                )}
                <div style={{ fontWeight: 600, fontSize: 12, marginTop: 10, marginBottom: 6 }}>
                  Connected Evidence Links ({connectedEdges.length}):
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  {connectedEdges.slice(0, 8).map((ce, i) => (
                    <div key={i} className="mono" style={{ fontSize: 11, background: '#ffffff', padding: '6px 8px', borderRadius: 8, border: '1px solid var(--border)' }}>
                      {nodeMap[ce.source]?.label || ce.source} → <strong>{ce.relation}</strong> → {nodeMap[ce.target]?.label || ce.target}
                    </div>
                  ))}
                </div>
              </>
            ) : (
              <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', lineHeight: 1.55 }}>
                Inspect how datasets, features, research claims, causal failures, and signed publisher verdicts link together across runs.
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
