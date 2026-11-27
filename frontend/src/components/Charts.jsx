import React from 'react';

export function SparklineAreaChart({ values = [], tone = 'green', height = 62 }) {
  const clean = (values && values.length >= 2 ? values : [0.7, 0.75, 0.72, 0.82, 0.88, 0.92]).map(Number);
  const width = 220;
  const pad = 6;
  const minV = Math.min(...clean);
  const maxV = Math.max(...clean);
  const span = Math.max(1e-4, maxV - minV);
  const xStep = (width - pad * 2) / Math.max(1, clean.length - 1);
  const yPos = (v) => pad + (height - pad * 2) * (1 - (v - minV) / span);

  const pts = clean.map((v, i) => [pad + i * xStep, yPos(v)]);
  const linePath = pts
    .map((p, idx) => (idx === 0 ? `M ${p[0].toFixed(1)} ${p[1].toFixed(1)}` : `L ${p[0].toFixed(1)} ${p[1].toFixed(1)}`))
    .join(' ');
  const areaPath = `${linePath} L ${pts[pts.length - 1][0].toFixed(1)} ${height} L ${pts[0][0].toFixed(1)} ${height} Z`;

  const stroke = tone === 'red' ? '#d94b38' : '#3a8e4c';
  const gradId = `spark_${tone}_${clean.length}`;

  return (
    <svg width="220" height={height} viewBox={`0 0 ${width} ${height}`} style={{ flexShrink: 0 }}>
      <defs>
        <linearGradient id={gradId} x1="0" x2="0" y1="0" y2="1">
          <stop offset="0%" stopColor={stroke} stopOpacity="0.22" />
          <stop offset="100%" stopColor={stroke} stopOpacity="0.0" />
        </linearGradient>
      </defs>
      <path d={areaPath} fill={`url(#${gradId})`} />
      <path d={linePath} fill="none" stroke={stroke} strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function ReliabilityGauge({ score = 0, verdict = 'INCONCLUSIVE' }) {
  const radius = 54;
  const circumference = 2 * Math.PI * radius;
  const clamped = Math.max(0, Math.min(100, score));
  const offset = circumference - (clamped / 100) * circumference;

  const colorMap = {
    SUPPORTED: '#2f855a',
    FALSIFIED: '#d94b38',
    INCONCLUSIVE: '#d97706',
  };
  const strokeColor = colorMap[verdict] || '#2563eb';

  return (
    <div className="gauge-wrap">
      <svg width="144" height="144" viewBox="0 0 144 144">
        <circle
          cx="72"
          cy="72"
          r={radius}
          fill="none"
          stroke="#eaecf0"
          strokeWidth="12"
        />
        <circle
          cx="72"
          cy="72"
          r={radius}
          fill="none"
          stroke={strokeColor}
          strokeWidth="12"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          strokeLinecap="round"
          transform="rotate(-90 72 72)"
        />
        <text
          x="72"
          y="69"
          textAnchor="middle"
          fill="#111111"
          fontSize="24"
          fontWeight="800"
          fontFamily="JetBrains Mono, monospace"
        >
          {clamped.toFixed(0)}
        </text>
        <text
          x="72"
          y="89"
          textAnchor="middle"
          fill="#6b7280"
          fontSize="11"
          fontWeight="600"
        >
          / 100 SCORE
        </text>
      </svg>
    </div>
  );
}

export function SeedComparisonChart({ records = [] }) {
  if (!records || records.length === 0) {
    return <div className="empty-chart">No per-seed perturbation records available.</div>;
  }

  const width = 640;
  const height = 220;
  const pad = { top: 24, right: 20, bottom: 34, left: 48 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  const allVals = records.flatMap((r) => [r.baseline, r.challenger]);
  const minV = Math.max(0, Math.min(...allVals) - 0.05);
  const maxV = Math.min(1.0, Math.max(...allVals) + 0.03);
  const range = Math.max(0.05, maxV - minV);

  const xStep = innerW / Math.max(1, records.length - 1);
  const yPos = (val) => pad.top + innerH - ((val - minV) / range) * innerH;

  const basePts = records.map((r, i) => `${pad.left + i * xStep},${yPos(r.baseline)}`).join(' ');
  const chalPts = records.map((r, i) => `${pad.left + i * xStep},${yPos(r.challenger)}`).join(' ');

  return (
    <div className="svg-chart-box">
      <svg viewBox={`0 0 ${width} ${height}`} className="responsive-svg">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const val = minV + t * range;
          const y = yPos(val);
          return (
            <g key={t}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#edf0f4" />
              <text x={pad.left - 8} y={y + 4} textAnchor="end" fill="#6b7280" fontSize="10" fontFamily="JetBrains Mono">
                {(val * 100).toFixed(1)}%
              </text>
            </g>
          );
        })}
        <polyline fill="none" stroke="#9ca3af" strokeWidth="2.2" strokeDasharray="5 4" points={basePts} />
        <polyline fill="none" stroke="#2563eb" strokeWidth="2.8" points={chalPts} />
        {records.map((r, i) => {
          const cx = pad.left + i * xStep;
          const reversed = r.challenger < r.baseline;
          return (
            <g key={r.seed}>
              <circle cx={cx} cy={yPos(r.baseline)} r="4" fill="#6b7280" />
              <circle
                cx={cx}
                cy={yPos(r.challenger)}
                r="5"
                fill={reversed ? '#d94b38' : '#2f855a'}
                stroke="#ffffff"
                strokeWidth="1.5"
              />
              <text x={cx} y={height - 10} textAnchor="middle" fill="#6b7280" fontSize="10" fontFamily="JetBrains Mono">
                s{r.seed}
              </text>
            </g>
          );
        })}
      </svg>
      <div className="chart-legend">
        <span><i className="dot dot-base" /> Baseline Model</span>
        <span><i className="dot dot-chal" /> Challenger (Pass)</span>
        <span><i className="dot dot-rev" /> Seed Reversal</span>
      </div>
    </div>
  );
}

export function BootstrapCIChart({ lower = 0, upper = 0, mean = 0, crossesZero = true }) {
  const width = 560;
  const height = 110;
  const padL = 36;
  const padR = 36;
  const innerW = width - padL - padR;

  const minBound = Math.min(-0.08, lower - 0.03);
  const maxBound = Math.max(0.08, upper + 0.03);
  const span = Math.max(0.05, maxBound - minBound);
  const xOf = (val) => padL + ((val - minBound) / span) * innerW;

  const zeroX = xOf(0);
  const lowX = xOf(lower);
  const highX = xOf(upper);
  const meanX = xOf(mean);
  const barColor = crossesZero ? '#d97706' : '#2f855a';

  return (
    <div className="svg-chart-box">
      <svg viewBox={`0 0 ${width} ${height}`} className="responsive-svg">
        <line x1={padL} y1="54" x2={width - padR} y2="54" stroke="#e5e7eb" strokeWidth="2" />
        <line x1={zeroX} y1="18" x2={zeroX} y2="84" stroke="#d94b38" strokeWidth="2" strokeDasharray="4 3" />
        <text x={zeroX} y="13" textAnchor="middle" fill="#c94a38" fontSize="10" fontWeight="700" fontFamily="JetBrains Mono">
          Null (0.0)
        </text>
        <rect
          x={Math.min(lowX, highX)}
          y="42"
          width={Math.max(4, Math.abs(highX - lowX))}
          height="24"
          rx="6"
          fill={barColor}
          fillOpacity="0.20"
          stroke={barColor}
          strokeWidth="2"
        />
        <circle cx={meanX} cy="54" r="6" fill={barColor} stroke="#ffffff" strokeWidth="2" />
        <text x={lowX} y="88" textAnchor="middle" fill="#4b5563" fontSize="10" fontFamily="JetBrains Mono">
          [{(lower * 100).toFixed(2)}%
        </text>
        <text x={meanX} y="34" textAnchor="middle" fill="#111111" fontSize="11" fontWeight="700" fontFamily="JetBrains Mono">
          Δ {(mean * 100).toFixed(2)}%
        </text>
        <text x={highX} y="88" textAnchor="middle" fill="#4b5563" fontSize="10" fontFamily="JetBrains Mono">
          {(upper * 100).toFixed(2)}%]
        </text>
      </svg>
    </div>
  );
}

export function NoiseCurveChart({ curve = [] }) {
  if (!curve || curve.length === 0) {
    return <div className="empty-chart">No noise degradation curve recorded.</div>;
  }

  const width = 460;
  const height = 180;
  const pad = { top: 20, right: 24, bottom: 32, left: 46 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  const yPos = (val) => pad.top + innerH - Math.max(0, Math.min(1, val)) * innerH;
  const xStep = innerW / Math.max(1, curve.length - 1);

  const pts = curve.map((c, i) => `${pad.left + i * xStep},${yPos(c.score)}`).join(' ');

  return (
    <div className="svg-chart-box">
      <svg viewBox={`0 0 ${width} ${height}`} className="responsive-svg">
        {[0.25, 0.5, 0.75, 1.0].map((v) => (
          <g key={v}>
            <line x1={pad.left} y1={yPos(v)} x2={width - pad.right} y2={yPos(v)} stroke="#edf0f4" />
            <text x={pad.left - 8} y={yPos(v) + 4} textAnchor="end" fill="#6b7280" fontSize="10" fontFamily="JetBrains Mono">
              {(v * 100).toFixed(0)}%
            </text>
          </g>
        ))}
        <polyline fill="none" stroke="#7c3aed" strokeWidth="2.8" points={pts} />
        {curve.map((c, i) => {
          const cx = pad.left + i * xStep;
          return (
            <g key={c.sigma}>
              <circle cx={cx} cy={yPos(c.score)} r="5" fill="#8b5cf6" stroke="#ffffff" strokeWidth="1.5" />
              <text x={cx} y={height - 10} textAnchor="middle" fill="#6b7280" fontSize="10" fontFamily="JetBrains Mono">
                σ={c.sigma}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function EValueTrajectoryChart({ trajectory = [], threshold = 20.0 }) {
  if (!trajectory || trajectory.length === 0) {
    return <div className="empty-chart">No sequential E-value trajectory recorded.</div>;
  }

  const width = 520;
  const height = 190;
  const pad = { top: 22, right: 24, bottom: 32, left: 52 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  const logVals = trajectory.map((t) => Math.log10(Math.max(0.05, t.cumulative_e_value)));
  const threshLog = Math.log10(Math.max(1.1, threshold));
  const minL = Math.min(-1.0, ...logVals);
  const maxL = Math.max(threshLog + 0.5, ...logVals);
  const span = Math.max(1.0, maxL - minL);

  const yPos = (logV) => pad.top + innerH - ((logV - minL) / span) * innerH;
  const xStep = innerW / Math.max(1, trajectory.length - 1);

  const pts = trajectory
    .map((t, i) => `${pad.left + i * xStep},${yPos(Math.log10(Math.max(0.05, t.cumulative_e_value)))}`)
    .join(' ');
  const threshY = yPos(threshLog);

  return (
    <div className="svg-chart-box">
      <svg viewBox={`0 0 ${width} ${height}`} className="responsive-svg">
        <line x1={pad.left} y1={threshY} x2={width - pad.right} y2={threshY} stroke="#2f855a" strokeWidth="1.8" strokeDasharray="5 4" />
        <text x={width - pad.right} y={threshY - 5} textAnchor="end" fill="#2f855a" fontSize="10" fontWeight="700" fontFamily="JetBrains Mono">
          1/α = {threshold.toFixed(0)} Threshold
        </text>
        <line x1={pad.left} y1={yPos(0)} x2={width - pad.right} y2={yPos(0)} stroke="#e5e7eb" />
        <text x={pad.left - 8} y={yPos(0) + 4} textAnchor="end" fill="#6b7280" fontSize="10" fontFamily="JetBrains Mono">
          E=1
        </text>
        <polyline fill="none" stroke="#2563eb" strokeWidth="2.8" points={pts} />
        {trajectory.map((t, i) => {
          const cx = pad.left + i * xStep;
          const cy = yPos(Math.log10(Math.max(0.05, t.cumulative_e_value)));
          const passed = t.cumulative_e_value >= threshold;
          return (
            <g key={t.step}>
              <circle cx={cx} cy={cy} r="4.5" fill={passed ? '#2f855a' : '#2563eb'} stroke="#ffffff" strokeWidth="1.5" />
              <text x={cx} y={height - 10} textAnchor="middle" fill="#6b7280" fontSize="10" fontFamily="JetBrains Mono">
                t{t.step}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function CalibrationCurveChart({ bins = [] }) {
  if (!bins || bins.length === 0) {
    return <div className="empty-chart">Calibration bins unavailable for this model/task.</div>;
  }

  const width = 420;
  const height = 200;
  const pad = { top: 18, right: 24, bottom: 32, left: 46 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  const xPos = (v) => pad.left + v * innerW;
  const yPos = (v) => pad.top + innerH - v * innerH;
  const pts = bins.map((b) => `${xPos(b.mean_predicted_prob)},${yPos(b.fraction_of_positives)}`).join(' ');

  return (
    <div className="svg-chart-box">
      <svg viewBox={`0 0 ${width} ${height}`} className="responsive-svg">
        <line x1={xPos(0)} y1={yPos(0)} x2={xPos(1)} y2={yPos(1)} stroke="#cbd5e1" strokeDasharray="4 4" strokeWidth="1.5" />
        <polyline fill="none" stroke="#d97706" strokeWidth="2.8" points={pts} />
        {bins.map((b, idx) => (
          <circle
            key={idx}
            cx={xPos(b.mean_predicted_prob)}
            cy={yPos(b.fraction_of_positives)}
            r="4.5"
            fill="#f59e0b"
            stroke="#ffffff"
            strokeWidth="1.5"
          />
        ))}
        <text x={pad.left} y={height - 10} fill="#6b7280" fontSize="10" fontFamily="JetBrains Mono">0.0</text>
        <text x={width - pad.right} y={height - 10} textAnchor="end" fill="#6b7280" fontSize="10" fontFamily="JetBrains Mono">1.0 (Predicted Prob)</text>
        <text x={pad.left - 8} y={pad.top + 8} textAnchor="end" fill="#6b7280" fontSize="10" fontFamily="JetBrains Mono">1.0</text>
      </svg>
    </div>
  );
}

export function FoldDeltaDistributionChart({ records = [] }) {
  if (!records || records.length === 0) {
    return <div className="empty-chart">No paired seed/fold delta distribution available.</div>;
  }

  const width = 560;
  const rowH = 22;
  const top = 22;
  const bottom = 14;
  const left = 58;
  const right = 68;
  const height = top + records.length * rowH + bottom;
  const plotW = width - left - right;
  const maxAbs = Math.max(...records.map((r) => Math.abs(r.delta || 0)), 0.01) * 1.15;
  const zeroX = left + plotW / 2;
  const half = plotW / 2 - 6;
  const xOf = (v) => zeroX + (v / maxAbs) * half;

  return (
    <div className="svg-chart-box">
      <svg viewBox={`0 0 ${width} ${height}`} className="responsive-svg">
        <line x1={zeroX} y1={top - 6} x2={zeroX} y2={height - bottom} stroke="#cbd5e1" strokeWidth="1.5" />
        <text x={zeroX} y={12} textAnchor="middle" fill="#6b7280" fontSize="10" fontFamily="JetBrains Mono">0.0</text>
        {records.map((r, i) => {
          const d = Number(r.delta || 0);
          const y = top + i * rowH;
          const barW = Math.max(2, Math.abs(xOf(d) - zeroX));
          const x = d >= 0 ? zeroX : zeroX - barW;
          const color = d > 0 ? '#2f855a' : d < 0 ? '#d94b38' : '#9ca3af';
          return (
            <g key={r.seed ?? i}>
              <text x={left - 8} y={y + 13} textAnchor="end" fill="#6b7280" fontSize="10" fontFamily="JetBrains Mono">
                s{r.seed}
              </text>
              <rect x={x} y={y + 4} width={barW} height={11} rx="3" fill={color} fillOpacity="0.88" />
              <text x={width - right + 8} y={y + 13} fill={color} fontSize="10" fontWeight="600" fontFamily="JetBrains Mono">
                {d >= 0 ? '+' : ''}{d.toFixed(4)}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
