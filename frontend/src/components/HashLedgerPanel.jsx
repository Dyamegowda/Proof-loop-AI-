import React, { useState } from 'react';
import { CheckCircle2, Lock, ShieldCheck, XCircle } from 'lucide-react';

const GENESIS = '0'.repeat(64);

function canonicalizeFixed(value) {
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) return String(value);
    if (Object.is(value, -0)) return '0.000000';
    return value.toFixed(6);
  }
  if (Array.isArray(value)) return value.map(canonicalizeFixed);
  if (value && typeof value === 'object') {
    const out = {};
    for (const k of Object.keys(value).sort()) {
      out[k] = canonicalizeFixed(value[k]);
    }
    return out;
  }
  return value;
}

function canonicalHashBody(entry) {
  const raw = {
    kind: entry.kind,
    label: entry.label,
    payload: canonicalizeFixed(entry.payload ?? {}),
    prev_hash: entry.prev_hash,
  };
  const sorted = {};
  for (const k of Object.keys(raw).sort()) {
    sorted[k] = raw[k];
  }
  return JSON.stringify(sorted);
}

async function sha256Hex(text) {
  if (!globalThis.crypto?.subtle) {
    throw new Error('Web Crypto API is unavailable in this browser context.');
  }
  const buf = await globalThis.crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  return Array.from(new Uint8Array(buf))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

export function HashLedgerPanel({ entries = [], rootHash = '' }) {
  const [statuses, setStatuses] = useState({});
  const [summary, setSummary] = useState(null);
  const [verifying, setVerifying] = useState(false);

  const verifyChain = async () => {
    setVerifying(true);
    try {
      const next = {};
      let intact = 0;
      let mismatch = 0;
      let broken = 0;

      for (let i = 0; i < entries.length; i += 1) {
        const entry = entries[i];
        const expectedPrev = i === 0 ? GENESIS : entries[i - 1]?.hash || '';
        if (!entry.prev_hash || entry.prev_hash !== expectedPrev) {
          next[i] = 'broken';
          broken += 1;
          continue;
        }
        const computed = await sha256Hex(canonicalHashBody(entry));
        if (computed === entry.hash) {
          next[i] = 'intact';
          intact += 1;
        } else {
          next[i] = 'mismatch';
          mismatch += 1;
        }
      }
      setStatuses(next);
      if (entries.length === 0) {
        setSummary({ tone: 'warn', text: 'No chained ledger blocks present (legacy experiment record).' });
      } else if (broken > 0 || mismatch > 0) {
        setSummary({
          tone: 'bad',
          text: `Ledger tamper alert: ${broken} broken links, ${mismatch} payload hash mismatches.`,
        });
      } else {
        setSummary({
          tone: 'ok',
          text: `Cryptographically verified all ${intact}/${entries.length} blocks independently in browser (SHA-256 intact).`,
        });
      }
    } catch (err) {
      setSummary({ tone: 'warn', text: err.message });
    } finally {
      setVerifying(false);
    }
  };

  return (
    <div className="card" style={{ marginBottom: 20 }}>
      <div
        className="card-title"
        style={{ justifyContent: 'space-between', flexWrap: 'wrap', gap: 10 }}
      >
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
          <Lock size={16} color="#2563eb" />
          Tamper-Evident SHA-256 Hash-Chained Evidence Ledger ({entries.length} Blocks)
        </span>
        <button className="btn btn-primary" onClick={verifyChain} disabled={verifying || entries.length === 0}>
          <ShieldCheck size={14} />
          {verifying ? 'Verifying...' : 'Verify Chain in Browser'}
        </button>
      </div>

      {rootHash && (
        <div className="mono" style={{ fontSize: 12, color: 'var(--text-secondary)', marginBottom: 10 }}>
          Chain Root Hash: <span style={{ color: '#2563eb', fontWeight: 600 }}>{rootHash}</span>
        </div>
      )}

      {summary && (
        <div
          className={`alert ${summary.tone === 'ok' ? 'alert-success' : 'alert-error'}`}
          style={{ marginBottom: 12 }}
        >
          {summary.text}
        </div>
      )}

      {entries.length === 0 ? (
        <div style={{ color: 'var(--text-secondary)', fontSize: 13 }}>
          Run a new experiment to generate a live hash-chained cryptographic ledger.
        </div>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>Stage / Kind</th>
                <th>Label</th>
                <th>Prev Hash</th>
                <th>Block SHA-256</th>
                <th>Browser Check</th>
              </tr>
            </thead>
            <tbody>
              {entries.map((e, idx) => {
                const st = statuses[idx];
                return (
                  <tr key={e.seq || idx}>
                    <td className="mono">{e.seq || idx + 1}</td>
                    <td className="mono">{e.kind}</td>
                    <td className="mono">{e.label}</td>
                    <td className="mono" style={{ fontSize: 11 }}>{(e.prev_hash || '').slice(0, 14)}…</td>
                    <td className="mono" style={{ fontSize: 11, color: '#2563eb', fontWeight: 600 }}>{(e.hash || '').slice(0, 14)}…</td>
                    <td>
                      {!st ? (
                        <span className="badge badge-info">UNCHECKED</span>
                      ) : st === 'intact' ? (
                        <span className="badge badge-supported"><CheckCircle2 size={12} /> SHA-256 OK</span>
                      ) : (
                        <span className="badge badge-falsified"><XCircle size={12} /> {st.toUpperCase()}</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
