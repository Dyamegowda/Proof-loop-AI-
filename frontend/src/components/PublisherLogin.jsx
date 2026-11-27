import React, { useState } from 'react';
import { ArrowRight, CheckCircle2, Lock, ShieldCheck, Sparkles } from 'lucide-react';
import { api } from '../api';

export function PublisherLogin({ onAuthenticated }) {
  const [fullName, setFullName] = useState('Dr. Maya Lin');
  const [email, setEmail] = useState('maya.lin@icml-review.org');
  const [organization, setOrganization] = useState('ICML Verification Desk');
  const [accessCode, setAccessCode] = useState('PROOFLOOP-PUB');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');

  const submitCredentials = async (payload) => {
    setSubmitting(true);
    setError('');
    try {
      const session = await api.publisherLogin(payload);
      onAuthenticated(session);
    } catch (err) {
      if (err.message && err.message.toLowerCase().includes('method not allowed')) {
        setError(
          'Your running backend server is from before the update. Press Ctrl+C in PowerShell and re-run "serve --port 8000" to load the Publisher Login route.'
        );
      } else {
        setError(err.message);
      }
    } finally {
      setSubmitting(false);
    }
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    submitCredentials({
      full_name: fullName,
      email,
      organization,
      access_code: accessCode,
    });
  };

  return (
    <div className="login-shell">
      <div className="login-grid">
        <div className="login-hero-card">
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 18 }}>
              <div className="brand-mark" style={{ cursor: 'default' }}>PL</div>
              <div>
                <div style={{ fontWeight: 800, fontSize: 15, letterSpacing: '-0.01em' }}>PROOFLOOP AI</div>
                <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', fontWeight: 600 }}>
                  Publisher &amp; Peer-Review Verification Portal
                </div>
              </div>
            </div>

            <h1 className="hero-title" style={{ fontSize: 30, marginBottom: 10 }}>
              Audit every ML claim per dataset, without guesswork.
            </h1>
            <p style={{ fontSize: 14, color: 'var(--text-secondary)', lineHeight: 1.55 }}>
              Sign in as a publisher or reviewer to inspect datasets, run 15-vector Adversarial
              Self-Verification tests in <strong>Part 1</strong>, and examine dataset-isolated
              verdicts, statistics, and SHA-256 hash proofs in <strong>Part 2</strong>.
            </p>

            <div className="login-step-list">
              <div className="login-step-item">
                <div className="login-step-num">1</div>
                <div>
                  <div style={{ fontWeight: 700, fontSize: 13 }}>Publisher Workspace Sign-In</div>
                  <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                    Dedicated review desk &amp; persisted audit trail per editorial team.
                  </div>
                </div>
              </div>
              <div className="login-step-item">
                <div className="login-step-num">2</div>
                <div>
                  <div style={{ fontWeight: 700, fontSize: 13 }}>Part 1 — Dataset Inspection &amp; Testing</div>
                  <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                    Pick or upload a CSV dataset, preview rows &amp; leakage flags, then run tests locked to that dataset.
                  </div>
                </div>
              </div>
              <div className="login-step-item">
                <div className="login-step-num">3</div>
                <div>
                  <div style={{ fontWeight: 700, fontSize: 13 }}>Part 2 — Dataset-Scoped Results</div>
                  <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                    View verdicts, 15 attack checks, E-values, and hash ledgers filtered strictly to that dataset.
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginTop: 22 }}>
            <span className="tool-pill tool-pill-mint">
              <ShieldCheck size={13} /> 15 ASVL Probes
            </span>
            <span className="tool-pill tool-pill-neutral">32-Pt REFORMS</span>
            <span className="tool-pill tool-pill-neutral">SHA-256 Hash Ledger</span>
          </div>
        </div>

        <div className="card" style={{ padding: 32, display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
            <Lock size={16} color="#df6b3b" />
            <span style={{ fontSize: 12, fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.06em', color: '#df6b3b' }}>
              Publisher Authentication
            </span>
          </div>
          <h2 style={{ fontSize: 22, fontWeight: 700, letterSpacing: '-0.02em', marginBottom: 6 }}>
            Sign in to PROOFLOOP
          </h2>
          <p style={{ fontSize: 13, color: 'var(--text-secondary)', marginBottom: 20 }}>
            Authenticate your editorial profile to test datasets and certify research claims.
          </p>

          {error && (
            <div className="alert-box alert-error" style={{ marginBottom: 14 }}>
              <strong>Error:</strong> {error}
            </div>
          )}

          <form onSubmit={handleSubmit}>
            <div className="field">
              <label>Publisher / Reviewer Name</label>
              <input
                className="input"
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                placeholder="e.g., Dr. Maya Lin"
                required
              />
            </div>

            <div className="field">
              <label>Editorial Email</label>
              <input
                type="email"
                className="input"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="editor@journal.org"
                required
              />
            </div>

            <div className="field">
              <label>Journal / Organization</label>
              <input
                className="input"
                value={organization}
                onChange={(e) => setOrganization(e.target.value)}
                placeholder="e.g., Nature ML / ICML Verification Desk"
              />
            </div>

            <div className="field">
              <label>Publisher Desk Key</label>
              <input
                type="password"
                className="input"
                value={accessCode}
                onChange={(e) => setAccessCode(e.target.value)}
                placeholder="Desk verification key"
              />
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 10, marginTop: 18 }}>
              <button
                type="submit"
                className="btn btn-primary btn-pill"
                style={{ justifyContent: 'center', width: '100%' }}
                disabled={submitting}
              >
                {submitting ? 'Signing in...' : 'Enter Publisher Portal'}
                <ArrowRight size={15} />
              </button>

              <button
                type="button"
                className="btn btn-pill"
                style={{ justifyContent: 'center', width: '100%' }}
                disabled={submitting}
                onClick={() =>
                  submitCredentials({
                    full_name: 'Lead AI Publisher',
                    email: 'publisher@proofloop.ai',
                    organization: 'PROOFLOOP Editorial Board',
                    access_code: 'demo',
                  })
                }
              >
                <Sparkles size={14} color="#df6b3b" />
                Quick Sign In as Lead Publisher
              </button>
            </div>
          </form>

          <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginTop: 18, fontSize: 11.5, color: 'var(--text-muted)' }}>
            <CheckCircle2 size={13} color="#2f855a" />
            Session persists your publisher workspace and database runs locally.
          </div>
        </div>
      </div>
    </div>
  );
}
