import React, { useEffect, useRef, useState } from 'react';
import { ArrowRight, CheckCircle2, Lock, Plus, Settings, ShieldCheck, User } from 'lucide-react';
import { api } from '../api';

const GOOGLE_ACCOUNTS_KEY = 'proofloop_google_accounts';
const GOOGLE_CLIENT_ID_KEY = 'proofloop_google_client_id';

function GoogleLogo({ size = 18 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden="true">
      <path
        fill="#4285F4"
        d="M23.745 12.27c0-.7-.06-1.4-.19-2.07H12v4.51h6.6c-.29 1.52-1.14 2.82-2.4 3.68v3.05h3.88c2.27-2.09 3.665-5.17 3.665-9.17Z"
      />
      <path
        fill="#34A853"
        d="M12 24c3.3 0 6.08-1.09 8.11-2.96l-3.88-3.05c-1.08.73-2.46 1.16-4.23 1.16-3.25 0-6-2.19-6.98-5.14H1.01v3.14C3.05 21.2 7.21 24 12 24Z"
      />
      <path
        fill="#FBBC05"
        d="M5.02 14.01c-.25-.73-.39-1.51-.39-2.31 0-.8.14-1.58.39-2.31V6.25H1.01A11.98 11.98 0 0 0 0 11.7c0 1.94.46 3.77 1.01 5.45l4.01-3.14Z"
      />
      <path
        fill="#EA4335"
        d="M12 4.75c1.8 0 3.41.62 4.68 1.83l3.51-3.51C18.07 1.19 15.29 0 12 0 7.21 0 3.05 2.8 1.01 6.85l4.01 3.14C6 6.94 8.75 4.75 12 4.75Z"
      />
    </svg>
  );
}

function loadSavedAccounts() {
  try {
    const raw = localStorage.getItem(GOOGLE_ACCOUNTS_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

function saveGoogleAccount(acct) {
  try {
    const list = loadSavedAccounts().filter((a) => a.email !== acct.email);
    const updated = [{ email: acct.email, full_name: acct.full_name, avatar_url: acct.avatar_url || '' }, ...list].slice(0, 5);
    localStorage.setItem(GOOGLE_ACCOUNTS_KEY, JSON.stringify(updated));
  } catch {
    // ignore storage errors
  }
}

export function PublisherLogin({ onAuthenticated }) {
  const [clientId, setClientId] = useState(() => {
    try {
      return import.meta.env.VITE_GOOGLE_CLIENT_ID || localStorage.getItem(GOOGLE_CLIENT_ID_KEY) || '';
    } catch {
      return '';
    }
  });
  const [gsiReady, setGsiReady] = useState(false);
  const [showChooser, setShowChooser] = useState(true);
  const [showAddForm, setShowAddForm] = useState(() => loadSavedAccounts().length === 0);
  const [showOAuthSetup, setShowOAuthSetup] = useState(false);
  const [clientIdDraft, setClientIdDraft] = useState('');
  const [savedAccounts, setSavedAccounts] = useState(() => loadSavedAccounts());

  const [email, setEmail] = useState('');
  const [fullName, setFullName] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');
  const gsiButtonRef = useRef(null);

  useEffect(() => {
    let active = true;
    api.getAuthConfig()
      .then((cfg) => {
        if (active && cfg?.google_client_id && !clientId) {
          setClientId(cfg.google_client_id);
        }
      })
      .catch(() => {
        // ignore config check errors
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!clientId) {
      setGsiReady(false);
      return;
    }

    const initGsi = () => {
      if (!window.google?.accounts?.id || !gsiButtonRef.current) return;
      try {
        window.google.accounts.id.initialize({
          client_id: clientId,
          callback: async (response) => {
            if (!response?.credential) return;
            setSubmitting(true);
            setError('');
            try {
              const session = await api.googleLogin({
                credential: response.credential,
                client_id: clientId,
              });
              saveGoogleAccount(session);
              setSavedAccounts(loadSavedAccounts());
              onAuthenticated(session);
            } catch (err) {
              setError(err.message);
            } finally {
              setSubmitting(false);
            }
          },
        });
        gsiButtonRef.current.innerHTML = '';
        window.google.accounts.id.renderButton(gsiButtonRef.current, {
          theme: 'outline',
          size: 'large',
          text: 'continue_with',
          shape: 'pill',
          width: 340,
        });
        setGsiReady(true);
      } catch {
        setGsiReady(false);
      }
    };

    if (window.google?.accounts?.id) {
      initGsi();
      return;
    }

    const existingScript = document.querySelector('script[src="https://accounts.google.com/gsi/client"]');
    if (existingScript) {
      existingScript.addEventListener('load', initGsi);
      return () => existingScript.removeEventListener('load', initGsi);
    }

    const script = document.createElement('script');
    script.src = 'https://accounts.google.com/gsi/client';
    script.async = true;
    script.defer = true;
    script.onload = initGsi;
    document.head.appendChild(script);
    return () => {
      script.onload = null;
    };
  }, [clientId]);

  const signInWithGoogleProfile = async (googleEmail, googleName) => {
    const cleanEmail = (googleEmail || '').trim().toLowerCase();
    if (!cleanEmail || !cleanEmail.includes('@')) {
      setError('Please enter a valid Google email address (e.g., name@gmail.com).');
      return;
    }
    setSubmitting(true);
    setError('');
    try {
      const session = await api.googleLogin({
        email: cleanEmail,
        full_name: (googleName || cleanEmail.split('@')[0]).trim(),
      });
      saveGoogleAccount(session);
      setSavedAccounts(loadSavedAccounts());
      onAuthenticated(session);
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmitting(false);
    }
  };

  const handleFormSubmit = (e) => {
    e.preventDefault();
    signInWithGoogleProfile(email, fullName);
  };

  const handleSaveClientId = (e) => {
    e.preventDefault();
    const trimmed = clientIdDraft.trim();
    try {
      if (trimmed) {
        localStorage.setItem(GOOGLE_CLIENT_ID_KEY, trimmed);
      } else {
        localStorage.removeItem(GOOGLE_CLIENT_ID_KEY);
      }
    } catch {
      // ignore
    }
    setClientId(trimmed);
    setShowOAuthSetup(false);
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
                  Autonomous Hypothesis Verification Portal
                </div>
              </div>
            </div>

            <h1 className="hero-title" style={{ fontSize: 30, marginBottom: 10 }}>
              Private research workspaces per Google account.
            </h1>
            <p style={{ fontSize: 14, color: 'var(--text-secondary)', lineHeight: 1.55 }}>
              Sign in with Google to isolate your uploaded CSV datasets, experiments, knowledge
              graphs, and SHA-256 audit trails from other accounts.
            </p>

            <div className="login-step-list">
              <div className="login-step-item">
                <div className="login-step-num">1</div>
                <div>
                  <div style={{ fontWeight: 700, fontSize: 13 }}>Sign in with Google</div>
                  <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                    Every Google email gets its own isolated workspace &amp; private CSV vault.
                  </div>
                </div>
              </div>
              <div className="login-step-item">
                <div className="login-step-num">2</div>
                <div>
                  <div style={{ fontWeight: 700, fontSize: 13 }}>Part 1 — Dataset Inspection &amp; Testing</div>
                  <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                    Inspect built-in benchmarks or upload private CSVs visible only to your account.
                  </div>
                </div>
              </div>
              <div className="login-step-item">
                <div className="login-step-num">3</div>
                <div>
                  <div style={{ fontWeight: 700, fontSize: 13 }}>Part 2 — Isolated Evidence &amp; Reports</div>
                  <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                    Verdicts, 18 ASVL probes, E-values, and hash ledgers stay strictly scoped to you.
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginTop: 22 }}>
            <span className="tool-pill tool-pill-mint">
              <ShieldCheck size={13} /> Per-Account Isolation
            </span>
            <span className="tool-pill tool-pill-neutral">18 ASVL Probes</span>
            <span className="tool-pill tool-pill-neutral">SHA-256 Hash Ledger</span>
          </div>
        </div>

        <div className="card" style={{ padding: 32, display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
            <GoogleLogo size={18} />
            <span style={{ fontSize: 12, fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.06em', color: '#4285F4' }}>
              Google Account Sign-In
            </span>
          </div>

          <h2 style={{ fontSize: 22, fontWeight: 700, letterSpacing: '-0.02em', marginBottom: 6 }}>
            Sign in with Google
          </h2>
          <p style={{ fontSize: 13, color: 'var(--text-secondary)', marginBottom: 18 }}>
            Continue to PROOFLOOP AI using your Google account. Each account sees only its own experiments and uploaded datasets.
          </p>

          {error && (
            <div className="alert-box alert-error" style={{ marginBottom: 14 }}>
              <strong>Error:</strong> {error}
            </div>
          )}

          {clientId && (
            <div style={{ marginBottom: 16 }}>
              <div
                ref={gsiButtonRef}
                style={{ display: 'flex', justifyContent: 'center', minHeight: 44 }}
              />
              {!gsiReady && (
                <div style={{ textAlign: 'center', fontSize: 12, color: 'var(--text-muted)', marginTop: 6 }}>
                  Loading Google Sign-In button...
                </div>
              )}
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, margin: '14px 0', color: 'var(--text-muted)', fontSize: 12 }}>
                <div style={{ flex: 1, height: 1, background: 'var(--border)' }} />
                <span>or choose local Google profile</span>
                <div style={{ flex: 1, height: 1, background: 'var(--border)' }} />
              </div>
            </div>
          )}

          {!clientId && (
            <button
              type="button"
              onClick={() => setShowChooser((v) => !v)}
              disabled={submitting}
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                gap: 10,
                width: '100%',
                padding: '11px 16px',
                borderRadius: 999,
                border: '1px solid #dadce0',
                background: '#ffffff',
                color: '#1f1f1f',
                fontWeight: 600,
                fontSize: 14,
                cursor: 'pointer',
                boxShadow: '0 1px 3px rgba(60, 64, 67, 0.12)',
                marginBottom: 14,
              }}
            >
              <GoogleLogo size={18} />
              <span>Continue with Google</span>
            </button>
          )}

          {showChooser && (
            <div
              style={{
                border: '1px solid var(--border-strong)',
                borderRadius: 14,
                padding: 14,
                background: 'var(--bg-subtle)',
              }}
            >
              {savedAccounts.length > 0 && (
                <div style={{ marginBottom: showAddForm ? 12 : 0 }}>
                  <div style={{ fontSize: 11.5, fontWeight: 700, color: 'var(--text-muted)', marginBottom: 8, textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                    Choose a Google account
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                    {savedAccounts.map((acct) => (
                      <button
                        key={acct.email}
                        type="button"
                        disabled={submitting}
                        onClick={() => signInWithGoogleProfile(acct.email, acct.full_name)}
                        style={{
                          display: 'flex',
                          alignItems: 'center',
                          gap: 10,
                          width: '100%',
                          padding: '9px 11px',
                          borderRadius: 10,
                          border: '1px solid var(--border)',
                          background: '#ffffff',
                          cursor: 'pointer',
                          textAlign: 'left',
                        }}
                      >
                        {acct.avatar_url ? (
                          <img
                            src={acct.avatar_url}
                            alt=""
                            style={{ width: 32, height: 32, borderRadius: '50%', objectFit: 'cover' }}
                          />
                        ) : (
                          <div
                            style={{
                              width: 32,
                              height: 32,
                              borderRadius: '50%',
                              background: '#e8f0fe',
                              color: '#1967d2',
                              display: 'grid',
                              placeItems: 'center',
                              fontWeight: 700,
                              fontSize: 13,
                              flexShrink: 0,
                            }}
                          >
                            {(acct.full_name || acct.email)[0].toUpperCase()}
                          </div>
                        )}
                        <div style={{ minWidth: 0, flex: 1 }}>
                          <div style={{ fontWeight: 600, fontSize: 13, color: 'var(--text-primary)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                            {acct.full_name}
                          </div>
                          <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                            {acct.email}
                          </div>
                        </div>
                        <ArrowRight size={14} color="#5c606a" />
                      </button>
                    ))}
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowAddForm((v) => !v)}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: 8,
                      marginTop: 10,
                      background: 'none',
                      border: 'none',
                      color: '#1967d2',
                      fontWeight: 600,
                      fontSize: 12.5,
                      cursor: 'pointer',
                      padding: '4px 2px',
                    }}
                  >
                    <Plus size={14} />
                    {showAddForm ? 'Hide new Google account form' : 'Use another Google account'}
                  </button>
                </div>
              )}

              {showAddForm && (
                <form onSubmit={handleFormSubmit}>
                  <div className="field" style={{ marginBottom: 10 }}>
                    <label style={{ fontSize: 12 }}>Google Email</label>
                    <input
                      type="email"
                      className="input"
                      value={email}
                      onChange={(e) => setEmail(e.target.value)}
                      placeholder="yourname@gmail.com"
                      required
                    />
                  </div>
                  <div className="field" style={{ marginBottom: 12 }}>
                    <label style={{ fontSize: 12 }}>Display Name</label>
                    <input
                      className="input"
                      value={fullName}
                      onChange={(e) => setFullName(e.target.value)}
                      placeholder="Your Name (optional)"
                    />
                  </div>
                  <button
                    type="submit"
                    className="btn btn-primary btn-pill"
                    style={{ justifyContent: 'center', width: '100%' }}
                    disabled={submitting}
                  >
                    <User size={14} />
                    {submitting ? 'Signing in with Google...' : 'Sign in with Google Account'}
                  </button>
                </form>
              )}
            </div>
          )}

          <div style={{ marginTop: 14 }}>
            <button
              type="button"
              onClick={() => {
                setClientIdDraft(clientId);
                setShowOAuthSetup((v) => !v);
              }}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
                background: 'none',
                border: 'none',
                color: 'var(--text-muted)',
                fontSize: 11.5,
                cursor: 'pointer',
              }}
            >
              <Settings size={12} />
              {clientId ? 'Configure Google OAuth Client ID (Active)' : 'Connect Google Cloud OAuth Client ID (optional)'}
            </button>

            {showOAuthSetup && (
              <form
                onSubmit={handleSaveClientId}
                style={{
                  marginTop: 8,
                  padding: 12,
                  borderRadius: 10,
                  border: '1px solid var(--border)',
                  background: 'var(--bg-subtle)',
                }}
              >
                <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginBottom: 6 }}>
                  Paste a Google OAuth 2.0 Web Client ID (or set <code>GOOGLE_CLIENT_ID</code> on the server) for live Google One-Tap OAuth popup:
                </div>
                <div style={{ display: 'flex', gap: 6 }}>
                  <input
                    className="input"
                    value={clientIdDraft}
                    onChange={(e) => setClientIdDraft(e.target.value)}
                    placeholder="1234567890-abc.apps.googleusercontent.com"
                    style={{ fontSize: 12 }}
                  />
                  <button type="submit" className="btn btn-primary" style={{ whiteSpace: 'nowrap' }}>
                    Save
                  </button>
                </div>
              </form>
            )}
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginTop: 14, fontSize: 11.5, color: 'var(--text-muted)' }}>
            <CheckCircle2 size={13} color="#2f855a" />
            <Lock size={12} color="#5c606a" />
            Your experiments, knowledge graph, and CSV uploads are isolated to your Google email.
          </div>
        </div>
      </div>
    </div>
  );
}
