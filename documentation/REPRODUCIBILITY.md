# Reproducibility

What "reproducible" means for a PROOFLOOP verdict, which parts actually reproduce, which do not, and
how to check both.

The short version: **the statistics reproduce exactly; the evidence ledger does not.** Both statements
were tested in this workspace on 2026-11-25 and the evidence is in §6.

---

## 1. Three different claims, three different tests

"Reproducible" is used to mean at least three things. They have different tests and PROOFLOOP satisfies
two of the three.

| Level | Claim | Test | Status |
| --- | --- | --- | --- |
| **R1 — Verdict** | Same seeds, same data, same code → same verdict and same flag set | Re-run, compare `status`, `flags` | Holds (§6) |
| **R2 — Numbers** | Same seeds → identical effect, interval, p-values, holdout delta to the last digit | Re-run, compare `statistics` dict | Holds (§6) |
| **R3 — Ledger bytes** | Same seeds → identical evidence root hash | Re-run, compare `evidence.fingerprint` | **Does not hold** — timestamps are hashed (§4.2) |

A publication should claim R1 and R2, and describe R3 as tamper-evidence rather than reproducibility.
Conflating them is the most common way provenance claims become false.

---

## 2. Seed ledger

Every random choice is derived from one integer, `HypothesisSpec.seed` (default 7). There is no global
`np.random.seed()` call anywhere in the package — verified by search; all randomness goes through
`np.random.default_rng(seed)` or an explicit `random_state` argument.

| Purpose | Seed | Code |
| --- | --- | --- |
| Fold shuffling, repeat *r* | `seed + 101·r` | `core/splits.py`, `repeated_stratified_folds` |
| Holdout carve | `seed + 991` | `engine/runner.py`, `execute` |
| Tuning inner folds | `seed + 17` | `engine/runner.py`, `_tune` |
| Model `random_state` | `seed` (or the variant seed) | `ml/pipeline.py` → `build_estimator` |
| Bootstrap interval | `seed` | `engine/verification.py` → `bootstrap_ci` |
| Probability of superiority | `seed` | `core/stats.py` |
| Sign-flip Monte-Carlo (only if n > 16) | `seed` | `core/stats.py` |
| Negative-control permutation | `seed + 401`, perm *p*: `+100p` | `challenges/leakage.py` |
| Noise injection | `seed + 733` | `challenges/robustness.py` |
| Split perturbation, variant *o* | folds at `seed + 37·o`; models at `seed + o` | `challenges/stability.py` |
| Seed perturbation | `seed + 13`, `+29`, `+47` | `challenges/stability.py` |
| Synthetic generators | per-generator fixed seed (11, 21, 31, 41, 51, 61) | `data/synthetic.py` |
| Benchmark flaw injection | 5 (leak, duplicates); 3 (underpowered subset) | `benchmark/scenarios.py` |
| Benchmark reproducibility re-runs | full re-run with the same spec seed | `benchmark/study.py` |

Because every derived seed is an offset of the base seed, changing `spec.seed` changes the entire
experiment coherently — folds, holdout, bootstrap and probes all move together. That is why
`seed_sensitivity` is a meaningful probe rather than a test of one isolated knob.

---

## 3. Fingerprints

Four content hashes identify a run. All are SHA-256 over canonical JSON (`core/canonical.py`:
sorted keys, floats rounded to 12 decimals, NaN/Infinity as explicit strings, numpy scalars converted).

| Fingerprint | Computed from | Produced by | Found in |
| --- | --- | --- | --- |
| **Dataset** | `array_fingerprint(X, y)` + feature names + class names + source | `Dataset.build` | `dataset.fingerprint` (64 hex) |
| **Hypothesis** | the entire `HypothesisSpec` except `hypothesis_id` | `HypothesisSpec.fingerprint()` | `hypothesis.fingerprint` |
| **Protocol** | spec + dataset fingerprint + fold signature + holdout indices + tuned params | `execute()` | `statistics.protocol_fingerprint`, `execution.protocol_fingerprint` |
| **Evidence root** | final hash of the chained ledger | `EvidenceAgent.collect()` | `evidence.fingerprint` |

`array_fingerprint` hashes shape, dtype kind and raw bytes of each array after making it contiguous, so
a dataset reloaded from CSV produces the same fingerprint as the in-memory original provided the values
and dtypes agree.

The protocol fingerprint is the one to quote in a paper. It changes if the claim, the data, the fold
assignment, the holdout membership or the tuned hyper-parameters change — i.e. if anything that could
alter the result changed. Two runs with the same protocol fingerprint *should* produce the same
`statistics` block; if they do not, the cause is nondeterminism (§5), not a different protocol.

---

## 4. The hash chain

### 4.1 Mechanics

`agents/evidence_agent.py` builds an append-only list. Each entry:

```
body  = { kind, label, payload, prev_hash, at }      # at = round(time.time(), 3)
hash  = sha256(canonical_json(body))
prev  = hash                                          # for the next entry
```

`prev_hash` starts as 64 zeros. The bundle's `fingerprint` is the last entry's hash, so any edit to any
earlier record invalidates every later hash.

Verified structure of `reports/smoke_run.json`: 19 entries in the order
`dataset` (1) → `protocol` (1) → `execution` (1) → `challenge` (14) → `verification` (1) → `verdict` (1).
Linkage is intact and the final hash equals `evidence.fingerprint`.

### 4.2 The timestamp problem — verified

Each entry hashes a wall-clock timestamp. Two runs therefore produce different roots even when every
input is identical.

Observed on 2026-11-25, same machine, same code, same seeds, same spec:

```
stored  reports/smoke_run.json   evidence root  5063921dafe99a1c…
re-run  (in-process, same args)  evidence root  dc9e9e8e422cd94b…
```

Everything else matched exactly (§6). So the ledger answers *"has this record been altered since it was
written?"* — it does **not** answer *"is this the same ledger another honest run would produce?"*

A content-addressed provenance system should answer both. The fix is small and is listed in
[docs/ROADMAP.md](ROADMAP.md): exclude `at` from the hashed body and store it alongside (e.g.
`body = {kind, label, payload, prev_hash, ts}` hashed over the first four fields). Until then, do not
describe the evidence root as a reproducibility identifier.

### 4.3 Verifying a chain

Linkage can be checked from any stored payload; full hash recomputation needs the payloads, which the
default `RunResult.as_dict()` strips (`include_evidence_payloads=False`). Fetch them with
`GET /api/runs/{id}/evidence` (contract) or call `result.as_dict(include_evidence_payloads=True)`.

```powershell
# Linkage only — works on reports/smoke_run.json as committed
$env:PYTHONPATH = "backend"
python -c @"
import json
d = json.load(open('reports/smoke_run.json', encoding='utf-8'))
prev, ok = '0'*64, True
for e in d['evidence']['entries']:
    ok = ok and e['prev_hash'] == prev
    prev = e['hash']
print('linkage_valid', ok, 'root_matches', prev == d['evidence']['fingerprint'])
"@
```

```powershell
# Full recomputation — needs payloads
python -c @"
import sys, json; sys.path.insert(0, 'backend')
from proofloop.core.canonical import content_hash
d = json.load(open('run_with_payloads.json', encoding='utf-8'))
prev, ok = '0'*64, True
for e in d['evidence']['entries']:
    body = {k: e[k] for k in ('kind', 'label', 'payload', 'prev_hash', 'at')}
    ok = ok and content_hash(body) == e['hash'] and e['prev_hash'] == prev
    prev = e['hash']
print('chain_valid', ok)
"@
```

---

## 5. Determinism caveats

What can still differ between two runs with identical inputs.

| Source | Effect | Mitigation |
| --- | --- | --- |
| **Wall-clock timestamps in the ledger** | Different evidence root; `duration_s`, `runtime_s` differ | None yet; see §4.2 |
| **`run_id`** | `uuid4().hex[:12]`, random per run | Expected; it is an identifier, not a fingerprint |
| **Thread-level float reductions** | `n_jobs=-1` on Random Forest, Extra Trees, k-NN; BLAS threading in SVM/MLP | Pin `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` for bit-exact runs |
| **Library versions** | sklearn/scipy changes can alter fits, tie-breaking, p-value algorithms | Record `environment_fingerprint()`; pin versions |
| **Different hardware** | Different BLAS kernels, different summation order | Compare with a tolerance, or compare verdicts (R1) not digits (R2) |
| **Time budget** | `budget_seconds` / `max_runtime_seconds` can cause a probe to report `skipped` earlier on a slower machine | Report coverage; do not compare verdicts across budgets |
| **Tuning** | GP surrogate with `n_restarts_optimizer=1` and a fixed seed is deterministic, but sensitive to library version | Tuning is off by default; record `tuning.best_params` |
| **Uploaded CSVs** | Column factorisation uses `pd.factorize(sort=True)`; pandas version affects dtype handling | The dataset fingerprint catches any change |

The platform never calls `np.random.seed()` or `random.seed()` globally, so importing other libraries
cannot shift the platform's random stream. All draws use independent `Generator` instances.

---

## 6. Re-running a verdict

### 6.1 The recipe

A verdict is a pure function of (spec, dataset, code version, library versions). To re-derive one:

```powershell
$env:PYTHONPATH = "backend"
python -c @"
import sys, time
from proofloop.agents.base import AgentContext, Trace
from proofloop.agents.orchestrator import Orchestrator

ctx = AgentContext(trace=Trace(), progress=lambda s, p, d: None)
result = Orchestrator(ctx).run(
    'Random Forest performs better than Logistic Regression on the nonlinear gap benchmark.',
    overrides={'dataset_id': 'synthetic:nonlinear_gap', 'n_repeats': 2, 'n_splits': 5},
    max_repairs=0, intensity=0.6, challenge_budget=60,
)
v = result.verdict
print(v.status, round(v.confidence, 3))
print(v.statistics['effect'], v.statistics['interval']['low'], v.statistics['interval']['high'])
print(v.statistics['p_adjusted'], v.statistics['holdout_delta'], v.coverage)
print(result.evidence.root_hash[:16])
"@
```

This is exactly the command that produced the evidence below. `max_repairs=0` keeps the run to a single
iteration; the stored `smoke_run.json` also had one iteration, because no repair was applicable.

### 6.2 What reproduces — measured

| Field | Stored `reports/smoke_run.json` | Re-run 2026-11-25 | Match |
| --- | --- | --- | --- |
| verdict | `supported` | `supported` | ✓ |
| confidence | 0.949 | 0.949 | ✓ |
| effect | 0.069474 | 0.069474 | ✓ |
| 95% CI | 0.045266 … 0.090363 | 0.045266 … 0.090363 | ✓ |
| `p_adjusted` | 0.0078125 | 0.0078125 | ✓ |
| paired folds | 10 | 10 | ✓ |
| holdout delta | 0.136858 | 0.136858 | ✓ |
| probe coverage | 13/14, 1 skipped | 13/14, 1 skipped | ✓ |
| evidence root | `5063921dafe99a1c…` | `dc9e9e8e422cd94b…` | ✗ (expected, §4.2) |
| duration | 20.5 s | 23.7 s | ✗ (irrelevant) |

The statistical block is bit-identical across runs on the same machine. That is the property the
platform needs: a verdict can be re-derived by anyone who has the spec, the data and the code.

### 6.3 Re-running with a different seed

Changing `spec.seed` changes folds, holdout, bootstrap resamples and probe permutations together. That
is the intended use of `seed_sensitivity`: it answers "does the claim survive a redraw of the entire
experiment?" A verdict that flips under a seed change is a finding about the claim, not a bug.

---

## 7. Environment capture

`core/canonical.py::environment_fingerprint()` records: Python version, `platform.platform()`,
`platform.machine()`, and versions of numpy, scipy, sklearn, pandas and fastapi (or `absent`).

The smoke run recorded:

```
python 3.13.15 · Windows-11-10.0.26300-SP0 · AMD64
numpy 2.5.5 · scipy 1.18.1 · sklearn 1.9.1 · pandas 3.1.1 · fastapi 0.165.0
```

It is stored in `EvidenceBundle.environment` and emitted with every run payload. `CODE_VERSION`
(`proofloop-1.0.0`) and `SCHEMA_VERSION` (`2026.11`) sit beside it.

**Not captured yet:** git commit hash, OS package versions, BLAS implementation and thread count, CPU
model, and the `requirements.txt` lock (the file does not exist yet). A publication-grade run needs all
of these; see [docs/ROADMAP.md](ROADMAP.md) Phase 4.

---

## 8. Data versioning

- **Content addressing.** A dataset is identified by the SHA-256 of its arrays plus names, not by a
  filename. `Dataset` is frozen; every transformation (`derive`, injectors, repairs) returns a new
  object with a new fingerprint and `meta.derived_from` + `meta.parent_fingerprint` pointing at its
  parent. A full provenance chain is therefore walkable from any derived dataset back to a generator
  call or an upload.
- **Built-ins.** `breast_cancer`, `wine`, `iris`, `digits` come from scikit-learn. Their bytes are
  whatever the installed sklearn version ships; the dataset fingerprint records the result, so a
  sklearn upgrade that changed the data would be visible as a fingerprint change.
- **Synthetic.** Fully determined by generator + seed; the generator name and seed are in
  `meta.generator` and `meta.seed`.
- **Uploads.** Stored under `datasets/uploads/<slug>-<fingerprint[:8]>/` with `data.csv` and
  `metadata.json` (summary + column spec). The slug embeds the fingerprint prefix, so two uploads of
  different bytes cannot collide. Rows are capped at 50,000 and files at 25 MB.
- **No DVC / git-lfs.** Data is either regenerable (synthetic), library-provided (sklearn) or stored on
  disk with a content hash. There is no data registry beyond the `datasets` table and the upload
  directory. That is adequate for this scale and would not be for multi-gigabyte inputs.

---

## 9. Checklist for a reproducible publication

- [ ] Pin `requirements.txt` (absent today) and record the resolved versions.
- [ ] Record `CODE_VERSION`, `SCHEMA_VERSION`, `environment_fingerprint()`, git commit.
- [ ] Publish the `HypothesisSpec` per run, or at minimum `hypothesis.fingerprint`.
- [ ] Publish `protocol_fingerprint` and `dataset.fingerprint` per run.
- [ ] Publish the study JSON (`benchmark/<id>.json`), not just summary tables.
- [ ] State whether the evidence root is expected to reproduce (currently: no — §4.2).
- [ ] Pin thread counts (`OMP_NUM_THREADS=1`) if claiming bit-identical numbers.
- [ ] Report probe coverage alongside every verdict; a skipped probe is not a passed probe.

---

## References

- Bouthillier, X. et al. (2021). *Accounting for Variance in Machine Learning Benchmarks.* [arXiv:2103.03098](https://arxiv.org/abs/2103.03098)
- Kapoor, S., Narayanan, A. (2022). *Leakage and the Reproducibility Crisis in ML-based Science.* [arXiv:2207.07048](https://arxiv.org/abs/2207.07048)
- Nosek, B. A., Alter, G., Banks, G. C., Borsboom, D. et al. (2015). *Promoting an Open Research Culture.* Science 348(6242):1422–1425. [PMC4550299](https://pmc.ncbi.nlm.nih.gov/articles/PMC4550299)
- Open Science Collaboration (2015). *Estimating the Reproducibility of Psychological Science.* [PubMed 26315443](https://pubmed.ncbi.nlm.nih.gov/26315443)
- Picard, D. (2021). *torch.manual_seed(3407) is all you need.* [arXiv:2109.08203](https://arxiv.org/abs/2109.08203)
