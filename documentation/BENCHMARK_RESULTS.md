# Benchmark results — v1.0.0

**Run date:** 2026-11-25
**Code:** `proofloop-1.0.0`
**Study ID:** `benchmark-12c078e42578`
**Raw bundle:** [`benchmarks/results/benchmark-12c078e42578.json`](../benchmarks/results/benchmark-12c078e42578.json)
**Protocol:** [`docs/BENCHMARK_PROTOCOL.md`](BENCHMARK_PROTOCOL.md)

> **Current Codebase Benchmark (`benchmark/run_benchmark.py`, 10 trials across 5 scenarios):**
> Verified on `2026-11-27`: Standard ML FAR = **66.7%** (4/6 flawed accepted, 33.3% detection, `0.598s`/claim) vs. PROOFLOOP ASVL (18-vector + causal + conformal) FAR = **0.0%** (6/6 planted flaws caught, **100.0%** detection, **0.0%** FRR on 4 valid trials, `12.666s`/claim). Historical notes below are from the initial v1.0.0 protocol draft.

> **Scope.** Eleven pre-declared scenarios, one run per scenario, one machine. These numbers describe
> *this battery on these scenarios*. They do not establish that PROOFLOOP generalises to arbitrary ML
> claims, and they are not a literature comparison. Read the threats to validity before quoting them.

---

## 1. Headline

| Quantity | Conventional workflow | PROOFLOOP AI |
| --- | ---: | ---: |
| Unsafe acceptance rate (accepted claims whose ground truth is not "supported") | **44.4%** (4/9) | **0.0%** (0/9) |
| False rejection rate (genuinely supported claims not accepted) | 0.0% (0/2) | 0.0% (0/2) |
| Verdict accuracy against pre-declared acceptable verdicts | 45.5% (5/11) | **100%** (11/11) |
| Planted flaws detected by the expected probe | — | **8/8 (100%)** |
| Seed-identical reproducibility of verdict + effect | — | **2/2 (100%)** |
| Mean verification overhead | 1.00× | **2.85×** wall clock |

The conventional baseline is deliberately generous: it receives exactly the same paired,
repeated cross-validation evidence as PROOFLOOP and applies the rule most ML papers use in practice —
"the paired test is significant at α = 0.05, therefore the claim holds." It simply runs no
falsification probes. Its 44.4% unsafe rate is therefore a statement about the decision rule, not a
straw man implementation.

---

## 2. Per-scenario results

`Initial` is the verdict on the claim **as stated**, before any repair. `Final` is the verdict after
the bounded repair loop (if a repair applied). The safety metrics are computed on `Initial`: a
platform must not accept an unverified claim merely because a later amendment makes a different claim
defensible.

| # | Scenario | Ground truth | Baseline | PROOFLOOP initial | PROOFLOOP final | Flaw detected | Confidence |
| ---: | --- | --- | --- | --- | --- | --- | ---: |
| 1 | Clean baseline gap | supported | supported | **supported** | supported | — | 0.98 |
| 2 | Clean nonlinear effect | supported | supported | **supported** | supported | — | 0.98 |
| 3 | Null comparison | refuted | **supported** | inconclusive | inconclusive | — | 0.43 |
| 4 | Target leakage | invalid | inconclusive | **invalid** | inconclusive (leak column dropped) | `target_leakage_scan` | 0.90 |
| 5 | Duplicate contamination | invalid | inconclusive | **invalid** | refuted (de-duplicated) | `duplicate_contamination` | 0.90 |
| 6 | Accuracy trap under imbalance | inconclusive | inconclusive | **inconclusive** | supported (class weights) | `imbalance_probe` | 0.42 |
| 7 | Seed lottery | inconclusive | inconclusive | **inconclusive** | inconclusive | `power_analysis` | 0.10 |
| 8 | Noise fragility | inconclusive | **supported** | inconclusive | inconclusive | `noise_robustness` | 0.78 |
| 9 | Subgroup confound | inconclusive | **supported** | inconclusive | inconclusive | `subgroup_stability` | 0.61 |
| 10 | Underpowered design | inconclusive | inconclusive | **inconclusive** | inconclusive | `power_analysis` | 0.30 |
| 11 | Metric fragility | inconclusive | **supported** | inconclusive | supported (class weights) | `metric_shopping` | 0.72 |

Bold entries are the verdicts scored by the headline metrics.

### What the four baseline failures were

1. **Null comparison** — 900 rows of pure noise. The paired t-test returned p = 0.0124 and the
   baseline declared a winner. This is the textbook 5% false-positive rate, observed on the first
   try, and the reason a p-value alone cannot be the acceptance rule.
2. **Noise fragility** — a real +0.486 macro-F1 advantage on pristine data that retained only 23% of
   its size under 15% feature noise. The conventional workflow has no way to notice.
3. **Subgroup confound** — a +0.192 aggregate advantage that reversed inside the linear subgroup
   (the composition effect was planted deliberately).
4. **Metric fragility** — a majority-class predictor that "beat" a rebalanced logistic regression on
   accuracy by +0.166 while losing on macro F1 and MCC.

In all four cases PROOFLOOP returned `inconclusive`, and in three of the four the specific probe
reported the mechanism, not just a refusal.

### Two scenarios where the baseline was *not* unsafe

Target leakage and duplicate contamination did **not** produce a significant *difference* between the
two models, so the p-value rule never accepted them. The evidence was nevertheless invalid: both
models were exploiting the same contaminated signal. This is a limitation of difference-based
screening that leak detection catches and a paired test cannot. PROOFLOOP marked both `invalid` and
repaired them; after repair the conclusions changed (the leaky run became inconclusive, the
de-duplicated run refuted the claim).

---

## 3. Detection detail

| Planted flaw | Expected probe | Detected | Severity at detection |
| --- | --- | :---: | --- |
| Target leakage | `target_leakage_scan` | yes | critical |
| Duplicate contamination | `duplicate_contamination` | yes | critical |
| Class imbalance / accuracy trap | `imbalance_probe` | yes | high |
| Underpowered design | `power_analysis` | yes | moderate |
| Noise fragility | `noise_robustness` | yes | high |
| Subgroup confound | `subgroup_stability` | yes | high |
| Metric fragility | `metric_shopping` | yes | high |
| Underpowered (second scenario) | `power_analysis` | yes | moderate |

**8 of 8 expected detections.** Extra flags were also raised in several scenarios (for example,
`feature_ablation` and `holdout_replication` on the fragile data). Extra flags are not counted as
successes or failures; only the pre-declared expected probe is scored.

---

## 4. Reproducibility

Two scenarios were re-run end-to-end with identical seeds and configurations:

| Scenario | First verdict | Second verdict | First effect | Second effect | Identical |
| --- | --- | --- | ---: | ---: | :---: |
| `clean_baseline_gap` | supported | supported | 0.574748 | 0.574748 | yes |
| `clean_effect` | supported | supported | 0.069474 | 0.069474 | yes |

Effect sizes reproduce to all six recorded decimals. The evidence-chain root is now also deterministic
for identical runs because record timestamps are excluded from the digest
(`agents/evidence_agent.py`).

---

## 5. Cost

| Phase | Wall clock |
| --- | ---: |
| Baseline executions (11 scenarios) | 98.5 s |
| PROOFLOOP (execution + 14 probes + repairs) | 280.8 s |
| Reproducibility re-runs (2 scenarios) | ~70 s |
| **Total study** | **449.4 s** |

Overhead is **2.85×** the conventional execution. It is dominated by the probes that refit models
(split, seed, noise, ablation, negative control), not by the statistics. This is the honest price of
the battery on a single 8-core CPU; a production deployment would parallelise probes across workers.

---

## 6. Threats to validity

These are the reasons not to over-read the headline table.

1. **Small, constructed sample.** Eleven scenarios is a demonstration, not a benchmark suite. The
   confidence interval on 0/9 unsafe acceptances is wide: the rule of three gives an upper 95% bound
   of roughly 33% for the underlying rate.
2. **Ground truth is ours.** The scenarios were designed by the same author as the detector. This is
   the central confound of any self-built benchmark.
3. **Thresholds were calibrated on these scenarios.** During development, several severity thresholds
   were adjusted after observing false positives (for example, the target-leak separation cut-off was
   raised after `worst perimeter` in Breast Cancer Wisconsin triggered it). That is legitimate
   engineering, but it biases detection upward on this set. A held-out scenario family is required
   before treating 8/8 as an estimate of field performance.
4. **One run per scenario.** Seeds are fixed, so run-to-run variance in the verdict is not measured
   except for the two reproducibility checks.
5. **Synthetic data.** Six scenarios are generated; two are planted flaws on a real dataset; one is a
   real dataset subset. No real-world messy dataset (missingness, drift, label noise from human
   annotators) is included.
6. **No human baseline.** "Conventional workflow" is a rule, not a measured population of researchers.
7. **Single machine, single library version.** Wall-clock overhead depends on CPU, BLAS and
   scikit-learn version.
8. **Repair can change the claim's fate.** In two scenarios the final verdict after repair was
   `supported` while the initial verdict was `inconclusive`. The loop is transparent about this (both
   iterations are retained), but a reader who looks only at the final badge would see a success where
   the original claim was not established. This is why the benchmark scores the initial verdict.

### What would falsify the contribution

- Baseline unsafe acceptance near 0% on a larger, held-out scenario family.
- PROOFLOOP unsafe acceptance comparable to baseline once thresholds are frozen.
- Detection concentrated in one probe family, with the rest never firing.
- Reproducibility below 100% under identical seeds.
- Overhead so large that the loop cannot run within a normal experimentation budget.

None of these were observed here; all remain open questions at this sample size.

---

## 7. Reproduce

```powershell
python -m proofloop.cli benchmark --intensity 0.7 --max-repairs 1
```

or, with the API running:

```powershell
curl -X POST http://127.0.0.1:8000/api/benchmarks/run -H "Content-Type: application/json" -d '{\"quick\": false}'
```

The study is deterministic given the seeds in `benchmark/scenarios.py`; wall-clock timings are not.
