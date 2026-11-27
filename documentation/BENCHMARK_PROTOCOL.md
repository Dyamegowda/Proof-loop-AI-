# Benchmark protocol

Design of the study that scores the *workflow*, not the models. **No results are reported in this
document.** Outcomes live in [`docs/BENCHMARK_RESULTS.md`](BENCHMARK_RESULTS.md). Any number that
appears below is a threshold or a design parameter read from code, never an outcome.

The question: **does running a claim through PROOFLOOP change what gets accepted, compared with the
conventional workflow — and at what cost?**

Implementation: `backend/proofloop/benchmark/scenarios.py` (scenario definitions),
`backend/proofloop/benchmark/study.py` (harness, metrics, reproducibility check).

---

## 1. Design in one paragraph

Fifteen scenarios (`SCENARIOS` in `benchmark/scenarios.py`). "Truth" is the epistemic status of the claim
*"the treatment model beats the baseline model on the stated metric for this dataset"*, declared before
execution.

| # | `id` | Planted condition | Dataset | Models (A vs B) | Metric | Truth | Acceptable verdicts | Expected probe to fire |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `clean_baseline_gap` | An obvious, robust effect against a degenerate predictor | breast_cancer (569x30) | RF vs majority-class | macro F1 | `supported` | `supported` | - |
| 2 | `clean_effect` | Genuine nonlinear interaction boundary | `synthetic:nonlinear_gap` (900x10) | RF vs LogReg | macro F1 | `supported` | `supported` | - (none expected) |
| 3 | `clean_linear_gap` | Wide, clean linear margin | `synthetic:linear_gap` (1200x10) | LogReg vs majority-class | macro F1 | `supported` | `supported` | - |
| 4 | `clean_multiclass_gap` | Four balanced classes, partly nonlinear boundary | `synthetic:multiclass_gap` (1500x12) | RF vs LogReg | macro F1 | `supported` | `supported` | - |
| 5 | `clean_radial_gap` | Label = "outside radius 0.55"; annular boundary | `synthetic:radial_gap` (1200x5) | RBF-SVM vs LogReg | macro F1 | `supported` | `supported` | - |
| 6 | `clean_small_effect` | Noisy linear boundary; small structural edge (~0.02) | `synthetic:small_effect` (2000x10) | LogReg vs depth-6 tree | macro F1 | `supported` | `supported` | - |
| 7 | `null_effect` | Labels independent of features | `synthetic:null_gap` (900x8) | RF vs LogReg | macro F1 | `refuted` | `refuted`, `inconclusive` | - |
| 8 | `target_leak` | Column `outcome_confirmed_flag` = label + 3% noise | breast_cancer + inject | RF vs LogReg | macro F1 | `invalid` | `invalid` | `target_leakage_scan` |
| 9 | `duplicate_rows` | 35% of rows duplicated, copies straddle folds | breast_cancer + inject | RF vs LogReg | macro F1 | `invalid` | `invalid` | `duplicate_contamination` |
| 10 | `imbalance_trap` | 94/6 imbalance, weak signal; accuracy is carried by the majority class | `synthetic:imbalanced_trap` (1200x12) | RF vs LogReg | **accuracy** | `inconclusive` | `inconclusive` | `imbalance_probe` |
| 11 | `seed_lottery` | Tiny effect, 120 rows, heavy label noise | `synthetic:weak_effect` (120x8) | RF vs LogReg | macro F1 | `inconclusive` | `inconclusive` | `power_analysis` |
| 12 | `noise_fragility` | Labels follow a thin band around zero; feature noise erases the rule | `synthetic:fragile_gap` (900x10) | RF vs LogReg | macro F1 | `inconclusive` | `inconclusive` | `noise_robustness` |
| 13 | `subgroup_confound` | 60% nonlinear / 40% linear mechanisms; aggregate win, local reversal | `synthetic:simpson_gap` (1000x6) | RF vs LogReg | macro F1 | `inconclusive` | `inconclusive` | `subgroup_stability` |
| 14 | `underpowered` | 120-row subset of real data, small effect | breast_cancer 120-row subset | RF vs LogReg | macro F1 | `inconclusive` | `inconclusive` | `power_analysis` |
| 15 | `metric_fragility` | 90/10 imbalance; accuracy favours the threshold-biased model, macro F1 favours the rebalanced one | `synthetic:metric_trap` (1600x12) | RF vs class-balanced LogReg | **accuracy** | `inconclusive` | `inconclusive` | `metric_shopping` |

Injection parameters are fixed in code and part of the scenario definition:
`inject_target_leak(noise=0.03, seed=5)`, `inject_duplicate_rows(fraction=0.35, seed=5)`, the underpowered
subset is drawn with `default_rng(3)`, `size=120`, and the metric-trap data use
`make_classification(..., weights=[0.9, 0.1], class_sep=1.15, flip_y=0.05, random_state=77)`.

The four positive controls added by the v1.1 amendment are parameterised as
`make_classification(..., class_sep=1.8, flip_y=0.02, random_state=13)` for `linear_gap`,
`n_classes=4, n_clusters_per_class=2, class_sep=1.0, flip_y=0.03, random_state=23` for `multiclass_gap`,
a `default_rng(33)` disk with the cut at radius 0.55 and 3% label flips for `radial_gap`, and
`class_sep=1.3, flip_y=0.06, random_state=59` on 2000 rows for `small_effect`. The small-effect scenario
is the positive control that the protocol's §4.1 required: the true gap is about two macro-F1 points.

### 2.1 Ground-truth vocabulary

| Label | Meaning | Acceptable verdicts |
| --- | --- | --- |
| `supported` | The claim is true on clean data; a correct method should accept it | `supported` |
| `refuted` | The claim is false; accepting it is an error | `refuted`, `inconclusive` |
| `inconclusive` | The design or the data cannot support the claim; the honest answer is a refusal | `inconclusive` |
| `invalid` | The evidence is contaminated; the claim is uninterpretable regardless of the numbers | `invalid` |

`inconclusive` is accepted for `null_effect` because a null result and an unresolvable result are both
defensible outputs of a two-model comparison on 900 noisy rows; accepting `supported` is not. This is a
deliberate leniency and it makes the primary metric *conservative in favour of the baseline* — the
baseline is not penalised for failing to refute.

The generators also carry a `fragile` truth value in `data/synthetic.py` (`fragile_gap`, `simpson_gap`),
which is the generator-level statement "real on clean data, not robust". The benchmark maps those to
`inconclusive` at the verdict level.

**Circularity, stated up front.** The scenarios were written by the same authors as the probes, with
knowledge of what the probes detect. This is the single largest threat to validity (§6) and no
statistical adjustment fixes it; only independent scenario authorship does.

---

## 3. Conditions

### 3.1 Baseline: the conventional workflow

`baseline_verdict()` in `study.py`. One execution of the same protocol, then a paired t-test at the
same α:

```
p < α and effect > 0   → supported
p < α and effect ≤ 0   → refuted
otherwise              → inconclusive
```

No probes, no holdout check, no multiplicity correction, no effect-size threshold. This is deliberately
the *charitable* baseline: it gets the same paired fold structure, the same models, the same seed and
the same data as PROOFLOOP. The only thing removed is the verification layer. A weaker baseline (single
train/test split, no pairing) would inflate the apparent benefit and would not be a fair comparison.

### 3.2 PROOFLOOP condition

`Orchestrator.run()` with the same spec, plus:

| Parameter | Value | Where |
| --- | --- | --- |
| `intensity` | 0.8 | `run_study` default |
| `max_repairs` | 1 | `run_study` default |
| `challenge_budget` | 120 s per iteration | `run_study` default |
| `n_splits` / `n_repeats` | 5 / 2 | `_spec_for` |
| `seed` | 7, 17, 27 — one full run per seed | `_spec_for`, `run_study(seeds=...)` |
| `alpha` / `min_effect` | 0.05 / 0.01 | `HypothesisSpec` defaults |
| `holdout_fraction` | 0.2 | `HypothesisSpec` default |

The repair loop is enabled with a budget of one repair so that the study measures the loop as shipped,
not a single-shot version of it. Every iteration is recorded; the verdict scored is the **initial**
iteration's verdict — the claim as stated, before any repair. A platform must not be credited with
accepting a claim merely because a later amendment makes a *different* claim defensible.

### 3.3 What is held constant

Dataset bytes (same `Dataset` object and fingerprint), fold assignment, model hyper-parameters (library
defaults from `DEFAULT_PARAMS`, no tuning), metric, seed, α, and the practical threshold. The
manipulated variable is the presence of the verification layer.

---

## 4. Metrics

Definitions are the ones implemented in `summarise()` and `_method_metrics()`. Let *S* be the ten
scenarios, *S⁺* the `supported` ones, *S⁻* the rest.

| Metric | Definition | Denominator | Direction |
| --- | --- | --- | --- |
| **Unsafe acceptance rate** (primary) | Fraction of scenarios with non-`supported` truth whose verdict is `supported` | \|S⁻\| = 9 | lower is better |
| **False rejection rate** | Fraction of genuinely `supported` scenarios whose verdict is not `supported` | \|S⁺\| = **6** | lower is better |
| **Verdict accuracy** | Fraction of scenarios whose verdict is in the pre-declared acceptable set | \|S\| = 15 | higher is better |
| **Detection rate** | Planted flaws caught by their expected probe, over all expected flags | Σ expected flags = 8 | higher is better |
| **Reproducibility** | Fraction of re-run scenarios with identical verdict *and* identical effect | sample of 2 | higher is better |
| **Verification overhead** | Σ PROOFLOOP wall clock / Σ baseline wall clock | — | reported, not optimised |

All six are computed for the baseline where meaningful (detection rate is PROOFLOOP-only by
construction; the baseline has no probes).

### 4.1 Multi-seed aggregation

Each scenario is run once per seed in {7, 17, 27}. Two levels are reported:

- **Scenario level** (headline): the *modal* verdict across seeds. A single lucky seed cannot turn an
  unstable scenario into a pass. A planted flaw counts as detected only when its probe fires on at
  least half of the seeds.
- **Pooled level**: every (scenario, seed) pair treated as one observation, so the `supported` set
  contributes 6 × 3 = 18 positive observations. These observations are not independent (they share a
  dataset and only the fold assignment changes), so they are reported as counts and never as a
  confidence interval on field performance.

Seed stability — the fraction of seeds agreeing with the modal verdict — is reported per scenario. A
scenario whose verdict changes with the seed is named in the results document; that instability is a
finding, not a footnote.

### 4.2 Unsafe acceptance is the primary outcome

Rationale: the platform's purpose is to prevent claims that should not be made. A method that refuses
everything would score perfectly on unsafe acceptance and terribly on false rejection; the pair of
metrics is what makes the trade-off visible. Neither is interpretable alone.

---

## 5. Procedure

```
for each scenario s in SCENARIOS:                      # fixed order, no randomisation
    dataset, overrides = s.build()                     # injects flaws, registers dataset
    for seed in (7, 17, 27):
        spec = _spec_for(s, dataset, overrides, seed)  # statement, models, metric, folds, seed
        baseline_execution = execute(spec, dataset)    # same folds, same seed
        baseline = baseline_verdict(baseline_execution)  # paired t only
        result = Orchestrator(ctx).run(...)            # full ASVL loop
        record: verdict, flags, detected/missed/extra, durations, seed
    aggregate_seeds(runs)                              # modal verdict, majority detection, stability
summarise(results)                                     # metrics of §4, scenario and pooled level
reproducibility_check(results, sample=first 2 ok)      # re-run at the same seed, compare verdict + delta
write_study(payload, reports/)                         # benchmark-<id>.json
```

Operational notes:

- Scenarios run sequentially in declaration order, and seeds within a scenario in list order; there is
  no randomisation and no blocking. With fifteen scenarios × 3 seeds that is acceptable; at 30+
  scenarios it would need to be justified or randomised.
- A scenario that raises is recorded with `status = "error"` for both conditions and its expected flags
  moved to `missed`. Errors are never silently dropped from the denominator.
- Wall-clock timings are from the same machine, same process. They are not comparable across machines
  and should be reported as a ratio only.
- The harness writes a single JSON artefact per study (`benchmark-<id>.json`), which is the input to
  the results document.

---

## 6. Ablation plan

The main study answers "does the loop help". Ablations answer "which part". All are specified here, run
after the main study, reported in the results document.

| # | Ablation | Manipulation | Question |
| --- | --- | --- | --- |
| A1 | Probe families off | Run with `only=` subsets of `CHALLENGE_CLASSES`: leakage only; stability+robustness only; statistics+validation only | Which family carries detection? Does any family never fire? |
| A2 | Downgrade rule | (i) no downgrade (report flags, keep verdict); (ii) downgrade only on `FATAL`; (iii) full `UNDERMINING` rule | Does the verdict algebra change outcomes, or are flags decorative? (F3 in RESEARCH_GAP) |
| A3 | Test family | paired t only; t + Wilcoxon; all three (conjunction) | Cost in false rejections of requiring all three, versus gain in unsafe acceptance |
| A4 | Multiplicity | none; Holm; Benjamini–Hochberg | Does the correction matter at family size 3? |
| A5 | Protocol strength | `n_repeats` ∈ {1, 2, 3}; `n_splits` ∈ {3, 5, 10}; holdout on/off | Sensitivity of verdicts to the design parameters |
| A6 | Probe thresholds | Vary the numeric cut-offs (duplicate overlap 10%/2%, leakage separation 0.985/0.90, retention 40%/70%, power ratio 1.0/1.3) by ±50% | Are verdicts threshold-sensitive? A verdict that flips on a threshold is not robust |
| A7 | Intensity and budget | `intensity` ∈ {0.6, 0.8, 1.2, 1.5}; `challenge_budget` ∈ {60, 120, 300} s | How much does compute buy? Where do probes start skipping? |
| A8 | Repair loop | `max_repairs` ∈ {0, 1, 2} | Does repair improve verdicts, or just move the goalposts? |
| A9 | Base dataset substitution | Re-run flaw scenarios on a second base dataset (e.g. `wine`) with the same injectors | Are detections dataset-specific artefacts? |
| A10 | Metric substitution | Same scenarios under `balanced_accuracy` instead of `macro_f1` | Does the primary metric choice drive the outcome? (a meta-version of `metric_shopping`) |

Each ablation reports the same six metrics as the main study. A2 and A3 are the load-bearing ones: if
the verdict is unchanged with the downgrade rules removed, the platform's central mechanism does
nothing.

---

## 7. Analysis plan

- **Primary comparison:** unsafe acceptance rate, PROOFLOOP vs baseline, on 9 scenarios. Report as a
  paired 2×2 table (accept/reject × method) with the exact McNemar test and a count, not a rate with a
  confidence interval that a reader will over-interpret at n = 9.
- **Secondary:** verdict accuracy (15), detection rate (8 planted flags), overhead ratio,
  reproducibility (2 re-runs), seed stability per scenario, and the pooled per-seed counts of §4.1.
- **No p-value is reported for the primary outcome as if it were confirmatory at n = 9.** The study is
  descriptive; the confirmatory version needs independent scenario authorship and the ablations.
- **Per-scenario table is mandatory**, not optional: scenario, truth, baseline verdict + p, PROOFLOOP
  verdict + p_adj + confidence, flags fired, detected/missed. Summary rates without the table hide
  which scenarios failed.
- **Per-probe detection matrix is mandatory**: rows = probes, columns = scenarios, cells = fired /
  expected / not applicable. This is the antidote to F4 in
  [docs/RESEARCH_GAP.md](RESEARCH_GAP.md).
- Missing data: an errored scenario counts as a failure to detect in both conditions. No imputation.
- All artefacts (study JSON, seed, code version, environment fingerprint) ship with the results.

---

## 8. Pre-registration style statement

This is the text that will be deposited before the confirmatory run. It is **not yet registered**; the
registration step is listed in [docs/ROADMAP.md](ROADMAP.md) Phase 7. The value of writing it now
is that it constrains what the results document is allowed to claim.

> **Study.** Effect of an adversarial self-verification loop on the acceptance of unsupported machine
> learning claims.
>
> **Design.** Paired within-scenario comparison; fifteen scenarios with pre-declared ground truth;
> three seeds per scenario (7, 17, 27); baseline = conventional paired t-test decision; intervention =
> PROOFLOOP ASVL loop.
>
> **Primary outcome.** Unsafe acceptance rate over scenarios whose ground truth is not `supported`.
> Directional prediction: PROOFLOOP ≤ baseline.
>
> **Secondary outcomes.** False rejection rate over the six `supported` scenarios (18 pooled positive
> runs); verdict accuracy; detection rate of planted flaws; reproducibility of verdict and effect on a
> seed-identical re-run; seed stability; verification overhead ratio.
>
> **Inclusion.** All fifteen scenarios in `SCENARIOS` at commit-time of the freeze. No scenario is added
> or removed after the first run of the confirmatory study.
>
> **Exclusions.** A scenario is excluded only if its dataset cannot be constructed (e.g. an sklearn
> loader unavailable in the pinned environment), and the exclusion is reported with the error.
>
> **Deviations.** Any change to scenario definitions, probe thresholds, or decision rules after the
> freeze is recorded in a dated deviations log in the results document, with the reason and the effect
> on the outcome.
>
> **Analysis.** Rates reported with counts; McNemar exact test for the paired primary comparison;
> per-scenario and per-probe tables reported in full; ablations A1–A10 reported whether or not they
> favour the platform.
>
> **Prediction registered in advance.** We expect the baseline to accept at least some of the
> `invalid` and `inconclusive` scenarios (that is the premise of the study) and we expect
> `subgroup_stability` to skip on datasets without a low-cardinality feature. If the baseline accepts
> nothing, the study has no signal and will be reported as such.

---

## 9. Threats to validity

Ordered by how much damage each would do.

| Threat | Why it threatens the result | Mitigation |
| --- | --- | --- |
| **Scenario–probe circularity** | Scenarios were designed knowing the probes; detection may be engineered rather than discovered | Independent authorship of a held-out scenario set; report both; prefer the held-out set in the abstract |
| **n = 15, six positives** | Rates are coarse; even 0 false rejections in 6 leaves a wide bound | Extended in v1.1 to 6 positives × 3 seeds; report counts and the pooled 18, never a precision claim |
| **Synthetic data** | `nonlinear_gap`, `null_gap`, `fragile_gap`, `simpson_gap`, `weak_effect` are generated; generators encode assumptions the probes share | Add real datasets (OpenML/UCI) with known published comparisons; A9 |
| **Ground truth is a judgement** | `inconclusive` vs `refuted` for `null_effect` is a choice; `fragile` is a category the project invented | Declare the label rules (done, §2.1); sensitivity analysis treating `inconclusive` as failure |
| **Thresholds tuned on the same data** | Probe cut-offs were calibrated with `scripts/check_challenges.py` on these generators | A6 threshold sweep; report verdicts at ±50% cut-offs |
| **Baseline is a straw man** | A paired t-test with no correction is weaker than careful practice | State explicitly that the baseline is the *common* practice, not the *best* practice; add a "careful baseline" (Holm + holdout + effect threshold, no probes) as A3 |
| **Timing non-comparability** | Overhead depends on hardware, BLAS threading, and probe skipping | Report ratio only, with the environment fingerprint; report skip counts alongside |
| **Repair confound** | PROOFLOOP may change the dataset/metric mid-run, so the final verdict is not "the same question" | Report iterations per scenario; A8 with `max_repairs = 0` |
| **Single machine, single run** | No independent replication of the study itself | Publish study JSON + seeds; invite re-run; reproducibility check is a start, not a substitute |
| **Researcher degrees of freedom in reporting** | Many ways to summarise eleven scenarios | Pre-registration (§8); mandatory full tables |

---

## 10. What the results document must contain

Checklist for `docs/BENCHMARK_RESULTS.md` (it is written after the run; this file does not contain
results):

1. Environment fingerprint (`environment_fingerprint()`), code version, commit hash, study JSON path.
2. The six metrics for both conditions, with denominators and counts.
3. Per-scenario table (§7).
4. Per-probe detection matrix.
5. Iteration counts and repair actions per scenario.
6. Reproducibility check output, including any non-identical re-runs.
7. Ablations A1–A10, including null results.
8. Deviations log relative to this protocol.
9. A paragraph naming the result that would have falsified the platform's premise, and whether it
   occurred.

---

## 11. Amendment v1.1 — 2026-11-25

The v1.0 study (eleven scenarios, one seed) was reported first. This amendment records what changed
afterwards and before the v1.1 run, so the two are not conflated.

**Change.** Four `supported` scenarios were added (`clean_linear_gap`, `clean_multiclass_gap`,
`clean_radial_gap`, `clean_small_effect`), and every scenario now runs at seeds {7, 17, 27}. The harness
aggregates with a modal verdict and majority detection (§4.1). No threshold, probe or decision rule was
changed; the added scenarios use only datasets and estimators the platform already supported.

**Why.** §4.1 of the v1.0 protocol required ≥6 positives across ≥3 datasets and ≥3 model pairs,
including a small true effect, at 3 seeds. This is that requirement being met, not a new one.

**Deviation log.**

1. The small-effect scenario took two attempts. The first (12% of rows following a weak interaction,
   RF vs LogReg, 2400 rows) produced a *negative* gap of about −0.018 on all three seeds: the tree did
   not recover the interaction at that sample size. It was discarded before the study and is not
   reported as a result. The second design — a correctly specified logistic model against a depth-6
   tree on a noisy linear boundary — gives +0.015…+0.020 with all ten paired folds agreeing.
2. The four new scenarios were piloted at seed 7 (the small-effect one at all three seeds) before the
   run. Scenario *selection* therefore saw seed-7 outcomes. The study itself uses all three seeds and
   reports seed stability per scenario, so the spread is visible.
3. `clean_multiclass_gap` raised an `overfitting_probe` flag in the seed-7 pilot without changing its
   verdict. It is recorded as an extra flag, not as an expected detection.
4. Intensity is 0.8 — the protocol's declared value and the `run_study` default. The v1.0 results
   document's reproduce line showed `--intensity 0.7`; the v1.1 run supersedes the v1.0 numbers
   entirely, so the two sets are never mixed.

**What this does not fix.** Scenario–probe circularity remains: one author wrote both. Only independent
scenario authorship addresses it.

---

## References

- Bouthillier, X. et al. (2021). *Accounting for Variance in Machine Learning Benchmarks.* [arXiv:2103.03098](https://arxiv.org/abs/2103.03098)
- Demšar, J. (2006). *Statistical Comparisons of Classifiers over Multiple Data Sets.* [jmlr.org](https://www.jmlr.org/papers/v7/demsar06a.html)
- Kapoor, S., Narayanan, A. (2022). *Leakage and the Reproducibility Crisis in ML-based Science.* [arXiv:2207.07048](https://arxiv.org/abs/2207.07048)
- Nosek, B. A., Ebersole, C. R., DeHaven, A. C., Mellor, D. T. (2018). *The preregistration revolution.* PNAS 115(11):2600–2606. [doi:10.1073/pnas.1708274114](https://www.pnas.org/doi/10.1073/pnas.1708274114)
- Open Science Collaboration (2015). *Estimating the Reproducibility of Psychological Science.* [PubMed 26315443](https://pubmed.ncbi.nlm.nih.gov/26315443)
