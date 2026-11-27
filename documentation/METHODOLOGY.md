# Methodology

Everything the platform does statistically, written twice: first in plain language for a reader who
has never run a paired test, then formally for a reader who wants to check the implementation. Every
formula below is the one in the code, with the file and symbol named so it can be checked.

Scope: **binary and multiclass classification only**. There is no regression path, no time-series
path, and no causal-identification machinery in this version.

---

## 0. The question being answered

A hypothesis in PROOFLOOP has a fixed shape:

> Model **A** (treatment) beats model **B** (baseline) on metric **M** on dataset **D**, in direction
> *greater* or *less*, by at least **min_effect**.

`HypothesisSpec` (`engine/spec.py`) refuses to exist without all of those, plus `alpha`, `seed`,
`n_splits`, `n_repeats`, `holdout_fraction` and `min_effect`. A free-text claim is parsed by
`parse_hypothesis()` and every field it could not resolve is reported in `warnings[]` rather than
silently defaulted without notice.

This shape matters. "A beats B" is a paired comparison on a *fixed dataset*, so the inferential
target is the sampling variability of the fold-level difference — not the variability of datasets
drawn from some population. That is a narrower claim than "A is a better algorithm", and the
documentation should not be read as the latter.

---

## 1. Paired repeated stratified cross-validation

**In plain terms.** Split the data into five parts. Train on four, test on the fifth; rotate until
every part has been the test set once. That is one "repeat". Do it again with a different shuffle —
that is a second repeat. Now you have 10 test results instead of one, and you can see how much the
answer moves when the split changes.

"Stratified" means each part keeps the same class balance as the whole dataset, so a 94/6 dataset does
not produce a fold with no minority rows. "Paired" is the part that everyone skips: **both models are
evaluated on exactly the same folds**, so the difference on fold *k* is a difference between two
predictions on the same rows. Comparing two independent means would throw away that pairing and make
the test far less sensitive.

**Formally.** `repeated_stratified_folds(y, n_splits=5, n_repeats=3, seed=7)` in `core/splits.py`
builds `n_repeats × n_splits` folds. For repeat *r*, the splitter is
`StratifiedKFold(n_splits, shuffle=True, random_state=seed + 101r)`. It refuses to run when the
smallest class has fewer than `n_splits` members.

For fold *k*, treatment and baseline are fitted on `X[train_k]` and scored on `X[test_k]`. The
quantity carried forward is

```
d_k = M(A, test_k) − M(B, test_k),        k = 1 … K        K = n_repeats × n_splits
```

with `M` the claim metric. Defaults: `K = 15` (3 × 5); the smoke run used `K = 10` (2 × 5).

Resampling is seeded from the hypothesis spec, so the fold assignment is part of the claim's identity,
not an ambient detail. `fold_signature()` hashes the test indices and feeds the protocol fingerprint.

**Why repeats and not just folds.** A single 5-fold split gives five correlated numbers; the spread
between them understates the uncertainty of the estimate because the training sets overlap heavily.
Repeating with fresh shuffles at least exposes split-to-split variability. It does not fully solve the
dependence problem — see §14.

---

## 2. Preprocessing inside the pipeline

**In plain terms.** If you standardise a feature using the mean and standard deviation of the *whole*
dataset before splitting, the test rows have already influenced the transformation applied to the
training rows. The model gets a small, invisible peek. The fix is mechanical: put the scaler inside
the model object so it is fitted on training rows only, every fold.

**Formally.** `build_estimator()` (`ml/model_zoo.py`) returns a `sklearn.pipeline.Pipeline`:

```
[("impute", SimpleImputer(strategy="median")),
 ("scale",  StandardScaler()),          # only when ModelInfo.needs_scaling
 ("clf",    <estimator>)]
```

`evaluate_model()` calls `pipeline.fit(X[train], y[train])` per fold and never touches `X[test]`
during fitting. Consequently imputation statistics, scaling statistics, and any estimator-internal
selection are fold-local. The scaler is present for Logistic Regression, SVM, k-NN and MLP; tree
ensembles skip it.

**Known deviation.** Uploaded CSVs are cleaned at *ingest* time, before any split: non-numeric columns
are factorised, missing values are filled with column medians over the full frame
(`data/registry.py`, `save_upload_bytes`). Median imputation is unsupervised, so the leak is mild, but
it is a full-dataset statistic and therefore a deviation from the principle above. Built-in and
synthetic datasets contain no missing values, so the deviation does not affect the benchmark.

---

## 3. Bootstrap confidence interval

**In plain terms.** You have 10 fold differences. To know how precisely their average is pinned down,
pretend the 10 numbers are the population, draw 10 of them at random *with replacement*, average, and
repeat 5,000 times. The middle 95% of those averages is the interval. If that interval sits entirely
above your practical threshold, the effect is bigger than the threshold by more than the noise.

**Formally.** `bootstrap_ci(values, n_boot=5000, alpha=0.05, seed=spec.seed)` in `core/stats.py`:
draw `B × n` indices uniformly with replacement, compute the row means, and take the
`alpha/2` and `1 − alpha/2` empirical quantiles. `verify()` calls it with `B = 5000` and the
hypothesis seed, so the interval is reproducible bit-for-bit on the same machine.

The interval is computed on `d_k`, then *oriented* by the claimed direction:

```
oriented = sign · d,        sign = +1 for "greater", −1 for "less"
```

so `low > threshold` always means "the effect exceeds the practical threshold in the claimed
direction", regardless of whether the claim is "higher" or "lower".

**Not corrected for fold dependence.** Percentile bootstrap over correlated fold differences answers
"how much would this average move if these 10 folds were redrawn from the same pool", not "how much
would it move if the dataset were redrawn". It is a faithful summary of the evidence in hand and
should not be read as a dataset-level confidence interval.

---

## 4. Three tests, and the conjunction rule

**In plain terms.** The platform runs three different tests on the same ten differences. They disagree
when the data are weird: the t-test assumes roughly bell-shaped differences, the Wilcoxon test only
assumes they are symmetric-ish and uses ranks, and the sign-flip test asks "how often would random
sign flips produce a difference this large?". A claim is accepted only if **all three** survive
correction. This is deliberately conservative: an evidence platform should err towards "inconclusive",
not towards "supported".

**Formally.**

| Test | Implementation | Statistic | Assumption |
| --- | --- | --- | --- |
| Paired t | `paired_t_test` → `scipy.stats.ttest_rel(d, 0)` | `t = d̄ / (s_d/√n)`, `df = n−1` | differences approximately normal |
| Wilcoxon signed-rank | `wilcoxon_test` → `scipy.stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")` | rank sum of positive differences | symmetric distribution under H₀; needs `n ≥ 5` |
| Sign-flip randomisation | `sign_flip_test` | absolute mean difference under random sign assignment | symmetry under H₀; exact for `n ≤ 16` |

Degenerate cases are handled conservatively rather than crashing:

- `paired_t_test` returns `p = 1.0` when fewer than 2 non-NaN differences exist or all differences are
  identical.
- `wilcoxon_test` returns `p = 1.0` with note `insufficient_pairs` when `n < 5`.
- `sign_flip_test` enumerates all `2^n` sign vectors for `n ≤ 16` (exact p, no Monte-Carlo error);
  beyond that it draws `n_resamples = 20000` and applies the `+1` correction
  `p = (count + 1)/(B + 1)`, which is never zero.

**The conjunction rule.** `verify()` collects the three p-values, applies Holm (§5), and then takes

```
p_adjusted = max(adjusted.values())
```

Not the minimum. A verdict of `supported` requires `p_adjusted < alpha`, which — because the maximum
of the adjusted values is below alpha only if *every* adjusted value is — means **all three tests must
pass after correction**. The binding constraint is the least significant of the three readings. This is
stricter than the usual "reject if any adjusted p < alpha" use of Holm.

`verify()` also accepts an `extra_tests` mapping that would join the family, but the orchestrator never
populates it: in practice the family size is 3, as reported in `statistics.tests_in_family`.

---

## 5. Holm–Bonferroni

**In plain terms.** Testing three things at once inflates the chance that one of them looks significant
by luck. Holm's procedure sorts the p-values and raises the bar for each one according to how many
tests are still in play: the smallest p is multiplied by 3, the next by 2, the largest by 1, and the
results are forced to be non-decreasing. It controls the chance of *any* false rejection across the
family, without assuming the tests are independent.

**Formally.** `holm_bonferroni(p_values)` sorts ascending; for rank *i* (0-based) out of *m*:

```
adj_i = min(1, (m − i) · p_i)
adj_i = max(adj_i, adj_{i−1})          # enforce monotonicity
```

`benjamini_hochberg()` is implemented alongside it as an FDR sensitivity check but is not used in
verdict construction.

---

## 6. Effect size

**In plain terms.** "Significant" answers "is it probably not zero?", not "is it big?". The platform
reports the average difference in the metric's own units (that is what a reader cares about) plus a
standardised version so effects are comparable across metrics. The standardised version divides the
average difference by the spread of the differences.

**Formally.** `cohens_dz(d) = d̄ / s_d` with `s_d` the sample standard deviation (`ddof=1`). Reported
as `effect_size_dz`, oriented by the claim direction. The conventional anchors 0.2 / 0.5 / 0.8 are
*conventions* for "small / medium / large" and are not used as decision thresholds anywhere in the
code; the decision uses the metric-unit threshold `spec.threshold = max(margin, min_effect)`.

Also reported: `probability_superiority`, the bootstrap fraction of resampled means above zero
(`probability_of_superiority`, 2,000 resamples). It is descriptive and is not used in the verdict.

---

## 7. Minimum detectable effect

**In plain terms.** With ten paired folds and a given amount of noise, there is a smallest true
difference the design could reliably notice. If the effect you measured is below that floor, "not
significant" means "this study could not have seen it", not "there is nothing there". Reporting the
floor turns an uninformative null into an honest statement about the design.

**Formally.** `mde_paired(sd, n, alpha=0.05, power=0.8)`:

```
MDE = (z_{1−α/2} + z_{power}) · s_d / √n
```

with `z` the standard normal quantile. `verify()` puts this in `power.mde_80pct` and the observed
effect beside it. `power_analysis` flags the design at moderate severity when
`|effect| / MDE < 1.0`, and at low severity when `< 1.3`.

`achieved_power()` exists in `core/stats.py` but is not called by the verdict path.

**Caveat.** `n` here is the number of *paired folds*, not the number of rows, and the formula treats
those folds as independent draws. Because folds share training data, this MDE is optimistic — the true
resolution is worse than the number printed. It is a floor on the design's capability, not a promise.

---

## 8. Holdout replication

**In plain terms.** Before anything is fitted, set aside 20% of the rows and do not look at them. At
the end, fit each model once on the remaining 80% and check whether the direction of the difference
agrees with the cross-validated answer. This is the cheapest independent check available, and it is
the one most often skipped.

**Formally.** `holdout_split(y, test_size=0.2, seed=spec.seed + 991)` carves a stratified holdout once
in `execute()`, before folds are used. `evaluate_model()` fits each model on the holdout's training
portion and evaluates once on the holdout rows; results are kept in `ModelResult.holdout` with
`y_true`, `y_pred`, `y_score`. When tuning is enabled, the tuning pool is restricted to the holdout's
training rows, so the replication set stays untouched by every choice the platform makes.

`holdout_signed = sign · (M_A − M_B)` on the holdout. The verdict uses it in two ways:

- it blocks `supported` when `holdout_signed < −min_effect` (the holdout points the other way);
- it feeds the confidence heuristic (§12).

`holdout_replication` (a probe) additionally computes a McNemar-style exact binomial test on discordant
pairs — `binomtest(b_only, b_only + c_only, 0.5)`, where `b_only` counts rows only the treatment got
right — and flags high severity when the signed holdout delta reverses; moderate when the holdout
effect is below 35% of the cross-validated estimate. A sign; no magnitude test enters the verdict.

---

## 9. Leakage, duplicates, negative control

Three distinct failure modes, three distinct remedies. Conflating them is why leakage is so often
"fixed" by deleting a column that was not the problem.

**9.1 Target leakage** — `target_leakage_scan`.

*Plain terms.* Score each feature on its own for how well it separates the classes. A single column
with near-perfect separation is either a genuine miracle or a copy of the answer. If its name also
sounds like an outcome (`outcome`, `readmission`, `mortality`, `defaulted`, `confirmed`…), treat it as
leakage until proven otherwise.

*Formally.* For binary targets, separation is `|AUC − 0.5| · 2` using the feature as the score. For
multiclass, the mean of the one-vs-rest separations. Mutual information is computed for evidence.
Severity: `≥ 0.90` separation **and** a suspicious name → `critical`; `≥ 0.985` separation regardless
of name → `high`; suspicious name **and** `≥ 0.75` → `moderate`. A critical or high flag carries
`repair_hint = {"action": "drop_features", "features": [...]}` and is in the `FATAL` set, so the verdict
becomes `invalid`.

**9.2 Duplicate contamination** — `duplicate_contamination`.

*Plain terms.* If the same row appears in training and test, the model can memorise it. Duplicates are
invisible in aggregate metrics: nothing in the score says "this test row was memorised".

*Formally.* Rows are rounded to 8 decimals and hashed; for every fold, the fraction of test rows whose
hash also appears in that fold's training rows is computed. Mean overlap `> 10%` → `critical`;
`> 2%` → `high`; dataset-level duplicate fraction `> 1%` with contained splits → `low`. In the `FATAL`
set.

**9.3 Negative control** — `negative_control`.

*Plain terms.* Shuffle the labels so there is nothing to learn, refit the whole pipeline, and check
that performance collapses to chance. If a model still scores well on random labels, information is
crossing the train/test boundary somewhere you did not look.

*Formally.* Permute `y` (1 permutation, or 2 when `intensity ≥ 1.2`), refit the treatment model on
3 (or 5) folds, and compare mean balanced accuracy to `1/n_classes` with a one-sided one-sample t-test.
Excess `≥ 0.20` with `p < 0.05` → `critical`; `≥ 0.08` with `p < 0.05` → `high`. In the `FATAL` set.

**Repair, not concealment.** `engine/repair.py` can drop the flagged columns or de-duplicate, but it
does so as a *new iteration* with a recorded amendment; the pre-repair iteration remains in
`iterations[]` and in the evidence chain.

---

## 10. Noise and ablation

**In plain terms.** Two ways a "real" difference turns out to be an artefact. First, it exists only on
pristine measurements, so adding realistic noise erases it. Second, it is really a claim about one
column: remove that column and the advantage disappears.

**Noise** — `noise_robustness`. Additive Gaussian noise scaled by each feature's own standard
deviation, at 15% (default) or at 10% and 25% (when `intensity ≥ 1.2`); refit both models on the same
folds, with the same seed. Reported as `retention = signed_delta_noisy / signed_delta_primary`.
Reversal → `high`; retention `< 40%` → `high`; `< 70%` → `moderate`.

**Ablation** — `feature_ablation`. Drop the treatment model's top-1 (and top-3 at high intensity)
features by importance and refit. Reversal → `high`; retention `< 35%` → `high`; `< 60%` →
`moderate`. Importances come from the first fold's fitted pipeline, so ablation does not require an
extra full-data fit.

Both probes are guarded by `ctx.has_claimed_effect()`: if the baseline comparison shows no advantage
to destroy, they return `passed` with `variants = 0` rather than manufacturing noise-driven reversals.

**Generalisation gap** — `overfitting_probe`. Compares training-fold accuracy with held-out accuracy
for both models. A large gap unique to the treatment model undermines the claim: gap `> 0.35` and
excess `> 0.12` → `high`; gap `> 0.20` and excess `> 0.08` → `moderate`.

Implementation quirk: `train_score` is computed only for `fold.index == 0` of each repeat (to avoid an
extra prediction pass per fold), so the "training accuracy" is one or two folds' worth, averaged
against test accuracy over all folds. The comparison is coarse but consistent between the two models.

---

## 11. Subgroup analysis

**In plain terms.** An aggregate advantage can be a composition effect: model A is better on average
because it is better on the easy subgroup that happens to dominate the sample, while being worse
inside the subgroup that matters. Splitting the held-out predictions by subgroup and recomputing the
difference catches this without refitting anything.

**Formally.** `subgroup_stability` selects a grouping feature: `meta["group_feature"]` if declared by
the generator (the `simpson_gap` dataset declares `group`), otherwise the lowest-cardinality integer
column with 2–6 levels and a smallest level of at least `max(10, 5% of rows)`. For each level, it
takes the stored per-fold `y_true`/`y_pred`/`y_score` for *both* models, restricts to rows of that
level (requiring ≥ 8 rows per fold), recomputes the metric per fold, and averages.

Reversal inside any subgroup by more than `min_effect` → `high`. Spread greater than
`max(0.08, 2.5 · |aggregate|)` → `moderate`.

The probe skips itself — `status="skipped"`, severity `none` — when no feature has 2–8 usable levels
or fewer than two subgroups have enough rows. **This is the single most common skip in practice**: in
`reports/smoke_run.json` the `nonlinear_gap` dataset has no discrete feature, so
`subgroup_stability` reports "Grouping feature does not have 2-8 usable levels."

Implementation quirk: `_group_feature` has a fallback that returns the top-importance feature labelled
`"top-importance feature (quantile cut)"`, but no quantile cut is performed afterwards — a continuous
feature then fails the `2 ≤ levels ≤ 8` check and the probe skips. The label is aspirational.

---

## 12. Verdict construction

The decision is a deterministic function of (a) the paired fold evidence, (b) the holdout, and (c) the
probe outcomes. No language model participates. Rules are applied in this order
(`engine/verification.py`):

### Decision table

| # | Condition | Verdict | Reason code |
| --- | --- | --- | --- |
| 1 | Any **critical** flag whose `challenge_id` ∈ `FATAL` = {`target_leakage_scan`, `duplicate_contamination`, `negative_control`} | `invalid` | `fatal_flaw` |
| 2 | `CI_low > threshold` **and** `p_adjusted < alpha` **and** `consistency ≥ 0.80` **and** holdout not contradictory **and** no undermining flag | `supported` | `resolved_effect`, `fold_consistency`, `holdout_agrees` |
| 3 | `CI_high < −threshold` **and** `p_adjusted < alpha` | `refuted` | `opposite_direction` |
| 4 | `p_adjusted < alpha` **and** `consistency ≤ 0.25` | `refuted` | `consistent_absence` |
| 5 | Otherwise | `inconclusive` | `interval_spans_threshold`, `not_significant`, `inconsistent_folds` |

Then, in this order:

| # | Post-condition | Effect |
| --- | --- | --- |
| 6 | A **high**-severity flag whose id ∈ `UNDERMINING` = {`split_sensitivity`, `seed_sensitivity`, `noise_robustness`, `feature_ablation`, `holdout_replication`, `metric_shopping`} and status ∈ {`supported`, `refuted`} | downgrade to `inconclusive`, code `fragile_under_falsification` |
| 7 | `holdout_signed < −min_effect` and status ≠ `invalid` | `supported` → `inconclusive`, code `holdout_disagrees` |
| 8 | `coverage < 0.70` | reason only, code `incomplete_falsification` — no downgrade |
| 9 | Fewer than 5 paired folds | force `inconclusive` (unless `invalid`), code `too_few_folds` |

`consistency` is `sign_consistency(diffs, direction)` — the fraction of fold differences with the
claimed sign. Threshold: 80% for support.

`threshold` is `max(spec.margin, spec.min_effect)`; default `min_effect = 0.01`, i.e. one percentage
point of the metric.

**Deliberate asymmetries.** A `refuted` verdict needs statistical resolution in the *opposite*
direction; failing to find an effect is not evidence of absence unless the design had the power to find
one. Critical flags hold for `supported`, `refuted` and `inconclusive` alike — contaminated evidence is
not weak evidence, it is not evidence.

**Note on rule 6.** `holdout_replication` and `metric_shopping` are in `UNDERMINING`, so a
high-severity flag from either downgrades a `supported` verdict. `imbalance_probe`,
`overfitting_probe`, `protocol_audit`, `power_analysis` and `subgroup_stability` are not in either set:
they inform the reader and can lower confidence, but only a repair or a statistical failure changes
the verdict.

---

## 13. Confidence heuristic

**This number is a heuristic. It is not a calibrated probability.** "Confidence 0.95" does not mean
"95% chance the claim is true". Nothing in this version has been calibrated against outcomes — that
requires the benchmark study, and even then calibration would be per-domain. Read the number as a
bounded summary of how much evidence the platform accumulated and how much of it survived attack.

**Formally** (`verify()`):

```
statistical  = 1 − min(0.999, p_adjusted)
strength     = clip((effect − threshold) / max(3·threshold, 0.05), 0, 1)
replication  = 1.0 if holdout agrees in direction and |holdout| ≥ 0.3·|effect|
               0.25 if holdout disagrees in magnitude
               0.5 if no holdout exists
consistency  = sign_consistency(diffs, direction)

confidence = 0.4·statistical + 0.2·consistency + 0.2·strength + 0.2·replication
```

then multiplicative penalties per flag: `×0.78` for each `high`, `×0.93` for each `moderate`,
`confidence = min(confidence, 0.25)` for any `critical`; a coverage factor
`min(1, 0.6 + 0.4·coverage_ratio)`; floors of `0.9` for `invalid` and `0.55` for `refuted`; and a final
clip to `[0.03, 0.98]`.

**Worked example** — `reports/smoke_run.json`, verdict `supported`:

```
p_adjusted  = 0.0078125   → statistical = 0.9922 → 0.4 · 0.9922 = 0.3969
consistency = 0.90                              → 0.2 · 0.90   = 0.1800
effect 0.0695, threshold 0.01, denominator max(0.03, 0.05) = 0.05
            strength = clip(1.19) = 1.0         → 0.2 · 1.0    = 0.2000
holdout +0.1369 ≥ 0.3 · 0.0695                  → 0.2 · 1.0    = 0.2000
                                                          sum = 0.9769
coverage 13/14 = 0.9286 → factor 0.6 + 0.4·0.9286 = 0.9714
confidence = 0.9769 · 0.9714 = 0.9490            → reported 0.949 ✓
```

The arithmetic reproduces the stored value exactly, which is the point: the number is auditable, not
mystical. Its interpretation is still a convention.

Two properties worth knowing when reading the number:

- It is dominated by `p_adjusted` (weight 0.4) and saturates: any `p_adjusted` near zero gives
  `statistical ≈ 1`. A very small p-value cannot push confidence above ~0.98 by itself.
- A single `high` flag costs 22% of the score, which usually moves a borderline `inconclusive` well
  below 0.5. That is intentional: the number should reflect the worst thing found, not the average.

---

## 14. What this methodology does not do

Stated plainly, because a methods section that lists only strengths is not a methods section.

1. **Fold dependence is not modelled.** Paired tests over 10–15 folds from overlapping training sets
   are anti-conservative in a way the bootstrap does not fix. Corrections exist (Nadeau–Bengio style
   variance corrections); this version does not implement them.
2. **The primary estimate is not nested.** Hyper-parameter search, when enabled, is budgeted and
   restricted to the holdout's training portion, but the reported fold metrics are not obtained from a
   fully nested procedure. Tuning is therefore **off by default** (`spec.tune = False`), and the
   `tuning.py` docstring names the reason: searching many configurations and reporting the best
   inflates the winner.
3. **One holdout, one shot.** A single 20% holdout gives a coarse replication check with no interval
   of its own. Repeating the whole study with different holdout seeds is a benchmark-level concern,
   not a per-run one.
4. **Confidence is uncalibrated** (§13).
5. **Binary/multiclass only.** No regression, no survival, no ranking metrics, no multi-label.
6. **Fixed probe thresholds.** The cut-offs (10% overlap, 0.90 separation, 40% retention…) were set by
   judgement and calibrated informally with `scripts/check_challenges.py`. They are constants in code,
   not estimated quantities; the benchmark protocol ([docs/BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md))
   treats their sensitivity as an ablation.
7. **No correction across scenarios.** Each hypothesis is its own family. Running 50 hypotheses through
   the platform produces 50 Holm families, not one.
8. **`success` is defined by the spec, not by the world.** If the prose parser resolves the wrong
   dataset, every downstream statistic is correct about the wrong question. Hence `warnings[]` and
   `parse.confidence` are surfaced rather than hidden.

---

## References

- Bouthillier, X. et al. (2021). *Accounting for Variance in Machine Learning Benchmarks.* [arXiv:2103.03098](https://arxiv.org/abs/2103.03098)
- Demšar, J. (2006). *Statistical Comparisons of Classifiers over Multiple Data Sets.* JMLR 7:1–30 — recommends the Wilcoxon signed-rank test for two classifiers. [jmlr.org](https://www.jmlr.org/papers/v7/demsar06a.html)
- Holm, S. (1979). *A Simple Sequentially Rejective Multiple Test Procedure.* Scand J Statist 6(2):65–70 — **citation to verify** (no open-access copy located; JSTOR record 4615733).
- Ioannidis, J. P. A. (2005). *Why Most Published Research Findings Are False.* PLoS Med 2(8):e124. [doi:10.1371/journal.pmed.0020124](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.0020124)
- Kapoor, S., Narayanan, A. (2022). *Leakage and the Reproducibility Crisis in ML-based Science.* [arXiv:2207.07048](https://arxiv.org/abs/2207.07048)
- Nosek, B. A., Ebersole, C. R., DeHaven, A. C., Mellor, D. T. (2018). *The preregistration revolution.* PNAS 115(11):2600–2606. [doi:10.1073/pnas.1708274114](https://www.pnas.org/doi/10.1073/pnas.1708274114)
- Picard, D. (2021). *torch.manual_seed(3407) is all you need.* [arXiv:2109.08203](https://arxiv.org/abs/2109.08203)
- Simmons, J. P., Nelson, L. D., Simonsohn, U. (2011). *False-Positive Psychology.* Psychol Sci 22(11):1359–1366. [PubMed](https://pubmed.ncbi.nlm.nih.gov/22006061)
- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences*, 2nd ed. — source of the 0.2/0.5/0.8 effect-size conventions; **citation to verify**.
