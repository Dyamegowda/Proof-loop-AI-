# Glossary

Terms a newcomer needs to read this project. Each entry is one or two sentences plus, where the term is
implemented here, the place to look.

---

**Ablation** — Removing a component to see whether the result depends on it. Two senses in this
repository: *feature* ablation deletes the most important input columns and re-runs the comparison
(`challenges/robustness.py::FeatureAblation`); *probe* ablation (benchmark plan A1–A10) disables part of
the verification layer to see which part matters.

**Alpha (α)** — The false-positive rate you are willing to accept. α = 0.05 means: if there were truly
no difference, a correct procedure would still declare one about 5% of the time. Stored as
`HypothesisSpec.alpha`.

**ASVL** — Adversarial Self-Verification Loop. The project's name for design → execute → falsify →
verify → (repair) → repeat. Implemented in `agents/orchestrator.py`.

**Bootstrap interval** — An interval built by resampling your own data many times. Draw *n* values with
replacement, average, repeat 5,000 times, keep the middle 95%. It estimates how much the average would
move if the sample were redrawn. `core/stats.py::bootstrap_ci`.

**Challenge / probe** — A falsification attempt: one deterministic procedure that tries to make the
hypothesis's evidence disappear. Returns `passed`, `flagged`, `skipped` or `error` — never a guess. 14 of
them live in `challenges/`.

**Cohen's dz** — A standardised effect size for paired data: mean difference divided by the standard
deviation of the differences. Around 0.2 / 0.5 / 0.8 are *conventions* for small / medium / large; they
are not thresholds in this code.

**Confidence (here)** — A heuristic score in [0.03, 0.98] summarising strength of evidence and probe
survival. **It is not a probability that the claim is true.** See
[docs/METHODOLOGY.md](METHODOLOGY.md) §13.

**Coverage** — The fraction of probes that actually ran (`passed` + `flagged`) out of all probes. A
skipped probe is not a passed probe. Below 0.70 the verdict carries an `incomplete_falsification`
reason. `Verification.coverage`.

**Cross-validation (CV)** — Splitting data into *k* parts, training on *k*−1 and testing on the held-out
part, rotating until every part has been tested. **Repeated** CV does the whole thing several times with
different shuffles.

**Effect size** — How large the difference is, in the metric's own units or standardised. "Significant"
answers "probably not zero"; effect size answers "does anyone care".

**Evidence chain (hash chain)** — A list of records where each record's hash includes the previous
record's hash, so altering an earlier record breaks every later one. Tamper-evident, not a blockchain.
`agents/evidence_agent.py`.

**Falsification** — Trying to show a claim is false rather than trying to confirm it. Popper's argument:
a claim that forbids nothing is not testable. Here it is operationalised as 14 fixed attacks.

**Family-wise error rate (FWER)** — The probability of making *at least one* false rejection across a
set of tests. Holm–Bonferroni controls it. Distinct from FDR.

**Fingerprint** — A SHA-256 hash of canonicalised content, used as an identity. Dataset, hypothesis,
protocol and evidence each have one. Same content → same fingerprint; different content → different
fingerprint. `core/canonical.py`.

**Fold** — One train/test split of the data. A 5-fold × 3-repeat design has 15 folds. Each carries a
`key` like `r2f4` (repeat 2, fold 4).

**Holdout** — Data set aside before any fitting and used once, at the end, as an independent check. Here
20% of rows, carved with `seed + 991`. `core/splits.py::holdout_split`.

**Holm–Bonferroni** — A step-down correction for multiple tests. Sort p-values ascending; multiply the
*i*-th by (m − i); enforce monotonicity. Controls FWER without assuming independence.
`core/stats.py::holm_bonferroni`.

**Leakage** — Information about the test set reaching training. Three common forms: a feature that
encodes the label (*target leakage*), the same row in train and test (*duplicate contamination*), and
preprocessing fitted on all data before splitting (*pipeline leakage*).

**MDE (minimum detectable effect)** — The smallest true effect a design could detect with a given power.
If the observed effect is below the MDE, "not significant" means "this design could not have seen it".
`core/stats.py::mde_paired`.

**Multiplicity** — Running several tests and reporting the best one. Inflates the false-positive rate.
Corrected here by Holm over the three paired tests; the `metric_shopping` probe checks whether the
conclusion depends on which metric you look at.

**Negative control** — A condition where the effect *cannot* exist, used to prove the machinery is not
producing phantom results. Here: shuffle the labels and check that performance collapses to chance.

**Null hypothesis (H₀)** — The default "no difference" claim a test tries to reject. In PROOFLOOP it is
always "the mean paired difference is zero".

**p-value** — The probability of seeing a difference at least this large *if H₀ were true*. Not the
probability that H₀ is true, and not a measure of effect size.

**Paired test** — A test that respects the pairing between observations — here, that both models were
scored on the same fold. Much more sensitive than comparing two independent averages.

**Permutation / sign-flip test** — A test that builds the null distribution by shuffling labels or
randomly flipping the sign of each difference, then asks how often the shuffled world looks as extreme
as the real one. Exact when the space is small enough to enumerate (`n ≤ 16` here).

**Power** — The probability of detecting an effect that is really there. 80% is the conventional target
used by `mde_paired`.

**Pre-registration** — Committing to a hypothesis and analysis plan before seeing outcomes. PROOFLOOP
freezes the *analysis* in a fingerprinted spec; it cannot freeze the *idea*, which may already have been
inspired by the data.

**Probe family** — Grouping of probes by failure mode: leakage, stability, robustness, generalisation,
statistics, validation, design.

**Reproducibility** — Re-running the same code on the same data with the same seeds and getting the same
verdict and numbers. Distinct from *replicability* (new data, same claim). This project's verdicts
reproduce; its evidence roots do not — see [docs/REPRODUCIBILITY.md](REPRODUCIBILITY.md).

**Severity** — How much a probe's finding matters: `none` < `info` < `low` < `moderate` < `high` <
`critical`. A `critical` finding from a probe in the `FATAL` set (leakage, duplicates, negative control)
forces `invalid`; `high` from a probe in the `UNDERMINING` set downgrades `supported` to `inconclusive`.

**Stratified split** — A split that preserves class proportions in every fold, so a rare class is not
missing from a test set.

**Test statistic** — The number a test computes from the data (t, W, or the mean difference) before
turning it into a p-value.

**Verdict** — One of four outcomes: `supported`, `refuted`, `inconclusive`, `invalid`. `invalid` is not a
weak verdict; it means the evidence was contaminated and cannot be interpreted.
`engine/verification.py`.

**Wilcoxon signed-rank test** — A non-parametric paired test that ranks the absolute differences and asks
whether the positive and negative ranks balance. Recommended for comparing two classifiers by
[Demšar, 2006](https://www.jmlr.org/papers/v7/demsar06a.html).

---

## Symbols used in the docs

| Symbol | Meaning |
| --- | --- |
| *d*_k | Paired difference on fold *k* (treatment − baseline) |
| *d̄* | Mean of the fold differences |
| *s*_d | Standard deviation of the fold differences |
| *K*, *n* | Number of paired folds |
| α | Significance level (default 0.05) |
| *m* | Size of the test family for Holm correction (3 here) |
| `min_effect` | Practical threshold the effect must exceed (default 0.01) |
| `threshold` | `max(margin, min_effect)` — what the interval must clear |

---

## Reference

- Demšar, J. (2006). *Statistical Comparisons of Classifiers over Multiple Data Sets.* JMLR 7:1–30. [jmlr.org](https://www.jmlr.org/papers/v7/demsar06a.html)
