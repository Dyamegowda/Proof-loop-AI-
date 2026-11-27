# Research gap and positioning

What PROOFLOOP AI claims to contribute, what it explicitly does not claim, which prior work it builds
on, and what evidence would destroy the contribution. Written to be usable by a reviewer who wants to
reject the paper: every claim below is paired with the observation that would falsify it.

**Method note.** This is a targeted review of the work the project builds on, not a systematic review.
Sources were located and read on 2026-11-25; each is linked where it is discussed. A systematic search
(ACM DL, NeurIPS/ICML/PMLR proceedings, Scopus) is required before submission and is listed as an open
task in [docs/ROADMAP.md](ROADMAP.md). Absence of a prior system in this document means "not found
by a targeted search", not "does not exist".

---

> **Note on Vector Naming:** The canonical codebase in `proofloop/agents/adversarial_agent.py` (`CANONICAL_VERIFICATION_VECTORS`) implements **18 deterministic verification vectors** (7 Core ASVL + 9 Quality/Drift/Structural Leakage + 2 Causal Audits). Any earlier reference to "14 probes" below reflects an early draft benchmark protocol.

## 1. The three literatures this sits between

PROOFLOOP is not the first system in any of these three areas. Its claim depends on what happens when
they are combined, so they need to be separated first.

| Literature | What it established | What it left as an interface, not an implementation |
| --- | --- | --- |
| **Agentic hypothesis validation** | LLM agents can design and run falsification experiments, with Type-I error control, across several scientific domains [Huang et al., 2025](https://arxiv.org/abs/2502.09858); end-to-end paper generation is feasible at low cost [Lu et al., 2024](https://arxiv.org/abs/2408.06292) | Neither targets *model-vs-model* comparisons on a fixed dataset, and neither scores its verdicts against planted ground truth |
| **ML validity and reproducibility** | Leakage is pervasive and systematic, with a taxonomy of 8 types across 17 fields [Kapoor & Narayanan, 2022](https://arxiv.org/abs/2207.07048); benchmark variance from sampling, initialisation and hyper-parameters is large enough to flip conclusions [Bouthillier et al., 2021](https://arxiv.org/abs/2103.03098); seed choice alone can produce outliers [Picard, 2021](https://arxiv.org/abs/2109.08203) | These are *diagnoses and reporting proposals* (model info sheets, variance-aware protocols). The checks are performed by humans, inconsistently |
| **Metascience of false findings** | Flexibility in analysis inflates false positives [Simmons et al., 2011](https://pubmed.ncbi.nlm.nih.gov/22006061); most findings in low-power fields are more likely false than true [Ioannidis, 2005](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.0020124); 36 of 100 replications reproduced a significant result, at half the original effect size [Open Science Collaboration, 2015](https://pubmed.ncbi.nlm.nih.gov/26315443); transparency standards exist as journal policy [Nosek et al., 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4550299) | Preregistration and disclosure are *social and editorial* mechanisms. Compliance is voluntary and unverifiable at the level of a single reported number |

Common structure: each line of work says *what should be checked* or *what should be disclosed*.
None of them ships a component that performs the checks on a specific claim and emits a verdict that
can be audited and re-derived.

---

## 2. POPPER (ICML 2025) — closest in spirit

**What it does.** Huang, Jin, Li, Li, Candès and Leskovec present an agentic framework in which "LLM
agents design and execute falsification experiments targeting [a hypothesis's] measurable
implications", with "a novel sequential testing framework [that] ensures strict Type-I error control
while actively gathering evidence from diverse observations". It is demonstrated on six domains
including biology, economics and sociology, and is reported to match human scientists on complex
biological hypotheses at roughly a tenth of the time [Huang et al., 2025](https://arxiv.org/abs/2502.09858)
([ICML 2025 poster](https://icml.cc/virtual/2025/poster/44356)).

**Where PROOFLOOP differs — mechanically, not rhetorically.**

| Dimension | POPPER | PROOFLOOP |
| --- | --- | --- |
| Hypothesis type | Free-form, often about the world ("X affects Y") | Fixed shape: model A vs model B on metric M on dataset D |
| Who designs the falsification tests | LLM agents, per hypothesis | Nobody at run time: 14 deterministic probes, fixed in code |
| Error control | Sequential testing with alpha spending across looks | Holm–Bonferroni over a 3-test family, with a conjunction rule |
| Failure mode of the test designer | An LLM can propose a weak or irrelevant test; the sequential framework controls error, not test quality | Probes are auditable but *fixed*: a hypothesis whose weakness is not covered by one of the 14 probes is not caught |
| Ground truth | Compared against human scientist judgement | Compared against planted ground truth in 10 synthetic/controlled scenarios |
| Provenance | Not the focus | Hash-chained evidence ledger per run |

**Honest reading.** POPPER is the more general system and was published first; its sequential-testing
contribution is stronger statistically than anything here. PROOFLOOP's differences are narrower:
determinism (a verdict is a pure function of seeds and data), a fixed probe battery that can be scored,
and a benchmark of the *meta-question* ("does this workflow accept claims it should reject?"). The two
are complementary: POPPER's test-generation could in principle supply probes to a system like this one,
and would need a scoring harness to be evaluated the way §6 proposes.

---

## 3. The AI Scientist (2024) — opposite objective

**What it does.** Lu et al. describe "the first comprehensive framework for fully automatic scientific
discovery", in which a frontier LLM generates research ideas, writes code, executes experiments,
visualises results, writes a full paper and runs a simulated review, at under $15 per paper
[Lu et al., 2024](https://arxiv.org/abs/2408.06292).

**Why the comparison matters.** The AI Scientist optimises for *production* of research artefacts. Its
evaluation criterion is whether a generated paper clears a (simulated) acceptance threshold. That is a
different objective function from *refusal*: a system tuned to produce papers has no incentive to
report that its own result is fragile, and its automated reviewer scores presentation, not validity.

PROOFLOOP is not a competitor and does not generate ideas, code, or prose. It is the component such a
system would need before its output could be trusted: an execution layer that tries to destroy the
claim and a verdict layer that can say `invalid`. The positioning is deliberately unglamorous — a
verification substrate is only useful if it is boring and deterministic.

---

## 4. Leakage and reproducibility in ML-based science

**Kapoor & Narayanan.** A survey finding leakage "has led to severe reproducibility failures", with
errors in 17 fields collectively affecting 329 papers, a taxonomy of 8 leakage types, and a
reproducibility study of civil-war prediction in which "all papers claiming the superior performance
of complex ML models compared to LR models fail to reproduce due to data leakage"
[Kapoor & Narayanan, 2022](https://arxiv.org/abs/2207.07048). Their proposal is a reporting artefact —
*model info sheets* — that would have made each detected error visible.

This is the single most important input to PROOFLOOP's design, and the distinction is precise:

> A model info sheet is a **document a human fills in**. PROOFLOOP's leakage probes are **code that
> runs** and whose output cannot be omitted from the verdict.

That difference is the whole argument for an execution-based intervention over a documentation-based
one. It is also a vulnerability: a fixed probe battery can only catch leakage types it implements.
`target_leakage_scan` covers the "single feature equals the label" case; `duplicate_contamination`
covers row duplication; `negative_control` covers train/test information flow. Several of Kapoor &
Narayanan's eight types — notably those arising from temporal ordering and from feature construction
across the full dataset — are **not** covered. The repair path (drop the column, de-duplicate) is also
narrower than the taxonomy.

**Sculley et al.** The technical-debt framing names the mechanisms that make ML systems drift:
entanglement ("We refer to this here as the CACE principle: Changing Anything Changes Everything"), undeclared consumers,
pipeline jungles, configuration issues, and hidden feedback loops
[Sculley et al., 2015](https://papers.neurips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems.pdf).
Two of these map directly onto implementation choices here:

- *Configuration issues* → `HypothesisSpec.fingerprint()` and `Execution.protocol_fingerprint` make the
  configuration a content-addressed object rather than ambient state.
- *Entanglement* → preprocessing is inside the pipeline per fold, so changing a scaler cannot silently
  change what the test fold saw.

The paper is a diagnosis of organisational cost, not a verification method; using it as a citation for
"why provenance matters" is fair, using it as evidence that PROOFLOOP works would not be.

**Benchmark variance.** Bouthillier et al. model the benchmarking process and find that variance from
data sampling, parameter initialisation and hyper-parameter choice markedly affects results, and that
adding more sources of variation to an imperfect estimator approaches the ideal estimator at a 51-fold
reduction in compute cost [Bouthillier et al., 2021](https://arxiv.org/abs/2103.03098). This is the
justification for `n_repeats > 1` and for the `seed_sensitivity` and `split_sensitivity` probes. It is
also a warning: PROOFLOOP's default of 2–3 repeats is well below what that analysis would recommend for
a high-variance comparison, and the platform's own MDE is optimistic because it treats folds as
independent ([docs/METHODOLOGY.md](METHODOLOGY.md) §7, §14).

**Seed lottery.** Picard scanned up to 10⁴ seeds on CIFAR-10 and found it "surprisingly easy to find an
outlier that performs much better or much worse than the average"
[Picard, 2021](https://arxiv.org/abs/2109.08203). `seed_sensitivity` implements a two-to-three-seed
version of this check — enough to catch a claim living inside seed noise, far too few to characterise
the seed distribution. Stated as a limitation, not a feature.

**Paired tests over folds.** Demšar recommends the Wilcoxon signed-rank test for comparing two
classifiers across datasets, and warns about the assumptions of parametric tests in this setting
[Demšar, 2006](https://www.jmlr.org/papers/v7/demsar06a.html). PROOFLOOP runs Wilcoxon *and* t *and*
sign-flip, and requires all three to survive — a conservative response to exactly that warning.

---

## 5. Metascience: why a verdict layer, not a checklist

**Ioannidis (2005)** gives the framework PROOFLOOP's verdict layer is implicitly built around: the
post-study probability that a finding is true depends on prior odds, power and bias, and is worse for
small studies, small effects, greater flexibility, and more teams probing the same question
[Ioannidis, 2005](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.0020124).
Three of those factors are directly addressable in code: power (`power_analysis`, MDE), flexibility
(`HypothesisSpec` is frozen before execution; metric changes are recorded amendments), and small
effects (the practical threshold `min_effect`, not just `p < 0.05`).

**Simmons, Nelson & Simonsohn (2011)** demonstrated that flexibility in collection, analysis and
reporting "dramatically increases actual false-positive rates", to the point where a researcher is
often more likely to find false evidence than true evidence, and proposed disclosure requirements
[Simmons et al., 2011](https://pubmed.ncbi.nlm.nih.gov/22006061). PROOFLOOP's response is structural:
the metric, the dataset, the seed, the fold count and the threshold are all fixed in a fingerprinted
object before the first fit.

**Open Science Collaboration (2015)** replications of 100 studies: 97% of originals were significant,
36% of replications were, and replication effects were half the magnitude of originals
[Open Science Collaboration, 2015](https://pubmed.ncbi.nlm.nih.gov/26315443). The relevant lesson for a
platform is the *shrinkage*: a pipeline that reports an effect without an independent replication check
is reporting an upward-biased number. Hence the holdout is carved before any fit and used once.

**Nosek et al. (2015)** — the TOP guidelines: eight standards (citation, data, analytic methods,
materials, design/analysis transparency, preregistration of studies, preregistration of analysis plans,
replication), each at three levels of stringency [Nosek et al., 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4550299).
PROOFLOOP machine-enforces a subset of the *design and analysis transparency* standard (the spec and
protocol fingerprints) and nothing of the registry/preregistration standards. It is not a
preregistration system and should not be described as one; a preregistration-style statement for its own
benchmark is in [docs/BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md) §8.

**Nosek et al. (2018)** sharpens the point that matters here: the distinction between prediction and
postdiction is what preregistration protects, and mistaking one for the other "reduces the credibility
of research findings" [Nosek et al., 2018](https://www.pnas.org/doi/10.1073/pnas.1708274114). A
fingerprinted spec fixes the *analysis*; it cannot fix the fact that the hypothesis may have been
generated by looking at the data. PROOFLOOP can report that the spec was fixed before execution. It
cannot report that the idea was.

---

## 6. The gap, stated precisely

> Comparative ML claims are usually evaluated by a single execution of a single protocol, judged by a
> single test, and reported without the negative results of attempts to break them. The diagnostics
> that would catch the common failure modes exist in the literature as *recommendations* and the
> transparency that would make a verdict auditable exists as *editorial policy*. What is missing is a
> workflow in which execution, adversarial falsification, independent verification and evidence
> provenance are **the same artefact** — one run, one fingerprint, one verdict — and in which the
> workflow's own error rates can be measured against planted ground truth.

PROOFLOOP's proposed contribution is that artefact, with four specific commitments:

1. **Execution and falsification share one evidence base.** The 14 probes re-use the fold-level
   predictions from the primary execution and refit only when deliberately perturbing the design
   (`challenges/base.py`, `ChallengeContext.rerun`). The claim and its attacks cannot drift apart.
2. **Verification is mechanical and has veto power.** A statistically significant effect is downgraded
   to `inconclusive` when a high-severity probe fails (`UNDERMINING`), and to `invalid` when a critical
   data flaw is found (`FATAL`). The rule is in the code and in the decision table, not in a reviewer's
   judgement.
3. **Provenance covers the decision, not just the data.** The evidence chain records dataset,
   protocol, per-iteration execution summaries, every probe outcome and every verdict, each hashing its
   predecessor (`agents/evidence_agent.py`).
4. **The workflow is itself measurable.** Eleven scenarios with pre-declared ground truth let the
   *platform* be scored: unsafe acceptance rate, false rejection rate, detection rate, reproducibility,
   verification overhead (`benchmark/`). Whether it scores well is the open question, and the results
   document is pending.

Commitment 4 is the one that distinguishes a research contribution from a tool. A verification platform
that cannot be wrong in a measurable way is a style preference.

---

## 7. What would falsify the novelty claim

Stated as falsifiable conditions, in decreasing order of damage:

| # | Observation | Consequence |
| --- | --- | --- |
| F1 | A published system already runs model-vs-model comparisons through a fixed battery of leakage/stability/robustness probes, applies a mechanical downgrade rule, and seals the result in a hash chain | The integration claim is gone; at most an independent re-implementation |
| F2 | The benchmark shows PROOFLOOP's unsafe-acceptance rate is not lower than the paired-t baseline on the planted-flaw scenarios | The core value proposition fails; the platform would be overhead without benefit |
| F3 | The downgrade rules are shown to be *equivalent* to a single pre-registered rule (e.g. "CI above threshold and holdout agrees"), with no scenario where a probe changes the verdict | The 14-probe battery is decoration; the contribution reduces to a decision rule |
| F4 | Detection is driven by one probe family only (e.g. everything is caught by `target_leakage_scan`), and the rest never fire | The battery is narrower than claimed; the "14 probes" framing is misleading |
| F5 | An independent group cannot reproduce a verdict from the published seeds and fingerprint | The provenance and reproducibility commitments fail |
| F6 | POPPER, configured for a fixed dataset and a model pair, achieves equal error control with better power | PROOFLOOP is a narrower, less capable instance of an existing framework |
| F7 | Reviewers show the probes are a re-labelling of standard clinical-trial reporting checks (CONSORT/TRIPOD-style), with no ML-specific content | Novelty is packaging, not method |

**Already partially triggered.** F5 is weakened by a fact discovered while writing these docs: two runs
with identical seeds reproduce the verdict, effect, interval and p-value exactly, but produce
**different evidence fingerprints**, because each ledger entry hashes a wall-clock timestamp
(`agents/evidence_agent.py`, the `"at": round(time.time(), 3)` field). The chain is tamper-evident, not
bit-reproducible. Details and the fix are in [docs/REPRODUCIBILITY.md](REPRODUCIBILITY.md) §4.

**Already partially conceded.** F4 is a live risk: in the one full run available
(`reports/smoke_run.json`) zero probes fired, and the scenario table in
[docs/BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md) shows that several scenarios declare the *same*
expected probe (`power_analysis` for two scenarios, `subgroup_stability` for one that frequently skips).
A per-probe detection table is therefore mandatory in the results, not optional.

---

## 8. Claims this document does not make

- Not "the first" anything. Not first to apply falsification to ML, not first to detect leakage
  automatically, not first to hash evidence, not first to benchmark reproducibility.
- Not "automated science". The platform does not generate hypotheses, and its parser is a regex
  lexer (`engine/spec.py`), not a language model.
- Not "solves the reproducibility crisis". It makes one class of claim — a paired model comparison on a
  fixed dataset — auditable and hard to over-claim. That is a small, specific slice.
- Not "statistically novel". The tests are textbook; the composition rule (require all three, Holm-corrected,
  plus holdout and probes) is conservative engineering, not a new estimator.
- Not "validated". Benchmark results are pending; `docs/BENCHMARK_RESULTS.md` will be generated by the
  study and is deliberately absent from this documentation set.

---

## 9. Open questions for the review

1. Is a fixed probe battery the right granularity, or should probes be selected per hypothesis (as
   POPPER does) with the battery as a floor?
2. Does the conjunction rule (all three tests) cost more power than it buys in robustness? The benchmark
   can answer this directly by comparing unsafe-acceptance and false-rejection rates against a
   single-test variant.
3. Is the confidence heuristic worth reporting at all before calibration? An uncalibrated scalar invites
   exactly the over-reading the platform exists to prevent.
4. How should the platform be scored when the ground truth is itself a modelling choice — e.g.
   `fragile_gap` declares `truth = "fragile"`, which is a category the platform invented?

---

## References

All URLs opened on 2026-11-25.

- Bouthillier, X., Delaunay, P., Bronzi, M., Trofimov, A., Nichyporuk, B., Szeto, J., Sepah, N., Raff, E., Madan, K., Voleti, V., Kahou, S. E., Michalski, V., Serdyuk, D., Arbel, T., Pal, C., Varoquaux, G., Vincent, P. (2021). *Accounting for Variance in Machine Learning Benchmarks.* MLSys 2021. [arXiv:2103.03098](https://arxiv.org/abs/2103.03098)
- Demšar, J. (2006). *Statistical Comparisons of Classifiers over Multiple Data Sets.* JMLR 7:1–30. [jmlr.org](https://www.jmlr.org/papers/v7/demsar06a.html)
- Huang, K., Jin, Y., Li, R., Li, M., Candès, E. J., Leskovec, J. (2025). *Automated Hypothesis Validation with Agentic Sequential Falsifications.* ICML 2025. [arXiv:2502.09858](https://arxiv.org/abs/2502.09858) · [ICML poster 44356](https://icml.cc/virtual/2025/poster/44356)
- Ioannidis, J. P. A. (2005). *Why Most Published Research Findings Are False.* PLoS Med 2(8):e124. [doi:10.1371/journal.pmed.0020124](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.0020124)
- Kapoor, S., Narayanan, A. (2022). *Leakage and the Reproducibility Crisis in ML-based Science.* [arXiv:2207.07048](https://arxiv.org/abs/2207.07048). Journal version: *Patterns* (2023), [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2666389923001599) — journal-version figures not checked; the numbers quoted above are the arXiv's.
- Lu, C. et al. (2024). *The AI Scientist: Towards Fully Automated Open-Ended Scientific Discovery.* [arXiv:2408.06292](https://arxiv.org/abs/2408.06292)
- Nosek, B. A., Alter, G., Banks, G. C., Borsboom, D. et al. (2015). *Promoting an Open Research Culture* (TOP guidelines). Science 348(6242):1422–1425. [PMC4550299](https://pmc.ncbi.nlm.nih.gov/articles/PMC4550299)
- Nosek, B. A., Ebersole, C. R., DeHaven, A. C., Mellor, D. T. (2018). *The preregistration revolution.* PNAS 115(11):2600–2606. [doi:10.1073/pnas.1708274114](https://www.pnas.org/doi/10.1073/pnas.1708274114)
- Open Science Collaboration (2015). *Estimating the Reproducibility of Psychological Science.* Science 349(6251):aac4716. [PubMed 26315443](https://pubmed.ncbi.nlm.nih.gov/26315443)
- Picard, D. (2021). *torch.manual_seed(3407) is all you need: On the influence of random seeds in deep learning architectures for computer vision.* [arXiv:2109.08203](https://arxiv.org/abs/2109.08203)
- Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., Chaudhary, V., Young, M., Crespo, J.-F., Dennison, D. (2015). *Hidden Technical Debt in Machine Learning Systems.* NeurIPS 28. [PDF](https://papers.neurips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems.pdf) · [abstract](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems)
- Simmons, J. P., Nelson, L. D., Simonsohn, U. (2011). *False-Positive Psychology: Undisclosed Flexibility in Data Collection and Analysis Allows Presenting Anything as Significant.* Psychol Sci 22(11):1359–1366. [PubMed 22006061](https://pubmed.ncbi.nlm.nih.gov/22006061)
