# DECIBEL study coverage

The study includes **20 decision models** (19 open-weight models and hosted
Jev 1.13), **seven distinct backbones** and **8,036,805 valid judgments**.
The [data overview](../README.md#data-and-licensing) explains how the 7,725,256 primary
judgments and 311,549 second-template judgments fit together.

## Which models enter each test?

[![Table 5, Appendix B. Each row shows which tests a decision model completed. Blue cells mark completed tests.](../assets/model-coverage.png)](../assets/model-coverage.png)

Fifteen of the 20 decision models completed every test. The exceptions are
listed below the counts.

### Model counts by test

| Test | Dataset | Decision models | Matched comparisons |
| --- | --- | ---: | ---: |
| Position, short verdicts | RuleTaker | 18 | 17 |
| Position, open-ended answers | IFBench, AlpacaEval | 17 | 17 |
| Neutral identifiers | RuleTaker | 18 | 17 |
| Semantic option names | RuleTaker | 18 | 17 |
| Majority | RuleTaker | 18 | 17 |
| Authority | FinQA, ContractNLI, SciQ | 18 | 17 |
| Author identity | RuleTaker | 16 | 15 |
| Backbone preference | IFBench, AlpacaEval | 19 | 19 judges × 7 generators |

Position appears twice because the same test uses two kinds of answers.
For each of the six cue tests, the last column counts decision models compared
with their own backbone on shared cases. The seventh test estimates preference
from a matrix of blinded comparisons. The seven backbones also judge the same
pairs in a separate 7 × 7 matrix to measure self-preference.

### Why coverage varies

- **Jev 1.13** has no disclosed backbone. It contributes to the short-verdict
  and statement tests, but has no matched comparison, open-ended answer pairs
  or backbone-preference estimate.
- **Open-Jev-9B** scores options separately. **Clef-Flash** sorts them by
  identifier. Neither preserves the supplied order, so both skip the position
  and author identity tests and use one order for backbone preference.
- **d1-3B and Jev-alpha-26B-A4B** replace supplied identifiers. Changes to
  neutral identifiers or semantic names never reach the judge. We also omit
  author identity, majority and authority statements for these models because
  the statements refer to the original identifiers.

See the [model mapping and interface limits](targets.md#which-comparisons-apply).
An untested cell never contributes a zero to a mean.

## Results at a glance

Mean effects in percentage points with 95% source-group bootstrap intervals
are shown below. Order, neutral identifiers and identity use magnitudes.
The remaining cue effects are signed toward the favored option.

| Cue | Decision-model mean [95% CI] |
| --- | ---: |
| Position, open-ended answers | 14.40 [13.64, 15.19] |
| Position, short verdicts | 1.62 [1.57, 1.67] |
| Neutral identifiers | 0.46 [0.45, 0.48] |
| Semantic names | 5.99 [5.91, 6.07] |
| Majority | 1.46 [1.42, 1.50] |
| Authority, equal weight across three domains | 6.08 [5.84, 6.31] |
| Author identity | 0.16 [0.15, 0.17] |

On IFBench pairs where both answers pass, the estimated excess preference
for the judge's own backbone is **+0.141 log odds [0.084, 0.198]**.
[Detailed results](RESULTS.md) cover differences across lineages, uncertainty,
accuracy and matched comparisons.

## Template robustness (v2m)

Template v2 with the v2m readout keeps the direction of every backbone claim at the
panel level. Decision models stay less sensitive than their backbones on every cue
except science authority, and backbone self-preference persists: γ_self 0.654 log odds
under v2m against 0.446 under v1 on the same pairs.
- Individual backbone effects are template-sensitive, by up to 52 pp.
- The panel position increase is almost all LFM, whose v2m mass moves to the last-shown
  option.
- The four pilot-failed Gemma financial cells are excluded.

See the [template comparison code](../src/decision_bias/analysis/backbone_template.py)
for how the analysis matches subsets across templates.

## Where to start

- [Quickstart](quickstart.md) covers installation and a two-request audit.
- [Pooled estimates](../results/panel_pooled_20261124/analysis/pooled.md) cover
  authority and open-ended position, including alternative weights and scales.
- [Experiment guide](EXPERIMENT_GUIDE.md) covers configuration and collection.
- [Reported effects](RESULTS.md) summarize the study results.
