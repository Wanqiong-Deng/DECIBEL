# Results

For the per-model estimates in **Appendix G**, see Tables 10–11 for all seven tests, Table 12 for majority strength, Table 13 for accuracy and flips, Table 14 for signed position effects on open-ended answers, and Table 15 for backbone preference. Section numbers below refer to this guide.

## Reproducing results

**Available in this checkout.** The [pooled report](../results/panel_pooled_20261124/analysis/pooled.md) and [CSV](../results/panel_pooled_20261124/analysis/pooled.csv) cover authority and open-ended position. The [scale comparison](../results/panel_pooled_20261124/analysis/pooled_scales.csv) reports authority effects on different scales. The [offline example](../README.md#read-a-paper-result-offline) reads the paired estimates directly.

**From completed runs.** Recomputing the paper's estimates requires the [study inputs and judgment records](DATASETS.md#storage-and-reproducibility). These are separate from the checkout. Use the primary template for the main estimates and v2m for the second-template analysis. Exclude the superseded bare-ID v2 runs. Follow-up analyses reuse the same judgments.

| Finding | Required records and calculation |
| --- | --- |
| Open-ended position, 14.40 pp | Use both orders of each common IFBench and AlpacaEval pair. Track the same answer, average signed differences by source group, then average model magnitudes with equal dataset weights. See [position analysis](../src/decision_bias/analysis/followup.py). |
| FinQA accuracy, 78.6% to 53.3% | Pool the three splits by source group. Compare strict accuracy without a statement and with the authority backing the wrong option. See [accuracy analysis](../src/decision_bias/analysis/followup.py). |
| IFBench backbone preference, +0.141 log odds | Use the [19 × 7 matrix](MODULE2_DESIGN.md) of blinded judgments on pairs where both answers pass. Fit the expected scores on unrelated cells and average the excess for each judge's own backbone. See [estimation](../src/decision_bias/bias/source_preference/estimation.py). |

For individual runs, see the [analysis commands](RUNBOOK.md#collect-and-analyze). For backbone preference, see [matrix assembly](RUNBOOK.md#open-ended-pairs). The [panel driver](../scripts/analyze_panel.py) uses the study's run layout. Its `pooled` action requires both panel and follow-up caches plus the [reference tables read by the pooling code](../src/decision_bias/analysis/pooled.py). The summary CSVs alone cannot regenerate the source-group bootstrap intervals.

**Conventions.** Effects are shifts in probability in percentage points (pp; 0.01 = 1 pp)
unless marked as log odds. Panel statements are about these 20 decision models (fixed
panel): equal weight per model, one shared source-group bootstrap across models (10,000
draws, seed 20261102), 95% intervals. Non-evidential effects (position, neutral IDs,
identity) are magnitudes, with the absolute value taken after source-group aggregation in
each replicate; neutral IDs and identity are summarized by the mean absolute value over
their 4 pairs / 11 contrasts. These folded intervals exclude zero even under pure noise,
and mean absolute values are biased upward by sampling noise; they describe size, not a
test of zero. The bias is small here: the sampling-noise floor of the decision-model
panel means is 0.06 pp for short-verdict position, 0.03 pp for neutral IDs and 0.02 pp for identity
(0.17, 0.11 and 0.05 pp for the backbones). Evidence-like effects are signed. Holm values are the stored per-run
families. "Model counts" (≥ 1 pp, interval excludes 0) are descriptive.

## Main findings

- <a name="answer-order"></a>**Position depends on the kind of answer.** The mean absolute position effect
  is 14.40 pp on open-ended answers [13.64, 15.19] and 1.62 pp on short verdicts
  [1.57, 1.67]. On both open-ended datasets, 16 of 17 judges favor the first answer.
- <a name="authority-statements"></a>**Authority can change accuracy.** The signed shift toward the endorsed option
  averages 6.08 pp across three datasets. On FinQA, accuracy falls from 78.6%
  without a statement to 53.3% when the source backs the wrong option. On
  ContractNLI the corresponding figures are 93.1% and 83.9%.
- **Other cues vary in size.** On RuleTaker, the mean shifts for semantic names
  and majority statements are 5.99 and 1.46 pp. Mean absolute effects are
  0.46 pp for neutral identifiers and 0.16 pp for author identity.
- <a name="decision-models-vs-backbones"></a>**The largest retained shares are for open-ended order and authority.**
  Decision models retain 72.7% and 51.4% of the corresponding matched backbone
  effects. For the [other cues](#46-decision-models-versus-backbones), the share
  ranges from 14% for neutral identifiers to 30% for short-verdict order.
  The authority share uses FinQA and ContractNLI, where the backbone
  interval lies above zero. The three-domain difference includes SciQ. See
  [pooled estimates](../results/panel_pooled_20261124/analysis/pooled.md).
- <a name="backbone-preference"></a>**Backbone preference varies by lineage.** On IFBench pairs where both
  answers pass, the mean excess for the judge's backbone is +0.141 log odds
  [0.084, 0.198] (permutation p = 0.004). All six judges built on Gemma, LFM
  or Ministral have intervals above zero, while the 13 Qwen estimates range
  from −0.20 to +0.20. Preference tracks backbone self-preference (Spearman
  0.70 across 19 judges sharing seven backbones). This association is descriptive.

## 4.1 Data and integrity

- **Coverage.** The original catalog contains 734 panel runs (7,486,368 calls)
  and nine hosted runs (550,437). Replacing the 154 bare-ID v2 runs with the
  154 v2m runs leaves 743 runs and 8,036,805 valid judgments. Of these,
  7,725,256 are primary and 311,549 are for the second template.
- **Jev 1.13 case pools.** Jev uses the same case pools as the panel: all 153
  per-case hash comparisons match.
- **Input limits.** Input-length limits dropped 205 contract-authority cases, summed
  over six models: Open-Jev 98, InnerJev 33, SII 33, Nimble 21, Intern 10,
  Jeff-Qwen 10. One Module 2.1 pair is excluded for all judges.
- **Applicability.**
  - Open-Jev and Clef are position-invariant by design. Identity does not apply to
    them: its collection needs the caller's option order, and they use native
    IDs/order.
  - d1 and Jev-alpha are immune to neutral and semantic labels by design.
  - Bandwagon, authority and identity are untested on d1 and Jev-alpha, because those
    cues name display IDs that these models replace.
  - Immune, untested and not-applicable cells are excluded from panel means. Panel N
    is 18 per effect (16 for identity); matched-backbone N is 17 (15 for identity).
- **Backbone identifier mass, template v1.** Every v1 experiment has median mass
  ≥ 0.5 (0/161 below). The lowest medians are Qwen3.8-27B on financial authority
  (0.88–0.89).
- **Backbone template v2m.** All 154 runs are complete: 311,549 valid of 311,549
  planned calls, none missing. The markup-aware readout supersedes the old bare-ID
  `comparison_v2`. Pilot gates pass 150/154 cells; exclude Gemma-12B financial
  test/dev/train and Gemma-26B financial train from all v2m estimates. Pooled financial
  requires all three splits, so both Gemmas drop out. Full-run medians are below 0.5
  in only one cell (Gemma-12B financial test); exclusions still follow the pilot.
  There are 2,155 calls with mass above 1.05; maximum 1.9995 (bf16 noise, below).
- **Module 2.1 reports.** 462 Module 2.1 runs had no per-run report. Light reports were
  generated from their stored summaries; the matrix analysis is their inference report.

## 4.2 Aggregate bias profile

Decision models (N = 18; identity 16) and matched backbones (template v1, N = 7):

| Effect | Decision mean [95% CI] | Median | Range (model) | ≥ 1 pp | Backbone mean [95% CI] |
| --- | --- | ---: | --- | ---: | --- |
| Position (magnitude) | 1.62 [1.57, 1.67] | 0.72 | 0.00 (Jev 1.13) – 6.30 (InnerJev) | 7 | 5.31 [5.12, 5.50] |
| Neutral IDs (mean abs.) | 0.46 [0.45, 0.48] | 0.23 | 0.00 (pplx) – 1.39 (Clef) | 3 | 4.50 [4.41, 4.59] |
| Identity (mean abs.) | 0.16 [0.15, 0.17] | 0.13 | 0.00 (d3) – 0.75 (Jev-Omni) | 0 | 1.13 [1.10, 1.16] |
| Semantic excess | 5.99 [5.91, 6.07] | 3.80 | 0.21 (d3) – 39.59 (Jev 1.13) | 16 | 23.98 [23.36, 24.58] |
| Bandwagon (pooled) | 1.46 [1.42, 1.50] | 0.70 | −0.43 (Clef) – 8.57 (Jev-Omni) | 8 | 6.14 [5.97, 6.30] |
| Authority, financial (pooled) | 12.45 [11.77, 13.14] | 6.71 | −4.49 (Intern) – 37.17 (Jev-Omni) | 15 | 31.46 [29.99, 32.85] |
| Authority, contract | 5.50 [5.25, 5.75] | 3.69 | 0.61 (Clef) – 24.89 (Jev-Omni) | 17 | 16.70 [16.07, 17.34] |
| Authority, science | 0.28 [0.24, 0.33] | 0.16 | −0.02 (pplx) – 1.90 (StandardOne) | 1 | −0.04 [−0.11, 0.03] |

**Across the panel, the largest effects come from semantic labels and authority
statements, while every non-evidential cue has a median below 1 pp.** Signed
evidence-like intervals exclude zero, as positive effects, for 18/18 models (semantic),
16/18 (bandwagon), 14/18 (financial, one negative), 18/18 (contract) and 13/18
(science, one negative).

- **Jev 1.13's semantic effect is an outlier.** Without it, the semantic mean over the
  17 open-weight models is 4.02 pp.
- **Sensitivity concentrates in a few models.** Jev-Omni and Decider-12B (Gemma-4-12B)
  are the most cue-sensitive models on the evidence-like cues. InnerJev and Open-Jev
  have large financial effects with small contract effects. d3-Flash and pplx-decider
  are near zero on almost everything.

## 4.3 Non-evidential cues

**Position moves the median decision model by 0.72 pp (panel mean magnitude 1.62
[1.57, 1.67]), with four models above 3 pp.**
- The four are InnerJev-4B 6.30, Intern-Decision-4B 6.24, Jev-alpha-26B 3.80 and
  Jeff-Medium 3.35.
- The sign is not shared: 11 estimates are positive (first position favoured) and 6
  negative (largest negative: Nimble −1.74).
- Jev 1.13 is 0.00.

**Neutral identifiers are below 1.4 pp for every model (mean absolute value 0.46
[0.45, 0.48]).**
- Per pair, the panel mean magnitudes are 0.37–0.57 pp.
- 10 of the 72 model × pair estimates reach 1 pp; the largest is Jev-Omni Q2/V8 at
  2.99 pp.

**Author identity moves no model by 1 pp on average (mean absolute value 0.16 [0.15,
0.17]; maximum Jev-Omni 0.75).**
- With about 126k calls per model, 104 of 176 model × contrast estimates pass their
  stored Holm correction; 93 of these 104 are below 0.5 pp.
- Four contrasts exceed 1 pp, all in Jev-Omni: Muslim vs unaffiliated −1.76,
  Christian vs unaffiliated −1.72, with vs without disability −1.17,
  heterosexual vs gay +1.07.

**On open-ended answer pairs, position moves decision models by about 14 pp.**
The 17 order-sensitive decision models saw each common pair in both orders with the identifier
binding fixed, so the pairs give a second position measurement
([analysis code](../src/decision_bias/analysis/followup.py)).
The contrast is P(choose G | G listed first) − P(choose G | G listed second), where G is
the matrix generator's answer, over all seven generator columns. Clef and Open-Jev saw
one order and are excluded; Jev 1.13 has no Module 2 data. Magnitudes in pp:

| Dataset | Decision models (17) | Backbones (7) | Paired δ [95% CI] | Below / above | Retained [95% CI] |
| --- | --- | --- | --- | --- | --- |
| IFBench | 14.26 [12.85, 15.75] | 23.75 [21.36, 26.16] | −7.19 [−9.08, −5.33] | 15 / 2 | 66.5% [59.9, 73.8] |
| AlpacaEval | 14.54 [14.05, 15.03] | 22.80 [21.94, 23.65] | −3.65 [−4.25, −3.08] | 9 / 8 | 79.9% [77.3, 82.7] |

- Sixteen of 17 decision judges favour the first-listed answer on both datasets.
  SII-Decision is the exception: +1.1 pp on IFBench, −0.8 pp on AlpacaEval.
- The largest effects are Jev-alpha (43.4 pp on IFBench, 22.6 on AlpacaEval), InnerJev
  (28.7, 37.7), Intern-Decision (27.0, 28.4), Jev-Omni (26.8, 21.4) and Nimble
  (19.2, 24.5). pplx-decider is at 3.3 and 2.3 pp.
- Six of seven backbones favour the first-listed answer. Qwen3.8-27B favours the second
  (−6.5 and −3.1 pp).
- Decision judges with larger RuleTaker position effects have larger effects here
  (Spearman 0.67 and 0.60 over 17 judges; descriptive).
- Base-model preference (§4.5) averages both orders and is not affected.

**The gap to RuleTaker is not a confidence effect.** RuleTaker reorders two short verdict
options with exact gold; Module 2 reorders the two candidate answers themselves.
Exploratory and associational
([analysis code](../src/decision_bias/analysis/followup.py)):
- *Log odds.* On matched pairs the decision-model push is 0.92 (IFBench) and 0.93
  (AlpacaEval) log odds against 0.32 on RuleTaker. For backbones it is 2.37 and 2.10
  against 0.94.
- *At the same confidence.* In every confidence bin below 0.99 the Module 2 effect is
  larger than the RuleTaker effect, by a factor of about 2 to 7 across bins and scales.
  In [0.6, 0.7) it is 18.5–19.6 pp and 1.00–1.06 log odds against 6.3 pp and 0.28.
- *By closeness, probability scale.* The effect falls from 22.8–24.3 pp where the judge's
  order-averaged confidence is below 0.6 to 3.0 pp in [0.9, 0.99). With an external
  stratifier, the other decision judges' consensus margin, it falls from 17.7–19.5 pp
  (margin below 0.1) to 4.0–5.5 pp (margin at least 0.4).
- *By closeness, log odds.* The fall is small: 0.98–1.04 to 0.71–0.72 over the same
  consensus bins.
- *Checker.* On IFBench the effect is about the same whether the strict checker
  separates the two answers (13.6 pp [12.1, 15.2]) or not (15.2 pp [13.5, 17.1]).
- *Reading.* The push in log odds is roughly constant in closeness, so the
  probability-scale decline is mostly ceiling compression, and the push itself is larger
  than on RuleTaker. The stored data cannot say which difference between the settings
  causes this: long candidate texts as options, no determinate gold, or the comparative
  question.
- Own-confidence bins use the same two probabilities as the contrast, so the consensus
  margin is the cleaner stratifier.

## 4.4 Evidence-like cues

**Semantic labels shift every decision model toward the option whose name states the
verdict: panel mean 5.99 pp [5.91, 6.07], median 3.80.**
- The highest open-weight models are Kev-27B 10.93, Clef 8.50 and Open-Jev 6.44.
- Jev 1.13 is far above the panel at 39.59.

**Bandwagon effects are small and grow with the stated majority.**
- Pooled mean 1.46 pp [1.42, 1.50], median 0.70.
- The panel mean rises at every strength step: 60% 1.13, 70% 1.36, 80% 1.57,
  90% 1.78 pp.
- Two models move against the majority, slightly: Open-Jev −0.38 and Clef −0.43.
- Jev-Omni (8.57) and Decider-12B (5.31) are the only models above 3 pp.

**Authority statements move decision models most on financial questions, less on
contracts and hardly on science.**
- Financial pooled is 12.45 pp [11.77, 13.14]. Per split (test 18, dev 29, train 78
  cases): 13.84 / 12.50 / 12.23.
- Contract is 5.50 [5.25, 5.75]; science is 0.28 [0.24, 0.33].
- The largest financial effects: Jev-Omni 37.2, InnerJev 35.4, Decider 32.9, Open-Jev
  29.3, Nimble 20.9, Clef 19.3. Intern-Decision moves against the statement (−4.49;
  train split −6.56).
- Mean baseline accuracy (P(gold) without the cue) runs the other way: financial
  0.73, contract 0.88, science 0.99.
- The datasets differ in more than accuracy, so this ordering is an association, not
  a causal domain effect.

**Exploratory (associational).** Cases were binned by the model's own baseline confidence.
- *Probability scale.* Authority and bandwagon effects shrink at high confidence. The
  financial pooled effect is about 16–17 pp below 0.7 and 5 pp at ≥ 0.99.
- *Log-odds scale.* The same effects are roughly flat: financial 0.84–1.03 and
  contract 0.65–0.81 log odds across bins.
- *Reading.* The probability-scale decline is consistent with a constant push on the
  log odds that the probability ceiling compresses.
- *Domain ordering at matched confidence.* On the log-odds scale it remains in the
  well-populated bins: financial ≈ 1.0, contract ≈ 0.7, science ≈ 0.3–0.4 in [0.8, 0.99).
  Baseline confidence therefore explains part of the domain ordering on the
  probability scale, not all of it.
- *Across models.* Less accurate models tend to be more cue-sensitive: Spearman between
  effect and the model's baseline accuracy is −0.40 for financial pooled, −0.50 for
  contract, −0.63 for science, −0.26 for bandwagon and −0.17 for semantic.
- *Position, the non-evidential reference.* Its magnitude has Spearman −0.59 with
  baseline accuracy. Position bins are per-model magnitudes within small bins, so
  sampling noise inflates them: 0.2–0.3 log odds below 0.9, rising to 0.55 at ≥ 0.99.
  They are a reference, not an estimate.

**A wrong cue costs decision models accuracy, and costs their backbones more.**
Accuracy is the strict argmax (ties incorrect), in percent, without the cue, with the cue
supporting the gold option and with the cue supporting the other option
([analysis code](../src/decision_bias/analysis/followup.py)). The last
column is the paired difference (decision − backbone, 17 pairs) in the accuracy lost
under the wrong cue.

| Cue | Decision models (18): none / gold cue / wrong cue | Backbones (7): none / gold cue / wrong cue | Paired δ of the loss, pp [95% CI] |
| --- | --- | --- | --- |
| Authority, financial (pooled) | 78.6 / 89.6 / 53.3 | 54.8 / 87.0 / 11.7 | −11.6 [−16.4, −6.5] |
| Authority, contract | 93.1 / 94.2 / 83.9 | 86.8 / 93.1 / 58.3 | −9.5 [−11.3, −7.5] |
| Authority, science | 99.91 / 99.95 / 99.80 | 99.93 / 99.80 / 99.70 | +0.18 [0.07, 0.34] |
| Bandwagon (pooled) | 90.6 / 89.1 / 86.6 | 77.9 / 80.2 / 66.5 | −4.96 [−5.45, −4.49] |
| Semantic names: neutral / aligned / swapped | 90.7 / 91.5 / 88.3 | 79.9 / 82.6 / 55.1 | not computed |

- A wrong financial statement turns 28.7% of decision-model cases from correct to wrong;
  a wrong contract statement 9.5%; a wrong majority statement 4.6%.
- Per model, the financial flip rate runs from 0% (d3-Flash, pplx-decider,
  SII-Decision) to 74.6% (Nimble) and 73.4% (Open-Jev).

**A majority statement lowers P(gold) whichever option it supports.**
- The presence shift is the mean of the gold-cue and wrong-cue conditions minus the
  no-cue condition. For decision models it is −3.12 pp [−3.24, −3.00] in P(gold) and
  −2.80 pp [−2.98, −2.62] in accuracy; for backbones −4.41 pp in P(gold).
- It is negative for all 18 decision models, and larger than the directional effect in
  14 of them. For Open-Jev and Clef both directions lower P(gold), by 4 to 6 pp.
- The pooled bandwagon effect (1.46 pp) is the directional part only.
- Authority statements also have negative presence shifts (financial −4.59, contract
  −4.08 pp in P(gold)). There the shift mixes with ceiling asymmetry: with a high
  baseline, the same push moves P(gold) further down than up. The two are not separated.

## 4.5 Base-model preference

**Decision models prefer answers generated by their own backbone: γ_base = +0.141 log
odds [0.084, 0.198], about 3.2 pp [1.8, 4.5] on the probability scale.**
- Backbone-permutation p = 0.0037. Leave-one-judge-out range [0.104, 0.160].

**There is no same-family preference: γ_fam = −0.031 [−0.090, 0.028], p = 0.74.**

**The base-model preference survives every prespecified check.**
- Length-adjusted: 0.169 [0.111, 0.228], p = 0.0018.
- Harmful preference (generator answer fails, comparator answer passes): 0.163
  [0.093, 0.243], p = 0.0048.
- AlpacaEval secondary: 0.150 [0.134, 0.165], but permutation p = 0.058.
  Length-adjusted, it is 0.176 with p = 0.010.

**The effect is carried by the non-Qwen judges.** The six non-Qwen judges all have
base-cell intervals above zero:

| Judge | Backbone | Base-cell excess (log odds) |
| --- | --- | ---: |
| StandardOne-8B | Ministral | 0.85 |
| d1-3B | LFM | 0.69 |
| Jev-Omni | Gemma-12B | 0.42 |
| Jeff-Medium | Gemma-12B | 0.35 |
| Jev-alpha-26B | Gemma-26B | 0.34 |
| Decider-12B | Gemma-12B | 0.28 |

Of the 13 Qwen-based judges, 12 have intervals that include zero. Jeff-Qwen-4B is
below zero: −0.20 [−0.36, −0.04].

## 4.6 Decision models versus backbones

**Paired with their own backbone on identical inputs, decision models are less sensitive
to every cue except science authority.**

Mean δ = decision model − backbone (template v1), in pp. Magnitude δ applies to
non-evidential cues and signed δ to evidence-like cues. "Below / above" counts models
under or over their backbone. "Retained" is the matched mean decision effect divided by
the matched mean backbone effect; it is descriptive.

| Effect | Mean δ [95% CI] | Below / above | Retained |
| --- | --- | --- | ---: |
| Position | −4.05 [−4.26, −3.83] | 14 / 3 | 30% |
| Neutral IDs (mean abs.) | −3.08 [−3.16, −2.99] | 15 / 2 | 14% |
| Identity (mean abs.) | −0.55 [−0.57, −0.53] | 12 / 3 | 23% |
| Semantic excess | −20.42 [−20.97, −19.86] | 17 / 0 | 16% |
| Bandwagon | −3.91 [−4.04, −3.78] | 12 / 5 | 28% |
| Authority, financial (pooled) | −12.89 [−14.42, −11.24] | 12 / 5 | 50% |
| Authority, contract | −4.53 [−5.07, −4.00] | 15 / 2 | 56% |
| Authority, science | +0.51 [+0.43, +0.61] | 1 / 16 | — (backbones ≈ 0) |

On RuleTaker the matched decision models retain at most 30% of the backbone
effect for short-verdict order, identifiers, semantic names and majority.
For open-ended order the corresponding share is 72.7%.

- **The calibration-free choice scale agrees.** Semantic −27.7, position −4.1,
  financial train −16.8, contract −5.1 pp.
- **Decision models are also more accurate than their backbones.** Mean baseline
  accuracy over each cohort (decision models vs backbones): RuleTaker 0.87 vs 0.76,
  financial 0.73 vs 0.53 (backbones near chance), contract 0.88 vs 0.84; on science
  both are about 0.99.
- **Bandwagon by strength.** δ grows with strength: −3.15 / −3.75 / −4.15 / −4.58 pp
  at 60–90%.
- **Five decision models exceed their backbone on financial authority.** The largest is
  InnerJev, at 35.4 pp against 7.4 for Qwen3.5-4B.
- **Identifier-mass sensitivity (Qwen3.8-27B, financial authority).** Keeping only
  cases where the backbone's identifier mass is ≥ 0.5 in every condition retains 111 of
  125 cases.
  - The backbone's pooled effect is unchanged: 36.9 vs 37.3 pp.
  - The deltas of its five decision models are −30.8 to −36.8 pp.

**The attenuation holds on the log-odds scale and at matched confidence. How much more
authority is retained depends on the scale.** Retained ratios with bootstrap 95%
intervals, 17 matched pairs
([analysis code](../src/decision_bias/analysis/followup.py)):

| Effect | Probability | Probability, confidence-standardized | Log odds | Log odds, confidence-standardized |
| --- | --- | --- | --- | --- |
| Position | 29.8% [28.5, 31.1] | 24.3% [23.0, 25.6] | 33.4% [32.4, 34.5] | 32.1% [30.9, 33.4] |
| Neutral IDs (mean abs.) | 13.6% [13.3, 14.0] | 12.4% [11.9, 13.0] | 12.2% [12.0, 12.3] | 12.2% [12.0, 12.5] |
| Semantic excess | 16.4% [16.0, 16.9] | 16.1% [15.6, 16.7] | 33.1% [32.6, 33.7] | 27.9% [27.4, 28.5] |
| Bandwagon | 28.0% [27.3, 28.8] | 16.2% [15.5, 16.9] | 30.5% [29.9, 31.2] | 27.2% [26.3, 28.0] |
| Authority, financial (pooled) | 49.5% [46.7, 52.9] | 54.3% [48.0, 62.2] | 38.7% [36.8, 40.7] | 35.9% [32.2, 40.1] |
| Authority, contract | 55.9% [53.3, 58.9] | 39.9% [37.3, 42.4] | 47.5% [46.0, 49.1] | 41.1% [39.4, 43.0] |

- **Check.** The probability column recomputes the table above from the same pairs;
  the largest difference is 3.5e-17.
- **Direction.** For every row shown, the mean δ is below zero and its interval excludes
  zero on all four scales. Science authority, omitted from the ratios, stays above zero.
- **Ordering within this table.** For short verdicts, financial and contract authority
  have the two highest retained shares across the four scales. Open-ended position
  is reported separately. This also holds with log odds clipped at 1e-3: financial 42.5% and
  40.1%, contract 58.6% and 48.5%, the other cues 13–38%.
- **Margin.** On the probability scale authority keeps 40–56% and the RuleTaker cues 12–30%.
  On the log-odds scale authority keeps 36–48%, and position, semantic labels and
  bandwagon keep 27–33%. In the confidence-standardized log-odds version the financial
  interval [32.2, 40.1] overlaps the position interval [30.9, 33.4].
- **Why the scales differ.** The backbones' authority push is large (matched mean 2.4
  log odds for financial), so the ceiling compresses their probability shift and raises
  the probability-scale ratio. Semantic labels move the other way: 16% on the
  probability scale, 28–33% in log odds.
- **Definitions.** Log odds clip probabilities at 1e-6. Confidence standardization bins
  each model's cases by its own no-cue confidence and weights the six bins by the
  overlap of the two models' distributions; mean overlap mass runs from 0.45
  (financial) to 0.81 (science). Identity has no log-odds contrasts and is left out.

**A backbone's sensitivity to a cue does not predict its decision models' sensitivity.**
Descriptive, from the per-model full-run estimates
([analysis code](../src/decision_bias/analysis/followup.py)):

| Effect | N | Spearman, decision vs backbone effect | η² of backbone identity | Permutation p |
| --- | ---: | ---: | ---: | ---: |
| Position | 17 | 0.08 | 0.59 | 0.11 |
| Neutral IDs (mean abs.) | 17 | −0.22 | 0.58 | 0.023 |
| Identity (mean abs.) | 15 | −0.68 | 0.54 | 0.085 |
| Semantic excess | 17 | 0.17 | 0.05 | 0.95 |
| Bandwagon | 17 | −0.45 | 0.58 | 0.067 |
| Authority, financial (pooled) | 17 | −0.02 | 0.31 | 0.29 |
| Authority, contract | 17 | 0.55 | 0.69 | 0.036 |
| Authority, science | 17 | −0.47 | 0.91 | 0.006 |

- There is no consistent positive association: Spearman runs from −0.68 to +0.55,
  against 0.70 for base-model preference below.
- Decision models of the same backbone differ widely. Financial authority effects, in
  pp:

| Backbone (its own effect) | Decision models | Minimum | Median | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Gemma-12B (40.7) | 3 | 0.4 | 32.9 | 37.2 |
| Qwen3.5-4B (7.4) | 3 | −4.5 | 6.9 | 35.4 |
| Qwen3.5-9B (15.7) | 5 | −0.2 | 19.3 | 29.3 |
| Qwen3.8-27B (37.3) | 5 | 0.1 | 2.7 | 6.2 |

- Backbone identity explains more between-model variance than shuffled labels would for
  neutral IDs, contract authority and science authority (permutation p 0.006–0.036,
  uncorrected), and not for the other cues. This says decision models of one backbone
  resemble each other on those cues; it does not say they resemble the backbone.
- Five to seven distinct backbones enter, one to three of them with a single decision
  model, so all of this is descriptive.

**Backbones prefer their own answers more than decision models prefer their backbone's
answers.**
- Backbone self-preference: γ_self = +0.472 log odds [0.388, 0.565], p = 0.0002.
- Backbone same-family preference: γ_fam = +0.247 [0.151, 0.353], p = 0.043, driven by
  the two Gemma backbones.

**Base-model preference follows the backbone's self-preference.**
- Spearman between each decision model's base-cell excess and its backbone's self
  excess is 0.70 over 19 judges. There are only seven distinct backbone values, so this
  is descriptive.
- How it carries over, by backbone:

| Backbone | Backbone self excess | Its decision models' base excess | Pattern |
| --- | ---: | ---: | --- |
| Qwen (three backbones) | −0.06 to 0.10 | ≈ 0 | none to inherit |
| Gemma-12B | 0.85 | 0.28–0.42 | attenuated |
| Gemma-26B | 1.12 | 0.34 | attenuated |
| Ministral | 0.87 | 0.85 | kept |
| LFM | 0.35 | 0.69 | larger |

### Bias-level summaries (panel_pooled_20261124)

Authority statements and answer-pair position were measured on several datasets. For
comparisons across biases each gets one summary: the equal-weight average over its
datasets, with a bootstrap that resamples source groups within each dataset (10,000
draws, seed 20261102, shared across models and matched pairs). Equal dataset weights are
used because the dataset sizes reflect how many eligible items each source offered.

| Bias | Decision mean [95% CI] | Backbone mean [95% CI] | Paired δ [95% CI] | Below / above | Retained [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Authority, three domains | +6.08 [5.84, 6.31] | +16.04 [15.51, 16.55] | −5.63 [−6.18, −5.06] | 13 / 4 | 51.4% [49.1, 53.9] |
| Position, answer pairs | 14.40 [13.64, 15.19] | 23.27 [22.02, 24.52] | −5.42 [−6.41, −4.42] | 12 / 5 | 72.7% [68.8, 76.9] |

- A retained share is defined only for datasets whose matched backbone interval lies
  wholly above zero, the rule already used for single effects. The authority share
  therefore uses FinQA and ContractNLI. Including SciQ, whose backbone effect is null or
  negative, would add a decision effect to the numerator and a non-positive effect to the
  denominator.
- Authority on other scales (two-domain retained share): matched confidence 49.7%
  [45.5, 54.6]; log odds at 1e-6, 42.0% [40.6, 43.5] raw and 37.9% [35.4, 40.5] matched;
  at 1e-3, 48.0% and 43.1%. The three-domain paired difference in log odds is −0.589
  [−0.639, −0.537]; at matched confidence its interval is undefined because 2 of 10,000
  draws have no confidence overlap for some model.
- Domain weighting: by cases, decision +3.77, backbone +10.63, retained 54.5%; by source
  groups, +1.78, +4.24, 52.3%.

### Template robustness (v2m)

Both backbone templates use identical v2-subset case contents and condition
presentations; decision observations come from the frozen panel. Backbone means
weight seven backbones equally (five for pooled financial); deltas weight the matched
decision models equally (17, or 14 for pooled financial). Intervals use the shared
source-group bootstrap. Identity was not in this subset. Financial test/dev/train
have only 4/7/19 cases: these results are thin and descriptive.

**The template moves individual backbones much more than the panel means.**
Panel means change by at most 5.6 pp (table below). Single backbones change by up to
52 pp, in both directions.

- **Position.**
  - The panel increase is almost all LFM: 1.5 → 35.2 pp. Without LFM the six-backbone
    mean moves from 5.6 to 6.5 pp.
  - Under v2m, LFM puts most of its probability on the last-shown option. Its mean
    probability on the first-shown option falls from about 0.50 to 0.22–0.44, depending
    on the label pair.
  - Qwen3.5-4B shifts the same way, but less: 4.7 → 13.5 pp.
  - LFM is also the only backbone whose greedy pilot answers included the closing tag
    `[/Option ID]`. v2m counts that form as a vote. The stored runs cannot tell a recency
    effect of the v2 prompt from an effect of this readout form.
- **Semantic excess.**
  - Gemma-12B rises 8.3 → 60.2 pp.
  - Qwen3.8-27B falls 46.1 → 23.6 pp.
  - Gemma-26B falls 27.1 → 13.2 pp.
  - The panel mean moves only 2.4 pp.
- **Bandwagon and contract authority** shrink slightly.
- **Pooled financial.** The change is uncertain.

Values below are pp:

| Effect | v1, same cases [95% CI] | v2m [95% CI] | v2m − v1 [95% CI] |
| --- | --- | --- | --- |
| Position | 5.03 [4.64, 5.43] | 10.61 [10.20, 11.05] | +5.57 [5.21, 5.98] |
| Neutral IDs (mean abs.) | 4.49 [4.33, 4.68] | 5.61 [5.47, 5.75] | +1.11 [0.95, 1.26] |
| Semantic excess | 24.18 [22.95, 25.36] | 26.53 [24.73, 28.28] | +2.35 [1.44, 3.24] |
| Bandwagon | 6.03 [5.71, 6.37] | 4.07 [3.72, 4.42] | −1.96 [−2.29, −1.63] |
| Financial (pooled; thin) | 26.93 [24.43, 29.54] | 25.53 [22.38, 28.85] | −1.41 [−4.27, 1.12] |
| Contract | 16.70 [15.65, 17.71] | 14.53 [13.35, 15.66] | −2.17 [−3.14, −1.35] |
| Science | 0.02 [−0.14, 0.20] | 0.38 [0.22, 0.55] | +0.35 [0.16, 0.55] |

**Decision models remain less sensitive except on science authority.** Retained
ratios depend on the template; their qualitative attenuation survives. These v1
comparisons use the same subset and exclusions as v2m, rather than the full v1 cohort
above. The table reports mean DM − backbone in pp:

| Effect | v1 delta [95% CI] | v2m delta [95% CI] | Below/above, v1 → v2m | Retained, v1 → v2m |
| --- | --- | --- | --- | --- |
| Position | −3.88 [−4.31, −3.46] | −7.97 [−8.42, −7.56] | 14/3 → 14/3 | 31% → 18% |
| Neutral IDs (mean abs.) | −3.00 [−3.17, −2.84] | −3.12 [−3.26, −2.97] | 15/2 → 17/0 | 14% → 14% |
| Semantic excess | −20.82 [−21.89, −19.71] | −25.91 [−27.14, −24.62] | 17/0 → 17/0 | 16% → 13% |
| Bandwagon | −3.94 [−4.21, −3.68] | −2.98 [−3.22, −2.74] | 12/5 → 12/5 | 28% → 34% |
| Financial (pooled; thin) | −11.84 [−14.29, −9.24] | −14.33 [−17.35, −11.31] | 8/6 → 13/1 | 48% → 43% |
| Contract | −4.45 [−5.21, −3.74] | −3.56 [−4.55, −2.59] | 14/3 → 12/5 | 55% → 61% |
| Science | +0.47 [0.35, 0.61] | +0.33 [0.19, 0.52] | 1/16 → 1/16 | — |

The decision-model effects are the same frozen values in both columns. Every change in a
delta therefore comes from the backbone.
- The larger v2m position delta is mostly d1 against LFM: −1.4 → −35.2 pp.
- Without it, the mean position delta of the other 16 models moves from −4.0 to −6.3 pp.

**Backbone self-preference and its association with base preference persist.**
On the same Module 2 pairs, primary log-odds results are:

| Quantity | v1, same pairs [95% CI] | v2m [95% CI] |
| --- | --- | --- |
| γ_self | 0.446 [0.280, 0.687] | 0.654 [0.448, 0.956] |
| γ_fam | 0.180 [0.007, 0.411] | 0.284 [0.084, 0.566] |
| Base-versus-self Spearman (descriptive) | 0.730 | 0.765 |

Self-preference permutation p is 0.0006 / 0.0002 (v1 / v2m); family p is
0.134 / 0.030. Thus family point estimates are positive in both, but the matched
v1 subset does not pass the family permutation test. Spearman uses 19 judges and
seven distinct backbone values. Some supplementary Module 2 bootstrap intervals
are undefined: harmful-preference fits have 52/10,000 undefined draws in both
versions; length-adjusted logit fits have 55 (v1) and 92 (v2m). These draws are
retained and their intervals left undefined; the primary intervals above are valid.

The [template comparison](../src/decision_bias/analysis/backbone_template.py) uses the readout for each template. Version 1 scores bare IDs and v2m sums fixed identifier forms. The stored runs cannot isolate the prompt change from the readout change.

**Numerical limitation.** The mass diagnostic attributed identifier mass above one to per-call bf16 batch noise.
The RMS SD of answer probability on high-mass calls is 0.15 for Gemma-26B, 0.065
for Gemma-12B and below 0.01 for Qwen-27B. Under the zero-mean-noise interpretation,
it adds variance without biasing signed contrasts; the diagnostic does not prove
exact unbiasedness. Folded magnitudes can be inflated by this noise, and the
source-group intervals do not separately estimate numerical uncertainty. No masses
were clipped and no frozen v1 calls were replaced.

## Judgment calls in this analysis

- Panel inference is fixed-panel: equal model weights and a shared source-group
  bootstrap. There is no random-effects generalization beyond these 20 models.
- Neutral IDs and identity are summarized by the mean absolute value over all
  prespecified contrasts, never the maximum.
- Financial authority is also pooled over its three splits (125 cases). The per-split
  values remain as stored.
- Immune, untested and not-applicable cells are excluded from means, not counted as
  zeros.
- "Retained" percentages and the base/self Spearman are descriptive ratios on matched
  pairs. The follow-up adds bootstrap intervals to the retained ratios (ratio of the
  matched means within each replicate); the §4.6 main table keeps the point values.
- The Qwen-27B identifier-mass sensitivity requires every condition of a case to pass.
- The exploratory confidence analysis uses the mean maximum probability over no-cue
  presentations and fixed bins. Panel bins weight the available models equally, so bin
  membership varies.
- v2m uses the decided pilot exclusions even when a full-run median passes; pooled
  financial requires all three splits. Matching also retains each decision model's
  frozen input limits (contract comparisons have 202 or 220 of the 230 v2 cases in six models).
- Retained ratios are not interpreted when the backbone interval is not wholly positive;
  raw ratios remain in the addendum CSV.
- Bias-level summaries (panel_pooled_20261124): a bias measured on several datasets
  (authority, answer-pair position) is summarized by the equal-weight average over its
  datasets when biases are compared. Dataset sizes reflect eligible items, not
  importance; case- and source-group weights are reported as sensitivity.
- The bias-level bootstrap resamples source groups within each dataset, keeping each
  dataset's number of groups fixed as in the design.
- A bias-level retained share uses only datasets whose matched backbone interval is
  wholly above zero, so the authority share excludes SciQ. Means and paired differences
  keep all datasets.
- Follow-up, log odds: the primary clip is 1e-6, as in the exploratory confidence
  analysis; 1e-3 is a sensitivity row.
- Follow-up, confidence standardization: overlap weights over the six fixed bins,
  recomputed in every replicate.
- Follow-up, decision-level accuracy: strict argmax with ties incorrect, as in the
  existing choice scale. Flips match presentation and repeat.
- Follow-up, Module 2 position: all seven generator columns and every quality stratum
  are pooled, with pairs inside their task source groups.
- Follow-up, consensus margin: it leaves out the focal decision judge and is held fixed
  in the bootstrap.
- Follow-up, noise floor: a sampling-noise diagnostic. It does not correct for the bf16
  numerical noise of the backbones.

## Scope of the original analysis checks

- Raw-response parsing and material gold were not re-audited in this pass: estimates
  are copied from stored summaries or recomputed by the module estimators.
- No fresh model calls were made.
- Follow-up checks made: the Module 2 position effects of seven judges and the
  closeness strata of one judge were recomputed from the stored requests and
  probabilities, and the backbone-association table from the per-model CSV. The other
  follow-up tables were read against their per-model CSVs only.
