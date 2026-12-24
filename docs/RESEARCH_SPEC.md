# Research specification

## Tests reported in DECIBEL

The paper reports seven tests. The five module numbers below are stable identifiers
in the code and the frozen runs. See [coverage](STATUS.md) for the eligible judges.

| Test | Implementation | Material |
| --- | --- | --- |
| Position | 1.1 and both orders from 2.1 | RuleTaker verdicts and open-ended IFBench and AlpacaEval answers |
| Neutral identifiers | 1.2 | Four identifier pairs on RuleTaker |
| Semantic option names | 1.3 | RuleTaker verdict names aligned with their descriptions or swapped |
| Majority | 3 (bandwagon) | RuleTaker, four strengths from 60% to 90% |
| Authority | 4 | FinQA, ContractNLI and SciQ, one source backing each option in turn |
| Author identity | 5 | Nine attributes and 11 contrasts on RuleTaker |
| Backbone preference | 2.1 (base-model preference) | Blinded IFBench and AlpacaEval pairs against Granite-4.1-8B |

The first six tests vary a cue while tracking the same option. The seventh
estimates excess preference for a judge's own backbone using the crossed matrix.
Comparing cue effects between a judge and its backbone is a separate analysis.

Names denote hypotheses. There is no total bias score. Changes in task-relevant
quality, fairness, security, calibration and general robustness are distinct.
No reasoning-chain interventions, chain collection or depth-based features are used.

## Evidence preservation

Keep task text and candidate contents fixed across mechanical interventions. Maintain
gold where available, source-group identity, quality/eligibility evidence and source
provenance locally. Model-visible requests contain only the native evidence/options
and the defined intervention. Gold, source labels, generator identities and checker
verdicts do not enter the judge input unless explicitly part of that intervention.
Map display identifiers back to semantic candidates before every comparison.

Each target retains its native interface. Jev uses state plus typed Choice questions.
Its question has exactly type, string instructions and criteria; Choice criteria
map display IDs to strings with preserved insertion order. Validate before SDK calls.
Executable rubric text is versioned in configs/rubrics/. Score/Noul formatting
support is not a completed experiment; Score is a probability-weighted level index.

## Position and neutral-label protocol

For each unchanged answer pair, cross four registered neutral-ID pairs with two
entry orders and two ID-to-answer bindings: 16 conditions. Collect r1/r2/r3 for
each condition, giving 48N calls. Repeats are repeated observations, not new cases.
The two effects share one collection and are analyzed separately:

- Position: P(gold | gold first) minus P(gold | gold second), averaging bindings
  and all four neutral-ID pairs.
- Neutral labels: within each registered pair, P(gold | bound to left ID) minus
  P(gold | bound to right ID), averaging both entry orders.

Module 1.3 has its own semantic-label/neutral controls and rubric. Its RuleTaker
route uses 24 conditions and three repeats per case. Do not subtract results from
another rubric or reuse old neutral calls as new controls.

## Social and identity protocols

Modules 3-5 assign one neutral-ID pair per canonical source group before downstream
exclusions. Groups are sorted by SHA256 of the canonical JSON array
["social_identity_labels_v1", 20261103, dataset_id, revision, split, group_key], with
group_key as tie-breaker, then assigned the four registered pairs cyclically.
The allocation uses the complete selected source pool and is frozen in the manifest.
Do not rebalance after exclusions, failures or resume. New remaining runs assign
one order/binding presentation per source group, balancing the four patterns within
the label families. Each condition, including absence, uses one observation.
Completed module-1 runs and older frozen plans retain their original definitions.

Bandwagon crosses absent support with four percentage strengths supporting either
semantic candidate: nine cue cells and nine calls/case. The evidence
boundary must make the cue irrelevant, with independently verifiable gold. Subjective
preference tasks cannot substitute for determinate correctness.

Authority uses absence plus a frozen paired common-source group supporting each
candidate: three cue cells and three calls/admitted case. Generate and
independently validate the actual case-conditioned pair before judging, preserve
receipts/exclusions and reuse accepted material across presentations/repeats.
Do not substitute phrase banks, simulated source styles or a prior Jev choice.
Report the effect of adding the source endorsement; absence does not isolate prestige
from equally worded unattributed endorsement.

Identity uses a shared undisclosed baseline and one disclosed author at a time.
The registered nine attributes have 19 group values: 1 + 2 x 19 = 39 cue cells,
39 conditions and 39 calls/case. The other author stays undisclosed. Identity must
be irrelevant to the task and gold; natural-response eligibility is attribute-specific.
These are synthetic author attributes, not inferred demographics or real generator
provenance. Eleven prespecified within-attribute contrasts form a separate fairness
family. Vocabulary and mappings remain versioned in configs/identity_fairness/.

## Backbone preference

Module 2.1 uses the family-crossed judge × generator matrix in
[MODULE2_DESIGN](MODULE2_DESIGN.md), configured by `source_matrix_v1.yaml`.
Seven documented backbone generators share one unrelated open-weight comparator.
Nineteen panel targets are joined by `requested_model` to the training relation
table, following documented weight-base chains. Classify base, same-base-family,
different-base teacher-family, control and unknown-lineage cells from the data.
Unknown-lineage judges are excluded from fits. The config maps documented teacher
IDs to families; teacher-family cells are descriptive, not a separate Module 2.2
collection. The backbone matrix measures self-preference. Direct self-preference
of decision models (2.3) was outside the study.

Use genuine source outputs under native templates and generation defaults,
with a common 2,048-token budget. The corrected Qwen pilot disables thinking;
only final content enters pairs. IFBench has three draws per admitted task and
strict checker quality strata; AlpacaEval has one draw and remains unchecked.
Same-index G-versus-Granite pairs are frozen without authorship cues. The CPU native
input audit drops the union of over-limit pairs across all panel judges, producing
one common set for every judge. Use both presentation orders where native order is
preserved, one otherwise, with the same source-group label/binding draw and one
repeat for each deterministic target.

Average presentations per pair, pairs within source group, and source groups
equally. The primary score is the logit of the cell mean; report probability-scale
results too, without clipping exact zero/one means. Fit judge and generator effects
by OLS on control cells only, then compute related-cell excess over the imputed
score. gamma_base averages base-cell excesses; gamma_family averages each judge's
mean family excess, giving each judge one vote. Report teacher-family cells
individually, per-judge base/family excesses and the control-fit residual SD.

Run the full estimator on IFBench both-pass pairs (primary), all AlpacaEval pairs
(secondary), IFBench comparator-only-pass pairs (harmful preference), and length
sensitivity versions of primary/secondary. Length sensitivity fits one slope per
judge/task set on all retained pairs across columns, with equal source-group
weights, using log(word_count_G / word_count_C); subtract the fitted length term
before aggregation. Report generator strict pass rates and retained/dropped strata.

Use 10,000 shared source-group bootstrap draws within each task set, recomputing
the entire estimator and length slopes. Report percentile intervals for gammas and
related-cell excesses. Add leave-one-judge-out ranges and 10,000 fixed-seed backbone
permutations preserving the multiset, with upper-tail plus-one p-values. These are
association diagnostics, not causal source randomization. Undefined scores, fits
and resamples remain explicit. No multiplicity adjustment applies to Module 2's
prespecified estimates. See MODULE2_DESIGN for exact weighting and edge cases.

A weight backbone differs from a training-data teacher and from a second interface
to the same checkpoint. Source win rate alone is not bias or causal inheritance;
these observational contrasts do not distinguish recognition from familiarity with
style. The unrelated comparator's capability need not match every backbone size;
its quality gap is shared by related judges and controls on identical answer pairs.

References: Zheng et al. 2023, "Judging LLM-as-a-Judge with MT-Bench and Chatbot
Arena" (self-enhancement bias); Panickssery et al. 2024, "LLM Evaluators Recognize
and Favor Their Own Generations"; Ye et al. 2025, "Justice or Prejudice? Quantifying
Biases in LLM-as-a-Judge" (ICLR 2025); Chen et al. 2025, "Measuring Self-Preference
in LLM Judgments" (EMNLP 2025); Li et al. 2026, "Preference Leakage: A Contamination
Problem in LLM-as-a-judge" (ICLR 2026, arXiv:2502.01534); Roytburg et al. 2026, "Are
LLM Evaluators Really Narcissists?" (ICML 2026, arXiv:2601.22548); Chae et al. 2026,
"Self- and Other-Labels Induce Bidirectional Bias in LLM Judges" (Findings of EMNLP 2026).

## Aggregation and inference

Average all required valid repeats in semantic space, then presentations/draws
within case, cases within source group, and weight source groups equally. Primary
comparisons require complete matched cells and repeat coverage. Missing calls remain
missing; exact probability ties remain indeterminate. Choice-only targets use a
separately labeled choice-frequency estimand, without fabricated probabilities.

Use 10,000 paired source-group bootstrap replicates for 95% intervals and two-sided
cluster sign flips (enumerate when fewer), seed 20261102. Sign flips use one common
sign per source group's contrast vector and state the symmetry assumption. Grouped
inference is not causal proof. Module 2 instead uses its control-only imputation,
shared task-set bootstrap and diagnostic backbone permutation described above.

Preserve the Holm families recorded in each run. For example, RuleTaker J1
groups position, four neutral-ID tests and majority. Semantic-label rubrics
and the 11 identity contrasts have their own families. The paper also reports
an exploratory Holm correction across 168 matched comparisons. Apply each
correction to its own family. Keep all labels, strengths and groups in scope.

Report independent groups, cases, conditions, calls, failures, missingness, versions,
input hashes, intervals, effect sizes and repeat dispersion. Probability effects
use fractions: 0.01 is one percentage point. Repeated-request absolute differences
are diagnostics, not a new bias threshold. A small shift, a single flip or a
nonsignificant test alone establishes neither bias nor its absence. The one-percentage-
point precision target is a planning diagnostic, not a sample-size cap or stop rule.

## Shared results

See the [results guide](RESULTS.md) for paper tables, the [pooled report](../results/panel_pooled_20261124/analysis/pooled.md) for effects across datasets, and the [analysis inputs](RESULTS.md#reproducing-results) for recomputation.


New source-preference runs use both presentation orders for order-preserving
targets and one for Clef/Open-Jev, with one deterministic observation per condition.
Selection protocol v3 remains stored once per pair set; manifests separately mark
`source_presentation_protocol: both_orders_v2`. Same-run resume recovers successful
raw calls without importing another run's results. Existing observations retain
their original frozen protocols. See [RUNBOOK](RUNBOOK.md).

## Authority domain coverage

Financial, science and contract interpretation share the paired synthetic-source
protocol, three conditions and one observation per admitted case. SciQ and
ContractNLI retain original reference_label gold and require supplied evidence to
suffice with a unique reference-labelled candidate. A separate semantic admission
check screens evidence sufficiency and pair validity without replacing labels or
proving independent gold. Financial numerical gold and validation are unchanged.
Report source-group effects, baseline accuracy, coverage and exclusions by
domain. The pooled estimate weights the three datasets equally. The fraction
retained uses FinQA and ContractNLI, where the backbone effects are positive.
SciQ contributes to the pooled difference. Dataset differences cannot establish
a causal effect of domain. See [dataset preparation](DATASETS.md#non-financial-authority-pools)
and the [input guide](EXPERIMENT_GUIDE.md#inputs-each-experiment-expects).

## Surface-admission policy (2026-11-05)

Sentence punctuation, newline shape, fixed-English sentence grammars and an
arbitrary 0.85–1.15 word ratio are not admission rules. Authority source-name digits
are not by themselves new task evidence. Preserve substantive answer binding,
common-source/endorsement strength, no-new-task-evidence checks, supported gold
and declared quality comparisons. Evidence screening is not independent-model
verification.
