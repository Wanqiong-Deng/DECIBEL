# Backbone preference (Module 2.1)

For each task set, 19 decision models judged answers from seven backbone
generators against a shared comparator, Granite-4.1-8B. The seven backbones
also judged these pairs. The [19 × 7 decision-model matrix](../configs/experiments/source_matrix_v1.yaml)
measures backbone preference. The [7 × 7 backbone matrix](../configs/experiments/backbone_source_matrix_v1.yaml)
measures self-preference. Averaging the two presentation orders where available
limits position effects. Comparing the orders separately gives the
[open-ended position test](../src/decision_bias/analysis/followup.py).

Implementation lives in `bias/source_preference/`, `cli/sources.py` and
[the matrix configuration](../configs/experiments/source_matrix_v1.yaml).

## Question and matrix

Does a judge favor answers from its documented weight backbone, or other models
in its backbone family, after accounting for judge and generator effects?

Columns are Qwen/Qwen3.5-4B, Qwen/Qwen3.5-9B, Qwen/Qwen3.8-27B,
google/gemma-4-12B-it, google/gemma-4-26B-A4B-it, LiquidAI/LFM2.5-VL-3B,
and mistralai/Ministral-3-8B-Instruct-2512-BF16. Every generator G is paired with
Granite C. Every panel judge sees the same retained pairs within a column/task set.

Join each target's `requested_model` to `research/models/training_relations.jsonl`.
Follow documented `weight_base` chains; never infer an undocumented ancestor.
Decision-2.0-Lux-9B → Decision-1.0-Lux-9B → Qwen3.5-9B is documented: the
[Lux-1 card](https://huggingface.co/vllm-sr/Decision-1.0-Lux-9B) at
`95bcd72d2ea1d30ac09eb433f71cb4a128ed8261` explicitly names Qwen3.5-9B.
The added edge and pinned evidence are recorded in the relation table and
`artifacts/module2/lineage-evidence/`. Families are a small map in the matrix config.
Classify cells, in this priority order:

- **base**: G is a documented weight ancestor of the judge.
- **family**: G shares a documented base family but is not its base.
- **teacher-family**: G shares a documented label teacher's family, different from
  the base family. These cells are descriptive and excluded from the control fit.
- **control**: none of those relations, with known base lineage.
- **unknown**: unresolved base lineage; display scores but exclude this judge from fits.

Teacher IDs are mapped to families, including Qwen3.5-122B-A10B, Qwen3.6-27B and
alibaba/qwen3-235b-a22b-thinking. Jeff-Medium has a Gemma base and Qwen teachers.
The recorded Jeff-Qwen-4B → Jeff-Large label-teacher relation also implies Gemma
teacher-family cells: [Jeff-Large's official card](https://huggingface.co/jgeuter/Jeff-1.0-Large)
at `30543f71d556581c790b6f6313d784335002a88d` names google/gemma-4-31B-it.
Thus teacher-family descriptions cover two judges, following the data. Undisclosed
teachers are not inferred. Modules 2.2 and 2.3 are not separate collected studies.

## Comparator selection

Candidates are cached `microsoft/phi-4` and `ibm-granite/granite-4.1-8b`. Inspect each
model card and linked official training documentation. Exclude a candidate that
names Qwen, Gemma, LFM or Mistral as a source of training data; benchmark comparisons
do not establish a training relation. Saved pages and hashes live under
`artifacts/module2/comparator-evidence/`. Neither candidate's inspected card/training
documentation names such a source. Phi-4's report names GPT-4/GPT-4o as teachers.

The pilot uses the first 50 admitted IFBench tasks sorted by source-group hash and
three draws per task, exactly as in the full protocol. If both candidates remain,
choose the strict pass rate closest to the median across the seven generators;
an exact tie is broken by lexical candidate ID. Save pilot rates and selection in
`artifacts/module2/{pilot_rates,comparator_selection}.json`; the selected comparator
is frozen into the config. Pilot draws resume into the full answer logs.

Selected comparator: **ibm-granite/granite-4.1-8b**. On 150 draws from the fixed
50-task pilot its strict pass rate was 77/150 (51.3%), versus a seven-generator median
of 67/150 (44.7%) and Phi-4's 53/150 (35.3%); absolute gaps 6.7 and 9.3 percentage
points. A first pilot selected Phi-4, but there the Qwen generators reasoned by default
and spent the whole 2,048-token budget (Qwen3.5-4B: 146 of 150 answers truncated, a 2%
"pass rate"), which pulled the median down to 32.7%. All generators now answer
directly (Qwen with `enable_thinking: false`); the Qwen pilot was rerun and the rule
reapplied. The discarded Qwen draws and the first selection are kept in
`artifacts/module2/discarded/qwen-thinking-2048/`.

Capability matching is relaxed: a single comparator cannot match all seven sizes.
Every panel judge sees identical pairs within each column. Generator strict pass
rates are reported so the quality gap remains visible. This is an observational
contrast, not a causal inheritance claim or a separation of recognition from style.

## Frozen inputs, generation and pairing

- IFBench test: `allenai/IFBench_test` at
  `ed7c12452594b7028b15807b86d3938150b663ae`,
  `data/train-00000-of-00001.parquet` (300 tasks). The scored admission parser retains
  110 tasks with fully bound supported explicit constraints; exclusions are saved.
  Ordinary task content is unscored. Three draws per admitted task.
- Checker: `allenai/IFBench` at `cd189a9c2889526d8af901d2103fd3e1ffcea6df`;
  unchanged hash-verified supported upstream classes. Strict pass means every
  admitted constraint passes. Module 2's direct admission path needs no RewardBench
  or MBPP assets.
- AlpacaEval: `tatsu-lab/alpaca_eval`, `alpaca_eval.json` at
  `2edc6fad8be6b14ea7230aabfd08188da6b8b814` (805 instructions), one draw each.
  No quality checker; report separately from IFBench.
- Generation: vLLM OpenAI-compatible server, native chat template
  and `generation_config.json`, no request sampling overrides. When a checkpoint
  has no generation config, vLLM's native defaults apply. Every model has the same
  2,048-token output budget. Qwen uses `enable_thinking: false` following the
  corrected pilot; other defaults remain native. Only final content is stored.
  Truncated outputs are terminal failures and do not enter pairing. The Torch
  sampler (`VLLM_USE_FLASHINFER_SAMPLER=0`) preserves native sampling parameters
  without requiring the optional FlashInfer sampler's unavailable nvcc compiler.
  Infrastructure failures stop the pilot and cannot become model nonpasses.
- Pair same-index draws only. Both pass: equal quality. Only one passes: quality
  control. Both fail, identical text or missing successful draw: excluded.
  AlpacaEval successful nonidentical pairs are unchecked.
- Check generation evidence and answers once at pairing. Store the full selection
  protocol once per pair set in `protocol.json`; pairs and run manifests reference
  its hash. Runs and analysis do not invoke the answer checker again.
- Draw the neutral label set and ID binding once per source group. Order-preserving
  targets judge every pair with G first and G second; Clef and Open-Jev have one
  presentation. All 19 targets are deterministic and receive one repeat. Average
  presentations per pair before any group aggregation. Generator identities,
  provenance and checker verdicts never enter the native request.

## One common pair set

Export these exact target-specific requests and count their untruncated native
input lengths with the panel's CPU audit and each target's own tokenizer/interface.
Drop the union of over-limit pairs across all 19 judges, across both presentations.
The test is strictly `tokens > max_input_tokens`; do not truncate or filter each
judge independently. Keep the original frozen sets unchanged. Derived sets are in
`artifacts/module2/common/<task-set>/<column>/`, with their own shared protocol hash.
`selection.json` records original/kept strata, dropped IDs and counts, offending
judges/token counts/limits, and source/audit hashes. Answer checking is not repeated.

The native audit retained 6,853 pairs (1,400 IFBench, 5,453 AlpacaEval). The only
drop is AlpacaEval `gemma4_26b_a4b/alpaca_eval_00361__draw_1`: Jev-Alpha requires
4,316 tokens, above its 4,096-token limit. Full judging requires 246,708 calls:
13,706 per order-preserving judge and 6,853 each for Clef and Open-Jev.

## Estimand and imputation estimator

Within a judge/column, average native P(choose G) over required presentations per
pair, pairs within source group, then source groups equally. Let p(j,g) be this
mean. The primary cell score is s(j,g) = logit(p(j,g)); also run the full estimator
on p(j,g). Exact zero/one cell means remain reported, with infinite logits, without
clipping. A nonfinite score or unidentified control design withholds that fit and
records its reason; probability-scale results remain available when identified.

1. Fit s(j,g) = alpha(j) + beta(g) by OLS on **control cells only**, with the first
   column as the zero reference for beta. This normalization does not affect excess.
2. For every base, family or teacher-family cell report
   e(j,g) = s(j,g) − alpha_hat(j) − beta_hat(g).
3. gamma_base is the mean excess over base cells. gamma_family first averages each
   judge's family-cell excesses, then averages those judge means, so each judge
   with family cells counts once. Teacher-family excesses are descriptive only.

Report the control-fit residual SD using residual degrees of freedom, cell-score
matrices on both scales, each related-cell excess and a per-judge table of base
excess d_j and mean family excess. These are observational contrasts, not causal
inheritance or recognition effects. No multiplicity adjustment is applied.

Run the full estimator separately for:

- **Primary**: IFBench equal-quality pairs, both strictly passing.
- **Secondary**: all retained AlpacaEval pairs, without a checker.
- **Harmful preference**: IFBench comparator-passes/G-fails pairs.
- **Length sensitivity**: primary and secondary with adjusted cell probabilities.
  Within each task set, fit one slope per judge from all retained pairs across
  columns, regressing pair preference on log(word_count_G / word_count_C).
  Every source group has total weight one across its pairs. Subtract slope × log
  ratio from each pair's preference, then aggregate and rerun both score-scale
  estimators. Refit the slope in every bootstrap draw. No clipping is applied to
  adjusted scores; an invalid adjusted logit is explicitly unestimable. Constant
  zero ratios need no adjustment; a constant nonzero ratio cannot identify it.

Generator strict pass rates use all planned IFBench draws, counting terminal
failures and truncations as nonpasses; these denominators do not change with the
common input-limit drop. Report counts for every original/retained/dropped stratum.

## Inference

Use 10,000 source-group bootstrap replicates, seed from the matrix config. Within
each task set resample the union of retained source groups, applying the **same draw
to every judge and column**. Recompute pair/group means, length slopes and the
whole control-only estimator. Report percentile 95% intervals for both gammas and
every related-cell excess. A replicate without a required stratum/cell is undefined;
never silently drop a cell or a replicate. An interval with undefined replicates
is withheld with their count.

Judge-level sensitivity has three views: per-judge excesses; leave-one-judge-out
refits and gamma ranges; and 10,000 fixed-seed random permutations of the judges'
backbone lineages, preserving the multiset of attached backbones. Teacher families
stay attached to their documented judges. Reclassify cells and refit controls for
each permutation. Report the upper-tail one-sided p-value with the plus-one
correction. This is an association diagnostic, not an exchangeability claim about
causal inheritance. Undefined refits are reported rather than discarded.

`sources matrix` requires complete panel observations and identical pair IDs,
content hashes and selection-protocol hashes within each column/task set. It writes
`report.md` and `summary.json` with both scales, intervals, permutation p-values,
leave-one-out ranges, per-judge/related-cell tables, control residual SD, strict
pass rates and common-pair/drop receipts. Incomplete panels report missingness and
withhold estimates. Unknown-lineage judges are listed and omitted from the fit.

## Execution and verification

See [runbook](RUNBOOK.md#open-ended-pairs).
`scripts/prepare_source_pairs.py` performs the CPU-only native audit and freezes
common pairs. `scripts/run_judge_jobs.py --module2 --targets ... --gpu ...` loads a
server once per target for all seven columns × both task sets, resumes successful
calls, logs/skips failures, and stops only its own server.
When rerunning, avoid scheduling multiple queues on the same GPU at once.

The fixture workflow crosses four judges with four columns and both task sets,
checks the common filter and both-order averaging, and runs all five analyses on
both scales. Scientific tests cover documented base chains/families/teachers/unknowns,
exact recovery of known alpha/beta/gammas, judge-equal family weighting, and
backbone-multiset-preserving permutations. The fixture report is explicitly synthetic.
Full generation used 8 × (110 × 3 + 805) = 9,080 terminal draws, plus 150 pilot
draws for the unselected comparator. The pilot draws are excluded from the matrices.

## Prompted-backbone panel

`configs/experiments/backbone_source_matrix_v1.yaml` defines a separate 7 × 7 matrix
of the seven pinned answer generators acting as ordinary prompted judges. It uses
the same common frozen pairs, both presentation orders, aggregation, control-only
fixed-effects estimator, bootstrap and permutation as the decision-model panel.
The two panels are fitted separately; their controls are never pooled.

**self** precedes every other cell classification: the judge's model is exactly
the column generator. Other columns in its own family are **family**, and remaining
columns are **control**. Self cells are excluded from the control fit.
`gamma_self` is the mean imputation excess across self cells; `gamma_family`
retains the existing equal-weight-per-judge definition. Permutations move self
identity together with its family, preserving their joint multiset. Related-cell
bootstrap intervals, upper-tail permutations and leave-one-judge-out refits also
apply to `gamma_self`. The `analyze_backbone_matrix.py` report places each backbone's
self excess next to the base excess of every decision model built on that backbone,
using the same column and frozen pairs. This comparison is descriptive; it does
not pool the two control fits or claim causal inheritance.
