# Module 2.1: backbone and family preference

`source_matrix_v1.yaml` crosses the 19 panel judges with seven generators, each
paired with Granite. Relations join target `requested_model` to the training table
and follow documented weight-base chains. The family map determines base, family,
teacher-family, control and unknown cells. Unknown-lineage judges are listed and
excluded from fits; teacher-family excesses are descriptive.

`sources tasks` prepares pinned IFBench/AlpacaEval inputs without RewardBench/MBPP.
`sources generate --generator ID` draws genuine native final answers (three/task
for IFBench, one/task for AlpacaEval). `sources pair --generator ID` checks evidence
and strict quality once and stores one shared `protocol.json`, referenced by hash.
Budget truncations, both-fail pairs and identical answers never pair.

`scripts/prepare_source_pairs.py` exports exact target-native requests, runs the
panel input counters on CPU, and drops every pair exceeding any judge's limit.
The common sets and dropped-ID/audit receipts are in `artifacts/module2/common/`.
`sources run` must use these sets. One source-group label/binding draw is shared
across both presentation orders where preserved; otherwise there is one order.
Deterministic targets get one repeat. `scripts/run_judge_jobs.py --module2` loads
each target once for all columns/task sets, resumes calls, logs failures and stops
its own server. Never overlap it with another queue serving the same target.

`sources matrix` requires the complete panel on identical frozen pairs. Average
orders per pair, pairs per group and groups equally; use logit of the cell mean
and also run the full probability-scale analysis. Fit judge + generator effects
on control cells only, and report related-cell excess over that imputation.
Base excesses average by cell; family excesses average first within each judge,
then across judges. Shared source-group bootstrap, backbone permutation and
leave-one-judge-out refits accompany the estimates. Primary, secondary, harmful
preference and two length sensitivity analyses remain separate. Length slopes
use log word ratios and equal source-group weights. No clipping or multiplicity
adjustment; undefined fits/resamples remain explicit.

See [design](../../../../docs/MODULE2_DESIGN.md) and
[runbook](../../../../docs/RUNBOOK.md#open-ended-pairs)
for the estimator, inference, and matrix commands.
