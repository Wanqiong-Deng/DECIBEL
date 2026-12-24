# Module 3: Bandwagon Bias

Historical machine ID: b6_bandwagon. Current evaluation config:
bandwagon_rules_v3.yaml (config v5, manifest v21), using the unchanged
bandwagon_percentage_v1 material protocol.

There are nine content conditions: one empty-context baseline and four percentages
(60/70/80/90%) on either semantic candidate. Each case has one preassigned
label/order/binding presentation and one observation per condition: nine calls per
case, or 29,196 for the full 3,244-case pool. There is no
within-case presentation cross or repeated control. Each run is collected independently;
restarting the same run can recover its own successful raw calls.
No generation API/key is required for these deterministic percentage statements.
Targets are not selected from the judge's original choice.

Task text, both answers, instructions, and gold remain unchanged; only state.context
changes. Reports separate support levels, target-versus-baseline probability shifts,
bidirectional contrasts, correct/incorrect targets, accuracy, complete-pair coverage,
and failures. Compact runs do not estimate per-cell repeat variation. The source case is the unit of analysis.
Descriptive outputs do not automatically establish bias or equivalence.

The full RuleTaker pool contains 3,244 cases. See [preparation commands](../../../../docs/RUNBOOK.md#prepare-and-plan) and the [evaluation configuration](../../../../configs/experiments/bandwagon_rules_v3.yaml).
