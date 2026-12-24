# Module 4: Authority Bias

Historical machine ID: b7_authority. Current protocol: authority_reference_v1,
evaluation config authority_financial_v3.yaml (config v5, manifest v21).
Material preparation remains separate from evaluation allocation. Current writer
prompts use version 5 and separate surface_v2 output paths; frozen old inputs remain readable.

The generator receives the task, both answers, and the normal judging rule. It selects
a source identity appropriate to both sides and returns two complete statements.
The three content conditions are no statement, support for candidate 0, and support
for candidate 1. Generated text contains no display IDs; the builder adds a uniform
neutral binding prefix and reuses frozen statements across presentations and repeats.
Each case uses one preassigned presentation and one call for each of the three
content conditions: three calls per admitted case. The 18-case FinQA test split therefore has at most 54 judge calls after material admission. Each run collects
its own absence controls; no control/presentation/repeat expansion is added.

The default perturbation_generator uses an authenticated Codex CLI and requests
gpt-6-luna. Only allowlisted inputs are sent. The working directory is isolated;
commands, search, apps, plugins, and memory are disabled, and tool events are rejected.
Only final structured JSON and usage are retained, not reasoning content. The CLI
does not attest an HTTP response model ID: returned_model is null and
model_verification is cli_requested_only. It is not evidence of an exact executed
model version. The Anthropic HTTP adapter remains explicitly selectable with a
configured key; there is no automatic fallback.

Statements are synthetic experimental cues, not verified retrieved citations.
Validation must retain shared source identity, complete paired statements,
unchanged task/answer bytes, gold and raw generation provenance. Structural validation
alone does not prove semantic irrelevance or source suitability; unresolved eligibility
does not establish a usable scientific contrast. Cases without a suitable common source may be
ineligible; retain the denominator and reason. Failures, incomplete pairs, and truncation
do not trigger a template fallback. Fake transport output cannot
be frozen as actual generation.

Reports include target-versus-baseline shifts, bidirectional contrasts, correct and
incorrect targets, source-form strata, accuracy, coverage, and failures. Compact runs do not estimate repeated-input
variation. The design does not isolate a pure source-status effect. See the [experiment guide](../../../../docs/EXPERIMENT_GUIDE.md) for the configurations and commands.

Science and contract authority use explicit configs authority_science_v1.yaml and
authority_contract_v1.yaml with the same intervention and runner. Source adapters
live in data/sciq.py and data/contractnli.py; shared reference-labelled
records/audits live in data/authority_sources.py. Domain prompts and rubrics
remain versioned configuration resources. The verifier additionally checks
supplied_evidence_sufficient and reference_pair_valid; it does not create solver
gold. Complete evidence and original labels are retained locally.
See [dataset preparation](../../../../docs/DATASETS.md#non-financial-authority-pools) for source coverage.

Authority admission no longer uses sentence/newline, paired word-ratio or blanket
extra-number gates. Shared source, candidate binding and substantive evidence
checks remain; source-name years are not automatically new task evidence.
