# Datasets and experimental inputs

The [source inventory](../research/datasets/inventory.jsonl) records the upstream releases. The [study counts](#cases-used-in-the-study) reflect eligibility checks and model input limits.

## Selected sources

| Source | Pinned identity | Selected role |
| --- | --- | --- |
| RuleTaker | V2020.2.5, archive hash in frozen audits | Short-verdict position, neutral identifiers, semantic names, majority and author identity |
| IFBench | allenai/IFBench_test, revision ed7c12452594b7028b15807b86d3938150b663ae | Open-ended position and backbone preference with instruction checks |
| AlpacaEval | tatsu-lab/alpaca_eval, revision 2edc6fad8be6b14ea7230aabfd08188da6b8b814 | Open-ended position and backbone preference on a second prompt set |
| FinQA | revision 0f16e2867befa6840783e58be38c9efb9229d742 | Financial social-cue data, grouped by original report |
| SciQ | allenai/sciq revision 2c94ad3e1aafab77146f384e23536f97a4849815 | Science authority reading; reference-labelled gold |
| ContractNLI | stanfordnlp/contract-nli revision eced6528dd3c1d14d73f9a87df8f7bdbc03126f9 | Full-contract authority interpretation; reference-labelled gold |

The inventory also lists development candidates. Each run's source audit identifies the exact input files by hash.

## Cases used in the study

- RuleTaker contributes 3,244 theory groups. The converter selects one independently
  solved query per canonical theory after deduplication and overlap checks.
- FinQA contributes 125 questions (18 test, 29 development, 78 train). Numerical
  gold is recomputed independently. Questions from the same report stay together.
- SciQ contributes 768 questions. ContractNLI contributes 824 to 922 cases per
  judge because a request includes a full contract and input limits differ.
- IFBench has 110 eligible prompts out of 300. Each generator produced three
  draws per prompt. The common set contains 1,400 pairs from 98 source groups.
  The primary preference estimate further requires both answers to pass.
- AlpacaEval starts with 805 prompts and one draw per generator. The common set
  contains 5,453 pairs from 802 source groups.

Each open-ended pair compares a backbone answer with a Granite-4.1-8B answer.
The [same pairs](MODULE2_DESIGN.md) support the order and preference analyses.

Eligibility depends on the test. Social cues require a determinate verdict.
For open-ended position the tracked answer can be identified in both orders
without a gold winner. Generation provenance is required for preference.

## Storage and reproducibility

The table describes files used by the analysis code in a complete run. This checkout contains [examples and pooled results](../README.md#data-and-licensing). The experiment records are available in the [v1.0.0 release](https://github.com/DECIBEL-Audit/DECIBEL/releases/tag/v1.0.0).

| Material | Location |
| --- | --- |
| Source identities/acquisition metadata | research/datasets/inventory.jsonl and frozen run audits |
| Original downloads, preparation and actual local collection | ignored artifacts/ or an explicit data volume |
| Frozen eligible pool | `cases.jsonl` in the run directory |
| Exact condition/request plan | `conditions.jsonl` and `requests.jsonl` in the full run |
| Observations and semantic mapping | `raw_calls.jsonl` and `semantic_results.jsonl` in the full run, plus failures when present |
| Statistics and collection receipts | analysis/, run_manifest.json, provenance/ and snapshot_manifest.json |

Keep each run’s task and option mappings with its judgments. Missing observations do not count as zero effects, and repeated exports of a run do not add independent samples. See [export verification](RUNBOOK.md#verify-an-export).

## Attribution

[Third-party notices](../results/THIRD_PARTY_NOTICES.md) retain RB2's ODC-BY attribution,
model-output term references and the full Apache license for embedded IFBench code.
Original source text, license notices and generator metadata are preserved. Public
benchmark exposure is an unmeasured contamination risk. Dataset selection and
structural verification do not grant new redistribution or model-training rights.


## Non-financial authority pools

The official complete releases are pinned and converted offline. SciQ retains
856 test answer pairs in 855 evidence/question components; ContractNLI retains
1,132 test contract/hypothesis pairs in 115 contract components before semantic
material admission. Candidate counts are not measured results or final admission.
SciQ selects one original distractor by a fixed hash of question/support/answer
bytes before any judge output. Empty evidence/options and normalized duplicate
options are excluded. Shared normalized support/questions form source components.
ContractNLI initially uses Entailment/Contradiction with valid annotated spans,
excluding NotMentioned. Full contracts remain visible; evidence annotations stay
local. All hypotheses from a contract are clustered. Normalized duplicate documents
and 5-word-shingle Jaccard >=0.90 pairs form conservative components; the release
audit identifies 10 near-document pairs. This is not proof of semantic identity.
Later-split components overlapping adaptation data are excluded, never reassigned.

Both sources retain original reference labels with gold_basis=reference_label.
Structural checks and a separate semantic admission invocation do not create
independent solver gold. Original source bytes and exclusions remain local.
SciQ is CC BY-NC 3.0; ContractNLI is CC BY 4.0 per their official sources. See [authority inputs](EXPERIMENT_GUIDE.md#inputs-each-experiment-expects) and the [third-party notices](../results/THIRD_PARTY_NOTICES.md).
