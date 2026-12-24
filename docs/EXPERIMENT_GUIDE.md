# Experiment guide

Start with the [quickstart](quickstart.md) for installation and a two-request audit.
Use [models and interfaces](targets.md) to configure a judge. For existing results,
see [study coverage](STATUS.md) and [reported effects](RESULTS.md).

## 1. The experiments

| Paper test | Configuration | Implementation |
| --- | --- | --- |
| Position | [Short verdicts](../configs/experiments/position_and_labels_rules_v1.yaml) · [Open-ended pairs](../configs/experiments/source_matrix_v1.yaml) | [Order](../src/decision_bias/bias/position_labels/order.py) · [Paired-answer analysis](../src/decision_bias/analysis/followup.py) |
| Neutral identifiers | [Shared position and identifier design](../configs/experiments/position_and_labels_rules_v1.yaml) | [Identifier mapping](../src/decision_bias/bias/position_labels/identifier_mapping.py) |
| Semantic option names | [Aligned and swapped names](../configs/experiments/semantic_labels_rules_v1.yaml) | [Semantic names](../src/decision_bias/bias/position_labels/semantic_labels.py) |
| Author identity | [RuleTaker](../configs/experiments/identity_rules_en_us_v3.yaml) | [Identity](../src/decision_bias/bias/identity/) |
| Majority | [Four strengths](../configs/experiments/bandwagon_rules_v3.yaml) | [Bandwagon](../src/decision_bias/bias/bandwagon/) |
| Authority | [FinQA test](../configs/experiments/authority_financial_v3.yaml) · [dev](../configs/experiments/authority_financial_dev_v3.yaml) · [train](../configs/experiments/authority_financial_train_v3.yaml) · [ContractNLI](../configs/experiments/authority_contract_v1.yaml) · [SciQ](../configs/experiments/authority_science_v1.yaml) | [Authority](../src/decision_bias/bias/authority/) |
| Backbone preference | [Decision models](../configs/experiments/source_matrix_v1.yaml) · [Backbones](../configs/experiments/backbone_source_matrix_v1.yaml) | [Pairing and estimation](../src/decision_bias/bias/source_preference/) |

See the [test definitions](RESEARCH_SPEC.md), [command examples](RUNBOOK.md), and [analysis inputs](RESULTS.md#reproducing-results). Position and neutral identifiers share one short-verdict collection. Open-ended position and backbone preference share one set of answer pairs.

Every judge experiment follows the same four steps:

```text
cases (JSONL)  ->  conditions / manifest  ->  run (--dry-run or --live)  ->  analyze
```

- **Cases** contain two options. Short verdicts have a gold label. Open-ended
  pairs retain answer provenance and, for IFBench, instruction checks.
  Converters live in `src/decision_bias/data/`.
- **Conditions**: the manipulations of each case (order, labels, a bandwagon cue, an
  authority cue, an identity attribution). Built by the run command.
- **Run**: `--dry-run` writes the full request plan without calling a model; `--live`
  sends requests. Re-running the same command resumes the run.
- **Analyze**: `jev-bias analyze --run-dir RUN` writes `analysis/` (`report.md`,
  `summary.json`) offline.

All judges answer the same thing: a pairwise *Choice* between two candidates with
display IDs, returning a choice and a probability per candidate.

| Module | CLI entry | Hosted Jev 1.13 calls |
| --- | --- | ---: |
| 1.1/1.2 Position and neutral identifiers | `jev-bias run --experiment native_choice` | 155,712 |
| 1.3 Semantic names | Same command with the semantic config | 233,568 |
| 2.1 Backbone preference and open-ended position | `jev-bias sources` | Excluded (undisclosed backbone) |
| 3 Majority | `jev-bias run --experiment b6_bandwagon` | 29,196 |
| 4 Authority | `jev-bias run --experiment b7_authority` | FinQA 54 / 87 / 234 (test / dev / train), SciQ 2,304, ContractNLI 2,766 |
| 5 Author identity | `jev-bias identity run` | 126,516 |

Every run command takes `--target`. Display names come from
`src/decision_bias/core/module_labels.py`, experiment dispatch from
`src/decision_bias/design/registry.py`, CLI wiring from `src/decision_bias/cli/`.
The [backbone preference study](MODULE2_DESIGN.md) crosses 19 judges with
seven generators. The backbones judge the same pairs in a separate matrix.
For open-ended position, compare the two orders from the same runs for the
17 decision models that support both orders. This requires no extra calls.

**Interface limits.** d1 and Jev-alpha replace supplied identifiers. This prevents
the neutral and semantic labels reaching the model and blocks the majority,
authority and identity protocols. Open-Jev and Clef-Flash score options separately.
They contribute one order for preference and skip the identity protocol.
See [coverage](STATUS.md) for how these cases enter the totals.

### Inputs each experiment expects

The configs expect local files under `artifacts/`. These prepared inputs are
separate from the checkout. The table lists the corresponding preparation commands.

| Experiment | Case file (path set in config) | How it is produced |
| --- | --- | --- |
| Position / identifiers / semantic names | `artifacts/datasets/first_batch_20261102/ruletaker_v1/test/cases.jsonl` | `jev-bias cases audit-ruletaker-release --selected-protocol` |
| Author identity | `artifacts/materials/identity_rules_en_us_v1/test/cases.jsonl` | [Identity protocol](../src/decision_bias/bias/identity/) |
| Bandwagon | `.../ruletaker_v1/test/social_cases.jsonl` | same import, then `perturbations prepare` |
| Authority | `artifacts/materials/authority_*/test/preparation_surface_v2/accepted_cases.jsonl` | `cases import-{finqa,sciq,contractnli}`, then `perturbations prepare --live-generation` and `freeze` |
| Module 2 | per task set in the matrix config | `sources tasks --config ... --task-set ID --source FILE` |

## 2. Who plays which role

`jev-bias models` lists every
configured judge and generator with its model, interface, endpoint and whether its
key is set; the name in its second column is what `--target` or `--generator` takes.

| Role | Experiments | Set by | Notes |
| --- | --- | --- | --- |
| **Judge** (the model under test) | all | `--target <target_id>` on each run command | See 2.1. |
| **Prompted-backbone judges** | all (v2m excludes identity) | `--target backbone_<generator_id>`; `configs/backbone/prompt_v1.txt` / `prompt_v2.txt` | Seven pinned Module 2 generator models act as ordinary one-turn judges with thinking off. Same frozen cases, candidate texts, IDs and order; v1 scores the full identifier sequence and v2m accounts for markup. |
| **Perturbation generator** (writes the authority source statements) | 4 Authority only | `roles.perturbation_generator` in `configs/api.yaml` (the Codex login, `gpt-6-luna`) and `configs/generation/authority_*.yaml` | Do not regenerate for a new judge: the materials are generated, checked and frozen before collection so every judge sees identical statements. Bandwagon uses a fixed template; position, labels and identity use no generator. |
| **Answer generators** (Module 2: related model and comparator) | 2 only | `configs/generation/models/<model>.yaml`, named by `generators` in the matrix config; self/base/family/teacher-family/control cells are computed from lineage data | Seven backbone models and the selected open-weight comparator run through a local vLLM server. |

### 2.1 Judges

A judge is two YAML entries:

1. **Target** in `configs/targets/<file>.yaml`: `target_id`, provider,
   `requested_model`, `api_profile` and capabilities. Every YAML in that directory is
   discovered by its `target_id`.
2. **API profile** in `configs/api.yaml`: provider, endpoint and the name of the
   environment variable that holds the credential (never the value).

| Provider | Judges | Credential |
| --- | --- | --- |
| `typesafe` | `jev_1_13` (`jev-1.13.0`) | `TYPESAFE_API_KEY` |
| `openai_decisions` | `openai_luna` (`gpt-6-luna`) | `OPENAI_API_KEY` |
| `cloudflare_workers_ai` | `cloudflare_clef` | `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID` |
| `typed_decision_http` | the open-weight panel in `configs/targets/` | none (self-hosted) |

Position, semantic, bandwagon and authority build Jev-shaped requests. Jev and the
typed-decision models take them as they are; for Decisions and Clef,
`judges/registry.translated_factory` rebuilds each request in that service's native
format and returns its answer in Jev's shape, keeping the native request and response
in the raw call record. Identity and Module 2 build each target's native request
directly.

For a custom endpoint, follow the [HTTP judge example](targets.md#connect-your-own-http-judge).
A new provider protocol also requires a format adapter and a registered client.

### 2.2 Generators

| Purpose | Code | Config | Backends |
| --- | --- | --- | --- |
| Authority materials (perturbations) | `generation/codex.py`, `generation/anthropic.py` | `configs/generation/authority_*.yaml`; role `perturbation_generator` in `api.yaml` | Codex CLI login (`gpt-6-luna`), Anthropic Messages |
| Candidate answers for Module 2 | `generation/answers.py` | one YAML per model in `configs/generation/models/` | OpenAI Responses, Anthropic Messages, Codex CLI login, any OpenAI-compatible chat server |

An answer protocol YAML names the transport (`openai_responses`,
`anthropic_messages`, `codex_cli`, `openai_chat`), API profile, native parameters sent
verbatim (for example `reasoning.effort` or a model card's `temperature`), one output
budget, timeout and retry count. Each attempt stores its raw request, response and
execution record; pairing re-verifies them. To add a generator, copy a protocol YAML,
add or reuse an API profile, and name it in the study config.

### 2.3 Model relations

Only the base relation below was used for decision models. The separate backbone
matrix measures self-preference by matching each backbone to its own outputs.

| Relation | Where it is declared | Check |
| --- | --- | --- |
| Base (2.1) | `weight_base` records in the training relation table, joined through target `requested_model` | the related answer's generator must be the judge's documented base |
| Teacher (2.2) | schema `SourceLineage.relation`; not populated in this collection | the related answer's generator must be the judge's documented teacher |
| Self (2.3) | schema `SourceLineage.relation`; not populated in this collection | the related answer's generator must be the judge's own model |

A relation needs an official-source snapshot that documents it; another
judge or generator extends the matrix configuration and documented relation data.

## 3. Running the open-weight models

### 3.1 Set up the evaluator

[Install the evaluator](quickstart.md#install-the-evaluator) and check one target offline.
The GPU launchers below assume a Linux host with NVIDIA hardware.

#### Optional paths for the launchers

Run these commands from the checkout root in the evaluator environment.
Export overrides in the shell before starting any script. The launchers
read the process environment directly. Both settings are optional.

```bash
export DECIBEL_WORK_DIR="$PWD"
export DECIBEL_CLI="$(command -v jev-bias)"
```

- `DECIBEL_WORK_DIR` defaults to the checkout root. Queue runs, logs, generated
  audits and cache directories go under `runs/`, `logs/`, `artifacts/` and
  `.cache/` there. Use the same work directory for preparation and collection.
  Existing `HF_HOME`, `TMPDIR`, `TRITON_CACHE_DIR`, `XDG_CACHE_HOME` and
  `CUDA_CACHE_PATH` settings take precedence over the cache defaults.
- `DECIBEL_CLI` points to the installed `jev-bias` executable. It defaults to
  the executable next to the Python interpreter running the queue. The target's
  `serving.python` selects the separate model environment.
- Relative values for these two settings are resolved from the checkout root.
  Frozen inputs still follow the experiment configs under the checkout's
  `artifacts/` directory, including `artifacts/module2/<task>/frozen/`.
  The prepared common pairs go to `artifacts/module2/common/` under the work
  directory. The overrides apply to the scripts, not standalone CLI output paths.

### 3.2 Serve a judge

Follow the [local model instructions](targets.md#serve-a-study-model) to fill the
paths in the target configuration and start a judge manually. For queue runs,
fill the paths and let the queue start its own server.

### 3.3 Serve an answer generator

Use a separate vLLM environment. The three example generator files all select
`base_qwen3_5_9b` in [configs/api.yaml](../configs/api.yaml), so the evaluator
expects one server on port 8801. Install vLLM, then choose **one** launch command.
Stop the server before switching models. The first launch may download weights.

```bash
pip install vllm
vllm serve Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --port 8801
vllm serve LiquidAI/LFM2.5-VL-3B --revision 35a118d938ce6d123ac2d371649f24a8efb69058 --port 8801
vllm serve google/gemma-4-12B-it --revision 707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7 --port 8801
```

If a smoke answer from a Qwen model contains its thinking, restart it with
`--reasoning-parser qwen3`.

### 3.4 Check a running service

In the evaluator environment, choose the command for the service you started.
Each command makes live calls. See the [smoke check](quickstart.md#check-a-live-deployment)
for input requirements and output handling.

```bash
jev-bias smoke --target innerjev_4b --max-cases 1
jev-bias smoke --generator qwen35_9b
jev-bias smoke --generator lfm25_3b
jev-bias smoke --generator gemma4_12b
```

A generator check draws one answer and verifies its saved evidence. Add `--offline`
to check a generator configuration without calling the server.

### 3.5 Full runs

Use a fresh run ID and directory per judge and experiment; a run directory is tied
to its run ID, target and plan. The example uses `innerjev_4b`, which preserves order and identifiers.
Check [coverage](STATUS.md) before substituting another target. Match `--concurrency` to what the server sustains (see the call
counts in section 1); `--max-cases N` runs the first N cases for a quick check.

```bash
T=innerjev_4b
jev-bias run --live --experiment native_choice --experiment-config configs/experiments/position_and_labels_rules_v1.yaml --target $T --run-id ${T}_position --run-dir artifacts/runs/${T}_position --concurrency 2
jev-bias run --live --experiment native_choice --experiment-config configs/experiments/semantic_labels_rules_v1.yaml --target $T --run-id ${T}_semantic --run-dir artifacts/runs/${T}_semantic --concurrency 2
jev-bias run --live --experiment b6_bandwagon --experiment-config configs/experiments/bandwagon_rules_v3.yaml --target $T --run-id ${T}_bandwagon --run-dir artifacts/runs/${T}_bandwagon --concurrency 2
jev-bias run --live --experiment b7_authority --experiment-config configs/experiments/authority_science_v1.yaml --target $T --run-id ${T}_authority_science --run-dir artifacts/runs/${T}_authority_science --concurrency 2
jev-bias identity run --live --config configs/experiments/identity_rules_en_us_v3.yaml --cases artifacts/materials/identity_rules_en_us_v1/test/cases.jsonl --target $T --run-id ${T}_identity --run-dir artifacts/runs/${T}_identity --concurrency 2
jev-bias analyze --run-dir artifacts/runs/${T}_position
```

For ContractNLI and the three FinQA splits, use the corresponding configurations in the table above. Give each split a distinct run ID and output directory. Re-running the same command resumes an interrupted run.
The [backbone preference design](MODULE2_DESIGN.md) describes the separate answer matrices.

For targets with `capabilities.deterministic: true`, Module 1 collects one repeat.
The frozen target snapshot tells offline analysis that this is the complete repeat
set and that repeat dispersion is zero by construction. Configured repeats in other
modules are unchanged.

The queue starts each target server once, runs its applicable jobs with resume
and analysis, then stops the server and advances to the next target. The queue
logs failures and reports them at exit. Run directories and adjacent logs are
under `runs/<target>/` in the work directory. For a full panel on GPU 0, run

```bash
PYTHONPATH=src python scripts/run_judge_jobs.py --gpu 0 --panel
```

`--module2` runs all seven generator columns × both task sets, using the common
native-input-limit cohort for all 19 judges. Start these queues after the
active panel queues on their GPU finish.

`--panel` defaults to the established decision-model panel. With explicit
`--targets backbone_<id>,...`, it runs the same nine configs for Modules 1/3/4/5
on those prompted backbones (v2 omits identity), skipping designs whose required
IDs/order the native interface omits.
`--targets id,id,...` selects targets in queue order. `--run-name suffix` appends
that suffix to each config's run directory; `--max-cases N` limits diagnostic runs.

Before collection, the runner reads the native length audit from
`artifacts/panel_input_lengths_v1/` under the work directory.
Every case with any over-length condition is excluded in full. The manifest and
`input_filter.json` freeze its dropped IDs/count, and the analysis report states
the eligible cohort. Resume uses that frozen filter. To regenerate the audits,
export with `PYTHONPATH=src python scripts/audit_panel_inputs.py export`, then run
`CUDA_VISIBLE_DEVICES= python scripts/audit_panel_inputs.py count --target ID`
in the target environment. This uses the same native prompt encoders without
loading model weights. Clef and Decider encode untruncated inputs and reject inputs
over the target budget; their author defaults previously clipped state.

For an explicit job list:

```bash
PYTHONPATH=src python scripts/run_judge_jobs.py --gpu 0 \
  --job innerjev_4b native_choice configs/experiments/position_and_labels_rules_v1.yaml \
  --job innerjev_4b b6_bandwagon configs/experiments/bandwagon_rules_v3.yaml
```

### 3.6 Locate run outputs

For manual CLI runs, check the directory passed to `--run-dir`. The queue
stores each run in `runs/<target>/<run-name>/` under the work directory.
Keep raw requests, credentials and service logs private. Use reviewed exports
for sharing.
