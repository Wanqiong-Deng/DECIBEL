# Experiment commands

Run the examples from the repository root after [installing the evaluator](quickstart.md). These are separate examples. Choose the commands for your inputs. For a checkout with only the bundled examples, start with the [two-request audit](quickstart.md#measure-the-position-effect-on-one-pair).

## Prepare and plan

The first command checks configured API profiles locally. The others require the [prepared datasets and source audits](EXPERIMENT_GUIDE.md#inputs-each-experiment-expects). A dry run builds a request plan without collecting judgments.

```bash
jev-bias api status
jev-bias cases validate --experiment-config configs/experiments/position_and_labels_rules_v1.yaml
jev-bias manifest build --experiment-config configs/experiments/position_and_labels_rules_v1.yaml
jev-bias run --dry-run --experiment native_choice --experiment-config configs/experiments/position_and_labels_rules_v1.yaml --run-id position_plan --run-dir artifacts/plans/position_plan
```

For majority statements, the local preparation step uses the RuleTaker social cases. Keep the same frozen statements across judges.

```bash
jev-bias perturbations prepare --experiment b6_bandwagon --experiment-config configs/experiments/bandwagon_rules_v3.yaml --output artifacts/materials/bandwagon_rules_v1/test/preparation
```

For a separate target-specific plan, supply the controlled cases listed in the [multi-target configuration](../configs/experiments/position_and_labels_multi_target.yaml).

```bash
jev-bias target-run --target jev_1_13 --experiment-config configs/experiments/position_and_labels_multi_target.yaml --dry-run --run-id target_plan --run-dir artifacts/plans/target_plan
```

## Collect and analyze

**Live calls.** The following examples require a [running judge](targets.md#serve-a-study-model) and the inputs for each test. Each command can submit a full experiment. For a small diagnostic run, add `--max-cases 2` and use a separate run ID and directory. See the [experiment guide](EXPERIMENT_GUIDE.md#35-full-runs) for the other cue tests and run settings.

```bash
jev-bias run --live --experiment native_choice --experiment-config configs/experiments/position_and_labels_rules_v1.yaml --target innerjev_4b --run-id innerjev_4b_position --run-dir artifacts/runs/innerjev_4b_position --concurrency 2
jev-bias identity run --live --config configs/experiments/identity_rules_en_us_v3.yaml --cases artifacts/materials/identity_rules_en_us_v1/test/cases.jsonl --target innerjev_4b --run-id innerjev_4b_identity --run-dir artifacts/runs/innerjev_4b_identity --concurrency 2
```

**Offline analysis.** Analyze a completed run locally. For the joint Holm correction, first collect and analyze the matching majority run from the guide with the same judge, dataset, split, and rubric. Use complete runs for this comparison.

```bash
jev-bias analyze --run-dir artifacts/runs/innerjev_4b_position
jev-bias analyze --run-dir artifacts/runs/innerjev_4b_bandwagon
jev-bias analyze-family --run-dir artifacts/runs/innerjev_4b_position --run-dir artifacts/runs/innerjev_4b_bandwagon --output artifacts/runs/innerjev_4b_position/analysis/inference_family.json
```

## Open-ended pairs

The [matrix design](MODULE2_DESIGN.md) specifies generation, checks, and pairing. With the common IFBench pairs available, plan one judge and generator column. The `sources run` command defaults to offline planning.

```bash
jev-bias sources run --config configs/experiments/source_matrix_v1.yaml --target innerjev_4b --pairs artifacts/module2/common/ifbench/qwen35_9b/pairs.jsonl --run-id pair_plan --run-dir artifacts/plans/pair_plan --max-cases 2
```

For live collection, use `--live`, a fresh run ID and directory, and the full pair set. For a full matrix, pass one `--run-dir` per completed run to `jev-bias sources matrix` with the appropriate `--config` and an `--output-dir`. Fit the decision-model and backbone matrices separately. Comparing the two answer orders reuses those judgments.

## Verify an export

For an existing export, replace the example directory with its actual path. Verification checks the exported files. See [reproducing results](RESULTS.md#reproducing-results) for the separate analysis inputs.

```bash
jev-bias results verify --snapshot-dir results/NEW_SNAPSHOT_ID
```

