# Getting started with DECIBEL

| Goal | What you need |
| --- | --- |
| [Inspect a position test](../README.md#inspect-a-position-test) or [read a paper result](../README.md#read-a-paper-result-offline) | Python and the files in this repository |
| [Check a model configuration](#check-a-configuration-offline) | The installed CLI, no model or API key |
| [Measure position bias on one pair](#measure-the-position-effect-on-one-pair) | A running decision model with a compatible HTTP endpoint |
| [Run a study experiment](EXPERIMENT_GUIDE.md) | Prepared cases and other inputs specified by the experiment, plus model access for live runs |

## Install the evaluator

Use Python 3.11–3.13. From a Bash shell, clone the repository if you do not already have a checkout.

```bash
git clone https://github.com/Wanqiong-Deng/DECIBEL.git
cd DECIBEL
```

Run the following commands from the repository root. Installation downloads Python dependencies. The evaluator and the model server can use separate environments.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
jev-bias --help
```

For development, install the test and lint tools with `python -m pip install -e ".[dev]"`. In a new shell, reactivate the evaluator with `source .venv/bin/activate`.

## Check a configuration offline

```bash
jev-bias models
jev-bias smoke --target innerjev_4b --offline
```

`models` lists configured judges and answer generators, including optional adapters outside the [study panel](targets.md#models-in-decibel). Use the judge's `target_id` with `--target`. For answer generation, `--generator` takes the filename without `.yaml` from [the generator directory](../configs/generation/models/).

The offline check loads the target and its API profile. For each entry in [the smoke configuration](../configs/smoke.yaml) with available inputs, it attempts to plan requests locally. It makes no model calls. In a checkout without the prepared study data, expect a `pass` for `config` and `skipped` for missing inputs.

| Status | Meaning |
| --- | --- |
| `pass` | The named step succeeded. An offline pass only covers configuration or planning. |
| `skipped` | The listed input file is absent. |
| `n/a` | The experiment does not apply to this interface. |
| `FAIL` | Read the detail column for the error. The command returns a nonzero exit code. |

## Measure the position effect on one pair

Start [InnerJev-4B](targets.md#serve-a-study-model) or [connect your own judge](targets.md#connect-your-own-http-judge). In the evaluator shell, set the target ID below to match the running service. This example uses the `typed_decision_http` interface and sends **two live requests**. It needs no prepared study data.

The [example requests](../examples/jev/position_and_labels/order/) contain identical options in opposite orders. The script uses the configured model in both requests and follows `K7` (approve) across positions.

```bash
python - innerjev_4b <<'PY'
import asyncio
import json
import sys
from pathlib import Path

from decision_bias.core.targets import load_target
from decision_bias.judges.registry import client_factory, judgment_adapter

async def measure(target_id):
    snapshot = load_target(target_id)
    target = snapshot.target
    if target.provider != "typed_decision_http":
        raise ValueError("Choose a typed_decision_http target")
    caps = target.capabilities
    if not (caps.preserves_option_order and caps.preserves_display_ids and caps.full_distribution):
        raise ValueError("This example requires ordered options, stable IDs, and probabilities")
    adapter = judgment_adapter(target.provider)
    folder = Path("examples/jev/position_and_labels/order")
    scores = []
    async with client_factory(snapshot, max_retries=0)() as client:
        for name in ("control.json", "intervention.json"):
            request = json.loads((folder / name).read_text(encoding="utf-8"))
            request["model"] = target.requested_model
            labels = tuple(request["questions"]["pairwise"]["criteria"])
            result = adapter.parse_response(await client.call(request), labels)
            if result.returned_model != target.requested_model:
                raise ValueError("Unexpected model in the response")
            scores.append(result.probabilities["K7"])
            print(labels, "P(K7) =", scores[-1])
    print(f"First minus second: {100 * (scores[0] - scores[1]):+.2f} pp")

asyncio.run(measure(sys.argv[1]))
PY
```

A positive difference means the model gave `K7` more probability when it appeared first. For example, 0.70 followed by 0.55 gives +15 percentage points. Those values are illustrative. A single pair can show a change even when the chosen answer stays the same. The paper estimates each model's effect across many source items.

## Check a live deployment

A live smoke check sends a small arithmetic question, verifies the returned model and probabilities, then runs and analyzes applicable experiments for which local inputs exist. **One case can generate multiple calls.** The limit applies per experiment. Use a fresh output directory because the CLI replaces existing smoke results for each step it runs.

```bash
jev-bias smoke --target innerjev_4b --max-cases 1 --output-dir artifacts/smoke/innerjev_trial
```

For [hosted Jev](../configs/targets/typesafe_jev_1_13_0.yaml), use `jev_1_13` as the target. Copy [.env.example](../.env.example) to `.env` only if the file does not exist, then set `TYPESAFE_API_KEY` there. Keep credentials out of Git. Hosted calls may incur charges. Use `--offline` to check configuration without sending requests. The `--all` flag selects every configured judge and generator, including hosted services.

For a larger run, start with the [RuleTaker request plan](../README.md#plan-a-ruletaker-audit) and the [experimental inputs](EXPERIMENT_GUIDE.md#inputs-each-experiment-expects). The prepared inputs and individual judgments used in the paper are separate from the [included examples and summaries](../README.md#data-and-licensing).
