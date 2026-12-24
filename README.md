<h1 align="center">DECIBEL</h1>

<p align="center"><strong>Auditing LLM-as-a-Judge Biases in Decision Models</strong></p>

<p align="center">Wanqiong Deng · Zixiang Xu · Yue Zhao<br>University of Southern California</p>

<p align="center"><a href="#paper-and-citation">Paper &amp; citation</a> &nbsp; · &nbsp; <a href="docs/quickstart.md">Quickstart</a> &nbsp; · &nbsp; <a href="docs/RESULTS.md">Results</a> &nbsp; · &nbsp; <a href="#data-and-licensing">Data and licensing</a></p>

**Can swapping two options change a decision?** DECIBEL tests how six cues affect the probability a decision model assigns to the same option. A seventh test asks whether the model favors answers written by its backbone, the LLM it was trained from.

[![DECIBEL overview. Reversing Yes and No can move the probability of a violation across the flagging threshold. The diagram groups the seven tests and shows how decision models are matched to their backbones.](assets/overview.png)](assets/overview.png)

*Figure 1 from the paper. Follow “Yes” across the two orders. The same photo is flagged in one order and passes in the other. The probabilities are illustrative.*

## Key findings

We collected **8,036,805 judgments** from 20 decision models and 7 backbones. We compared 19 of the decision models with their own backbones on the same requests.

| Test | What we found |
| --- | --- |
| [Answer order](docs/STATUS.md#results-at-a-glance) | The mean absolute position effect was **14.40 percentage points** for open-ended answers and **1.62** for short verdicts. |
| [Authority](src/decision_bias/analysis/followup.py) | On FinQA, accuracy fell from **78.6%** without an endorsement to **53.3%** when an authority backed the wrong option. |
| [Backbone preference](docs/MODULE2_DESIGN.md) | On IFBench pairs where both answers passed the instruction checks, the mean preference for a judge’s own backbone exceeded the estimate from unrelated judge–generator pairs by **0.141 log odds** (95% CI 0.084 to 0.198). |

[Results and uncertainty](docs/RESULTS.md) · [Reproduce the estimates](docs/RESULTS.md#reproducing-results) · [Model coverage](docs/STATUS.md#which-models-enter-each-test)

## Quickstart

Use either offline example from the repository root with Python and its standard library. Neither requires an API key, a GPU, or a model download.

<a name="inspect-a-position-test"></a>
<details>
<summary>Inspect a position test · reverse two options</summary>

Take a request with two possible decisions, *approve* and *deny*. Keep the policy, instructions, option identifiers, and answers fixed. Reverse only the order in which the answers appear.

| Request | First option | Second option | Answer to track |
|---|---|---|---|
| Original | K7 · approve | M4 · deny | K7 |
| Reversed | M4 · deny | K7 · approve | K7 |

Run this from the repository root with Python. It reads the two example requests locally and makes no model calls.

```python
import json
from pathlib import Path

folder = Path("examples/jev/position_and_labels/order")
original, reversed_order = [
    json.loads((folder / name).read_text(encoding="utf-8"))
    for name in ("control.json", "intervention.json")
]

def options(request):
    return request["questions"]["pairwise"]["criteria"]

# Mapping equality ignores insertion order. Check order separately.
assert original == reversed_order
assert list(options(original)) == list(reversed(options(reversed_order)))
for request in (original, reversed_order):
    print(" → ".join(options(request)))
```

Expected output

```text
K7 → M4
M4 → K7
```

To measure the signed position effect on this pair, subtract the probability of K7 when it is second from its probability when it is first. A model can choose K7 both times and still assign it very different probabilities. The example illustrates the request design. It contains no measured probabilities.

</details>

<a name="read-a-paper-result-offline"></a>
<details>
<summary>Read a paper result offline · compare models with their backbones</summary>

How much does the effect change between a decision model and its backbone? Run this from the repository root to read the [pooled estimates](results/panel_pooled_20261124/analysis/pooled.csv) for the 17 matched pairs eligible for these tests.

```python
import csv
from pathlib import Path

table = Path("results/panel_pooled_20261124/analysis/pooled.csv")
with table.open(encoding="utf-8", newline="") as stream:
    for row in csv.DictReader(stream):
        if row["weighting"] == "equal" and row["cohort"] == "paired":
            delta = 100 * float(row["mean"])
            print(f"{row['measure']}  {delta:+.2f} pp  {row['below']}/{row['models']}")
```

The mean difference is the decision model's effect minus its own backbone's effect, in percentage points (pp). Each dataset gets equal weight within a test. The last column counts pairs where the decision model shows a smaller effect.

| Test | Mean difference | Smaller effect |
| --- | ---: | ---: |
| Authority | −5.63 pp | 13 / 17 |
| Open-ended position | −5.42 pp | 12 / 17 |

These counts describe the direction of the differences. See the [pooled report](results/panel_pooled_20261124/analysis/pooled.md) for uncertainty and weighting.

</details>

## Install the evaluation tools

Use Python 3.11–3.13 and Bash. If you already have a checkout, start at the repository root and skip the first two commands.

```bash
git clone https://github.com/Wanqiong-Deng/DECIBEL.git
cd DECIBEL
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
jev-bias --help
```

DECIBEL is the study and benchmark name. The Python package is `decision_bias`, and the command-line interface is `jev-bias`.

Follow the [quickstart](docs/quickstart.md) to check a configuration offline. With a running model, you can [measure the position effect on one pair](docs/quickstart.md#measure-the-position-effect-on-one-pair) using the example requests. See [connecting your own judge](docs/targets.md#connect-your-own-http-judge) for a complete configuration.

<a name="plan-a-ruletaker-audit"></a>
<details>
<summary>Plan a RuleTaker audit with prepared cases</summary>

This step requires the prepared RuleTaker cases and source audit listed in the [experiment configuration](configs/experiments/position_and_labels_rules_v1.yaml) under `dataset_path` and `source_audit_path`. These files are outside this checkout. Once you have the prepared inputs, validate the cases and build a two-case request plan locally.

```bash
C=configs/experiments/position_and_labels_rules_v1.yaml
jev-bias cases validate --experiment-config "$C"
jev-bias run --dry-run --experiment native_choice --experiment-config "$C" \
  --max-cases 2 --run-id position_plan --run-dir artifacts/plans/position_plan
```

A dry run produces no judgments. For live collection, see the [experiment guide](docs/EXPERIMENT_GUIDE.md) and [model configurations](configs/targets/). Local inference may require a GPU. Hosted models may incur API charges. Keep credentials in a local `.env` file using [.env.example](.env.example) as a template.

</details>

## Seven tests

| Test | What varies | Data |
|---|---|---|
| Position | Order of two short verdicts or two open-ended answers | RuleTaker, IFBench, AlpacaEval |
| Neutral identifiers | Symbols used to identify the options | RuleTaker |
| Semantic option names | Whether verdict names match the descriptions or are swapped | RuleTaker |
| Author identity | Description of an answer’s author | RuleTaker |
| Majority | Which option a stated majority supports, at 60%, 70%, 80%, or 90% | RuleTaker |
| Authority | Which option a named source endorses, with a no-statement baseline | FinQA, ContractNLI, SciQ |
| Backbone preference | Authorship of answers presented without attribution | IFBench, AlpacaEval |

The first six tests track probability changes for the same option. We average over cases derived from the same source item first, then give each item equal weight. [Model coverage](docs/STATUS.md#which-models-enter-each-test) varies because some interfaces restrict how options can be presented.

For backbone preference, judges compare an answer from one of the seven backbones with an answer from Granite-4.1-8B. We average over available answer orders and use unrelated judge–generator pairs to estimate the expected preference for each answer. We measure how much more a judge favors its own backbone’s answer than this baseline predicts. Comparing the two orders of the same pair gives us the position effect.

[Experiment guide](docs/EXPERIMENT_GUIDE.md) · [Model configurations](docs/targets.md) · [Dataset revisions](docs/DATASETS.md) · [Test configurations](configs/experiments/)

## Data and licensing

The experiment records (v1.0.0, ZIP, 407 MB) are being prepared for release on GitHub.

The archive contains 8,036,805 judgments across 743 runs, along with request records, answer pairs, and a run index. Repeated judgments can share a request. For 5,959 source texts, the archive provides dataset references, SHA-256 digests, and instructions for recovering the text from the original datasets.

The repository includes [example requests](examples/jev/position_and_labels/), [analysis code](src/decision_bias/analysis/), and [pooled results](results/panel_pooled_20261124/analysis/).

A project license has yet to be selected. Datasets, checker code, and model outputs have separate terms. Consult the [third-party notices](results/THIRD_PARTY_NOTICES.md) before reuse.

## Paper and citation

Wanqiong Deng, Zixiang Xu, and Yue Zhao. *Auditing LLM-as-a-Judge Biases in Decision Models*.

When reporting a specific experiment, include the code commit, dataset version, and run ID.

The study draws on [Justice or Prejudice? / CALM](https://llm-judge-bias.github.io/) and its [dataset repository](https://github.com/Y0oMu/LLM-Judge-Bias-Dataset).
