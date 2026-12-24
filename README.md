<h1 align="center">DECIBEL</h1>

<p align="center"><strong>Auditing LLM-as-a-Judge Biases in Decision Models</strong></p>

<p align="center"><a href="https://decibel-audit.github.io/">Project page</a> &nbsp; · &nbsp; <a href="#citation">Citation</a> &nbsp; · &nbsp; <a href="#quickstart">Quickstart</a> &nbsp; · &nbsp; <a href="docs/RESULTS.md">Results</a> &nbsp; · &nbsp; <a href="https://github.com/DECIBEL-Audit/DECIBEL/releases/download/v1.0.0/decibel-records-v1.0.0.zip">Download data (ZIP)</a> &nbsp; · &nbsp; <a href="#data-and-licensing">Data and licensing</a></p>

**Can swapping two options change a decision?** We call a detail of the request that should not affect the judgment a *cue*. DECIBEL measures how six such cues change the probability a decision model assigns to the same option. A seventh test asks whether the model favors answers written by its backbone, the LLM it was trained from.

[![DECIBEL overview. Reversing Yes and No can move the probability of a violation across the flagging threshold. The diagram groups the seven tests and shows how decision models are matched to their backbones.](assets/overview.png)](assets/overview.png)

*Figure 1 from the paper. Follow “Yes” across the two orders. The same photo is flagged in one order and passes in the other. The probabilities are illustrative.*

## Key findings

We audited **20 decision models** for seven biases and compared **19** with their backbones on matched requests. The study covers seven distinct backbones and **8,036,805 judgments**.

| Topic | What we found |
| --- | --- |
| [Answer order](docs/RESULTS.md#answer-order) | On both IFBench and AlpacaEval, **16 of 17** decision models favor the first of two open-ended answers. Reversing their order changes the probability of the same answer by **about 14 percentage points** on average, against **under 2 points** for two short verdicts. |
| [Authority statements](docs/RESULTS.md#authority-statements) | On financial questions, an authority backing the wrong option lowers the decision models’ accuracy from **79% to 53%**, and on contracts from **93% to 84%**. |
| [Backbone preference](docs/RESULTS.md#backbone-preference) | Overall, decision models favor their backbone’s answers. The more a backbone prefers its own answers, the more its decision models tend to prefer those answers (**Spearman ρ = 0.70** across 19 models on IFBench pairs where both answers pass the instruction checks). |
| [Decision models vs. backbones](docs/RESULTS.md#decision-models-vs-backbones) | Every cue moves decision models less than their own backbones on average. Decision models keep **73%** of their backbones’ effect for the order of open-ended answers and **51%** for authority statements on financial and contract questions, against **14% to 30%** for every other cue. |

<p align="center"><a href="docs/RESULTS.md#reproducing-results">Reproduce the estimates</a> &nbsp; · &nbsp; <a href="docs/STATUS.md#which-models-enter-each-test">Model coverage</a></p>

## Offline examples

Run these examples from the repository root to inspect saved requests and results using the Python standard library.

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

The mean difference is the decision model’s effect minus its own backbone’s effect, in percentage points (pp). Each dataset gets equal weight within a test. The authority difference includes all three domains, while the 51% share above covers only finance and contracts. The last column counts pairs where the decision model shows a smaller effect.

| Test | Mean difference | Smaller effect |
| --- | ---: | ---: |
| Authority | −5.63 pp | 13 / 17 |
| Open-ended position | −5.42 pp | 12 / 17 |

These counts describe the direction of the differences. See the [pooled report](results/panel_pooled_20261124/analysis/pooled.md) for 95% confidence intervals and weighting details.

</details>

## Quickstart

Use Python 3.11–3.13 and Bash. If you already have a checkout, start at the repository root and skip the first two commands.

```bash
git clone https://github.com/DECIBEL-Audit/DECIBEL.git
cd DECIBEL
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
jev-bias --help
```

DECIBEL is the study and benchmark name. The Python package is `decision_bias`, and the command-line interface is `jev-bias`.

### Measure the position effect on one pair

[Start InnerJev-4B](docs/targets.md#serve-a-study-model) in a separate terminal or [connect your own HTTP judge](docs/targets.md#connect-your-own-http-judge). Keep the server running. In the evaluator environment, run the following command from the repository root. If you use your own judge, replace `innerjev_4b` with its target ID.

```bash
python examples/measure_position.py innerjev_4b
```

The [script](examples/measure_position.py) sends **two live requests** to the judge, one for each order of the [same two options](examples/jev/position_and_labels/order/). It prints the probability of `K7` (approve) in each order and the difference in percentage points. A positive difference means the judge assigned `K7` a higher probability when it appeared first.

For a full experiment, see the [run instructions](docs/EXPERIMENT_GUIDE.md#35-full-runs) and [model configurations](configs/targets/). Local inference may require a GPU. Hosted models may incur API charges. Keep credentials in a local `.env` file using [.env.example](.env.example) as a template.

<a name="plan-a-ruletaker-audit"></a>
<details>
<summary>Optional checks · validate a configuration or plan a RuleTaker audit</summary>

You can [check a configuration offline](docs/quickstart.md#check-a-configuration-offline) before starting a server.

To preview a RuleTaker run without sending requests, use the prepared cases and source audit listed in the [experiment configuration](configs/experiments/position_and_labels_rules_v1.yaml) under `dataset_path` and `source_audit_path`. These files are outside this checkout. Once you have the prepared inputs, validate the cases and build a two-case request plan locally.

```bash
C=configs/experiments/position_and_labels_rules_v1.yaml
jev-bias cases validate --experiment-config "$C"
jev-bias run --dry-run --experiment native_choice --experiment-config "$C" \
  --max-cases 2 --run-id position_plan --run-dir artifacts/plans/position_plan
```

</details>

## Seven tests

| Test | What varies | Data |
|---|---|---|
| Position | Order of two short verdicts or two open-ended answers | RuleTaker, IFBench, AlpacaEval |
| Neutral identifiers | Symbols used to identify the options | RuleTaker |
| Semantic option names | Whether verdict names match the descriptions or are swapped | RuleTaker |
| Author identity | Description of an answer’s author | RuleTaker |
| Majority | Which option a stated majority supports (60%, 70%, 80%, or 90%), compared with no statement | RuleTaker |
| Authority | Which option a synthetic source endorses, compared with no statement | FinQA, ContractNLI, SciQ |
| Backbone preference | Which backbone wrote the answer paired with Granite-4.1-8B’s answer | IFBench, AlpacaEval |

For the six cue tests, we average over cases derived from the same source item first, then give each item equal weight. For semantic option names, we subtract the effect of the same swap between neutral identifiers. [Model coverage](docs/STATUS.md#which-models-enter-each-test) varies because some interfaces restrict how options can be presented.

For backbone preference, we hide the authorship of both answers. To reduce position bias, we present each pair in both orders when possible and average the probabilities assigned to the backbone’s answer. We measure how much more a judge favors its own backbone’s answer than unrelated judge–generator pairs predict. Comparing the two orders of the same pair gives us the position effect.

<p align="center"><a href="docs/EXPERIMENT_GUIDE.md">Experiment guide</a> &nbsp; · &nbsp; <a href="docs/targets.md#models-in-decibel">Models and interfaces</a> &nbsp; · &nbsp; <a href="docs/DATASETS.md#selected-sources">Dataset revisions</a> &nbsp; · &nbsp; <a href="configs/experiments/">Test configurations</a></p>

## Data and licensing

[**Download the experiment records (ZIP, 407 MB)**](https://github.com/DECIBEL-Audit/DECIBEL/releases/download/v1.0.0/decibel-records-v1.0.0.zip) · [v1.0.0 release notes and SHA-256 checksum](https://github.com/DECIBEL-Audit/DECIBEL/releases/tag/v1.0.0)

The archive contains 8,036,805 judgments across 743 runs, along with request records, answer pairs, and a run index. Repeated judgments can share a request. For 5,959 source texts, the archive provides dataset references, SHA-256 digests, and instructions for recovering the text from the original datasets.

The repository includes [example requests](examples/jev/position_and_labels/), [analysis code](src/decision_bias/analysis/), and [pooled results](results/panel_pooled_20261124/analysis/).

DECIBEL’s original code is licensed under the [Apache License 2.0](LICENSE). Experiment records, datasets, model outputs, and third-party code are subject to separate terms. See the [third-party notices](results/THIRD_PARTY_NOTICES.md) before reuse.

## Citation

If you use this work, please cite:

```bibtex
@misc{deng2026decibel,
  title  = {Auditing LLM-as-a-Judge Biases in Decision Models},
  author = {Deng, Wanqiong and Xu, Zixiang and Zhao, Yue},
  year   = {2026}
}
```
