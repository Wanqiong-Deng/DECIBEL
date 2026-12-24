# Models and interfaces

[Serve a study model](#serve-a-study-model) · [Connect your own HTTP judge](#connect-your-own-http-judge) · [Run a two-request audit](quickstart.md#measure-the-position-effect-on-one-pair)

## Models in DECIBEL

We evaluated 19 open-weight decision models and hosted Jev 1.13. Each row groups decision models by the backbone used for matched comparisons. Follow a model link to see its target ID, revision, interface, and input limits.

| Backbone | Decision models |
| --- | --- |
| [Qwen3.5-4B](../configs/targets/backbone_qwen35_4b.yaml) | [InnerJev-4B](../configs/targets/innerjev_4b.yaml), [Intern-Decision-4B](../configs/targets/intern_decision_4b.yaml), [Jeff-1.0-Qwen-4B](../configs/targets/jeff_qwen_4b.yaml) |
| [Qwen3.5-9B](../configs/targets/backbone_qwen35_9b.yaml) | [Open-Jev-9B](../configs/targets/open_jev_9b.yaml), [Bespoke-Nimble-9B](../configs/targets/nimble_9b.yaml), [Clef-Flash](../configs/targets/clef_flash.yaml), [d3-Flash](../configs/targets/d3_flash.yaml), [Decision-2.0-Lux-9B](../configs/targets/decision_lux_9b.yaml) |
| [Qwen3.8-27B](../configs/targets/backbone_qwen38_27b.yaml) | [pplx-decider-v1.2](../configs/targets/pplx_decider.yaml), [JEV-27B-VL](../configs/targets/autotrust_27b.yaml), [Decision-2.0-Vega-27B](../configs/targets/decision_vega_27b.yaml), [SII-Decision-27B](../configs/targets/sii_decision_27b.yaml), [Kev-27B](../configs/targets/kev_27b.yaml) |
| [Gemma-4-12B](../configs/targets/backbone_gemma4_12b.yaml) | [Decider-12B (v2)](../configs/targets/decider_12b.yaml), [Jev-Omni](../configs/targets/jev_omni.yaml), [Jeff-1.0-Medium](../configs/targets/jeff_medium.yaml) |
| [Gemma-4-26B-A4B](../configs/targets/backbone_gemma4_26b_a4b.yaml) | [Jev-alpha-26B-A4B](../configs/targets/jev_alpha_26b.yaml) |
| [LFM2.5-VL-3B](../configs/targets/backbone_lfm25_3b.yaml) | [d1-3B](../configs/targets/d1_3b.yaml) |
| [Ministral-3-8B](../configs/targets/backbone_ministral3_8b.yaml) | [StandardOne-8B](../configs/targets/standardone_8b.yaml) |
| Undisclosed | [Jev 1.13](../configs/targets/typesafe_jev_1_13_0.yaml) |

The [training records](../research/models/training_relations.jsonl) describe intermediate checkpoints and teacher roles. For example, Decision-2.0 Lux names Decision-1.0-Lux-9B as its immediate weight base. A teacher can provide labels or feedback without providing the model weights. The [model inventory](../research/models/inventory.jsonl) also includes candidates considered during development.

### Which comparisons apply?

- **Open-Jev-9B** scores options separately. **Clef-Flash** sorts them by identifier. The study uses one order for backbone preference and excludes them from position and author identity tests.
- **d1-3B and Jev-alpha-26B-A4B** replace supplied identifiers. The study excludes them from tests that depend on those identifiers, including semantic names, majority, authority, and author identity.
- **Jev 1.13** has no documented backbone match. It contributes to the short-verdict tests and authority tests. The hosted adapter uses `jev-1.13.0` through TypeSafe SDK 0.7.2. Access requires a provider account.
- **Hosted Clef and OpenAI Decisions** are optional adapters outside the paper's panel. The open-weight Clef-Flash appears in the table above.

See [coverage by test](STATUS.md#which-models-enter-each-test) for counts. Check the complete input after native preprocessing. If a condition exceeds a model's input limit, exclude the entire case from that comparison to keep the evidence consistent.

### Who wrote the answers?

Each of the 19 matched judges evaluated answers from all seven backbones against **Granite-4.1-8B**, an unrelated generator. The seven backbones also judged these pairs to measure self-preference. Judges saw the answers without author names. The primary IFBench analysis uses pairs where both answers passed the instruction checks. AlpacaEval provides a second set of prompts without those checks.

See the [decision-model matrix](../configs/experiments/source_matrix_v1.yaml), [backbone matrix](../configs/experiments/backbone_source_matrix_v1.yaml), and [preference analysis](MODULE2_DESIGN.md).

## Serve a study model

Use a Linux host with an NVIDIA GPU for the local launchers. The evaluator sends requests to a model server. For an existing compatible server, go directly to [HTTP setup](#connect-your-own-http-judge).

1. Open the [InnerJev-4B target](../configs/targets/innerjev_4b.yaml). Use its `evidence_urls` to locate the weights and author code. Download the versions at `weights_revision` and `loader_revision` before launching. The server enables offline loading.
2. Prepare a separate Python environment with PyYAML and the dependencies required by the pinned author code. Under `serving`, fill in `snapshot` (weights directory), `source` (directory containing the `innerjev` package), and `python` (model environment's executable). Use absolute paths on the host. Other loaders may also require a `base` directory. Keep local paths out of commits.
3. From the repository root in the **model environment**, start the server.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/serve_typed_decisions.py --target innerjev_4b --batch-size 1
```

4. Leave the server running. In another terminal, activate the **evaluator environment** and run the [two-request audit](quickstart.md#measure-the-position-effect-on-one-pair). The [API profile](../configs/api.yaml) points to `http://127.0.0.1:8909/v1/systemone`. If you change the port, update the profile too.

The [queue launcher](../scripts/run_judge_jobs.py) starts its own server with `serving.python`. Stop the manual server before using the same port for a queue. See [launcher paths](EXPERIMENT_GUIDE.md#optional-paths-for-the-launchers) for work directory and evaluator settings.

## Connect your own HTTP judge

This example assumes you already run a local service that accepts the [Choice request format](../examples/jev/position_and_labels/order/control.json). The `typed_decision_http` client posts JSON directly to the configured URL without authentication. Use a trusted local endpoint.

### 1. Check the response format

The server receives `model`, `state`, and `questions.pairwise`. Preserve the order of `criteria` and its option IDs for the position example. Here is an illustrative response to the first request.

```json
{
  "model": "my-judge-v1",
  "answers": {
    "pairwise": {
      "type": "choice",
      "choice": "K7",
      "probabilities": {"K7": 0.70, "M4": 0.30},
      "confidence": 0.70
    }
  },
  "usage": {}
}
```

Return the requested model name, a choice from the supplied IDs, and one probability per ID. The [parser](../src/decision_bias/judges/choice_contract.py) checks that probabilities are finite, lie in [0, 1], and sum to one within 0.000001. A generated choice alone cannot supply the probability shift.

### 2. Register the endpoint

Insert this entry **inside the existing** `profiles` mapping in [configs/api.yaml](../configs/api.yaml). Set `base_url` to the full POST endpoint.

```yaml
  my_judge:
    provider: typed_decision_http
    base_url: http://127.0.0.1:8999/v1/systemone
    api_key_env: null
```

### 3. Register the target

Create `configs/targets/my_judge.yaml`. Replace the example metadata and capabilities with those of your service. Mark an interface `offline_verified` only after checking its request and response format offline. The loader rejects `planned` targets. No `serving` block is needed for an independently running endpoint.

```yaml
schema_version: 1.0.0
target_id: my_judge
provider: typed_decision_http
api_profile: my_judge
requested_model: my-judge-v1
interface_version: local-choice-v1
adapter_version: 1.0.0
capabilities:
  text_choice: true
  full_distribution: true
  preserves_option_order: true
  preserves_display_ids: true
  deterministic: false
  confidence_meaning: Maximum option probability
  verification: offline_verified
evidence_urls: []
version_limitations: Local example without a pinned checkpoint
```

The [target loader](../src/decision_bias/core/targets.py) discovers YAML files by their unique `target_id`. The target and profile must agree on `provider`. With `model_id` omitted from the profile, the client uses `requested_model`.

### 4. Check the configuration and send a pair

```bash
jev-bias smoke --target my_judge --offline
```

The offline command checks the configuration without contacting the server. To measure the effect, replace `innerjev_4b` with `my_judge` on the first line of the [two-request audit](quickstart.md#measure-the-position-effect-on-one-pair). Adding this target leaves the study matrices unchanged.

If your service uses another protocol, provide a compatible HTTP wrapper or implement a client and format adapter in the [judge registry](../src/decision_bias/judges/registry.py). To use the bundled server for a new checkpoint architecture, add a corresponding [local loader](../src/decision_bias/judges/local.py).
