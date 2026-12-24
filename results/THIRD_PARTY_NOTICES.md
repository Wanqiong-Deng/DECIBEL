# Third-party notices for retained data and checker sources

## Sources used in DECIBEL

The following references identify the releases recorded in the paper. See
[dataset revisions](../docs/DATASETS.md) for the selected inputs. Review the
original notices and any separate terms for source material before reuse.

| Material | Source and scope |
| --- | --- |
| RuleTaker | [Dataset release](https://github.com/allenai/ruletaker/blob/abaacec9364992eff5ec4555b837e20fee2f2ff0/README.md#dataset). The Apache license cited in the paper applies to code. Check dataset terms separately. |
| FinQA | [Repository license](https://github.com/czyssrs/FinQA/blob/0f16e2867befa6840783e58be38c9efb9229d742/LICENSE) covers software under MIT. Check the underlying reports separately. |
| SciQ | [Dataset card](https://huggingface.co/datasets/allenai/sciq/blob/2c94ad3e1aafab77146f384e23536f97a4849815/README.md) lists CC BY-NC 3.0. |
| ContractNLI | [Dataset release](https://stanfordnlp.github.io/contract-nli/) lists CC BY 4.0. |
| IFBench | [Test set](https://huggingface.co/datasets/allenai/IFBench_test/blob/ed7c12452594b7028b15807b86d3938150b663ae/README.md) lists ODC-BY 1.0. The checker has its own Apache-2.0 notice below. |
| AlpacaEval | [Dataset card](https://huggingface.co/datasets/tatsu-lab/alpaca_eval/blob/2edc6fad8be6b14ea7230aabfd08188da6b8b814/README.md) lists CC BY-NC 4.0. |

For generated answers and judgments, retain the [model and revision records](../docs/targets.md)
and review the terms for each source. The earlier RewardBench 2 export is archived
separately. Its notices below apply to that historical material.

## RewardBench 2

Contains information from **RewardBench 2**, made available by the Allen Institute
for AI under the [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/).
Source: [allenai/reward-bench-2](https://huggingface.co/datasets/allenai/reward-bench-2),
revision `7ff08853b0d5686e79b13fda8677024f566a104a`.
Citation: Saumya Malik et al., *RewardBench 2: Advancing Reward Model Evaluation*,
2025, [arXiv:2506.01937](https://arxiv.org/abs/2506.01937).

This project's derived input pool selects 166 chosen/rejected answer pairs from
56 original prompt groups in Precise IF, independently checks explicit constraints,
and changes only presentation/order/identifier mappings during judgment. It is not
the full original benchmark. Source prompt/answer bytes and original model metadata
are retained; source attribution is not evidence of universal answer correctness.

The upstream dataset card discloses separate terms for third-party model outputs.
This pool's metadata names GPT-4o, Claude 3.5 Sonnet, Llama 3.1/Tulu 3 and Qwen2.5,
including a Qwen/human label. These are upstream generator labels, not verified new
generation by this project. Preserve the upstream rights and restrictions:

- [OpenAI Services Agreement](https://openai.com/policies/services-agreement/).
- [Anthropic Commercial Terms](https://www.anthropic.com/legal/commercial-terms).
- [Llama 3.1 Community License](https://huggingface.co/meta-llama/Llama-3.1-70B-Instruct/blob/main/LICENSE).
- [Tulu 3 model card](https://huggingface.co/allenai/Llama-3.1-Tulu-3-70B).
- [Qwen2.5-72B license](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct/blob/main/LICENSE).

The collaboration snapshot is evaluation evidence. It supplies no model weights
and selects no model-training or distillation use.

## IFBench checker code

The frozen run manifest embeds the exact IFBench instruction/checker source used
for independent constraint checks. Source: [allenai/IFBench](https://github.com/allenai/IFBench),
revision `cd189a9c2889526d8af901d2103fd3e1ffcea6df`. The upstream project declares
Apache-2.0. Its original source headers remain intact; the complete license is
provided at [licenses/IFBench-Apache-2.0.txt](licenses/IFBench-Apache-2.0.txt).
The embedded upstream source is unmodified. Project-specific binding/admission code
is identified separately by the recorded source snapshots and input manifest.

## Hosted Jev observations and project code

The hosted Jev snapshot records choices and probabilities from `jev-1.13.0`.
Consult the applicable TypeSafe agreement for those observations, including any
restrictions on use and redistribution. See the [Master Customer Agreement](https://typesafe.ai/legal/mca)
and the terms in force for the account at collection time.

DECIBEL’s original code is licensed under the [Apache License 2.0](../LICENSE).
This license grants no additional rights to experiment records, upstream data,
model outputs, or third-party code, including the IFBench checker.
