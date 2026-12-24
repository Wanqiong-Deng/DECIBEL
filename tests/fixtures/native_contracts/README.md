# Native interface test fixtures

[Source excerpts](source_excerpts.json) contains 15 excerpts from the revisions
listed below. DECIBEL selected portions of the upstream files and packaged them
as JSON strings with file names, symbols, line ranges, and source hashes. The
tests inspect these strings without executing the upstream code.

| Upstream source at the recorded loader revision | Files excerpted | License and attribution |
| --- | --- | --- |
| [LiquidAI/d1-3B](https://huggingface.co/LiquidAI/d1-3B/tree/051bcc464b01b9f92942b364d9586b0ef5912432) | `prompt.py`, `runner.py` | [LFM Open License v1.0](licenses/d1-LFM-Open-1.0.txt). Section 5 limits commercial use. |
| [Zefan-Cai/Open-Jev](https://github.com/Zefan-Cai/Open-Jev/tree/bd4118882f733574a3250a4b65fe4d884130c08b/jev) | `jev/api.py`, `jev/model.py` | [MIT](licenses/Open-Jev-MIT.txt). Copyright (c) 2026 Open-Jev contributors. |
| [Mapika/decider](https://github.com/Mapika/decider/tree/91b6fa9b94ab6c4dc2c63d3b14d413243b4fffcc/decider) | `decider/infer.py`, `decider/prompt.py`, `decider/systemone.py` | [Apache 2.0](licenses/decider-Apache-2.0.txt). Copyright 2026 Mark Marosi. |

[Hosted interface examples](hosted_contracts.json) are synthetic requests and
responses for the OpenAI and Cloudflare adapters. No live calls were made to
produce these examples.
