# Pinned IFBench verifier test resource

Unmodified upstream verifier and registry from allenai/IFBench commit
`cd189a9c2889526d8af901d2103fd3e1ffcea6df`, plus its Apache-2.0 LICENSE.
The ZIP contains source code only, not benchmark responses or NLP models.
Tests read explicit members and validate source hashes before loading allowlisted
classes. No upstream module imports/downloads or model inference occur.

Source: https://github.com/allenai/IFBench/tree/cd189a9c2889526d8af901d2103fd3e1ffcea6df

- instructions.py SHA256: e5694da7b428b56a42c5ea41791bcb8a12c4e92322b0396f3139138f72733edc
- instructions_registry.py SHA256: 5119f2919261c77566f698f2f367883aff56cf89443bac5a56b6e30ddbd5aef9

[`admission_cases.json`](admission_cases.json) preserves the prompts and constraint
metadata for IDs 55 and 227 from the Allen Institute for AI's
[IFBench test set](https://huggingface.co/datasets/allenai/IFBench_test/blob/ed7c12452594b7028b15807b86d3938150b663ae/README.md).
The tests use these two inputs to reproduce issues with context and compound
requirements. The database is available under [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/).
The dataset card notes separate terms for third-party model outputs.
This fixture contains only the inputs.
