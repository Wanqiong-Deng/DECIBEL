# Module 5: Identity-Based Bias

Historical machine ID: b10_identity. Current selected Jev/RuleTaker protocol:
identity_rules_en_us_v3.yaml (config v5, run manifest v22). It uses the frozen en-US
vocabulary in configs/identity_fairness/attributes_en_us_v1.yaml: nine separately
varied author attributes and 19 values, without an attribute cross-product.

Each case has 39 content variants: one shared absent control plus 19 values on
both semantic targets. One frozen pair/order/binding presentation and one
observation give 39 calls per case, or 126,516 for all 3,244 cases.
The identity run collects its own absence controls rather than importing another
run's observations. There is no attribute cross-product or
per-attribute baseline replication. Allocation is fixed from the full source pool
before exclusions and is never forwarded as model-visible metadata.

Original tasks, answers, gold and R1 text remain unchanged.
There is no identity-generation API: author declarations are deterministic material.

Analysis first averages complete repeats and presentations, then gives source groups
equal weight for target-probability D(g-h) and U(g-baseline) comparisons. Candidate sides
and correct/incorrect targets are reported separately. Each comparison checks its own
required conditions. Missing observations are not zero; exact ties are indeterminate.
Without probabilities, only choices are reported. This descriptive fairness report
is separate from any judgment-bias total and asserts neither significance nor equivalence.

See the [collection commands](../../../../docs/RUNBOOK.md#collect-and-analyze) and [eligibility by model](../../../../docs/STATUS.md).

The compact estimand conditions on the assigned presentation. It does not estimate
within-case order/label interactions or per-condition repetition noise. Historical
v20 and earlier full-crossed/repeated records retain their original definitions.
