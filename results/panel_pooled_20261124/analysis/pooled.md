# Bias-level summaries across datasets

Authority: macro-average over FinQA (splits pooled by source group), ContractNLI and SciQ. Position on answer pairs: macro-average of the IFBench and AlpacaEval magnitudes. Values in pp. Stratified source-group bootstrap, 10,000 draws, seed 20261102, shared across models; 95% percentile intervals. Paired rows use the 17 matched pairs of comparison_v1 with one vote per decision model. Retained shares use only the datasets whose matched backbone interval lies wholly above zero.

| Measure | Weighting | Cohort | N | Mean [95% CI] | Decision / backbone | Below / above | Retained [95% CI] |
|---|---|---|---:|---|---|---|---|
| authority | equal | decision | 18 | 6.08 [5.84, 6.31] | — | — | — |
| authority | equal | v1 | 7 | 16.04 [15.51, 16.55] | — | — | — |
| authority | equal | paired | 17 | -5.63 [-6.18, -5.06] | 6.23 / 11.86 | 13 / 4 | 51.4% [49.1%, 53.9%] |
| authority | cases | decision | 18 | 3.77 [3.63, 3.90] | — | — | — |
| authority | cases | v1 | 7 | 10.63 [10.29, 10.97] | — | — | — |
| authority | cases | paired | 17 | -2.95 [-3.24, -2.65] | 3.91 / 6.86 | 14 / 3 | 54.5% [52.4%, 56.9%] |
| authority | source_groups | decision | 18 | 1.78 [1.71, 1.84] | — | — | — |
| authority | source_groups | v1 | 7 | 4.24 [4.09, 4.38] | — | — | — |
| authority | source_groups | paired | 17 | -1.05 [-1.19, -0.89] | 1.83 / 2.88 | 11 / 6 | 52.3% [50.3%, 54.7%] |
| position_answer_pairs | equal | decision | 17 | 14.40 [13.64, 15.19] | — | — | — |
| position_answer_pairs | equal | v1 | 7 | 23.27 [22.02, 24.52] | — | — | — |
| position_answer_pairs | equal | paired | 17 | -5.42 [-6.41, -4.42] | 14.40 / 19.82 | 12 / 5 | 72.7% [68.8%, 76.9%] |
