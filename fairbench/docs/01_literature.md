# Step 1: literature check (December 2026)

Idea checked: a fairness benchmark for graph learning built from modern data, showing that conclusions drawn on
German, Bail, Credit (kNN-built) and Pokec/NBA do not carry over.

## Already published

- Qian et al., "Addressing Shortcomings in Fair Graph Learning Datasets: Towards a New Benchmark", KDD 2024
  (arXiv 2403.06017, code github.com/XweiQ/Benchmark-GraphFairness). Shows that on German, Bail, Credit and Pokec
  an MLP matches or beats GCN and fair GNNs in utility and fairness, because similarity-built edges add no
  information and Pokec/NBA have little topology bias; flags inconsistent early stopping. Builds Syn-1, Syn-2,
  New German/Bail/Credit, Sport and Occupation (Twitter follow graphs). Reports that no fair method dominates and
  rankings change across datasets.
- Dong et al., "A Benchmark for Fairness-Aware Graph Learning", KDD 2025 (arXiv 2407.12112, ACM doi
  10.1145/3711896.3737392). Ten methods, seven datasets (two newly built), group and individual fairness,
  efficiency.
- Benchmarking fairness-aware GNNs on knowledge graphs (arXiv 2510.18473): new KG-derived datasets with
  nationality and gender.
- FeDa4Fair (arXiv 2506.21095): client-level federated datasets for fairness, tabular.

Our own observations (Pokec DPD near 0, Credit dominated by kNN edges) repeat Qian et al.'s main point and cannot be
claimed as new.

## What may still be open (not found in searches; full papers of Dong et al. not read)

1. Data vintage and attribute coding: no benchmark uses recent multi-year census data, and none deals with changes
   in how the sensitive attribute is coded (ACS race coding changed in 2020: white share 0.78 -> 0.67 in our
   sample).
2. Federated fair graph learning: no benchmark with natural clients (states, countries/languages) for graphs;
   FGL fairness papers use synthetic splits (Dirichlet, Louvain).

## Sources

- https://arxiv.org/abs/2403.06017
- https://github.com/XweiQ/Benchmark-GraphFairness
- https://arxiv.org/abs/2407.12112
- https://arxiv.org/abs/2510.18473
- https://arxiv.org/abs/2506.21095
