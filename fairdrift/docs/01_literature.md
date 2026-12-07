# Step 1: literature check (December 2026)

Working name: FairDrift (group fairness of federated (graph) learning under temporal distribution shift).
Question: when client data shift over the years, how does the group-fairness gap of a federated model change, and
does it drift more than a centrally trained model? Claims below are from abstracts or snippets unless stated.

## Closest prior work

| Work | Setting | What it shows | Consequence for us |
|---|---|---|---|
| Ding et al., "Retiring Adult" (NeurIPS 2021) | Centralized, ACS 2014-2018, all states | Fairness criteria and interventions are much more stable under temporal shift than under geographic shift; accuracy drops in later years | Main risk: DPD may barely drift over years. Must be measured, not assumed |
| Salazar et al., "Unveiling Group-Specific Distributed Concept Drift" / FairFedDrift (arXiv 2402.07586) | Federated, non-graph | Formalizes group-specific concept drift across clients at different times; multi-model method with local drift detection and clustering | The federated fairness-under-drift problem is already named and has a method (drift injected, not natural) |
| FABLE (Expert Syst. Appl. 2026) | Federated, non-graph | Fairness-aware branching of the global model under events and concept drift | Second method for the same problem |
| "Chasing Fairness Under Distribution Shift" (NeurIPS 2023) | Centralized | Robust fairness regulariser, evaluated on ACS train 2016 / test 2018 | Temporal ACS is an accepted test bed |
| Butnaru and Crisan, fairness-drift benchmark (AICCSA 2026) | Centralized, California ACS 2014-2018 | Maintenance actions do not monotonically improve fairness | Centralized only |
| Fairness in Continual Federated Learning (UW thesis) | Federated continual | Delta-accuracy and delta-forgetting fairness matrices | Not graph, thesis |
| FCGL, Federated Continual Graph Learning (arXiv 2411.18919) | Federated graph, evolving local graphs | Framework for continual FGL | No fairness metric |
| BoostFGL (arXiv 2601.16496), FairFGL (TNNLS 2026) | Federated graph, static | Fairness for disadvantaged node groups | Static, no temporal shift |
| FeDa4Fair (arXiv 2506.21095) | Federated datasets, static | Client-level fairness benchmark; clients differ in unfairness | Possible data source |

## What is and is not open

Already done (cannot be claimed as new):
- fairness under temporal shift in centralized learning, including on ACS;
- fairness under concept drift in non-graph federated learning (FairFedDrift, FABLE), mostly with injected drift.

Not found: a study of group fairness of federated *graph* learning under natural temporal shift, and a measurement
of whether federation (aggregation across clients that drift differently) makes fairness drift worse than central
training on real multi-year data.

## Risks

1. Retiring Adult already reports that DPD is stable across years on ACS. If our measurement agrees, the premise fails.
2. Graph data with a sensitive attribute and several real time snapshots are rare. ACS graphs would be kNN-built,
   which the previous project showed behave differently from real-edge graphs.
3. Novelty margin is narrow: "graph" plus "natural drift" on top of FairFedDrift/FABLE.

## Consequence

Run a cheap premise test (E0) before any method: ACS 2014-2023 (no 2020 1-year release), 10 states as clients,
train on early years, evaluate on each later year; compare federated versus central training; tabular MLP and
kNN-graph GCN. Decision rule fixed in `02_premise_experiment.md` before running.

## Sources

- https://arxiv.org/abs/2108.04884 (Retiring Adult)
- https://arxiv.org/abs/2402.07586 (FairFedDrift)
- https://www.sciencedirect.com/science/article/abs/pii/S0957417426001521 (FABLE)
- https://arxiv.org/abs/2303.03300 (Chasing Fairness Under Distribution Shift)
- https://github.com/ClaudiuBu/benchmark-fairness-folktables
- https://digital.lib.washington.edu/researchworks/bitstreams/1dc3ff86-24d3-43d2-9c7a-cc845e2676a3/download
- https://arxiv.org/abs/2411.18919 (FCGL)
- https://arxiv.org/html/2601.16496 (BoostFGL)
- https://arxiv.org/abs/2506.21095 (FeDa4Fair)
- https://arxiv.org/abs/2504.21296 (fairness in augmented graph learning survey)
