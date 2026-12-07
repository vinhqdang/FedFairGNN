# Step 2: premise experiment (E0)

Question: do defences used in federated graph learning against structural corruption raise the group-fairness gap,
and if so, is it because they remove inter-group edges or exclude minority-heavy clients?
No new method is involved. If the answer is no, the project stops here.

## Setting

- Datasets: German, Bail, Credit (CPU), then Pokec-z, Pokec-n, NBA. Loaders and partition copied from
  `clamp_rt/src/data/{datasets.py,partition.py}`; metrics from `clamp_rt/src/utils/metrics.py`.
- K = 10 clients, Dirichlet(alpha=0.3) partition over labels (existing `partition_graph`), induced subgraphs.
- Model: 2-layer GCN, hidden 64, dropout 0.5, sigmoid output, BCE loss. No fairness regulariser in the main grid
  (fairness term off), so any DPD change comes from the defence.
- FedAvg weights proportional to training-node counts, R = 100 rounds, 5 local full-batch Adam steps per round (lr 0.01,
  weight decay 5e-4, fresh optimiser each round), seeds 0..4 (pilot: 0..2). The final model is the one at the last round (no model selection on
  test).

## Corruption (data-level, at honest clients)

A fraction q of clients is corrupted (q in {0, 0.3}); corruption is applied once before training to the client's local
graph, and recorded so that clean and injected edges can be told apart.

- `inject`: add r * |E_k| random undirected edges between uniformly chosen node pairs of the client (r in {0.5}).
- `inject_inter` (stress case): injected edges only between nodes of different sensitive groups. Used only as a
  sanity check of the measurement, not as a main condition.

## Defences (none uses the sensitive attribute)

1. `none`: FedAvg on the (possibly corrupted) graphs.
2. `prune` (GNNGuard-style, client-side): each round, before local training, compute embeddings of the current global
   model's first layer on the client graph; remove the fraction p of edges with the lowest cosine similarity
   (p in {0.1, 0.3}); train on the pruned graph. Evaluation uses the same pruning on the evaluation graph of each client.
3. `repair` (FedSDR-style, client-side plus server weighting): (a) client score s_k = tr(H^T L H) / tr(H^T H) with H the
   global model's first-layer embeddings and L the unnormalised Laplacian of the client graph; server weight
   w_k proportional to n_k * exp(-(s_k - median(s)) / MAD(s)) clipped to [0, 1] x n_k; (b) the client prunes edges with
   cosine below its 10th percentile and adds, for each node, the edge to its most similar non-neighbour if that cosine
   exceeds the 90th percentile of edge cosines. This is an approximation written from the paper's abstract; it must be
   called "FedSDR-style" and never "FedSDR".
4. Client-level robust aggregation on the corrupted graphs: `median` (coordinate-wise), `trimmed_mean` (beta = 0.1),
   `multikrum` (f = 3, m = K - f).

## Measurements per run (written to one JSON file)

Model metrics on the global test nodes (each client evaluates its own test nodes on its own graph, after its defence;
predictions are pooled):
- AUC, accuracy, DPD (|P(yhat=1|s=0) - P(yhat=1|s=1)| at threshold 0.5), EO, accuracy per group, AUC per group.

Edge statistics (for `prune` and `repair`, averaged over the last 10 rounds and over clients):
- base inter-group rate of the clean edges, b_clean;
- inter-group rate among removed clean edges, r_clean; disproportion ratio D = r_clean / b_clean (D > 1 means
  inter-group clean edges are removed more than their share);
- precision and recall of removal with respect to injected edges;
- fraction of clean edges lost per node, averaged separately for minority and majority nodes (minority = the smaller
  sensitive group in the whole graph);
- for `repair`, inter-group rate among added edges.

Client statistics (for `repair`, `median`, `trimmed_mean`, `multikrum`):
- per client: minority share of its nodes, corrupted flag, aggregation weight (repair), times selected (multikrum),
  mean distance of its update to the aggregate (median, trimmed mean);
- Spearman correlation between minority share and weight or selection, computed over clean clients only.

## Grid

datasets x seeds x {q=0 with every defence, q=0.3 with every defence}.
Pilot: German, Bail, Credit, seeds 0..2, p = 0.3 only: 3 x 3 x 2 x 6 = 108 runs on CPU.

## Decision rule (fixed before running)

The premise holds if, on at least two datasets, some defence satisfies both
1. DPD(defence) - DPD(none) >= 0.02 at the same q, with the paired difference over seeds positive in every seed, and
2. a mechanism signal: D >= 1.2 for edge defences; Spearman(minority share, weight or selection) <= -0.3 for
   `repair` weights and `multikrum`; Spearman(minority share, distance of the update to the aggregate) >= +0.3 for
   `median` and `trimmed_mean` (no explicit weight exists, so being far from the aggregate stands for being down-weighted).
   Spearman values are computed over clean clients and averaged over seeds; the rule is applied at q = 0.3.

Otherwise the premise fails, and we report that and stop or change direction. Results are reported whichever way they
come out.
