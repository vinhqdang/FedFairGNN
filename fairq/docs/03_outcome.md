# Outcome of the premise experiment (E0)

252 runs: German, Bail, Credit, ACS 2022 (kNN-built graphs), Pokec-z, Pokec-n, Twitch (real edges); seeds 0..2;
q in {0, 0.3}; defences none, prune (p = 0.3), repair, median, trimmed_mean, multikrum.
Full table and decision rule: `results/summary/premise_all.txt`.

Decision at q = 0.3: no dataset has a defence that meets both conditions. The premise fails and the project
stops here.

What was observed:
- The mechanism exists on some graphs: on Credit (prune D = 3.3, repair D = 5.3) and Twitch (prune D = 1.31,
  repair D = 1.48; minority nodes lose 29.9% of clean edges versus 24.8% for majority nodes; repair weights
  correlate negatively with the minority share of a client, rho = -0.37).
- It does not translate into a larger DPD: the largest consistent increase is +0.017 (median, Credit) and
  +0.006 (prune, Twitch), both below the 0.02 threshold.
- Pokec-z/n show no mechanism (D < 1) and a near-zero baseline DPD (about 0.004) in this federated setting.

The defences are our own GNNGuard-style and FedSDR-style approximations, not the original implementations.
