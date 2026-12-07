# Outcome of the premise experiment (E0)

12 runs (gcn, mlp) x (fed, central) x seeds 0..2; trained on ACS 2014, evaluated on 2015-2019 and 2021-2023.
Full table: `results/summary/e0.txt`.

Decision (primary cell gcn/race): PREMISE FAILS.
- Condition 1 fails: the largest pooled drift of the federated GCN is -0.016 (2015) and is not of the same sign in
  all seeds; DPD(2014) is about 0.098.
- Condition 2 fails: federated and central models drift almost identically (mean |d| difference +0.0003);
  across-state spread in 2023 is 1.10 times that of central training (threshold 1.5), with 2 of 10 states at
  |d| >= 0.05 (threshold 3).
- Secondary cells: drift by sex reaches -0.03 to -0.04 in 2021-2023 (the gap shrinks), again the same for fed and
  central. No cell satisfies condition 2.

Reading: in line with Ding et al. (2021), the fairness gap is stable over years, and federation adds nothing to
its drift on this data. The project stops here.
