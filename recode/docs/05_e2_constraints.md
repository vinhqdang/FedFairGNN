# Step 4 (E2): do fairness constraints fitted under the old coding survive the new coding?

A model is made fair with respect to White alone (D1) on ACS 2019, i.e. under the old race coding, and then deployed
on 2021-2023, where D1 means something else. E2 measures how far the constrained model's measured gap moves away from
the level it was fitted to, and how much of that move is due to the recoding.

## Setting

- Data: as E1 (51 jurisdictions, cap 20,000 per task, state and year), tasks ACSIncome and ACSPublicCoverage (the two
  E0 tasks with a coding effect) plus every other task for which E1 H1 holds.
- Train on the 2019 train split; a 2019 validation split (20% of the 2019 train split, seed = run seed) is used only
  for the post-processing method. Seeds 0..2.
- Methods (fairlearn 0.15):
  - `none_lr`, `none_hgb`: unconstrained (as E0/E1).
  - `eg_lr`: ExponentiatedGradient(LogisticRegression, DemographicParity(difference_bound = 0.01)), sensitive feature
    D1 in 2019.
  - `rw_hgb`: reweighing (Kamiran and Calders: weight = P(group) P(label) / P(group, label), computed on the 2019 train
    split with D1) and HistGradientBoostingClassifier with those sample weights.
  - `to_hgb`: ThresholdOptimizer(constraints = "demographic_parity", prefit = True) on `none_hgb` scores, fitted on
    the 2019 validation split with D1; at test time the group used for the threshold is D1 as recorded in the test year
    (new coding from 2021), which is what a deployed system would read.
- Race and Hispanic-origin variables are never model inputs (sensitive features are passed only to fairlearn).

## Measurements

Per task, method, seed, year: AUC, accuracy, DPD under D1, D2, D3; Delta(y) as in E0 (D1 vs D3); constraint
excess E(y) = DPD_y(D1) - DPD_2019(D1); for seed 0 a bootstrap interval (1,000 resamples) of Delta(2021).

## Pre-registered hypotheses (fixed before running)

H4 (constraints break under recoding): for `eg_lr`, on at least 2 of the tasks, DPD_2021(D1) - DPD_2019(D1) has
|seed mean| >= 0.02 with the same sign in all seeds, and Delta(2021) has a bootstrap interval excluding 0.
H5 (the coding effect is not removed by constraints): for each constrained method, the pooled |Delta(2021)| (seed mean)
is at least half of the |Delta(2021)| of the unconstrained model of the same family, on at least 2 tasks.
H6 (post-processing is the most exposed): on at least 2 tasks, |E(2021)| of `to_hgb` is larger than that of
`rw_hgb` and of `eg_lr` (seed means).

Each hypothesis is reported as supported or not. If H4 and H5 both fail, the constraint part is dropped from the paper
and reported as a negative result.

## Clarifications fixed before running E2

- `eg_lr` wraps the full E0/E1 LR pipeline (one-hot plus scaling, refit inside each EG iteration), because fairlearn
  rejects the sparse one-hot matrix. Accuracy and DPD of `eg_lr` threshold its mixture probability at 0.5.
- `to_hgb` predictions are drawn once per run with random_state = seed; the bootstrap resamples those predictions.
- H5 is supported only if it holds for every one of the three constrained methods ("for each constrained method").
- H4 uses E(2021) for the size and sign condition and the Delta(2021) interval for the coding condition.
