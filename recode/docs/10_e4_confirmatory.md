# Step 6 (E4): confirmatory test of two exploratory observations

Two observations from E2 and E3 were not covered by a pre-registered hypothesis. E4 tests them on fresh data and fresh
seeds, with hypotheses fixed here before any E4 run. E0-E3 results are not used to tune anything below.

## Fresh data and seeds

- Same pipeline as E3 (all 50 states and DC, folktables filters, race and Hispanic variables never inputs, ANC1P and
  ANC2P never inputs), tasks ACSIncome and ACSPublicCoverage.
- New sample: sample seed 1 (E0-E3 used 0), cap 20,000 per task, state and year.
- Training year 2019 (train split), evaluation year 2022 (E3 used 2023, E2 reported 2021 for its hypotheses).
- Seeds 3, 4, 5 (E0-E3 used 0, 1, 2). Bootstrap: 1,000 resamples of 2022 test persons (and of 2019 test persons where
  a change from 2019 is involved, resampled independently), seed 3 run only.
- Models: none_hgb and to_hgb exactly as in E2 (ThresholdOptimizer, demographic parity, fitted on a 20% validation
  part of the 2019 train split with D1; group read in the deployment year).
- Groups as E3: D1, D3, M (ANC1P or ANC2P in the MENA list), W29 = D3 and not M.

## Hypotheses (fixed before running)

H10 (MENA under-prediction, ACSPublicCoverage, none_hgb): the true-positive-rate gap
TPR(M) - TPR(W29) in 2022 is <= -0.10 (seed mean), negative in all seeds, with a bootstrap interval below 0, and M
has at least 1,000 test persons and at least 200 positive test persons in every seed.

H11 (post-processing moves another definition, ACSIncome, to_hgb): DPD_2022(D3) - DPD_2019(D3) has |seed mean| >= 0.02,
the same sign in all seeds and a bootstrap interval excluding 0; and its absolute value exceeds that of none_hgb by at
least 0.01 (seed means).

H12 (post-processing loses its fitted level, ACSPublicCoverage, to_hgb): E(2022) = DPD_2022(D1) - DPD_2019(D1) has seed
mean >= 0.015, positive in all seeds, with a bootstrap interval above 0.

Each hypothesis is reported as supported or not; the paper reports E2/E3 observations as confirmed only for the
hypotheses supported here.

## Also reported (information only)

TPR, FPR, predicted and observed positive rates for M, W29, D1 and D3 in both tasks; the same for ACSIncome under H10's
measure; group sizes.

## Clarifications fixed before the E4 grid

- H10 group counts (>= 1,000 persons and >= 200 positives in M) are counted on the 2022 test split, in every seed.
- H11: |seed mean of the to_hgb change| - |seed mean of the none_hgb change| >= 0.01.
- Bootstrap intervals come from the seed-3 run, with bootstrap random seed 0 as in E0-E3.
- A smoke run of none_hgb on ACSPublicCoverage (seed 3) was made during implementation to check the pipeline; its
  output is outside results/e4 and is not used.
