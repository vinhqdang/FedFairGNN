# Step 7 (E5): robustness checks requested by the internal review

Two analyses, specified before any E5 run. Neither changes earlier results; both are reported whichever way they come
out.

## E5a: survey weights

Question: does the coding effect of E1 hold when the analysis represents the population rather than the capped,
unweighted sample?

- Data: as E1 (all 50 states and DC, folktables filters, sample seed 0, cap 20,000 per task, state and year), tasks
  ACSIncome and ACSPublicCoverage, years 2019 and 2021, with the person weight PWGTP kept (never an input). For each
  (task, state, year) the number of persons passing the task filter, N_f, is recorded, and each sampled person gets the
  population weight w = PWGTP x N_f / n, where n is the number sampled (n = N_f when the state is below the cap).
- Model: hgb as E1, trained on the pooled 2019 train split with sample_weight = w. Seeds 0..2.
- Metric: weighted DPD (weighted positive-prediction rates); Delta(2021) as E0 (D1 vs D3); bootstrap 1,000 resamples
  of 2019 and 2021 test persons (seed 0 run), weights carried with the resampled persons.

H13 (weighted replication): for both tasks, the weighted Delta(2021) has the same sign as in E1, |seed mean| >= 0.015,
the same sign in all seeds, and a bootstrap interval excluding 0.

## E5b: is the MENA gap a MENA effect or an immigrant effect?

Question: the E4 TPR gap for MENA persons on ACSPublicCoverage could reflect that most of them are foreign-born.

- Data and models: exactly the E4 runs (sample seed 1, seeds 3..5, none_hgb, 2022 test data); predictions are
  recomputed by re-running the E4 configuration, not changed.
- Groups: NATIVITY == 2 marks foreign-born. FB_W29 = W29 and foreign-born (foreign-born non-Hispanic White alone
  without MENA ancestry). M_FB = M and foreign-born; M_US = M and NATIVITY == 1.

H14 (beyond nativity): TPR(M_FB) - TPR(FB_W29) on ACSPublicCoverage 2022 is <= -0.10 (seed mean), negative in all
seeds, with a bootstrap interval (seed 3 run, 1,000 resamples) below 0; M_FB and FB_W29 each have at least 150
positive test persons in every seed.

Reported, not tested: TPR(M_US) - TPR(W29 and US-born); the same comparisons for ACSIncome; group sizes and observed
positive rates.

## Clarifications fixed before the E5a grid

- The ACSIncome nativity comparison (reported, not tested) is dropped: the folktables ACSIncome task has no NATIVITY
  variable, so it is absent from the E4 data. H14 concerns ACSPublicCoverage only and is unaffected.
- The three E5b ACSPublicCoverage runs were executed during implementation to check that they reproduce E4 exactly
  (TPR(M) and TPR(W29) identical); their configuration is the specified one, and they are used as the E5b results.
- n in the weight formula is the number of persons in the processed (task, state, year) file, i.e. min(N_f, 20,000).
