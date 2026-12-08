# Outcome of E4 (confirmatory)

12 runs: ACSIncome, ACSPublicCoverage x (none_hgb, to_hgb) x seeds 3..5; fresh sample (sample seed 1); trained on
2019, evaluated on 2022. Full output: `results/summary/e4.txt`.

All three pre-registered hypotheses are SUPPORTED:
- H10 (MENA under-prediction, ACSPublicCoverage, none_hgb): TPR(M) - TPR(W29) = -0.289 (CI [-0.317, -0.243]);
  M has at least 1,302 test persons and 486 positives in every seed. In 2019 the gap is -0.272.
- H11 (post-processing moves another definition, ACSIncome, to_hgb): DPD change of non-Hispanic White alone
  2019 -> 2022 = -0.039 (CI [-0.046, -0.032]) against -0.015 for the unconstrained model.
- H12 (post-processing loses its fitted level, ACSPublicCoverage, to_hgb): DPD for White alone goes from 0.006 (2019)
  to 0.027 (2022); E(2022) = +0.021 (CI [+0.012, +0.023]).

Consequence for the paper: the E2 observation on ThresholdOptimizer and the E3 observation on MENA under-prediction
are reported as confirmed on fresh data and seeds.
Information only: on ACSIncome the MENA TPR gap is positive (+0.073 unconstrained).
