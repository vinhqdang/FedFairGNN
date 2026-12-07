# Outcome of the premise experiment (E0)

18 runs: ACSIncome, ACSEmployment, ACSPublicCoverage x (hgb, lr) x seeds 0..2; trained on ACS 2019, evaluated on
2019 and 2021-2023, 10 states. Full output: `results/summary/e0.txt`.

Sanity check passed: share of White alone (RAC1P == 1) among Hispanic respondents falls from about 0.67 (2019) to
about 0.17 (2021) in all three tasks, matching the demographic literature on the 2020 recoding.

Decision (hgb, D1 vs D3): PREMISE HOLDS (2 of 3 tasks; lr gives the same verdict).
- ACSIncome: coding effect Delta(2021) = +0.033 (95% CI [+0.029, +0.036]); DPD for White alone rises from 0.118 to
  0.140 while DPD for non-Hispanic White alone falls from 0.161 to 0.150.
- ACSPublicCoverage: Delta(2021) = -0.031 (CI [-0.035, -0.028]); DPD for White alone drops from 0.047 to 0.017
  (about two thirds of the gap disappears) while the non-Hispanic White gap stays at about 0.01.
- ACSEmployment: no effect for hgb (|Delta| <= 0.006); baseline DPD is small (0.007).
- The effect is stable over 2021-2023, smaller for "White alone or in combination" (D2), and absent or small for the
  Black definitions, consistent with the recoding acting mainly on Hispanic respondents.

Caveat: the difference in differences treats the trend of non-Hispanic White alone as the counterfactual trend; real
changes specific to Hispanic respondents between 2019 and 2021 cannot be fully separated from the coding change.
