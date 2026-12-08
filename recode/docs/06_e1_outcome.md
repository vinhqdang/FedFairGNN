# Outcome of E1 (generality)

42 runs: 7 tasks x (hgb, lr) x seeds 0..2; 50 states and DC; trained on ACS 2019. Full output:
`results/summary/e1.txt`.

Pre-registered hypotheses (hgb, D1 vs D3):
- H1 (at least 4 of 7 tasks): NOT SUPPORTED. The per-task condition holds on 2 tasks: ACSIncome (Delta(2021) =
  +0.022, CI [+0.018, +0.024]) and ACSPublicCoverage (-0.021, CI [-0.023, -0.018]). ACSIncomePovertyRatio has
  +0.011 (CI excludes 0, below the 0.02 size threshold). The other four tasks have |Delta| <= 0.006, but their race
  DPD is itself small (ACSEmployment, ACSMobility, ACSHealthInsurance below about 0.02).
- H2 (replication of E0 at national scale): SUPPORTED, with smaller magnitudes than on the 10 large states
  (+0.022 vs +0.033; -0.021 vs -0.031).
- H3 (state Hispanic share vs |Delta|): NOT SUPPORTED as pre-registered: rho = +0.56 for ACSIncome, +0.26 for
  ACSPublicCoverage (threshold 0.3 on 2 tasks).
- Per-state bootstrap intervals exclude 0 in 20 of 51 states (ACSIncome) and 17 of 51 (ACSPublicCoverage).

Relative size: national DPD for White alone in ACSPublicCoverage goes from 0.040 (2019) to 0.019 (2021) while the
non-Hispanic White gap stays at 0.016; in ACSIncome the coding effect is about 17% of the 2019 gap.

Reading: the coding effect is real and replicates, but it is task-specific rather than general: it appears where the
race gap of the model is sizeable and Hispanic respondents differ from non-Hispanic White respondents on the outcome.
E2 uses ACSIncome and ACSPublicCoverage (the only tasks meeting the per-task condition).
