# Outcome of E2 (constraints under recoding)

30 runs: ACSIncome, ACSPublicCoverage x 5 methods x seeds 0..2; national data; trained on ACS 2019.
Full output: `results/summary/e2.txt`.

Pre-registered hypotheses: H4 NOT SUPPORTED, H5 NOT SUPPORTED, H6 NOT SUPPORTED. By the rule fixed in
05_e2_constraints.md, the constraint part is reported as a negative result.

What failed and by how much:
- H4: ACSIncome passes (eg_lr fitted to DPD 0.013 on 2019 measures 0.043 in 2021, E = +0.030, coding effect +0.033,
  CI [+0.031, +0.037]); ACSPublicCoverage fails (E = -0.012, CI of Delta includes 0). 1 of 2 tasks.
- H5: rw_hgb and to_hgb keep at least half of the coding effect on both tasks; eg_lr on ACSPublicCoverage keeps
  0.0082 against a threshold of 0.0083 (half of 0.0165), so H5 misses by a hair. Required all three methods.
- H6: post-processing is not the most exposed on ACSIncome (E = +0.001): because ThresholdOptimizer reads the group
  in the test year, it re-equalises the new D1 groups by construction.

Observations not covered by a pre-registered hypothesis (exploratory, to be confirmed before any claim):
- On ACSIncome the constrained eg_lr model loses its fitted level more than unconstrained models do (relative
  increase from 0.013 to 0.043), and its coding effect is larger (+0.033 vs +0.022).
- ThresholdOptimizer keeps DPD under the new D1 near zero on ACSIncome, but its DPD for non-Hispanic White alone
  falls from 0.055 to 0.022; on ACSPublicCoverage its D1 gap grows from 0.001 to 0.021.
