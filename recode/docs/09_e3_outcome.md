# Outcome of E3 (2029 coding, MENA)

9 runs: ACSIncome, ACSPublicCoverage, ACSIncomePovertyRatio x hgb x seeds 0..2; national data; trained on ACS 2019,
evaluated on 2023. Full output: `results/summary/e3.txt`.

Pre-registered hypotheses:
- H7 (the 2029 coding moves the White gap by >= 0.02): NOT SUPPORTED. C29 in 2023 is +0.004 (ACSIncome), -0.006
  (ACSPublicCoverage), +0.004 (ACSIncomePovertyRatio). On 2019 data the same shift would have been +0.024, -0.027 and
  +0.013: most of the Hispanic part of the change already happened with the 2020 recoding.
- H8 (the current coding hides a MENA gap of >= 0.05): SUPPORTED on 2 of 3 tasks.
  - ACSIncome: G = +0.074 (CI [+0.053, +0.103]); about 1,500 MENA test persons, 0.6% of the sample.
  - ACSPublicCoverage: G = -0.092 (CI [-0.108, -0.072]); about 1,250 MENA test persons.
  - ACSIncomePovertyRatio: G = -0.016, CI includes 0.
- H9 (MENA part of the White gap change >= 0.005): NOT SUPPORTED; -0.0049 (ACSIncome, CI [-0.0055, -0.0040]),
  -0.0024 and -0.0022. MENA persons are under 1% of current White alone, so removing them barely moves the White gap.

Observation outside the pre-registered hypotheses (exploratory): on ACSPublicCoverage the model predicts coverage for
10.7% of MENA persons against an observed rate of 35.7%, while for W29 it predicts 19.8% against 31.5%. The MENA
group is both under-predicted and invisible in a White-versus-rest audit under the current coding.
Sensitivity: with Armenian and Turkish added (M+), G = +0.084 (ACSIncome), -0.092 (ACSPublicCoverage).
