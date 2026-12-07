# Step 2: premise experiment (E0)

Question: for a fixed model trained on ACS 2019 (old race coding), how much does the measured racial DPD change in
2021-2023 because of the 2020 race recoding, as opposed to real change? If the coding effect is small, the project
stops here.

## Data

- folktables tasks ACSIncome, ACSEmployment, ACSPublicCoverage; ACS PUMS 1-year person files for 2019, 2021, 2022,
  2023 (2020 has no standard 1-year release). States: CA TX FL NY PA IL OH GA NC MI.
- Task filters and labels as defined by folktables. RELSHIPP is renamed RELP where needed (2019 onward use the same
  RELSHIPP code list, so train and test years are consistent).
- Inputs: the folktables feature list of each task minus every race and ethnicity variable (RAC1P and anything
  derived from race or Hispanic origin). SEX stays an input where the task has it.
- Kept for group definitions only: RAC1P, RACWHT, RACBLK, HISP.
- Per (task, state, year): fixed random sample of at most 50,000 persons (sample seed 0). Split 70/30 train/test
  with split seed = run seed. Only the 2019 train split is used for training.

## Group definitions (all computed on the same people)

- D1 White alone: RAC1P == 1.
- D2 White alone or in combination: RACWHT == 1.
- D3 non-Hispanic White alone: RAC1P == 1 and HISP == 1.
- Secondary: B1 Black alone (RAC1P == 2) and B2 Black alone or in combination (RACBLK == 1), each against the rest.
DPD_y(D) = |P(yhat = 1 | in D) - P(yhat = 1 | not in D)| on the pooled test split of year y, threshold 0.5.

## Models

- `hgb` (primary): sklearn HistGradientBoostingClassifier, default settings, random_state = seed.
- `lr`: logistic regression on one-hot categorical and standardised numeric features (folktables categorical columns
  one-hot, statistics from the 2019 train split).
- Seeds 0, 1, 2. No fairness constraint.

## Measurements

For each task, model, seed and y in {2019, 2021, 2022, 2023}:
- AUC, accuracy, positive rate; group shares; DPD_y(D1), DPD_y(D2), DPD_y(D3), DPD_y(B1), DPD_y(B2);
- coding effect (difference in differences, D3 as the reference least affected by the recoding of Hispanic
  respondents): Delta(y) = [DPD_y(D1) - DPD_2019(D1)] - [DPD_y(D3) - DPD_2019(D3)];
- definition spread: S_y = max over {D1, D2, D3} of DPD_y - min over {D1, D2, D3} of DPD_y, and S_y - S_2019;
- a 95% bootstrap interval (1,000 resamples of test persons within year, seed 0 run only) for Delta(2021).

## Decision rule (fixed before running)

Primary model hgb. The premise holds if, on at least 2 of the 3 tasks, both:
1. some y in {2021, 2022, 2023} has |mean over seeds of Delta(y)| >= 0.02 with the same sign in all seeds, and
2. the bootstrap interval of Delta(2021) excludes 0.

Reported for lr and for the Black definitions as well, but only hgb with D1 vs D3 decides. As a sanity check, the
share of D1 among Hispanic respondents must fall sharply from 2019 to 2021 (as in Starr and Pao); if it does not, the
data pipeline is wrong and no conclusion is drawn.

## Clarifications fixed before the full grid (after implementation and one smoke run)

- ANC (ancestry) and POBP (place of birth) stay as inputs, as in the folktables tasks: they are not race or Hispanic
  origin codes, and deployed models built on folktables use them. ST stays an input for ACSPublicCoverage.
- ACSEmployment uses the folktables 0.0.12 definition as installed (no age filter).
- Models are unweighted (PWGTP not used); missing values are filled with -1, as in folktables.
- Sanity check: the share of D1 among Hispanic respondents must fall by at least 25% (relative) from 2019 to 2021;
  otherwise the summary prints PREMISE NOT ASSESSED.
- The 2023 person files name the state column STATE; it is renamed ST.
