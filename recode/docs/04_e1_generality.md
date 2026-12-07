# Step 3 (E1): how general is the coding effect?

E0 found a coding effect of +0.033 (ACSIncome) and -0.031 (ACSPublicCoverage) on 10 large states. E1 asks whether the
effect holds across all states and across the other folktables tasks, and whether its size follows the share of
Hispanic residents (the group the 2020 recoding acted on).

## Changes from E0 (everything else as in 02_premise_experiment.md, including the clarifications)

- States: all 50 states and DC (folktables state list including PR is not used; PR is excluded).
- Tasks: ACSIncome, ACSEmployment, ACSPublicCoverage, ACSTravelTime, ACSMobility, ACSIncomePovertyRatio,
  ACSHealthInsurance (7 tasks). Race and Hispanic-origin variables are removed from the inputs of every task,
  including the RAC* indicator columns of ACSHealthInsurance.
- Per (task, state, year): at most 20,000 persons (sample seed 0). Models trained on the pooled 2019 train split of all
  states. Models hgb and lr, seeds 0..2.
- Bootstrap (seed 0 only, 1,000 resamples) for the pooled Delta(2021) of each task, and per state for Delta(2021).
- Results in results/e1; E0 results are kept as they are.

## Measurements

Per task, model, seed: everything E0 reports, pooled over all states. Per state (pooled test split of that state):
DPD for D1 and D3 in 2019 and 2021-2023, Delta(y), share of Hispanic respondents, share of D1 among Hispanic
respondents in 2019 and 2021.

## Pre-registered expectations (fixed before running; hgb, D1 vs D3)

H1 (generality across tasks): on at least 4 of the 7 tasks, the pooled Delta(2021) has |seed mean| >= 0.02, the same
sign in all seeds, and a bootstrap interval excluding 0.
H2 (replication): ACSIncome Delta(2021) > 0 and ACSPublicCoverage Delta(2021) < 0, each with |seed mean| >= 0.02.
H3 (mechanism): across the 51 states, the Spearman correlation between the Hispanic share of the state (2019 test
split) and |Delta(2021)| is at least 0.3 on at least 2 of the tasks for which H1 holds. States whose D1 or D3 group
has fewer than 100 test persons in either year are excluded from H3 for that task.

Each hypothesis is reported as supported or not; none of them stops the project, because E0 already passed. A failure
of H2 would mean E0 does not replicate at national scale and would be reported as such before going further.

## Notes fixed before the full E1 grid

- ACSTravelTime uses PUMA and POWPUMA; from the 2022 files these are 2020-based PUMA codes, so the same code can mean a
  different area. H1 and H3 use Delta(2021) only, which is not affected; 2022-2023 values of ACSTravelTime are
  reported with this caveat.
- JWTR is read from JWTRNS (same codes); DC is downloaded directly from the Census site because folktables rejects it.
- H3 excludes a state if any seed has fewer than 100 test persons in D1 or D3 in 2019 or 2021.
