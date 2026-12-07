# Step 2: premise experiment (E0)

Question: under natural year-to-year shift, does the group-fairness gap (DPD) of a federated model drift, and does it
drift more than (or more unevenly across clients than) a centrally trained model? No new method is involved.
If the answer is no, the project stops here.

## Data

- folktables ACSIncome (label PINCP > 50,000), ACS PUMS 1-year person data, years 2014-2019 and 2021-2023
  (2020 has no standard 1-year release). Same 10 states as before: CA TX FL NY PA IL OH GA NC MI.
- Filters: AGEP > 16, PINCP > 100 (ACSIncome uses >= 100; the difference is people with exactly 100 USD), WKHP > 0,
  PWGTP >= 1.
- Per (state, year): fixed random sample of 3000 persons (sample seed 0); 60/20/20 train/val/test split (split seed =
  run seed). Raw files are deleted after sampling.
- Inputs: AGEP, COW, SCHL, MAR, POBP, WKHP (as in ACSIncome, minus four columns). RELP is dropped because it became
  RELSHIPP with a different code list in 2019, and OCCP is dropped because occupation codes were revised in 2018; keeping
  either would create artificial drift from recoding. SEX and RAC1P are not inputs. The label threshold stays nominal
  (50,000 USD), so inflation is part of the natural shift.
- Sensitive attributes: race (RAC1P == 1 white vs other, primary) and sex (SEX, secondary). Neither is a model input.
- Feature standardisation uses statistics of the 2014 training data only.

## Models and training

- `mlp`: 2-layer MLP, hidden 64, dropout 0.5.
- `gcn`: 2-layer GCN, hidden 64, dropout 0.5, on a kNN graph (k = 10, cosine, standardised features) built within each
  (state, year).
- Training data: year 2014 only (train split). Two modes:
  - `fed`: K = 10 clients (one per state), FedAvg weighted by train-node counts, R = 100 rounds, 5 local full-batch
    Adam steps (lr 0.01, wd 5e-4, fresh optimiser each round).
  - `central`: one model on the pooled 2014 data (for gcn, the union of the 10 state graphs), 500 full-batch Adam
    steps with the same optimiser settings.
- No fairness regulariser. Final model = last round/step. Seeds 0..2.

## Measurements

For each trained model and each test year y in {2014, ..., 2023} \ {2020}, on the test split of every state:
- pooled AUC, accuracy, DPD, EO (threshold 0.5) for race and sex;
- per-state DPD and accuracy.
Drift: d(y) = DPD(y) - DPD(2014), for the pooled population and per state.

## Decision rule (fixed before running; primary cell = gcn, race)

The premise holds if both:
1. Drift exists: for the `fed` model, some year y has |mean over seeds of d(y)| >= 0.02 with the same sign in all
   three seeds.
2. Federation matters: either
   a. mean over years of |d_fed(y)| - |d_central(y)| >= 0.01, positive in every seed; or
   b. heterogeneity across clients: in the latest year (2023), at least 3 of 10 states have
      |per-state d_fed(2023)| >= 0.05 with the same sign in all seeds, and the across-state standard deviation of
      d_fed(2023) is at least 1.5 times that of d_central(2023) (mean over seeds).

Race-coding safeguard (added after checking the processed data, before any training run): the share of RAC1P == 1
drops from about 0.78 (2014-2019) to about 0.67 (2021-2023) because the race question and coding changed with the 2020
Census, not because the population changed. If condition 1 for gcn/race is met only in years 2021-2023, it counts only
if condition 1 is also met for gcn/sex in some year; otherwise the race drift is treated as a measurement artefact and
condition 1 fails. Sex coding did not change. Note also that the positive rate rises from 0.30 (2014) to 0.46 (2023)
because the 50,000 USD threshold is nominal.

Reading of 2a and 2b (fixed before running): in 2a, |d| is taken per seed, averaged over years, and the fed minus
central difference must be positive in each seed; in 2b, the across-state standard deviation is computed per seed and
then averaged over seeds.

The same rule is reported for mlp/race and for sex, but only the primary cell decides. Results are reported whichever
way they come out.
