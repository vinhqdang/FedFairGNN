"""ACS PUMS samples for the premise experiment (E0).

For each (year, state) the person file is downloaded alone, each task's filter and label are
taken from its folktables definition, at most SAMPLE_CAP persons are sampled, and the task
features plus the race and ethnicity columns used for group definitions are written to
root/processed. The raw file is deleted once its pair is done.

Usage: python -m src.data --root data
"""
import argparse
import os
from pathlib import Path

import folktables
import numpy as np

YEARS = (2019, 2021, 2022, 2023)
STATES = ("CA", "TX", "FL", "NY", "PA", "IL", "OH", "GA", "NC", "MI")
TASKS = ("ACSIncome", "ACSEmployment", "ACSPublicCoverage")
STATE_CODES = {
    "CA": "06", "TX": "48", "FL": "12", "NY": "36", "PA": "42",
    "IL": "17", "OH": "39", "GA": "13", "NC": "37", "MI": "26",
}
GROUP_COLUMNS = ("RAC1P", "RACWHT", "RACBLK", "HISP")
RACE_ETHNICITY = ("RAC1P", "RACAIAN", "RACASN", "RACBLK", "RACNH", "RACPI", "RACSOR", "RACWHT", "HISP")
LABEL = "label"
SAMPLE_CAP = 50000
SAMPLE_SEED = 0


def task_problem(task):
    return getattr(folktables, task)


def processed_path(root, task, year, state):
    return Path(root) / "processed" / f"{task}_{year}_{state}.csv"


def raw_path(root, year, state):
    return Path(root) / "raw" / str(year) / "1-Year" / f"psam_p{STATE_CODES[state]}.csv"


def normalise_columns(df):
    """Use the column names of the folktables definitions. RELSHIPP became RELP and STATE became ST
    (state FIPS code) in the 2019 and 2023 person files."""
    renames = {}
    if "RELSHIPP" in df.columns and "RELP" not in df.columns:
        renames["RELSHIPP"] = "RELP"
    if "STATE" in df.columns and "ST" not in df.columns:
        renames["STATE"] = "ST"
    return df.rename(columns=renames)


def task_frame(df, task):
    """Apply the folktables filter for ``task`` and keep its features, group columns and label."""
    problem = task_problem(task)
    sub = problem._preprocess(df)
    features = list(problem.features)
    keep = features + [c for c in GROUP_COLUMNS if c not in features]
    out = sub[keep].copy()
    out[LABEL] = problem.target_transform(sub[problem.target]).astype(int).to_numpy()
    return out.reset_index(drop=True)


def sample_rows(df, cap=SAMPLE_CAP, seed=SAMPLE_SEED):
    if len(df) <= cap:
        return df.reset_index(drop=True)
    idx = np.sort(np.random.RandomState(seed).choice(len(df), size=cap, replace=False))
    return df.iloc[idx].reset_index(drop=True)


def write_csv_atomic(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def download_state(root, year, state):
    from folktables import ACSDataSource

    src = ACSDataSource(survey_year=str(year), horizon="1-Year", survey="person",
                        root_dir=str(Path(root) / "raw"))
    return src.get_data(states=[state], download=True)


def prepare(root):
    """Build every missing processed file; returns the number of processed files present afterwards."""
    root = Path(root)
    (root / "processed").mkdir(parents=True, exist_ok=True)
    for year in YEARS:
        for state in STATES:
            missing = [t for t in TASKS if not processed_path(root, t, year, state).exists()]
            if not missing:
                continue
            df = normalise_columns(download_state(root, year, state))
            print(f"[data] {year} {state}: {len(df)} raw rows, building {', '.join(missing)}", flush=True)
            for task in missing:
                out = sample_rows(task_frame(df, task))
                write_csv_atomic(out, processed_path(root, task, year, state))
                print(f"[data]   {task}: {len(out)} rows", flush=True)
            del df
            raw = raw_path(root, year, state)
            if raw.exists():
                raw.unlink()
    return len(list((root / "processed").glob("*.csv")))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    args = ap.parse_args(argv)
    n = prepare(args.root)
    print(f"processed files: {n}", flush=True)


if __name__ == "__main__":
    main()
