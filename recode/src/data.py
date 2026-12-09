"""ACS PUMS samples for the premise experiment (E0) and its generality check (E1).

For each (year, state) the person file is downloaded alone, each task's filter and label are taken from its
folktables definition, at most exp.sample_cap persons are sampled, and the task features plus the race and
ethnicity columns used for group definitions are written to root/<exp.processed_dir>. The raw file is deleted
once its pair is done. Features absent from a file are filled with -1 and listed in manifest.csv.

Usage: python -m src.data --root data --exp e0
"""
import argparse
import csv
import io
import os
from pathlib import Path

import folktables
import numpy as np
import pandas as pd

from src.experiments import E0, GROUP_COLUMNS, LABEL, SAMPLE_SEED, STATE_CODES, get_experiment

STATES = E0.states
TASKS = E0.tasks
FILTERED_COUNT = "N_f"
SAMPLE_CAP = E0.sample_cap
RACE_ETHNICITY = ("RAC1P", "RACAIAN", "RACASN", "RACBLK", "RACNH", "RACPI", "RACSOR", "RACWHT", "HISP")
PUMS_DTYPES = {"PINCP": np.float64, "RT": str, "SOCP": str, "SERIALNO": str, "NAICSP": str}
MANIFEST = "manifest.csv"
MANIFEST_FIELDS = ("task", "year", "state", "raw_rows", "filtered_rows", "written_rows", "absent_features")


def task_problem(task):
    return getattr(folktables, task)


def raw_dir(root, year):
    return Path(root) / "raw" / str(year) / "1-Year"


def processed_path(root, task, year, state, exp=E0):
    return Path(root) / exp.processed_dir / f"{task}_{year}_{state}.csv"


def raw_path(root, year, state):
    return raw_dir(root, year) / f"psam_p{STATE_CODES[state]}.csv"


def normalise_columns(df):
    """Use the column names of the folktables definitions. RELSHIPP became RELP and STATE became ST
    (state FIPS code) in the 2019 and 2023 person files. JWTRNS (means of transportation to work, the
    same codes 1-12) is the name of the folktables JWTR column in the 2019-2023 person files."""
    renames = {}
    if "RELSHIPP" in df.columns and "RELP" not in df.columns:
        renames["RELSHIPP"] = "RELP"
    if "STATE" in df.columns and "ST" not in df.columns:
        renames["STATE"] = "ST"
    if "JWTRNS" in df.columns and "JWTR" not in df.columns:
        renames["JWTRNS"] = "JWTR"
    return df.rename(columns=renames)


def absent_features(df, task):
    return [c for c in task_problem(task).features if c not in df.columns]


def task_frame(df, task, exp=E0):
    """Apply the folktables filter for ``task`` and keep its model inputs and the group columns.
    Features missing from the file are filled with -1 (the folktables fill value for missing codes)."""
    problem = task_problem(task)
    absent_extra = [c for c in exp.extra_columns if c not in df.columns]
    if absent_extra:
        raise ValueError(f"{task}: columns kept for {exp.name} are absent from the file: {absent_extra}")
    absent = absent_features(df, task)
    if absent:
        df = df.assign(**{c: -1 for c in absent})
    sub = problem._preprocess(df)
    keep = [c for c in problem.features if not exp.excludes_input(c)]
    keep += [c for c in GROUP_COLUMNS if c not in keep]
    keep += [c for c in exp.extra_columns if c not in keep]
    out = sub[keep].copy()
    out[LABEL] = problem.target_transform(sub[problem.target]).astype(int).to_numpy()
    if exp.record_filtered_count:
        out[FILTERED_COUNT] = len(sub)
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


def append_manifest(root, exp, row):
    path = Path(root) / exp.processed_dir / MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def read_person_file(path):
    """Parse a person file as folktables does: spaces are stripped from the text, some early files contain them."""
    with open(path) as f:
        text = f.read().replace(" ", "")
    return pd.read_csv(io.StringIO(text), dtype=PUMS_DTYPES)


def download_dc(root, year):
    """folktables has no DC in its state list, so the DC person file is fetched directly."""
    from folktables.load_acs import download_and_extract

    datadir = raw_dir(root, year)
    datadir.mkdir(parents=True, exist_ok=True)
    file_name = f"psam_p{STATE_CODES['DC']}.csv"
    url = f"https://www2.census.gov/programs-surveys/acs/data/pums/{year}/1-Year/csv_pdc.zip"
    download_and_extract(url, str(datadir), "csv_pdc.zip", file_name, delete_download=True)
    return datadir / file_name


def download_state(root, year, state):
    if state == "DC":
        return read_person_file(download_dc(root, year))
    from folktables import ACSDataSource

    src = ACSDataSource(survey_year=str(year), horizon="1-Year", survey="person",
                        root_dir=str(Path(root) / "raw"))
    return src.get_data(states=[state], download=True)


def prepare(root, exp=E0):
    """Build every missing processed file; returns the number of processed files present afterwards."""
    root = Path(root)
    (root / exp.processed_dir).mkdir(parents=True, exist_ok=True)
    for year in exp.years:
        for state in exp.states:
            missing = [t for t in exp.tasks if not processed_path(root, t, year, state, exp).exists()]
            if not missing:
                continue
            df = normalise_columns(download_state(root, year, state))
            print(f"[data] {year} {state}: {len(df)} raw rows, building {', '.join(missing)}", flush=True)
            for task in missing:
                frame = task_frame(df, task, exp)
                out = sample_rows(frame, cap=exp.sample_cap, seed=exp.sample_seed)
                write_csv_atomic(out, processed_path(root, task, year, state, exp))
                absent = absent_features(df, task)
                append_manifest(root, exp, {
                    "task": task, "year": year, "state": state, "raw_rows": len(df),
                    "filtered_rows": len(frame), "written_rows": len(out),
                    "absent_features": ";".join(absent),
                })
                print(f"[data]   {task}: {len(frame)} filtered, {len(out)} written"
                      + (f", absent features filled with -1: {absent}" if absent else ""), flush=True)
            del df
            raw = raw_path(root, year, state)
            if raw.exists():
                raw.unlink()
    return sum(1 for y in exp.years for s in exp.states for t in exp.tasks
               if processed_path(root, t, y, s, exp).exists())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--exp", default="e0", choices=("e0", "e1", "e3", "e4", "e5a"))
    args = ap.parse_args(argv)
    n = prepare(args.root, get_experiment(args.exp))
    print(f"processed files: {n}", flush=True)


if __name__ == "__main__":
    main()
