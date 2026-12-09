"""One run of E5a (survey weights): one (task, seed), hgb trained on the pooled 2019 train split with person weights.

Each sampled person carries the population weight w = PWGTP * N_f / n, where N_f is the number of persons passing the
task filter in that (task, state, year) and n the number sampled. Both are stored in the processed files, and PWGTP is
never a model input. Weighted DPD and Delta(2021) follow docs/12_e5_robustness.md. The bootstrap (seed 0 run,
1,000 resamples) resamples the 2019 and 2021 test persons independently and carries their weights with them.
Usage: python -m src.e5a --task ACSIncome --seed 0 --root data
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import FILTERED_COUNT, processed_path
from src.e4 import weighted_dpd
from src.experiments import E1, E5A, LABEL
from src.run import (BOOT_N, BOOT_SEED, THRESHOLD, TRAIN_FRAC, build_model, coding_effect, design, group_masks,
                     model_features, split_indices, write_json_atomic)

SPEC_VERSION = 1
MODEL = "hgb"
TRAIN_YEAR = 2019
TEST_YEAR = 2021
EVAL_YEARS = E5A.years
WEIGHT_COLUMN = "PWGTP"
WEIGHT = "w"
DPD_GROUPS = ("D1", "D3")
BOOTSTRAP_RUN_SEED = 0
SEEDS = (0, 1, 2)
DELTA_KEY = "delta2021_D1_minus_D3"


def result_path(out_dir, task, seed):
    return Path(out_dir) / f"{task}__{MODEL}__s{seed}.json"


def person_weight(pwgtp, n_filtered, n_sampled):
    """Population weight PWGTP * N_f / n of each sampled person; the arguments may be arrays."""
    if np.any(np.asarray(n_sampled) <= 0):
        raise ValueError("n_sampled must be positive")
    w = np.asarray(pwgtp, dtype=float) * np.asarray(n_filtered, dtype=float) / np.asarray(n_sampled, dtype=float)
    if not np.all(np.isfinite(w)):
        raise ValueError("person weights must be finite")
    return w


def file_weights(df):
    """Weights of one processed file, with n the number of rows in the file (the persons sampled)."""
    missing = [c for c in (WEIGHT_COLUMN, FILTERED_COUNT) if c not in df.columns]
    if missing:
        raise ValueError(f"processed file lacks {missing}")
    return person_weight(df[WEIGHT_COLUMN], df[FILTERED_COUNT], len(df))


def load_weighted(root, task, seed, exp=E5A):
    """Return (pooled 2019 train frame, {year: pooled test frame}) for one split seed, each with weight column w."""
    train_parts = []
    test_parts = {y: [] for y in EVAL_YEARS}
    for year in EVAL_YEARS:
        for state in exp.states:
            df = pd.read_csv(processed_path(root, task, year, state, exp))
            df[WEIGHT] = file_weights(df)
            tr, te = split_indices(len(df), seed)
            if year == TRAIN_YEAR:
                train_parts.append(df.iloc[tr])
            test_parts[year].append(df.iloc[te])
    train = pd.concat(train_parts, ignore_index=True)
    tests = {y: pd.concat(parts, ignore_index=True) for y, parts in test_parts.items()}
    return train, tests


def weighted_mean(values, w):
    total = float(np.sum(w))
    return float(np.sum(w * values)) / total if total > 0 else float("nan")


def year_block(yhat, label, w, masks):
    total = float(np.sum(w))
    return {
        "n_test": int(len(yhat)),
        "weight_total": total,
        "pos_rate_pred": weighted_mean(yhat, w),
        "pos_rate_label": weighted_mean(label, w),
        "share": {d: float(np.sum(w * masks[d])) / total for d in DPD_GROUPS},
        "dpd": {d: weighted_dpd(yhat, w, masks[d]) for d in DPD_GROUPS},
    }


def _delta(yhat_y, w_y, masks_y, yhat_b, w_b, masks_b):
    dpd_y = {d: weighted_dpd(yhat_y, w_y, masks_y[d]) for d in DPD_GROUPS}
    dpd_b = {d: weighted_dpd(yhat_b, w_b, masks_b[d]) for d in DPD_GROUPS}
    return coding_effect(dpd_y, dpd_b, "D1")


def bootstrap_delta(yhat, weights, masks, n_boot=BOOT_N, seed=BOOT_SEED):
    """Percentile 95% interval for the weighted Delta(2021); 2019 and 2021 test persons are resampled
    independently, and each resampled person keeps the weight it was sampled with."""
    yb, wb, mb = yhat[TRAIN_YEAR], weights[TRAIN_YEAR], masks[TRAIN_YEAR]
    yy, wy, my = yhat[TEST_YEAR], weights[TEST_YEAR], masks[TEST_YEAR]
    point = _delta(yy, wy, my, yb, wb, mb)
    rs = np.random.RandomState(seed)
    n_b, n_y = len(yb), len(yy)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        ib = rs.randint(0, n_b, n_b)
        iy = rs.randint(0, n_y, n_y)
        draws[i] = _delta(yy[iy], wy[iy], {d: m[iy] for d, m in my.items()},
                          yb[ib], wb[ib], {d: m[ib] for d, m in mb.items()})
    if np.isnan(draws).any() or not math.isfinite(point):
        lo = hi = float("nan")
    else:
        lo, hi = np.percentile(draws, [2.5, 97.5])
    return {DELTA_KEY: {"point": float(point), "ci95": [float(lo), float(hi)], "n_boot": n_boot, "seed": seed}}


def make_config(task, seed, exp=E5A):
    features, categorical, numeric = model_features(task, exp)
    return {
        "spec_version": SPEC_VERSION,
        "experiment": exp.name,
        "task": task,
        "model": MODEL,
        "seed": seed,
        "train_year": TRAIN_YEAR,
        "eval_years": list(EVAL_YEARS),
        "states": list(exp.states),
        "sample_cap": exp.sample_cap,
        "sample_seed": exp.sample_seed,
        "train_frac": TRAIN_FRAC,
        "threshold": THRESHOLD,
        "features": features,
        "categorical": categorical,
        "numeric": numeric,
        "extra_columns": list(exp.extra_columns),
        "weight": "PWGTP * N_f / n",
        "sensitive": "D1",
        "comparison": "D3",
        "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED, "run_seed": BOOTSTRAP_RUN_SEED}
        if seed == BOOTSTRAP_RUN_SEED else None,
    }


def run_job(root, task, seed, out_dir=None, exp=E5A):
    out_dir = exp.results_dir if out_dir is None else out_dir
    config = make_config(task, seed, exp)
    train, tests = load_weighted(root, task, seed, exp)

    estimator = build_model(MODEL, task, seed, exp)
    estimator.fit(design(train, task, exp), train[LABEL].to_numpy(), sample_weight=train[WEIGHT].to_numpy())

    yhat, label, weights, masks, years = {}, {}, {}, {}, {}
    for year in EVAL_YEARS:
        df = tests[year]
        proba = estimator.predict_proba(design(df, task, exp))[:, 1]
        yhat[year] = (proba >= THRESHOLD).astype(int)
        label[year] = df[LABEL].to_numpy().astype(int)
        weights[year] = df[WEIGHT].to_numpy(dtype=float)
        masks[year] = group_masks(df)
        years[str(year)] = year_block(yhat[year], label[year], weights[year], masks[year])

    base = years[str(TRAIN_YEAR)]["dpd"]
    delta = {str(y): coding_effect(years[str(y)]["dpd"], base, "D1") for y in EVAL_YEARS}
    payload = {
        "config": config,
        "years": years,
        "delta": delta,
        "bootstrap": bootstrap_delta(yhat, weights, masks) if seed == BOOTSTRAP_RUN_SEED else None,
    }
    path = result_path(out_dir, task, seed)
    write_json_atomic(payload, path)
    return str(path)


def rows_match_e1(root, task, year, state):
    """True if the E5a sample of one (task, year, state) equals the E1 sample on every column E1 stores."""
    e1 = pd.read_csv(processed_path(root, task, year, state, E1))
    e5 = pd.read_csv(processed_path(root, task, year, state, E5A))
    return e5[list(e1.columns)].reset_index(drop=True).equals(e1.reset_index(drop=True))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.task not in E5A.tasks:
        ap.error(f"task {args.task} is not in experiment e5a: {', '.join(E5A.tasks)}")
    path = run_job(args.root, args.task, args.seed, args.out, E5A)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
