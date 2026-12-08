"""One run of the MENA experiment (E3): one (task, seed) with the hgb model.

Trains on the pooled 2019 train split of all states and evaluates the pooled test splits of 2019 (reference)
and 2023. Groups and measurements follow docs/08_e3_mena2029.md. The bootstrap (seed 0 only) resamples the
2023 test persons; resampling is done with counts as weights, which gives the same statistics as drawing rows.
Usage: python -m src.e3 --task ACSIncome --seed 0 --root data
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import processed_path
from src.experiments import E3, E3_YEARS, LABEL, SAMPLE_SEED
from src.run import (BOOT_N, BOOT_SEED, THRESHOLD, TRAIN_FRAC, build_model, design, model_features,
                     split_indices, write_json_atomic)

SPEC_VERSION = 1
MODEL = "hgb"
TRAIN_YEAR = 2019
EVAL_YEARS = E3_YEARS
MENA_CODES = (400, 402, 404, 406, 411, 416, 417, 419, 421, 423, 425, 427, 429, 435, 442, 465, 483, 484,
              495, 496, 499)
MENA_PLUS_EXTRA = (431, 434)
MENA_PLUS_CODES = MENA_CODES + MENA_PLUS_EXTRA
GROUPS = ("M", "M_plus", "D1", "D3", "W29", "W29b", "W29_plus")
DPD_GROUPS = ("D1", "D3", "W29", "W29b")
EFFECTS = ("C29", "C29_hisp", "C29_mena", "C29b", "G", "G_plus", "share_M_in_D1")
BOOTSTRAP_EFFECTS = ("C29", "C29_hisp", "C29_mena", "C29b", "G", "G_plus")
RESULTS_DIR = E3.results_dir


def results_path(out_dir, task, seed):
    return Path(out_dir) / f"{task}__{MODEL}__s{seed}.json"


def code_in(series, codes):
    return pd.to_numeric(series, errors="coerce").isin(codes).to_numpy()


def group_masks(df):
    """Boolean masks of the groups on one frame. HISP == 1 means not Hispanic (as in E0 and E1)."""
    rac1p_white = df["RAC1P"].to_numpy() == 1
    non_hispanic = df["HISP"].to_numpy() == 1
    mena = code_in(df["ANC1P"], MENA_CODES) | code_in(df["ANC2P"], MENA_CODES)
    mena_plus = code_in(df["ANC1P"], MENA_PLUS_CODES) | code_in(df["ANC2P"], MENA_PLUS_CODES)
    mena_anc1 = code_in(df["ANC1P"], MENA_CODES)
    d3 = rac1p_white & non_hispanic
    return {
        "M": mena,
        "M_plus": mena_plus,
        "D1": rac1p_white,
        "D3": d3,
        "W29": d3 & ~mena,
        "W29b": d3 & ~mena_anc1,
        "W29_plus": d3 & ~mena_plus,
    }


def _wsum(w, mask):
    return float(np.sum(w * mask))


def _rate(values, w, mask):
    """Weighted mean of values over mask; NaN for an empty group."""
    den = _wsum(w, mask)
    if den <= 0:
        return float("nan")
    return float(np.sum(w * mask * values) / den)


def group_dpd(yhat, w, mask):
    """DPD of one group against everyone else, weighted; NaN if either side is empty."""
    p_in = _rate(yhat, w, mask)
    p_out = _rate(yhat, w, ~mask)
    if not (math.isfinite(p_in) and math.isfinite(p_out)):
        return float("nan")
    return abs(p_in - p_out)


def effects(yhat, w, masks):
    """C29, its two parts, the sensitivity variant, the signed MENA gaps and the share of M within D1."""
    dpd = {g: group_dpd(yhat, w, masks[g]) for g in DPD_GROUPS}
    d1_total = _wsum(w, masks["D1"])
    return {
        "C29": dpd["W29"] - dpd["D1"],
        "C29_hisp": dpd["D3"] - dpd["D1"],
        "C29_mena": dpd["W29"] - dpd["D3"],
        "C29b": dpd["W29b"] - dpd["D1"],
        "G": _rate(yhat, w, masks["M"]) - _rate(yhat, w, masks["W29"]),
        "G_plus": _rate(yhat, w, masks["M_plus"]) - _rate(yhat, w, masks["W29_plus"]),
        "share_M_in_D1": _wsum(w, masks["M"] & masks["D1"]) / d1_total if d1_total > 0 else float("nan"),
    }, dpd


def group_table(yhat, label, w, masks):
    total = _wsum(w, np.ones_like(w))
    table = {}
    for g in GROUPS:
        n = _wsum(w, masks[g])
        table[g] = {
            "n": n,
            "share": n / total if total > 0 else float("nan"),
            "p_yhat": _rate(yhat, w, masks[g]),
            "base_rate": _rate(label, w, masks[g]),
        }
    return table


def measure(yhat, label, w, masks):
    eff, dpd = effects(yhat, w, masks)
    total = _wsum(w, np.ones_like(w))
    return {
        "n_test": int(round(total)),
        "pos_rate_label": _rate(label, w, np.ones_like(w, dtype=bool)),
        "pos_rate_pred": _rate(yhat, w, np.ones_like(w, dtype=bool)),
        "groups": group_table(yhat, label, w, masks),
        "dpd": dpd,
        "effects": eff,
    }


def bootstrap(yhat, label, masks, n_boot=BOOT_N, seed=BOOT_SEED):
    """Percentile 95% intervals of the bootstrap effects, resampling the 2023 test persons."""
    n = len(yhat)
    ones = np.ones(n)
    point, _ = effects(yhat, ones, masks)
    rs = np.random.RandomState(seed)
    draws = {k: np.empty(n_boot) for k in BOOTSTRAP_EFFECTS}
    for i in range(n_boot):
        idx = rs.randint(0, n, n)
        w = np.bincount(idx, minlength=n).astype(float)
        eff, _ = effects(yhat, w, masks)
        for k in BOOTSTRAP_EFFECTS:
            draws[k][i] = eff[k]
    ci = {}
    for k in BOOTSTRAP_EFFECTS:
        if np.isnan(draws[k]).any() or not math.isfinite(point[k]):
            ci[k] = [float("nan"), float("nan")]
        else:
            lo, hi = np.percentile(draws[k], [2.5, 97.5])
            ci[k] = [float(lo), float(hi)]
    return {"n_boot": n_boot, "seed": seed, "point": {k: point[k] for k in BOOTSTRAP_EFFECTS}, "ci95": ci}


def make_config(task, seed, exp=E3):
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
        "sample_seed": SAMPLE_SEED,
        "train_frac": TRAIN_FRAC,
        "threshold": THRESHOLD,
        "features": features,
        "categorical": categorical,
        "numeric": numeric,
        "mena_codes": list(MENA_CODES),
        "mena_plus_extra_codes": list(MENA_PLUS_EXTRA),
        "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED, "year": 2023} if seed == 0 else None,
    }


def load_split(root, task, seed, exp=E3):
    """Return (pooled 2019 train frame, {year: pooled test frame}) for one split seed."""
    train_parts = []
    test_parts = {y: [] for y in EVAL_YEARS}
    for year in EVAL_YEARS:
        for state in exp.states:
            df = pd.read_csv(processed_path(root, task, year, state, exp))
            tr, te = split_indices(len(df), seed)
            if year == TRAIN_YEAR:
                train_parts.append(df.iloc[tr])
            test_parts[year].append(df.iloc[te])
    train = pd.concat(train_parts, ignore_index=True)
    tests = {y: pd.concat(parts, ignore_index=True) for y, parts in test_parts.items()}
    return train, tests


def run_job(root, task, seed, out_dir=None, exp=E3):
    out_dir = exp.results_dir if out_dir is None else out_dir
    config = make_config(task, seed, exp)
    train, tests = load_split(root, task, seed, exp)

    estimator = build_model(MODEL, task, seed, exp)
    estimator.fit(design(train, task, exp), train[LABEL].to_numpy())

    years, boot = {}, None
    for year in EVAL_YEARS:
        df = tests[year]
        proba = estimator.predict_proba(design(df, task, exp))[:, 1]
        yhat = (proba >= THRESHOLD).astype(float)
        label = df[LABEL].to_numpy().astype(float)
        masks = group_masks(df)
        years[str(year)] = measure(yhat, label, np.ones(len(df)), masks)
        if year == 2023 and seed == 0:
            boot = bootstrap(yhat, label, masks)

    payload = {"config": config, "years": years, "bootstrap": boot}
    path = results_path(out_dir, task, seed)
    write_json_atomic(payload, path)
    return str(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.task not in E3.tasks:
        ap.error(f"task {args.task} is not in experiment e3: {', '.join(E3.tasks)}")
    path = run_job(args.root, args.task, args.seed, args.out, E3)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
