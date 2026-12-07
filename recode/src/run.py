"""One premise-experiment run: one (task, model, seed).

Trains on the pooled 2019 train split and evaluates the pooled test split of every year.
Usage: python -m src.run --task ACSIncome --model hgb --seed 0 --root data
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import LABEL, RACE_ETHNICITY, SAMPLE_CAP, SAMPLE_SEED, STATES, processed_path, task_problem

SPEC_VERSION = 1
TRAIN_YEAR = 2019
EVAL_YEARS = (2019, 2021, 2022, 2023)
TRAIN_FRAC = 0.7
THRESHOLD = 0.5
MODELS = ("hgb", "lr")
DEFINITIONS = ("D1", "D2", "D3", "B1", "B2")
BOOT_N = 1000
BOOT_SEED = 0
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "e0"

CATEGORICAL = {
    "ACSIncome": ("COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "SEX"),
    "ACSEmployment": ("SCHL", "MAR", "RELP", "DIS", "ESP", "CIT", "MIG", "MIL", "ANC",
                      "NATIVITY", "DEAR", "DEYE", "DREM", "SEX"),
    "ACSPublicCoverage": ("SCHL", "MAR", "SEX", "DIS", "ESP", "CIT", "MIG", "MIL", "ANC",
                          "NATIVITY", "DEAR", "DEYE", "DREM", "ESR", "ST", "FER"),
}


def model_features(task):
    problem = task_problem(task)
    features = [c for c in problem.features if c not in RACE_ETHNICITY]
    categorical = list(CATEGORICAL[task])
    missing = [c for c in categorical if c not in features]
    if missing:
        raise ValueError(f"{task}: categorical columns not among model features: {missing}")
    numeric = [c for c in features if c not in categorical]
    return features, categorical, numeric


def build_model(model, task, seed):
    _, categorical, numeric = model_features(task)
    if model == "hgb":
        return HistGradientBoostingClassifier(random_state=seed)
    if model == "lr":
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", StandardScaler(), numeric),
        ])
        return make_pipeline(pre, LogisticRegression(max_iter=2000))
    raise ValueError(f"unknown model {model}")


def design(df, task):
    features, _, _ = model_features(task)
    return df[features].fillna(-1)


def split_indices(n, seed):
    perm = np.random.RandomState(seed).permutation(n)
    n_train = int(round(TRAIN_FRAC * n))
    return perm[:n_train], perm[n_train:]


def load_split(root, task, seed):
    """Return (pooled 2019 train frame, {year: pooled test frame}) for one split seed."""
    train_parts = []
    test_parts = {y: [] for y in EVAL_YEARS}
    for year in EVAL_YEARS:
        for state in STATES:
            df = pd.read_csv(processed_path(root, task, year, state))
            tr, te = split_indices(len(df), seed)
            if year == TRAIN_YEAR:
                train_parts.append(df.iloc[tr])
            test_parts[year].append(df.iloc[te])
    train = pd.concat(train_parts, ignore_index=True)
    tests = {y: pd.concat(parts, ignore_index=True) for y, parts in test_parts.items()}
    return train, tests


def group_masks(df):
    rac1p = df["RAC1P"].to_numpy()
    return {
        "D1": rac1p == 1,
        "D2": df["RACWHT"].to_numpy() == 1,
        "D3": (rac1p == 1) & (df["HISP"].to_numpy() == 1),
        "B1": rac1p == 2,
        "B2": df["RACBLK"].to_numpy() == 1,
    }


def dpd(yhat, mask):
    yhat = np.asarray(yhat, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any() or mask.all():
        return float("nan")
    return float(abs(yhat[mask].mean() - yhat[~mask].mean()))


def coding_effect(dpd_y, dpd_base, definition):
    """Difference in differences against D3, the least affected definition."""
    return (dpd_y[definition] - dpd_base[definition]) - (dpd_y["D3"] - dpd_base["D3"])


def definition_spread(dpd_y):
    values = [dpd_y[d] for d in ("D1", "D2", "D3")]
    return max(values) - min(values)


def _delta_d1_d3(yhat_y, masks_y, yhat_b, masks_b):
    return (dpd(yhat_y, masks_y["D1"]) - dpd(yhat_b, masks_b["D1"])) - (
        dpd(yhat_y, masks_y["D3"]) - dpd(yhat_b, masks_b["D3"]))


def bootstrap_delta_2021(yhat_by_year, masks_by_year, n_boot=BOOT_N, seed=BOOT_SEED):
    """Percentile 95% interval for Delta(2021); 2019 and 2021 test persons resampled independently."""
    yhat_b, masks_b = yhat_by_year[TRAIN_YEAR], masks_by_year[TRAIN_YEAR]
    yhat_y, masks_y = yhat_by_year[2021], masks_by_year[2021]
    point = _delta_d1_d3(yhat_y, masks_y, yhat_b, masks_b)
    rs = np.random.RandomState(seed)
    n_b, n_y = len(yhat_b), len(yhat_y)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        ib = rs.randint(0, n_b, n_b)
        iy = rs.randint(0, n_y, n_y)
        draws[i] = _delta_d1_d3(
            yhat_y[iy], {d: m[iy] for d, m in masks_y.items()},
            yhat_b[ib], {d: m[ib] for d, m in masks_b.items()})
    if np.isnan(draws).any() or not np.isfinite(point):
        lo = hi = float("nan")
    else:
        lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"delta2021_D1_minus_D3": {"point": float(point), "ci95": [float(lo), float(hi)],
                                       "n_boot": n_boot, "seed": seed}}


def make_config(task, model, seed):
    features, categorical, numeric = model_features(task)
    return {
        "spec_version": SPEC_VERSION,
        "task": task,
        "model": model,
        "seed": seed,
        "train_year": TRAIN_YEAR,
        "eval_years": list(EVAL_YEARS),
        "states": list(STATES),
        "sample_cap": SAMPLE_CAP,
        "sample_seed": SAMPLE_SEED,
        "train_frac": TRAIN_FRAC,
        "threshold": THRESHOLD,
        "features": features,
        "categorical": categorical,
        "numeric": numeric,
        "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED} if seed == 0 else None,
    }


def result_path(out_dir, task, model, seed):
    return Path(out_dir) / f"{task}__{model}__s{seed}.json"


def year_metrics(df, proba):
    y = df[LABEL].to_numpy()
    yhat = (proba >= THRESHOLD).astype(int)
    masks = group_masks(df)
    hispanic = df["HISP"].to_numpy() != 1
    d1 = df["RAC1P"].to_numpy() == 1
    p_in = {d: float(yhat[m].mean()) if m.any() else float("nan") for d, m in masks.items()}
    p_out = {d: float(yhat[~m].mean()) if (~m).any() else float("nan") for d, m in masks.items()}
    return {
        "n_test": int(len(df)),
        "auc": float(roc_auc_score(y, proba)),
        "acc": float(accuracy_score(y, yhat)),
        "pos_rate_label": float(y.mean()),
        "pos_rate_pred": float(yhat.mean()),
        "share": {d: float(m.mean()) for d, m in masks.items()},
        "p_in": p_in,
        "p_out": p_out,
        "dpd": {d: dpd(yhat, m) for d, m in masks.items()},
        "hisp_d1_share": float(d1[hispanic].mean()),
        "n_hispanic": int(hispanic.sum()),
    }, yhat, masks


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_json_atomic(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(_clean(payload), f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def run_job(root, task, model, seed, out_dir=RESULTS_DIR):
    config = make_config(task, model, seed)
    train, tests = load_split(root, task, seed)

    estimator = build_model(model, task, seed)
    estimator.fit(design(train, task), train[LABEL].to_numpy())

    years, dpd_by_year, yhat_by_year, masks_by_year = {}, {}, {}, {}
    for year in EVAL_YEARS:
        df = tests[year]
        proba = estimator.predict_proba(design(df, task))[:, 1]
        metrics, yhat, masks = year_metrics(df, proba)
        years[str(year)] = metrics
        dpd_by_year[year] = metrics["dpd"]
        yhat_by_year[year] = yhat
        masks_by_year[year] = masks

    base = dpd_by_year[TRAIN_YEAR]
    base_spread = definition_spread(base)
    coding = {}
    spread = {}
    for year in EVAL_YEARS:
        coding[str(year)] = {d: coding_effect(dpd_by_year[year], base, d) for d in ("D1", "D2", "B1", "B2", "D3")}
        s = definition_spread(dpd_by_year[year])
        spread[str(year)] = {"S": s, "S_minus_S2019": s - base_spread}

    payload = {
        "config": config,
        "years": years,
        "coding_effect": coding,
        "spread": spread,
        "bootstrap": bootstrap_delta_2021(yhat_by_year, masks_by_year) if seed == 0 else None,
    }
    path = result_path(out_dir, task, model, seed)
    write_json_atomic(payload, path)
    return str(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(CATEGORICAL))
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default=str(RESULTS_DIR))
    args = ap.parse_args(argv)
    path = run_job(args.root, args.task, args.model, args.seed, args.out)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
