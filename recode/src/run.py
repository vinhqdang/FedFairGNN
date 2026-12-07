"""One run of the premise experiment (E0) or the generality check (E1): one (task, model, seed).

Trains on the pooled 2019 train split of all states and evaluates the pooled test split of every year.
E1 runs also store per-state results for every state.
Usage: python -m src.run --task ACSIncome --model hgb --seed 0 --root data --exp e0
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

from src.data import processed_path, task_problem
from src.experiments import E0, LABEL, SAMPLE_SEED, get_experiment

SPEC_VERSION = 1
TRAIN_YEAR = 2019
EVAL_YEARS = (2019, 2021, 2022, 2023)
TRAIN_FRAC = 0.7
THRESHOLD = 0.5
MODELS = ("hgb", "lr")
DEFINITIONS = ("D1", "D2", "D3", "B1", "B2")
BOOT_N = 1000
BOOT_SEED = 0
RESULTS_DIR = E0.results_dir
CATEGORICAL = E0.categorical


def model_features(task, exp=E0):
    problem = task_problem(task)
    features = [c for c in problem.features if not exp.excludes_input(c)]
    categorical = list(exp.categorical[task])
    missing = [c for c in categorical if c not in features]
    if missing:
        raise ValueError(f"{task}: categorical columns not among model features: {missing}")
    numeric = [c for c in features if c not in categorical]
    return features, categorical, numeric


def build_model(model, task, seed, exp=E0):
    _, categorical, numeric = model_features(task, exp)
    if model == "hgb":
        return HistGradientBoostingClassifier(random_state=seed)
    if model == "lr":
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", StandardScaler(), numeric),
        ])
        return make_pipeline(pre, LogisticRegression(max_iter=2000))
    raise ValueError(f"unknown model {model}")


def design(df, task, exp=E0):
    features, _, _ = model_features(task, exp)
    return df[features].fillna(-1)


def split_indices(n, seed):
    perm = np.random.RandomState(seed).permutation(n)
    n_train = int(round(TRAIN_FRAC * n))
    return perm[:n_train], perm[n_train:]


def load_split(root, task, seed, exp=E0):
    """Return (pooled 2019 train frame, {year: pooled test frame}) for one split seed.
    Every row carries the state it comes from in the column _state."""
    train_parts = []
    test_parts = {y: [] for y in EVAL_YEARS}
    for year in EVAL_YEARS:
        for state in exp.states:
            df = pd.read_csv(processed_path(root, task, year, state, exp))
            df["_state"] = state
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


def make_config(task, model, seed, exp=E0):
    features, categorical, numeric = model_features(task, exp)
    config = {
        "spec_version": SPEC_VERSION,
        "task": task,
        "model": model,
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
        "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED} if seed == 0 else None,
    }
    if exp.name != E0.name:
        config["experiment"] = exp.name
    return config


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


def _state_year(yhat, masks, hispanic):
    """Per-state measurements for one year: the pooled model's predictions on that state's test persons."""
    d1 = masks["D1"]
    return {
        "n_test": int(len(yhat)),
        "n_D1": int(d1.sum()),
        "n_D3": int(masks["D3"].sum()),
        "dpd": {"D1": dpd(yhat, d1), "D3": dpd(yhat, masks["D3"])},
        "n_hispanic": int(hispanic.sum()),
        "hisp_share": float(hispanic.mean()) if len(hispanic) else float("nan"),
        "hisp_d1_share": float(d1[hispanic].mean()) if hispanic.any() else float("nan"),
    }


def per_state_results(states_by_year, yhat_by_year, masks_by_year, hispanic_by_year, bootstrap):
    """Per-state DPD, Delta(y) and counts. The bootstrap for Delta(2021) resamples predictions within the
    state only; the model is not retrained."""
    names = sorted(set().union(*(set(states_by_year[y]) for y in EVAL_YEARS)))
    out = {}
    for state in names:
        sub = {}
        for year in EVAL_YEARS:
            idx = states_by_year[year] == state
            sub[year] = (yhat_by_year[year][idx],
                         {d: m[idx] for d, m in masks_by_year[year].items()},
                         hispanic_by_year[year][idx])
        years = {y: _state_year(*sub[y]) for y in EVAL_YEARS}
        base = years[TRAIN_YEAR]["dpd"]
        delta = {str(y): coding_effect(years[y]["dpd"], base, "D1") for y in EVAL_YEARS[1:]}
        boot = None
        if bootstrap:
            yhat_s = {y: sub[y][0] for y in (TRAIN_YEAR, 2021)}
            masks_s = {y: sub[y][1] for y in (TRAIN_YEAR, 2021)}
            boot = bootstrap_delta_2021(yhat_s, masks_s)
        out[state] = {"years": {str(y): years[y] for y in EVAL_YEARS}, "delta": delta, "bootstrap": boot}
    return out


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


def run_job(root, task, model, seed, out_dir=None, exp=E0):
    out_dir = exp.results_dir if out_dir is None else out_dir
    config = make_config(task, model, seed, exp)
    train, tests = load_split(root, task, seed, exp)

    estimator = build_model(model, task, seed, exp)
    estimator.fit(design(train, task, exp), train[LABEL].to_numpy())

    years, dpd_by_year, yhat_by_year, masks_by_year = {}, {}, {}, {}
    hispanic_by_year, states_by_year = {}, {}
    for year in EVAL_YEARS:
        df = tests[year]
        proba = estimator.predict_proba(design(df, task, exp))[:, 1]
        metrics, yhat, masks = year_metrics(df, proba)
        years[str(year)] = metrics
        dpd_by_year[year] = metrics["dpd"]
        yhat_by_year[year] = yhat
        masks_by_year[year] = masks
        hispanic_by_year[year] = df["HISP"].to_numpy() != 1
        states_by_year[year] = df["_state"].to_numpy()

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
    if exp.per_state:
        payload["states"] = per_state_results(states_by_year, yhat_by_year, masks_by_year,
                                              hispanic_by_year, bootstrap=seed == 0)
    path = result_path(out_dir, task, model, seed)
    write_json_atomic(payload, path)
    return str(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--root", default="data")
    ap.add_argument("--exp", default="e0", choices=("e0", "e1"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    exp = get_experiment(args.exp)
    if args.task not in exp.tasks:
        ap.error(f"task {args.task} is not in experiment {exp.name}: {', '.join(exp.tasks)}")
    path = run_job(args.root, args.task, args.model, args.seed, args.out, exp)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
