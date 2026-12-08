"""One run of the confirmatory test (E4): one (task, method, seed) on fresh 2019 and 2022 data.

Methods and their fitting code are those of E2 (none_hgb, to_hgb); the groups are those of E3 (M, W29, D1, D3).
Trains on the pooled 2019 train split and evaluates the pooled 2019 and 2022 test splits, as fixed in
docs/10_e4_confirmatory.md. The bootstrap (1,000 resamples) runs for seed 3 only and resamples the 2022 and the
2019 test persons independently. The to_hgb predictions are drawn once per run and resampled.
Usage: python -m src.e4 --task ACSPublicCoverage --method none_hgb --seed 3 --root data
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import processed_path
from src.e2 import METHOD_PARAMS, fit_method
from src.e3 import group_masks
from src.experiments import E4, LABEL, get_experiment
from src.run import BOOT_N, BOOT_SEED, THRESHOLD, TRAIN_FRAC, model_features, split_indices, write_json_atomic

SPEC_VERSION = 1
METHODS = ("none_hgb", "to_hgb")
TRAIN_YEAR = 2019
TEST_YEAR = 2022
EVAL_YEARS = E4.years
BOOTSTRAP_RUN_SEED = 3
GROUPS = ("M", "W29", "D1", "D3")
DPD_GROUPS = ("D1", "D3")
BOOTSTRAP_STATS = ("tpr_gap_M_W29_2022", "dpd_change_D3", "E_D1_2022")


def result_path(out_dir, task, method, seed):
    return Path(out_dir) / f"{task}__{method}__s{seed}.json"


def load_pooled(root, task, seed, exp=E4):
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


def _ratio(num, den):
    return float(num / den) if den > 0 else float("nan")


def _wsum(w, mask):
    return float(np.sum(w * mask))


def weighted_dpd(yhat, w, mask):
    """|P(yhat = 1 | group) - P(yhat = 1 | not group)| with weights w; NaN if either side is empty.
    With unit weights this is the unweighted DPD of run.dpd."""
    n_in = _wsum(w, mask)
    n_out = _wsum(w, ~mask)
    if n_in <= 0 or n_out <= 0:
        return float("nan")
    p_in = float(np.sum(w * yhat * mask)) / n_in
    p_out = float(np.sum(w * yhat * ~mask)) / n_out
    return abs(p_in - p_out)


def group_stats(yhat, label, w, mask):
    """Weighted counts and rates of one group: TPR, FPR, predicted and observed positive rates."""
    pos = label.astype(bool)
    pred = yhat.astype(bool)
    n = _wsum(w, mask)
    n_pos = _wsum(w, mask & pos)
    n_neg = n - n_pos
    tp = _wsum(w, mask & pos & pred)
    fp = _wsum(w, mask & ~pos & pred)
    return {
        "n": n,
        "n_pos": n_pos,
        "tpr": _ratio(tp, n_pos),
        "fpr": _ratio(fp, n_neg),
        "pred_pos_rate": _ratio(_wsum(w, mask & pred), n),
        "obs_pos_rate": _ratio(n_pos, n),
    }


def key_stats(yhat, label, masks, w):
    groups = {g: group_stats(yhat, label, w, masks[g]) for g in GROUPS}
    dpd = {d: weighted_dpd(yhat, w, masks[d]) for d in DPD_GROUPS}
    gap = groups["M"]["tpr"] - groups["W29"]["tpr"]
    return groups, dpd, gap


def year_block(yhat, label, masks):
    groups, dpd, gap = key_stats(yhat, label, masks, np.ones(len(yhat)))
    for g in GROUPS:
        groups[g]["n"] = int(round(groups[g]["n"]))
        groups[g]["n_pos"] = int(round(groups[g]["n_pos"]))
    return {
        "n_test": int(len(yhat)),
        "n_pos": int(np.sum(label)),
        "pos_rate_pred": float(np.mean(yhat)),
        "groups": groups,
        "dpd": dpd,
        "tpr_gap_M_W29": gap,
    }


def change_values(stats_train, stats_test):
    """The three quantities of the hypotheses from the 2019 and 2022 stats."""
    _, dpd_tr, _ = stats_train
    _, dpd_te, gap_te = stats_test
    return {
        "tpr_gap_M_W29_2022": gap_te,
        "dpd_change_D3": dpd_te["D3"] - dpd_tr["D3"],
        "E_D1_2022": dpd_te["D1"] - dpd_tr["D1"],
    }


def point_changes(yhat, label, masks):
    ones_te = np.ones(len(yhat[TEST_YEAR]))
    ones_tr = np.ones(len(yhat[TRAIN_YEAR]))
    return change_values(key_stats(yhat[TRAIN_YEAR], label[TRAIN_YEAR], masks[TRAIN_YEAR], ones_tr),
                         key_stats(yhat[TEST_YEAR], label[TEST_YEAR], masks[TEST_YEAR], ones_te))


def bootstrap(yhat, label, masks, n_boot=BOOT_N, seed=BOOT_SEED):
    """Percentile 95% intervals. 2022 and 2019 test persons are resampled independently; the
    2022 TPR gap uses only the 2022 resample."""
    n_te = len(yhat[TEST_YEAR])
    n_tr = len(yhat[TRAIN_YEAR])
    point = point_changes(yhat, label, masks)
    rs = np.random.RandomState(seed)
    draws = {k: np.empty(n_boot) for k in BOOTSTRAP_STATS}
    for i in range(n_boot):
        w_te = np.bincount(rs.randint(0, n_te, n_te), minlength=n_te).astype(float)
        w_tr = np.bincount(rs.randint(0, n_tr, n_tr), minlength=n_tr).astype(float)
        vals = change_values(
            key_stats(yhat[TRAIN_YEAR], label[TRAIN_YEAR], masks[TRAIN_YEAR], w_tr),
            key_stats(yhat[TEST_YEAR], label[TEST_YEAR], masks[TEST_YEAR], w_te))
        for k in BOOTSTRAP_STATS:
            draws[k][i] = vals[k]
    ci = {}
    for k in BOOTSTRAP_STATS:
        if np.isnan(draws[k]).any() or not math.isfinite(point[k]):
            ci[k] = [float("nan"), float("nan")]
        else:
            lo, hi = np.percentile(draws[k], [2.5, 97.5])
            ci[k] = [float(lo), float(hi)]
    return {"n_boot": n_boot, "seed": seed, "point": point, "ci95": ci}


def make_config(task, method, seed, exp=E4):
    if method not in METHODS:
        raise ValueError(f"unknown E4 method {method}")
    features, categorical, numeric = model_features(task, exp)
    return {
        "spec_version": SPEC_VERSION,
        "experiment": exp.name,
        "task": task,
        "method": method,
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
        "sensitive": "D1",
        "groups": "e3",
        "method_params": METHOD_PARAMS[method],
        "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED, "run_seed": BOOTSTRAP_RUN_SEED}
        if seed == BOOTSTRAP_RUN_SEED else None,
    }


def run_job(root, task, method, seed, out_dir=None, exp=E4):
    out_dir = exp.results_dir if out_dir is None else out_dir
    config = make_config(task, method, seed, exp)
    train, tests = load_pooled(root, task, seed, exp)
    predict = fit_method(method, train, task, seed, exp)

    yhat, label, masks, years = {}, {}, {}, {}
    for year in EVAL_YEARS:
        df = tests[year]
        _, pred = predict(df)
        yhat[year] = np.asarray(pred).astype(int)
        label[year] = df[LABEL].to_numpy().astype(int)
        masks[year] = group_masks(df)
        years[str(year)] = year_block(yhat[year], label[year], masks[year])

    payload = {
        "config": config,
        "years": years,
        "changes": point_changes(yhat, label, masks),
        "bootstrap": bootstrap(yhat, label, masks) if seed == BOOTSTRAP_RUN_SEED else None,
    }
    path = result_path(out_dir, task, method, seed)
    write_json_atomic(payload, path)
    return str(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    exp = get_experiment("e4")
    if args.task not in exp.tasks:
        ap.error(f"task {args.task} is not in experiment e4: {', '.join(exp.tasks)}")
    path = run_job(args.root, args.task, args.method, args.seed, args.out, exp)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
