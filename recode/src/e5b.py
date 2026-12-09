"""One run of E5b (is the MENA gap a MENA effect or an immigrant effect?): one (task, seed) of the E4 none_hgb job.

The job is the E4 none_hgb job: same processed data (data/processed_e4), split seeds, model and threshold, fitted with
src.e2.fit_method. Predictions are recomputed here, not read from results/e4. Groups are those of E3 (M, W29) split by
NATIVITY (1 native, 2 foreign born), as in docs/12_e5_robustness.md. The bootstrap (seed 3 run, 1,000 resamples)
resamples the 2022 test persons for TPR(M_FB) - TPR(FB_W29).
Usage: python -m src.e5b --task ACSPublicCoverage --seed 3 --root data
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.e2 import fit_method
from src.e3 import group_masks as mena_group_masks
from src.e4 import EVAL_YEARS, TEST_YEAR, group_stats, load_pooled, make_config as e4_make_config
from src.experiments import E4, LABEL, ROOT
from src.run import BOOT_N, BOOT_SEED, write_json_atomic

SPEC_VERSION = 1
METHOD = "none_hgb"
RESULTS_DIR = ROOT / "results" / "e5b"
BOOTSTRAP_RUN_SEED = 3
NATIVITY_COLUMN = "NATIVITY"
NATIVE_CODE = 1
FOREIGN_BORN_CODE = 2
GROUPS = ("M", "W29", "M_FB", "FB_W29", "M_US", "W29_US")
H14_STAT = "tpr_gap_M_FB_minus_FB_W29_2022"


def result_path(out_dir, task, seed):
    return Path(out_dir) / f"{task}__{METHOD}__s{seed}.json"


def nativity_masks(df):
    """M and W29 as in E3, and each split by NATIVITY: FB_W29 = W29 and foreign born, M_US = M and native."""
    base = mena_group_masks(df)
    nativity = pd.to_numeric(df[NATIVITY_COLUMN], errors="coerce").to_numpy()
    foreign = nativity == FOREIGN_BORN_CODE
    native = nativity == NATIVE_CODE
    return {
        "M": base["M"],
        "W29": base["W29"],
        "M_FB": base["M"] & foreign,
        "FB_W29": base["W29"] & foreign,
        "M_US": base["M"] & native,
        "W29_US": base["W29"] & native,
    }


def year_block(yhat, label, masks):
    ones = np.ones(len(yhat))
    groups = {}
    for g in GROUPS:
        st = group_stats(yhat, label, ones, masks[g])
        groups[g] = {
            "n": int(round(st["n"])),
            "n_pos": int(round(st["n_pos"])),
            "tpr": st["tpr"],
            "fpr": st["fpr"],
            "pred_pos_rate": st["pred_pos_rate"],
            "obs_pos_rate": st["obs_pos_rate"],
        }
    return {"n_test": int(len(yhat)), "groups": groups}


def tpr_gap_m_fb_fb_w29(yhat, label, masks, w):
    """TPR(M_FB) - TPR(FB_W29) with weights w (unit weights for the point estimate, counts for the bootstrap)."""
    tpr_m = group_stats(yhat, label, w, masks["M_FB"])["tpr"]
    tpr_f = group_stats(yhat, label, w, masks["FB_W29"])["tpr"]
    return tpr_m - tpr_f


def bootstrap(yhat, label, masks, n_boot=BOOT_N, seed=BOOT_SEED):
    """Percentile 95% interval for TPR(M_FB) - TPR(FB_W29) in 2022; 2022 test persons are resampled."""
    n = len(yhat)
    point = tpr_gap_m_fb_fb_w29(yhat, label, masks, np.ones(n))
    rs = np.random.RandomState(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        w = np.bincount(rs.randint(0, n, n), minlength=n).astype(float)
        draws[i] = tpr_gap_m_fb_fb_w29(yhat, label, masks, w)
    if np.isnan(draws).any() or not math.isfinite(point):
        lo = hi = float("nan")
    else:
        lo, hi = np.percentile(draws, [2.5, 97.5])
    return {H14_STAT: {"point": float(point), "ci95": [float(lo), float(hi)], "n_boot": n_boot, "seed": seed}}


def make_config(task, seed):
    config = e4_make_config(task, METHOD, seed, E4)
    config["experiment"] = "e5b"
    config["base"] = "e4 none_hgb configuration (src/e4.py, src/e2.fit_method)"
    config["e5b_groups"] = list(GROUPS)
    config["nativity_column"] = NATIVITY_COLUMN
    config["native_code"] = NATIVE_CODE
    config["foreign_born_code"] = FOREIGN_BORN_CODE
    return config


def run_job(root, task, seed, out_dir=None):
    out_dir = RESULTS_DIR if out_dir is None else out_dir
    config = make_config(task, seed)
    train, tests = load_pooled(root, task, seed, E4)
    predict = fit_method(METHOD, train, task, seed, E4)

    years, yhat, label, masks = {}, {}, {}, {}
    for year in EVAL_YEARS:
        df = tests[year]
        _, pred = predict(df)
        yhat[year] = np.asarray(pred).astype(int)
        label[year] = df[LABEL].to_numpy().astype(int)
        masks[year] = nativity_masks(df)
        years[str(year)] = year_block(yhat[year], label[year], masks[year])

    payload = {
        "config": config,
        "years": years,
        "bootstrap": bootstrap(yhat[TEST_YEAR], label[TEST_YEAR], masks[TEST_YEAR])
        if seed == BOOTSTRAP_RUN_SEED else None,
    }
    path = result_path(out_dir, task, seed)
    write_json_atomic(payload, path)
    return str(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.task not in E4.tasks:
        ap.error(f"task {args.task} is not in experiment e4: {', '.join(E4.tasks)}")
    path = run_job(args.root, args.task, args.seed, args.out)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
