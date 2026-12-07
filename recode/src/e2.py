"""One run of the constraint experiment (E2): one (task, method, seed) on the E1 data.

Every method is fitted on the pooled 2019 train split of all states, with D1 (White alone, the old coding) as the
sensitive feature, and evaluated on the pooled test split of each year. D1 is recomputed from each year's own race
column, so the post-processing method reads the coding that a deployed system would see.
Usage: python -m src.e2 --task ACSIncome --method eg_lr --seed 0 --root data
"""
import argparse
from pathlib import Path

import numpy as np
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.reductions import DemographicParity, ExponentiatedGradient
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from src.experiments import E1, LABEL, ROOT, SAMPLE_SEED, get_experiment
from src.run import (BOOT_N, BOOT_SEED, EVAL_YEARS, THRESHOLD, TRAIN_FRAC, TRAIN_YEAR, build_model,
                     bootstrap_delta_2021, coding_effect, design, dpd, group_masks, load_split, model_features,
                     write_json_atomic)

SPEC_VERSION = 1
METHODS = ("none_lr", "none_hgb", "eg_lr", "rw_hgb", "to_hgb")
DEFAULT_TASKS = ("ACSIncome", "ACSPublicCoverage")
RESULTS_DIR = ROOT / "results" / "e2"
VAL_FRAC = 0.2
LR_MAX_ITER = 2000
EG_DIFFERENCE_BOUND = 0.01
EG_MAX_ITER = 50
EG_EPS = 0.01
AUC_SOURCE = {
    "none_lr": "predict_proba",
    "none_hgb": "predict_proba",
    "eg_lr": "pmf_predict_column_1",
    "rw_hgb": "predict_proba",
    "to_hgb": "underlying_none_hgb_scores",
}
METHOD_PARAMS = {
    "none_lr": {"lr_max_iter": LR_MAX_ITER},
    "none_hgb": {},
    "eg_lr": {"lr_max_iter": LR_MAX_ITER, "constraint": "demographic_parity",
              "difference_bound": EG_DIFFERENCE_BOUND, "eg_max_iter": EG_MAX_ITER, "eg_eps": EG_EPS,
              "threshold_on_pmf": THRESHOLD},
    "rw_hgb": {"weights": "kamiran_calders_D1_2019_train"},
    "to_hgb": {"val_frac": VAL_FRAC, "constraint": "demographic_parity", "predict_method": "predict_proba",
               "underlying": "none_hgb trained on the remaining 80 percent of the 2019 train split",
               "auc_source": "underlying scores"},
}


def reweighing_weights(group, label):
    """Kamiran and Calders weights P(g) P(y) / P(g, y) for each person, from the given group and label arrays."""
    group = np.asarray(group).astype(int)
    label = np.asarray(label).astype(int)
    n = len(label)
    joint = np.zeros((2, 2))
    np.add.at(joint, (group, label), 1.0)
    joint /= n
    p_group = joint.sum(axis=1)
    p_label = joint.sum(axis=0)
    return p_group[group] * p_label[label] / joint[group, label]


def validation_split(n, seed):
    """(fit indices, validation indices): the validation part is VAL_FRAC of the rows, drawn with RandomState(seed)."""
    perm = np.random.RandomState(seed).permutation(n)
    n_val = int(round(VAL_FRAC * n))
    return perm[n_val:], perm[:n_val]


def _threshold(proba):
    return (np.asarray(proba) >= THRESHOLD).astype(int)


def fit_method(method, train, task, seed, exp=E1):
    """Fit one method on the 2019 train split. Returns predict(df) -> (scores, yhat) for any year's test frame.
    scores is the score used for AUC; yhat is the 0/1 prediction used for accuracy and DPD."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method}")
    X = design(train, task, exp)
    y = train[LABEL].to_numpy()
    s = group_masks(train)["D1"].astype(int)

    if method in ("none_lr", "none_hgb"):
        model = "lr" if method == "none_lr" else "hgb"
        est = build_model(model, task, seed, exp).fit(X, y)

        def predict(df):
            proba = est.predict_proba(design(df, task, exp))[:, 1]
            return proba, _threshold(proba)
        return predict

    if method == "eg_lr":
        pipe = build_model("lr", task, seed, exp)
        weight_arg = f"{pipe.steps[-1][0]}__sample_weight"
        eg = ExponentiatedGradient(
            pipe,
            DemographicParity(difference_bound=EG_DIFFERENCE_BOUND),
            max_iter=EG_MAX_ITER, eps=EG_EPS, sample_weight_name=weight_arg)
        eg.fit(X, y, sensitive_features=s)

        def predict(df):
            proba = eg._pmf_predict(design(df, task, exp))[:, 1]
            return proba, _threshold(proba)
        return predict

    if method == "rw_hgb":
        weights = reweighing_weights(s, y)
        est = HistGradientBoostingClassifier(random_state=seed).fit(X, y, sample_weight=weights)

        def predict(df):
            proba = est.predict_proba(design(df, task, exp))[:, 1]
            return proba, _threshold(proba)
        return predict

    fit_idx, val_idx = validation_split(len(y), seed)
    base = HistGradientBoostingClassifier(random_state=seed).fit(X.iloc[fit_idx], y[fit_idx])
    post = ThresholdOptimizer(estimator=base, constraints="demographic_parity", prefit=True,
                              predict_method="predict_proba")
    post.fit(X.iloc[val_idx], y[val_idx], sensitive_features=s[val_idx])

    def predict(df):
        Xd = design(df, task, exp)
        scores = base.predict_proba(Xd)[:, 1]
        s_year = group_masks(df)["D1"].astype(int)
        yhat = post.predict(Xd, sensitive_features=s_year, random_state=seed)
        return scores, np.asarray(yhat).astype(int)
    return predict


def make_config(task, method, seed, exp=E1):
    features, categorical, numeric = model_features(task, exp)
    return {
        "spec_version": SPEC_VERSION,
        "experiment": "e2",
        "task": task,
        "method": method,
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
        "sensitive": "D1",
        "method_params": METHOD_PARAMS[method],
        "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED} if seed == 0 else None,
    }


def result_path(out_dir, task, method, seed):
    return Path(out_dir) / f"{task}__{method}__s{seed}.json"


def year_metrics(df, scores, yhat):
    y = df[LABEL].to_numpy()
    masks = group_masks(df)
    return {
        "n_test": int(len(df)),
        "auc": float(roc_auc_score(y, scores)),
        "acc": float(accuracy_score(y, yhat)),
        "pos_rate_pred": float(np.mean(yhat)),
        "dpd": {d: dpd(yhat, masks[d]) for d in ("D1", "D2", "D3")},
    }, masks


def run_job(root, task, method, seed, out_dir=None, exp=E1):
    out_dir = RESULTS_DIR if out_dir is None else out_dir
    config = make_config(task, method, seed, exp)
    train, tests = load_split(root, task, seed, exp)
    predict = fit_method(method, train, task, seed, exp)

    years, masks_by_year, yhat_by_year, dpd_by_year = {}, {}, {}, {}
    for year in EVAL_YEARS:
        df = tests[year]
        scores, yhat = predict(df)
        metrics, masks = year_metrics(df, scores, yhat)
        years[str(year)] = metrics
        masks_by_year[year] = masks
        yhat_by_year[year] = yhat
        dpd_by_year[year] = metrics["dpd"]

    base = dpd_by_year[TRAIN_YEAR]
    delta = {str(y): coding_effect(dpd_by_year[y], base, "D1") for y in EVAL_YEARS}
    excess = {str(y): dpd_by_year[y]["D1"] - base["D1"] for y in EVAL_YEARS}
    payload = {
        "config": config,
        "auc_source": AUC_SOURCE[method],
        "years": years,
        "delta": delta,
        "excess": excess,
        "bootstrap": bootstrap_delta_2021(yhat_by_year, masks_by_year) if seed == 0 else None,
    }
    path = result_path(out_dir, task, method, seed)
    write_json_atomic(payload, path)
    return str(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--root", default=str(ROOT / "data"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.task not in E1.tasks:
        ap.error(f"task {args.task} is not in the E1 task list: {', '.join(E1.tasks)}")
    path = run_job(args.root, args.task, args.method, args.seed, args.out, get_experiment("e1"))
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
