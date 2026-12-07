import dataclasses
import json
import math

import folktables
import numpy as np
import pandas as pd
import pytest
from fairlearn.postprocessing import ThresholdOptimizer

from src import data, e2, grid_e2, summarize_e2
from src.experiments import E1, GROUP_COLUMNS, LABEL
from src.run import build_model, design, group_masks, model_features

YEARS = (2019, 2021, 2022, 2023)


def is_race_name(c):
    return c == "HISP" or c.startswith("RAC")


def test_reweighing_weights_formula():
    g = np.array([1, 1, 1, 0, 0, 0, 0, 1, 0, 1])
    y = np.array([1, 0, 1, 0, 0, 1, 0, 0, 1, 1])
    w = e2.reweighing_weights(g, y)
    n = len(g)
    for i in range(n):
        p_g = np.mean(g == g[i])
        p_y = np.mean(y == y[i])
        p_gy = np.mean((g == g[i]) & (y == y[i]))
        assert w[i] == pytest.approx(p_g * p_y / p_gy)
    for gv in (0, 1):
        for yv in (0, 1):
            cell = (g == gv) & (y == yv)
            assert w[cell].sum() / n == pytest.approx(np.mean(g == gv) * np.mean(y == yv))


def test_validation_split_is_a_partition_of_the_right_size():
    fit_idx, val_idx = e2.validation_split(100, seed=3)
    assert len(val_idx) == 20 and len(fit_idx) == 80
    assert set(fit_idx) | set(val_idx) == set(range(100))
    assert not set(fit_idx) & set(val_idx)


def test_h4_pass_and_fail_cases():
    ci_ok = [0.01, 0.05]
    holds = {"A": summarize_e2.h4_task_holds([0.03, 0.04, 0.05], ci_ok),
             "B": summarize_e2.h4_task_holds([-0.03, -0.04, -0.05], [-0.05, -0.01])}
    assert holds == {"A": True, "B": True}
    assert summarize_e2.h4_supported(holds)
    assert not summarize_e2.h4_supported({"A": True, "B": False})
    assert not summarize_e2.h4_task_holds([0.03, -0.04, 0.05], ci_ok)
    assert not summarize_e2.h4_task_holds([0.01, 0.01, 0.01], ci_ok)
    assert not summarize_e2.h4_task_holds([0.03, 0.04, 0.05], [-0.01, 0.05])
    assert not summarize_e2.h4_task_holds([0.03, float("nan"), 0.05], ci_ok)
    assert not summarize_e2.h4_task_holds([0.03, 0.04, 0.05], [float("nan"), 0.05])
    assert not summarize_e2.h4_task_holds([0.03, 0.04, 0.05], [None, 0.05])


def test_h5_pass_and_fail_cases():
    passing = {"A": (0.03, 0.05), "B": (-0.04, 0.05)}
    assert summarize_e2.h5_method_ok(passing)
    assert not summarize_e2.h5_method_ok({"A": (0.01, 0.05), "B": (0.03, 0.05)})
    assert not summarize_e2.h5_method_ok({"A": (float("nan"), 0.05), "B": (0.03, 0.05)})
    assert summarize_e2.h5_supported({"eg_lr": passing, "rw_hgb": passing, "to_hgb": passing})
    assert not summarize_e2.h5_supported({"eg_lr": passing, "rw_hgb": {"A": (0.0, 0.05), "B": (0.01, 0.05)}})
    assert not summarize_e2.h5_supported({})


def test_h6_pass_and_fail_cases():
    passing = {"A": {"to_hgb": 0.05, "rw_hgb": 0.02, "eg_lr": 0.01},
               "B": {"to_hgb": -0.06, "rw_hgb": 0.01, "eg_lr": 0.02}}
    assert summarize_e2.h6_supported(passing)
    failing = {"A": passing["A"], "B": {"to_hgb": 0.01, "rw_hgb": 0.02, "eg_lr": 0.01}}
    assert not summarize_e2.h6_supported(failing)
    nan_case = {"A": passing["A"], "B": {"to_hgb": float("nan"), "rw_hgb": 0.01, "eg_lr": 0.02}}
    assert not summarize_e2.h6_supported(nan_case)


def test_race_variables_are_never_inputs():
    for task in E1.tasks:
        features, categorical, numeric = model_features(task, E1)
        assert not [c for c in features if is_race_name(c)], task
        assert not [c for c in e2.make_config(task, "to_hgb", 0)["features"] if is_race_name(c)], task
        assert set(categorical) | set(numeric) == set(features), task


def _synthetic_frame(rng, n, task, flip=False):
    problem = getattr(folktables, task)
    rac1p = rng.choice([1, 2, 6], n, p=[0.6, 0.2, 0.2])
    if flip:
        rac1p = np.where(rac1p == 1, 2, np.where(rac1p == 2, 1, rac1p))
    out = {}
    for c in problem.features:
        if not E1.excludes_input(c):
            out[c] = rng.randint(0, 5, n).astype(float)
    out["RAC1P"] = rac1p.astype(float)
    out["RACWHT"] = ((rac1p == 1) | (rng.rand(n) < 0.05)).astype(float)
    out["RACBLK"] = (rac1p == 2).astype(float)
    out["HISP"] = rng.choice([1.0, 2.0], n, p=[0.8, 0.2])
    logit = 0.8 * (rac1p == 1) + 0.4 * out[problem.features[0]] - 1.0 + rng.randn(n) * 0.5
    out[LABEL] = (rng.rand(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame(out)


def test_design_drops_race_columns_even_when_present():
    rng = np.random.RandomState(0)
    df = _synthetic_frame(rng, 50, "ACSIncome")
    X = design(df, "ACSIncome", E1)
    assert not [c for c in X.columns if is_race_name(c)]
    est = build_model("hgb", "ACSIncome", 0, E1).fit(X, df[LABEL].to_numpy())
    assert not [c for c in est.feature_names_in_ if is_race_name(c)]


def test_to_hgb_predicts_with_test_year_d1(monkeypatch):
    rng = np.random.RandomState(1)
    train = _synthetic_frame(rng, 400, "ACSIncome")
    test = _synthetic_frame(rng, 200, "ACSIncome", flip=True)
    calls = []

    class Spy(ThresholdOptimizer):
        def predict(self, X, *, sensitive_features, random_state=None):
            calls.append(np.asarray(sensitive_features).copy())
            return super().predict(X, sensitive_features=sensitive_features, random_state=random_state)

    monkeypatch.setattr(e2, "ThresholdOptimizer", Spy)
    predict = e2.fit_method("to_hgb", train, "ACSIncome", seed=0, exp=E1)
    predict(test)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], group_masks(test)["D1"].astype(int))
    assert not np.array_equal(calls[0], group_masks(train)["D1"].astype(int))


def test_reweighing_uses_train_d1_and_label():
    rng = np.random.RandomState(2)
    train = _synthetic_frame(rng, 300, "ACSIncome")
    s = group_masks(train)["D1"].astype(int)
    y = train[LABEL].to_numpy()
    w = e2.reweighing_weights(s, y)
    assert w.shape == (300,) and np.all(np.isfinite(w)) and np.all(w > 0)


def _write_tiny_processed(root, exp, task, rng, n=300):
    problem = getattr(folktables, task)
    for year in YEARS:
        for state in exp.states:
            df = _synthetic_frame(rng, n, task)
            cols = [c for c in problem.features if not exp.excludes_input(c)] + list(GROUP_COLUMNS) + [LABEL]
            path = data.processed_path(root, task, year, state, exp)
            path.parent.mkdir(parents=True, exist_ok=True)
            df[cols].to_csv(path, index=False)


def test_end_to_end_all_methods_on_synthetic_data(tmp_path):
    exp = dataclasses.replace(E1, states=("CA", "TX"), results_dir=tmp_path / "e2")
    task = "ACSIncome"
    _write_tiny_processed(tmp_path, exp, task, np.random.RandomState(4))
    out = tmp_path / "e2"

    for method in e2.METHODS:
        path = e2.run_job(tmp_path, task, method, 0, out, exp)
        with open(path) as f:
            payload = json.load(f)
        assert payload["config"] == e2.make_config(task, method, 0, exp)
        assert set(payload["years"]) == {"2019", "2021", "2022", "2023"}
        for y in payload["years"].values():
            assert math.isfinite(y["auc"]) and math.isfinite(y["acc"])
            assert set(y["dpd"]) == {"D1", "D2", "D3"}
        assert payload["delta"]["2019"] == pytest.approx(0.0)
        assert payload["excess"]["2019"] == pytest.approx(0.0)
        assert payload["bootstrap"]["delta2021_D1_minus_D3"]["ci95"][0] is not None
        assert payload["auc_source"] == e2.AUC_SOURCE[method]

    e2.run_job(tmp_path, task, "none_hgb", 1, out, exp)
    with open(out / f"{task}__none_hgb__s1.json") as f:
        assert json.load(f)["bootstrap"] is None

    assert grid_e2.pending_jobs(out, (task,), exp, seeds=(0,)) == []
    assert grid_e2.pending_jobs(out, (task,), exp, seeds=(0, 1)) == [
        (task, m, 1) for m in e2.METHODS if m != "none_hgb"]


def test_summary_loads_and_checks_config(tmp_path):
    with pytest.raises(SystemExit):
        summarize_e2.load_results(tmp_path, ("ACSIncome",))


def test_eg_lr_sample_weights_reach_the_logistic_regression_step(monkeypatch):
    from sklearn.linear_model import LogisticRegression

    seen = []
    original_fit = LogisticRegression.fit

    def spy_fit(self, X, y, sample_weight=None):
        seen.append(None if sample_weight is None else np.asarray(sample_weight).copy())
        return original_fit(self, X, y, sample_weight=sample_weight)

    monkeypatch.setattr(LogisticRegression, "fit", spy_fit)
    rng = np.random.RandomState(5)
    train = _synthetic_frame(rng, 300, "ACSIncome")
    e2.fit_method("eg_lr", train, "ACSIncome", seed=0, exp=E1)
    assert len(seen) >= 2
    assert all(w is not None and w.shape == (300,) for w in seen)
    assert any(np.ptp(w) > 0 for w in seen)
