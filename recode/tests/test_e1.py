import dataclasses
import json
import math

import folktables
import numpy as np
import pandas as pd
import pytest

from src import data, run, summarize_e1
from src.experiments import E0, E1, GROUP_COLUMNS, get_experiment

RACE_NAMES = ("HISP",)


def is_race_name(c):
    return c in RACE_NAMES or c.startswith("RAC")


def _all_e1_columns():
    cols = {"PWGTP", "HISP", "RACWHT", "RACBLK", "RELSHIPP", "STATE"}
    for name in E1.tasks:
        p = getattr(folktables, name)
        cols |= set(p.features) | {p.target}
    return cols - {"RELP", "ST"}


def _raw_frame_e1(rows=2):
    row = {c: 1.0 for c in _all_e1_columns()}
    row.update({"AGEP": 30.0, "PINCP": 20000.0, "WKHP": 40.0, "PWGTP": 10.0, "ESR": 1.0, "PUBCOV": 1.0,
                "HINS2": 1.0, "MIG": 1.0, "JWMNP": 30.0, "POVPIP": 200.0, "PUMA": 100.0, "POWPUMA": 100.0,
                "JWTRNS": 1.0, "RAC1P": 1.0, "RACWHT": 1.0, "RACBLK": 2.0, "HISP": 1.0, "ST": 6.0})
    return pd.DataFrame([dict(row, RAC1P=1.0 + i % 3) for i in range(rows)])


def test_race_inputs_absent_from_every_e1_task():
    for task in E1.tasks:
        features, categorical, numeric = run.model_features(task, E1)
        assert not [c for c in features if is_race_name(c)], task
        assert "RAC1P" not in features
        assert set(categorical) <= set(features), task
        assert set(numeric) <= set(features), task
        assert set(features) | set(categorical) == set(features)
        problem = getattr(folktables, task)
        removed = [c for c in problem.features if c not in features]
        assert set(removed) <= {c for c in problem.features if is_race_name(c)}, task


def test_health_insurance_removes_all_rac_indicators():
    features, _, _ = run.model_features("ACSHealthInsurance", E1)
    removed = set(folktables.ACSHealthInsurance.features) - set(features)
    assert removed == {"RACAIAN", "RACASN", "RACBLK", "RACNH", "RACPI", "RACSOR", "RACWHT"}


def test_e1_models_fit_without_race_columns_for_all_tasks():
    rs = np.random.RandomState(0)
    for task in E1.tasks:
        features, _, _ = run.model_features(task, E1)
        df = pd.DataFrame({c: rs.randint(0, 4, 300).astype(float) for c in features})
        for c in ("RAC1P", "RACWHT", "RACBLK", "HISP", "RACAIAN"):
            df[c] = rs.randint(1, 3, 300)
        y = rs.randint(0, 2, 300)
        for model in run.MODELS:
            est = run.build_model(model, task, 0, E1)
            est.fit(run.design(df, task, E1), y)
            names = list(est.feature_names_in_)
            assert names == features, task
            assert not [c for c in names if is_race_name(c)], task


def test_e1_task_frame_keeps_only_group_race_columns():
    raw = data.normalise_columns(_raw_frame_e1(rows=6))
    for task in E1.tasks:
        out = data.task_frame(raw, task, E1)
        race_cols = [c for c in out.columns if is_race_name(c)]
        assert set(race_cols) == set(GROUP_COLUMNS), task
        assert out["label"].tolist() == [out["label"].iloc[0]] * len(out), task


def test_absent_feature_is_filled_with_minus_one():
    raw = data.normalise_columns(_raw_frame_e1(rows=3)).drop(columns=["JWTR"])
    assert data.absent_features(raw, "ACSTravelTime") == ["JWTR"]
    out = data.task_frame(raw, "ACSTravelTime", E1)
    assert (out["JWTR"] == -1).all()


def test_jwtrns_renamed_to_jwtr_only_when_needed():
    df = pd.DataFrame({"JWTRNS": [1.0], "x": [2.0]})
    assert "JWTR" in data.normalise_columns(df).columns
    both = pd.DataFrame({"JWTRNS": [1.0], "JWTR": [5.0]})
    out = data.normalise_columns(both)
    assert out["JWTR"].tolist() == [5.0] and "JWTRNS" in out.columns


def test_experiment_scope_e0_and_e1():
    assert len(E0.states) == 10 and len(E0.tasks) == 3 and E0.sample_cap == 50000
    assert E0.processed_dir == "processed" and E0.results_dir.name == "e0"
    assert len(E1.states) == 51 and "DC" in E1.states and "PR" not in E1.states
    assert list(E1.states) == sorted(E1.states)
    assert len(E1.tasks) == 7 and E1.sample_cap == 20000
    assert E1.processed_dir == "processed_e1" and E1.results_dir.name == "e1"
    assert get_experiment("e1") is E1 and get_experiment("e0") is E0
    with pytest.raises(ValueError):
        get_experiment("e2")


def test_e0_model_inputs_and_config_unchanged():
    features, categorical, numeric = run.model_features("ACSIncome")
    assert features == ["AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP", "SEX"]
    config = run.make_config("ACSIncome", "hgb", 0)
    assert "experiment" not in config and config["states"] == list(E0.states)
    assert config["sample_cap"] == 50000
    assert run.make_config("ACSIncome", "hgb", 0, E1)["experiment"] == "e1"
    assert len(run.make_config("ACSIncome", "hgb", 1, E1)["states"]) == 51


def test_delta_task_holds_pass_and_fail_cases():
    ci_pos = (0.01, 0.05)
    assert summarize_e1.delta_task_holds([0.03, 0.04, 0.035], ci_pos)
    assert summarize_e1.delta_task_holds([-0.03, -0.04, -0.05], (-0.06, -0.01))
    assert not summarize_e1.delta_task_holds([0.01, 0.015, 0.012], ci_pos)
    assert not summarize_e1.delta_task_holds([0.03, -0.04, 0.035], ci_pos)
    assert not summarize_e1.delta_task_holds([0.03, 0.04, 0.035], (-0.01, 0.05))
    assert not summarize_e1.delta_task_holds([None, 0.03, 0.03], ci_pos)
    assert not summarize_e1.delta_task_holds([0.03, 0.03, 0.03], (None, None))


def test_h1_needs_four_tasks():
    four = {f"t{i}": True for i in range(4)} | {f"u{i}": False for i in range(3)}
    assert summarize_e1.h1_supported(four)
    three = {f"t{i}": True for i in range(3)} | {f"u{i}": False for i in range(4)}
    assert not summarize_e1.h1_supported(three)


def test_h2_pass_and_fail_cases():
    assert summarize_e1.h2_supported(0.03, -0.03)
    assert not summarize_e1.h2_supported(-0.03, -0.03)
    assert not summarize_e1.h2_supported(0.03, 0.03)
    assert not summarize_e1.h2_supported(0.01, -0.03)
    assert not summarize_e1.h2_supported(0.03, -0.01)
    assert not summarize_e1.h2_supported(float("nan"), -0.03)


def _counts(d3_2019=150, d1_2019=150, d3_2021=150, d1_2021=150):
    return {"2019": {"D1": d1_2019, "D3": d3_2019}, "2021": {"D1": d1_2021, "D3": d3_2021},
            "2022": {"D1": 1, "D3": 1}}


def test_state_exclusion_rule():
    assert summarize_e1.state_eligible([_counts(), _counts()])
    assert summarize_e1.state_eligible([_counts(d3_2019=100, d1_2021=100)])
    assert not summarize_e1.state_eligible([_counts(d3_2019=99)])
    assert not summarize_e1.state_eligible([_counts(), _counts(d1_2021=50)])
    assert not summarize_e1.state_eligible([_counts(d3_2021=0)])


def test_spearman_pass_and_fail_cases():
    assert summarize_e1.spearman([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)
    assert summarize_e1.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert math.isnan(summarize_e1.spearman([1, 2], [1, 2]))
    assert math.isnan(summarize_e1.spearman([1, 1, 1], [1, 2, 3]))


def test_h3_needs_two_tasks_at_threshold():
    assert summarize_e1.h3_task_supported({"a": 0.31, "b": 0.35, "c": 0.1})
    assert not summarize_e1.h3_task_supported({"a": 0.31, "b": 0.29})
    assert not summarize_e1.h3_task_supported({"a": 0.9})
    assert not summarize_e1.h3_task_supported({})
    assert not summarize_e1.h3_task_supported({"a": float("nan"), "b": 0.5})


def _state_record(hisp, delta, n_d1=150, n_d3=150):
    years = {y: {"hisp_share": hisp, "n_D1": n_d1, "n_D3": n_d3} for y in ("2019", "2021")}
    return {"years": years, "delta": {"2021": delta}}


def test_state_rows_apply_exclusion_across_seeds():
    results = {}
    for seed in (0, 1, 2):
        states = {"AA": _state_record(0.1, 0.02 * (seed + 1)),
                  "BB": _state_record(0.3, -0.04, n_d3=150 if seed else 90),
                  "CC": _state_record(0.5, 0.05)}
        results[("ACSIncome", "hgb", seed)] = {"states": states}
    rows = summarize_e1.state_rows(results, "ACSIncome")
    assert rows["AA"]["eligible"] and rows["CC"]["eligible"]
    assert not rows["BB"]["eligible"]
    assert rows["AA"]["hisp"] == pytest.approx(0.1)
    assert rows["AA"]["delta"] == pytest.approx(0.04)
    hisp, abs_delta = summarize_e1.h3_inputs(rows)
    assert sorted(hisp) == pytest.approx([0.1, 0.5])
    assert sorted(abs_delta) == pytest.approx([0.04, 0.05])


def test_per_state_results_match_hand_computation():
    rs = np.random.RandomState(3)
    n = 120
    st = {y: np.array(["AA"] * 60 + ["BB"] * 60) for y in (2019, 2021, 2022, 2023)}
    yhat = {y: rs.randint(0, 2, n) for y in st}
    masks = {}
    hisp = {}
    for y in st:
        d1 = rs.rand(n) < 0.6
        masks[y] = {"D1": d1, "D3": d1 & (rs.rand(n) < 0.7), "D2": d1, "B1": ~d1, "B2": ~d1}
        hisp[y] = rs.rand(n) < 0.4
    out = run.per_state_results(st, yhat, masks, hisp, bootstrap=False)
    assert set(out) == {"AA", "BB"}
    idx = st[2021] == "AA"
    base_idx = st[2019] == "AA"
    base = {d: run.dpd(yhat[2019][base_idx], masks[2019][d][base_idx]) for d in ("D1", "D3")}
    later = {d: run.dpd(yhat[2021][idx], masks[2021][d][idx]) for d in ("D1", "D3")}
    expected = (later["D1"] - base["D1"]) - (later["D3"] - base["D3"])
    assert out["AA"]["delta"]["2021"] == pytest.approx(expected)
    assert out["AA"]["years"]["2021"]["n_D1"] == int(masks[2021]["D1"][idx].sum())
    assert out["AA"]["bootstrap"] is None


def test_per_state_bootstrap_interval_is_ordered_and_uses_n_boot():
    rs = np.random.RandomState(5)
    n = 300
    st = {y: np.array(["AA"] * n) for y in (2019, 2021, 2022, 2023)}
    yhat = {y: rs.randint(0, 2, n) for y in st}
    masks = {}
    hisp = {}
    for y in st:
        d1 = rs.rand(n) < 0.5
        masks[y] = {"D1": d1, "D3": d1 & (rs.rand(n) < 0.6), "D2": d1, "B1": ~d1, "B2": ~d1}
        hisp[y] = rs.rand(n) < 0.3
    out = run.per_state_results(st, yhat, masks, hisp, bootstrap=True)["AA"]["bootstrap"]
    ci = out["delta2021_D1_minus_D3"]["ci95"]
    assert ci[0] <= ci[1]
    assert out["delta2021_D1_minus_D3"]["n_boot"] == run.BOOT_N


def _write_synthetic_e1_processed(root, exp, task, n=160):
    features, _, _ = run.model_features(task, exp)
    rs = np.random.RandomState(11)
    for year in run.EVAL_YEARS:
        for state in exp.states:
            df = pd.DataFrame({c: rs.randint(0, 4, n).astype(float) for c in features})
            df["RAC1P"] = rs.randint(1, 4, n)
            df["RACWHT"] = (df["RAC1P"] == 1).astype(int)
            df["RACBLK"] = (df["RAC1P"] == 2).astype(int)
            df["HISP"] = rs.choice([1, 2], n)
            df["label"] = rs.randint(0, 2, n)
            data.write_csv_atomic(df, data.processed_path(root, task, year, state, exp))


def test_e1_run_job_end_to_end_on_synthetic_files(tmp_path):
    exp = dataclasses.replace(E1, states=("AA", "BB"), processed_dir="processed_e1")
    root = tmp_path / "data"
    _write_synthetic_e1_processed(root, exp, "ACSIncome")
    out_dir = tmp_path / "out"
    path = run.run_job(str(root), "ACSIncome", "hgb", 0, str(out_dir), exp)
    with open(path) as f:
        payload = json.load(f)
    assert payload["config"]["experiment"] == "e1"
    assert set(payload["states"]) == {"AA", "BB"}
    assert payload["states"]["AA"]["bootstrap"] is not None
    assert set(payload["states"]["AA"]["delta"]) == {"2021", "2022", "2023"}
    assert payload["bootstrap"] is not None
