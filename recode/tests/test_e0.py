import numpy as np
import pandas as pd
import pytest

from src import data, run, summarize


def test_dpd_hand_made():
    assert run.dpd([1, 1, 0, 0], [True, True, False, False]) == pytest.approx(1.0)
    assert run.dpd([1, 0, 0, 1], [True, True, False, False]) == pytest.approx(0.0)
    yhat = [1, 0, 1, 1, 0, 0]
    mask = [True, True, True, False, False, False]
    assert run.dpd(yhat, mask) == pytest.approx(abs(2 / 3 - 1 / 3))


def test_dpd_empty_group_is_nan():
    assert np.isnan(run.dpd([1, 0], [False, False]))
    assert np.isnan(run.dpd([1, 0], [True, True]))


def test_group_definitions_on_hand_made_frame():
    df = pd.DataFrame({
        "RAC1P": [1, 1, 2, 1, 6],
        "RACWHT": [1, np.nan, np.nan, 1, np.nan],
        "RACBLK": [np.nan, np.nan, 1, np.nan, np.nan],
        "HISP": [1, 2, 1, 2, 1],
    })
    masks = run.group_masks(df)
    assert masks["D1"].tolist() == [True, True, False, True, False]
    assert masks["D2"].tolist() == [True, False, False, True, False]
    assert masks["D3"].tolist() == [True, False, False, False, False]
    assert masks["B1"].tolist() == [False, False, True, False, False]
    assert masks["B2"].tolist() == [False, False, True, False, False]


def test_coding_effect_and_spread():
    base = {"D1": 0.10, "D2": 0.12, "D3": 0.05, "B1": 0.2, "B2": 0.2}
    later = {"D1": 0.15, "D2": 0.12, "D3": 0.07, "B1": 0.2, "B2": 0.2}
    assert run.coding_effect(later, base, "D1") == pytest.approx(0.03)
    assert run.coding_effect(later, base, "D3") == pytest.approx(0.0)
    assert run.definition_spread(base) == pytest.approx(0.07)
    assert run.definition_spread(later) == pytest.approx(0.08)


def test_bootstrap_point_matches_coding_effect():
    rs = np.random.RandomState(1)
    n = 400
    yhat = {y: rs.randint(0, 2, n) for y in (2019, 2021)}
    masks = {}
    for y in (2019, 2021):
        d1 = rs.rand(n) < 0.6
        d3 = d1 & (rs.rand(n) < 0.7)
        masks[y] = {"D1": d1, "D3": d3, "D2": d1, "B1": ~d1, "B2": ~d1}
    out = run.bootstrap_delta_2021(yhat, masks, n_boot=50, seed=0)["delta2021_D1_minus_D3"]
    base = {d: run.dpd(yhat[2019], masks[2019][d]) for d in ("D1", "D3")}
    later = {d: run.dpd(yhat[2021], masks[2021][d]) for d in ("D1", "D3")}
    expected = (later["D1"] - base["D1"]) - (later["D3"] - base["D3"])
    assert out["point"] == pytest.approx(expected)
    assert len(out["ci95"]) == 2 and out["ci95"][0] <= out["ci95"][1]


def test_sign_condition_pass_and_fail():
    big = {2021: [0.03, 0.04, 0.035], 2022: [0.0, 0.0, 0.0], 2023: [0.0, 0.0, 0.0]}
    assert summarize.sign_condition(big)
    flip = {2021: [0.03, -0.04, 0.035], 2022: [0.0, 0.0, 0.0], 2023: [0.0, 0.0, 0.0]}
    assert not summarize.sign_condition(flip)
    small = {2021: [0.01, 0.015, 0.012], 2022: [0.019, 0.019, 0.019], 2023: [0.0, 0.0, 0.0]}
    assert not summarize.sign_condition(small)
    later_only = {2021: [0.0, 0.0, 0.0], 2022: [0.0, 0.0, 0.0], 2023: [-0.05, -0.06, -0.04]}
    assert summarize.sign_condition(later_only)


def test_bootstrap_condition():
    assert summarize.bootstrap_condition((0.01, 0.05))
    assert summarize.bootstrap_condition((-0.05, -0.01))
    assert not summarize.bootstrap_condition((-0.01, 0.05))


def test_premise_rule_two_of_three():
    good = ({2021: [0.03, 0.03, 0.03], 2022: [0, 0, 0], 2023: [0, 0, 0]}, (0.01, 0.04))
    bad_ci = ({2021: [0.03, 0.03, 0.03], 2022: [0, 0, 0], 2023: [0, 0, 0]}, (-0.01, 0.04))
    bad_size = ({2021: [0.001, 0.001, 0.001], 2022: [0, 0, 0], 2023: [0, 0, 0]}, (0.01, 0.04))
    assert summarize.premise_holds({"a": good, "b": good, "c": bad_size})
    assert summarize.premise_holds({"a": good, "b": good, "c": bad_ci})
    assert not summarize.premise_holds({"a": good, "b": bad_ci, "c": bad_size})
    assert not summarize.premise_holds({"a": bad_ci, "b": bad_size, "c": bad_ci})


def test_hispanic_sanity():
    assert summarize.hispanic_sanity_ok({"a": (0.40, 0.20), "b": (0.50, 0.30)})
    assert not summarize.hispanic_sanity_ok({"a": (0.40, 0.20), "b": (0.50, 0.49)})


def test_race_variables_never_model_inputs():
    for task in data.TASKS:
        features, categorical, numeric = run.model_features(task)
        assert not set(features) & set(data.RACE_ETHNICITY), task
        assert set(categorical) <= set(features)
        assert set(numeric) <= set(features)
        assert "SEX" in features
    rs = np.random.RandomState(0)
    for task in data.TASKS:
        features, _, _ = run.model_features(task)
        df = pd.DataFrame({c: rs.randint(0, 4, 200).astype(float) for c in features})
        for c in data.RACE_ETHNICITY:
            df[c] = rs.randint(1, 3, 200)
        df[data.LABEL] = rs.randint(0, 2, 200)
        for model in run.MODELS:
            est = run.build_model(model, task, 0)
            est.fit(run.design(df, task), df[data.LABEL])
            names = list(est.feature_names_in_)
            assert names == features
            assert not set(names) & set(data.RACE_ETHNICITY)


def _raw_frame(extra=None):
    from folktables import ACSEmployment, ACSIncome, ACSPublicCoverage
    cols = set()
    for p in (ACSIncome, ACSEmployment, ACSPublicCoverage):
        cols |= set(p.features) | {p.target}
    cols |= {"PWGTP", "HISP", "RACWHT", "RACBLK", "RELSHIPP"}
    cols -= {"RELP"}
    row = {c: 1.0 for c in cols}
    row.update({"AGEP": 30.0, "PINCP": 60000.0, "WKHP": 40.0, "PWGTP": 10.0, "ESR": 1.0,
                "PUBCOV": 1.0, "HISP": 1.0, "RAC1P": 1.0, "RACWHT": 1.0, "RACBLK": 2.0})
    rows = [dict(row), dict(row, PINCP=40000.0, ESR=3.0, PUBCOV=2.0, RAC1P=2.0, RACBLK=1.0, HISP=2.0)]
    if extra:
        rows += [dict(row, **e) for e in extra]
    return pd.DataFrame(rows)


def test_normalise_renames_relshipp():
    df = data.normalise_columns(_raw_frame())
    assert "RELP" in df.columns and "RELSHIPP" not in df.columns


def test_normalise_renames_state_to_st():
    df = data.normalise_columns(_raw_frame().rename(columns={"ST": "STATE"}))
    assert "ST" in df.columns and "STATE" not in df.columns


def test_task_frame_applies_filters_and_labels():
    extra = [
        {"AGEP": 10.0},
        {"PINCP": 20000.0, "PUBCOV": 1.0, "ESR": 2.0},
        {"PINCP": 20000.0, "PUBCOV": 2.0, "AGEP": 70.0},
    ]
    raw = data.normalise_columns(_raw_frame(extra=extra))
    inc = data.task_frame(raw, "ACSIncome")
    assert len(inc) == 4
    assert inc[data.LABEL].tolist() == [1, 0, 0, 0]
    assert {"RAC1P", "RACWHT", "RACBLK", "HISP"} <= set(inc.columns)
    emp = data.task_frame(raw, "ACSEmployment")
    assert emp[data.LABEL].tolist() == [1, 0, 1, 0, 1]
    pub = data.task_frame(raw, "ACSPublicCoverage")
    assert pub[data.LABEL].tolist() == [1]


def test_sample_rows_cap_and_determinism():
    df = pd.DataFrame({"x": range(100)})
    a = data.sample_rows(df, cap=10)
    b = data.sample_rows(df, cap=10)
    assert len(a) == 10
    assert a["x"].tolist() == b["x"].tolist()
    assert len(data.sample_rows(df, cap=500)) == 100


def test_bootstrap_nan_draws_give_nan_interval():
    n = 50
    yhat = {y: np.ones(n, dtype=int) for y in (2019, 2021)}
    d1 = np.zeros(n, dtype=bool)
    d1[:3] = True
    masks = {y: {"D1": d1.copy(), "D3": d1.copy(), "D2": d1.copy(), "B1": d1.copy(), "B2": d1.copy()}
             for y in (2019, 2021)}
    out = run.bootstrap_delta_2021(yhat, masks, n_boot=200, seed=0)["delta2021_D1_minus_D3"]
    assert np.isnan(out["ci95"]).all()
    assert not summarize.bootstrap_condition(out["ci95"])


def test_none_values_never_pass():
    assert not summarize.bootstrap_condition([None, None])
    assert not summarize.bootstrap_condition([None, 0.5])
    assert not summarize.sign_condition({y: [summarize._num(None)] * 3 for y in (2021, 2022, 2023)})
    assert not summarize.hispanic_sanity_ok({"a": (0.4, float("nan"))})
