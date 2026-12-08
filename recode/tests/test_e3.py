import dataclasses
import json
import math

import folktables
import numpy as np
import pandas as pd
import pytest

from src import data, e3, grid_e3, run, summarize_e3
from src.experiments import E0, E1, E3, GROUP_COLUMNS, get_experiment

ANCESTRY_AND_RACE = ("ANC1P", "ANC2P", "HISP")


def is_race_or_ancestry(c):
    return c in ANCESTRY_AND_RACE or c.startswith("RAC")


def _raw_frame_e3(rows=6):
    names = {"PWGTP", "HISP", "RACWHT", "RACBLK", "RELSHIPP", "STATE", "ANC1P", "ANC2P", "POBP"}
    for task in E3.tasks:
        p = getattr(folktables, task)
        names |= set(p.features) | {p.target}
    names -= {"RELP", "ST"}
    row = {c: 1.0 for c in names}
    row.update({"AGEP": 30.0, "PINCP": 20000.0, "WKHP": 40.0, "PWGTP": 10.0, "ESR": 1.0, "PUBCOV": 1.0,
                "MIG": 1.0, "RAC1P": 1.0, "RACWHT": 1.0, "RACBLK": 2.0, "HISP": 1.0, "ST": 6.0,
                "ANC1P": 402.0, "ANC2P": 999.0, "POBP": 1.0})
    return pd.DataFrame([dict(row, RAC1P=1.0 + i % 3) for i in range(rows)])


def _frame(rac1p, hisp, anc1p, anc2p):
    n = len(rac1p)
    return pd.DataFrame({
        "RAC1P": rac1p, "HISP": hisp, "ANC1P": anc1p, "ANC2P": anc2p,
        "RACWHT": np.zeros(n, dtype=int), "RACBLK": np.zeros(n, dtype=int),
    })


def test_mena_code_lists_match_spec():
    assert len(e3.MENA_CODES) == 21
    for code in (400, 402, 417, 427, 483, 484, 499):
        assert code in e3.MENA_CODES
    assert 431 not in e3.MENA_CODES and 434 not in e3.MENA_CODES
    assert e3.MENA_PLUS_EXTRA == (431, 434)
    assert set(e3.MENA_PLUS_CODES) == set(e3.MENA_CODES) | {431, 434}


def test_group_definitions_on_synthetic_rows():
    df = _frame(
        rac1p=[1, 1, 1, 1, 2, 1, 1, 1],
        hisp=[1, 1, 1, 2, 1, 1, 1, 1],
        anc1p=[402, 999, 999, 999, 465, 999, 999, 999],
        anc2p=[999, 406, 999, 999, 999, 999, 999, 999],
    )
    df.loc[5, "ANC1P"] = 431            # Armenian: in M+ only
    df.loc[6, "ANC2P"] = 431            # Armenian in ANC2P: in M+ only
    df.loc[7, "ANC2P"] = 484            # Chaldean in ANC2P: in M, not in ANC1P
    m = e3.group_masks(df)
    # rows: 0 MENA in ANC1P; 1 MENA in ANC2P; 2 no MENA; 3 Hispanic; 4 Black with MENA ANC1P;
    # 5 Armenian ANC1P; 6 Armenian ANC2P; 7 Chaldean in ANC2P
    assert m["M"].tolist() == [True, True, False, False, True, False, False, True]
    assert m["M_plus"].tolist() == [True, True, False, False, True, True, True, True]
    assert m["D1"].tolist() == [True, True, True, True, False, True, True, True]
    assert m["D3"].tolist() == [True, True, True, False, False, True, True, True]
    assert m["W29"].tolist() == [False, False, True, False, False, True, True, False]
    # W29b uses only ANC1P: row 1 (MENA only in ANC2P) stays in W29b
    assert m["W29b"].tolist() == [False, True, True, False, False, True, True, True]


def test_group_definitions_are_white_non_hispanic_minus_mena():
    rs = np.random.RandomState(4)
    n = 500
    df = _frame(rac1p=rs.randint(1, 4, n), hisp=rs.choice([1, 2, 3], n),
                anc1p=rs.choice([402, 431, 999], n), anc2p=rs.choice([999, 417, 434], n))
    m = e3.group_masks(df)
    assert np.array_equal(m["W29"], m["D3"] & ~m["M"])
    assert np.array_equal(m["W29b"], m["D3"] & ~e3.code_in(df["ANC1P"], e3.MENA_CODES))
    assert not (m["W29"] & m["M"]).any()
    assert np.array_equal(m["D3"], (m["D1"]) & (df["HISP"].to_numpy() == 1))


def test_weighted_dpd_with_unit_weights_matches_run_dpd():
    rs = np.random.RandomState(1)
    yhat = rs.randint(0, 2, 200).astype(float)
    mask = rs.rand(200) < 0.3
    assert e3.group_dpd(yhat, np.ones(200), mask) == pytest.approx(run.dpd(yhat, mask))
    assert math.isnan(e3.group_dpd(yhat, np.ones(200), np.zeros(200, dtype=bool)))


def test_c29_splits_into_hispanic_and_mena_parts():
    rs = np.random.RandomState(2)
    n = 800
    df = _frame(rac1p=rs.randint(1, 4, n), hisp=rs.choice([1, 2], n),
                anc1p=rs.choice([402, 431, 999], n), anc2p=rs.choice([999, 417], n))
    masks = e3.group_masks(df)
    yhat = rs.randint(0, 2, n).astype(float)
    eff, dpd = e3.effects(yhat, np.ones(n), masks)
    assert eff["C29"] == pytest.approx(dpd["W29"] - dpd["D1"])
    assert eff["C29_hisp"] + eff["C29_mena"] == pytest.approx(eff["C29"])
    assert eff["C29_hisp"] == pytest.approx(dpd["D3"] - dpd["D1"])


def test_mena_gap_is_signed_and_uses_w29_as_comparison():
    yhat = np.array([1, 1, 0, 0, 1, 0, 0, 0], dtype=float)
    masks = {
        "M": np.array([1, 1, 0, 0, 0, 0, 0, 0], dtype=bool),
        "M_plus": np.array([1, 1, 0, 0, 0, 0, 1, 0], dtype=bool),
        "D1": np.ones(8, dtype=bool), "D3": np.ones(8, dtype=bool),
        "W29": np.array([0, 0, 1, 0, 1, 1, 0, 1], dtype=bool),
        "W29b": np.array([0, 0, 1, 0, 1, 1, 0, 1], dtype=bool),
        "W29_plus": np.array([0, 0, 1, 0, 0, 1, 0, 1], dtype=bool),
    }
    eff, _ = e3.effects(yhat, np.ones(8), masks)
    # P(yhat=1 | M) = 1, P(yhat=1 | W29) = 1/4 (rows 2, 4, 5, 7 with predictions 0, 1, 0, 0)
    assert eff["G"] == pytest.approx(0.75)
    # G+ compares M+ (rows 0, 1, 6: 2 of 3 positive) with W29+ (rows 2, 5, 7: none positive)
    assert eff["G_plus"] == pytest.approx(2 / 3)
    assert eff["share_M_in_D1"] == pytest.approx(2 / 8)


def test_bootstrap_counts_equal_row_resampling():
    rs = np.random.RandomState(9)
    n = 60
    yhat = rs.randint(0, 2, n).astype(float)
    masks = e3.group_masks(_frame(rac1p=rs.randint(1, 4, n), hisp=rs.choice([1, 2], n),
                                  anc1p=rs.choice([402, 999], n), anc2p=rs.choice([999, 431], n)))
    idx = rs.randint(0, n, n)
    counts = np.bincount(idx, minlength=n).astype(float)
    by_weights, _ = e3.effects(yhat, counts, masks)
    rows = {k: v[idx] for k, v in masks.items()}
    by_rows, _ = e3.effects(yhat[idx], np.ones(n), rows)
    for k in e3.EFFECTS:
        if math.isfinite(by_rows[k]):
            assert by_weights[k] == pytest.approx(by_rows[k]), k


def test_h7_pass_and_fail_cases():
    ci = (0.01, 0.05)
    assert summarize_e3.h7_task_holds([0.03, 0.04, 0.035], ci)
    assert summarize_e3.h7_task_holds([-0.03, -0.04, -0.05], (-0.06, -0.01))
    assert not summarize_e3.h7_task_holds([0.01, 0.015, 0.012], ci)
    assert not summarize_e3.h7_task_holds([0.03, -0.04, 0.035], ci)
    assert not summarize_e3.h7_task_holds([0.03, 0.04, 0.035], (-0.01, 0.05))
    assert not summarize_e3.h7_task_holds([0.03, float("nan"), 0.035], ci)
    assert not summarize_e3.h7_task_holds([0.03, 0.04, 0.035], (None, 0.05))


def test_h8_pass_and_fail_cases():
    ci = (0.01, 0.09)
    big = [1500, 1600, 1700]
    assert summarize_e3.h8_task_holds([0.06, 0.07, 0.08], ci, big)
    assert summarize_e3.h8_task_holds([-0.06, -0.07, -0.08], (-0.09, -0.01), big)
    assert not summarize_e3.h8_task_holds([0.04, 0.045, 0.05], ci, big)
    assert not summarize_e3.h8_task_holds([0.06, -0.07, 0.08], ci, big)
    assert not summarize_e3.h8_task_holds([0.06, 0.07, 0.08], ci, [1500, 999, 1700])
    assert not summarize_e3.h8_task_holds([0.06, 0.07, 0.08], ci, [1500, float("nan"), 1700])
    assert not summarize_e3.h8_task_holds([0.06, 0.07, 0.08], (-0.01, 0.09), big)


def test_h9_pass_and_fail_cases():
    ci = (0.001, 0.02)
    assert summarize_e3.h9_task_holds([0.006, 0.007, 0.008], ci)
    assert summarize_e3.h9_task_holds([-0.006, -0.007, -0.008], (-0.02, -0.001))
    assert not summarize_e3.h9_task_holds([0.004, 0.003, 0.002], ci)
    assert not summarize_e3.h9_task_holds([0.006, 0.007, 0.008], (-0.001, 0.02))
    assert not summarize_e3.h9_task_holds([0.006, float("nan"), 0.008], ci)
    assert not summarize_e3.h9_task_holds([0.006, 0.007, 0.008], (float("nan"), float("nan")))


def test_hypothesis_supported_needs_one_task():
    assert summarize_e3.hypothesis_supported({"a": False, "b": True, "c": False})
    assert not summarize_e3.hypothesis_supported({"a": False, "b": False, "c": False})
    assert not summarize_e3.hypothesis_supported({})


def test_model_inputs_are_e1_inputs_and_never_ancestry_or_race():
    for task in E3.tasks:
        features, categorical, numeric = run.model_features(task, E3)
        assert features == run.model_features(task, E1)[0], task
        assert categorical == run.model_features(task, E1)[1], task
        assert not [c for c in features if is_race_or_ancestry(c)], task
        assert set(categorical) | set(numeric) == set(features), task
    assert "POBP" in run.model_features("ACSIncome", E3)[0]
    assert "POBP" not in run.model_features("ACSPublicCoverage", E3)[0]


def test_fitted_e3_models_never_see_ancestry_columns():
    rs = np.random.RandomState(0)
    for task in E3.tasks:
        features, _, _ = run.model_features(task, E3)
        df = pd.DataFrame({c: rs.randint(0, 4, 300).astype(float) for c in features})
        for c in ("RAC1P", "RACWHT", "RACBLK", "HISP", "ANC1P", "ANC2P"):
            df[c] = rs.randint(1, 3, 300)
        y = rs.randint(0, 2, 300)
        est = run.build_model("hgb", task, 0, E3)
        est.fit(run.design(df, task, E3), y)
        names = list(est.feature_names_in_)
        assert names == features, task
        assert not [c for c in names if is_race_or_ancestry(c)], task


def test_e3_task_frame_keeps_group_and_ancestry_columns():
    raw = data.normalise_columns(_raw_frame_e3(rows=6))
    for task in E3.tasks:
        out = data.task_frame(raw, task, E3)
        assert set(GROUP_COLUMNS) | {"ANC1P", "ANC2P", "POBP"} <= set(out.columns), task
        assert out["ANC1P"].tolist() == [402] * len(out), task


def test_e3_task_frame_requires_ancestry_columns():
    raw = data.normalise_columns(_raw_frame_e3(rows=3)).drop(columns=["ANC2P"])
    with pytest.raises(ValueError, match="ANC2P"):
        data.task_frame(raw, "ACSIncome", E3)


def test_e1_and_e0_settings_unchanged_by_e3():
    assert E1.years == (2019, 2021, 2022, 2023) and E1.extra_columns == ()
    assert E0.years == (2019, 2021, 2022, 2023) and E0.extra_columns == ()
    assert E1.processed_dir == "processed_e1" and E0.processed_dir == "processed"
    config = run.make_config("ACSIncome", "hgb", 0, E1)
    assert set(config) == {"spec_version", "task", "model", "seed", "train_year", "eval_years", "states",
                           "sample_cap", "sample_seed", "train_frac", "threshold", "features",
                           "categorical", "numeric", "bootstrap", "experiment"}
    assert config["eval_years"] == [2019, 2021, 2022, 2023]
    assert "experiment" not in run.make_config("ACSIncome", "hgb", 0)


def test_e3_scope_and_registry():
    assert len(E3.states) == 51 and "DC" in E3.states and "PR" not in E3.states
    assert E3.tasks == ("ACSIncome", "ACSPublicCoverage", "ACSIncomePovertyRatio")
    assert E3.years == (2019, 2023) and E3.sample_cap == 20000
    assert E3.processed_dir == "processed_e3" and E3.results_dir.name == "e3"
    assert get_experiment("e3") is E3
    assert E3.race_rule == "prefix" and E3.per_state is False


def test_prepare_for_e3_uses_its_years_and_skips_done_pairs(tmp_path, monkeypatch):
    exp = dataclasses.replace(E3, states=("CA", "DC"))
    calls = []

    def fake_download(root, year, state):
        calls.append((year, state))
        return _raw_frame_e3(rows=6)

    monkeypatch.setattr(data, "download_state", fake_download)
    root = tmp_path / "data"
    assert data.prepare(root, exp) == 2 * 2 * 3
    assert sorted(calls) == [(2019, "CA"), (2019, "DC"), (2023, "CA"), (2023, "DC")]
    assert not (root / exp.processed_dir / "ACSIncome_2021_CA.csv").exists()
    calls.clear()
    assert data.prepare(root, exp) == 2 * 2 * 3
    assert calls == []


def _write_synthetic_e3_processed(root, exp, task, n=160):
    features, _, _ = run.model_features(task, exp)
    rs = np.random.RandomState(11)
    for year in exp.years:
        for state in exp.states:
            df = pd.DataFrame({c: rs.randint(0, 4, n).astype(float) for c in features})
            df["RAC1P"] = rs.randint(1, 4, n)
            df["RACWHT"] = (df["RAC1P"] == 1).astype(int)
            df["RACBLK"] = (df["RAC1P"] == 2).astype(int)
            df["HISP"] = rs.choice([1, 2], n)
            df["ANC1P"] = rs.choice([402, 431, 999], n)
            df["ANC2P"] = rs.choice([999, 417, 434], n)
            df["POBP"] = rs.randint(0, 5, n)
            df["label"] = rs.randint(0, 2, n)
            data.write_csv_atomic(df, data.processed_path(root, task, year, state, exp))


def test_e3_run_job_end_to_end_on_synthetic_files(tmp_path):
    exp = dataclasses.replace(E3, states=("AA", "BB"))
    root = tmp_path / "data"
    _write_synthetic_e3_processed(root, exp, "ACSIncome")
    out_dir = tmp_path / "out"
    path = e3.run_job(str(root), "ACSIncome", 0, str(out_dir), exp)
    with open(path) as f:
        payload = json.load(f)
    assert payload["config"]["experiment"] == "e3"
    assert payload["config"]["eval_years"] == [2019, 2023]
    assert set(payload["years"]) == {"2019", "2023"}
    for year in ("2019", "2023"):
        groups = payload["years"][year]["groups"]
        assert set(groups) == set(e3.GROUPS)
        assert groups["M"]["n"] > 0 and groups["W29"]["n"] > 0
        eff = payload["years"][year]["effects"]
        assert eff["C29"] == pytest.approx(eff["C29_hisp"] + eff["C29_mena"])
    boot = payload["bootstrap"]
    assert boot is not None and set(boot["ci95"]) == set(e3.BOOTSTRAP_EFFECTS)
    assert boot["n_boot"] == 1000 and boot["seed"] == 0
    assert payload["config"]["mena_codes"] == list(e3.MENA_CODES)


def test_e3_grid_skips_runs_with_identical_config(tmp_path):
    jobs = grid_e3.pending_jobs(tmp_path)
    assert len(jobs) == len(E3.tasks) * 3
    done_task, done_seed = jobs[0]
    path = e3.results_path(tmp_path, done_task, done_seed)
    with open(path, "w") as f:
        json.dump({"config": e3.make_config(done_task, done_seed)}, f)
    remaining = grid_e3.pending_jobs(tmp_path)
    assert (done_task, done_seed) not in remaining and len(remaining) == len(jobs) - 1
