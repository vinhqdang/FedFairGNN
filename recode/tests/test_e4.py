import dataclasses
import json
import math

import folktables
import numpy as np
import pandas as pd
import pytest

from src import data, e2, e3, e4, grid_e4, run, summarize_e4
from src.experiments import E0, E1, E3, E4, GROUP_COLUMNS, LABEL, get_experiment

NAN = float("nan")
ANC_AND_RACE = ("ANC1P", "ANC2P", "HISP")


def is_race_or_ancestry(c):
    return c in ANC_AND_RACE or c.startswith("RAC")


def _raw_frame(rows=6):
    names = {"PWGTP", "HISP", "RACWHT", "RACBLK", "RELSHIPP", "STATE", "ANC1P", "ANC2P", "POBP"}
    for task in E4.tasks:
        p = getattr(folktables, task)
        names |= set(p.features) | {p.target}
    names -= {"RELP", "ST"}
    row = {c: 1.0 for c in names}
    row.update({"AGEP": 30.0, "PINCP": 20000.0, "WKHP": 40.0, "PWGTP": 10.0, "ESR": 1.0, "PUBCOV": 1.0,
                "MIG": 1.0, "RAC1P": 1.0, "RACWHT": 1.0, "RACBLK": 2.0, "HISP": 1.0, "ST": 6.0,
                "ANC1P": 402.0, "ANC2P": 999.0, "POBP": 1.0})
    return pd.DataFrame([dict(row, RAC1P=1.0 + i % 3) for i in range(rows)])


def _write_synthetic_e4(root, exp, task, n=300, seed=21):
    features, _, _ = run.model_features(task, exp)
    rs = np.random.RandomState(seed)
    for year in exp.years:
        for state in exp.states:
            df = pd.DataFrame({c: rs.randint(0, 4, n).astype(float) for c in features})
            df["RAC1P"] = rs.choice([1, 2, 6], n, p=[0.6, 0.2, 0.2])
            df["RACWHT"] = (df["RAC1P"] == 1).astype(int)
            df["RACBLK"] = (df["RAC1P"] == 2).astype(int)
            df["HISP"] = rs.choice([1, 2], n, p=[0.8, 0.2])
            df["ANC1P"] = rs.choice([402, 999], n, p=[0.3, 0.7])
            df["ANC2P"] = rs.choice([999, 417], n, p=[0.8, 0.2])
            df["POBP"] = rs.randint(0, 5, n)
            df[LABEL] = rs.randint(0, 2, n)
            data.write_csv_atomic(df, data.processed_path(root, task, year, state, exp))


# group statistics and the bootstrap arithmetic

def test_tpr_fpr_and_rates_on_known_counts():
    yhat = np.array([1, 1, 0, 0, 1, 0])
    label = np.array([1, 0, 1, 1, 0, 0])
    stats = e4.group_stats(yhat, label, np.ones(6), np.ones(6, dtype=bool))
    assert stats["n"] == 6 and stats["n_pos"] == 3
    assert stats["tpr"] == pytest.approx(1 / 3)
    assert stats["fpr"] == pytest.approx(2 / 3)
    assert stats["pred_pos_rate"] == pytest.approx(0.5)
    assert stats["obs_pos_rate"] == pytest.approx(0.5)


def test_empty_group_gives_nan_rates():
    stats = e4.group_stats(np.array([1, 0]), np.array([1, 0]), np.ones(2), np.zeros(2, dtype=bool))
    assert stats["n"] == 0 and math.isnan(stats["tpr"]) and math.isnan(stats["fpr"])


def test_weighted_dpd_with_unit_weights_matches_run_dpd():
    rs = np.random.RandomState(3)
    yhat = rs.randint(0, 2, 500)
    mask = rs.rand(500) < 0.3
    assert e4.weighted_dpd(yhat, np.ones(500), mask) == pytest.approx(run.dpd(yhat, mask))


def test_bootstrap_counts_equal_row_resampling():
    rs = np.random.RandomState(5)
    yhat = rs.randint(0, 2, 40)
    label = rs.randint(0, 2, 40)
    mask = rs.rand(40) < 0.5
    idx = rs.randint(0, 40, 40)
    w = np.bincount(idx, minlength=40).astype(float)
    by_weight = e4.group_stats(yhat, label, w, mask)
    by_rows = e4.group_stats(yhat[idx], label[idx], np.ones(40), mask[idx])
    for k in by_rows:
        assert by_weight[k] == pytest.approx(by_rows[k])
    assert e4.weighted_dpd(yhat, w, mask) == pytest.approx(e4.weighted_dpd(yhat[idx], np.ones(40), mask[idx]))


# hypotheses: pass, fail and NaN cases

def test_h10_pass_fail_and_nan():
    ci = [-0.2, -0.05]
    assert summarize_e4.h10_holds([-0.12, -0.15, -0.11], [1500, 1600, 1700], [250, 260, 300], ci)
    assert not summarize_e4.h10_holds([-0.05, -0.06, -0.04], [1500, 1600, 1700], [250, 260, 300], ci)
    assert not summarize_e4.h10_holds([-0.2, -0.2, 0.01], [1500, 1600, 1700], [250, 260, 300], ci)
    assert not summarize_e4.h10_holds([-0.12, -0.15, -0.11], [1500, 1600, 1700], [250, 260, 300], [-0.2, 0.01])
    assert not summarize_e4.h10_holds([-0.12, -0.15, -0.11], [1500, 900, 1700], [250, 260, 300], ci)
    assert not summarize_e4.h10_holds([-0.12, -0.15, -0.11], [1500, 1600, 1700], [250, 199, 300], ci)
    assert not summarize_e4.h10_holds([-0.2, NAN, -0.2], [1500, 1600, 1700], [250, 260, 300], ci)
    assert not summarize_e4.h10_holds([-0.2, -0.2, -0.2], [1500, None, 1700], [250, 260, 300], ci)
    assert not summarize_e4.h10_holds([-0.2, -0.2, -0.2], [1500, 1600, 1700], [250, 260, 300], [NAN, NAN])


def test_h11_pass_fail_and_nan():
    ci = [0.01, 0.06]
    assert summarize_e4.h11_holds([0.03, 0.04, 0.035], ci, [0.005, 0.0, 0.01])
    assert not summarize_e4.h11_holds([0.03, 0.04, 0.035], ci, [0.03, 0.03, 0.03])
    assert not summarize_e4.h11_holds([0.01, 0.015, 0.012], ci, [0.0, 0.0, 0.0])
    assert not summarize_e4.h11_holds([0.03, -0.04, 0.035], ci, [0.0, 0.0, 0.0])
    assert not summarize_e4.h11_holds([0.03, 0.04, 0.035], [-0.01, 0.06], [0.0, 0.0, 0.0])
    assert not summarize_e4.h11_holds([0.03, NAN, 0.035], ci, [0.0, 0.0, 0.0])
    assert not summarize_e4.h11_holds([0.03, 0.04, 0.035], [NAN, 0.06], [0.0, 0.0, 0.0])
    assert not summarize_e4.h11_holds([0.03, 0.04, 0.035], ci, [None, 0.0, 0.0])


def test_h12_pass_fail_and_nan():
    ci = [0.005, 0.03]
    assert summarize_e4.h12_holds([0.02, 0.018, 0.03], ci)
    assert not summarize_e4.h12_holds([0.01, 0.012, 0.011], ci)
    assert not summarize_e4.h12_holds([0.02, -0.001, 0.03], ci)
    assert not summarize_e4.h12_holds([0.02, 0.018, 0.03], [-0.001, 0.03])
    assert not summarize_e4.h12_holds([0.02, NAN, 0.03], ci)
    assert not summarize_e4.h12_holds([0.02, 0.018, 0.03], [NAN, NAN])


# scope, configs and input rules

def test_sample_seed_default_keeps_e0_to_e3_unchanged():
    assert E0.sample_seed == 0 and E1.sample_seed == 0 and E3.sample_seed == 0
    assert E4.sample_seed == 1
    df = pd.DataFrame({"x": np.arange(500)})
    assert data.sample_rows(df, cap=100).equals(data.sample_rows(df, cap=100, seed=0))
    assert not data.sample_rows(df, cap=100, seed=1).equals(data.sample_rows(df, cap=100, seed=0))
    assert run.make_config("ACSIncome", "hgb", 0, E1)["sample_seed"] == 0
    assert e3.make_config("ACSIncome", 0, E3)["sample_seed"] == 0
    assert e4.make_config("ACSIncome", "none_hgb", 3, E4)["sample_seed"] == 1


def test_e4_sample_seed_is_passed_by_prepare(tmp_path, monkeypatch):
    seeds = []
    real = data.sample_rows

    def spy(df, cap=data.SAMPLE_CAP, seed=data.SAMPLE_SEED):
        seeds.append(seed)
        return real(df, cap=cap, seed=seed)

    monkeypatch.setattr(data, "sample_rows", spy)
    monkeypatch.setattr(data, "download_state", lambda root, year, state: _raw_frame(rows=6))
    exp = dataclasses.replace(E4, states=("CA",))
    data.prepare(tmp_path / "data", exp)
    assert seeds and set(seeds) == {1}
    seeds.clear()
    data.prepare(tmp_path / "data", dataclasses.replace(E3, states=("CA",), tasks=("ACSIncome", "ACSPublicCoverage")))
    assert seeds and set(seeds) == {0}


def test_e4_scope_and_registry():
    assert E4.years == (2019, 2022)
    assert E4.tasks == ("ACSIncome", "ACSPublicCoverage")
    assert len(E4.states) == 51 and "DC" in E4.states
    assert E4.sample_cap == 20000 and E4.race_rule == "prefix" and E4.per_state is False
    assert E4.extra_columns == ("ANC1P", "ANC2P", "POBP")
    assert E4.processed_dir == "processed_e4" and E4.results_dir.name == "e4"
    assert get_experiment("e4") is E4
    assert set(e4.METHODS) == {"none_hgb", "to_hgb"} and e4.BOOTSTRAP_RUN_SEED == 3


def test_race_and_ancestry_never_inputs_for_e4():
    for task in E4.tasks:
        features, categorical, numeric = run.model_features(task, E4)
        assert not [c for c in features if is_race_or_ancestry(c)], task
        assert not [c for c in categorical + numeric if is_race_or_ancestry(c)], task
        raw = data.normalise_columns(_raw_frame(rows=4))
        out = data.task_frame(raw, task, E4)
        assert set(GROUP_COLUMNS) | {"ANC1P", "ANC2P", "POBP"} <= set(out.columns), task
        assert list(run.design(out, task, E4).columns) == features, task


def test_e4_task_frame_requires_ancestry_columns():
    raw = data.normalise_columns(_raw_frame(rows=3)).drop(columns=["ANC2P"])
    with pytest.raises(ValueError, match="ANC2P"):
        data.task_frame(raw, "ACSIncome", E4)


def test_e4_config_fields_and_bootstrap_only_for_seed_3():
    config = e4.make_config("ACSPublicCoverage", "to_hgb", 3, E4)
    assert config["experiment"] == "e4" and config["eval_years"] == [2019, 2022]
    assert config["bootstrap"] == {"n": 1000, "seed": 0, "run_seed": 3}
    assert e4.make_config("ACSPublicCoverage", "to_hgb", 4, E4)["bootstrap"] is None
    assert config["method_params"] == e2.METHOD_PARAMS["to_hgb"]
    with pytest.raises(ValueError):
        e4.make_config("ACSIncome", "eg_lr", 3, E4)


# end to end on synthetic files

def test_e4_run_job_end_to_end_and_grid_skip(tmp_path):
    exp = dataclasses.replace(E4, states=("AA", "BB"), results_dir=tmp_path / "out")
    root = tmp_path / "data"
    task = "ACSIncome"
    _write_synthetic_e4(root, exp, task)
    out = tmp_path / "out"

    for method in e4.METHODS:
        path = e4.run_job(str(root), task, method, 3, out, exp)
        with open(path) as f:
            payload = json.load(f)
        assert payload["config"] == e4.make_config(task, method, 3, exp)
        assert set(payload["years"]) == {"2019", "2022"}
        for year in payload["years"].values():
            assert set(year["groups"]) == set(e4.GROUPS)
            assert year["groups"]["M"]["n"] > 0 and year["groups"]["M"]["n_pos"] > 0
            assert set(year["dpd"]) == {"D1", "D3"}
        assert payload["changes"]["dpd_change_D3"] == pytest.approx(
            payload["years"]["2022"]["dpd"]["D3"] - payload["years"]["2019"]["dpd"]["D3"])
        assert payload["changes"]["E_D1_2022"] == pytest.approx(
            payload["years"]["2022"]["dpd"]["D1"] - payload["years"]["2019"]["dpd"]["D1"])
        boot = payload["bootstrap"]
        assert boot["n_boot"] == 1000 and boot["seed"] == 0
        assert set(boot["ci95"]) == set(e4.BOOTSTRAP_STATS)

    path = e4.run_job(str(root), task, "none_hgb", 4, out, exp)
    with open(path) as f:
        assert json.load(f)["bootstrap"] is None

    assert grid_e4.pending_jobs(out, (task,), (3, 4), exp) == [(task, "to_hgb", 4)]


# summary on fabricated results

def _payload(task, method, seed, gap, change, e_d1, ci_gap, ci_change, ci_e, m_n=1500, m_pos=300):
    def year(tpr_m, dpd_d1, dpd_d3):
        return {
            "n_test": 6000, "n_pos": 2000, "pos_rate_pred": 0.4,
            "groups": {g: {"n": m_n if g == "M" else 2000, "n_pos": m_pos if g == "M" else 600,
                           "tpr": tpr_m if g == "M" else 0.5, "fpr": 0.2, "pred_pos_rate": 0.4,
                           "obs_pos_rate": 0.3} for g in e4.GROUPS},
            "dpd": {"D1": dpd_d1, "D3": dpd_d3}, "tpr_gap_M_W29": tpr_m - 0.5,
        }
    years = {"2019": year(0.5, 0.05, 0.10), "2022": year(0.5 + gap, 0.05 + e_d1, 0.10 + change)}
    changes = {"tpr_gap_M_W29_2022": gap, "dpd_change_D3": change, "E_D1_2022": e_d1}
    boot = None
    if seed == 3:
        boot = {"n_boot": 1000, "seed": 0, "point": changes,
                "ci95": {"tpr_gap_M_W29_2022": ci_gap, "dpd_change_D3": ci_change, "E_D1_2022": ci_e}}
    return {"config": e4.make_config(task, method, seed, E4), "years": years, "changes": changes,
            "bootstrap": boot}


def _write_fake_results(out, gap=-0.12, change_to=0.04, change_none=0.005, e_to=0.02, ci_gap=(-0.2, -0.05),
                        ci_change=(0.01, 0.06), ci_e=(0.005, 0.03), m_n=1500):
    out.mkdir(parents=True, exist_ok=True)
    for task in E4.tasks:
        for method in e4.METHODS:
            for seed in grid_e4.SEEDS:
                if task == "ACSPublicCoverage" and method == "none_hgb":
                    p = _payload(task, method, seed, gap + 0.01 * (seed - 4), 0.0, 0.0, ci_gap, ci_change,
                                 ci_e, m_n=m_n)
                elif task == "ACSIncome" and method == "to_hgb":
                    p = _payload(task, method, seed, 0.0, change_to + 0.001 * (seed - 4), 0.0, ci_gap,
                                 ci_change, ci_e)
                elif task == "ACSIncome" and method == "none_hgb":
                    p = _payload(task, method, seed, 0.0, change_none, 0.0, ci_gap, ci_change, ci_e)
                else:
                    p = _payload(task, method, seed, 0.0, 0.0, e_to + 0.001 * (seed - 4), ci_gap, ci_change,
                                 ci_e)
                with open(e4.result_path(out, task, method, seed), "w") as f:
                    json.dump(p, f)


def _decision_lines(text):
    return [line.strip() for line in text.splitlines() if line.strip().startswith(("H10 (", "H11 (", "H12 ("))]


def test_summary_reports_all_three_supported(tmp_path, capsys):
    _write_fake_results(tmp_path)
    summarize_e4.main(["--out", str(tmp_path)])
    lines = _decision_lines(capsys.readouterr().out)
    assert len(lines) == 3
    assert all(line.endswith(": SUPPORTED") for line in lines)


def test_summary_fails_hypotheses_on_ci_or_nan(tmp_path, capsys):
    _write_fake_results(tmp_path, ci_e=(-0.01, 0.03), ci_gap=(-0.2, 0.02), change_none=0.035)
    summarize_e4.main(["--out", str(tmp_path)])
    lines = _decision_lines(capsys.readouterr().out)
    assert len(lines) == 3
    assert all(line.endswith(": NOT SUPPORTED") for line in lines)


def test_summary_nan_never_passes(tmp_path, capsys):
    _write_fake_results(tmp_path)
    path = e4.result_path(tmp_path, "ACSPublicCoverage", "none_hgb", 4)
    with open(path) as f:
        payload = json.load(f)
    payload["changes"]["tpr_gap_M_W29_2022"] = None
    with open(path, "w") as f:
        json.dump(payload, f)
    summarize_e4.main(["--out", str(tmp_path)])
    lines = _decision_lines(capsys.readouterr().out)
    assert lines[0].endswith(": NOT SUPPORTED")


def test_summary_rejects_stale_config(tmp_path):
    _write_fake_results(tmp_path)
    path = e4.result_path(tmp_path, "ACSIncome", "to_hgb", 5)
    with open(path) as f:
        payload = json.load(f)
    payload["config"]["sample_seed"] = 0
    with open(path, "w") as f:
        json.dump(payload, f)
    with pytest.raises(SystemExit):
        summarize_e4.main(["--out", str(tmp_path)])
