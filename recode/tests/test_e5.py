import dataclasses
import json
import math

import folktables
import numpy as np
import pandas as pd
import pytest

from src import data, e4, e5a, e5b, grid_e5, run, summarize_e5
from src.experiments import E0, E1, E3, E4, E5A, LABEL, ROOT, get_experiment

NAN = float("nan")


def _raw_frame(task, rows=8):
    p = getattr(folktables, task)
    names = set(p.features) | {p.target, "PWGTP", "HISP", "RACWHT", "RACBLK", "ANC1P", "ANC2P", "POBP"}
    row = {c: 1.0 for c in names}
    row.update({"AGEP": 30.0, "PINCP": 20000.0, "WKHP": 40.0, "PWGTP": 10.0, "ESR": 1.0, "PUBCOV": 1.0,
                "MIG": 1.0, "ST": 6.0, "HISP": 1.0, "RACWHT": 1.0, "RACBLK": 2.0, "ANC1P": 402.0,
                "ANC2P": 999.0, "POBP": 1.0})
    return pd.DataFrame([dict(row, RAC1P=1.0 + i % 3) for i in range(rows)])


def _write_synthetic(root, exp, task, n=200, seed=7):
    """Processed files with the columns the experiment stores, written for every (year, state) of exp."""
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
            df["NATIVITY"] = rs.choice([1, 2], n)
            df["PWGTP"] = rs.randint(1, 50, n)
            df["N_f"] = 500
            df[LABEL] = rs.randint(0, 2, n)
            data.write_csv_atomic(df, data.processed_path(root, task, year, state, exp))


# the E0-E4 settings are unchanged by E5

def test_e0_to_e4_settings_unchanged():
    expected = {
        "e0": dict(processed_dir="processed", sample_cap=50000, years=(2019, 2021, 2022, 2023), extra_columns=(),
                   sample_seed=0, race_rule="e0_set", per_state=False, record_filtered_count=False),
        "e1": dict(processed_dir="processed_e1", sample_cap=20000, years=(2019, 2021, 2022, 2023),
                   extra_columns=(), sample_seed=0, race_rule="prefix", per_state=True,
                   record_filtered_count=False),
        "e3": dict(processed_dir="processed_e3", sample_cap=20000, years=(2019, 2023),
                   extra_columns=("ANC1P", "ANC2P", "POBP"), sample_seed=0, race_rule="prefix", per_state=False,
                   record_filtered_count=False),
        "e4": dict(processed_dir="processed_e4", sample_cap=20000, years=(2019, 2022),
                   extra_columns=("ANC1P", "ANC2P", "POBP"), sample_seed=1, race_rule="prefix", per_state=False,
                   record_filtered_count=False),
    }
    for name, values in expected.items():
        exp = get_experiment(name)
        for attr, value in values.items():
            assert getattr(exp, attr) == value, (name, attr)
    assert E0.results_dir == ROOT / "results" / "e0"
    assert E4.results_dir == ROOT / "results" / "e4"


def test_e5a_settings():
    assert E5A.years == (2019, 2021)
    assert E5A.tasks == ("ACSIncome", "ACSPublicCoverage")
    assert E5A.extra_columns == ("PWGTP",)
    assert E5A.sample_seed == 0 and E5A.sample_cap == 20000
    assert E5A.processed_dir == "processed_e5a"
    assert E5A.results_dir == ROOT / "results" / "e5a"
    assert E5A.record_filtered_count is True
    assert get_experiment("e5a") is E5A


def test_e4_and_e0_configs_do_not_mention_e5():
    e0_config = run.make_config("ACSIncome", "hgb", 0, E0)
    assert "experiment" not in e0_config and e0_config["sample_seed"] == 0
    e4_config = e4.make_config("ACSPublicCoverage", "none_hgb", 3, E4)
    assert e4_config["experiment"] == "e4" and e4_config["sample_seed"] == 1
    assert "PWGTP" not in e4_config["features"] and "PWGTP" not in e4_config["numeric"]


def test_e0_to_e4_frames_have_no_filtered_count():
    raw = _raw_frame("ACSIncome")
    for exp in (E0, E1, E3, E4):
        frame = data.task_frame(raw, "ACSIncome", exp)
        assert data.FILTERED_COUNT not in frame.columns and "PWGTP" not in frame.columns


# weights and weighted DPD

def test_person_weight_formula():
    w = e5a.person_weight([10.0, 20.0], [1000, 1000], 500)
    assert w == pytest.approx([20.0, 40.0])


def test_person_weight_equals_pwgtp_when_all_filtered_persons_are_sampled():
    assert e5a.person_weight([7.0, 9.0], [300, 300], 300) == pytest.approx([7.0, 9.0])


def test_weights_sum_to_scaled_population_total():
    rs = np.random.RandomState(4)
    pwgtp = rs.randint(1, 100, 400).astype(float)
    w = e5a.person_weight(pwgtp, 5000, 400)
    assert w.sum() == pytest.approx(pwgtp.sum() * 5000 / 400)


def test_person_weight_rejects_empty_sample():
    with pytest.raises(ValueError):
        e5a.person_weight([1.0], [10], 0)


def test_file_weights_uses_rows_in_file_as_n():
    df = pd.DataFrame({"PWGTP": [10, 20, 30], "N_f": [900, 900, 900]})
    assert e5a.file_weights(df) == pytest.approx([3000.0, 6000.0, 9000.0])


def test_file_weights_requires_both_columns():
    with pytest.raises(ValueError):
        e5a.file_weights(pd.DataFrame({"PWGTP": [1, 2]}))


def test_weighted_dpd_with_unit_weights_matches_unweighted_dpd():
    rs = np.random.RandomState(3)
    yhat = rs.randint(0, 2, 500)
    mask = rs.rand(500) < 0.3
    assert e4.weighted_dpd(yhat, np.ones(500), mask) == pytest.approx(run.dpd(yhat, mask))


def test_weighted_dpd_uses_the_weights():
    yhat = np.array([1, 0, 0, 0])
    mask = np.array([True, True, False, False])
    w = np.array([1.0, 3.0, 1.0, 1.0])
    # inside: (1*1 + 3*0) / 4 = 0.25; outside: 0
    assert e4.weighted_dpd(yhat, w, mask) == pytest.approx(0.25)


def test_weighted_dpd_empty_group_is_nan():
    assert math.isnan(e4.weighted_dpd(np.array([1, 0]), np.ones(2), np.zeros(2, dtype=bool)))


def test_resampled_persons_keep_their_weights():
    rs = np.random.RandomState(0)
    n = 60
    yhat = rs.randint(0, 2, n)
    mask = rs.rand(n) < 0.4
    w = rs.uniform(1, 10, n)
    idx = rs.randint(0, n, n)
    counts = np.bincount(idx, minlength=n).astype(float)
    assert e4.weighted_dpd(yhat[idx], w[idx], mask[idx]) == pytest.approx(
        e4.weighted_dpd(yhat, w * counts, mask))


def test_bootstrap_point_is_the_weighted_coding_effect():
    rs = np.random.RandomState(9)
    yhat = {2019: rs.randint(0, 2, 200), 2021: rs.randint(0, 2, 200)}
    weights = {2019: rs.uniform(1, 5, 200), 2021: rs.uniform(1, 5, 200)}
    masks = {y: {"D1": rs.rand(200) < 0.6, "D3": rs.rand(200) < 0.3} for y in yhat}
    boot = e5a.bootstrap_delta(yhat, weights, masks, n_boot=20, seed=0)[e5a.DELTA_KEY]
    dpd_y = {d: e4.weighted_dpd(yhat[2021], weights[2021], masks[2021][d]) for d in ("D1", "D3")}
    dpd_b = {d: e4.weighted_dpd(yhat[2019], weights[2019], masks[2019][d]) for d in ("D1", "D3")}
    expected = (dpd_y["D1"] - dpd_b["D1"]) - (dpd_y["D3"] - dpd_b["D3"])
    assert boot["point"] == pytest.approx(expected)
    assert boot["n_boot"] == 20 and boot["seed"] == 0


# H13 and H14

GOOD_DELTA = [0.03, 0.04, 0.035]
GOOD_CI = [0.01, 0.05]
E1_POSITIVE = [0.02, 0.021, 0.019]


def test_h13_task_passes():
    assert summarize_e5.h13_task_holds(GOOD_DELTA, GOOD_CI, E1_POSITIVE)


def test_h13_fails_on_the_opposite_sign_to_e1():
    assert not summarize_e5.h13_task_holds([-0.03, -0.04, -0.035], [-0.05, -0.01], E1_POSITIVE)


def test_h13_fails_when_mean_is_below_threshold():
    assert not summarize_e5.h13_task_holds([0.01, 0.012, 0.011], [0.005, 0.02], E1_POSITIVE)


def test_h13_fails_when_one_seed_has_another_sign():
    assert not summarize_e5.h13_task_holds([0.05, -0.001, 0.05], GOOD_CI, E1_POSITIVE)


def test_h13_fails_when_interval_contains_zero():
    assert not summarize_e5.h13_task_holds(GOOD_DELTA, [-0.01, 0.05], E1_POSITIVE)


def test_h13_nan_never_passes():
    assert not summarize_e5.h13_task_holds([0.03, NAN, 0.03], GOOD_CI, E1_POSITIVE)
    assert not summarize_e5.h13_task_holds(GOOD_DELTA, [NAN, NAN], E1_POSITIVE)
    assert not summarize_e5.h13_task_holds(GOOD_DELTA, GOOD_CI, [NAN, NAN, NAN])
    assert not summarize_e5.h13_task_holds([NAN, NAN, NAN], [NAN, NAN], E1_POSITIVE)


def test_h13_needs_both_tasks():
    assert summarize_e5.h13_holds({"ACSIncome": True, "ACSPublicCoverage": True})
    assert not summarize_e5.h13_holds({"ACSIncome": True, "ACSPublicCoverage": False})
    assert not summarize_e5.h13_holds({})


GAP = [-0.15, -0.12, -0.13]
GAP_CI = [-0.2, -0.05]
POS = [300, 320, 310]


def test_h14_passes():
    assert summarize_e5.h14_holds(GAP, GAP_CI, POS, POS)


def test_h14_fails_when_gap_is_too_small():
    assert not summarize_e5.h14_holds([-0.09, -0.08, -0.09], [-0.12, -0.05], POS, POS)


def test_h14_fails_when_one_seed_is_not_negative():
    assert not summarize_e5.h14_holds([-0.3, -0.3, 0.001], GAP_CI, POS, POS)


def test_h14_fails_when_interval_reaches_zero():
    assert not summarize_e5.h14_holds(GAP, [-0.2, 0.01], POS, POS)


def test_h14_fails_with_too_few_positives_in_one_seed():
    assert not summarize_e5.h14_holds(GAP, GAP_CI, [300, 149, 310], POS)
    assert not summarize_e5.h14_holds(GAP, GAP_CI, POS, [150, 150, 149])


def test_h14_nan_never_passes():
    assert not summarize_e5.h14_holds([-0.15, NAN, -0.13], GAP_CI, POS, POS)
    assert not summarize_e5.h14_holds(GAP, [NAN, NAN], POS, POS)
    assert not summarize_e5.h14_holds(GAP, GAP_CI, [300, NAN, 310], POS)
    assert not summarize_e5.h14_holds(GAP, GAP_CI, [], [])


# inputs: PWGTP and the ancestry codes ANC1P, ANC2P are never model inputs

def test_pwgtp_and_detailed_ancestry_are_never_inputs():
    for task in E5A.tasks:
        features, _, numeric = run.model_features(task, E5A)
        for banned in ("PWGTP", "ANC1P", "ANC2P", "N_f"):
            assert banned not in features and banned not in numeric, (task, banned)
    assert "PWGTP" in E5A.extra_columns
    assert "ANC1P" not in E5A.extra_columns and "ANC2P" not in E5A.extra_columns


def test_design_does_not_depend_on_pwgtp():
    task = "ACSIncome"
    frame = _write_frame_for_design(task)
    changed = frame.assign(PWGTP=frame["PWGTP"] * 1000 + 7, w=frame["w"] + 1.0)
    pd.testing.assert_frame_equal(e5a_design(frame, task), e5a_design(changed, task))
    assert list(e5a_design(frame, task).columns) == run.model_features(task, E5A)[0]


def _write_frame_for_design(task):
    features, _, _ = run.model_features(task, E5A)
    rs = np.random.RandomState(1)
    df = pd.DataFrame({c: rs.randint(0, 4, 30).astype(float) for c in features})
    df["PWGTP"] = rs.randint(1, 50, 30)
    df["ANC1P"] = 402
    df["ANC2P"] = 999
    df["w"] = 1.0
    return df


def e5a_design(df, task):
    return run.design(df, task, E5A)


def test_task_frame_keeps_pwgtp_and_records_filtered_count():
    raw = _raw_frame("ACSIncome")
    frame = data.task_frame(raw, "ACSIncome", E5A)
    problem = folktables.ACSIncome
    filtered = len(problem._preprocess(raw.assign(**{c: -1 for c in data.absent_features(raw, "ACSIncome")})))
    assert "PWGTP" in frame.columns
    assert (frame[data.FILTERED_COUNT] == filtered).all()
    assert "PWGTP" not in run.model_features("ACSIncome", E5A)[0]


# nativity groups (E5b)

def _nativity_frame(n=400, seed=2):
    rs = np.random.RandomState(seed)
    return pd.DataFrame({
        "RAC1P": rs.choice([1, 2, 6], n, p=[0.6, 0.2, 0.2]),
        "HISP": rs.choice([1, 2], n, p=[0.8, 0.2]),
        "ANC1P": rs.choice([402, 999], n, p=[0.3, 0.7]),
        "ANC2P": rs.choice([999, 417], n, p=[0.8, 0.2]),
        "NATIVITY": rs.choice([1, 2], n),
    })


def test_nativity_groups_split_m_and_w29():
    df = _nativity_frame()
    masks = e5b.nativity_masks(df)
    base = e5b.mena_group_masks(df)
    assert np.array_equal(masks["M"], base["M"]) and np.array_equal(masks["W29"], base["W29"])
    nat = df["NATIVITY"].to_numpy()
    assert np.array_equal(masks["M_FB"], base["M"] & (nat == 2))
    assert np.array_equal(masks["M_US"], base["M"] & (nat == 1))
    assert np.array_equal(masks["FB_W29"], base["W29"] & (nat == 2))
    assert np.array_equal(masks["W29_US"], base["W29"] & (nat == 1))
    assert not np.any(masks["M_FB"] & masks["M_US"])
    assert not np.any(masks["FB_W29"] & masks["W29_US"])


def test_tpr_gap_m_fb_minus_fb_w29_on_known_counts():
    yhat = np.array([1, 0, 0, 0, 1, 1, 0, 0])
    label = np.array([1, 1, 0, 0, 1, 1, 1, 0])
    masks = {
        "M_FB": np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=bool),
        "FB_W29": np.array([0, 0, 0, 0, 1, 1, 1, 0], dtype=bool),
    }
    # TPR(M_FB) = 1 / 2, TPR(FB_W29) = 2 / 3
    gap = e5b.tpr_gap_m_fb_fb_w29(yhat, label, masks, np.ones(8))
    assert gap == pytest.approx(0.5 - 2 / 3)


def test_e5b_make_config_is_the_e4_none_hgb_config():
    config = e5b.make_config("ACSPublicCoverage", 3)
    base = e4.make_config("ACSPublicCoverage", "none_hgb", 3, E4)
    for key, value in base.items():
        if key != "experiment":
            assert config[key] == value, key
    assert config["experiment"] == "e5b"
    assert config["bootstrap"]["run_seed"] == 3


def test_nativity_is_a_model_input_as_in_e4_and_the_groups_read_the_same_column():
    features, _, _ = run.model_features("ACSPublicCoverage", E4)
    assert "NATIVITY" in features
    assert e5b.NATIVITY_COLUMN == "NATIVITY"


# end to end on synthetic data (two states, small samples)

def test_e5a_run_job_end_to_end(tmp_path):
    small = dataclasses.replace(E5A, states=("AK", "CA"), processed_dir="processed_e5a_test",
                                results_dir=tmp_path / "out")
    _write_synthetic(tmp_path, small, "ACSIncome")
    path = e5a.run_job(str(tmp_path), "ACSIncome", 0, None, small)
    with open(path) as f:
        payload = json.load(f)
    assert payload["config"] == e5a.make_config("ACSIncome", 0, small)
    assert set(payload["years"]) == {"2019", "2021"}
    assert set(payload["delta"]) == {"2019", "2021"}
    assert payload["delta"]["2019"] == pytest.approx(0.0)
    assert payload["bootstrap"][e5a.DELTA_KEY]["n_boot"] == 1000
    assert payload["bootstrap"][e5a.DELTA_KEY]["ci95"][0] <= payload["bootstrap"][e5a.DELTA_KEY]["ci95"][1]


def test_e5b_run_job_end_to_end(tmp_path, monkeypatch):
    small = dataclasses.replace(E4, states=("AK", "CA"), processed_dir="processed_e4_test",
                                results_dir=tmp_path / "out")
    _write_synthetic(tmp_path, small, "ACSPublicCoverage")
    monkeypatch.setattr(e5b, "E4", small)
    path = e5b.run_job(str(tmp_path), "ACSPublicCoverage", 3, str(tmp_path / "out"))
    with open(path) as f:
        payload = json.load(f)
    assert payload["config"] == e5b.make_config("ACSPublicCoverage", 3)
    groups = payload["years"]["2022"]["groups"]
    assert set(groups) == set(e5b.GROUPS)
    assert payload["bootstrap"][e5b.H14_STAT]["n_boot"] == 1000


def test_grid_skips_runs_with_identical_config(tmp_path):
    with open(e5a.result_path(tmp_path, "ACSIncome", 0), "w") as f:
        json.dump({"config": e5a.make_config("ACSIncome", 0)}, f)
    jobs = grid_e5.pending_e5a(out_dir=tmp_path)
    assert ("e5a", "ACSIncome", 0) not in jobs
    assert len(jobs) == len(E5A.tasks) * len(e5a.SEEDS) - 1


def test_grid_reruns_a_run_with_a_stale_config(tmp_path):
    with open(e5a.result_path(tmp_path, "ACSIncome", 0), "w") as f:
        json.dump({"config": {"seed": 0, "stale": True}}, f)
    assert ("e5a", "ACSIncome", 0) in grid_e5.pending_e5a(out_dir=tmp_path)


# real data, when the E5a and E1 files are present

@pytest.mark.parametrize("year", (2019, 2021))
def test_e5a_sample_rows_equal_e1_rows(year):
    e1_file = data.processed_path(ROOT / "data", "ACSIncome", year, "CA", E1)
    e5_file = data.processed_path(ROOT / "data", "ACSIncome", year, "CA", E5A)
    if not (e1_file.exists() and e5_file.exists()):
        pytest.skip("E1 or E5a processed files not present")
    assert e5a.rows_match_e1(ROOT / "data", "ACSIncome", year, "CA")


def test_e5b_runs_only_tasks_whose_e4_files_store_nativity():
    for task in grid_e5.E5B_TASKS:
        assert "NATIVITY" in run.model_features(task, E4)[0]
