"""Tables and the pre-registered hypotheses H13 and H14 for the robustness checks (E5).

H13 (E5a, weighted replication) and H14 (E5b, MENA gap beyond nativity) follow docs/12_e5_robustness.md.
Bootstrap intervals come from the seed-0 run (E5a) and the seed-3 run (E5b). A value that is missing or not
finite fails its condition, so NaN never passes. The E4 TPR values are read only for the reproduction check.
Usage: python -m src.summarize_e5
"""
import argparse
import json
import math
from pathlib import Path

from src import e5a, e5b
from src.experiments import E1, E4, E5A
from src.grid_e5 import E5B_SEEDS, E5B_TASKS
from src.run import make_config as run_make_config
from src.summarize_e4 import (ci_below_zero, ci_excludes_zero, fmt, fmt_ci, fmt_count, mean_if_finite,
                              min_value, sign_consistent, signs)

E5A_SEEDS = e5a.SEEDS
E1_SEEDS = (0, 1, 2)
E1_MODEL = "hgb"
H13_MIN_ABS = 0.015
H14_TASK = "ACSPublicCoverage"
H14_METHOD = "none_hgb"
H14_BOOT_SEED = 3
H14_GAP_MAX = -0.10
H14_MIN_POS = 150
GROUPS = e5b.GROUPS
E4_REPRODUCTION_GROUPS = ("M", "W29")


def _float(v):
    return float("nan") if v is None else float(v)


def all_negative(vals):
    vals = [_float(v) for v in vals]
    return len(vals) > 0 and all(math.isfinite(v) and v < 0 for v in vals)


def same_sign(a, b):
    a, b = _float(a), _float(b)
    return math.isfinite(a) and math.isfinite(b) and a != 0 and b != 0 and (a > 0) == (b > 0)


def boot_ci(payload, key):
    boot = payload.get("bootstrap") or {}
    entry = boot.get(key)
    return entry["ci95"] if entry else [float("nan"), float("nan")]


def h13_task_holds(delta_by_seed, ci, e1_by_seed):
    """H13 for one task: the seed mean of the weighted Delta(2021) has |mean| >= 0.015, the same sign as the E1
    seed mean, the same sign in every seed, and a bootstrap interval excluding 0."""
    mean = mean_if_finite(delta_by_seed)
    return (math.isfinite(mean) and abs(mean) >= H13_MIN_ABS and sign_consistent(delta_by_seed)
            and ci_excludes_zero(ci) and same_sign(mean, mean_if_finite(e1_by_seed)))


def h13_holds(task_results):
    """H13 holds when every task in task_results holds; an empty set does not hold."""
    return len(task_results) > 0 and all(task_results.values())


def h14_holds(gap_by_seed, ci, m_fb_pos_by_seed, fb_w29_pos_by_seed):
    """H14: the seed mean of TPR(M_FB) - TPR(FB_W29) in 2022 is <= -0.10, negative in every seed, the seed-3
    bootstrap interval is below 0, and both groups have at least 150 positive test persons in every seed."""
    mean = mean_if_finite(gap_by_seed)
    return (math.isfinite(mean) and mean <= H14_GAP_MAX and all_negative(gap_by_seed) and ci_below_zero(ci)
            and min_value(m_fb_pos_by_seed) >= H14_MIN_POS and min_value(fb_w29_pos_by_seed) >= H14_MIN_POS)


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def load_e5a(out_dir):
    results, missing, stale = {}, [], []
    for task in E5A.tasks:
        for seed in E5A_SEEDS:
            path = e5a.result_path(out_dir, task, seed)
            payload = read_json(path)
            if payload is None:
                missing.append(str(path))
            elif payload.get("config") != e5a.make_config(task, seed):
                stale.append(str(path))
            else:
                results[(task, seed)] = payload
    if missing or stale:
        raise SystemExit(f"E5a results missing: {missing}; with a stale config: {stale}")
    return results


def load_e5b(out_dir):
    """Returns the E5b runs that exist. A run with a stale config is an error; a missing run is only reported."""
    results, missing = {}, []
    for task in E5B_TASKS:
        for seed in E5B_SEEDS:
            path = e5b.result_path(out_dir, task, seed)
            payload = read_json(path)
            if payload is None:
                missing.append(str(path))
            elif payload.get("config") != e5b.make_config(task, seed):
                raise SystemExit(f"E5b result with a config that differs from the current one: {path}")
            else:
                results[(task, seed)] = payload
    missing_h14 = [s for s in E5B_SEEDS if (H14_TASK, s) not in results]
    if missing_h14:
        raise SystemExit(f"E5b runs for {H14_TASK} missing for seeds {missing_h14}; run src.grid_e5 first")
    return results, missing


def load_e1_reference():
    """E1 hgb runs for the E5a tasks, for the sign of the unweighted Delta(2021)."""
    results = {}
    for task in E5A.tasks:
        for seed in E1_SEEDS:
            path = E1.results_dir / f"{task}__{E1_MODEL}__s{seed}.json"
            payload = read_json(path)
            if payload is None:
                raise SystemExit(f"E1 result missing: {path}")
            if payload.get("config") != run_make_config(task, E1_MODEL, seed, E1):
                raise SystemExit(f"E1 result with a config that differs from the current one: {path}")
            results[(task, seed)] = payload
    return results


def load_e4_reference():
    """E4 none_hgb runs on ACSPublicCoverage, read only to check that the E5b re-run reproduces them."""
    results = {}
    for seed in E5B_SEEDS:
        path = Path(E4.results_dir) / f"{H14_TASK}__{H14_METHOD}__s{seed}.json"
        payload = read_json(path)
        if payload is None:
            return None
        results[seed] = payload
    return results


def e5a_lines(results, task):
    def per_seed(fn):
        return [fn(results[(task, s)]) for s in E5A_SEEDS]

    lines = [f"E5a weighted coding effect: {task}, hgb (mean±sd over seeds 0..2)"]
    for year in ("2019", "2021"):
        row = f"  DPD_w(D1) {year}: {fmt(per_seed(lambda r: r['years'][year]['dpd']['D1']))}"
        row += f"   DPD_w(D3) {year}: {fmt(per_seed(lambda r: r['years'][year]['dpd']['D3']))}"
        lines.append(row)
    delta = per_seed(lambda r: r["delta"]["2021"])
    ci = boot_ci(results[(task, 0)], e5a.DELTA_KEY)
    lines.append(f"  Delta_w(2021) D1 vs D3: {fmt(delta, signed=True)} signs {signs(delta)} "
                 f"CI(seed 0) {fmt_ci(ci)}")
    lines.append("  test persons 2019 / 2021 (mean): "
                 + " / ".join(fmt_count(per_seed(lambda r, y=y: r["years"][y]["n_test"])) for y in ("2019", "2021"))
                 + "; weighted persons (mean): "
                 + " / ".join(f"{mean_if_finite(per_seed(lambda r, y=y: r['years'][y]['weight_total'])):.0f}"
                              for y in ("2019", "2021")))
    return lines, delta, ci


def e1_delta_lines(e1_results, task):
    vals = [e1_results[(task, s)]["coding_effect"]["2021"]["D1"] for s in E1_SEEDS]
    return f"  E1 unweighted Delta(2021), hgb: {fmt(vals, signed=True)} signs {signs(vals)}", vals


def e5b_lines(results, task):
    def per_seed(fn):
        return [fn(results[(task, s)]) for s in E5B_SEEDS]

    lines = [f"E5b groups: {task}, none_hgb, 2022 test split (mean±sd over seeds 3..5)",
             "group  n_test     n_pos      P(y=1)          TPR"]
    for g in GROUPS:
        n = per_seed(lambda r, g=g: r["years"]["2022"]["groups"][g]["n"])
        npos = per_seed(lambda r, g=g: r["years"]["2022"]["groups"][g]["n_pos"])
        obs = per_seed(lambda r, g=g: r["years"]["2022"]["groups"][g]["obs_pos_rate"])
        tpr = per_seed(lambda r, g=g: r["years"]["2022"]["groups"][g]["tpr"])
        lines.append(f"{g:<6} {fmt_count(n):>7}  {fmt_count(npos):>8}  {fmt(obs):>14}  {fmt(tpr):>14}")

    def gap(a, b):
        return per_seed(lambda r: r["years"]["2022"]["groups"][a]["tpr"] - r["years"]["2022"]["groups"][b]["tpr"])

    lines.append("  TPR(M) - TPR(W29) (E4 gap): " + fmt(gap("M", "W29"), signed=True)
                 + f" signs {signs(gap('M', 'W29'))}")
    lines.append("  TPR(M_US) - TPR(W29_US) (reported, not tested): " + fmt(gap("M_US", "W29_US"), signed=True)
                 + f" signs {signs(gap('M_US', 'W29_US'))}")
    lines.append("  TPR(M_FB) - TPR(FB_W29) (H14 quantity): " + fmt(gap("M_FB", "FB_W29"), signed=True)
                 + f" signs {signs(gap('M_FB', 'FB_W29'))}")
    return lines


def reproduction_lines(e5b_results, e4_results):
    lines = ["E4 reproduction check: E5b re-run vs results/e4 (ACSPublicCoverage, none_hgb, 2022 TPR)"]
    if e4_results is None:
        lines.append("  results/e4 runs not available; no comparison made")
        return lines, None
    diffs = []
    for seed in E5B_SEEDS:
        for g in E4_REPRODUCTION_GROUPS:
            mine = _float(e5b_results[(H14_TASK, seed)]["years"]["2022"]["groups"][g]["tpr"])
            theirs = _float(e4_results[seed]["years"]["2022"]["groups"][g]["tpr"])
            diff = abs(mine - theirs)
            diffs.append(diff)
            lines.append(f"  seed {seed} TPR({g}): E5b {mine:.6f}  E4 {theirs:.6f}  |diff| {diff:.3e}")
    if all(math.isfinite(d) for d in diffs):
        worst = max(diffs)
        lines.append(f"  largest |difference|: {worst:.3e}")
    else:
        worst = float("nan")
        lines.append("  largest |difference|: n/a (a value is not finite)")
    return lines, worst


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--e5a", default=str(E5A.results_dir))
    ap.add_argument("--e5b", default=str(e5b.RESULTS_DIR))
    args = ap.parse_args(argv)

    e5a_results = load_e5a(args.e5a)
    e1_results = load_e1_reference()
    e5b_results, e5b_missing = load_e5b(args.e5b)
    e4_results = load_e4_reference()

    print(f"Robustness experiment E5 summary (E5a runs {len(e5a_results)}, E5b runs {len(e5b_results)})\n")

    print("E5a: survey weights (weights PWGTP * N_f / n; PWGTP is never an input)")
    task_holds, deltas = {}, {}
    for task in E5A.tasks:
        lines, delta, ci = e5a_lines(e5a_results, task)
        e1_line, e1_vals = e1_delta_lines(e1_results, task)
        print("\n".join(lines + [e1_line]) + "\n")
        task_holds[task] = h13_task_holds(delta, ci, e1_vals)
        deltas[task] = (delta, ci, e1_vals)

    print("E5b: MENA gap by nativity (E4 none_hgb configuration re-run, seeds 3..5)")
    for task in E5B_TASKS:
        if (task, E5B_SEEDS[0]) in e5b_results:
            print("\n".join(e5b_lines(e5b_results, task)) + "\n")
        else:
            print(f"E5b groups: {task}: not run\n")
    rep_lines, worst = reproduction_lines(e5b_results, e4_results)
    print("\n".join(rep_lines) + "\n")

    print("Pre-registered hypotheses")
    for task in E5A.tasks:
        delta, ci, e1_vals = deltas[task]
        print(f"  H13 {task}: weighted Delta(2021) mean={fmt(delta, signed=True)} signs={signs(delta)} "
              f"CI(seed 0)={fmt_ci(ci)}; E1 mean={fmt(e1_vals, signed=True)} -> "
              + ("holds" if task_holds[task] else "fails"))
    h13 = h13_holds(task_holds)
    print("  H13 (weighted replication: same sign as E1, |mean| >= 0.015, same sign in every seed, CI excludes 0, "
          "for both tasks): " + ("SUPPORTED" if h13 else "NOT SUPPORTED"))

    gap = [e5b_results[(H14_TASK, s)]["years"]["2022"]["groups"]["M_FB"]["tpr"]
           - e5b_results[(H14_TASK, s)]["years"]["2022"]["groups"]["FB_W29"]["tpr"] for s in E5B_SEEDS]
    m_fb_pos = [e5b_results[(H14_TASK, s)]["years"]["2022"]["groups"]["M_FB"]["n_pos"] for s in E5B_SEEDS]
    fb_w29_pos = [e5b_results[(H14_TASK, s)]["years"]["2022"]["groups"]["FB_W29"]["n_pos"] for s in E5B_SEEDS]
    ci14 = boot_ci(e5b_results[(H14_TASK, H14_BOOT_SEED)], e5b.H14_STAT)
    h14 = h14_holds(gap, ci14, m_fb_pos, fb_w29_pos)
    print(f"  H14 {H14_TASK}, {H14_METHOD}: TPR(M_FB)-TPR(FB_W29) 2022 mean={fmt(gap, signed=True)} "
          f"signs={signs(gap)} CI(seed 3)={fmt_ci(ci14)} "
          f"M_FB positives min={fmt_count([min_value(m_fb_pos)])} "
          f"FB_W29 positives min={fmt_count([min_value(fb_w29_pos)])}")
    print("  H14 (beyond nativity: mean <= -0.10, negative in every seed, CI below 0, at least 150 positives in "
          "each group in every seed): " + ("SUPPORTED" if h14 else "NOT SUPPORTED"))
    if e5b_missing:
        print(f"\nE5b runs not present (information only): {len(e5b_missing)}")


if __name__ == "__main__":
    main()
