"""Pooled tables and the pre-registered hypotheses H7-H9 for the MENA experiment (E3).

Decisions use the hgb model and the 2023 test split, as fixed in docs/08_e3_mena2029.md. 2019 is reference only.
M+ and W29b are sensitivity analyses and do not decide anything.
Usage: python -m src.summarize_e3 [--out results/e3]
"""
import argparse
import json
import math

import numpy as np

from src.e3 import DPD_GROUPS, GROUPS, make_config, results_path
from src.experiments import E3

SEEDS = (0, 1, 2)
DECISION_YEAR = "2023"
REFERENCE_YEAR = "2019"
YEARS = (REFERENCE_YEAR, DECISION_YEAR)
C29_THRESHOLD = 0.02
G_THRESHOLD = 0.05
MENA_PART_THRESHOLD = 0.005
MIN_M_TEST = 1000


def _num(v):
    return float("nan") if v is None else float(v)


def _all_finite(vals):
    return all(math.isfinite(v) for v in vals)


def sign_consistent(vals):
    """True if every value is finite and all are positive or all are negative."""
    vals = [_num(v) for v in vals]
    return _all_finite(vals) and (all(v > 0 for v in vals) or all(v < 0 for v in vals))


def ci_excludes_zero(ci):
    lo, hi = (_num(v) for v in ci)
    return math.isfinite(lo) and math.isfinite(hi) and (lo > 0 or hi < 0)


def _mean_if_finite(vals):
    vals = [_num(v) for v in vals]
    return float(np.mean(vals)) if _all_finite(vals) and vals else float("nan")


def h7_task_holds(c29_by_seed, ci):
    """Per-task H7: |seed mean of C29| >= 0.02, the same sign in every seed, bootstrap interval excludes 0."""
    mean = _mean_if_finite(c29_by_seed)
    return (math.isfinite(mean) and abs(mean) >= C29_THRESHOLD
            and sign_consistent(c29_by_seed) and ci_excludes_zero(ci))


def h8_task_holds(g_by_seed, ci, m_counts):
    """Per-task H8: |seed mean of G| >= 0.05, the same sign in every seed, bootstrap interval excludes 0,
    and at least 1,000 test persons in M in every seed."""
    mean = _mean_if_finite(g_by_seed)
    counts = [_num(c) for c in m_counts]
    enough = _all_finite(counts) and len(counts) > 0 and min(counts) >= MIN_M_TEST
    return (math.isfinite(mean) and abs(mean) >= G_THRESHOLD
            and sign_consistent(g_by_seed) and ci_excludes_zero(ci) and enough)


def h9_task_holds(mena_part_by_seed, ci):
    """Per-task H9: |seed mean of DPD(W29) - DPD(D3)| >= 0.005 and the bootstrap interval excludes 0."""
    mean = _mean_if_finite(mena_part_by_seed)
    return math.isfinite(mean) and abs(mean) >= MENA_PART_THRESHOLD and ci_excludes_zero(ci)


def hypothesis_supported(task_holds):
    """A hypothesis is supported when at least one task holds its per-task condition."""
    return any(bool(v) for v in task_holds.values())


def load_results(out_dir):
    results, missing = {}, []
    for task in E3.tasks:
        for seed in SEEDS:
            path = results_path(out_dir, task, seed)
            if not path.exists():
                missing.append(str(path))
                continue
            with open(path) as f:
                results[(task, seed)] = json.load(f)
    if missing:
        raise SystemExit("missing results:\n" + "\n".join(missing))
    return results


def by_seed(results, task, fn):
    return [_num(fn(results[(task, s)])) for s in SEEDS]


def boot_ci(results, task, name):
    return results[(task, 0)]["bootstrap"]["ci95"][name]


def fmt(vals, digits=4, signed=False):
    """Seed mean ± seed sd; n/a when any seed value is missing or not finite."""
    vals = [_num(v) for v in vals]
    if not _all_finite(vals):
        return "n/a"
    arr = np.asarray(vals, dtype=float)
    sd = arr.std(ddof=1) if len(arr) > 1 else 0.0
    sign = "+" if signed else ""
    return f"{arr.mean():{sign}.{digits}f}±{sd:.{digits}f}"


def fmt_count(vals):
    vals = [_num(v) for v in vals]
    if not _all_finite(vals):
        return "n/a"
    return f"{np.mean(vals):.0f}"


def signs(vals):
    return "".join("nan" if not math.isfinite(_num(v)) else "+" if v > 0 else "-" if v < 0 else "0"
                   for v in vals)


def dpd_lines(results, task):
    lines = [f"DPD by group and year: {task}, hgb (mean±sd over seeds)",
             "group    " + "".join(f"{y:>22}" for y in YEARS)]
    for g in DPD_GROUPS:
        row = f"{g:<9}"
        for y in YEARS:
            row += f"{fmt(by_seed(results, task, lambda r: r['years'][y]['dpd'][g]), 4):>22}"
        lines.append(row)
    return lines


def effect_lines(results, task):
    lines = [f"Effects: {task}, hgb (mean±sd over seeds; per-seed signs for {DECISION_YEAR})"]
    for name in ("C29", "C29_hisp", "C29_mena", "C29b", "G", "G_plus"):
        row = f"  {name:<10}"
        for y in YEARS:
            vals = by_seed(results, task, lambda r: r["years"][y]["effects"][name])
            row += f"  {y}: {fmt(vals, signed=True):>18}"
        vals = by_seed(results, task, lambda r: r["years"][DECISION_YEAR]["effects"][name])
        row += f"  signs {signs(vals)}"
        lines.append(row)
    return lines


def group_lines(results, task):
    lines = [f"Groups: {task}, hgb (mean over seeds)"]
    lines.append("group     year   n_test_persons  share      P(yhat=1)  P(y=1)")
    for g in GROUPS:
        for y in YEARS:
            n = by_seed(results, task, lambda r: r["years"][y]["groups"][g]["n"])
            share = by_seed(results, task, lambda r: r["years"][y]["groups"][g]["share"])
            p_hat = by_seed(results, task, lambda r: r["years"][y]["groups"][g]["p_yhat"])
            base = by_seed(results, task, lambda r: r["years"][y]["groups"][g]["base_rate"])
            lines.append(f"{g:<9} {y}   {fmt_count(n):>14}  {fmt(share):>12}  {fmt(p_hat):>9}  "
                         f"{fmt(base):>9}")
    for y in YEARS:
        vals = by_seed(results, task, lambda r: r["years"][y]["effects"]["share_M_in_D1"])
        lines.append(f"share of M within D1, {y}: {fmt(vals)}")
    return lines


def mena_part(results, task, seed):
    return results[(task, seed)]["years"][DECISION_YEAR]["effects"]["C29_mena"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(E3.results_dir))
    args = ap.parse_args(argv)
    results = load_results(args.out)
    stale = [k for k, r in results.items() if r["config"] != make_config(*k, E3)]
    if stale:
        raise SystemExit(f"results with a config that differs from the current one: {stale}")

    print(f"MENA experiment E3 summary ({len(results)} runs, out={args.out})\n")
    for task in E3.tasks:
        print("\n".join(dpd_lines(results, task)) + "\n")
        print("\n".join(effect_lines(results, task)) + "\n")
        print("\n".join(group_lines(results, task)) + "\n")

    print(f"Pre-registered hypotheses (model hgb, test split {DECISION_YEAR}; bootstrap from seed 0)")
    h7, h8, h9 = {}, {}, {}
    for task in E3.tasks:
        c29 = by_seed(results, task, lambda r: r["years"][DECISION_YEAR]["effects"]["C29"])
        h7[task] = h7_task_holds(c29, boot_ci(results, task, "C29"))
        g = by_seed(results, task, lambda r: r["years"][DECISION_YEAR]["effects"]["G"])
        m_counts = by_seed(results, task, lambda r: r["years"][DECISION_YEAR]["groups"]["M"]["n"])
        h8[task] = h8_task_holds(g, boot_ci(results, task, "G"), m_counts)
        mp = [_num(mena_part(results, task, s)) for s in SEEDS]
        h9[task] = h9_task_holds(mp, boot_ci(results, task, "C29_mena"))
        print(f"  {task}: C29 mean={fmt(c29, signed=True)} signs={signs(c29)} "
              f"CI={boot_ci(results, task, 'C29')} -> {h7[task]}")
        print(f"  {task}: G mean={fmt(g, signed=True)} signs={signs(g)} CI={boot_ci(results, task, 'G')} "
              f"M min n={fmt_count([min(m_counts)])} -> {h8[task]}")
        print(f"  {task}: DPD(W29)-DPD(D3) mean={fmt(mp)} CI={boot_ci(results, task, 'C29_mena')} -> {h9[task]}")
    print("  H7 (2029 coding moves the White gap: |C29| >= 0.02, same sign, CI excludes 0, on at least 1 task): "
          + ("SUPPORTED" if hypothesis_supported(h7) else "NOT SUPPORTED"))
    print("  H8 (current coding hides a MENA gap: |G| >= 0.05, same sign, CI excludes 0, M >= 1,000, "
          "on at least 1 task): " + ("SUPPORTED" if hypothesis_supported(h8) else "NOT SUPPORTED"))
    print("  H9 (MENA part not negligible: |DPD(W29)-DPD(D3)| >= 0.005, CI excludes 0, on at least 1 task): "
          + ("SUPPORTED" if hypothesis_supported(h9) else "NOT SUPPORTED"))

    print("\nSensitivity only, not a decision")
    for task in E3.tasks:
        gp = by_seed(results, task, lambda r: r["years"][DECISION_YEAR]["effects"]["G_plus"])
        mp_n = by_seed(results, task, lambda r: r["years"][DECISION_YEAR]["groups"]["M_plus"]["n"])
        print(f"  {task}: M+ gap G+ mean={fmt(gp, signed=True)} signs={signs(gp)} "
              f"CI={boot_ci(results, task, 'G_plus')} M+ min n={fmt_count([min(mp_n)])}")
        c29b = by_seed(results, task, lambda r: r["years"][DECISION_YEAR]["effects"]["C29b"])
        w29b_n = by_seed(results, task, lambda r: r["years"][DECISION_YEAR]["groups"]["W29b"]["n"])
        print(f"  {task}: W29b C29b mean={fmt(c29b, signed=True)} signs={signs(c29b)} "
              f"CI={boot_ci(results, task, 'C29b')} W29b min n={fmt_count([min(w29b_n)])}")


if __name__ == "__main__":
    main()
