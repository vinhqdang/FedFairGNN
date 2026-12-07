"""Pooled tables and the pre-registered hypotheses H1-H3 for the generality experiment (E1).

Decisions use the hgb model with D1 vs D3, as fixed in docs/04_e1_generality.md. lr is reported only.
Usage: python -m src.summarize_e1 [--out results/e1]
"""
import argparse
import json
import math

import numpy as np
from scipy.stats import spearmanr

from src.experiments import E1
from src.run import MODELS, SPEC_VERSION, make_config, result_path
from src.summarize import coding_table, dpd_table, hisp_share, seed_values

SEEDS = (0, 1, 2)
PRIMARY_MODEL = "hgb"
DELTA_THRESHOLD = 0.02
H1_MIN_TASKS = 4
H3_RHO = 0.3
H3_MIN_TASKS = 2
MIN_GROUP_TEST = 100
EXCLUSION_YEARS = ("2019", "2021")


def _num(v):
    return float("nan") if v is None else float(v)


def delta_task_holds(seed_deltas, ci):
    """Per-task H1 condition: |seed mean of Delta(2021)| >= 0.02, the same sign in every seed,
    and the bootstrap interval (seed 0) excludes 0."""
    vals = [_num(v) for v in seed_deltas]
    lo, hi = (_num(v) for v in ci)
    mean = float(np.mean(vals))
    same_sign = all(v > 0 for v in vals) or all(v < 0 for v in vals)
    return abs(mean) >= DELTA_THRESHOLD and same_sign and (lo > 0 or hi < 0)


def h1_supported(task_holds):
    """task_holds maps task to the per-task condition. H1 needs at least H1_MIN_TASKS tasks."""
    return sum(1 for v in task_holds.values() if v) >= H1_MIN_TASKS


def h2_supported(income_mean, pubcov_mean):
    """H2: ACSIncome seed-mean Delta(2021) > 0 and ACSPublicCoverage seed-mean Delta(2021) < 0,
    each with absolute value at least 0.02."""
    return (income_mean > 0 and abs(income_mean) >= DELTA_THRESHOLD
            and pubcov_mean < 0 and abs(pubcov_mean) >= DELTA_THRESHOLD)


def state_eligible(counts_by_seed):
    """counts_by_seed holds one dict per seed, {year: {"D1": n, "D3": n}}. A state is excluded from H3 for a
    task when, in any seed, its D1 or D3 group has fewer than MIN_GROUP_TEST test persons in 2019 or 2021."""
    for counts in counts_by_seed:
        for year in EXCLUSION_YEARS:
            for group in ("D1", "D3"):
                if counts[year][group] < MIN_GROUP_TEST:
                    return False
    return True


def spearman(x, y):
    """Spearman rank correlation; NaN when there are fewer than three pairs or a side is constant."""
    if len(x) < 3:
        return float("nan")
    rho, _ = spearmanr(x, y)
    return float(rho)


def h3_task_supported(rho_by_task):
    """H3: on at least H3_MIN_TASKS of the tasks for which H1 holds, rho >= 0.3.
    rho_by_task holds only the tasks for which the per-task H1 condition holds."""
    return sum(1 for rho in rho_by_task.values() if rho >= H3_RHO) >= H3_MIN_TASKS


def state_rows(results, task):
    """Per state: seed-mean Hispanic share (2019 test split), seed-mean Delta(2021), and eligibility."""
    rows = {}
    for state in sorted(results[(task, PRIMARY_MODEL, 0)]["states"]):
        per_seed = [results[(task, PRIMARY_MODEL, s)]["states"][state] for s in SEEDS]
        hisp = [_num(r["years"]["2019"]["hisp_share"]) for r in per_seed]
        delta = [_num(r["delta"]["2021"]) for r in per_seed]
        counts = [{y: {g: r["years"][y][f"n_{g}"] for g in ("D1", "D3")} for y in EXCLUSION_YEARS}
                  for r in per_seed]
        rows[state] = {"hisp": float(np.mean(hisp)), "delta": float(np.mean(delta)),
                       "eligible": state_eligible(counts)}
    return rows


def h3_inputs(rows):
    kept = [r for r in rows.values()
            if r["eligible"] and math.isfinite(r["hisp"]) and math.isfinite(r["delta"])]
    return [r["hisp"] for r in kept], [abs(r["delta"]) for r in kept]


def load_results(out_dir):
    results, missing = {}, []
    for task in E1.tasks:
        for model in MODELS:
            for seed in SEEDS:
                path = result_path(out_dir, task, model, seed)
                if not path.exists():
                    missing.append(str(path))
                    continue
                with open(path) as f:
                    results[(task, model, seed)] = json.load(f)
    if missing:
        raise SystemExit("missing results:\n" + "\n".join(missing))
    return results


def pooled_ci(results, task):
    return [_num(v) for v in results[(task, PRIMARY_MODEL, 0)]["bootstrap"]["delta2021_D1_minus_D3"]["ci95"]]


def states_with_ci_excluding_zero(results, task):
    states = results[(task, PRIMARY_MODEL, 0)]["states"]
    excluding = 0
    for rec in states.values():
        lo, hi = (_num(v) for v in rec["bootstrap"]["delta2021_D1_minus_D3"]["ci95"])
        if lo > 0 or hi < 0:
            excluding += 1
    return excluding, len(states)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(E1.results_dir))
    args = ap.parse_args(argv)
    results = load_results(args.out)
    specs = {r["config"]["spec_version"] for r in results.values()}
    if specs != {SPEC_VERSION}:
        raise SystemExit(f"unexpected spec versions in results: {specs}")
    stale = [k for k, r in results.items() if r["config"] != make_config(*k, E1)]
    if stale:
        raise SystemExit(f"results with a config that differs from the current one: {stale}")

    print(f"Generality experiment E1 summary ({len(results)} runs, out={args.out})\n")
    for model in MODELS:
        print(f"== model {model}" + (" (primary)" if model == PRIMARY_MODEL else " (reported, not decisive)") + " ==\n")
        for task in E1.tasks:
            print("\n".join(dpd_table(results, task, model)) + "\n")
            print("\n".join(coding_table(results, task, model, "D1")) + "\n")
        print()

    print(f"Pre-registered hypotheses (model {PRIMARY_MODEL}, D1 vs D3)")
    task_holds, income_mean, pubcov_mean = {}, None, None
    for task in E1.tasks:
        deltas = seed_values(results, task, PRIMARY_MODEL, lambda r: r["coding_effect"]["2021"]["D1"])
        ci = pooled_ci(results, task)
        task_holds[task] = delta_task_holds(deltas, ci)
        mean = float(np.mean([_num(v) for v in deltas]))
        if task == "ACSIncome":
            income_mean = mean
        if task == "ACSPublicCoverage":
            pubcov_mean = mean
        signs = "".join("+" if v > 0 else "-" if v < 0 else "0" for v in deltas)
        excluding, total = states_with_ci_excluding_zero(results, task)
        print(f"  {task}: mean={mean:+.4f} signs={signs} pooled CI=[{ci[0]:+.4f}, {ci[1]:+.4f}] "
              f"per-task condition={task_holds[task]}; states with bootstrap CI excluding 0: {excluding} of {total}")
    print("  H1 (generality: at least 4 of 7 tasks with per-task condition): "
          + ("SUPPORTED" if h1_supported(task_holds) else "NOT SUPPORTED"))
    print("  H2 (replication: ACSIncome > 0 and ACSPublicCoverage < 0, |mean| >= 0.02): "
          + ("SUPPORTED" if h2_supported(income_mean, pubcov_mean) else "NOT SUPPORTED"))

    rho_by_task = {}
    for task in E1.tasks:
        if not task_holds[task]:
            continue
        rows = state_rows(results, task)
        hisp, abs_delta = h3_inputs(rows)
        n_excluded = sum(1 for r in rows.values() if not r["eligible"])
        rho = spearman(hisp, abs_delta)
        rho_by_task[task] = rho
        print(f"  H3 input {task}: {len(hisp)} states used, {n_excluded} excluded (group < {MIN_GROUP_TEST}), "
              f"Spearman rho={rho:+.3f}")
    if not rho_by_task:
        print("  H3 (mechanism: rho >= 0.3 on at least 2 tasks with per-task H1 condition): "
              "NOT SUPPORTED (no task meets the per-task H1 condition)")
    else:
        print("  H3 (mechanism: rho >= 0.3 on at least 2 tasks with per-task H1 condition): "
              + ("SUPPORTED" if h3_task_supported(rho_by_task) else "NOT SUPPORTED"))

    print("\nInformation only, not a decision: share of D1 among Hispanic respondents, pooled, hgb")
    for task in E1.tasks:
        s19 = hisp_share(results, task, 2019)
        s21 = hisp_share(results, task, 2021)
        print(f"  {task}: 2019={s19:.4f}  2021={s21:.4f}  relative change={(s21 - s19) / s19:+.1%}")


if __name__ == "__main__":
    main()
