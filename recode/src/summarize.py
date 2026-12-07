"""Summaries and the fixed decision rule for the premise experiment (E0).

Usage: python -m src.summarize [--out results/e0]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.data import TASKS
from src.run import DEFINITIONS, EVAL_YEARS, MODELS, RESULTS_DIR, SPEC_VERSION, TRAIN_YEAR, make_config, result_path

SEEDS = (0, 1, 2)
DECISION_YEARS = (2021, 2022, 2023)
DELTA_THRESHOLD = 0.02
SANITY_MIN_RELATIVE_DROP = 0.25


def sign_condition(delta_by_year):
    """delta_by_year maps year to a list of per-seed values. True if some decision year has
    |mean| >= DELTA_THRESHOLD with the same sign in every seed."""
    for y in DECISION_YEARS:
        vals = list(delta_by_year[y])
        if abs(np.mean(vals)) >= DELTA_THRESHOLD and (all(v > 0 for v in vals) or all(v < 0 for v in vals)):
            return True
    return False


def _num(v):
    return float("nan") if v is None else float(v)


def bootstrap_condition(ci):
    lo, hi = (_num(v) for v in ci)
    return lo > 0 or hi < 0


def task_holds(delta_by_year, ci):
    return sign_condition(delta_by_year) and bootstrap_condition(ci)


def premise_holds(task_results):
    """task_results maps task to (delta_by_year, ci). Holds on at least 2 of the 3 tasks."""
    return sum(1 for delta, ci in task_results.values() if task_holds(delta, ci)) >= 2


def hispanic_sanity_ok(shares_by_task):
    """shares_by_task maps task to (share_2019, share_2021) of D1 among HISP != 1 respondents."""
    return all(s21 <= (1 - SANITY_MIN_RELATIVE_DROP) * s19 for s19, s21 in shares_by_task.values())


def load_results(out_dir):
    results, missing = {}, []
    for task in TASKS:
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


def fmt(vals, digits=3):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "n/a"
    arr = np.asarray(vals, dtype=float)
    sd = arr.std(ddof=1) if len(arr) > 1 else 0.0
    return f"{arr.mean():.{digits}f}±{sd:.{digits}f}"


def seed_values(results, task, model, fn):
    return [_num(fn(results[(task, model, s)])) for s in SEEDS]


def dpd_table(results, task, model):
    lines = [f"DPD by definition and year: {task}, {model} (mean±sd over seeds)"]
    header = "def   " + "".join(f"{y:>16}" for y in EVAL_YEARS)
    lines.append(header)
    for d in DEFINITIONS:
        row = f"{d:<6}"
        for y in EVAL_YEARS:
            vals = seed_values(results, task, model, lambda r: r["years"][str(y)]["dpd"][d])
            row += f"{fmt(vals):>16}"
        lines.append(row)
    return lines


def coding_table(results, task, model, definition):
    lines = [f"Coding effect Delta({definition}) = [DPD_y - DPD_2019] - [DPD_y(D3) - DPD_2019(D3)]: "
             f"{task}, {model}"]
    for y in DECISION_YEARS:
        vals = seed_values(results, task, model, lambda r: r["coding_effect"][str(y)][definition])
        signs = "".join("+" if v > 0 else "-" if v < 0 else "0" for v in vals)
        lines.append(f"  {y}: {fmt(vals, 4)}  per-seed signs {signs}")
    return lines


def spread_table(results, task, model):
    lines = [f"Definition spread S_y and S_y - S_2019: {task}, {model}"]
    for y in EVAL_YEARS:
        s = seed_values(results, task, model, lambda r: r["spread"][str(y)]["S"])
        ds = seed_values(results, task, model, lambda r: r["spread"][str(y)]["S_minus_S2019"])
        lines.append(f"  {y}: S={fmt(s, 4)}  S-S2019={fmt(ds, 4)}")
    return lines


def hisp_share(results, task, year):
    vals = [_num(results[(task, "hgb", s)]["years"][str(year)]["hisp_d1_share"]) for s in SEEDS]
    return float(np.mean(vals))


def delta_by_year_for(results, task, model, definition="D1"):
    return {y: seed_values(results, task, model, lambda r: r["coding_effect"][str(y)][definition])
            for y in DECISION_YEARS}


def verdict_lines(results, model):
    task_results = {}
    lines = []
    for task in TASKS:
        delta = delta_by_year_for(results, task, model)
        ci = [_num(v) for v in results[(task, model, 0)]["bootstrap"]["delta2021_D1_minus_D3"]["ci95"]]
        task_results[task] = (delta, ci)
        lines.append(f"  {task}: sign/size={sign_condition(delta)}  bootstrap={bootstrap_condition(ci)}  "
                     f"CI=[{ci[0]:+.4f}, {ci[1]:+.4f}]  holds={task_holds(delta, ci)}")
    return task_results, lines


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS_DIR))
    args = ap.parse_args(argv)
    results = load_results(args.out)
    specs = {r["config"]["spec_version"] for r in results.values()}
    if specs != {SPEC_VERSION}:
        raise SystemExit(f"unexpected spec versions in results: {specs}")
    stale = [k for k, r in results.items() if r["config"] != make_config(*k)]
    if stale:
        raise SystemExit(f"results with a config that differs from the current one: {stale}")

    print(f"Premise experiment E0 summary ({len(results)} runs, out={args.out})\n")
    for model in MODELS:
        for task in TASKS:
            print("\n".join(dpd_table(results, task, model)) + "\n")
        for task in TASKS:
            print("\n".join(coding_table(results, task, model, "D1")))
            print("\n".join(coding_table(results, task, model, "D2")))
            print("\n".join(coding_table(results, task, model, "B1")))
            print("\n".join(coding_table(results, task, model, "B2")))
            print("\n".join(spread_table(results, task, model)) + "\n")

    print("Share of D1 (RAC1P==1) among Hispanic respondents (HISP != 1), test split, mean over seeds:")
    sanity = {}
    for task in TASKS:
        s19 = hisp_share(results, task, TRAIN_YEAR)
        s21 = hisp_share(results, task, 2021)
        sanity[task] = (s19, s21)
        print(f"  {task}: 2019={s19:.4f}  2021={s21:.4f}  relative change={(s21 - s19) / s19:+.1%}")
    sane = hispanic_sanity_ok(sanity)
    print(f"  sanity check (2021 share at least {SANITY_MIN_RELATIVE_DROP:.0%} below 2019 for every task): "
          f"{'OK' if sane else 'FAILED'}\n")

    for model in MODELS:
        print(f"Decision rule, model={model}" + (" (primary)" if model == "hgb" else " (reported, not decisive)"))
        task_results, lines = verdict_lines(results, model)
        print("\n".join(lines))
        if not sane:
            print("  PREMISE NOT ASSESSED: Hispanic sanity check failed, no conclusion drawn\n")
            continue
        holds = premise_holds(task_results)
        print("  " + ("PREMISE HOLDS" if holds else "PREMISE FAILS") + "\n")


if __name__ == "__main__":
    main()
