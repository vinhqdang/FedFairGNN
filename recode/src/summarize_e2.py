"""Tables and the pre-registered hypotheses H4-H6 for the constraint experiment (E2).

Rules as fixed in docs/05_e2_constraints.md. Means are seed means; NaN never passes a condition.
Usage: python -m src.summarize_e2 [--out results/e2] [--tasks ACSIncome ACSPublicCoverage]
"""
import argparse
import json
import math

import numpy as np

from src.e2 import DEFAULT_TASKS, METHODS, RESULTS_DIR, SPEC_VERSION, make_config, result_path
from src.experiments import E1
from src.run import EVAL_YEARS

SEEDS = (0, 1, 2)
DECISION_YEAR = "2021"
CONSTRAINED = ("eg_lr", "rw_hgb", "to_hgb")
UNCONSTRAINED_FOR = {"eg_lr": "none_lr", "rw_hgb": "none_hgb", "to_hgb": "none_hgb"}
POST_PROCESSING = "to_hgb"
BASELINES = ("rw_hgb", "eg_lr")
EXCESS_THRESHOLD = 0.02
HALF = 0.5


def _num(v):
    return float("nan") if v is None else float(v)


def _finite(values):
    return len(values) > 0 and all(math.isfinite(v) for v in values)


def seed_mean(values):
    vals = [_num(v) for v in values]
    if not _finite(vals):
        return float("nan")
    return float(np.mean(vals))


def same_sign(values):
    vals = [_num(v) for v in values]
    if not _finite(vals):
        return False
    return all(v > 0 for v in vals) or all(v < 0 for v in vals)


def ci_excludes_zero(ci):
    lo, hi = _num(ci[0]), _num(ci[1])
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return False
    return lo > 0 or hi < 0


def h4_task_holds(excess_by_seed, ci):
    """Per task for eg_lr: |seed mean of DPD_2021(D1) - DPD_2019(D1)| >= 0.02 with the same sign in every seed,
    and the bootstrap interval of Delta(2021) (seed 0) excludes 0."""
    mean = seed_mean(excess_by_seed)
    return (math.isfinite(mean) and abs(mean) >= EXCESS_THRESHOLD and same_sign(excess_by_seed)
            and ci_excludes_zero(ci))


def h4_supported(task_holds):
    """task_holds maps task to the per-task condition; H4 needs at least 2 tasks."""
    return sum(1 for v in task_holds.values() if v) >= 2


def h5_method_ok(pairs):
    """pairs maps task to (seed mean of Delta(2021) for the constrained method, same for the unconstrained model).
    The constrained |Delta| must be at least half the unconstrained |Delta| on at least 2 tasks."""
    count = 0
    for constrained, unconstrained in pairs.values():
        c, u = _num(constrained), _num(unconstrained)
        if math.isfinite(c) and math.isfinite(u) and abs(c) >= HALF * abs(u):
            count += 1
    return count >= 2


def h5_supported(pairs_by_method):
    """H5 holds when the condition holds for every constrained method."""
    return bool(pairs_by_method) and all(h5_method_ok(p) for p in pairs_by_method.values())


def h6_supported(excess_by_task):
    """excess_by_task maps task to {"to_hgb": seed mean E(2021), "rw_hgb": ..., "eg_lr": ...}.
    H6 needs |E(2021)| of to_hgb to exceed that of rw_hgb and of eg_lr on at least 2 tasks."""
    count = 0
    for vals in excess_by_task.values():
        e = {m: _num(vals[m]) for m in (POST_PROCESSING,) + BASELINES}
        if not _finite(list(e.values())):
            continue
        post = abs(e[POST_PROCESSING])
        if all(post > abs(e[b]) for b in BASELINES):
            count += 1
    return count >= 2


def load_results(out_dir, tasks):
    results, missing = {}, []
    for task in tasks:
        for method in METHODS:
            for seed in SEEDS:
                path = result_path(out_dir, task, method, seed)
                if not path.exists():
                    missing.append(str(path))
                    continue
                with open(path) as f:
                    results[(task, method, seed)] = json.load(f)
    if missing:
        raise SystemExit("missing results:\n" + "\n".join(missing))
    return results


def _seed_values(results, task, method, fn):
    return [_num(fn(results[(task, method, s)])) for s in SEEDS]


def fmt(vals, digits=3):
    arr = np.asarray([_num(v) for v in vals], dtype=float)
    if not np.all(np.isfinite(arr)):
        return "n/a"
    sd = arr.std(ddof=1) if len(arr) > 1 else 0.0
    return f"{arr.mean():.{digits}f}±{sd:.{digits}f}"


def method_table(results, task, method):
    lines = [f"{task}, {method} (mean±sd over seeds, pooled national)"]
    header = "  metric        " + "".join(f"{y:>16}" for y in EVAL_YEARS)
    lines.append(header)
    for name, fn in (("AUC", lambda r, y: r["years"][y]["auc"]),
                     ("accuracy", lambda r, y: r["years"][y]["acc"])):
        row = f"  {name:<14}"
        for y in map(str, EVAL_YEARS):
            row += f"{fmt(_seed_values(results, task, method, lambda r: fn(r, y))):>16}"
        lines.append(row)
    for d in ("D1", "D2", "D3"):
        row = f"  DPD {d:<10}"
        for y in map(str, EVAL_YEARS):
            row += f"{fmt(_seed_values(results, task, method, lambda r: r['years'][y]['dpd'][d])):>16}"
        lines.append(row)
    row = "  Delta(D1-D3)  "
    for y in map(str, EVAL_YEARS):
        row += f"{fmt(_seed_values(results, task, method, lambda r: r['delta'][y]), 4):>16}"
    lines.append(row)
    row = "  E = DPD-DPD19  "
    for y in map(str, EVAL_YEARS):
        row += f"{fmt(_seed_values(results, task, method, lambda r: r['excess'][y]), 4):>16}"
    lines.append(row)
    boot = results[(task, method, 0)]["bootstrap"]["delta2021_D1_minus_D3"]
    lines.append(f"  bootstrap Delta(2021) seed 0: point={_num(boot['point']):+.4f} "
                 f"CI=[{_num(boot['ci95'][0]):+.4f}, {_num(boot['ci95'][1]):+.4f}]")
    return lines


def _auc_note(results, task):
    return {m: results[(task, m, 0)]["auc_source"] for m in METHODS}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS_DIR))
    ap.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS))
    args = ap.parse_args(argv)
    tasks = tuple(dict.fromkeys(t for v in args.tasks for t in v.split(",") if t))
    bad = [t for t in tasks if t not in E1.tasks]
    if bad:
        raise SystemExit(f"tasks not in the E1 task list: {bad}")
    results = load_results(args.out, tasks)
    specs = {r["config"]["spec_version"] for r in results.values()}
    if specs != {SPEC_VERSION}:
        raise SystemExit(f"unexpected spec versions in results: {specs}")
    stale = [k for k, r in results.items() if r["config"] != make_config(*k, E1)]
    if stale:
        raise SystemExit(f"results with a config that differs from the current one: {stale}")

    print(f"Constraint experiment E2 summary ({len(results)} runs, out={args.out})\n")
    for task in tasks:
        for method in METHODS:
            print("\n".join(method_table(results, task, method)) + "\n")
        print("AUC source: " + ", ".join(f"{m}={s}" for m, s in _auc_note(results, task).items()) + "\n")

    task_holds, h4_detail = {}, []
    excess_mean = {}
    for task in tasks:
        excess_mean[task] = {m: seed_mean(_seed_values(results, task, m, lambda r: r["excess"][DECISION_YEAR]))
                             for m in CONSTRAINED}
        ci = results[(task, "eg_lr", 0)]["bootstrap"]["delta2021_D1_minus_D3"]["ci95"]
        excess = _seed_values(results, task, "eg_lr", lambda r: r["excess"][DECISION_YEAR])
        task_holds[task] = h4_task_holds(excess, ci)
        h4_detail.append(f"  {task} eg_lr: E(2021) mean={excess_mean[task]['eg_lr']:+.4f} "
                         f"signs={_signs(excess)} bootstrap CI=[{_num(ci[0]):+.4f}, {_num(ci[1]):+.4f}] "
                         f"per-task condition={task_holds[task]}")

    print("Pre-registered hypotheses")
    print("H4 (constraints break under recoding: eg_lr, at least 2 tasks with |E(2021)| >= 0.02, same sign in "
          "all seeds, bootstrap CI of Delta(2021) excludes 0):")
    print("\n".join(h4_detail))
    h4 = h4_supported(task_holds)
    print("  H4: " + ("SUPPORTED" if h4 else "NOT SUPPORTED") + "\n")

    pairs_by_method = {}
    print("H5 (the coding effect is not removed: |Delta(2021)| seed mean of each constrained method is at least "
          "half of its unconstrained model of the same family, on at least 2 tasks):")
    for method in CONSTRAINED:
        base = UNCONSTRAINED_FOR[method]
        pairs = {}
        for task in tasks:
            c = seed_mean(_seed_values(results, task, method, lambda r: r["delta"][DECISION_YEAR]))
            u = seed_mean(_seed_values(results, task, base, lambda r: r["delta"][DECISION_YEAR]))
            pairs[task] = (c, u)
        pairs_by_method[method] = pairs
        detail = "  ".join(f"{t}: {c:+.4f} vs {base} {u:+.4f}" for t, (c, u) in pairs.items())
        print(f"  {method}: {detail}  condition={h5_method_ok(pairs)}")
    h5 = h5_supported(pairs_by_method)
    print("  H5: " + ("SUPPORTED" if h5 else "NOT SUPPORTED") + "\n")

    print("H6 (post-processing is most exposed: on at least 2 tasks |E(2021)| of to_hgb exceeds that of rw_hgb "
          "and eg_lr, seed means):")
    for task in tasks:
        v = excess_mean[task]
        print(f"  {task}: to_hgb={v['to_hgb']:+.4f} rw_hgb={v['rw_hgb']:+.4f} eg_lr={v['eg_lr']:+.4f}")
    h6 = h6_supported({t: {m: excess_mean[t][m] for m in CONSTRAINED} for t in tasks})
    print("  H6: " + ("SUPPORTED" if h6 else "NOT SUPPORTED"))
    if not h4 and not h5:
        print("\nH4 and H5 both not supported: the constraint part is dropped and reported as a negative result.")


def _signs(vals):
    return "".join("+" if _num(v) > 0 else "-" if _num(v) < 0 else "0" for v in vals)


if __name__ == "__main__":
    main()
