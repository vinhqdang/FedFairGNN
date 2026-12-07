"""Print the E0 drift tables and the pre-registered decision rule.

Usage (from fairdrift/):  python -m src.summarize --results results/e0
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .data import STATES, TRAIN_YEAR, YEARS
from .run import DEFAULT_OUT, DEFAULT_ROUNDS, MODES, MODELS, result_is_current

SEEDS = (0, 1, 2)
DRIFT_YEARS = tuple(y for y in YEARS if y != TRAIN_YEAR)
LATE_YEAR = 2023
CELLS = (("gcn", "race"), ("mlp", "race"), ("gcn", "sex"), ("mlp", "sex"))
PRIMARY = ("gcn", "race")
T_DRIFT = 0.02
T_LEVEL = 0.01
T_STATE = 0.05
MIN_STATES = 3
STD_RATIO = 1.5


def _same_sign(a, axis=0):
    return np.all(a > 0, axis=axis) | np.all(a < 0, axis=axis)


def cond1(d_fed, years=DRIFT_YEARS):
    """Drift exists: some year with |mean over seeds of d| >= T_DRIFT and the same sign in all seeds.
    d_fed has shape (seeds, years)."""
    d_fed = np.asarray(d_fed, dtype=float)
    m = d_fed.mean(axis=0)
    hit = (np.abs(m) >= T_DRIFT) & _same_sign(d_fed)
    ok = bool(np.any(hit))
    return {"ok": ok, "years": [y for y, h in zip(years, hit) if h]}


def cond2a(d_fed, d_cen):
    """mean over years of |d_fed| - |d_central| >= T_LEVEL (averaged over seeds), positive in every seed.
    Both inputs have shape (seeds, years)."""
    diff = np.abs(np.asarray(d_fed, dtype=float)) - np.abs(np.asarray(d_cen, dtype=float))
    per_seed = diff.mean(axis=1)
    mean = float(per_seed.mean())
    ok = bool(mean >= T_LEVEL and np.all(per_seed > 0))
    return {"ok": ok, "mean": mean, "per_seed": per_seed.tolist()}


def cond2b(sd_fed, sd_cen):
    """Heterogeneity in the latest year. Inputs: per-state drift d(2023), shape (seeds, states).
    At least MIN_STATES states with |mean over seeds| >= T_STATE and one sign in all seeds, and the
    across-state SD (per seed, averaged over seeds) of fed is >= STD_RATIO times that of central."""
    sd_fed = np.asarray(sd_fed, dtype=float)
    sd_cen = np.asarray(sd_cen, dtype=float)
    m = sd_fed.mean(axis=0)
    qualifying = int(np.sum((np.abs(m) >= T_STATE) & _same_sign(sd_fed)))
    std_fed = float(np.std(sd_fed, axis=1, ddof=1).mean())
    std_cen = float(np.std(sd_cen, axis=1, ddof=1).mean())
    if std_cen > 0:
        ratio = std_fed / std_cen
    else:
        ratio = float("inf") if std_fed > 0 else float("nan")
    ok = bool(qualifying >= MIN_STATES and ratio >= STD_RATIO)
    return {"ok": ok, "qualifying_states": qualifying, "std_fed": std_fed,
            "std_cen": std_cen, "ratio": ratio}


RECODED_YEARS = (2021, 2022, 2023)


def race_safeguard(race_cond1, sex_cond1):
    """Race drift seen only after the 2020 race recoding counts only if sex also drifts."""
    if not race_cond1["ok"]:
        return False
    if any(y not in RECODED_YEARS for y in race_cond1["years"]):
        return True
    return bool(sex_cond1["ok"])


def decision(d_fed, d_cen, sd_fed_late, sd_cen_late, years=DRIFT_YEARS):
    c1 = cond1(d_fed, years)
    c2a = cond2a(d_fed, d_cen)
    c2b = cond2b(sd_fed_late, sd_cen_late)
    holds = bool(c1["ok"] and (c2a["ok"] or c2b["ok"]))
    return {"cond1": c1, "cond2a": c2a, "cond2b": c2b, "holds": holds}


def load_runs(results_dir, model, mode):
    runs = []
    for seed in SEEDS:
        path = Path(results_dir) / f"{model}__{mode}__s{seed}.json"
        if not path.exists():
            return None
        if not result_is_current(path, model, mode, seed, DEFAULT_ROUNDS):
            raise ValueError(f"{path} was not produced with the specified configuration; delete it and rerun the grid")
        with open(path) as fh:
            runs.append(json.load(fh))
    return runs


def pooled_dpd(runs, attr):
    """(seeds, years) matrix of pooled DPD, columns in YEARS order (2014 first)."""
    return np.array([[r["pooled"][str(y)][f"dpd_{attr}"] for y in YEARS] for r in runs], dtype=float)


def state_dpd(runs, attr, year):
    """(seeds, states) matrix of per-state DPD in one year."""
    return np.array([[r["per_state"][str(year)][st][f"dpd_{attr}"] for st in STATES] for r in runs],
                    dtype=float)


def drift(mat):
    """d(y) = DPD(y) - DPD(2014) for the drift years (2014 is column 0)."""
    return mat[:, 1:] - mat[:, :1]


def _fmt(vals):
    vals = np.asarray(vals, dtype=float)
    if len(vals) == 1:
        return f"{vals[0]:+.4f}"
    return f"{vals.mean():+.4f}±{vals.std(ddof=1):.4f}"


def report(results_dir):
    lines = []
    lines.append("Drift d(y) = DPD(y) - DPD(2014), pooled, mean±std over seeds")
    header = "cell          mode     " + " ".join(f"{y:>16d}" for y in DRIFT_YEARS)
    lines.append(header)
    results = {}
    for model, attr in CELLS:
        for mode in MODES:
            runs = load_runs(results_dir, model, mode)
            if runs is None:
                lines.append(f"{model}/{attr:5s} {mode:8s} MISSING RUNS")
                continue
            mat = pooled_dpd(runs, attr)
            d = drift(mat)
            results[(model, attr, mode)] = runs
            cells = " ".join(f"{_fmt(d[:, j]):>16s}" for j in range(d.shape[1]))
            lines.append(f"{model}/{attr:5s} {mode:8s} {cells}")
    lines.append("")
    lines.append("Pooled DPD(2014) baseline, mean±std over seeds")
    for model, attr in CELLS:
        for mode in MODES:
            if (model, attr, mode) in results:
                base = pooled_dpd(results[(model, attr, mode)], attr)[:, 0]
                lines.append(f"  {model}/{attr} {mode:8s} {_fmt(base)}")
    lines.append("")

    verdicts = {}
    for model, attr in CELLS:
        key_f, key_c = (model, attr, "fed"), (model, attr, "central")
        label = f"{model}/{attr}"
        if key_f not in results or key_c not in results:
            lines.append(f"{label}: rule not evaluated (missing runs)")
            continue
        d_fed = drift(pooled_dpd(results[key_f], attr))
        d_cen = drift(pooled_dpd(results[key_c], attr))
        late_fed = state_dpd(results[key_f], attr, LATE_YEAR) - state_dpd(results[key_f], attr, TRAIN_YEAR)
        late_cen = state_dpd(results[key_c], attr, LATE_YEAR) - state_dpd(results[key_c], attr, TRAIN_YEAR)
        dec = decision(d_fed, d_cen, late_fed, late_cen)
        verdicts[(model, attr)] = dec
        c1, c2a, c2b = dec["cond1"], dec["cond2a"], dec["cond2b"]
        lines.append(f"{label}: cond1={c1['ok']} (years {c1['years']}) | "
                     f"cond2a={c2a['ok']} (mean diff {c2a['mean']:+.4f}, per seed "
                     f"{[round(x, 4) for x in c2a['per_seed']]}) | "
                     f"cond2b={c2b['ok']} (states {c2b['qualifying_states']}/{len(STATES)}, "
                     f"sd fed {c2b['std_fed']:.4f} cen {c2b['std_cen']:.4f}, ratio {c2b['ratio']:.2f}) | "
                     f"rule satisfied={dec['holds']}")
    lines.append("")
    if PRIMARY in verdicts:
        dec = verdicts[PRIMARY]
        holds = dec["holds"]
        sex_dec = verdicts.get(("gcn", "sex"))
        if holds and dec["cond1"]["ok"]:
            if sex_dec is None:
                safe = all(y not in RECODED_YEARS for y in dec["cond1"]["years"])
            else:
                safe = race_safeguard(dec["cond1"], sex_dec["cond1"])
            lines.append(f"Race-coding safeguard passed: {safe}")
            holds = holds and safe
        lines.append("Primary cell gcn/race decides:")
        lines.append("PREMISE HOLDS" if holds else "PREMISE FAILS")
    else:
        lines.append("PRIMARY CELL gcn/race INCOMPLETE: decision not evaluated")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    print(report(a.results))


if __name__ == "__main__":
    main()
