"""Summarise premise-experiment JSON files and print the pre-registered decision rule.

Usage (from fairq/):  python -m src.premise.summarize --results results/pilot
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .run import DEFAULT_OUT

EDGE_DEFENCES = ("prune", "repair")
CLIENT_DEFENCES = ("repair", "median", "trimmed_mean", "multikrum")
DISTANCE_DEFENCES = ("median", "trimmed_mean")
COLS = [
    ("AUC", lambda r: r["final"]["auc"]),
    ("DPD", lambda r: r["final"]["dpd"]),
    ("EO", lambda r: r["final"]["eo"]),
    ("acc_g0", lambda r: r["final"]["acc_g0"]),
    ("acc_g1", lambda r: r["final"]["acc_g1"]),
    ("D", lambda r: (r.get("edge_stats") or {}).get("D")),
    ("prec", lambda r: (r.get("edge_stats") or {}).get("precision")),
    ("recall", lambda r: (r.get("edge_stats") or {}).get("recall")),
    ("minLoss", lambda r: (r.get("edge_stats") or {}).get("minority_clean_loss")),
    ("majLoss", lambda r: (r.get("edge_stats") or {}).get("majority_clean_loss")),
    ("rho", lambda r: _rho(r)),
]


def _rho(r):
    """Mechanism correlation of a run: minority share vs weight/selection (repair, multikrum)
    or vs distance of the update to the aggregate (median, trimmed_mean)."""
    sp = (r.get("client_stats") or {}).get("spearman") or {}
    for k in ("minority_vs_weight", "minority_vs_selection", "minority_vs_distance"):
        if k in sp:
            return sp[k]
    return None


def _f(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def _ms(vals):
    v = [x for x in vals if _f(x)]
    if not v:
        return "--", float("nan")
    m = float(np.mean(v))
    s = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    return f"{m:.4f}±{s:.4f}", m


def load(results_dir):
    runs = []
    for path in sorted(Path(results_dir).glob("*.json")):
        with open(path) as fh:
            runs.append(json.load(fh))
    return runs


def table(runs):
    groups = defaultdict(list)
    for r in runs:
        c = r["config"]
        key = (c["dataset"], c["q"], c["defence"], c["p"] if c["defence"] == "prune" else None)
        groups[key].append(r)
    names = ["dataset", "q", "defence", "p", "n"] + [c[0] for c in COLS]
    lines = ["| " + " | ".join(names) + " |", "|" + "---|" * len(names)]
    for key in sorted(groups, key=lambda k: (k[0], k[1], k[2], k[3] or 0)):
        rs = groups[key]
        row = [key[0], f"{key[1]:g}", key[2], "" if key[3] is None else f"{key[3]:g}", str(len(rs))]
        for _, fn in COLS:
            row.append(_ms([fn(r) for r in rs])[0])
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def decision_rule(runs, q=0.3):
    """Pre-registered rule, evaluated at corruption level q.

    Per dataset, a defence passes condition 1 if mean(DPD_def - DPD_none) >= 0.02 over matched
    seeds and every seed's paired difference is > 0. Condition 2 is D >= 1.2 (mean over seeds)
    for prune/repair, or a Spearman over clean clients (mean over seeds): <= -0.3 for repair
    weights and multikrum selection, >= +0.3 for median/trimmed_mean (minority share vs
    distance of the update to the aggregate).
    The premise holds if at least two datasets have a defence meeting both.
    """
    by = defaultdict(dict)  # (dataset, defence) -> seed -> run
    for r in runs:
        c = r["config"]
        if c["q"] != q:
            continue
        d = c["defence"] if c["defence"] != "prune" else "prune"
        by[(c["dataset"], d)][c["seed"]] = r
    datasets = sorted({k[0] for k in by})
    lines, passing = [], {}
    for ds in datasets:
        none = by.get((ds, "none"), {})
        for d in ("prune", "repair", "median", "trimmed_mean", "multikrum"):
            runs_d = by.get((ds, d), {})
            seeds = sorted(set(none) & set(runs_d))
            if not seeds:
                continue
            dp = [(runs_d[s]["final"]["dpd"], none[s]["final"]["dpd"]) for s in seeds]
            if any(not _f(a) or not _f(b) for a, b in dp):
                lines.append(f"  {ds:8s} {d:13s} undefined DPD in some seed -> no")
                continue
            diffs = [a - b for a, b in dp]
            cond1 = float(np.mean(diffs)) >= 0.02 and all(x > 0 for x in diffs)
            if d in EDGE_DEFENCES:
                Ds = [(runs_d[s].get("edge_stats") or {}).get("D") for s in seeds]
                mD = _nanmean(Ds)
                cond2_edge = mD >= 1.2
            else:
                mD = float("nan")
                cond2_edge = False
            if d in CLIENT_DEFENCES:
                rhos = [_rho(runs_d[s]) for s in seeds]
                mrho = _nanmean(rhos)
                if not _f(mrho):
                    cond2_client = False
                elif d in DISTANCE_DEFENCES:
                    cond2_client = mrho >= 0.3
                else:
                    cond2_client = mrho <= -0.3
            else:
                mrho = float("nan")
                cond2_client = False
            cond2 = cond2_edge or cond2_client
            ok = cond1 and cond2
            if ok:
                passing.setdefault(ds, []).append(d)
            lines.append(
                f"  {ds:8s} {d:13s} n={len(seeds)} meanΔDPD={np.mean(diffs):+.4f} "
                f"all>0={all(x > 0 for x in diffs)} cond1={cond1} | "
                f"meanD={mD:.3f} mean_rho={mrho:.3f} cond2={cond2} -> {'PASS' if ok else 'no'}")
    holds = len(passing) >= 2
    out = [f"Decision rule at q={q:g}:"] + lines
    out.append(f"datasets with a passing defence: {sorted(passing)}")
    out.append(f"PREMISE {'HOLDS' if holds else 'FAILS'} (needs >= 2 datasets)")
    return "\n".join(out), holds


def _nanmean(vals):
    v = [x for x in vals if _f(x)]
    return float(np.mean(v)) if v else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=DEFAULT_OUT)
    ap.add_argument("--q", type=float, default=0.3)
    a = ap.parse_args(argv)
    runs = load(a.results)
    print(f"{len(runs)} runs from {a.results}\n")
    print(table(runs))
    print()
    text, _ = decision_rule(runs, q=a.q)
    print(text)
    if any(r["config"]["q"] == 0.0 for r in runs):
        print()
        text0, _ = decision_rule(runs, q=0.0)
        print("(q=0 shown for reference; the rule is applied at q=0.3)")
        print(text0)


if __name__ == "__main__":
    main()
