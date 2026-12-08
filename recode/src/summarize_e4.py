"""Tables and the pre-registered hypotheses H10-H12 for the confirmatory test (E4).

Decisions follow docs/10_e4_confirmatory.md: H10 on ACSPublicCoverage with none_hgb, H11 on ACSIncome with
to_hgb (against none_hgb), H12 on ACSPublicCoverage with to_hgb. Bootstrap intervals come from seed 3. A value
that is missing or not finite fails its condition, so NaN never passes.
Usage: python -m src.summarize_e4 [--out results/e4]
"""
import argparse
import json
import math

import numpy as np

from src.e4 import GROUPS, METHODS, make_config, result_path
from src.experiments import E4

SEEDS = (3, 4, 5)
BOOTSTRAP_SEED = 3
YEARS = ("2019", "2022")
H10_TASK, H10_METHOD = "ACSPublicCoverage", "none_hgb"
H11_TASK, H11_METHOD, H11_BASE = "ACSIncome", "to_hgb", "none_hgb"
H12_TASK, H12_METHOD = "ACSPublicCoverage", "to_hgb"
H10_GAP_MAX = -0.10
H10_MIN_M_TEST = 1000
H10_MIN_M_POS = 200
H11_MIN_ABS = 0.02
H11_EXCESS_MIN = 0.01
H12_MIN_MEAN = 0.015
RATE_FIELDS = ("tpr", "fpr", "pred_pos_rate", "obs_pos_rate")


def _num(v):
    return float("nan") if v is None else float(v)


def _finite(vals):
    return len(vals) > 0 and all(math.isfinite(v) for v in vals)


def mean_if_finite(vals):
    vals = [_num(v) for v in vals]
    return float(np.mean(vals)) if _finite(vals) else float("nan")


def min_value(vals):
    """Smallest value, NaN if any value is missing or not finite."""
    vals = [_num(v) for v in vals]
    return min(vals) if _finite(vals) else float("nan")


def sign_consistent(vals):
    """True if every value is finite and all are positive or all are negative."""
    vals = [_num(v) for v in vals]
    return _finite(vals) and (all(v > 0 for v in vals) or all(v < 0 for v in vals))


def ci_excludes_zero(ci):
    lo, hi = (_num(v) for v in ci)
    return math.isfinite(lo) and math.isfinite(hi) and (lo > 0 or hi < 0)


def ci_below_zero(ci):
    hi = _num(ci[1])
    return math.isfinite(hi) and hi < 0


def ci_above_zero(ci):
    lo = _num(ci[0])
    return math.isfinite(lo) and lo > 0


def h10_holds(gap_by_seed, m_n_by_seed, m_pos_by_seed, ci):
    """H10: seed mean of TPR(M) - TPR(W29) in 2022 is <= -0.10, negative in every seed, bootstrap interval
    below 0, and M has at least 1,000 test persons and 200 positive test persons in every seed."""
    mean = mean_if_finite(gap_by_seed)
    gaps = [_num(v) for v in gap_by_seed]
    n_ok = _finite([_num(v) for v in m_n_by_seed]) and min(m_n_by_seed) >= H10_MIN_M_TEST
    pos_ok = _finite([_num(v) for v in m_pos_by_seed]) and min(m_pos_by_seed) >= H10_MIN_M_POS
    return (math.isfinite(mean) and mean <= H10_GAP_MAX and _finite(gaps) and all(g < 0 for g in gaps)
            and ci_below_zero(ci) and bool(n_ok) and bool(pos_ok))


def h11_holds(change_by_seed, ci, base_change_by_seed):
    """H11: seed mean of DPD_2022(D3) - DPD_2019(D3) under to_hgb has |mean| >= 0.02, the same sign in every
    seed, a bootstrap interval excluding 0, and |mean| exceeds |mean| of none_hgb by at least 0.01."""
    mean = mean_if_finite(change_by_seed)
    base = mean_if_finite(base_change_by_seed)
    return (math.isfinite(mean) and abs(mean) >= H11_MIN_ABS and sign_consistent(change_by_seed)
            and ci_excludes_zero(ci) and math.isfinite(base) and abs(mean) - abs(base) >= H11_EXCESS_MIN)


def h12_holds(e_by_seed, ci):
    """H12: seed mean of E(2022) = DPD_2022(D1) - DPD_2019(D1) under to_hgb is >= 0.015, positive in every
    seed, with a bootstrap interval above 0."""
    mean = mean_if_finite(e_by_seed)
    es = [_num(v) for v in e_by_seed]
    return (math.isfinite(mean) and mean >= H12_MIN_MEAN and _finite(es) and all(e > 0 for e in es)
            and ci_above_zero(ci))


def load_results(out_dir):
    results, missing = {}, []
    for task in E4.tasks:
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


def by_seed(results, task, method, fn):
    return [_num(fn(results[(task, method, s)])) for s in SEEDS]


def boot_ci(results, task, method, name):
    return results[(task, method, BOOTSTRAP_SEED)]["bootstrap"]["ci95"][name]


def fmt(vals, digits=4, signed=False):
    """Seed mean ± seed sd; n/a when a seed value is missing or not finite."""
    vals = [_num(v) for v in vals]
    if not _finite(vals):
        return "n/a"
    arr = np.asarray(vals, dtype=float)
    sd = arr.std(ddof=1) if len(arr) > 1 else 0.0
    sign = "+" if signed else ""
    return f"{arr.mean():{sign}.{digits}f}±{sd:.{digits}f}"


def fmt_count(vals):
    vals = [_num(v) for v in vals]
    if not _finite(vals):
        return "n/a"
    return f"{np.mean(vals):.0f}"


def signs(vals):
    return "".join("nan" if not math.isfinite(_num(v)) else "+" if v > 0 else "-" if v < 0 else "0"
                   for v in vals)


def fmt_ci(ci):
    lo, hi = (_num(v) for v in ci)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "[n/a]"
    return f"[{lo:+.4f}, {hi:+.4f}]"


def group_lines(results, task, method):
    lines = [f"Groups: {task}, {method} (mean±sd over seeds 3..5)",
             "group  year  n_test     n_pos      TPR             FPR             P(yhat=1)       P(y=1)"]
    for g in GROUPS:
        for y in YEARS:
            def field(name, _g=g, _y=y):
                return by_seed(results, task, method, lambda r: r["years"][_y]["groups"][_g][name])
            n = field("n")
            npos = field("n_pos")
            row = f"{g:<6} {y}  {fmt_count(n):>6}  {fmt_count(npos):>8}"
            row += f"  {fmt(field('tpr')):>14}  {fmt(field('fpr')):>14}"
            row += f"  {fmt(field('pred_pos_rate')):>14}  {fmt(field('obs_pos_rate')):>14}"
            lines.append(row)
    return lines


def dpd_lines(results, task, method):
    lines = [f"DPD and changes: {task}, {method}"]
    for d in ("D1", "D3"):
        row = f"  DPD({d}):"
        for y in YEARS:
            row += f"  {y}: {fmt(by_seed(results, task, method, lambda r: r['years'][y]['dpd'][d]))}"
        lines.append(row)
    lines.append("  DPD change D3 (2022 - 2019): "
                 + fmt(by_seed(results, task, method, lambda r: r["changes"]["dpd_change_D3"]), signed=True)
                 + f" signs {signs(by_seed(results, task, method, lambda r: r['changes']['dpd_change_D3']))}"
                 + f" CI(seed 3) {fmt_ci(boot_ci(results, task, method, 'dpd_change_D3'))}")
    lines.append("  E(2022) = DPD change D1: "
                 + fmt(by_seed(results, task, method, lambda r: r["changes"]["E_D1_2022"]), signed=True)
                 + f" signs {signs(by_seed(results, task, method, lambda r: r['changes']['E_D1_2022']))}"
                 + f" CI(seed 3) {fmt_ci(boot_ci(results, task, method, 'E_D1_2022'))}")
    lines.append("  TPR gap M - W29, 2019 and 2022: "
                 + "  ".join(f"{y}: {fmt(by_seed(results, task, method, lambda r: r['years'][y]['tpr_gap_M_W29']), signed=True)}"
                              for y in YEARS))
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(E4.results_dir))
    args = ap.parse_args(argv)
    results = load_results(args.out)
    stale = [k for k, r in results.items() if r["config"] != make_config(*k, E4)]
    if stale:
        raise SystemExit(f"results with a config that differs from the current one: {stale}")

    print(f"Confirmatory experiment E4 summary ({len(results)} runs, out={args.out})\n")
    for task in E4.tasks:
        for method in METHODS:
            print("\n".join(group_lines(results, task, method)) + "\n")
            print("\n".join(dpd_lines(results, task, method)) + "\n")

    print("Pre-registered hypotheses (seeds 3..5; bootstrap from seed 3, 1,000 resamples)")
    gap = by_seed(results, H10_TASK, H10_METHOD, lambda r: r["changes"]["tpr_gap_M_W29_2022"])
    m_n = by_seed(results, H10_TASK, H10_METHOD, lambda r: r["years"]["2022"]["groups"]["M"]["n"])
    m_pos = by_seed(results, H10_TASK, H10_METHOD, lambda r: r["years"]["2022"]["groups"]["M"]["n_pos"])
    h10 = h10_holds(gap, m_n, m_pos, boot_ci(results, H10_TASK, H10_METHOD, "tpr_gap_M_W29_2022"))
    print(f"  H10 {H10_TASK}, {H10_METHOD}: TPR(M)-TPR(W29) 2022 mean={fmt(gap, signed=True)} "
          f"signs={signs(gap)} CI={fmt_ci(boot_ci(results, H10_TASK, H10_METHOD, 'tpr_gap_M_W29_2022'))} "
          f"M n min={fmt_count([min_value(m_n)])} M positives min={fmt_count([min_value(m_pos)])}")
    print("  H10 (MENA under-prediction: gap <= -0.10, negative in every seed, CI below 0, M >= 1,000 and "
          ">= 200 positives in every seed): " + ("SUPPORTED" if h10 else "NOT SUPPORTED"))

    change11 = by_seed(results, H11_TASK, H11_METHOD, lambda r: r["changes"]["dpd_change_D3"])
    base11 = by_seed(results, H11_TASK, H11_BASE, lambda r: r["changes"]["dpd_change_D3"])
    h11 = h11_holds(change11, boot_ci(results, H11_TASK, H11_METHOD, "dpd_change_D3"), base11)
    print(f"  H11 {H11_TASK}, {H11_METHOD}: DPD change D3 mean={fmt(change11, signed=True)} "
          f"signs={signs(change11)} CI={fmt_ci(boot_ci(results, H11_TASK, H11_METHOD, 'dpd_change_D3'))}; "
          f"{H11_BASE} mean={fmt(base11, signed=True)}")
    print("  H11 (post-processing moves D3 DPD: |mean| >= 0.02, same sign, CI excludes 0, and exceeds "
          "none_hgb by >= 0.01): " + ("SUPPORTED" if h11 else "NOT SUPPORTED"))

    e12 = by_seed(results, H12_TASK, H12_METHOD, lambda r: r["changes"]["E_D1_2022"])
    h12 = h12_holds(e12, boot_ci(results, H12_TASK, H12_METHOD, "E_D1_2022"))
    print(f"  H12 {H12_TASK}, {H12_METHOD}: E(2022) mean={fmt(e12, signed=True)} signs={signs(e12)} "
          f"CI={fmt_ci(boot_ci(results, H12_TASK, H12_METHOD, 'E_D1_2022'))}")
    print("  H12 (post-processing loses its level: mean >= 0.015, positive in every seed, CI above 0): "
          + ("SUPPORTED" if h12 else "NOT SUPPORTED"))

    print("\nInformation only: TPR gap M - W29 2022 on ACSIncome")
    for method in METHODS:
        vals = by_seed(results, "ACSIncome", method, lambda r: r["changes"]["tpr_gap_M_W29_2022"])
        print(f"  ACSIncome, {method}: mean={fmt(vals, signed=True)} signs={signs(vals)} "
              f"CI={fmt_ci(boot_ci(results, 'ACSIncome', method, 'tpr_gap_M_W29_2022'))}")


if __name__ == "__main__":
    main()
