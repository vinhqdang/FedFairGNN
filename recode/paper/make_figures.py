"""Figures for the paper, built from results/e1 (hgb, seeds 0..2)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "e1"
OUT = Path(__file__).resolve().parent / "figures"
YEARS = ["2019", "2021", "2022", "2023"]
TASKS = [("ACSIncome", "Income"), ("ACSPublicCoverage", "Public coverage")]
SERIES = [("D1", "White alone", "#257de0", "o"),
          ("D2", "White alone or in comb.", "#f47230", "s"),
          ("D3", "Non-Hispanic White alone", "#00b894", "^")]
INK, GRID = "#333333", "#d9d9d9"

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})


def runs(task):
    return [json.load(open(RES / f"{task}__hgb__s{s}.json")) for s in (0, 1, 2)]


def figure_dpd():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=False)
    x = np.array([2019, 2021, 2022, 2023])
    for ax, (task, title) in zip(axes, TASKS):
        rs = runs(task)
        for key, label, color, marker in SERIES:
            vals = np.array([[r["years"][y]["dpd"][key] for y in YEARS] for r in rs])
            m, s = vals.mean(0), vals.std(0)
            ax.errorbar(x, m, yerr=s, color=color, marker=marker, ms=4, lw=1.4, capsize=2, label=label)
        ax.axvspan(2019.4, 2020.6, color="#eeeeee", zorder=0)
        ax.text(2020, ax.get_ylim()[1], "2020\nrecoding", ha="center", va="top", fontsize=6.5, color=INK)
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.set_xticks(x)
        ax.set_ylabel("DPD (White group vs rest)")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=7)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "dpd_by_year.pdf")


def figure_states():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.0))
    for ax, (task, title) in zip(axes, TASKS):
        rs = runs(task)
        states = sorted(rs[0]["states"])
        share, delta = [], []
        for st in states:
            d = []
            for r in rs:
                y19, y21 = r["states"][st]["years"]["2019"], r["states"][st]["years"]["2021"]
                d.append((y21["dpd"]["D1"] - y19["dpd"]["D1"]) - (y21["dpd"]["D3"] - y19["dpd"]["D3"]))
            delta.append(np.mean(d))
            share.append(np.mean([r["states"][st]["years"]["2019"]["hisp_share"] for r in rs]))
        share, delta = np.array(share), np.array(delta)
        rho = spearmanr(share, np.abs(delta)).correlation
        ax.axhline(0, color=INK, lw=0.5)
        ax.scatter(share * 100, delta, s=12, color="#257de0", edgecolor="white", linewidth=0.4)
        for st, sx, dy in zip(states, share, delta):
            if st in ("CA", "TX", "NM", "FL", "NY", "AZ"):
                ax.annotate(st, (sx * 100, dy), fontsize=6, xytext=(3, 2), textcoords="offset points", color=INK)
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.text(0.02, 0.95, f"Spearman (share, |effect|) = {rho:.2f}", transform=ax.transAxes,
                fontsize=6.5, va="top", color=INK)
        ax.set_xlabel("Hispanic share of test persons, 2019 (%)")
        ax.set_ylabel("Coding effect, 2021")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "states.pdf")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    figure_dpd()
    figure_states()
    print("ok")
