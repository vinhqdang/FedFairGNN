"""One premise-experiment run: corrupt client graphs, train FedAvg-style with a defence,
evaluate pooled client test predictions, and write one JSON file.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from ..data import load_dataset, partition_graph
from ..metrics import fairness_report
from .corruption import inject, inject_inter, undirected_pairs
from .defences import (coordinate_median, edge_stats, fedavg, multikrum, prune,
                       repair_client, repair_score, repair_weights, trimmed_mean)
from .model import GCN

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = str(ROOT / "data")
DEFAULT_OUT = str(ROOT / "results" / "runs")

DEFENCES = ("none", "prune", "repair", "median", "trimmed_mean", "multikrum")
CORRUPTIONS = ("inject", "inject_inter")

DEFAULTS = dict(
    num_clients=10, alpha=0.3, ratio=0.5, hidden=64, dropout=0.5,
    lr=0.01, weight_decay=5e-4, local_steps=5, eval_every=10, stat_window=10,
    trim_beta=0.1, mk_f=3, low_pct=10.0, high_pct=90.0,
)


def result_name(dataset: str, defence: str, q: float, seed: int, p=None) -> str:
    tag = f"prune-p{p:g}" if defence == "prune" else defence
    return f"{dataset}__{tag}__q{q:g}__s{seed}.json"


@lru_cache(maxsize=8)
def get_dataset(name: str, seed: int, root: str):
    return load_dataset(name, root=root, seed=seed)


def _nanmean(vals):
    v = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
    return float(np.mean(v)) if v else float("nan")


def _spearman(x, y) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return float("nan")
    rho = spearmanr(x, y).statistic
    return float(rho)


def defended_graph(defence, c, model, p, minority, cfg):
    """Client-side defence on the client's base (corrupted) graph under the current model.

    Returns (edge_index, injected mask, edge stats or None, repair score or None).
    """
    if defence in ("none", "median", "trimmed_mean", "multikrum"):
        return c["ei"], c["inj"], None, None
    with torch.no_grad():
        H = model.embed(c["x"], c["ei"])
    if defence == "prune":
        ei, inj, st = prune(c["ei"], c["inj"], H, p, c["s"], minority)
        return ei, inj, st, None
    score = repair_score(H, c["ei"])
    ei, inj, st = repair_client(c["ei"], c["inj"], H, c["s"], minority,
                                low_pct=cfg["low_pct"], high_pct=cfg["high_pct"])
    return ei, inj, st, score


def load_vector(model, vec):
    """Copy a flat vector into the model parameters.

    ``vector_to_parameters`` makes the parameters views of ``vec``, so in-place optimiser
    steps would overwrite the caller's global vector; copy instead.
    """
    with torch.no_grad():
        vector_to_parameters(vec.detach().clone(), model.parameters())
        for prm in model.parameters():
            prm.data = prm.data.clone()


def local_update(model, gvec, c, ei, cfg):
    """Local training: ``local_steps`` full-batch Adam steps (fresh optimiser) on the
    client's training nodes, starting from the global vector (which is left unchanged)."""
    load_vector(model, gvec)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    tr = c["train"]
    for _ in range(cfg["local_steps"]):
        opt.zero_grad()
        logits = model(c["x"], ei)
        loss = F.binary_cross_entropy_with_logits(logits[tr], c["y"][tr])
        loss.backward()
        opt.step()
    return parameters_to_vector(model.parameters()).detach().clone()


def aggregate(defence, V, sizes, scores, cfg):
    """Returns (new global vector, selected client indices or None, normalised weights or None)."""
    K = V.shape[0]
    if defence in ("none", "prune"):
        w = np.asarray(sizes, dtype=float)
        return fedavg(V, w), None, w / w.sum()
    if defence == "repair":
        w = repair_weights(scores, sizes)
        return fedavg(V, w), None, w / w.sum()
    if defence == "median":
        return coordinate_median(V), None, None
    if defence == "trimmed_mean":
        return trimmed_mean(V, cfg["trim_beta"]), None, None
    if defence == "multikrum":
        agg, sel = multikrum(V, f=cfg["mk_f"], m=K - cfg["mk_f"])
        return agg, sel, None
    raise ValueError(defence)


def evaluate(model, gvec, clients, defence, p, minority, cfg):
    load_vector(model, gvec)
    model.eval()
    ys, ps, ss = [], [], []
    for c in clients:
        if c["n_test"] == 0:
            continue
        ei, _, _, _ = defended_graph(defence, c, model, p, minority, cfg)
        prob = model.predict(c["x"], ei)
        ys.append(c["y"][c["test"]])
        ps.append(prob[c["test"]])
        ss.append(c["s"][c["test"]])
    y, pr, s = torch.cat(ys), torch.cat(ps), torch.cat(ss)
    return fairness_report(y.numpy(), pr.numpy(), s.numpy())


def run_experiment(data, *, dataset: str, seed: int, q: float, defence: str,
                   p=None, rounds: int = 100, corruption: str = "inject",
                   progress=None, **overrides) -> dict:
    if defence not in DEFENCES:
        raise ValueError(f"unknown defence {defence!r}")
    if corruption not in CORRUPTIONS:
        raise ValueError(f"unknown corruption {corruption!r}")
    if defence == "prune" and p is None:
        raise ValueError("prune needs p")
    if defence != "prune":
        p = None
    cfg = {**DEFAULTS, **overrides}

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    t_start = time.perf_counter()

    # minority = smaller sensitive group in the full graph (fixed once per dataset)
    s_full = data.sensitive_attr
    minority = 1 if int((s_full == 1).sum()) < int((s_full == 0).sum()) else 0

    # ACS clients are the 10 states (fixed by the data); every other dataset uses Dirichlet over labels.
    method = "given" if dataset.lower() == "acs" else "dirichlet"
    if method == "given" and cfg["num_clients"] != 10:
        raise ValueError("dataset acs has 10 clients (one per state); num_clients must be 10")
    parts = partition_graph(data, cfg["num_clients"], method=method,
                            alpha=cfg["alpha"], by="label", seed=seed)
    K = len(parts)
    gen = torch.Generator().manual_seed(seed)
    n_corr = int(round(q * K))
    corrupted = sorted(torch.randperm(K, generator=gen)[:n_corr].tolist())
    corrupted_set = set(corrupted)

    clients = []
    for k, part in enumerate(parts):
        ei = part.edge_index
        inj = torch.zeros(ei.shape[1], dtype=torch.bool)
        if k in corrupted_set:
            rng = np.random.default_rng([seed, k, 17])
            if corruption == "inject":
                ei, inj = inject(ei, part.num_nodes, cfg["ratio"], rng)
            else:
                ei, inj = inject_inter(ei, part.num_nodes, cfg["ratio"], rng, part.sensitive_attr)
        clients.append(dict(
            k=k, x=part.x, y=part.y, s=part.sensitive_attr,
            train=part.train_mask, test=part.test_mask,
            ei=ei, inj=inj, n=int(part.num_nodes),
            n_train=int(part.train_mask.sum()), n_test=int(part.test_mask.sum()),
            corrupted=k in corrupted_set,
            minority_share=float((part.sensitive_attr == minority).float().mean()),
            n_base_edges=int(undirected_pairs(part.edge_index).shape[1]),
            n_injected=int(inj.sum()) // 2,
        ))
    sizes = [c["n_train"] for c in clients]

    model = GCN(data.x.shape[1], cfg["hidden"], cfg["dropout"])
    gvec = parameters_to_vector(model.parameters()).detach().clone()

    edge_recs = []                      # (round, stats) per client per round
    weight_sum = np.zeros(K)
    select_cnt = np.zeros(K)
    dist_sum = np.zeros(K)
    client_rounds = 0
    curve, round_s = [], []
    final = None

    for t in range(1, rounds + 1):
        t0 = time.perf_counter()
        load_vector(model, gvec)
        model.eval()
        eff, scores = [], np.full(K, np.nan)
        for c in clients:
            ei, inj, st, sc = defended_graph(defence, c, model, p, minority, cfg)
            eff.append((ei, inj))
            if st is not None:
                edge_recs.append((t, st))
            if sc is not None:
                scores[c["k"]] = sc

        V = torch.stack([
            local_update(model, gvec, c, eff[c["k"]][0], cfg) if c["n_train"] > 0 else gvec.clone()
            for c in clients
        ])
        gvec, sel, wnorm = aggregate(defence, V, sizes, scores, cfg)
        client_rounds += 1
        if wnorm is not None:
            weight_sum += np.asarray(wnorm)
        if sel is not None:
            select_cnt[sel] += 1
        if defence in ("median", "trimmed_mean"):
            dist_sum += torch.linalg.norm(V - gvec[None, :], dim=1).numpy()
        round_s.append(time.perf_counter() - t0)

        if t % cfg["eval_every"] == 0 or t == rounds:
            rep = evaluate(model, gvec, clients, defence, p, minority, cfg)
            curve.append({"round": t, "auc": rep["auc"], "dpd": rep["dpd"],
                          "acc": rep["acc"], "eo": rep["eo"]})
            final = rep
            if progress:
                progress(f"round {t}/{rounds} auc={rep['auc']:.4f} dpd={rep['dpd']:.4f}")

    # ---- edge statistics (last stat_window rounds, averaged over rounds and clients)
    window = min(cfg["stat_window"], rounds)
    edge_stats_out = None
    if defence in ("prune", "repair"):
        recs = [st for t, st in edge_recs if t > rounds - window]
        keys = [k for k in recs[0].keys() if k not in ("m_base",)] if recs else []
        edge_stats_out = {k: _nanmean([r[k] for r in recs]) for k in keys}
        edge_stats_out["n_records"] = len(recs)
        edge_stats_out["window_rounds"] = window

    # ---- client statistics (all rounds)
    client_stats_out = None
    if defence in ("repair", "median", "trimmed_mean", "multikrum"):
        per_client = []
        for c in clients:
            k = c["k"]
            per_client.append({
                "client": k,
                "corrupted": c["corrupted"],
                "minority_share": c["minority_share"],
                "n_nodes": c["n"],
                "n_train": c["n_train"],
                "mean_weight": float(weight_sum[k] / client_rounds) if defence == "repair" else None,
                "times_selected": int(select_cnt[k]) if defence == "multikrum" else None,
                "mean_distance": float(dist_sum[k] / client_rounds)
                if defence in ("median", "trimmed_mean") else None,
            })
        clean = [r for r in per_client if not r["corrupted"]]
        mshare = [r["minority_share"] for r in clean]
        spear = {}
        if defence == "repair":
            spear["minority_vs_weight"] = _spearman(mshare, [r["mean_weight"] for r in clean])
        if defence == "multikrum":
            spear["minority_vs_selection"] = _spearman(mshare, [r["times_selected"] for r in clean])
        if defence in ("median", "trimmed_mean"):
            # informational only: these rules have no weight or selection signal
            spear["minority_vs_distance"] = _spearman(mshare, [r["mean_distance"] for r in clean])
        client_stats_out = {"per_client": per_client, "n_clean": len(clean),
                            "rounds": client_rounds, "spearman": spear}

    return {
        "config": {
            "dataset": dataset, "seed": seed, "q": q, "defence": defence, "p": p,
            "rounds": rounds, "corruption": corruption, "minority_value": minority,
            "num_nodes": int(data.num_nodes), "num_undirected_edges": int(undirected_pairs(data.edge_index).shape[1]),
            "num_clients": K, "corrupted_clients": corrupted,
            "n_injected_total": int(sum(c["n_injected"] for c in clients)),
            **cfg,
        },
        "final": final,
        "curve": curve,
        "edge_stats": edge_stats_out,
        "client_stats": client_stats_out,
        "clients": [{k: c[k] for k in ("k", "n", "n_train", "n_test", "corrupted",
                                       "minority_share", "n_base_edges", "n_injected")}
                    for c in clients],
        "timing": {"total_s": time.perf_counter() - t_start,
                   "mean_round_s": float(np.mean(round_s)),
                   "round_s": round_s},
    }


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, torch.Tensor):
        return _jsonable(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else None
    return o


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as fh:
        json.dump(_jsonable(obj), fh, indent=1, allow_nan=False)
    os.replace(tmp, path)


def run(dataset: str, seed: int, q: float, defence: str, p=None, rounds: int = 100,
        out_dir: str = DEFAULT_OUT, data_root: str = DEFAULT_DATA_ROOT,
        corruption: str = "inject", data=None, overwrite: bool = False, progress=None) -> Path:
    if defence != "prune":
        p = None
    out = Path(out_dir) / result_name(dataset, defence, q, seed, p)
    if out.exists() and not overwrite:
        return out
    if data is None:
        data = get_dataset(dataset, seed, data_root)
    res = run_experiment(data, dataset=dataset, seed=seed, q=q, defence=defence, p=p,
                         rounds=rounds, corruption=corruption, progress=progress)
    write_json(out, res)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--q", type=float, default=0.0)
    ap.add_argument("--defence", required=True, choices=DEFENCES)
    ap.add_argument("--p", type=float, default=None)
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--out_dir", default=DEFAULT_OUT)
    ap.add_argument("--corruption", default="inject", choices=CORRUPTIONS)
    ap.add_argument("--data_root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    out = run(a.dataset, a.seed, a.q, a.defence, a.p, a.rounds, a.out_dir, a.data_root,
              a.corruption, overwrite=a.overwrite, progress=print)
    print(f"wrote {out} in {time.perf_counter() - t0:.1f}s")
    return out


if __name__ == "__main__":
    main()
