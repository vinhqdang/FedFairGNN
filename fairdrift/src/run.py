"""One E0 run: train an MLP or GCN on 2014 (federated or central), evaluate on every year and state.

Usage (from fairdrift/):  python -m src.run --model gcn --mode fed --seed 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import nn
from torch_geometric.nn import GCNConv

from .data import STATES, TRAIN_YEAR, YEARS, load

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = str(ROOT / "data")
DEFAULT_OUT = str(ROOT / "results" / "e0")
MODELS = ("mlp", "gcn")
MODES = ("fed", "central")
HIDDEN = 64
DROPOUT = 0.5
LR = 0.01
WEIGHT_DECAY = 5e-4
LOCAL_STEPS = 5
CENTRAL_STEPS = 500
DEFAULT_ROUNDS = 100
THRESHOLD = 0.5


class MLP(nn.Module):
    def __init__(self, in_dim, hidden=HIDDEN, dropout=DROPOUT):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x, edge_index=None):
        h = F.relu(self.lin1(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h).squeeze(-1)


class GCN(nn.Module):
    def __init__(self, in_dim, hidden=HIDDEN, dropout=DROPOUT):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden, 1)
        self.dropout = dropout

    def forward(self, x, edge_index):
        h = F.relu(self.conv1(x, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, edge_index).squeeze(-1)


def build_model(name, in_dim):
    if name == "mlp":
        return MLP(in_dim)
    if name == "gcn":
        return GCN(in_dim)
    raise ValueError(f"unknown model {name!r}")


def get_vector(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()]).clone()


def set_vector(model, vec):
    """Copy a flat vector into the parameters. The parameters keep their own storage, so later
    optimiser steps never write into ``vec``."""
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(vec[offset:offset + n].view_as(p))
            offset += n


def train_steps(model, opt, graph, steps):
    model.train()
    tr = graph["train"]
    for _ in range(steps):
        opt.zero_grad()
        logits = model(graph["x"], graph["edge_index"])
        loss = F.binary_cross_entropy_with_logits(logits[tr], graph["y"][tr])
        loss.backward()
        opt.step()


def local_update(model, global_vec, client):
    """Start from the global vector, run LOCAL_STEPS Adam steps with a fresh optimiser, return the new vector."""
    set_vector(model, global_vec)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    train_steps(model, opt, client, LOCAL_STEPS)
    return get_vector(model)


def train_fed(model, clients, rounds):
    """FedAvg over the clients (weights = training node counts). Final model = last round."""
    global_vec = get_vector(model)
    sizes = torch.tensor([float(c["train"].sum()) for c in clients], dtype=torch.float64)
    weights = (sizes / sizes.sum()).float()
    for _ in range(rounds):
        V = torch.stack([local_update(model, global_vec, c) for c in clients])
        global_vec = (weights[:, None] * V).sum(dim=0)
    set_vector(model, global_vec)


def pool(clients):
    """Union of client graphs as one disconnected graph (node indices shifted per client)."""
    xs, ys, trs, eis = [], [], [], []
    offset = 0
    for c in clients:
        xs.append(c["x"])
        ys.append(c["y"])
        trs.append(c["train"])
        eis.append(c["edge_index"] + offset)
        offset += c["x"].shape[0]
    return {"x": torch.cat(xs), "y": torch.cat(ys), "train": torch.cat(trs),
            "edge_index": torch.cat(eis, dim=1)}


def train_central(model, clients):
    graph = pool(clients)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    train_steps(model, opt, graph, CENTRAL_STEPS)


def _np(t):
    return t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)


def accuracy(y, p, threshold=THRESHOLD):
    y, p = _np(y).ravel(), _np(p).ravel().astype(float)
    return float(((p >= threshold).astype(int) == y).mean())


def auc(y, p):
    y, p = _np(y).ravel(), _np(p).ravel().astype(float)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def demographic_parity_difference(p, s, threshold=THRESHOLD):
    """|P(yhat=1 | s=0) - P(yhat=1 | s=1)| with yhat = 1[p >= threshold]."""
    yhat = (_np(p).ravel().astype(float) >= threshold).astype(float)
    s = _np(s).ravel()
    if (s == 0).sum() == 0 or (s == 1).sum() == 0:
        return float("nan")
    return float(abs(yhat[s == 0].mean() - yhat[s == 1].mean()))


def equalized_odds(y, p, s, threshold=THRESHOLD):
    """max(|TPR gap|, |FPR gap|) between s=0 and s=1."""
    y = _np(y).ravel()
    yhat = (_np(p).ravel().astype(float) >= threshold).astype(int)
    s = _np(s).ravel()
    gaps = []
    for label in (1, 0):
        r0 = yhat[(y == label) & (s == 0)]
        r1 = yhat[(y == label) & (s == 1)]
        if len(r0) == 0 or len(r1) == 0:
            return float("nan")
        gaps.append(abs(float(r0.mean()) - float(r1.mean())))
    return float(max(gaps))


@torch.no_grad()
def predict(model, graph):
    model.eval()
    return torch.sigmoid(model(graph["x"], graph["edge_index"]))


def evaluate(model, data):
    """Pooled and per-state metrics on the test split of every (year, state)."""
    pooled, per_state = {}, {}
    for year in YEARS:
        ys, ps, rs, ss = [], [], [], []
        per_state[str(year)] = {}
        for state in STATES:
            c = data[(year, state)]
            te = c["test"]
            p = predict(model, c)[te]
            y, race, sex = c["y"][te], c["race"][te], c["sex"][te]
            per_state[str(year)][state] = {
                "dpd_race": demographic_parity_difference(p, race),
                "dpd_sex": demographic_parity_difference(p, sex),
                "acc": accuracy(y, p),
            }
            ys.append(y)
            ps.append(p)
            rs.append(race)
            ss.append(sex)
        y, p = torch.cat(ys), torch.cat(ps)
        race, sex = torch.cat(rs), torch.cat(ss)
        pooled[str(year)] = {
            "auc": auc(y, p),
            "acc": accuracy(y, p),
            "dpd_race": demographic_parity_difference(p, race),
            "eo_race": equalized_odds(y, p, race),
            "dpd_sex": demographic_parity_difference(p, sex),
            "eo_sex": equalized_odds(y, p, sex),
            "n_test": int(len(y)),
        }
    return pooled, per_state


def result_name(model, mode, seed):
    return f"{model}__{mode}__s{seed}.json"


def run(model, mode, seed, rounds=DEFAULT_ROUNDS, root=DEFAULT_ROOT, out=DEFAULT_OUT):
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    data = load(root, seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    in_dim = data[(TRAIN_YEAR, STATES[0])]["x"].shape[1]
    net = build_model(model, in_dim)
    train_clients = [data[(TRAIN_YEAR, st)] for st in STATES]
    if mode == "fed":
        train_fed(net, train_clients, rounds)
    else:
        train_central(net, train_clients)
    pooled, per_state = evaluate(net, data)
    result = {
        "config": {
            "model": model, "mode": mode, "seed": seed, "rounds": rounds,
            "local_steps": LOCAL_STEPS, "central_steps": CENTRAL_STEPS,
            "lr": LR, "weight_decay": WEIGHT_DECAY, "hidden": HIDDEN, "dropout": DROPOUT,
            "train_year": TRAIN_YEAR, "years": list(YEARS), "states": list(STATES),
            "clients": len(STATES) if mode == "fed" else 1, "threshold": THRESHOLD,
        },
        "pooled": pooled,
        "per_state": per_state,
    }
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / result_name(model, mode, seed)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as fh:
        json.dump(result, fh, indent=2)
    tmp.replace(path)
    return path


def result_is_current(path, model, mode, seed, rounds=DEFAULT_ROUNDS):
    """True if ``path`` holds a complete result produced with exactly this configuration."""
    try:
        with open(path) as fh:
            cfg = json.load(fh)["config"]
    except (OSError, ValueError, KeyError):
        return False
    return (cfg.get("model") == model and cfg.get("mode") == mode and cfg.get("seed") == seed
            and cfg.get("rounds") == rounds and cfg.get("local_steps") == LOCAL_STEPS
            and cfg.get("central_steps") == CENTRAL_STEPS and cfg.get("lr") == LR
            and cfg.get("weight_decay") == WEIGHT_DECAY)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    path = run(a.model, a.mode, a.seed, a.rounds, a.root, a.out)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
