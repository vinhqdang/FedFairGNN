"""Client-side edge defences, edge statistics, and server aggregators.

None of the defences reads the sensitive attribute; it is used only to compute the
statistics reported by the premise experiment.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .corruption import symmetrise

NAN = float("nan")


def _mean(x: torch.Tensor) -> float:
    return float(x.float().mean()) if x.numel() > 0 else NAN


def _safe_div(a: float, b: float) -> float:
    if b is None or a is None or math.isnan(a) or math.isnan(b) or b == 0:
        return NAN
    return a / b


def cosine_pairs(H: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    Hn = F.normalize(H, dim=1, eps=1e-12)
    return (Hn[pairs[0]] * Hn[pairs[1]]).sum(1)


def edge_stats(pairs, pinj, removed, sens, minority: int, added=None) -> dict:
    """Edge statistics of one defence call on one client's base graph.

    pairs   (2, m) undirected base edges, pinj (m,) injected flags, removed (m,) bool.
    added   optional (2, a) undirected edges the defence added (repair).
    """
    inter = sens[pairs[0]] != sens[pairs[1]]
    clean = ~pinj
    rc = removed & clean
    n_rem = int(removed.sum())
    tp = int((removed & pinj).sum())
    n_inj = int(pinj.sum())

    b_clean = _mean(inter[clean])
    r_clean = _mean(inter[rc])

    n = sens.shape[0]
    deg = torch.zeros(n)
    lost = torch.zeros(n)
    cu, cv = pairs[0][clean], pairs[1][clean]
    deg.index_add_(0, cu, torch.ones(cu.numel()))
    deg.index_add_(0, cv, torch.ones(cv.numel()))
    ru, rv = pairs[0][rc], pairs[1][rc]
    lost.index_add_(0, ru, torch.ones(ru.numel()))
    lost.index_add_(0, rv, torch.ones(rv.numel()))
    has = deg > 0
    frac = lost[has] / deg[has]
    is_min = (sens == minority)[has]

    out = {
        "m_base": int(pairs.shape[1]),
        "b_clean": b_clean,
        "r_clean": r_clean,
        "D": _safe_div(r_clean, b_clean),
        "n_removed": n_rem,
        "n_removed_clean": int(rc.sum()),
        "n_injected": n_inj,
        "precision": tp / n_rem if (n_rem > 0 and n_inj > 0) else NAN,
        "recall": tp / n_inj if n_inj > 0 else NAN,
        "minority_clean_loss": _mean(frac[is_min]),
        "majority_clean_loss": _mean(frac[~is_min]),
    }
    if added is not None:
        out["n_added"] = int(added.shape[1])
        out["added_inter"] = _mean(sens[added[0]] != sens[added[1]]) if added.shape[1] > 0 else NAN
    return out


def prune(edge_index, inj, H, p: float, sens, minority: int):
    """GNNGuard-style: drop the round(p*|E|) undirected edges with lowest cosine."""
    pairs, pinj = _pairs_with_flags(edge_index, inj)
    m = pairs.shape[1]
    k = int(round(p * m))
    cos = cosine_pairs(H, pairs)
    order = torch.argsort(cos, stable=True)
    removed = torch.zeros(m, dtype=torch.bool)
    removed[order[:k]] = True
    new_ei, new_inj = symmetrise(pairs[:, ~removed], pinj[~removed])
    return new_ei, new_inj, edge_stats(pairs, pinj, removed, sens, minority)


def _pairs_with_flags(edge_index, inj):
    """Undirected (u<v) pairs and their injected flags, in a canonical order."""
    u = torch.minimum(edge_index[0], edge_index[1])
    v = torch.maximum(edge_index[0], edge_index[1])
    keep = u != v
    u, v, f = u[keep], v[keep], inj[keep]
    if u.numel() == 0:
        return torch.zeros(2, 0, dtype=torch.long), torch.zeros(0, dtype=torch.bool)
    n = int(v.max()) + 1
    keys, inverse = torch.unique(u * n + v, return_inverse=True)
    flags = torch.zeros(keys.numel(), dtype=torch.long)
    flags.scatter_reduce_(0, inverse, f.long(), reduce="amax")
    return torch.stack([keys // n, keys % n]), flags.bool()


def repair_score(H: torch.Tensor, edge_index: torch.Tensor) -> float:
    """s_k = tr(H^T L H) / tr(H^T H) with L the unnormalised Laplacian of the graph.

    tr(H^T L H) equals the sum of ||h_u - h_v||^2 over undirected edges.
    """
    pairs, _ = _pairs_with_flags(edge_index, torch.zeros(edge_index.shape[1], dtype=torch.bool))
    num = ((H[pairs[0]] - H[pairs[1]]) ** 2).sum()
    den = (H ** 2).sum()
    return float(num / den) if float(den) > 0 else NAN


def repair_weights(scores, sizes) -> np.ndarray:
    """w_k = n_k * clip(exp(-(s_k - median(s)) / MAD(s)), 0, 1), so 0 <= w_k <= n_k."""
    s = np.asarray(scores, dtype=float).copy()
    n = np.asarray(sizes, dtype=float)
    if np.isnan(s).all():
        return n.copy()
    s[np.isnan(s)] = np.nanmedian(s)      # undefined score (empty embedding): neutral weight
    med = np.median(s)
    mad = max(float(np.median(np.abs(s - med))), 1e-12)
    factor = np.clip(np.exp(-(s - med) / mad), 0.0, 1.0)
    return factor * n


def repair_client(edge_index, inj, H, sens, minority: int,
                  low_pct: float = 10.0, high_pct: float = 90.0, chunk: int = 1024):
    """FedSDR-style client edits (approximation written from the paper's abstract).

    (a) remove undirected edges whose cosine is below the 10th percentile of edge cosines;
    (b) for every node, add an edge to its most similar non-neighbour (in the base graph)
        if that cosine exceeds the 90th percentile of edge cosines.
    """
    pairs, pinj = _pairs_with_flags(edge_index, inj)
    m = pairs.shape[1]
    n = H.shape[0]
    if m == 0:
        out = edge_stats(pairs, pinj, torch.zeros(0, dtype=torch.bool), sens, minority,
                         added=torch.zeros(2, 0, dtype=torch.long))
        return edge_index, inj, out

    cos = cosine_pairs(H, pairs)
    lo = float(np.percentile(cos.numpy(), low_pct))
    hi = float(np.percentile(cos.numpy(), high_pct))
    removed = cos < lo

    Hn = F.normalize(H, dim=1, eps=1e-12)
    src, dst = edge_index[0], edge_index[1]
    best_val = torch.full((n,), -float("inf"))
    best_idx = torch.zeros(n, dtype=torch.long)
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        sims = Hn[start:end] @ Hn.T
        block = torch.zeros(end - start, n, dtype=torch.bool)
        sel = (src >= start) & (src < end)
        block[src[sel] - start, dst[sel]] = True
        block[torch.arange(end - start), torch.arange(start, end)] = True
        sims = sims.masked_fill(block, -float("inf"))
        val, idx = sims.max(dim=1)
        best_val[start:end] = val
        best_idx[start:end] = idx

    cand = torch.arange(n)
    ok = torch.isfinite(best_val) & (best_val > hi)
    a = torch.minimum(cand[ok], best_idx[ok])
    b = torch.maximum(cand[ok], best_idx[ok])
    added = torch.unique(torch.stack([a, b]), dim=1) if a.numel() > 0 else torch.zeros(2, 0, dtype=torch.long)

    kept = pairs[:, ~removed]
    all_pairs = torch.cat([kept, added], dim=1)
    all_inj = torch.cat([pinj[~removed], torch.zeros(added.shape[1], dtype=torch.bool)])
    new_ei, new_inj = symmetrise(all_pairs, all_inj)
    out = edge_stats(pairs, pinj, removed, sens, minority, added=added)
    out["cos_low"] = lo
    out["cos_high"] = hi
    return new_ei, new_inj, out


# --------------------------------------------------------------------------- #
# Server aggregators over flat parameter vectors V with shape (K, P)
# --------------------------------------------------------------------------- #
def fedavg(V: torch.Tensor, weights) -> torch.Tensor:
    w = torch.as_tensor(weights, dtype=V.dtype)
    w = w / w.sum()
    return (w[:, None] * V).sum(0)


def coordinate_median(V: torch.Tensor) -> torch.Tensor:
    K = V.shape[0]
    S, _ = torch.sort(V, dim=0)
    if K % 2 == 1:
        return S[K // 2]
    return 0.5 * (S[K // 2 - 1] + S[K // 2])


def trimmed_mean(V: torch.Tensor, beta: float = 0.1) -> torch.Tensor:
    K = V.shape[0]
    k = int(beta * K)
    if 2 * k >= K:
        raise ValueError("beta trims every client")
    S, _ = torch.sort(V, dim=0)
    return S[k:K - k].mean(0)


def multikrum(V: torch.Tensor, f: int = 3, m: int | None = None):
    """Multi-Krum: score_i = sum of squared distances to the K-f-2 nearest other clients;
    average the m = K-f clients with the lowest scores. Returns (aggregate, selected idx)."""
    K = V.shape[0]
    m = K - f if m is None else m
    nb = K - f - 2
    if nb < 1:
        raise ValueError("need K - f - 2 >= 1")
    D = torch.cdist(V, V) ** 2
    D.fill_diagonal_(float("inf"))
    scores = torch.sort(D, dim=1).values[:, :nb].sum(1)
    selected = torch.argsort(scores, stable=True)[:m]
    return V[selected].mean(0), selected.tolist()
