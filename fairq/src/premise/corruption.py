"""Data-level structural corruption of a client graph.

Edges are undirected: ``edge_index`` is symmetric and the returned ``inj`` mask is
aligned with its columns, with both directions of an injected edge marked True.
"""
from __future__ import annotations

import numpy as np
import torch


def undirected_pairs(edge_index: torch.Tensor) -> torch.Tensor:
    """Unique undirected pairs (u < v), no self loops, shape (2, m)."""
    u = torch.minimum(edge_index[0], edge_index[1])
    v = torch.maximum(edge_index[0], edge_index[1])
    keep = u != v
    return torch.unique(torch.stack([u[keep], v[keep]]), dim=1)


def symmetrise(pairs: torch.Tensor, inj_pairs: torch.Tensor):
    """Undirected pairs (u < v) with per-pair flags -> symmetric edge_index and mask."""
    ei = torch.cat([pairs, pairs.flip(0)], dim=1)
    mask = torch.cat([inj_pairs, inj_pairs])
    return ei, mask


def inject(edge_index: torch.Tensor, num_nodes: int, ratio: float,
           rng: np.random.Generator, sens=None, inter: bool = False):
    """Add round(ratio * |E|) random undirected edges between uniformly chosen node pairs.

    New edges avoid self loops, existing edges and each other. With ``inter=True``
    the endpoints must belong to different sensitive groups (``sens`` required).
    Returns (corrupted symmetric edge_index, boolean mask of injected directed columns).
    """
    if inter and sens is None:
        raise ValueError("inject_inter needs the sensitive attribute")
    base = undirected_pairs(edge_index)
    m = base.shape[1]
    n_new = int(round(ratio * m))
    base_np = base.cpu().numpy()
    seen = set((base_np[0] * num_nodes + base_np[1]).tolist())
    s_np = None if sens is None else np.asarray(sens.cpu() if isinstance(sens, torch.Tensor) else sens)

    new_u, new_v = [], []
    rounds = 0
    while len(new_u) < n_new:
        rounds += 1
        if rounds > 1000:
            raise RuntimeError("could not sample enough distinct non-edges for injection")
        need = n_new - len(new_u)
        a = rng.integers(0, num_nodes, size=2 * need + 16)
        b = rng.integers(0, num_nodes, size=2 * need + 16)
        u, v = np.minimum(a, b), np.maximum(a, b)
        ok = u != v
        if inter:
            ok &= s_np[u] != s_np[v]
        for x, y in zip(u[ok].tolist(), v[ok].tolist()):
            key = x * num_nodes + y
            if key in seen:
                continue
            seen.add(key)
            new_u.append(x)
            new_v.append(y)
            if len(new_u) == n_new:
                break

    new_pairs = torch.tensor([new_u, new_v], dtype=torch.long).reshape(2, -1)
    pairs = torch.cat([base, new_pairs], dim=1)
    inj_pairs = torch.cat([torch.zeros(m, dtype=torch.bool), torch.ones(n_new, dtype=torch.bool)])
    return symmetrise(pairs, inj_pairs)


def inject_inter(edge_index: torch.Tensor, num_nodes: int, ratio: float,
                 rng: np.random.Generator, sens):
    """Stress case: injected edges only between nodes of different sensitive groups."""
    return inject(edge_index, num_nodes, ratio, rng, sens=sens, inter=True)
