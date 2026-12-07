"""Partition a global graph into per-client induced subgraphs (Dirichlet over labels).

Trimmed from clamp_rt/src/data/partition.py: only the uniform and Dirichlet regimes.
"""
from __future__ import annotations

from typing import List

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import subgraph


def _induced(data: Data, node_idx: torch.Tensor) -> Data:
    ei, _ = subgraph(node_idx, data.edge_index, relabel_nodes=True, num_nodes=data.num_nodes)
    sub = Data(
        x=data.x[node_idx],
        edge_index=ei,
        y=data.y[node_idx],
        sensitive_attr=data.sensitive_attr[node_idx],
        train_mask=data.train_mask[node_idx],
        val_mask=data.val_mask[node_idx],
        test_mask=data.test_mask[node_idx],
    )
    if hasattr(data, "meta"):
        sub.meta = data.meta
    return sub


def _uniform(n: int, k: int, gen) -> List[torch.Tensor]:
    perm = torch.randperm(n, generator=gen)
    return [perm[i::k] for i in range(k)]


def _dirichlet(values: np.ndarray, k: int, alpha: float, gen, floor: float = 0.05) -> List[torch.Tensor]:
    """Assign nodes to clients so each client's class mix ~ Dirichlet(alpha), with a
    uniform proportion floor so no client is single-class (Hsu et al., 2019)."""
    rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,), generator=gen).item()))
    client_idx: List[List[int]] = [[] for _ in range(k)]
    for cls in np.unique(values):
        idx = np.where(values == cls)[0]
        rng.shuffle(idx)
        props = rng.dirichlet(alpha * np.ones(k))
        props = (1 - floor * k) * props + floor
        props = props / props.sum()
        cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
        for c, part in enumerate(np.split(idx, cuts)):
            client_idx[c].extend(part.tolist())
    return [torch.tensor(sorted(c), dtype=torch.long) for c in client_idx]


def _given(data: Data, num_clients: int) -> List[torch.Tensor]:
    """Clients fixed by the dataset: ``data.client_of`` holds a client id in 0..num_clients-1
    for every node (ACS: the state of each person). Every client must be non-empty."""
    if not hasattr(data, "client_of"):
        raise ValueError("partition method 'given' needs data.client_of")
    co = data.client_of.cpu().numpy()
    if set(np.unique(co).tolist()) != set(range(num_clients)):
        raise ValueError(f"client_of must take exactly the values 0..{num_clients - 1}")
    return [torch.as_tensor(np.where(co == c)[0], dtype=torch.long) for c in range(num_clients)]


def partition_graph(data: Data, num_clients: int, method: str = "dirichlet",
                    alpha: float = 0.5, by: str = "label", seed: int = 42) -> List[Data]:
    gen = torch.Generator().manual_seed(seed)
    if method == "uniform":
        parts = _uniform(data.num_nodes, num_clients, gen)
    elif method == "dirichlet":
        vals = (data.y if by == "label" else data.sensitive_attr).cpu().numpy()
        parts = _dirichlet(vals, num_clients, alpha, gen)
    elif method == "given":
        return [_induced(data, idx) for idx in _given(data, num_clients)]
    else:
        raise ValueError(f"Unknown partition method '{method}'")
    return [_induced(data, idx) for idx in parts if len(idx) > 0]


def partition_stats(clients: List[Data]) -> List[dict]:
    stats = []
    for i, c in enumerate(clients):
        y, s = c.y, c.sensitive_attr
        stats.append({
            "client": i,
            "nodes": int(c.num_nodes),
            "edges": int(c.edge_index.shape[1]),
            "pos_rate": round(float(y.float().mean()), 4),
            "group1_rate": round(float((s == 1).float().mean()), 4),
            "train": int(c.train_mask.sum()),
        })
    return stats
