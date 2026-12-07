"""Dataset loaders for the premise experiment (German, Bail, Credit, Pokec-z/n, NBA).

Trimmed from clamp_rt/src/data/datasets.py. Files are downloaded on first use and
cached under ``<data_root>/raw``. Preprocessing: edges symmetrised, features z-scored,
sensitive attribute excluded from the feature matrix.
"""
from __future__ import annotations

import os
import urllib.request
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data

_NIFTY = "https://raw.githubusercontent.com/chirag126/nifty/main/dataset"
_FAIRGNN = "https://raw.githubusercontent.com/EnyanDai/FairGNN/main/dataset"

_FILES = {
    "german": [(f"{_NIFTY}/german/german.csv", "german.csv"),
               (f"{_NIFTY}/german/german_edges.txt", "german_edges.txt")],
    "credit": [(f"{_NIFTY}/credit/credit.csv", "credit.csv"),
               (f"{_NIFTY}/credit/credit_edges.txt.zip", "credit_edges.txt.zip")],
    "bail": [(f"{_NIFTY}/bail/bail.csv", "bail.csv"),
             (f"{_NIFTY}/bail/bail_edges.txt", "bail_edges.txt")],
}


@dataclass
class DatasetMeta:
    name: str
    sensitive_name: str
    label_name: str
    positive_meaning: str


def _download(url: str, dest: str) -> None:
    if os.path.exists(dest):
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"[data] downloading {url}")
    urllib.request.urlretrieve(url, dest)
    if dest.endswith(".zip"):
        with zipfile.ZipFile(dest) as zf:
            zf.extractall(os.path.dirname(dest))


def _fetch(name: str, root: str) -> str:
    raw = os.path.join(root, "raw", name)
    for url, fname in _FILES[name]:
        _download(url, os.path.join(raw, fname))
    return raw


def _edges_to_index(path: str, num_nodes: int) -> torch.Tensor:
    e = np.loadtxt(path).astype(np.int64)
    if e.ndim == 1:
        e = e.reshape(-1, 2)
    e = e[(e[:, 0] < num_nodes) & (e[:, 1] < num_nodes)]
    ei = torch.tensor(e.T, dtype=torch.long)
    ei = torch.cat([ei, ei.flip(0)], dim=1)
    return torch.unique(ei, dim=1)


def _standardise(x: np.ndarray) -> torch.Tensor:
    return torch.tensor(StandardScaler().fit_transform(x), dtype=torch.float32)


def _make_splits(y: torch.Tensor, seed: int, ratios=(0.5, 0.25, 0.25)) -> tuple:
    """Stratified train/val/test masks over the whole graph."""
    g = torch.Generator().manual_seed(seed)
    n = y.shape[0]
    train = torch.zeros(n, dtype=torch.bool)
    val = torch.zeros(n, dtype=torch.bool)
    test = torch.zeros(n, dtype=torch.bool)
    for cls in torch.unique(y):
        idx = torch.where(y == cls)[0]
        idx = idx[torch.randperm(len(idx), generator=g)]
        a = int(ratios[0] * len(idx))
        b = int((ratios[0] + ratios[1]) * len(idx))
        train[idx[:a]] = True
        val[idx[a:b]] = True
        test[idx[b:]] = True
    return train, val, test


def _load_tabular(name: str, sens: str, label: str, drop_cols, neg_label,
                  root: str, seed: int, meta: DatasetMeta) -> Data:
    raw = _fetch(name, root)
    df = pd.read_csv(os.path.join(raw, f"{name}.csv"))

    s_raw = df[sens]
    if not pd.api.types.is_numeric_dtype(s_raw):
        s = (s_raw.astype(str).str.lower().isin(["female", "1", "true"])).astype(int).values
    else:
        s = (s_raw.values > 0).astype(int)

    y_raw = df[label].values.astype(float)
    y = np.where(y_raw == neg_label, 0.0, 1.0) if neg_label is not None else y_raw.astype(float)

    feat_cols = [c for c in df.columns if c not in ([label, sens] + list(drop_cols))]
    x_df = df[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    x = _standardise(x_df.values.astype(np.float32))

    n = x.shape[0]
    edge_index = _edges_to_index(os.path.join(raw, f"{name}_edges.txt"), n)

    y_t = torch.tensor(y, dtype=torch.float32)
    train, val, test = _make_splits(y_t, seed)
    data = Data(
        x=x,
        edge_index=edge_index,
        y=y_t,
        sensitive_attr=torch.tensor(s, dtype=torch.long),
        train_mask=train, val_mask=val, test_mask=test,
    )
    data.meta = meta
    return data


def load_german(root="data", seed=42) -> Data:
    return _load_tabular(
        "german", sens="Gender", label="GoodCustomer",
        drop_cols=["OtherLoansAtStore", "PurposeOfLoan"], neg_label=-1,
        root=root, seed=seed,
        meta=DatasetMeta("german", "Gender", "GoodCustomer", "good credit customer"),
    )


def load_credit(root="data", seed=42) -> Data:
    return _load_tabular(
        "credit", sens="Age", label="NoDefaultNextMonth",
        drop_cols=["Single"], neg_label=0,
        root=root, seed=seed,
        meta=DatasetMeta("credit", "Age", "NoDefaultNextMonth", "no default next month"),
    )


def load_bail(root="data", seed=42) -> Data:
    return _load_tabular(
        "bail", sens="WHITE", label="RECID",
        drop_cols=["TIME"], neg_label=0,
        root=root, seed=seed,
        meta=DatasetMeta("bail", "WHITE", "RECID", "recidivism within follow-up"),
    )


def _remap_edges(e: np.ndarray, ids: np.ndarray) -> torch.Tensor:
    """Original node ids -> row indices, then undirected, no self-loops, unique."""
    pos = pd.Series(np.arange(len(ids)), index=ids)
    a = pos.reindex(e[:, 0]).values
    b = pos.reindex(e[:, 1]).values
    keep = ~(np.isnan(a) | np.isnan(b))
    a, b = a[keep].astype(np.int64), b[keep].astype(np.int64)
    ei = torch.tensor(np.stack([a, b]), dtype=torch.long)
    ei = ei[:, ei[0] != ei[1]]
    return torch.unique(torch.cat([ei, ei.flip(0)], dim=1), dim=1)


def _split_on(mask_nodes: torch.Tensor, y: torch.Tensor, seed: int) -> tuple:
    idx = torch.where(mask_nodes)[0]
    tr, va, te = _make_splits(y[idx], seed)
    n = y.shape[0]
    out = []
    for m in (tr, va, te):
        full = torch.zeros(n, dtype=torch.bool)
        full[idx[m]] = True
        out.append(full)
    return tuple(out)


def _load_pokec(variant: str, root="data", seed=42) -> Data:
    raw = os.path.join(root, "raw", "pokec")
    csv = "region_job.csv" if variant == "pokec_z" else "region_job_2.csv"
    rel = "region_job_relationship.txt" if variant == "pokec_z" else "region_job_2_relationship.txt"
    _download(f"{_FAIRGNN}/pokec/{csv}", os.path.join(raw, csv))
    _download(f"{_FAIRGNN}/pokec/{rel}", os.path.join(raw, rel))

    df = pd.read_csv(os.path.join(raw, csv))
    sens_attr, label_attr = "region", "I_am_working_in_field"
    drop = ["user_id", sens_attr, label_attr]
    feat_cols = [c for c in df.columns if c not in drop]
    x = _standardise(df[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).values.astype(np.float32))

    s = (df[sens_attr].values > df[sens_attr].median()).astype(int)
    y_raw = df[label_attr].values
    y = np.where(y_raw > 0, 1.0, 0.0).astype(np.float32)

    idmap = {uid: i for i, uid in enumerate(df["user_id"].values)}
    e = np.loadtxt(os.path.join(raw, rel)).astype(np.int64)
    e = np.array([[idmap[a], idmap[b]] for a, b in e if a in idmap and b in idmap], dtype=np.int64)
    ei = torch.tensor(e.T, dtype=torch.long)
    ei = torch.unique(torch.cat([ei, ei.flip(0)], dim=1), dim=1)

    y_t = torch.tensor(y, dtype=torch.float32)
    train, val, test = _make_splits(y_t, seed)
    data = Data(x=x, edge_index=ei, y=y_t,
                sensitive_attr=torch.tensor(s, dtype=torch.long),
                train_mask=train, val_mask=val, test_mask=test)
    data.meta = DatasetMeta(variant, "region", "working_in_field", "works in target field")
    return data


def load_pokec_z(root="data", seed=42) -> Data:
    return _load_pokec("pokec_z", root, seed)


def load_pokec_n(root="data", seed=42) -> Data:
    return _load_pokec("pokec_n", root, seed)


def load_nba(root="data", seed=42) -> Data:
    """FairGNN NBA. Unlabelled players (SALARY = -1) stay in the graph but belong
    to no split mask; their y is set to 0 and is never read by training or metrics."""
    raw = os.path.join(root, "raw", "nba")
    df = pd.read_csv(os.path.join(raw, "nba.csv"))
    ids = df["user_id"].values.astype(np.int64)
    y_raw = df["SALARY"].values.astype(np.float64)
    labelled = torch.tensor(y_raw >= 0)
    y = torch.tensor(np.where(y_raw >= 0, y_raw, 0.0), dtype=torch.float32)
    s = torch.tensor((df["country"].values > 0).astype(np.int64))
    feat = df.drop(columns=["user_id", "SALARY", "country"])
    x = _standardise(feat.apply(pd.to_numeric, errors="coerce").fillna(0.0).values.astype(np.float32))
    e = np.loadtxt(os.path.join(raw, "nba_relationship.txt"), dtype=np.int64)
    ei = _remap_edges(e.reshape(-1, 2), ids)
    train, val, test = _split_on(labelled, y, seed)
    data = Data(x=x, edge_index=ei, y=y, sensitive_attr=s,
                train_mask=train, val_mask=val, test_mask=test)
    data.meta = DatasetMeta("nba", "country", "SALARY", "high salary")
    return data


_TWITCH_URL = "https://snap.stanford.edu/data/twitch_gamers.zip"
_TWITCH_CSV = ("large_twitch_features.csv", "large_twitch_edges.csv")


def twitch_to_data(feat: pd.DataFrame, edges: np.ndarray, seed: int = 42) -> Data:
    """Twitch Gamers preprocessing (pure function, so it can be tested on synthetic frames).

    ``feat`` has the columns of ``large_twitch_features.csv``; ``edges`` is an (E, 2) array of
    original ``numeric_id`` pairs (mutual follows, stored once each). Features: log1p(views),
    life_time, dead_account, affiliate, created_at year and month, updated_at year, z-scored.
    Sensitive attribute: language == "EN" -> 1, other languages -> 0. Label: ``mature``.
    """
    created = pd.to_datetime(feat["created_at"])
    updated = pd.to_datetime(feat["updated_at"])
    x_df = pd.DataFrame({
        "log_views": np.log1p(feat["views"].astype(float).values),
        "life_time": feat["life_time"].astype(float).values,
        "dead_account": feat["dead_account"].astype(float).values,
        "affiliate": feat["affiliate"].astype(float).values,
        "created_year": created.dt.year.astype(float).values,
        "created_month": created.dt.month.astype(float).values,
        "updated_year": updated.dt.year.astype(float).values,
    })
    x = _standardise(x_df.values.astype(np.float32))

    s = (feat["language"].astype(str).str.strip().str.upper() == "EN").astype(np.int64).values
    y_t = torch.tensor(feat["mature"].astype(float).values, dtype=torch.float32)

    ids = feat["numeric_id"].values.astype(np.int64)
    edge_index = _remap_edges(np.asarray(edges, dtype=np.int64).reshape(-1, 2), ids)

    train, val, test = _make_splits(y_t, seed)
    data = Data(x=x, edge_index=edge_index, y=y_t,
                sensitive_attr=torch.tensor(s, dtype=torch.long),
                train_mask=train, val_mask=val, test_mask=test)
    data.meta = DatasetMeta("twitch", "language_EN", "mature", "mature-content streamer")
    return data


def load_twitch(root="data", seed=42) -> Data:
    raw = os.path.join(root, "raw", "twitch")
    if not all(os.path.exists(os.path.join(raw, f)) for f in _TWITCH_CSV):
        _download(_TWITCH_URL, os.path.join(raw, "twitch_gamers.zip"))  # also extracts the zip
    feat = pd.read_csv(os.path.join(raw, _TWITCH_CSV[0]))
    edges = pd.read_csv(os.path.join(raw, _TWITCH_CSV[1])).values.astype(np.int64)
    return twitch_to_data(feat, edges, seed)


# ----------------------------------------------------------------------------- ACS
# ACS edges are CONSTRUCTED, not observed: each person is linked to its k most cosine-similar
# persons in the same state (symmetrised). They are a feature-similarity graph used as a stand-in
# for a social graph. Clients are the 10 states (partition method "given").
_ACS_STATES = ("CA", "TX", "FL", "NY", "PA", "IL", "OH", "GA", "NC", "MI")
_ACS_PER_STATE = 3000
_ACS_SAMPLE_SEED = 0   # fixed, so the population is identical across run seeds
_ACS_K = 10


def knn_graph_within_groups(x: np.ndarray, groups: np.ndarray, k: int) -> torch.Tensor:
    """Symmetric cosine kNN graph, computed separately inside each group (no cross-group edges).

    Each node is linked to its ``k`` most cosine-similar other nodes of the same group; the
    union of both directions is returned as an undirected edge_index (both directions, no
    self-loops, no duplicates), with node indices into ``x``.
    """
    x = np.asarray(x, dtype=np.float64)
    groups = np.asarray(groups)
    out = []
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        n = len(idx)
        if n <= k:
            raise ValueError(f"group {g} has {n} nodes, need more than k={k}")
        z = x[idx] / np.maximum(np.linalg.norm(x[idx], axis=1, keepdims=True), 1e-12)
        sim = z @ z.T
        np.fill_diagonal(sim, -np.inf)
        nbr = np.argpartition(-sim, k, axis=1)[:, :k]          # k largest similarities per row
        src = np.repeat(np.arange(n), k)
        pairs = np.stack([src, nbr.reshape(-1)])
        pairs = np.concatenate([pairs, pairs[::-1]], axis=1)   # union of both directions
        out.append(idx[pairs])
    ei = torch.tensor(np.concatenate(out, axis=1), dtype=torch.long)
    return torch.unique(ei, dim=1)


def acs_to_data(features: pd.DataFrame, label: np.ndarray, race: np.ndarray,
                client_of: np.ndarray, seed: int = 42, k: int = _ACS_K) -> Data:
    """Build the ACS graph from already-sampled person records (no network access).

    ``features``: ACSIncome features (RAC1P is dropped if present); ``label``: 0/1 PINCP > 50000;
    ``race``: RAC1P codes; ``client_of``: state index 0..9 per person.
    """
    x_df = features.drop(columns=["RAC1P"], errors="ignore")
    x = _standardise(x_df.apply(pd.to_numeric, errors="coerce").fillna(0.0).values.astype(np.float32))
    s = (np.asarray(race) == 1).astype(np.int64)                   # 1 = white (RAC1P == 1)
    y_t = torch.tensor(np.asarray(label, dtype=np.float32), dtype=torch.float32)
    co = np.asarray(client_of, dtype=np.int64)
    edge_index = knn_graph_within_groups(x.numpy(), co, k)
    train, val, test = _make_splits(y_t, seed)
    data = Data(x=x, edge_index=edge_index, y=y_t,
                sensitive_attr=torch.tensor(s, dtype=torch.long),
                train_mask=train, val_mask=val, test_mask=test,
                client_of=torch.tensor(co, dtype=torch.long))
    data.meta = DatasetMeta("acs", "RAC1P_white", "PINCP_gt50k", "annual personal income above 50k USD")
    return data


def load_acs(root="data", seed=42) -> Data:
    from folktables import ACSDataSource, ACSIncome

    src = ACSDataSource(survey_year="2022", horizon="1-Year", survey="person",
                        root_dir=os.path.join(root, "raw", "acs"))
    rng = np.random.default_rng(_ACS_SAMPLE_SEED)
    feats, labs, races, cids = [], [], [], []
    for i, st in enumerate(_ACS_STATES):
        df = src.get_data(states=[st], download=True)
        # folktables 0.0.12 still names the relationship column RELP; the 2022 PUMS files call it
        # RELSHIPP (same variable). Rename so ACSIncome.features resolves.
        df = df.rename(columns={"RELSHIPP": "RELP"})
        X, y, g = ACSIncome.df_to_pandas(df)
        pick = rng.choice(len(X), size=_ACS_PER_STATE, replace=False)
        feats.append(X.iloc[pick].reset_index(drop=True))
        labs.append(y.values.ravel()[pick])
        races.append(g.values.ravel()[pick])
        cids.append(np.full(_ACS_PER_STATE, i, dtype=np.int64))
    features = pd.concat(feats, ignore_index=True)
    return acs_to_data(features, np.concatenate(labs), np.concatenate(races),
                       np.concatenate(cids), seed)


_LOADERS = {
    "german": load_german,
    "credit": load_credit,
    "bail": load_bail,
    "pokec_z": load_pokec_z,
    "pokec_n": load_pokec_n,
    "nba": load_nba,
    "twitch": load_twitch,
    "acs": load_acs,
}

AVAILABLE_DATASETS = tuple(_LOADERS)


def load_dataset(name: str, root="data", seed=42) -> Data:
    name = name.lower()
    if name not in _LOADERS:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(_LOADERS)}")
    return _LOADERS[name](root=root, seed=seed)


def dataset_summary(data: Data) -> dict:
    s = data.sensitive_attr
    y = data.y
    return {
        "nodes": int(data.num_nodes),
        "edges": int(data.edge_index.shape[1]),
        "features": int(data.x.shape[1]),
        "pos_rate": float(y.float().mean()),
        "group1_rate": float((s == 1).float().mean()),
        "base_rate_gap": float(y[s == 0].float().mean() - y[s == 1].float().mean()),
    }
