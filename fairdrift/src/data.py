"""ACS data for the premise experiment (E0): download and sample per (year, state), then load.

Usage (from fairdrift/):  python -m src.data --root data
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

YEARS = (2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023)
STATES = ("CA", "TX", "FL", "NY", "PA", "IL", "OH", "GA", "NC", "MI")
TRAIN_YEAR = 2014
FEATURES = ("AGEP", "COW", "SCHL", "MAR", "POBP", "WKHP")
KEEP = FEATURES + ("SEX", "RAC1P", "PINCP")
INCOME_THRESHOLD = 50000
SAMPLE_PER_PAIR = 3000
SAMPLE_SEED = 0
K_NEIGHBOURS = 10
TRAIN_FRAC = 0.6
VAL_FRAC = 0.2


def processed_path(root, year, state):
    return Path(root) / "processed" / f"{year}_{state}.csv"


def _sample(df):
    df = df[(df["AGEP"] > 16) & (df["PINCP"] > 100) & (df["WKHP"] > 0) & (df["PWGTP"] >= 1)]
    df = df.dropna(subset=list(KEEP))
    rs = np.random.RandomState(SAMPLE_SEED)
    idx = rs.choice(len(df), size=SAMPLE_PER_PAIR, replace=False)
    return df.iloc[idx][list(KEEP)].reset_index(drop=True)


def prepare(root):
    """Download, filter and sample every missing (year, state) pair; delete raw files as they are used."""
    from folktables import ACSDataSource

    root = Path(root)
    raw = root / "raw"
    (root / "processed").mkdir(parents=True, exist_ok=True)
    for year in YEARS:
        todo = [st for st in STATES if not processed_path(root, year, st).exists()]
        if not todo:
            continue
        src = ACSDataSource(survey_year=str(year), horizon="1-Year", survey="person", root_dir=str(raw))
        for state in todo:
            df = src.get_data(states=[state], download=True)
            _sample(df).to_csv(processed_path(root, year, state), index=False)
            print(f"[data] {year} {state}: {len(df)} raw rows, sample written", flush=True)
            shutil.rmtree(raw / str(year), ignore_errors=True)
        shutil.rmtree(raw / str(year), ignore_errors=True)
    return len(list((root / "processed").glob("*.csv")))


def split_masks(n, seed):
    """60/20/20 random split of n rows with RandomState(seed). Returns (train, val, test) bool arrays."""
    perm = np.random.RandomState(seed).permutation(n)
    n_tr = int(round(TRAIN_FRAC * n))
    n_va = int(round(VAL_FRAC * n))
    train = np.zeros(n, dtype=bool)
    val = np.zeros(n, dtype=bool)
    test = np.zeros(n, dtype=bool)
    train[perm[:n_tr]] = True
    val[perm[n_tr:n_tr + n_va]] = True
    test[perm[n_tr + n_va:]] = True
    return train, val, test


def knn_graph(x, k=K_NEIGHBOURS):
    """Symmetric cosine kNN graph over the rows of x (numpy, float64). No self-loops, no duplicates."""
    z = torch.as_tensor(x, dtype=torch.float64)
    z = z / z.norm(dim=1, keepdim=True).clamp_min(1e-12)
    sim = z @ z.T
    sim.fill_diagonal_(-float("inf"))
    nbr = sim.topk(k, dim=1).indices
    n = z.shape[0]
    src = torch.arange(n).repeat_interleave(k)
    pairs = torch.stack([src, nbr.reshape(-1)])
    pairs = torch.cat([pairs, pairs.flip(0)], dim=1)
    return torch.unique(pairs, dim=1)


def build_dataset(frames, seed, k=K_NEIGHBOURS):
    """Build per-(year, state) tensors from sampled frames.

    ``frames`` maps (year, state) to a DataFrame with FEATURES, PINCP, RAC1P and SEX columns.
    Standardisation statistics come from the TRAIN_YEAR training split only (pooled across states).
    Returns (pairs, stats) where stats holds the mean and std used.
    """
    splits = {key: split_masks(len(df), seed) for key, df in frames.items()}
    train_rows = np.concatenate([
        frames[key][list(FEATURES)].values[splits[key][0]].astype(np.float64)
        for key in frames if key[0] == TRAIN_YEAR
    ])
    mean = train_rows.mean(axis=0)
    std = train_rows.std(axis=0)
    std[std == 0] = 1.0

    pairs = {}
    for key, df in frames.items():
        x = (df[list(FEATURES)].values.astype(np.float64) - mean) / std
        tr, va, te = splits[key]
        pairs[key] = {
            "x": torch.tensor(x, dtype=torch.float32),
            "edge_index": knn_graph(x, k),
            "y": torch.tensor((df["PINCP"].values > INCOME_THRESHOLD).astype(np.float32)),
            "race": torch.tensor((df["RAC1P"].values == 1).astype(np.int64)),
            "sex": torch.tensor((df["SEX"].values == 1).astype(np.int64)),
            "train": torch.tensor(tr),
            "val": torch.tensor(va),
            "test": torch.tensor(te),
        }
    return pairs, {"mean": mean, "std": std}


def load(root, seed):
    """All (year, state) pairs for one split seed. Raises if the processed files are missing."""
    frames = {}
    for year in YEARS:
        for state in STATES:
            path = processed_path(root, year, state)
            if not path.exists():
                raise FileNotFoundError(f"{path} missing; run: python -m src.data --root {root}")
            frames[(year, state)] = pd.read_csv(path)
    pairs, _ = build_dataset(frames, seed)
    return pairs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    a = ap.parse_args(argv)
    n = prepare(a.root)
    print(f"processed files: {n}", flush=True)


if __name__ == "__main__":
    main()
