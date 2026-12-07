"""Enumerate the premise pilot grid, skip finished runs, and run the rest in a process pool.

Usage (from fairq/):  python -m src.premise.grid --datasets german bail credit --seeds 0 1 2
Datasets: german bail credit pokec_z pokec_n nba twitch acs (acs forces the 10 state clients).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from ..data.datasets import AVAILABLE_DATASETS
from .run import DEFAULT_DATA_ROOT, DEFENCES, result_name, run

DEFAULT_OUT = str(Path(__file__).resolve().parents[2] / "results" / "pilot")


def _init_worker():
    import torch
    torch.set_num_threads(1)


def _task(kwargs):
    t0 = time.perf_counter()
    out = run(**kwargs)
    return str(out), time.perf_counter() - t0


def enumerate_tasks(datasets, seeds, qs, defences, rounds, out_dir, p, data_root):
    tasks = []
    for ds in datasets:
        for seed in seeds:
            for q in qs:
                for d in defences:
                    pp = p if d == "prune" else None
                    path = Path(out_dir) / result_name(ds, d, q, seed, pp)
                    tasks.append(dict(dataset=ds, seed=seed, q=q, defence=d, p=pp,
                                      rounds=rounds, out_dir=out_dir, data_root=data_root,
                                      _path=path))
    return tasks


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["german", "bail", "credit"],
                    choices=AVAILABLE_DATASETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--qs", nargs="+", type=float, default=[0.0, 0.3])
    ap.add_argument("--defences", nargs="+", default=list(DEFENCES), choices=DEFENCES)
    ap.add_argument("--p", type=float, default=0.3)
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--data_root", default=DEFAULT_DATA_ROOT)
    a = ap.parse_args(argv)

    tasks = enumerate_tasks(a.datasets, a.seeds, a.qs, a.defences, a.rounds, a.out, a.p, a.data_root)
    todo = []
    for t in tasks:
        if t["_path"].exists():
            continue
        todo.append({k: v for k, v in t.items() if k != "_path"})
    print(f"grid: {len(tasks)} runs, {len(tasks) - len(todo)} already done, {len(todo)} to run", flush=True)

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    done = 0
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx, initializer=_init_worker) as ex:
        futs = {ex.submit(_task, kw): kw for kw in todo}
        for fut in as_completed(futs):
            kw = futs[fut]
            try:
                path, dt = fut.result()
                done += 1
                print(f"[{done}/{len(todo)}] {Path(path).name} {dt:.1f}s", flush=True)
            except Exception as exc:  # report and continue with the rest of the grid
                print(f"FAILED {kw}: {exc!r}", flush=True)
    print(f"finished {done}/{len(todo)} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
