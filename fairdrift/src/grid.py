"""Run the E0 grid (2 models x 2 modes x 3 seeds) in a process pool, skipping finished JSON files.

Usage (from fairdrift/):  python -m src.grid --workers 4
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .run import DEFAULT_OUT, DEFAULT_ROOT, DEFAULT_ROUNDS, MODELS, MODES, result_is_current, result_name, run

SEEDS = (0, 1, 2)


def _init_worker():
    import torch
    torch.set_num_threads(1)


def _task(kwargs):
    t0 = time.perf_counter()
    path = run(**kwargs)
    return str(path), time.perf_counter() - t0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args(argv)

    todo = []
    for model in MODELS:
        for mode in MODES:
            for seed in a.seeds:
                if result_is_current(Path(a.out) / result_name(model, mode, seed), model, mode, seed, a.rounds):
                    continue
                todo.append(dict(model=model, mode=mode, seed=seed, rounds=a.rounds,
                                 root=a.root, out=a.out))
    total = len(MODELS) * len(MODES) * len(a.seeds)
    print(f"grid: {total} runs, {total - len(todo)} already done, {len(todo)} to run", flush=True)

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
            except Exception as exc:
                print(f"FAILED {kw}: {exc!r}", flush=True)
    print(f"finished {done}/{len(todo)} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
