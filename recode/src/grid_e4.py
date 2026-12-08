"""All E4 runs: tasks x methods x seeds 3..5, in a process pool.

Runs whose JSON exists with an identical config block are skipped.
Usage: python -m src.grid_e4 --root data --workers 3
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

from src.e4 import METHODS, make_config, result_path, run_job
from src.experiments import E4

SEEDS = (3, 4, 5)


def is_done(path, config):
    try:
        with open(path) as f:
            stored = json.load(f)
    except (OSError, ValueError):
        return False
    return stored.get("config") == config


def pending_jobs(out_dir, tasks=E4.tasks, seeds=SEEDS, exp=E4):
    jobs = []
    for task in tasks:
        for method in METHODS:
            for seed in seeds:
                if not is_done(result_path(out_dir, task, method, seed), make_config(task, method, seed, exp)):
                    jobs.append((task, method, seed))
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default=str(E4.results_dir))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args(argv)

    total = len(E4.tasks) * len(METHODS) * len(SEEDS)
    jobs = pending_jobs(args.out)
    print(f"{total - len(jobs)} of {total} runs already done, {len(jobs)} to run", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_job, args.root, t, m, s, args.out, E4): (t, m, s) for t, m, s in jobs}
        for fut in as_completed(futures):
            print(f"done {futures[fut]} -> {fut.result()}", flush=True)
    print("grid complete", flush=True)


if __name__ == "__main__":
    main()
