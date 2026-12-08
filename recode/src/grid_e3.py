"""All E3 runs: tasks x seeds 0..2 with the hgb model, in a process pool.

Runs whose JSON exists with an identical config block are skipped.
Usage: python -m src.grid_e3 --root data --workers 3
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

from src.e3 import make_config, results_path, run_job
from src.experiments import E3

SEEDS = (0, 1, 2)


def is_done(path, config):
    try:
        with open(path) as f:
            stored = json.load(f)
    except (OSError, ValueError):
        return False
    return stored.get("config") == config


def pending_jobs(out_dir, tasks=E3.tasks, seeds=SEEDS, exp=E3):
    jobs = []
    for task in tasks:
        for seed in seeds:
            if not is_done(results_path(out_dir, task, seed), make_config(task, seed, exp)):
                jobs.append((task, seed))
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default=str(E3.results_dir))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args(argv)

    total = len(E3.tasks) * len(SEEDS)
    jobs = pending_jobs(args.out)
    print(f"{total - len(jobs)} of {total} runs already done, {len(jobs)} to run", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_job, args.root, t, s, args.out, E3): (t, s) for t, s in jobs}
        for fut in as_completed(futures):
            print(f"done {futures[fut]} -> {fut.result()}", flush=True)
    print("grid complete", flush=True)


if __name__ == "__main__":
    main()
