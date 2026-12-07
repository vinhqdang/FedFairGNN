"""All E0 runs: 3 tasks x 2 models x 3 seeds, in a process pool.

Runs whose JSON exists with an identical config block are skipped.
Usage: python -m src.grid --root data --workers 3
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

from src.data import TASKS
from src.run import MODELS, RESULTS_DIR, make_config, result_path, run_job

SEEDS = (0, 1, 2)


def is_done(path, config):
    try:
        with open(path) as f:
            stored = json.load(f)
    except (OSError, ValueError):
        return False
    return stored.get("config") == config


def pending_jobs(out_dir):
    jobs = []
    for task in TASKS:
        for model in MODELS:
            for seed in SEEDS:
                if not is_done(result_path(out_dir, task, model, seed), make_config(task, model, seed)):
                    jobs.append((task, model, seed))
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default=str(RESULTS_DIR))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args(argv)

    total = len(TASKS) * len(MODELS) * len(SEEDS)
    jobs = pending_jobs(args.out)
    print(f"{total - len(jobs)} of {total} runs already done, {len(jobs)} to run", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_job, args.root, t, m, s, args.out): (t, m, s) for t, m, s in jobs}
        for fut in as_completed(futures):
            print(f"done {futures[fut]} -> {fut.result()}", flush=True)
    print("grid complete", flush=True)


if __name__ == "__main__":
    main()
