"""All runs of one experiment: tasks x 2 models x 3 seeds, in a process pool.

Runs whose JSON exists with an identical config block are skipped.
Usage: python -m src.grid --root data --workers 3 --exp e0
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

from src.experiments import get_experiment
from src.run import MODELS, make_config, result_path, run_job

SEEDS = (0, 1, 2)


def is_done(path, config):
    try:
        with open(path) as f:
            stored = json.load(f)
    except (OSError, ValueError):
        return False
    return stored.get("config") == config


def pending_jobs(out_dir, exp):
    jobs = []
    for task in exp.tasks:
        for model in MODELS:
            for seed in SEEDS:
                if not is_done(result_path(out_dir, task, model, seed), make_config(task, model, seed, exp)):
                    jobs.append((task, model, seed))
    jobs.sort(key=lambda job: job[1] != "hgb")
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--exp", default="e0", choices=("e0", "e1"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args(argv)
    exp = get_experiment(args.exp)
    out_dir = args.out or str(exp.results_dir)

    total = len(exp.tasks) * len(MODELS) * len(SEEDS)
    jobs = pending_jobs(out_dir, exp)
    print(f"{total - len(jobs)} of {total} runs already done, {len(jobs)} to run", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_job, args.root, t, m, s, out_dir, exp): (t, m, s) for t, m, s in jobs}
        for fut in as_completed(futures):
            print(f"done {futures[fut]} -> {fut.result()}", flush=True)
    print("grid complete", flush=True)


if __name__ == "__main__":
    main()
