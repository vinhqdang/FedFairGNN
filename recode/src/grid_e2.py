"""All E2 runs: tasks x methods x seeds 0..2, in a process pool.

Runs whose JSON exists with an identical config block are skipped.
Usage: python -m src.grid_e2 --root data --workers 3 --tasks ACSIncome ACSPublicCoverage
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

from src.e2 import DEFAULT_TASKS, METHODS, RESULTS_DIR, make_config, result_path, run_job
from src.experiments import E1, ROOT, get_experiment

SEEDS = (0, 1, 2)


def is_done(path, config):
    try:
        with open(path) as f:
            stored = json.load(f)
    except (OSError, ValueError):
        return False
    return stored.get("config") == config


def pending_jobs(out_dir, tasks, exp=E1, seeds=SEEDS):
    jobs = []
    for task in tasks:
        for method in METHODS:
            for seed in seeds:
                if not is_done(result_path(out_dir, task, method, seed), make_config(task, method, seed, exp)):
                    jobs.append((task, method, seed))
    return jobs


def parse_tasks(values):
    tasks = []
    for value in values:
        tasks.extend(t for t in value.split(",") if t)
    bad = [t for t in tasks if t not in E1.tasks]
    if bad:
        raise SystemExit(f"tasks not in the E1 task list: {bad}")
    return tuple(dict.fromkeys(tasks))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(RESULTS_DIR))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS),
                    help="task names, space or comma separated; default ACSIncome ACSPublicCoverage")
    args = ap.parse_args(argv)
    tasks = parse_tasks(args.tasks)
    exp = get_experiment("e1")

    total = len(tasks) * len(METHODS) * len(SEEDS)
    jobs = pending_jobs(args.out, tasks, exp)
    print(f"{total - len(jobs)} of {total} runs already done, {len(jobs)} to run", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_job, args.root, t, m, s, args.out, exp): (t, m, s) for t, m, s in jobs}
        for fut in as_completed(futures):
            print(f"done {futures[fut]} -> {fut.result()}", flush=True)
    print("grid complete", flush=True)


if __name__ == "__main__":
    main()
