"""All E5 runs in a process pool: E5a (ACSIncome and ACSPublicCoverage, seeds 0..2) and E5b (the E4 none_hgb job
on ACSPublicCoverage, seeds 3..5; the E4 ACSIncome files do not store NATIVITY).

Runs whose JSON exists with an identical config block are skipped.
Usage: python -m src.grid_e5 --root data --workers 3 --study both
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

from src import e5a, e5b
from src.experiments import E5A

STUDIES = ("e5a", "e5b", "both")
E5B_TASKS = ("ACSPublicCoverage",)
E5B_SEEDS = (3, 4, 5)


def is_done(path, config):
    try:
        with open(path) as f:
            stored = json.load(f)
    except (OSError, ValueError):
        return False
    return stored.get("config") == config


def pending_e5a(out_dir=None, tasks=E5A.tasks, seeds=e5a.SEEDS):
    out_dir = E5A.results_dir if out_dir is None else out_dir
    return [("e5a", task, seed) for task in tasks for seed in seeds
            if not is_done(e5a.result_path(out_dir, task, seed), e5a.make_config(task, seed))]


def pending_e5b(out_dir=None, tasks=E5B_TASKS, seeds=E5B_SEEDS):
    out_dir = e5b.RESULTS_DIR if out_dir is None else out_dir
    return [("e5b", task, seed) for task in tasks for seed in seeds
            if not is_done(e5b.result_path(out_dir, task, seed), e5b.make_config(task, seed))]


def run_study_job(job, root):
    study, task, seed = job
    if study == "e5a":
        return e5a.run_job(root, task, seed)
    return e5b.run_job(root, task, seed)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--study", default="both", choices=STUDIES)
    args = ap.parse_args(argv)

    jobs = []
    if args.study in ("e5a", "both"):
        jobs += pending_e5a()
    if args.study in ("e5b", "both"):
        jobs += pending_e5b()
    total = (len(E5A.tasks) * len(e5a.SEEDS) if args.study in ("e5a", "both") else 0) \
        + (len(E5B_TASKS) * len(E5B_SEEDS) if args.study in ("e5b", "both") else 0)
    print(f"{total - len(jobs)} of {total} runs already done, {len(jobs)} to run", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_study_job, job, args.root): job for job in jobs}
        for fut in as_completed(futures):
            print(f"done {futures[fut]} -> {fut.result()}", flush=True)
    print("grid complete", flush=True)


if __name__ == "__main__":
    main()
