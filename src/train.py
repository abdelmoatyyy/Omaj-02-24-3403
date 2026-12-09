"""Train every missing model, fold and seed (GPU needed). Saved runs in runs/ are skipped.

Usage:
  python -m src.train                                   the final system (XLM-R large, mDeBERTa base), seed 13
  python -m src.train --models xlmr-nonli xlmr-oneway xlmr-english xlmr-negw1     training ablations
  python -m src.train --models xlmr mdeberta --seeds 14 15             repeat runs with other seeds
Options: --folds 0 1 ..., --from-scratch (retrain even if saved), --max-hours H (start no fold that would end later)
"""
import argparse
import json
import os
import subprocess
import sys
import time

from .config import ALL_MODELS, MODELS, N_FOLDS, RUNS, TRAIN_SEED, WORK
from .data import load, load_test, neg_weight, training_pairs
from .ensemble import expected_config, is_valid, run_file


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(ALL_MODELS))
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(N_FOLDS)))
    ap.add_argument("--seeds", nargs="+", type=int, default=[TRAIN_SEED])
    ap.add_argument("--from-scratch", action="store_true", help="retrain the selected folds even if they are saved")
    ap.add_argument("--max-hours", type=float, default=float("inf"))
    args = ap.parse_args()
    start = time.time()

    import torch
    from huggingface_hub import snapshot_download
    train, dev = load()
    test = load_test()
    WORK.mkdir(exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    for name, d in {"train": train, "dev": dev, "pairs": training_pairs(train), "test": test}.items():
        if d is not None:
            d.to_pickle(WORK / f"{name}.pkl")

    jobs = [(m, k, s) for m in args.models for s in args.seeds for k in args.folds
            if args.from_scratch or not is_valid(run_file(m, k, s), m, k, train, test, s)]
    print(f"{len(jobs)} folds to train")
    for m, s in {(m, s) for m, _, s in jobs}:
        if not os.path.isdir(ALL_MODELS[m]["model"]):        # download once, before the parallel processes start
            snapshot_download(ALL_MODELS[m]["model"], allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors"])
        cfg = {**expected_config(m, s, neg_weight(train)), "has_test": test is not None, "work_dir": str(WORK)}
        json.dump(cfg, open(WORK / f"config_{m}_s{s}.json", "w"), indent=2)

    if jobs and not torch.cuda.is_available():
        print("WARNING: no GPU found, training will be extremely slow")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus = visible.split(",") if visible else [str(i) for i in range(max(1, torch.cuda.device_count()))]
    env = dict(os.environ, TOKENIZERS_PARALLELISM="false")
    running, failed, retried, longest = {}, [], set(), {}
    hours = lambda since: (time.time() - since) / 3600
    while jobs or running:
        while jobs and gpus:
            m, k, s = jobs[0]
            if hours(start) + longest.get(m, 0) > args.max_hours:
                print(f"time limit: not starting {len(jobs)} folds. Run the same command again to continue.")
                failed += jobs
                jobs = []
                break
            jobs.pop(0)
            g = gpus.pop(0)
            log = open(WORK / f"{m}_fold{k}_s{s}.log", "w")
            cmd = [sys.executable, str(RUNS.parent / "src" / "train_worker.py"), str(WORK / f"config_{m}_s{s}.json"), str(k),
                   str(run_file(m, k, s))]
            running[m, k, s] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                                 env={**env, "CUDA_VISIBLE_DEVICES": g}), g, time.time())
            print(f"started {m} fold {k} seed {s}, log: {log.name}", flush=True)
        time.sleep(3)
        for job, (p, g, t0) in list(running.items()):
            if p.poll() is None:
                continue
            del running[job]
            gpus.append(g)
            print(f"{'finished' if p.returncode == 0 else 'FAILED'} {job[0]} fold {job[1]} seed {job[2]} "
                  f"after {hours(t0) * 60:.0f} min", flush=True)
            if p.returncode == 0:
                longest[job[0]] = max(longest.get(job[0], 0), hours(t0))
            elif job not in retried:                         # one retry: some failures are passing problems
                retried.add(job)
                jobs.insert(0, job)
            else:
                failed.append(job)
    if failed:
        sys.exit(f"not finished: {failed}. See the logs in {WORK}. Run the same command again to train only these.")
    print("all requested folds are saved in runs/. Next: python -m src.evaluate")


if __name__ == "__main__":
    main()
