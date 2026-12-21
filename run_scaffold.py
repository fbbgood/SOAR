"""Run the audited SOAR scaffold folds, one independent worker per selected GPU."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

from scaffold_unseen import DATASETS
from scaffold_unseen.report import reference_metrics, summarize
from scaffold_unseen.runner import checked_config, preflight, smoke_completed, stamp

PROJECT = Path(__file__).resolve().parent
DEFAULT_RUN = PROJECT / "results/scaffold_unseen/screen_20261215_01"


def schedule(names, gpus):
    # Largest dataset/model jobs first. A worker always trains whole folds.
    queues = {g: [] for g in gpus}
    order = ("GDSC1", "PRISM", "CTRP25Q2", "GDSC2", "CCLE")
    for i, name in enumerate(n for n in order if n in names):
        # With four GPUs, let the short CCLE job follow GDSC2.
        index = 3 if len(gpus) == 4 and i == 4 else i % len(gpus)
        queues[gpus[index]].append(name)
    return {g: q for g, q in queues.items() if q}


def worker(action, root, gpu, datasets, args, log_dir):
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "scaffold_unseen",
        action,
        "--run-dir",
        str(root),
        "--device",
        "cuda:0",
    ]
    if args.data_root:
        cmd += ["--data-root", str(args.data_root)]
    if args.workers is not None:
        cmd += ["--workers", str(args.workers)]
    if action == "smoke":
        cmd += ["--dataset", datasets[0], "--fold", "1"]
    else:
        cmd += ["--datasets", *datasets]
        if args.drug_results:
            cmd += ["--drug-results", str(args.drug_results)]
    # Respect allocation by a cluster scheduler or an existing CUDA_VISIBLE_DEVICES.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    physical = visible.split(",")[gpu].strip() if visible else str(gpu)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=physical)
    log = log_dir / f"{action}_gpu{gpu}.log"
    print(f"GPU {gpu} {action} {datasets} -> {log}", flush=True)
    with log.open("x", encoding="utf8") as stream:
        print(f"CUDA_VISIBLE_DEVICES={physical}", cmd, file=stream, flush=True)
        code = subprocess.call(cmd, cwd=PROJECT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if code:
        raise RuntimeError(f"GPU {gpu} exited with {code}. Read {log}")
    print(f"GPU {gpu} {action} finished for {datasets}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    p.add_argument(
        "--data-root", type=Path, help="Directory containing GDSC1, GDSC2, PRISM, CCLE and CTRP25Q2"
    )
    p.add_argument(
        "--gpus", type=int, nargs="+", default=[0], help="Logical CUDA indices visible to this job"
    )
    p.add_argument("--workers", type=int, help="Override only DataLoader concurrency per training job")
    p.add_argument(
        "--drug-results", type=Path, help="Full precision SOAR drug_unseen folds, CSV or directory"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--smoke-only", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    root = args.run_dir.resolve()
    if args.data_root:
        args.data_root = args.data_root.resolve()
    if args.drug_results:
        args.drug_results = args.drug_results.resolve()
    os.chdir(PROJECT)
    if args.report_only:
        summarize(root, args.drug_results)
        return
    if len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        p.error("Supply distinct, nonnegative device indices")
    if args.workers is not None and args.workers < 0:
        p.error("Invalid DataLoader worker count")
    cfg, audit = checked_config(root, args.data_root)
    reference_metrics(args.drug_results)
    names = list(audit["datasets"])
    if not names or set(names) - set(DATASETS):
        p.error("Expected one or more primary datasets")
    for name in names:
        print(f"Verifying {name} inputs and all ten folds", flush=True)
        preflight(root, name, cfg, audit)
    queues = schedule(names, args.gpus)
    print("Preflight passed. GPU queues:", queues, flush=True)
    if args.check_only:
        return
    import torch

    if max(args.gpus) >= torch.cuda.device_count():
        p.error(f"Only {torch.cuda.device_count()} GPUs visible. Choose available indices with --gpus.")
    log_dir = root / "logs" / stamp()
    log_dir.mkdir(parents=True, exist_ok=False)
    if args.smoke_only or not smoke_completed(root, audit):
        worker("smoke", root, args.gpus[0], ["CCLE" if "CCLE" in names else names[0]], args, log_dir)
        if not smoke_completed(root, audit):
            raise RuntimeError("Smoke run did not produce verified metrics")
    if args.smoke_only:
        return
    with ThreadPoolExecutor(max_workers=len(queues)) as pool:
        jobs = [
            pool.submit(worker, "train", root, gpu, queue, args, log_dir)
            for gpu, queue in queues.items()
        ]
        for job in jobs:
            job.result()
    summarize(root, args.drug_results)


if __name__ == "__main__":
    main()
