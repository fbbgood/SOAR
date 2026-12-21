"""Independent scaffold_unseen CLI. Run from the SOAR repository root."""

import argparse
from pathlib import Path

from utils import load_config
from . import DATASETS
from .cohort import extract, write_json
from .split import FOLDS, finalize
from .exclusions import export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("prepare", help="Create a new split, audit and similarity analysis")
    prepare.add_argument("--cfg", default="configs/soar.yaml")
    prepare.add_argument("--datasets", choices=DATASETS, nargs="+", default=DATASETS)
    smoke = sub.add_parser("smoke", help="One epoch on one complete fold, excluded from reports")
    smoke.add_argument("--dataset", choices=DATASETS, default="CCLE")
    smoke.add_argument("--fold", type=int, choices=FOLDS, default=1)
    formal = sub.add_parser("train", help="Full SOAR protocol, skip completed folds")
    formal.add_argument("--datasets", choices=DATASETS, nargs="+")
    formal.add_argument("--folds", type=int, choices=FOLDS, nargs="+", default=FOLDS)
    report = sub.add_parser("report", help="Independent, timestamped report from completed folds")
    for command in (prepare, smoke, formal, report):
        command.add_argument("--run-dir", required=True, type=Path)
    for command in (formal, report):
        command.add_argument(
            "--drug-results",
            type=Path,
            help="CSV: dataset,fold_id,MSE,PCC,AUC_MAE from SOAR drug_unseen",
        )
    for command in (smoke, formal):
        command.add_argument("--data-root", type=Path, help="Relocate only the five dataset directories")
        command.add_argument("--device", default="cuda:0")
        command.add_argument("--workers", type=int, help="Only change DataLoader concurrency")
        command.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    root = args.run_dir.resolve()
    if args.action == "prepare":
        cfg = load_config(args.cfg)
        root.mkdir(parents=True, exist_ok=False)
        write_json(root / "config.json", cfg)
        for name in dict.fromkeys(args.datasets):
            extract(cfg, name, root / name)
            export(cfg, name, root / name)
        finalize(root, list(dict.fromkeys(args.datasets)))
        return
    if args.action == "report":
        from .report import summarize

        summarize(root, args.drug_results)
        return
    import torch
    from .runner import checked_config, execute

    device = torch.device(args.device)
    _, audit = checked_config(root)
    is_smoke = args.action == "smoke"
    names = [args.dataset] if is_smoke else args.datasets or list(audit["datasets"])
    folds = [args.fold] if is_smoke else args.folds
    if set(names) - set(audit["datasets"]) or set(names) - set(DATASETS):
        parser.error("Requested dataset outside audited cohort")
    execute(
        root,
        names,
        folds,
        device,
        smoke=is_smoke,
        workers=args.workers,
        progress=args.progress,
        data_root=args.data_root,
    )
    if not is_smoke:
        from .report import summarize

        summarize(root, args.drug_results)


if __name__ == "__main__":
    main()
