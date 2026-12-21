"""Run scaffold folds with per-epoch validation and final test evaluation."""

import copy
import gc
import os
import platform
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import torch
import torch_geometric
import pandas as pd
import numpy as np
from rdkit import rdBase

import train
from config import get_architecture
from dataloader import configured_paths, load_dataset
from utils import training_profile
from . import SETTING
from .cohort import counts, digest, read_json, read_table, write_json
from .split import check_metrics, indices, manifest, verify


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:8]


def checked_config(root, data_root=None):
    audit = read_json(root / "scaffold_split_audit.json")
    if (
        not audit["passed"]
        or audit["setting"] != SETTING
        or digest(root / "config.json") != audit["config_sha256"]
    ):
        raise ValueError("Failed split QC or changed configuration")
    cfg = read_json(root / "config.json")
    if data_root is not None:
        cfg["data"]["data_root"] = str(Path(data_root).resolve())
    return cfg, audit


def preflight(root, name, cfg, audit):
    info = audit["datasets"][name]
    folder = root / name
    mapping = folder / "scaffold_mapping.csv"
    split = folder / "scaffold_split_manifest.csv"
    if (
        read_json(folder / "scaffold_split_audit.json") != info
        or not info["passed"]
        or digest(mapping) != info["mapping_sha256"]
        or digest(split) != info["manifest_sha256"]
    ):
        raise ValueError("Split data changed or not approved by QC")
    paths = configured_paths(cfg, name)
    if set(paths) != set(info["source_sha256"]):
        raise ValueError(f"{name}: input roles differ from the audited configuration")
    for k, p in paths.items():
        if not p.is_file() or digest(p) != info["source_sha256"][k]:
            raise ValueError(
                f"{name}: missing or changed input {p}. Expected SHA256 {info['source_sha256'][k]}. "
                "See data/README.md for the processed inputs and their checksums."
            )
    rows = read_table(mapping)
    assignments = read_table(split)
    if assignments != [{**r, "fold_id": str(r["fold_id"])} for r in manifest(rows, info["seed"])]:
        raise ValueError("Could not reproduce the supplied folds")
    folds, roles = verify(rows, assignments)
    if any(f["severe_imbalance"] for f in folds):
        raise ValueError("Severe curve imbalance")
    if len(folds) != len(info["folds"]) or any(
        f["partitions"] != saved["partitions"] for f, saved in zip(folds, info["folds"])
    ):
        raise ValueError("Split counts changed")
    return roles


def verified_data(root, name, cfg, audit):
    roles = preflight(root, name, cfg, audit)
    rows = read_table(root / name / "scaffold_mapping.csv")
    info = audit["datasets"][name]
    bundle = load_dataset(cfg, name)
    actual, order = counts(bundle.records)
    expected = {r["drug_id"]: {k: int(r[k]) for k in ("curves", "points", "valid_points")} for r in rows}
    if expected != actual or order != info["curve_order_sha256"]:
        raise ValueError("Changed drug, cell, curve or dose coverage")
    return bundle, roles


def run_fold(root, cfg, audit, bundle, roles, fold, device, smoke, progress, out):
    name = bundle.name
    parts = indices(bundle.records, roles)
    info = audit["datasets"][name]
    sizes = info["folds"][fold - 1]["partitions"]
    cfg = copy.deepcopy(cfg)
    t = cfg["training"]
    if smoke:
        t["epochs"] = 1
    cfg["output"]["models_root"] = str(out / "models")
    architecture = get_architecture(name)
    seed = t["seed"] + fold - 1
    meta = dict(
        dataset=name,
        setting=SETTING,
        model="SOAR",
        fold_id=fold,
        seed=seed,
        epochs=t["epochs"],
        mode="smoke" if smoke else "formal",
        manifest_sha256=info["manifest_sha256"],
        config_sha256=audit["config_sha256"],
    )
    code = Path(train.__file__).resolve().parent
    files = list(code.glob("*.py")) + list((code / SETTING).glob("*.py"))
    write_json(
        out / "experiment.json",
        dict(
            **meta,
            config=cfg,
            profile=training_profile(cfg, name),
            architecture=asdict(architecture),
            device=str(device),
            torch=torch.__version__,
            python=platform.python_version(),
            pyg=torch_geometric.__version__,
            cuda=torch.version.cuda,
            numpy=np.__version__,
            pandas=pd.__version__,
            rdkit=rdBase.rdkitVersion,
            cudnn=torch.backends.cudnn.version(),
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            source_hashes={p.relative_to(code).as_posix(): digest(p) for p in files},
            selection="fixed last epoch; train MSE scheduler; epoch history is validation only",
            counts=sizes,
        ),
    )
    print(name, fold, meta["mode"], "epochs", t["epochs"], "output", out, flush=True)
    validation, scores = train.train_scaffold_fold(
        cfg, bundle, fold - 1, parts, sizes, device, out / "validation_history.csv",
        out.name, architecture=architecture, progress=progress,
    )
    checkpoint = Path(scores.pop("model_path"))
    scores.pop("fold")  # This runner records the one-based fold_id in meta.
    write_json(out / "validation_last.json", validation)
    result = dict(
        **meta,
        **scores,
        checkpoint=checkpoint.relative_to(root).as_posix(),
        checkpoint_sha256=digest(checkpoint),
    )
    write_json(out / "test_metrics.json", result)
    print(name, fold, meta["mode"], scores, flush=True)
    return result


def smoke_completed(root, audit):
    for path in (root / "smoke").glob("*/*/*/test_metrics.json"):
        data = read_json(path)
        info = audit["datasets"].get(data["dataset"])
        if (
            info
            and data["mode"] == "smoke"
            and data["model"] == "SOAR"
            and data["setting"] == SETTING
            and data["config_sha256"] == audit["config_sha256"]
            and data["manifest_sha256"] == info["manifest_sha256"]
        ):
            check_metrics(data, info["folds"][data["fold_id"] - 1]["partitions"]["test"])
            return True
    return False


def execute(root, names, folds, device, *, smoke=False, workers=None, progress=False, data_root=None):
    cfg, audit = checked_config(root, data_root)
    if workers is not None:
        if workers < 0:
            raise ValueError("Number of loader workers must be nonnegative")
        cfg["training"]["num_workers"] = workers
    if smoke and (len(names), len(folds)) != (1, 1):
        raise ValueError("A smoke run requires one dataset and one outer fold")
    if not smoke and not smoke_completed(root, audit):
        raise ValueError("A successful one-fold smoke run is required first")
    for name in names:
        base = root / ("smoke" if smoke else "formal") / name
        pending = [f for f in folds if smoke or not (base / f"fold_{f:02d}" / "complete.json").exists()]
        if not pending:
            continue
        bundle, roles = verified_data(root, name, cfg, audit)
        for f in pending:
            folder = base / f"fold_{f:02d}"
            folder.mkdir(exist_ok=True, parents=True)
            lock = folder / "active.lock"
            with lock.open("x") as stream:
                stream.write(f"{platform.node()} pid={os.getpid()} {stamp()}")
            try:
                if not smoke and (folder / "complete.json").exists():
                    continue
                out = folder / stamp()
                out.mkdir()
                try:
                    result = run_fold(
                        root, cfg, audit, bundle, roles[f], f, device, smoke, progress, out
                    )
                    if not smoke:
                        # Readers can safely collect results while other GPUs are writing.
                        temporary = out / "completed.tmp"
                        write_json(temporary, result)
                        temporary.rename(folder / "complete.json")
                except BaseException:
                    (out / "failure.txt").write_text(traceback.format_exc(), encoding="utf8")
                    raise
            finally:
                lock.unlink()
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        del bundle
        gc.collect()
