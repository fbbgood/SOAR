"""SOAR configuration validation, seeds, group splits and result/checkpoint persistence."""

import csv
import math
import os
import random
import uuid
from collections import Counter
from hashlib import sha256
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import yaml
from config import DATASETS


FORMAL_DATA_ROOT = Path("data")
FORMAL_SHARED_ROOT = FORMAL_DATA_ROOT / "_shared"


SETTINGS = {
    "drug_unseen": "drug_discovery",
    "cell_unseen": "precision_oncology",
    "scaffold_unseen": "scaffold_generalization",
}


def load_config(path, *, allow_test_config=False):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file does not exist: {path}")
    with path.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict):
        raise ValueError("Configuration must be a YAML mapping")
    test_only = cfg.get("test_only", False)
    if test_only and not allow_test_config:
        raise ValueError("Synthetic test configuration cannot be used for formal training")
    for section in ("data", "training", "evaluation", "output"):
        if not isinstance(cfg.get(section), dict):
            raise ValueError(f"Missing configuration section: {section}")
    data = cfg["data"]
    data_root = Path(data.get("data_root", ""))
    shared_root = Path(data.get("shared_root", ""))
    if test_only:
        if not data_root.is_absolute() or not shared_root.is_absolute():
            raise ValueError("Synthetic test roots must be absolute paths")
    else:
        # Published projects may use local relative roots or explicit absolute roots.
        # Relative paths are resolved from the working directory, as in Path().
        if not isinstance(data.get("data_root"), str) or not data["data_root"].strip():
            raise ValueError("data.data_root must be a nonempty path")
        if not isinstance(data.get("shared_root"), str) or not data["shared_root"].strip():
            raise ValueError("data.shared_root must be a nonempty path")
    specs = data.get("datasets")
    if not isinstance(specs, dict) or set(specs) != set(DATASETS):
        raise ValueError(f"Dataset registry must contain exactly {DATASETS}")
    directories = []
    for name, spec in specs.items():
        if not isinstance(spec, dict) or spec.get("directory") != name:
            raise ValueError(f"{name}: dataset directory must be explicitly named {name}")
        if not spec.get("response_file") or not spec.get("expression_file"):
            raise ValueError(f"{name}: response_file and expression_file are required")
        if not spec.get("smiles_in_response") and not spec.get("drug_file"):
            raise ValueError(f"{name}: drug_file is required when SMILES are not in responses")
        if spec.get("feature_source", "generate") not in {
                "graph_cache", "graph_cache_extend", "generate"}:
            raise ValueError(f"{name}: unsupported feature_source")
        if (spec.get("feature_source") in {"graph_cache", "graph_cache_extend"}
                and not spec.get("graph_file")):
            raise ValueError(f"{name}: graph_file is required for cached graph features")
        directories.append(spec["directory"])
    if len(set(directories)) != len(DATASETS):
        raise ValueError("Dataset directories must be distinct")
    train = cfg["training"]
    if train.get("folds") != 10:
        raise ValueError("Formal cold-start protocol requires ten folds")
    if set(train.get("dataset_profiles", {})) != set(DATASETS):
        raise ValueError("Training profile mapping must cover all six datasets")
    for dataset, profile in train["dataset_profiles"].items():
        if profile not in train.get("profiles", {}):
            raise ValueError(f"{dataset}: missing training profile {profile!r}")
    if train.get("optimizer") != "Adam":
        raise ValueError("Only the preserved Adam optimizer is supported")
    if train.get("scheduler", {}).get("name") != "ReduceLROnPlateau":
        raise ValueError("Only the preserved ReduceLROnPlateau scheduler is supported")
    model = cfg.setdefault("model", {})
    if not isinstance(model, dict):
        raise ValueError("model must be a YAML mapping")
    extra = set(model) - {"use_drug_topology", "drug_topology"}
    if extra:
        raise ValueError(f"Unsupported SOAR model options: {sorted(extra)}")
    if model.setdefault("use_drug_topology", True) is not True:
        raise ValueError("SOAR always enables its ABM encoder")
    topology = model.setdefault("drug_topology", {})
    if not isinstance(topology, dict) or set(topology) - {"encoder", "abm"}:
        raise ValueError("drug_topology must contain only encoder and abm settings")
    if topology.setdefault("encoder", "abm") != "abm":
        raise ValueError("SOAR uses the ABM encoder")
    abm = topology.setdefault("abm", {})
    allowed = {"heads", "max_motifs", "max_motif_atoms", "dropout", "fusion_scale",
               "use_hetero_motifs", "use_motifs", "use_global_context"}
    if not isinstance(abm, dict) or set(abm) - allowed:
        raise ValueError("Unsupported ABM settings; use the current configs/soar.yaml")
    abm.setdefault("fusion_scale", 0.05)
    abm.setdefault("use_motifs", True)
    abm.setdefault("use_hetero_motifs", True)
    slope_weight = train.setdefault("slope_weight", 0.05)
    if (isinstance(slope_weight, bool) or not isinstance(slope_weight, (int, float))
            or not math.isfinite(slope_weight) or slope_weight < 0):
        raise ValueError("training.slope_weight must be finite and nonnegative")
    return cfg


def training_profile(cfg, dataset):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")
    key = cfg["training"]["dataset_profiles"][dataset]
    return cfg["training"]["profiles"][key]


def seed_everything(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_folds(records, setting, folds=10, seed=3558):
    """Shuffle drug or cell IDs with a local random generator."""
    # A scaffold split also needs molecular structures and a validation partition.
    keys = {"drug_unseen": "drug_id", "cell_unseen": "cell_id"}
    if setting not in keys:
        raise ValueError(f"Record-only folds require one of {tuple(keys)}. "
                         "Use scaffold_unseen.split.prepare_folds for scaffold CV.")
    if folds != 10:
        raise ValueError("Only ten-fold cold-start splitting is supported")
    attr = keys[setting]
    ids = np.asarray(list(dict.fromkeys(getattr(r, attr) for r in records)), dtype=object)
    if len(ids) < folds:
        raise ValueError(f"{setting} needs at least {folds} distinct {attr} values; found {len(ids)}")
    np.random.RandomState(seed).shuffle(ids)
    grouped = np.array_split(ids, folds)
    assignments = []
    for group in grouped:
        held_out = set(group.tolist())
        train_idx = [i for i, rec in enumerate(records) if getattr(rec, attr) not in held_out]
        test_idx = [i for i, rec in enumerate(records) if getattr(rec, attr) in held_out]
        if not train_idx or not test_idx:
            raise ValueError("Empty training or test fold")
        assert not ({getattr(records[i], attr) for i in train_idx} &
                    {getattr(records[i], attr) for i in test_idx})
        assignments.append((train_idx, test_idx))
    return assignments


def create_run_directory(results_root, dataset, setting):
    root = Path(results_root) / dataset / setting
    root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    run_dir = root / run_id
    run_dir.mkdir(exist_ok=False)
    return run_dir, run_id


def model_path(models_root, dataset, setting, fold, run_id):
    """Use a readable one-based name inside an isolated run directory."""
    if setting not in SETTINGS or not 0 <= fold < 10:
        raise ValueError("Model path needs a known setting and a zero-based fold 0-9")
    stem = f"{dataset}_{setting}_{fold + 1}fold.pt"
    return Path(models_root) / dataset / setting / run_id / stem


def save_model_state(model, path):
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # xb prevents any silent overwrite of an historical checkpoint.
    with path.open("xb") as stream:
        torch.save(model.state_dict(), stream)


HISTORY_FIELDS = (
    "dataset", "setting", "fold", "epoch", "loss", "MSE", "PCC", "AUC_MAE",
    "epoch_time_sec", "elapsed_time_sec",
)


def append_history(path, row):
    """Persist one completed epoch immediately, including an fsync."""
    path = Path(path)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=HISTORY_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row[key] for key in HISTORY_FIELDS})
        stream.flush()
        os.fsync(stream.fileno())


def append_csv_row(path, fieldnames, row, *, excel_compatible=False):
    """Append a completed fold immediately; write a UTF-8 BOM only once."""
    path = Path(path)
    exists = path.exists()
    encoding = "utf-8-sig" if excel_compatible and not exists else "utf-8"
    with path.open("a", newline="", encoding=encoding) as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(_csv_clean(row))
        stream.flush()
        os.fsync(stream.fileno())


def write_csv_exclusive(path, fieldnames, rows):
    path = Path(path)
    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(_csv_clean(row) for row in rows)


def _csv_clean(row):
    """Keep unavailable numeric metrics blank instead of exporting literal nan."""
    return {key: ("" if isinstance(value, (float, np.floating)) and
                         not math.isfinite(value) else value)
            for key, value in row.items()}


# NCI60 drug-unseen holdout split
# ----------------------------------------------------------------------
def make_cold_split(records, *, seed=3558):
    """Split final model curves by drug ID, targeting an 8:1:1 curve ratio.

    All curves for one drug stay together. Since drugs have different curve
    counts, the achieved curve ratio can differ from the target.
    """
    if len(records) < 3:
        raise ValueError("NCI60 cold split needs at least three curves")
    counts = Counter(record.drug_id for record in records)
    if len(counts) < 3:
        raise ValueError("NCI60 cold split needs at least three distinct drugs")
    ids = np.asarray(list(counts), dtype=object)
    np.random.RandomState(seed).shuffle(ids)
    cumulative = np.cumsum([counts[drug] for drug in ids], dtype=np.int64)
    n_groups = len(ids)
    n_curves = len(records)
    target_train = 0.8 * n_curves
    target_train_val = 0.9 * n_curves

    def candidates(target, low, high):
        crossing = int(np.searchsorted(cumulative, target)) + 1
        return {min(high, max(low, crossing + delta)) for delta in (-2, -1, 0, 1)}

    first_candidates = candidates(target_train, 1, n_groups - 2)
    second_candidates = candidates(target_train_val, 2, n_groups - 1)
    pairs = [(first, second) for first in first_candidates
             for second in second_candidates if first < second]
    if not pairs:
        pairs = [(n_groups - 2, n_groups - 1)]

    def error(pair):
        first, second = pair
        train_size = int(cumulative[first - 1])
        train_val_size = int(cumulative[second - 1])
        return (abs(train_size - target_train) +
                abs(train_val_size - train_size - 0.1 * n_curves) +
                abs(n_curves - train_val_size - 0.1 * n_curves), first, second)

    first, second = min(pairs, key=error)
    id_groups = (ids[:first], ids[first:second], ids[second:])
    membership = {drug: group for group, subset in enumerate(id_groups)
                  for drug in subset}
    indices = ([], [], [])
    cell_sets = (set(), set(), set())
    for index, record in enumerate(records):
        group = membership[record.drug_id]
        indices[group].append(index)
        cell_sets[group].add(record.cell_id)
    if sum(map(len, indices)) != n_curves or any(not part for part in indices):
        raise ValueError("Cold split did not partition every curve into three nonempty sets")

    drug_sets = [set(subset) for subset in id_groups]
    pairs = ((0, 1, "train_validation"), (0, 2, "train_test"),
             (1, 2, "validation_test"))
    drug_overlap = {name: len(drug_sets[a] & drug_sets[b]) for a, b, name in pairs}
    if any(drug_overlap.values()):
        raise AssertionError("Drug ID leakage between cold partitions")
    cell_overlap = {name: len(cell_sets[a] & cell_sets[b]) for a, b, name in pairs}
    report = {
        "dataset": "NCI60", "split": "cold", "group_key": "drug_id",
        "split_semantics": "drug-unseen holdout; cell IDs may overlap",
        "seed": seed, "target_ratio": {"train": 0.8, "validation": 0.1, "test": 0.1},
        "total_curves": n_curves, "total_drugs": n_groups,
        "total_cells": len(set.union(*cell_sets)),
        "drug_id_disjoint": True, "cell_id_disjoint": not any(cell_overlap.values()),
        "drug_id_overlap": drug_overlap, "cell_id_overlap": cell_overlap,
        "partitions": {},
    }
    for label, subset, curve_indices, cells in zip(
            ("train", "validation", "test"), id_groups, indices, cell_sets):
        digest = sha256("\n".join(map(str, subset)).encode("utf-8")).hexdigest()
        report["partitions"][label] = {
            "curves": len(curve_indices), "curve_fraction": len(curve_indices) / n_curves,
            "drugs": len(subset), "cells": len(cells), "drug_id_sha256": digest,
        }
    return *indices, report
