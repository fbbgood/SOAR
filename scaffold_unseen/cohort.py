"""Extract molecular structures for drugs retained by the SOAR loader."""

import csv
import gc
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold

from dataloader import load_dataset
from . import DATASETS, SETTING

MAPPING = (
    "dataset",
    "drug_id",
    "original_smiles",
    "canonical_smiles",
    "scaffold_smiles",
    "scaffold_id",
    "validity_status",
    "curves",
    "points",
    "valid_points",
)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(
            obj,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
        )


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def write_table(path, fields, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def structure(drug, strings):
    # Use the original SMILES, including salts, charges and tautomeric form.
    raw = sorted(set(strings))
    row = dict(
        drug_id=drug,
        original_smiles=raw[0] if len(raw) == 1 else json.dumps(raw),
        canonical_smiles="",
        scaffold_smiles="",
        scaffold_id="",
        validity_status="missing",
    )
    if not raw or any(not s.strip() for s in raw):
        return row
    try:
        with rdBase.BlockLogs():
            mols = [Chem.MolFromSmiles(s) for s in raw]
        if any(m is None or m.GetNumAtoms() == 0 for m in mols):
            return dict(row, validity_status="invalid_smiles")
        canonical = {Chem.MolToSmiles(m, canonical=True, isomericSmiles=True) for m in mols}
        if len(canonical) != 1:
            return dict(row, validity_status="conflicting_smiles")
        row["canonical_smiles"] = canonical.pop()
        core = MurckoScaffold.MurckoScaffoldSmiles(mol=mols[0], includeChirality=False)
        if not core and mols[0].GetRingInfo().NumRings():
            return dict(row, validity_status="unexpected_empty_scaffold")
        # The canonical, non-generic core itself is a stable, collision-free group key.
        return dict(
            row,
            scaffold_smiles=core,
            scaffold_id=core or "ACYCLIC",
            validity_status="valid" if core else "acyclic",
        )
    except (ValueError, RuntimeError, OverflowError):
        return dict(row, validity_status="rdkit_error")


def counts(records):
    curves, points, valid = Counter(), Counter(), Counter()
    order = hashlib.sha256()
    for rec in records:
        key = rec.drug_id
        curves[key] += 1
        points[key] += rec.dose.numel()
        valid[key] += int(rec.mask.sum())
        order.update(json.dumps([key, rec.cell_id]).encode() + b"\n")
    return {
        d: dict(curves=curves[d], points=points[d], valid_points=valid[d]) for d in sorted(curves)
    }, order.hexdigest()


def extract(cfg, name, folder):
    if name not in DATASETS:
        raise ValueError(name)
    folder.mkdir(parents=True, exist_ok=False)
    print(f"Loading {name} with SOAR", flush=True)
    write_cohort(cfg, load_dataset(cfg, name), folder)
    gc.collect()


def write_cohort(cfg, bundle, folder):
    """Map the exact set of curves used for training, without a second native load."""
    name = bundle.name
    spec = cfg["data"]["datasets"][name]
    path = bundle.paths["response" if spec["smiles_in_response"] else "drugs"]
    key = spec.get("drug_column", "drug")
    table = pd.read_csv(path, usecols=[key, "smiles"]).drop_duplicates()
    table[key] = table[key].astype(str)
    smiles = table.fillna({"smiles": ""}).groupby(key)["smiles"].agg(list).to_dict()
    by_id, order = counts(bundle.records)
    rows = [dict(dataset=name, **structure(d, smiles.get(d, [])), **stats) for d, stats in by_id.items()]
    invalid = {r["drug_id"]: r["validity_status"] for r in rows if not r["scaffold_id"]}
    write_table(folder / "scaffold_mapping.csv", MAPPING, rows)
    info = dict(
        dataset=name,
        setting=SETTING,
        loader=bundle.summary,
        source_sha256={k: digest(p) for k, p in bundle.paths.items()},
        curve_order_sha256=order,
        rdkit=rdBase.rdkitVersion,
        python=platform.python_version(),
        invalid_drugs=invalid,
        mapping_sha256=digest(folder / "scaffold_mapping.csv"),
    )
    # Record original input coverage separately from exclusions due to the new protocol.
    reference = Path(cfg["data"]["data_root"]) / "validation.json"
    if reference.is_file():
        for item in read_json(reference).get("loader_and_forward_results", []):
            if item["dataset"] == name:
                info["released_counts"] = {k: item["summary"][k] for k in ("drugs", "curves", "cells")}
    write_json(folder / "cohort.json", info)
    print(name, len(rows), "drugs,", len(bundle.records), "curves, invalid:", invalid, flush=True)
