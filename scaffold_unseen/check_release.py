"""Validate scaffold assignments and nearest neighbors from the exported files."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from .cohort import read_json, read_table
from . import PARTS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(root):
    audit = read_json(root / "scaffold_split_audit.json")
    require(audit["passed"] and audit["folds"] == 10, "Unapproved split")
    files = ("scaffold_mapping.csv", "scaffold_split_manifest.csv", "scaffold_similarity_analysis.csv")
    combined = {f: read_table(root / f) for f in files}
    for file in files:
        joined = [row for name in audit["datasets"] for row in read_table(root / name / file)]
        require(combined[file] == joined, f"Inconsistent combined file {file}")
    for name, info in audit["datasets"].items():
        records, roles, neighbors = ([r for r in combined[f] if r["dataset"] == name] for f in files)
        require(read_json(root / name / "scaffold_split_audit.json") == info, f"{name}: audit mismatch")
        by_id = {r["drug_id"]: r for r in records}
        n = len(by_id)
        require(
            n == len(records) == info["loader"]["drugs"] == len(neighbors) and len(roles) == 10 * n, name
        )
        fingerprints = {}
        for d, row in by_id.items():
            raw = row["original_smiles"]
            # Lists of equivalent aliases are serialized by structure() as JSON.
            strings = json.loads(raw) if raw.startswith('["') else [raw]
            for smi in strings:
                mol = Chem.MolFromSmiles(smi)
                require(
                    mol is not None and Chem.MolToSmiles(mol) == row["canonical_smiles"],
                    f"{name}: molecule {d}",
                )
                core = MurckoScaffold.GetScaffoldForMol(mol)
                scaffold = Chem.MolToSmiles(core, isomericSmiles=False)
                require(
                    row["scaffold_smiles"] == scaffold and row["scaffold_id"] == (scaffold or "ACYCLIC"),
                    f"{name}: core {d}",
                )
            with rdBase.BlockLogs():
                fingerprints[d] = rdMolDescriptors.GetMorganFingerprintAsBitVect(
                    mol, 2, nBits=2048, useChirality=False
                )
        seen = defaultdict(Counter)
        for f in range(1, 11):
            part = {p: [] for p in PARTS}
            for r in roles:
                if int(r["fold_id"]) == f:
                    d = r["drug_id"]
                    require(by_id[d]["scaffold_id"] == r["scaffold_id"], f"{name}: scaffold ID")
                    part[r["partition"]].append(d)
                    seen[d][r["partition"]] += 1
            require(
                Counter(d for p in PARTS for d in part[p]) == Counter(by_id.keys()),
                f"{name}: coverage {f}",
            )
            for key in ("scaffold_id", "canonical_smiles", "drug_id"):
                sets = [{by_id[d][key] for d in part[p]} for p in PARTS]
                require(
                    all(sets) and len(set.union(*sets)) == sum(map(len, sets)),
                    f"{name}: overlap {key} {f}",
                )
            for p in PARTS:
                for col in ("curves", "valid_points", "points"):
                    total = sum(int(by_id[d][col]) for d in part[p])
                    require(
                        total == info["folds"][f - 1]["partitions"][p][col], f"{name}: totals {col} {f}"
                    )
            matches = [r for r in neighbors if int(r["fold_id"]) == f]
            require(
                Counter(r["drug_id"] for r in matches) == Counter(part["test"]),
                f"{name}: similarity coverage {f}",
            )
            for r in matches:
                fp = fingerprints[r["drug_id"]]
                pool = {d: DataStructs.TanimotoSimilarity(fp, fingerprints[d]) for d in part["train"]}
                maximum = max(pool.values())
                require(
                    pool.get(r["nearest_training_drug"]) == maximum
                    and math.isclose(float(r["max_tanimoto"]), maximum, abs_tol=1e-12),
                    f"{name}: neighbor {f}",
                )
        require(all(c == Counter(train=8, valid=1, test=1) for c in seen.values()), f"{name}: rotation")
        print(f"{name}: all 10 folds and {n} training-only nearest neighbors verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", type=Path, default=Path("results/scaffold_unseen/screen_20261215_01")
    )
    check(parser.parse_args().run_dir)
