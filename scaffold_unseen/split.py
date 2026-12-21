"""Assign whole scaffold groups to ten folds balanced by drug–cell curve count."""

from collections import Counter
from itertools import combinations
import math
import random

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from . import DATASETS, METRICS, PARTS, SETTING
from .cohort import MAPPING, digest, read_json, read_table, write_cohort, write_json, write_table

MANIFEST = ("dataset", "drug_id", "scaffold_id", "fold_id", "partition")
NEAREST = ("dataset", "fold_id", "drug_id", "nearest_training_drug", "max_tanimoto")
KEYS = ("drug_id", "canonical_smiles", "scaffold_id")
FOLDS = range(1, 11)
LIMITS = (0.5, 1.5)


def allocate(rows, seed):
    weights = Counter()
    for row in rows:
        if not all(row[k] for k in KEYS):
            raise ValueError("Unresolved molecular mapping")
        weights[row["scaffold_id"]] += int(row["curves"])
    if len(weights) < 10:
        raise ValueError("Fewer than ten distinct scaffolds")
    rng = random.Random(seed)
    cores = sorted(weights)
    rng.shuffle(cores)
    loads = dict.fromkeys(FOLDS, 0)
    assignments = {}
    for core in sorted(cores, key=weights.get, reverse=True):
        smallest = min(loads.values())
        fold = rng.choice([f for f in FOLDS if loads[f] == smallest])
        assignments[core] = fold
        loads[fold] += weights[core]
    return assignments


def manifest(rows, seed):
    outer = allocate(rows, seed)
    for f in FOLDS:
        for r in sorted(rows, key=lambda row: row["drug_id"]):
            held = outer[r["scaffold_id"]]
            partition = "test" if held == f else "valid" if held == f % 10 + 1 else "train"
            yield dict(
                dataset=r["dataset"],
                drug_id=r["drug_id"],
                scaffold_id=r["scaffold_id"],
                fold_id=f,
                partition=partition,
            )


def describe(rows):
    ac = [r for r in rows if r["scaffold_id"] == "ACYCLIC"]
    return dict(
        drugs=len(rows),
        scaffolds=len({r["scaffold_id"] for r in rows}),
        structures=len({r["canonical_smiles"] for r in rows}),
        acyclic_drugs=len(ac),
        acyclic_curves=sum(int(r["curves"]) for r in ac),
        **{k: sum(int(r[k]) for r in rows) for k in ("curves", "points", "valid_points")},
    )


def verify(rows, assignments):
    """Recheck the actual manifest, including coverage, rotation and all partition pairs."""
    index = {r["drug_id"]: r for r in rows}
    if len(index) != len(rows) or not rows or len({r["dataset"] for r in rows}) != 1:
        raise ValueError("Expected a unique mapping from one dataset")
    total = describe(rows)
    by_fold = {f: {} for f in FOLDS}
    for a in assignments:
        d, f, p = a["drug_id"], int(a["fold_id"]), a["partition"]
        if (
            f not in by_fold
            or p not in PARTS
            or d not in index
            or d in by_fold[f]
            or any(a[k] != index[d][k] for k in ("dataset", "scaffold_id"))
        ):
            raise ValueError(f"Invalid or duplicate manifest row: {a}")
        by_fold[f][d] = p
    report = []
    for f, roles in by_fold.items():
        if roles.keys() != index.keys() or set(roles.values()) != set(PARTS):
            raise ValueError(f"Fold {f}: incomplete or empty partitions")
        sets = {p: [index[d] for d in roles if roles[d] == p] for p in PARTS}
        overlaps = {}
        for key in KEYS:
            groups = {p: {r[key] for r in sets[p]} for p in PARTS}
            for p, q in combinations(PARTS, 2):
                overlaps[f"{key}:{p}/{q}"] = len(groups[p] & groups[q])
                if not groups[p].isdisjoint(groups[q]):
                    raise ValueError(f"Fold {f}: {key} leaks across {p} and {q}")
        sizes = {p: describe(sets[p]) for p in PARTS}
        for k in ("drugs", "curves", "points", "valid_points"):
            if sum(part[k] for part in sizes.values()) != total[k]:
                raise ValueError(f"Fold {f}: lost or duplicated {k}")
        ratio = 10 * sizes["test"]["curves"] / total["curves"]
        report.append(
            dict(
                fold_id=f,
                partitions=sizes,
                overlap_counts=overlaps,
                leakage_checks_passed=True,
                test_to_target_ratio=ratio,
                severe_imbalance=not LIMITS[0] <= ratio <= LIMITS[1],
            )
        )
    for d in index:
        roles = [by_fold[f][d] for f in FOLDS]
        if (
            roles.count("test") != 1
            or roles.count("valid") != 1
            or (roles[(roles.index("test") - 1) % 10] != "valid")
        ):
            raise ValueError(f"Invalid test/validation rotation: {d}")
    return report, by_fold


def similarities(rows, by_fold):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    fps = {r["drug_id"]: gen.GetFingerprint(Chem.MolFromSmiles(r["canonical_smiles"])) for r in rows}
    for f, roles in by_fold.items():
        train = sorted(d for d in roles if roles[d] == "train")
        pool = [fps[d] for d in train]
        for d in sorted(d for d in roles if roles[d] == "test"):
            values = DataStructs.BulkTanimotoSimilarity(fps[d], pool)
            i = int(np.argmax(values))
            yield dict(
                dataset=rows[0]["dataset"],
                fold_id=f,
                drug_id=d,
                nearest_training_drug=train[i],
                max_tanimoto=values[i],
            )


def distribution(rows):
    v = np.array([float(r["max_tanimoto"]) for r in rows])
    return dict(
        n=len(v),
        mean=float(v.mean()),
        std=float(v.std(ddof=1)) if len(v) > 1 else None,
        **dict(zip(("min", "q25", "median", "q75", "max"), np.percentile(v, [0, 25, 50, 75, 100]))),
    )


def _audit_dataset(folder, seed):
    roles = None
    source = read_json(folder / "cohort.json")
    path = folder / "scaffold_mapping.csv"
    if digest(path) != source["mapping_sha256"]:
        raise ValueError("Changed mapping")
    rows = read_table(path)
    summary = describe(rows)
    reasons = []
    audit = dict(
        **source,
        totals=summary,
        seed=seed,
        errors=reasons,
        passed=False,
        acyclic_drug_ids=[r["drug_id"] for r in rows if r["scaffold_id"] == "ACYCLIC"],
    )
    if source["invalid_drugs"] or any(not r["scaffold_id"] for r in rows):
        reasons.append("Invalid molecular mappings")
    if any(summary[k] != source["loader"][k] for k in ("curves", "drugs")):
        reasons.append("Drug or curve loss during scaffold mapping")
    if any(source["loader"][k] != v for k, v in source.get("released_counts", {}).items()):
        reasons.append("Native cohort differs from release validation")
    if summary["scaffolds"] < 10:
        reasons.append("Fewer than ten scaffold groups")
    if not reasons:
        file = folder / "scaffold_split_manifest.csv"
        write_table(file, MANIFEST, manifest(rows, seed))
        audit["manifest_sha256"] = digest(file)
        try:
            folds, roles = verify(rows, read_table(file))
            audit["folds"] = folds
            if any(f["severe_imbalance"] for f in folds):
                reasons.append("Severe curve imbalance")
            matches = list(similarities(rows, roles))
            write_table(folder / "scaffold_similarity_analysis.csv", NEAREST, matches)
            audit["test_to_training_similarity"] = distribution(matches)
            for f in folds:
                f["similarity"] = distribution([r for r in matches if r["fold_id"] == f["fold_id"]])
        except (ValueError, RuntimeError) as exc:
            reasons.append(str(exc))
    audit["passed"] = not reasons
    write_json(folder / "scaffold_split_audit.json", audit)
    print(folder.name, summary, reasons or "PASS", flush=True)
    return audit, roles


def audit_dataset(folder, seed):
    return _audit_dataset(folder, seed)[0]


def prepare_folds(cfg, bundle, folder):
    """Audit one loaded dataset and return its per-fold drug roles and sizes."""
    if bundle.name not in DATASETS or cfg["training"]["folds"] != len(FOLDS):
        raise ValueError(f"Scaffold CV requires ten folds on one of {DATASETS}")
    write_json(folder / "config.json", cfg)
    write_cohort(cfg, bundle, folder)
    audit, roles = _audit_dataset(folder, cfg["training"]["seed"])
    if not audit["passed"]:
        errors = ", ".join(audit["errors"])
        raise ValueError(f"Scaffold audit failed: {errors}. See {folder / 'scaffold_split_audit.json'}")
    return roles, audit["folds"]


def indices(records, roles):
    parts = {p: [] for p in PARTS}
    for i, rec in enumerate(records):
        parts[roles[rec.drug_id]].append(i)
    if not all(parts.values()) or len(records) != sum(map(len, parts.values())):
        raise ValueError("Missing curves or empty partition")
    return parts


def check_metrics(result, expected):
    if (
        result["n_curves"] != expected["curves"]
        or result["n_points"] != expected["valid_points"]
        or not all(math.isfinite(result[k]) for k in METRICS)
    ):
        raise ValueError(f"Invalid metrics or incomplete evaluation: {result}")


def finalize(root, names=DATASETS):
    seed = read_json(root / "config.json")["training"]["seed"]
    reports = {n: audit_dataset(root / n, seed) for n in names}
    for file, fields in (
        ("scaffold_mapping.csv", MAPPING),
        ("scaffold_split_manifest.csv", MANIFEST),
        ("scaffold_similarity_analysis.csv", NEAREST),
    ):
        write_table(
            root / file,
            fields,
            (row for n in names if (root / n / file).exists() for row in read_table(root / n / file)),
        )
    passed = all(a["passed"] for a in reports.values())
    write_json(
        root / "scaffold_split_audit.json",
        dict(
            setting=SETTING,
            seed=seed,
            passed=passed,
            folds=10,
            datasets=reports,
            balancing="descending scaffold curve counts, seed-shuffled ties, random least-loaded fold",
            test_curve_ratio_limits=LIMITS,
            training_seed="seed + fold_id - 1",
            validation="next outer fold cyclically, 8 train, 1 validation, 1 test",
            chemistry="RDKit Murcko, non-generic, no chirality, empty -> ACYCLIC",
            similarity="Morgan radius 2, 2048-bit, no chirality, training only, drug weighted",
            config_sha256=digest(root / "config.json"),
        ),
    )
    if not passed:
        raise ValueError("Split QC failed. See scaffold_split_audit.json. No training allowed.")
