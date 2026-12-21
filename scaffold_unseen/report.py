"""Summarize completed formal folds in timestamped reports."""

import math
from collections import defaultdict
from pathlib import Path

from metrics import paper_summary
from . import DATASETS, METRICS, SETTING
from .cohort import digest, read_json, read_table, write_json, write_table
from .runner import checked_config, check_metrics, stamp
from .split import FOLDS

TABLE1 = Path(__file__).with_name("soar_table1_drug_unseen.csv")

FOLD_FIELDS = (
    "dataset",
    "model",
    "setting",
    "fold_id",
    "seed",
    "epochs",
    *METRICS,
    "n_points",
    "n_curves",
    "auc_valid",
    "checkpoint",
    "checkpoint_sha256",
    "config_sha256",
    "manifest_sha256",
    "mode",
)
SUMMARY_FIELDS = (
    "dataset",
    "model",
    "setting",
    "metric",
    "n_folds",
    "status",
    "mean",
    "std",
    "mean ± std",
    "direction",
)
COMPARISON_FIELDS = (
    "dataset",
    "model",
    "metric",
    "drug_unseen_mean",
    "scaffold_unseen_mean",
    "direction_of_degradation",
    "relative_degradation_pct",
    "status",
    "reference",
)


def reference_metrics(path):
    """Read complete SOAR results indexed by dataset and fold ID."""
    if path is None:
        return {r["dataset"]: {m: float(r[m]) for m in METRICS} for r in read_table(TABLE1)}
    groups = defaultdict(dict)
    if path.is_dir():
        rows = []
        for n in DATASETS:
            file = path / n / "10fold_final_metrics.csv"
            if file.is_file():
                for row in read_table(file):
                    if row.setdefault("dataset", n) != n:
                        raise ValueError(f"Wrong dataset in {file}")
                    rows.append(row)
    else:
        rows = read_table(path)
    for row in rows:
        name = row["dataset"]
        fold = int(row.get("fold_id", row.get("fold", "")))
        if (
            name not in DATASETS
            or row.get("model", "SOAR") != "SOAR"
            or row.get("setting", "drug_unseen") != "drug_unseen"
            or fold not in FOLDS
            or fold in groups[name]
            or row.get("mode", "formal") != "formal"
        ):
            raise ValueError(f"Unexpected or duplicate drug_unseen reference: {name} {fold}")
        values = {k: float(row[k]) for k in METRICS}
        if not all(map(math.isfinite, values.values())):
            raise ValueError("Non-finite drug_unseen reference")
        groups[name][fold] = values
    if not groups or any(set(g) != set(FOLDS) for g in groups.values()):
        raise ValueError("Reference CSV requires exactly ten SOAR folds per supplied dataset")
    return {
        n: {s["metric"]: s["mean"] for s in paper_summary(list(g.values()))} for n, g in groups.items()
    }


def comparison(metric, reference, scaffold):
    if scaffold is None:
        return None, "pending_scaffold_folds"
    if reference is None:
        return None, "missing_drug_unseen_reference"
    if reference <= 0:
        return None, "undefined_nonpositive_reference"
    sign = -1 if metric == "PCC" else 1
    return 100 * sign * (scaffold - reference) / reference, "complete"


def collect(root, cfg, audit, name):
    info = audit["datasets"][name]
    rows = []
    for fold in FOLDS:
        path = root / "formal" / name / f"fold_{fold:02d}" / "complete.json"
        if not path.exists():
            continue
        result = read_json(path)
        expected = dict(
            model="SOAR",
            setting=SETTING,
            dataset=name,
            mode="formal",
            fold_id=fold,
            epochs=cfg["training"]["epochs"],
            config_sha256=audit["config_sha256"],
            manifest_sha256=info["manifest_sha256"],
            seed=info["seed"] + fold - 1,
        )
        if any(result[k] != v for k, v in expected.items()):
            raise ValueError(f"Mismatched result: {path}")
        check_metrics(result, info["folds"][fold - 1]["partitions"]["test"])
        rows.append(result)
    return rows


def summarize(root, drug_results=None):
    cfg, audit = checked_config(root)
    refs = reference_metrics(drug_results)
    all_folds, summaries, changes, splits = [], [], [], []
    for name, info in audit["datasets"].items():
        rows = collect(root, cfg, audit, name)
        all_folds.extend(rows)
        stats = {r["metric"]: r for r in paper_summary(rows)} if len(rows) == 10 else {}
        for k in METRICS:
            data = stats.get(k, {"metric": k, "n_folds": len(rows)})
            summaries.append(
                dict(
                    dataset=name,
                    model="SOAR",
                    setting=SETTING,
                    status="complete" if stats else "pending",
                    **data,
                )
            )
            ref = refs.get(name, {}).get(k)
            mean = data.get("mean")
            pct, status = comparison(k, ref, mean)
            if drug_results is None and status == "complete":
                status = "approximate_rounded_table1"
            changes.append(
                dict(
                    dataset=name,
                    model="SOAR",
                    metric=k,
                    drug_unseen_mean=ref,
                    scaffold_unseen_mean=mean,
                    relative_degradation_pct=pct,
                    status=status,
                    direction_of_degradation="decrease" if k == "PCC" else "increase",
                    reference=(drug_results or TABLE1).name if name in refs else "",
                )
            )
        tests = [f["partitions"]["test"] for f in info["folds"]]
        splits.append(
            dict(
                dataset=name,
                **info["totals"],
                min_test_curves=min(t["curves"] for t in tests),
                max_test_curves=max(t["curves"] for t in tests),
                acyclic_test_fold=next((i for i, t in enumerate(tests, 1) if t["acyclic_drugs"]), None),
                **{"max_similarity_" + k: v for k, v in info["test_to_training_similarity"].items()},
            )
        )
    out = root / "reports" / stamp()
    out.mkdir(parents=True, exist_ok=False)
    write_table(out / "scaffold_unseen_fold_results.csv", FOLD_FIELDS, all_folds)
    write_table(out / "scaffold_unseen_summary.csv", SUMMARY_FIELDS, summaries)
    write_table(out / "scaffold_vs_drug_unseen_comparison.csv", COMPARISON_FIELDS, changes)
    write_table(out / "scaffold_distribution.csv", list(splits[0]), splits)
    source = drug_results or TABLE1
    sources = [source / n / "10fold_final_metrics.csv" for n in refs] if source.is_dir() else [source]
    write_json(
        out / "status.json",
        dict(
            completed_folds=len(all_folds),
            required=10 * len(splits),
            reference_sha256={str(p): digest(p) for p in sources},
            reference_kind="user-provided folds"
            if drug_results
            else "rounded manuscript Table 1 SOAR means",
            note="No smoke results in formal metrics. Historical drug_unseen fits use nine folds; "
            "this protocol uses eight. Percentages compare means, not paired folds.",
        ),
    )
    print(f"Report: {out} ({len(all_folds)}/{10 * len(splits)} formal folds)", flush=True)
    return out
