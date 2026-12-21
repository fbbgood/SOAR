"""Record the drug filtering steps applied before scaffold grouping."""

import pandas as pd

from dataloader import _prepare_response, _select_curves, _load_drugs, _load_expression, configured_paths
from .cohort import read_json, read_table, structure, write_table


def export(cfg, name, folder):
    info = read_json(folder / "cohort.json")["loader"]
    fields = ("dataset", "drug_id", "stage", "structure_status", "original_smiles")
    out = folder / "native_drug_exclusions.csv"
    if not any(
        info[k]
        for k in (
            "unmapped_drug_rows_excluded",
            "feature_unmatched_drug_count",
            "featurization_drug_count",
            "feature_unmatched_cell_count",
        )
    ):
        write_table(out, fields, [])
        return
    paths = configured_paths(cfg, name)
    spec = cfg["data"]["datasets"][name]
    frame = _prepare_response(pd.read_csv(paths["response"]), spec, paths)
    rows = [
        dict(
            dataset=name,
            drug_id=str(d),
            stage="unmapped_input_id",
            structure_status="not_mapped",
            original_smiles="",
        )
        for d in frame.attrs["unmapped_drug_ids"]
    ]
    frame, _ = _select_curves(frame, name, cfg["data"]["curve_selection"])
    table = _load_drugs(frame, spec, paths)
    expression = _load_expression(paths["expression"], spec["expression_format"], paths.get("gene_list"))
    eligible = set(frame.loc[frame["cell"].isin(expression), "drug"])
    retained = {r["drug_id"] for r in read_table(folder / "scaffold_mapping.csv")}
    for d in sorted(set(frame["drug"]) - retained):
        stage = (
            "missing_drug_features"
            if d not in table
            else ("no_matched_cell" if d not in eligible else "featurization_failed")
        )
        value = table.get(d)
        row = structure(d, [] if pd.isna(value) else [value])
        rows.append(
            dict(
                dataset=name,
                drug_id=d,
                stage=stage,
                structure_status=row["validity_status"],
                original_smiles=row["original_smiles"],
            )
        )
    if sum(r["stage"] == "featurization_failed" for r in rows) != info["featurization_drug_count"]:
        raise ValueError("Native graph-exclusion accounting mismatch")
    write_table(out, fields, rows)
