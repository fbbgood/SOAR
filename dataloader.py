"""SOAR dataset validation, feature loading and variable-length curve batches. Paths: configs/soar.yaml."""

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import numpy as np
import pandas as pd
from config import DATASETS, get_architecture


@dataclass
class CurveRecord:
    drug_id: str
    cell_id: str
    graph: object
    fingerprint: object
    expression: object
    dose: object
    response: object
    mask: object


@dataclass
class DatasetBundle:
    name: str
    records: list
    paths: dict
    summary: dict


@dataclass
class CurveBatch:
    graph: object
    fingerprint: object
    expression: object
    dose: object
    response: object
    mask: object
    drug_ids: list
    cell_ids: list

    def to(self, device):
        return CurveBatch(
            graph=self.graph.to(device),
            fingerprint=self.fingerprint.to(device) if self.fingerprint is not None else None,
            expression=self.expression.to(device), dose=self.dose.to(device),
            response=self.response.to(device), mask=self.mask.to(device),
            drug_ids=self.drug_ids, cell_ids=self.cell_ids,
        )


def _relative_file(value, label):
    """Accept only an explicit path below the configured dataset/shared root."""
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"{label} must be an explicit relative POSIX path, got {value!r}")
    relative = PurePosixPath(value)
    if (relative.is_absolute() or any(part in (".", "..") for part in value.split("/"))
            or "" in value.split("/") or relative.name == ""):
        raise ValueError(f"{label} must stay below its configured root, got {value!r}")
    return Path(*relative.parts)


def configured_paths(cfg, dataset):
    """Resolve only configured new directories; never probe another location."""
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")
    data = cfg["data"]
    spec = data["datasets"][dataset]
    data_root = Path(data["data_root"])
    shared_root = Path(data["shared_root"])
    dataset_root = data_root / spec["directory"]
    expression_root = shared_root if spec["expression_location"] == "shared" else dataset_root
    paths = {
        "response": dataset_root / _relative_file(spec["response_file"], "response_file"),
        "expression": expression_root / _relative_file(spec["expression_file"], "expression_file"),
    }
    feature_source = spec.get("feature_source", "generate")
    if feature_source in {"graph_cache", "graph_cache_extend"}:
        paths["graphs"] = dataset_root / _relative_file(spec["graph_file"], "graph_file")
    elif feature_source != "generate":
        raise ValueError(f"Unsupported feature_source: {feature_source}")
    if cfg.get("model", {}).get("use_drug_topology", True) and feature_source != "generate":
        paths["fingerprints"] = dataset_root / _relative_file(
            spec["fingerprint_file"], "fingerprint_file")
    if spec.get("drug_file"):
        paths["drugs"] = dataset_root / _relative_file(spec["drug_file"], "drug_file")
    if spec.get("drug_map"):
        key = spec["drug_map"]
        paths["drug_map"] = shared_root / _relative_file(data["shared_files"][key], key)
    if spec["expression_format"] == "csv":
        paths["gene_list"] = shared_root / _relative_file(data["shared_files"]["gene_list"], "gene_list")
    return paths


def require_files(paths):
    missing = [f"{role}: {path}" for role, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required configured files are missing (no fallback):\n  " + "\n  ".join(missing))


def _load_expression(path, fmt, gene_list_path=None):
    import torch

    if fmt == "torch_dict":
        raw = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(raw, dict) or not raw:
            raise ValueError(f"Expression cache must be a nonempty cell->tensor dict: {path}")
        vectors = {str(key): torch.as_tensor(value, dtype=torch.float32).flatten()
                   for key, value in raw.items()}
    elif fmt == "csv":
        frame = pd.read_csv(path)
        if "cell" not in frame.columns:
            raise ValueError(f"Expression CSV lacks 'cell': {path}")
        if frame["cell"].astype(str).duplicated().any():
            raise ValueError(f"Duplicate expression cell IDs: {path}")
        genes = set(pd.read_csv(gene_list_path, header=None).iloc[:, 0].astype(str))
        columns = [name for name in frame.columns if name in genes and name != "cell"]
        if not columns:
            raise ValueError(f"No expression columns match configured gene list: {gene_list_path}")
        values = frame[columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
        vectors = {str(cell): torch.from_numpy(values[i].copy())
                   for i, cell in enumerate(frame["cell"])}
    else:
        raise ValueError(f"Unsupported expression_format: {fmt}")
    dimensions = {len(vector) for vector in vectors.values()}
    if len(dimensions) != 1 or next(iter(dimensions)) == 0:
        raise ValueError("Expression vectors must have the same nonzero length")
    if any(not torch.isfinite(vector).all() for vector in vectors.values()):
        raise ValueError(f"Non-finite expression feature in {path}")
    return vectors


def _load_graph_cache(path):
    """Load the prebuilt graph dictionary used by the legacy GNN path."""
    import torch

    raw = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"Graph cache must be a nonempty drug->graph dict: {path}")
    graphs = {}
    for key, graph in raw.items():
        drug = str(key)
        if drug in graphs:
            raise ValueError(f"Duplicate drug key after string conversion in {path}: {drug}")
        if not all(hasattr(graph, field) for field in ("x", "edge_index", "edge_attr")):
            raise ValueError(f"Invalid graph for drug {drug!r} in {path}")
        if (graph.x is None or graph.edge_index is None or graph.edge_attr is None
                or graph.x.ndim != 2 or graph.edge_index.ndim != 2
                or graph.edge_index.shape[0] != 2 or graph.edge_attr.ndim != 2
                or graph.edge_index.shape[1] != graph.edge_attr.shape[0]):
            raise ValueError(f"Invalid graph tensor shapes for drug {drug!r} in {path}")
        graphs[drug] = graph
    return graphs


def _load_fingerprint_cache(path, dimension):
    import torch

    raw = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        raise ValueError(f"Fingerprint cache must be a drug->tensor dict: {path}")
    result = {}
    for key, value in raw.items():
        drug = str(key)
        fp = torch.as_tensor(value, dtype=torch.float32).flatten()
        if drug in result or fp.numel() != dimension or not torch.all((fp == 0) | (fp == 1)):
            raise ValueError(f"Invalid Morgan fingerprint for {drug!r} in {path}")
        result[drug] = fp
    return result


def _prepare_response(frame, spec, paths):
    required = {"drug", "cell", "z", "y"}
    if spec["smiles_in_response"]:
        required.add("smiles")
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Response file {paths['response']} lacks columns {sorted(missing)}")
    if spec["smiles_in_response"] and frame[list(required)].isna().any().any():
        raise ValueError(f"External response file has missing required values: {paths['response']}")
    frame = frame.copy()
    unmapped_drug_rows = 0
    unmapped_drug_ids = []
    if spec.get("drug_map"):
        mapping = pd.read_csv(paths["drug_map"])
        if not {"DRUG_ID", "DRUG_NAME"}.issubset(mapping.columns):
            raise ValueError(f"Drug map lacks DRUG_ID/DRUG_NAME: {paths['drug_map']}")
        mapping = mapping[["DRUG_ID", "DRUG_NAME"]].drop_duplicates()
        conflicting = mapping.loc[mapping["DRUG_ID"].duplicated(keep=False), "DRUG_ID"]
        if not conflicting.empty:
            raise ValueError(
                f"Conflicting DRUG_NAME values for DRUG_ID in {paths['drug_map']}: "
                f"{conflicting.drop_duplicates().head(5).tolist()}")
        frame = frame.merge(mapping[["DRUG_ID", "DRUG_NAME"]],
                            left_on="drug", right_on="DRUG_ID", how="left", validate="many_to_one")
        missing_map = frame["DRUG_NAME"].isna()
        unmapped_drug_rows = int(missing_map.sum())
        unmapped_drug_ids = frame.loc[missing_map, "drug"].drop_duplicates().tolist()
        # Legacy GDSC.process_data() used an inner merge and excluded these
        # rows. Keep that behavior, but expose the excluded count in validation.
        frame = frame.loc[~missing_map].copy()
        if frame.empty:
            raise ValueError(f"No GDSC responses have a drug-name mapping: {paths['response']}")
        frame["drug"] = frame["DRUG_NAME"]
    frame["drug"] = frame["drug"].astype(str)
    frame["cell"] = frame["cell"].astype(str)
    frame["z"] = pd.to_numeric(frame["z"], errors="raise")
    frame["y"] = pd.to_numeric(frame["y"], errors="coerce")
    if spec["dose_transform"] == "power10":
        frame["z"] = np.power(10.0, frame["z"].to_numpy(dtype=float))
    elif spec["dose_transform"] != "identity":
        raise ValueError(f"Unsupported dose_transform: {spec['dose_transform']}")
    if spec["response_transform"] == "divide100":
        frame["y"] = frame["y"] / 100.0
    elif spec["response_transform"] != "identity":
        raise ValueError(f"Unsupported response_transform: {spec['response_transform']}")
    if not np.isfinite(frame["z"].to_numpy(dtype=float)).all():
        raise ValueError(f"Invalid dose coordinate in {paths['response']}")
    frame.attrs["unmapped_drug_rows"] = unmapped_drug_rows
    frame.attrs["unmapped_drug_ids"] = unmapped_drug_ids
    return frame


def _select_curves(frame, dataset, policy):
    """Apply legacy process_dataset()'s modal curve-length selection."""
    if policy not in {"legacy_modal", "all"}:
        raise ValueError(f"Unsupported curve_selection policy: {policy}")
    counts = frame.groupby(["drug", "cell"], sort=False)["z"].size()
    if counts.empty:
        raise ValueError("No dose-response curves before curve selection")
    modal_points = int(counts.value_counts().index[0])
    before_curves = len(counts)
    before_rows = len(frame)
    if policy == "legacy_modal":
        # The legacy NCI60 branch selected by unique-dose count while the
        # modal value itself came from raw row counts. Preserve that detail.
        dose_count = frame.groupby(["drug", "cell"], sort=False)["z"].transform(
            "nunique" if dataset == "NCI60" else "size")
        frame = frame.loc[dose_count.eq(modal_points)].copy()
        if frame.empty:
            raise ValueError(f"No {dataset} curves match legacy modal count {modal_points}")
    after_curves = frame.groupby(["drug", "cell"], sort=False).ngroups
    return frame, {
        "curve_selection": policy,
        "modal_dose_points": modal_points,
        "modal_value_basis": "rows",
        "modal_match_basis": "unique_doses" if dataset == "NCI60" else "rows",
        "curves_before_modal_filter": before_curves,
        "curves_after_modal_filter": after_curves,
        "curves_excluded_by_modal_filter": before_curves - after_curves,
        "response_rows_excluded_by_modal_filter": before_rows - len(frame),
    }


def _load_drugs(frame, spec, paths):
    from_cache = spec.get("feature_source", "generate") in {
        "graph_cache", "graph_cache_extend"}
    if spec["smiles_in_response"]:
        drugs = frame[["drug", "smiles"]].drop_duplicates().copy()
    else:
        drugs = pd.read_csv(paths["drugs"])
        drug_column = spec.get("drug_column", "drug")
        if not {drug_column, "smiles"}.issubset(drugs.columns):
            raise ValueError(
                f"Drug file lacks {drug_column}/smiles: {paths['drugs']}")
        drugs = drugs[[drug_column, "smiles"]].rename(
            columns={drug_column: "drug"}).copy()
    drugs["drug"] = drugs["drug"].astype(str)
    if drugs["smiles"].isna().any() and not from_cache:
        if (spec.get("feature_mismatch", "error") == "filter"
                and not spec["smiles_in_response"]):
            drugs = drugs.dropna(subset=["smiles"])
        else:
            raise ValueError("Drug SMILES contain missing values")
    # With prebuilt graphs, the legacy loader used the drug table only for
    # membership. Its SMILES strings were not parsed again.
    if not from_cache and (drugs.groupby("drug")["smiles"].nunique() > 1).any():
        raise ValueError("One drug ID maps to multiple SMILES")
    return dict(drugs.drop_duplicates("drug").itertuples(index=False, name=None))


def _records_from_tables(response, smiles, expression, spec, architecture, paths,
                         use_drug_topology=False):
    import torch

    drug_matched = response["drug"].isin(smiles)
    cell_matched = response["cell"].isin(expression)
    missing_drugs = response.loc[~drug_matched, "drug"].drop_duplicates().tolist()
    missing_cells = response.loc[~cell_matched, "cell"].drop_duplicates().tolist()
    missing_drug_rows = int((~drug_matched).sum())
    missing_cell_rows = int((~cell_matched).sum())
    unmatched_rows = int((~(drug_matched & cell_matched)).sum())
    policy = spec.get("feature_mismatch", "error")
    if policy not in {"error", "filter"}:
        raise ValueError(f"Unsupported feature_mismatch policy: {policy}")
    if missing_cells and spec["smiles_in_response"]:
        raise ValueError(f"External responses missing expression cache for cells={missing_cells[:5]}")
    if missing_drugs or missing_cells:
        if policy == "error":
            raise ValueError(f"Feature mismatch: drugs={missing_drugs[:5]}, cells={missing_cells[:5]}")
        # Legacy process_dataset() kept only response rows whose drug and cell
        # had features. Report every exclusion so this step remains auditable.
        response = response.loc[drug_matched & cell_matched]
        if response.empty:
            raise ValueError("No responses remain after matching drug and cell features")
    feature_matched_rows = len(response)
    used_drugs = response["drug"].drop_duplicates().tolist()
    feature_source = spec.get("feature_source", "generate")
    generated_drugs = []
    if feature_source in {"graph_cache", "graph_cache_extend"}:
        graphs = _load_graph_cache(paths["graphs"])
        cache_entries = len(graphs)
        fingerprints = (_load_fingerprint_cache(paths["fingerprints"], architecture.fingerprint_dim)
                        if use_drug_topology else {})
        if feature_source == "graph_cache_extend":
            import warnings
            from rdkit import rdBase
            from features import GraphCreator

            missing_graphs = [drug for drug in used_drugs if drug not in graphs]
            if missing_graphs:
                with rdBase.BlockLogs(), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    generated = GraphCreator(use_supernode=architecture.use_supernode)(
                        [smiles[drug] for drug in missing_graphs], missing_graphs)
                graphs.update(generated)
                generated_drugs = list(generated)
        if use_drug_topology:
            missing_fp = [drug for drug in used_drugs if drug in graphs and drug not in fingerprints]
            if missing_fp:
                from features import FingerprintFeaturizer

                fingerprints.update(FingerprintFeaturizer(
                    fingerprint=architecture.fingerprint_type,
                    R=architecture.morgan_radius,
                    fp_kwargs={"nBits": architecture.fingerprint_dim},
                )([smiles[drug] for drug in missing_fp], missing_fp))
            still_missing = [drug for drug in used_drugs if drug in graphs and drug not in fingerprints]
            if still_missing:
                raise ValueError(f"Topology fingerprint missing for drugs: {still_missing[:5]}")
    else:
        from features import FingerprintFeaturizer, GraphCreator

        smiles_list = [smiles[drug] for drug in used_drugs]
        graphs = GraphCreator(use_supernode=architecture.use_supernode)(smiles_list, used_drugs)
        fingerprints = FingerprintFeaturizer(
            fingerprint=architecture.fingerprint_type,
            R=architecture.morgan_radius,
            fp_kwargs={"nBits": architecture.fingerprint_dim},
        )(smiles_list, used_drugs)
        cache_entries = None
    # The legacy GNN loader retained drugs with graphs even if their optional
    # fingerprint could not be made. The current model consumes graph tensors.
    failed_drugs = [drug for drug in used_drugs if drug not in graphs]
    if use_drug_topology:
        missing_fp = [drug for drug in used_drugs if drug in graphs and drug not in fingerprints]
        if missing_fp:
            raise ValueError(f"Topology fingerprint missing for drugs: {missing_fp[:5]}")
    fingerprint_tensors = (
        {drug: torch.as_tensor(fp, dtype=torch.float32).flatten()
         for drug, fp in fingerprints.items()} if use_drug_topology else fingerprints)
    featurization_rows_excluded = 0
    if failed_drugs:
        if policy == "error":
            raise ValueError(f"Drug SMILES could not be featurized: {failed_drugs[:5]}")
        featurization_rows_excluded = int(response["drug"].isin(failed_drugs).sum())
        response = response.loc[~response["drug"].isin(failed_drugs)]
        if response.empty:
            raise ValueError("No responses remain after drug graph matching")
    records = []
    dose_counts = []
    missing_responses = 0
    duplicate_dose_rows = 0
    duplicate_dose_curves = 0
    duplicate_dose_examples = []
    for (drug, cell), group in response.groupby(["drug", "cell"], sort=False):
        repeated = int(group["z"].duplicated().sum())
        if repeated:
            duplicate_dose_rows += repeated
            duplicate_dose_curves += 1
            if len(duplicate_dose_examples) < 5:
                duplicate_dose_examples.append({"drug": drug, "cell": cell, "extra_rows": repeated})
            if spec["duplicate_dose"] == "median":
                group = group.groupby("z", sort=False, as_index=False)["y"].median()
            elif spec["duplicate_dose"] != "keep":
                raise ValueError(f"Duplicate doses for drug={drug}, cell={cell}")
        group = group.sort_values("z", kind="stable")
        dose = torch.tensor(group["z"].to_numpy(dtype=np.float32))
        y = torch.tensor(group["y"].to_numpy(dtype=np.float32))
        valid = torch.isfinite(y)
        if not torch.any(valid):
            raise ValueError(f"No valid response for drug={drug}, cell={cell}")
        missing_responses += int((~valid).sum())
        y = torch.where(valid, y, torch.zeros_like(y))
        if len(dose) != len(y):
            raise AssertionError("Dose/response alignment failed")
        records.append(CurveRecord(
            drug_id=drug, cell_id=cell, graph=graphs[drug],
            fingerprint=fingerprint_tensors.get(drug),
            expression=expression[cell], dose=dose, response=y, mask=valid,
        ))
        dose_counts.append(int(valid.sum()))
    if not records:
        raise ValueError("No valid dose-response curves")
    summary = {
        "curves": len(records), "drugs": len(set(r.drug_id for r in records)),
        "cells": len(set(r.cell_id for r in records)),
        "dose_points_distribution": dict(sorted(pd.Series(dose_counts).value_counts().to_dict().items())),
        "missing_response_points": missing_responses,
        "duplicate_dose_extra_rows": duplicate_dose_rows,
        "duplicate_dose_curves": duplicate_dose_curves,
        "duplicate_dose_examples": duplicate_dose_examples,
        "dose_min": float(response["z"].min()),
        "dose_max": float(response["z"].max()),
        "nonpositive_dose_points": int((response["z"] <= 0).sum()),
        "response_min": float(response["y"].min()),
        "response_max": float(response["y"].max()),
        "expression_dim": int(records[0].expression.numel()),
        "atom_dim": int(records[0].graph.x.shape[1]),
        "edge_dim": int(records[0].graph.edge_attr.shape[1]),
        "fingerprint_dim": (int(records[0].fingerprint.numel())
                            if records[0].fingerprint is not None else 0),
        "feature_source": feature_source,
        "graph_cache_entries": cache_entries,
        "graphs_generated_count": len(generated_drugs),
        "graphs_generated_drugs": generated_drugs[:20],
        "fingerprint_loaded": any(r.fingerprint is not None for r in records),
        "features_matched": True,
        "model_input_buildable": True,
        "response_rows": len(response),
        "feature_unmatched_rows_excluded": unmatched_rows,
        "feature_unmatched_drug_rows": missing_drug_rows,
        "feature_unmatched_cell_rows": missing_cell_rows,
        "feature_unmatched_drug_count": len(missing_drugs),
        "feature_unmatched_cell_count": len(missing_cells),
        "feature_unmatched_fraction_excluded": unmatched_rows / (feature_matched_rows + unmatched_rows),
        "feature_unmatched_drugs": missing_drugs[:20],
        "feature_unmatched_cells": missing_cells[:20],
        "featurization_rows_excluded": featurization_rows_excluded,
        "featurization_drug_count": len(failed_drugs),
        "featurization_drugs": failed_drugs[:20],
    }
    return records, summary


def load_dataset(cfg, dataset):
    paths = configured_paths(cfg, dataset)
    require_files(paths)
    spec = cfg["data"]["datasets"][dataset]
    raw_frame = pd.read_csv(paths["response"])
    raw_rows = len(raw_frame)
    frame = _prepare_response(raw_frame, spec, paths)
    del raw_frame
    unmapped_rows = frame.attrs["unmapped_drug_rows"]
    unmapped_ids = frame.attrs["unmapped_drug_ids"]
    rows_after_drug_map = len(frame)
    frame, selection_summary = _select_curves(
        frame, dataset, cfg["data"].get("curve_selection", "legacy_modal"))
    drugs = _load_drugs(frame, spec, paths)
    expression = _load_expression(paths["expression"], spec["expression_format"], paths.get("gene_list"))
    records, summary = _records_from_tables(
        frame, drugs, expression, spec, get_architecture(dataset), paths,
        use_drug_topology=cfg.get("model", {}).get("use_drug_topology", True))
    summary.update(selection_summary)
    summary["response_rows_after_drug_map"] = rows_after_drug_map
    summary["response_rows_after_modal_filter"] = len(frame)
    summary["response_rows_raw"] = raw_rows
    summary["unmapped_drug_rows_excluded"] = unmapped_rows
    summary["unmapped_drug_ids_excluded"] = unmapped_ids[:20]
    summary["unmapped_drug_fraction_excluded"] = (
        unmapped_rows / raw_rows)
    summary["server_verified_in_config"] = bool(spec.get("server_verified"))
    return DatasetBundle(dataset, records, paths, summary)


def collate_curves(records):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from torch_geometric.data import Batch

    return CurveBatch(
        graph=Batch.from_data_list([record.graph for record in records]),
        fingerprint=(torch.stack([record.fingerprint for record in records])
                     if all(record.fingerprint is not None for record in records) else None),
        expression=torch.stack([record.expression for record in records]),
        dose=pad_sequence([record.dose for record in records], batch_first=True, padding_value=1.0),
        response=pad_sequence([record.response for record in records], batch_first=True, padding_value=0.0),
        mask=pad_sequence([record.mask for record in records], batch_first=True, padding_value=False),
        drug_ids=[record.drug_id for record in records],
        cell_ids=[record.cell_id for record in records],
    )


def make_loader(records, indices, *, batch_size, shuffle, num_workers, drop_last):
    import torch

    subset = torch.utils.data.Subset(records, indices)
    if drop_last and len(subset) < batch_size:
        raise ValueError(f"Training fold has {len(subset)} curves, below batch_size={batch_size}")
    return torch.utils.data.DataLoader(
        subset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        drop_last=drop_last, collate_fn=collate_curves,
    )
