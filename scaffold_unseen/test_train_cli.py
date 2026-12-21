"""Test the training entry point on CPU with small in-memory fixtures."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch_geometric.data import Data

import train
from dataloader import CurveRecord, DatasetBundle
from .cohort import read_json, read_table
from . import METRICS

CFG = Path(train.__file__).resolve().parent / "configs" / "soar.yaml"


class Probe(torch.nn.Module):
    """Record drug IDs for every forward pass on each model instance."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.1))
        self.fitted = []
        self.evaluated = []

    def forward(self, batch):
        (self.fitted if self.training else self.evaluated).extend(batch.drug_ids)
        return self.scale * batch.dose


class TrainingTests(unittest.TestCase):
    def test_cli_settings(self):
        args = ["--cfg", str(CFG), "--cuda", "0", "--dataset", "CCLE", "--split", "fold"]
        for name in ("drug_unseen", "cell_unseen", "scaffold-unseen", "scaffold_unseen"):
            with (
                self.subTest(name=name),
                tempfile.TemporaryDirectory() as tmp,
                contextlib.ExitStack() as ctx,
            ):
                ctx.enter_context(patch.object(torch.cuda, "is_available", return_value=True))
                ctx.enter_context(patch.object(torch.cuda, "device_count", return_value=1))
                ctx.enter_context(patch.object(train, "load_dataset"))
                run = ctx.enter_context(
                    patch.object(train, "run_cross_validation", return_value=(Path(tmp), []))
                )
                train.main(args + ["--setting", name])
                expected = name.replace("-", "_")
                self.assertEqual(run.call_args.args[2], expected)
                self.assertEqual(read_json(Path(tmp) / "experiment.json")["setting"], expected)

    def test_incompatible_options(self):
        for dataset, split, extra in [
            ("CCLE", "fold", []),
            ("NCI60", "fold", ["--setting", "scaffold-unseen"]),
            ("NCI60", "cold", ["--setting", "scaffold_unseen"]),
            ("CCLE", "cold", []),
        ]:
            with (
                self.subTest(dataset=dataset, split=split),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as exc,
            ):
                train.main(
                    ["--cfg", str(CFG), "--cuda", "0", "--dataset", dataset, "--split", split]
                    + extra
                )
            self.assertEqual(exc.exception.code, 2)

    def test_existing_folds(self):
        records = [SimpleNamespace(drug_id=d, cell_id=c) for d in range(10) for c in range(10)]
        for mode, key in [("drug_unseen", "drug_id"), ("cell_unseen", "cell_id")]:
            folds = train.make_folds(records, mode)
            self.assertEqual(len(folds), 10)
            self.assertCountEqual([i for _, test in folds for i in test], range(100))
            for fit, test in folds:
                self.assertEqual((len(fit), len(test)), (90, 10))
                self.assertTrue(
                    {getattr(records[i], key) for i in fit}.isdisjoint(
                        getattr(records[i], key) for i in test
                    )
                )
        with self.assertRaises(ValueError):
            train.make_folds(records, "scaffold_unseen")

    def test_scaffold_test_only_after_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = train.load_config(CFG)
            cfg["data"]["data_root"] = tmp
            cfg["training"].update(epochs=2, batch_size=8, num_workers=0, amp=False)
            cfg["output"].update(
                results_root=str(root / "results"), models_root=str(root / "models")
            )
            # Ten distinct rings, each shared by two different compounds.
            smiles = [x + "C1" + "C" * n + "1" for n in range(2, 12) for x in ("Cl", "Br")]
            path = root / "processed_data.csv"
            path.write_text("drug,smiles\n" + "".join(f"d{i},{s}\n" for i, s in enumerate(smiles)))
            records = [
                CurveRecord(
                    f"d{i}",
                    "cell",
                    Data(x=torch.ones(1, 1)),
                    None,
                    torch.ones(2),
                    torch.tensor([0.1, 1.0, 10.0]),
                    torch.tensor([0.8, 0.6, 0.2]),
                    torch.ones(3, dtype=torch.bool),
                )
                for i in range(len(smiles))
            ]
            bundle = DatasetBundle("CCLE", records, {"response": path}, {"curves": 20, "drugs": 20})
            models = [Probe() for _ in range(20)]
            with patch.object(train, "build_model", side_effect=models) as build:
                folder, results = train.run_cross_validation(
                    cfg, bundle, "scaffold-unseen", torch.device("cpu"), progress=False
                )
                self.assertEqual(build.call_count, 20)
            self.assertEqual(len(results), 10)
            manifest = read_table(folder / "scaffold_split_manifest.csv")
            valid = read_table(folder / "10fold_validation_metrics.csv")
            history = read_table(folder / "10fold_training_history.csv")
            self.assertEqual((len(valid), len(history)), (10, 20))
            for i, result in enumerate(results):
                rows = [r for r in manifest if int(r["fold_id"]) == i + 1]
                groups = {
                    p: [r["drug_id"] for r in rows if r["partition"] == p]
                    for p in ("train", "valid", "test")
                }
                fitted, restored = models[2 * i : 2 * i + 2]
                self.assertCountEqual(fitted.fitted, groups["train"] * 2)
                self.assertCountEqual(fitted.evaluated, groups["valid"] * 2)
                self.assertFalse(restored.fitted)
                self.assertCountEqual(restored.evaluated, groups["test"])
                self.assertTrue(torch.equal(fitted.scale, restored.scale))
                self.assertTrue(Path(result["model_path"]).is_file())
                self.assertEqual((result["n_curves"], result["n_points"]), (2, 6))
                for metric in METRICS:
                    self.assertEqual(history[2 * i + 1][metric], valid[i][metric])
