"""Scaffold protocol tests using temporary fixtures."""

import math
from pathlib import Path
import statistics
import tempfile
import unittest

from .cohort import digest, read_table, structure, write_json, write_table
from .report import comparison, reference_metrics, summarize
from .split import FOLDS, allocate, manifest, verify
from .runner import checked_config, indices
from run_scaffold import schedule, worker
from unittest.mock import patch
import os
from types import SimpleNamespace


def fixtures():
    rows = [
        dict(
            dataset="CCLE",
            drug_id=str(i),
            canonical_smiles=f"structure{i}",
            scaffold_id=str(i),
            curves=10,
            points=80,
            valid_points=80,
        )
        for i in range(20)
    ]
    rows.append(dict(rows[0], drug_id="alias", canonical_smiles="another_structure"))
    return rows


class ScaffoldTest(unittest.TestCase):
    def test_structure(self):
        self.assertEqual(structure("X", ["C1"])["validity_status"], "invalid_smiles")
        self.assertEqual(structure("X", [])["validity_status"], "missing")
        self.assertEqual(structure("X", ["CC", "CN"])["validity_status"], "conflicting_smiles")
        self.assertEqual(structure("X", ["CCO", "OCC"])["scaffold_id"], "ACYCLIC")
        self.assertEqual(structure("X", ["CCC"])["scaffold_id"], "ACYCLIC")

        def core(s):
            return structure("X", [s])["scaffold_id"]

        self.assertEqual(core("Clc1ccccc1"), core("Cc1ccccc1"))
        self.assertNotEqual(core("c1ccccc1"), core("c1ccncc1"))
        self.assertEqual(core("C1CC[C@H](C)CC1"), core("C1CC[C@@H](C)CC1"))

    def test_rotation_and_curve_indices(self):
        rows = fixtures()
        m = list(manifest(rows, 3558))
        self.assertEqual(m, list(manifest(rows[::-1], 3558)))
        folds, roles = verify(rows, m)
        self.assertEqual(len(folds), 10)
        for f in FOLDS:
            self.assertEqual(roles[f]["0"], roles[f]["alias"])
            curves = [SimpleNamespace(drug_id=row["drug_id"]) for row in rows for _ in range(3)]
            groups = indices(curves, roles[f])
            self.assertEqual(sorted(sum(groups.values(), [])), list(range(len(curves))))
            for p, idx in groups.items():
                self.assertTrue(all(roles[f][curves[i].drug_id] == p for i in idx))
        for row in rows:
            r = [roles[f][row["drug_id"]] for f in FOLDS]
            self.assertEqual((r.count("train"), r.count("valid"), r.count("test")), (8, 1, 1))

    def test_corrupt_manifests(self):
        rows = fixtures()
        m = list(manifest(rows, 3558))
        with self.assertRaises(ValueError):
            verify(rows, m[1:])
        with self.assertRaises(ValueError):
            verify(rows, m + [m[0]])
        alias = next(r for r in m if r["drug_id"] == "alias" and r["partition"] == "test")
        alias["partition"] = "train"
        with self.assertRaisesRegex(ValueError, "scaffold_id leaks"):
            verify(rows, m)
        m = list(manifest(rows, 3558))
        a, b = (next(r["drug_id"] for r in m if r["partition"] == p) for p in ("test", "train"))
        for row in rows:
            if row["drug_id"] in (a, b):
                row["canonical_smiles"] = "same"
        with self.assertRaisesRegex(ValueError, "canonical_smiles leaks"):
            verify(rows, m)

    def test_invalid_and_imbalanced(self):
        rows = fixtures()
        with self.assertRaises(ValueError):
            allocate(rows[:9], 0)
        rows[1]["curves"] = 10000
        self.assertTrue(any(r["severe_imbalance"] for r in verify(rows, manifest(rows, 3558))[0]))
        rows[2]["scaffold_id"] = ""
        with self.assertRaises(ValueError):
            allocate(rows, 3558)

    def test_degradation(self):
        self.assertAlmostEqual(comparison("MSE", 2, 2.4)[0], 20)
        self.assertAlmostEqual(comparison("PCC", 0.6, 0.3)[0], 50)
        self.assertAlmostEqual(comparison("AUC_MAE", 2, 1.4)[0], -30)
        self.assertIsNone(comparison("PCC", 0, 0.2)[0])

    def test_queues(self):
        names = ["GDSC1", "GDSC2", "PRISM", "CCLE", "CTRP25Q2"]
        for count in range(1, 7):
            queues = schedule(names, list(range(count)))
            self.assertCountEqual(sum(queues.values(), []), names)
            self.assertNotIn("NCI60", sum(queues.values(), []))

    def test_gpu_worker_uses_visible_indices(self):
        args = SimpleNamespace(data_root=Path("original data"), workers=0, drug_results=None)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES="2,3"),
            patch("run_scaffold.subprocess.call", return_value=0) as process,
        ):
            root = Path(tmp)
            worker("train", root, 1, ["GDSC2", "CCLE"], args, root)
            cmd = process.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--device") + 1], "cuda:0")
            self.assertEqual(cmd[cmd.index("--datasets") + 1 :], ["GDSC2", "CCLE"])
            self.assertEqual(process.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "3")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "2,3")
            worker("smoke", root, 0, ["CCLE"], args, root)
            cmd = process.call_args.args[0]
            self.assertIn("smoke", cmd)
            self.assertNotIn("train", cmd)
            self.assertEqual(process.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "2")

    def test_reports_only_use_complete_formal_folds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "config.json", {"training": {"epochs": 100}})
            cfg_sha = digest(root / "config.json")
            folds = verify(fixtures(), manifest(fixtures(), 3558))[0]
            info = dict(
                manifest_sha256="test", seed=3558, folds=folds, totals={}, test_to_training_similarity={}
            )
            write_json(
                root / "scaffold_split_audit.json",
                dict(
                    setting="scaffold_unseen",
                    passed=True,
                    config_sha256=cfg_sha,
                    datasets=dict(CCLE=info),
                ),
            )
            ref = root / "ref" / "CCLE" / "10fold_final_metrics.csv"
            ref.parent.mkdir(parents=True)
            cols = ("fold", "MSE", "PCC", "AUC_MAE")
            values = [dict(fold=f, MSE=1, PCC=0.5, AUC_MAE=2) for f in FOLDS]
            write_table(ref, cols, values)
            write_table(
                root / "bad.csv", ("dataset", *cols), [dict(dataset="CCLE", **r) for r in values[:-1]]
            )
            with self.assertRaises(ValueError):
                reference_metrics(root / "bad.csv")
            (root / "smoke").mkdir()
            write_json(root / "smoke" / "complete.json", {"mode": "smoke"})
            for f in FOLDS:
                file = root / "formal" / "CCLE" / f"fold_{f:02d}" / "complete.json"
                file.parent.mkdir(parents=True)
                counts = folds[f - 1]["partitions"]["test"]
                write_json(
                    file,
                    dict(
                        model="SOAR",
                        setting="scaffold_unseen",
                        dataset="CCLE",
                        mode="formal",
                        config_sha256=cfg_sha,
                        manifest_sha256="test",
                        fold_id=f,
                        epochs=100,
                        seed=3557 + f,
                        n_points=counts["valid_points"],
                        n_curves=counts["curves"],
                        MSE=f,
                        PCC=0.25,
                        AUC_MAE=1,
                    ),
                )
                if f == 9:
                    report = summarize(root, root / "ref")
                    rows = read_table(report / "scaffold_unseen_summary.csv")
                    self.assertTrue(
                        all(
                            r["status"] == "pending" and r["mean"] == "" and r["n_folds"] == "9"
                            for r in rows
                        )
                    )
            report = summarize(root, root / "ref")
            rows = read_table(report / "scaffold_unseen_summary.csv")
            self.assertTrue(math.isclose(float(rows[0]["std"]), statistics.stdev(FOLDS)))
            self.assertEqual(len(read_table(report / "scaffold_unseen_fold_results.csv")), 10)
            changes = read_table(report / "scaffold_vs_drug_unseen_comparison.csv")
            self.assertEqual([float(r["relative_degradation_pct"]) for r in changes], [450, 50, -50])
            (root / "config.json").write_text("{}", encoding="utf8")
            with self.assertRaises(ValueError):
                checked_config(root)


if __name__ == "__main__":
    unittest.main()
