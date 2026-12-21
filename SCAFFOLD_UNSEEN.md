# Scaffold-unseen evaluation

This protocol evaluates how well SOAR predicts dose–response curves for drugs with scaffolds held out during training. It applies to GDSC1, GDSC2, PRISM, CCLE and CTRP25Q2.

## Train one dataset

Run from the repository root with the [processed inputs](data/README.md) in place.

```bash
python train.py --dataset CCLE --cfg configs/soar.yaml --split fold --setting scaffold-unseen --cuda 0
```

The command builds the scaffold split, checks each partition and trains all ten folds sequentially on the selected GPU. Both `scaffold-unseen` and `scaffold_unseen` use the output directory `scaffold_unseen`.

## Grouping and rotation

1. **Identify structures.** SOAR uses the drugs retained by its standard data loader. RDKit converts each drug's SMILES to a canonical isomeric SMILES for structure checks.
2. **Group drugs.** RDKit computes the Bemis–Murcko scaffold with `includeChirality=False`, retaining atom and bond types. Acyclic drugs share the key `ACYCLIC`. Each group includes every retained cell line and dose for its drugs.
3. **Balance curves.** Groups are assigned in descending order of curve count to a fold with the smallest current count. The configured seed (3558 by default) resolves ties.
4. **Rotate partitions.** Fold 1 is tested with fold 2 used for validation and folds 3–10 used for training. Each subsequent rotation advances both held-out folds by one. Fold 10 uses fold 1 for validation. Each drug appears in eight training sets, one validation set and one test set.
5. **Check coverage.** The audit verifies complete curve coverage and pairwise disjoint drug IDs, canonical structures and scaffolds. Training requires valid structure mappings, at least ten scaffold groups and test fold sizes between 50% and 150% of the target curve count (one tenth of the dataset).

The 8/1/1 allocation refers to fold counts. Actual curve counts depend on scaffold group sizes. In each rotation the model uses a fresh initialization. Validation runs after each epoch. SOAR reloads the final epoch's weights and evaluates the test set once.

## Output files

The CCLE example writes results to `results/CCLE/scaffold_unseen/<run_id>/` and checkpoints to `models/CCLE/scaffold_unseen/<run_id>/`.

| File | Contents |
|---|---|
| `config.json`, `cohort.json`, `experiment.json` | Configuration, input hashes, RDKit version and run settings |
| `scaffold_mapping.csv` | Drug IDs, original and canonical SMILES, scaffold keys and curve counts |
| `scaffold_split_manifest.csv` | Training, validation or test assignment for each drug in each rotation |
| `scaffold_split_audit.json` | Partition sizes, coverage and overlap counts |
| `scaffold_similarity_analysis.csv` | Each test drug's closest training drug by Tanimoto similarity using 2,048-bit Morgan fingerprints of radius 2 |
| `10fold_training_history.csv` | Training loss and validation metrics per epoch |
| `10fold_validation_metrics.csv` | Final validation metrics per fold |
| `10fold_final_metrics.csv` | Test metrics, curve and point counts, and checkpoint paths per fold |
| `final_results.csv` | Mean and sample standard deviation across the ten test folds |

MSE and PCC pool valid dose points within each test fold. For AUC_MAE, SOAR integrates each curve over its observed linear concentration range, divides the area by the concentration span and averages absolute differences between predicted and observed normalized areas.

## Optional batch workflow

The standalone runner can reuse a saved split and assign whole folds to GPU workers. With all five datasets in place, choose a fresh run directory for preparation and use the same path for training.

```bash
python -m scaffold_unseen prepare --run-dir results/scaffold_unseen/batch_01
python run_scaffold.py --run-dir results/scaffold_unseen/batch_01 --gpus 0 1
```

The batch runner verifies the prepared split and input hashes, runs a one-epoch check and trains the formal folds. Its reports use completed formal folds. The optional comparison uses the [drug-unseen reference means](scaffold_unseen/soar_table1_drug_unseen.csv) or a user-supplied `--drug-results` table. Interpret this comparison in light of both the grouping rule and the number of training folds.

## Protocol tests

```bash
python -m unittest -v scaffold_unseen.test_protocol scaffold_unseen.test_train_cli
```
