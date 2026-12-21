# 🔍 SOAR

SOAR predicts continuous dose–response curves from a drug’s molecular structure, a cell line’s baseline gene expression and a set of query concentrations.

## Model overview

![SOAR architecture showing the ABM encoder, atom–cell slot optimal transport and dose-conditioned response prediction](assets/soar_architecture.png)

- **a · Atom–bond–motif encoder (ABM)** combines atom, bond and motif information to represent the drug.
- **b · Atom–cell slot optimal transport (ACOT)** matches drug atoms to latent cell slots and summarizes their interactions in a drug–cell representation.
- **c · Adaptive differential signature learning (ADSL)** conditions this representation on each query dose. A shared decoder predicts the response at each concentration.

## ⚙️ Installation

Use Python 3.9 or later with compatible builds of PyTorch and PyTorch Geometric for your CUDA environment.

```bash
git clone https://github.com/fbbgood/SOAR.git
cd SOAR
python -m pip install -r requirements.txt
```

## 📦 Processed training data

The [SOAR data release](https://github.com/fbbgood/SOAR/releases/tag/v1.0.0) provides **GDSC1, GDSC2, PRISM, CCLE, CTRP25Q2 and NCI60**. The [data guide](data/README.md) describes the input files, concentration units, response scales and sources.

To run the CCLE examples, download and verify CCLE from the repository root.

```bash
python scripts/download_data.py --dataset CCLE
python scripts/check_data.py --dataset CCLE --forward
```

To download and verify all six datasets, run the following commands.

```bash
python scripts/download_data.py
python scripts/check_data.py
```

## 🚀 Training

Select the GPU with `--cuda`. Set data paths, training parameters and output directories in [configs/soar.yaml](configs/soar.yaml).

### Ten-fold cross-validation

GDSC1, GDSC2, PRISM, CCLE and CTRP25Q2 support three settings.

| Setting | Grouping unit | Training folds | Validation folds | Test folds |
|---|---|---:|---:|---:|
| `drug_unseen` | Drug ID | 9 | — | 1 |
| `cell_unseen` | Cell line ID | 9 | — | 1 |
| `scaffold-unseen` | Bemis–Murcko scaffold | 8 | 1 | 1 |

```bash
# Drug-unseen
python train.py --dataset CCLE --cfg configs/soar.yaml --split fold --setting drug_unseen --cuda 0

# Cell-unseen
python train.py --dataset CCLE --cfg configs/soar.yaml --split fold --setting cell_unseen --cuda 0

# Scaffold-unseen
python train.py --dataset CCLE --cfg configs/soar.yaml --split fold --setting scaffold-unseen --cuda 0
```

**Scaffold-unseen split.** RDKit extracts Bemis–Murcko scaffolds while retaining atom and bond types and ignoring chirality. All drugs sharing a scaffold stay in the same fold, and all acyclic drugs form one group. SOAR assigns intact groups to ten folds to balance the number of drug–cell curves. The default seed is 3558.

Each fold serves once as the test set. The next fold in cyclic order serves as the validation set, and the remaining eight folds form the training set. SOAR checks that drug IDs, canonical structures and scaffolds are disjoint across the three sets. It evaluates validation curves after each epoch, reloads the final checkpoint and evaluates test curves once per fold.

The CLI accepts both `scaffold-unseen` and `scaffold_unseen`. See the [scaffold protocol](SCAFFOLD_UNSEEN.md) for the split manifest, overlap checks and per-fold outputs.

### NCI60 cold split

NCI60 uses a single drug-level split targeting 80% of curves for training, 10% for validation and 10% for testing.

```bash
python train.py --dataset NCI60 --cfg configs/soar.yaml --split cold --cuda 0
```

### Results

SOAR saves metrics under `results/<dataset>/<setting>/<run_id>/` and checkpoints under `models/<dataset>/<setting>/<run_id>/`. For the CCLE scaffold example, `results/CCLE/scaffold_unseen/<run_id>/final_results.csv` reports the mean and sample standard deviation of MSE, Pearson correlation (PCC) and normalized area-under-the-curve mean absolute error (AUC_MAE) across the ten test folds.

## Implementation

| File | Purpose |
|---|---|
| [model.py](model.py) | SOAR model and forward pass |
| [encoder.py](encoder.py) | Cell expression and molecular graph encoders |
| [ACOT.py](ACOT.py) | Atom–slot transport and interaction readout |
| [ADSL.py](ADSL.py) | Dose-conditioned signatures and training losses |
| [train.py](train.py) | Training and evaluation |
| [scaffold_unseen/](scaffold_unseen/) | Scaffold grouping, split checks and reporting |
| [dataloader.py](dataloader.py) | Input validation and curve batches |
| [features.py](features.py) | Molecular graphs and fingerprints |
| [config.py](config.py) | Dataset-specific architecture settings |
| [metrics.py](metrics.py) | MSE, PCC and AUC_MAE |
| [utils.py](utils.py) | Configuration, splits and checkpoints |

## ❤️ Acknowledgements and contact

We thank the editors and reviewers for their time and careful consideration of our work. If you have any questions, encounter issues, or would like further information, please feel free to contact the authors or [open an issue](https://github.com/fbbgood/SOAR/issues) in this repository.
