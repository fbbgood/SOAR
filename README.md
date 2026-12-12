# SOAR

Continuous drug-response modeling with **ABM + ACOT + ADSL**.

- **ABM:** molecular graph encoding with atom and motif context.
- **ACOT:** balanced optimal transport between physical atoms and latent cell slots.
- **ADSL:** concentration-dependent response modeling with adjacent log-dose slope supervision.

This repository contains the model implementation, training entry point, configuration and a checksum manifest for six processed pharmacological datasets. Full training data are distributed as GitHub Release assets, outside Git history. No pretrained checkpoints are included.

## Model overview

![SOAR model architecture](assets/soar_architecture.jpg)

**SOAR architecture.** (a) Overall drug, cell and dose modeling workflow. (b) Atom–cell slot optimal transport (ACOT). (c) Adaptive differential signature learning (ADSL) and training objectives.

## Installation

Use Python 3.9 or newer. Install a compatible PyTorch/PyTorch Geometric combination for your CPU or CUDA environment, then:

```bash
git clone https://github.com/fbbgood/SOAR.git
cd SOAR
python -m pip install -r requirements.txt
```

## Processed training data

SOAR supports exactly the six datasets supplied in `data/`: **GDSC1, GDSC2, PRISM, CCLE, NCI60 and CTRP25Q2**. The shared `data/_shared/` directory contains their required mapping files.

```bash
# Download all six datasets and the shared GDSC mapping.
python scripts/download_data.py

# Or download only selected datasets.
python scripts/download_data.py --dataset CCLE CTRP25Q2

# Check all released files against their SHA-256 hashes.
python scripts/check_data.py

# Optional: native data loading and a random-initialization CPU forward.
python scripts/check_data.py --dataset CCLE --forward
```

The optional forward check is an integrity/smoke check, not an accuracy benchmark. Full native loading, especially NCI60, requires substantially more memory than checksum checking. Downloading and extracting the Release assets manually into the repository root is also supported. See [data/README.md](data/README.md) for inputs, scales and provenance.

## Training

Run commands from the repository root. Data and output roots in `configs/soar.yaml` are relative paths and can be changed without modifying the model.

```bash
# Ten-fold drug-unseen training.
python train.py --dataset CCLE --cfg configs/soar.yaml --split fold --setting drug_unseen --cuda 0

# Ten-fold cell-unseen training.
python train.py --dataset GDSC2 --cfg configs/soar.yaml --split fold --setting cell_unseen --cuda 0

# NCI60 uses a separate 8:1:1 cold split.
python train.py --dataset NCI60 --cfg configs/soar.yaml --split cold --cuda 0
```

For the fold-based datasets, substitute `GDSC1`, `GDSC2`, `PRISM`, `CCLE` or `CTRP25Q2`. Use `python train.py --help` for additional options. Results and newly trained checkpoints are written to `results/` and `models/`, respectively.

## Implementation

| File | Purpose |
|---|---|
| `model.py` | Model assembly and forward pass |
| `encoder.py` | Cell expression, molecular graph and ABM encoders |
| `ACOT.py` | Atom-cell transport allocation and interaction readout |
| `ADSL.py` | Dose-response module and associated loss functions |
| `train.py` | Training and evaluation |
| `dataloader.py` | Input validation, feature loading and curve batches |
| `features.py` | Molecular graph and fingerprint construction |
| `config.py` | Dataset-specific architecture settings |
| `metrics.py` | MSE, PCC and normalized AUC MAE |
| `utils.py` | Configuration validation, splits and persistence |

## Reproducibility boundaries

The checked-in configuration contains the supplied training settings; it does not establish that all historical manuscript experiments used these exact settings. In particular, several datasets use the explicitly labeled `research_baseline` profile. This release does not contain the historical training weights or their saved split manifests. New training runs should be reported using their generated configuration, split and checkpoint records.

The publication preparation changes path portability and adds distribution/verification scripts; it does not change the neural network definitions or the supplied processed data. The missing shared GDSC mapping was obtained from the original ARCANet repository, with provenance recorded in the data manifest. Matching its identity to an unavailable historical training mapping is outside this release's validation scope.

