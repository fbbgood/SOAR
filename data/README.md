# Processed training data

Download the assets from [SOAR v1.0.0](https://github.com/fbbgood/SOAR/releases/tag/v1.0.0) with `python scripts/download_data.py`. Archives contain paths rooted at `data/`; extract them from the repository root. `manifest.json` records archive and per-file SHA-256 hashes. The shared archive is required for GDSC1/GDSC2.

## Required inputs

Each dataset supplies a concentration-response table with `drug`, `cell`, `z` and `y`, plus the configured expression, molecular graph and fingerprint caches. CCLE embeds SMILES in its response table. Other included datasets also supply their processed drug/SMILES table. GDSC uses the shared drug ID-to-name mapping. A PaccMann gene list is included where supplied.

The release excludes unused duplicate expression CSV files. Their original local copies are preserved; training uses the supplied `features/expression.pt` caches. Graph cache membership, feature intersection, modal curve-length selection and dose/response transforms follow `dataloader.py` and the dataset configuration. The published response table is the source pool, not an assertion that every row is in each training fold.

## Concentrations and responses

| Dataset | Stored dose `z` | Stored response `y` | Loader transform |
|---|---|---|---|
| GDSC1 / GDSC2 | Concentration in micromolar units | Background/control-normalized log1p assay signals from the supplied preprocessing | Identity |
| PRISM | Concentration in micromolar units | Collapsed log2 fold-change response | Identity |
| CCLE | Concentration in micromolar units | `log2((100 + A) / 100)`, where `A` is the original `Activity Data (median)` | Identity |
| CTRP25Q2 | Concentration in micromolar units | Collapsed DMSO-normalized log2 viability signals corresponding to the original `bsub_value_log2` | Identity |
| NCI60 | Log10 molar concentration | Percentage growth | Dose `10**z`; response `y/100` |

CTRP response-scale verification matched 3,432,435 of 3,437,696 supplied values exactly to unfiltered same-condition means of original well-level log2 signals (tolerance 1e-10). The precise historical QC/pooling steps for the remaining 5,261 values were not reconstructed; do not describe the entire table as an unfiltered mean of every original well. CCLE's complete dose and inverse-response vectors matched all 10,376 curves against the original source table.

## Sources

- GDSC: https://www.cancerrxgene.org/downloads
- PRISM: https://depmap.org/repurposing/
- CCLE original pharmacological table: https://data.broadinstitute.org/ccle_legacy_data/pharmacological_profiling/CCLE_NP24.2009_Drug_data_2015.02.24.csv
- CTRPv2 source archive: https://d1hp0ufb0xxisr.cloudfront.net/CTD2/Broad/CTRPv2.0_2015_ctd2_ExpandedDataset.zip
- NCI60: https://dtp.cancer.gov/discovery_development/nci-60/
- GDSC mapping retrieved for this release: https://raw.githubusercontent.com/alonsocampana/ARCANet/main/data/gdscidtoname.csv

The local identifier `CTRP25Q2` is retained from the supplied project; it is not an assertion of newly performed CTRP assays in 2025. Upstream preprocessing scripts and historical checkpoint/split manifests were not supplied with this project. Original source attribution and release-file hashes should be retained when redistributing these processed inputs.
