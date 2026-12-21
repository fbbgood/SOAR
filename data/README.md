# Processed training data

The [SOAR v1.0.0 release](https://github.com/fbbgood/SOAR/releases/tag/v1.0.0) provides input tables and feature caches for six datasets. Run these commands from the repository root to download the files into `data/` and check their SHA-256 hashes against [manifest.json](manifest.json).

```bash
python scripts/download_data.py
python scripts/check_data.py
```

Use `--dataset CCLE` with either command to select one dataset. The download script also retrieves the shared GDSC mapping.

## Inputs

Each response table identifies the drug (`drug`), cell line (`cell`), concentration (`z`) and response (`y`). The loader groups measurements by drug and cell line, selects curves by the configured dose count and matches them to molecular graphs, fingerprints and cell expression vectors.

| Dataset | Response table | Source of SMILES |
|---|---|---|
| GDSC1, GDSC2 | `inhibitions_processed.csv` | `drugs_processed.csv` with `_shared/gdscidtoname.csv` for ID mapping |
| PRISM, CTRP25Q2 | `processed_data.csv` | `drugs_processed.csv` |
| CCLE | `processed_data.csv` | `smiles` column in the response table |
| NCI60 | `processed/inhibition_processed.csv` | `processed/drugs_processed.csv` |

The `features/` directory for each dataset contains `expression.pt`, `graphs.pt` and `fingerprints.pt`. [configs/soar.yaml](../configs/soar.yaml) specifies file paths, dose handling and response transformations. [validation.json](validation.json) records data integrity checks, curve counts and CPU forward passes with randomly initialized weights.

## Concentrations and responses

| Dataset | Stored concentration | Stored response | Transformation during loading |
|---|---|---|---|
| GDSC1, GDSC2 | µM | Background- and control-normalized log1p assay signal | Identity |
| PRISM | µM | Collapsed log2 fold change | Identity |
| CCLE | µM | `log2((100 + A) / 100)`, where `A` is the original `Activity Data (median)` | Identity |
| CTRP25Q2 | µM | Collapsed DMSO-normalized log2 viability from `bsub_value_log2` | Identity |
| NCI60 | Log10 molar concentration | Percentage growth | Concentration in M via `10**z`, response via `y/100` |

All 10,376 CCLE curves matched the original concentration and inverse-transformed response vectors. For CTRP25Q2, 3,432,435 of 3,437,696 response values matched same-condition means of the original well-level log2 signals within a tolerance of 1e-10. The processed table supplies all training values, including the 5,261 values that differed from those means.

## Sources

- [GDSC drug sensitivity data](https://www.cancerrxgene.org/downloads)
- [PRISM Repurposing](https://depmap.org/repurposing/)
- [CCLE pharmacological profiling table](https://data.broadinstitute.org/ccle_legacy_data/pharmacological_profiling/CCLE_NP24.2009_Drug_data_2015.02.24.csv)
- [CTRPv2 source archive for CTRP25Q2](https://d1hp0ufb0xxisr.cloudfront.net/CTD2/Broad/CTRPv2.0_2015_ctd2_ExpandedDataset.zip)
- [NCI-60 human tumor cell lines screen](https://dtp.cancer.gov/discovery_development/nci-60/)
- [GDSC ID-to-name mapping from ARCANet](https://raw.githubusercontent.com/alonsocampana/ARCANet/main/data/gdscidtoname.csv)
