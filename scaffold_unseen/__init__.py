"""Independent Bemis–Murcko evaluation for SOAR."""

DATASETS = ("GDSC1", "GDSC2", "PRISM", "CCLE", "CTRP25Q2")
SETTING = "scaffold_unseen"
PARTS = ("train", "valid", "test")
METRICS = ("MSE", "PCC", "AUC_MAE")
