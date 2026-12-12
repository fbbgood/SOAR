"""SOAR architecture configurations for the seven supported datasets."""

from dataclasses import dataclass, replace


DATASETS = ("GDSC1", "GDSC2", "PRISM", "CCLE", "gCSI", "NCI60", "CTRP25Q2")


@dataclass(frozen=True)
class ArchitectureConfig:
    hidden_dim: int
    gat_layers: int
    gat_heads: int
    gat_initial_heads: int
    graph_transformer_layers: int
    graph_transformer_heads: int
    graph_transformer_residual: bool
    graph_transformer_dropout: float
    dropout_genes: float
    dropout_genes_hidden: float
    dropout_fusion: float
    dropout_fc: float
    dropout_nodes_attn: float
    fc_hidden: int
    fingerprint_dim: int
    fingerprint_type: str
    morgan_radius: int
    use_supernode: bool
    output_dim: int
    residual_mix: float
    activation: str
    fusion: str
    drug_encoder: str
    use_normalization: bool
    use_normalization_fc: bool
    use_normalization_fusion: bool
    transform_log_conc: bool
    linear_head: bool
    provenance: str


_GDSC1 = ArchitectureConfig(
    hidden_dim=624, gat_layers=8, gat_heads=4, gat_initial_heads=1,
    graph_transformer_layers=1, graph_transformer_heads=4,
    graph_transformer_residual=True, 
    graph_transformer_dropout=0.0, 
    dropout_genes=0.07, dropout_genes_hidden=0.0,
    dropout_fusion=0.01, dropout_fc=0.0,
    dropout_nodes_attn=0.0, fc_hidden=2048, fingerprint_dim=2048,
    fingerprint_type="morgan", morgan_radius=2, use_supernode=True,
    output_dim=1, residual_mix=0.5,
    activation="relu", fusion="hill", drug_encoder="gnn",
    use_normalization=True, use_normalization_fc=False,
    use_normalization_fusion=False, transform_log_conc=False,
    linear_head=False,
    provenance="GDSC1 Table 2 plus documented unpublished choices; effective depth from legacy code",
)


_NCI60 = replace(
    _GDSC1,
    hidden_dim=468, gat_layers=6, gat_heads=2,
    graph_transformer_heads=2, 
    dropout_genes=0.38,
    dropout_fusion=0.26, fc_hidden=1969,
    activation="tanh", use_normalization_fc=True,
    use_normalization_fusion=True, transform_log_conc=True,
    provenance="NCI60 Table 2 plus documented unpublished choices; effective depth from legacy code",
)


_RESEARCH_BASELINE = ArchitectureConfig(
    hidden_dim=256, gat_layers=9, gat_heads=4, gat_initial_heads=1,
    graph_transformer_layers=1, graph_transformer_heads=4,
    graph_transformer_residual=True, 
    graph_transformer_dropout=0.0, 
    dropout_genes=0.4, dropout_genes_hidden=0.0,
    dropout_fusion=0.1, dropout_fc=0.45,
    dropout_nodes_attn=0.2, fc_hidden=3898, fingerprint_dim=2048,
    fingerprint_type="morgan", morgan_radius=2, use_supernode=True,
    output_dim=1, residual_mix=0.5,
    activation="relu", fusion="hill", drug_encoder="gnn",
    use_normalization=True, use_normalization_fc=True,
    use_normalization_fusion=True, transform_log_conc=False,
    linear_head=False,
    provenance="new research baseline from legacy build_model defaults; heads corrected to four",
)


ARCHITECTURES = {
    "GDSC1": _GDSC1,
    "GDSC2": replace(_RESEARCH_BASELINE, provenance="GDSC2 research baseline, not a published optimum"),
    "PRISM": replace(_RESEARCH_BASELINE, provenance="PRISM research baseline, not a published optimum"),
    "CCLE": replace(_RESEARCH_BASELINE, provenance="CCLE research baseline, not a published optimum"),
    "gCSI": replace(_RESEARCH_BASELINE, provenance="gCSI research baseline, not a published optimum"),
    "NCI60": _NCI60,
    "CTRP25Q2": replace(_RESEARCH_BASELINE, provenance="CTRP25Q2 research baseline, not a published optimum"),
}


def get_architecture(dataset: str) -> ArchitectureConfig:
    if dataset not in ARCHITECTURES:
        raise ValueError(f"Unknown dataset {dataset!r}; choose from {DATASETS}")
    cfg = ARCHITECTURES[dataset]
    if cfg.hidden_dim % cfg.gat_heads or cfg.hidden_dim % cfg.graph_transformer_heads:
        raise ValueError(f"Attention heads do not divide hidden_dim for {dataset}")
    if cfg.graph_transformer_layers != 1:
        raise ValueError("The preserved SOAR implementation has one effective graph transformer layer")
    if cfg.output_dim != 1 or cfg.gat_initial_heads != 1:
        raise ValueError("The preserved SOAR implementation predicts one response with one initial GAT head")
    if cfg.fingerprint_type != "morgan" or cfg.fingerprint_dim != 2048 or cfg.morgan_radius != 2:
        raise ValueError("The preserved molecular fingerprint is Morgan radius 2 with 2048 bits")
    return cfg
