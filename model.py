"""SOAR: the fixed ABM -> ACOT -> ADSL model and its complete forward pass.

Expression -> MLPEncoder -> cell embedding --+
                                            +-> ACOT -> normalization -> ADSL -> head -> response
Molecule -> GATRes -> ABM -> atom embeddings -+                             ^
Dose --------------------------------------------------------------------+

The head applies residual FC, optional LayerNorm and linear readout.
Registered layer names match the previous ABM + transport SOAR checkpoints.
"""

import torch
from torch import nn
from encoder import MLPEncoder, GATRes, ABMEncoder
from ADSL import ADSL
from ACOT import ACOT


class SOAR(nn.Module):
    def __init__(self, architecture, expression_dim, atom_dim, edge_dim, *, abm_config=None):
        super().__init__()
        if architecture.drug_encoder != "gnn" or architecture.fusion != "hill":
            raise ValueError("SOAR requires the GNN/ADSL path")
        if architecture.graph_transformer_layers != 1:
            raise ValueError("SOAR uses one effective graph transformer layer")
        hidden = architecture.hidden_dim
        self.architecture = architecture

        # 1. Expression and molecular encoders; ABM is always present.
        self.cell_encoder = MLPEncoder(
            expression_dim, hidden, architecture.dropout_genes,
            architecture.dropout_genes_hidden)
        self.drug_encoder = GATRes(
            atom_dim, edge_dim, hidden, architecture.gat_layers,
            architecture.gat_heads, architecture.gat_initial_heads,
            architecture.graph_transformer_heads,
            architecture.graph_transformer_dropout,
            architecture.graph_transformer_residual,
            architecture.residual_mix,
        )
        self.drug_abm = ABMEncoder(atom_dim, edge_dim, hidden, **dict(abm_config or {}))

        # 2. Adaptive differential signature learning and response head.
        self.fusion_module = ADSL(
            hidden, architecture.dropout_fusion,
            architecture.use_normalization_fusion,
            architecture.residual_mix,
        )
        self.norm = nn.BatchNorm1d(hidden, eps=1e-05)
        self.norm2 = nn.LayerNorm(hidden)
        activation = {"relu": nn.ReLU, "tanh": nn.Tanh,
                      "sigmoid": nn.Sigmoid}[architecture.activation]
        self.fc = (nn.Identity() if architecture.linear_head else nn.Sequential(
            nn.Linear(hidden, architecture.fc_hidden), nn.ReLU(),
            nn.Dropout1d(architecture.dropout_fc),
            nn.Linear(architecture.fc_hidden, hidden), activation(),
        ))
        self.lin = nn.Linear(hidden, architecture.output_dim)

        # 3. Atom-cell slot optimal transport is the only fusion component.
        with torch.random.fork_rng(devices=[]):
            self.drug_cell_transport = ACOT(hidden, use_supernode=architecture.use_supernode)

    def forward(self, batch):
        graph = batch.graph
        genexp = self.cell_encoder(batch.expression)
        nodes = self.drug_encoder(
            graph.x, graph.edge_index, graph.edge_attr, graph.batch)
        nodes = self.drug_abm(graph, nodes, batch.drug_ids)
        features = self.drug_cell_transport(nodes, genexp, graph)
        if self.architecture.use_normalization:
            features = self.norm(features)

        dose = batch.dose
        if self.architecture.transform_log_conc:
            if torch.any(dose[batch.mask] <= 0):
                raise ValueError("Log-dose model requires positive valid doses")
            dose = torch.log(dose)
        features = self.fusion_module(features, dose)
        mix = self.architecture.residual_mix
        features = mix * self.fc(features) + (1 - mix) * features
        if self.architecture.use_normalization_fc:
            features = self.norm2(features)
        return self.lin(features).squeeze(-1)


def build_model(architecture, sample_batch, *, abm_config=None):
    return SOAR(
        architecture,
        expression_dim=sample_batch.expression.shape[-1],
        atom_dim=sample_batch.graph.x.shape[-1],
        edge_dim=sample_batch.graph.edge_attr.shape[-1],
        abm_config=abm_config,
    )
