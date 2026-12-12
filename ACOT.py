"""Atom–Cell Slot Optimal Transport Fusion (ACOT).

Cell-slot allocation, atom/slot projection, balanced Sinkhorn coupling,
centered interactions and readout for the fixed SOAR model."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import to_dense_batch


# Atom-cell slots, balanced coupling and interaction readout
# ----------------------------------------------------------------------
class ACOT(nn.Module):
    """Read independent features and centered atom–cell interactions together.

    Each batch item has its own coupling. The only inputs are encoded atoms,
    graph structure and the cell expression embedding for that item.
    """

    def __init__(self, hidden_dim, *, use_supernode=True,
                 num_cell_slots=4, interaction_dim=32, sinkhorn_iterations=12,
                 temperature=0.35):
        super().__init__()
        if min(hidden_dim, num_cell_slots, interaction_dim, sinkhorn_iterations) < 1:
            raise ValueError("Transport fusion dimensions and iteration count must be positive")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Transport fusion temperature must be finite and positive")
        self.use_supernode = use_supernode
        self.num_cell_slots = num_cell_slots
        self.interaction_dim = interaction_dim
        self.sinkhorn_iterations = sinkhorn_iterations
        self.temperature = temperature

        self.slot_logits = nn.Parameter(torch.zeros(num_cell_slots, hidden_dim))
        channels = torch.arange(hidden_dim)
        with torch.no_grad():
            self.slot_logits[channels % num_cell_slots, channels] = 2.0
        self.atom_projection = nn.Linear(hidden_dim, interaction_dim, bias=False)
        self.slot_projection = nn.Linear(hidden_dim, interaction_dim, bias=False)
        self.readout = nn.Linear(2 * hidden_dim + interaction_dim, hidden_dim)

    def cell_slots(self, cell_embedding):
        """Route hidden channels into slots while preserving their mean."""
        assignment = self.slot_logits.softmax(dim=0)
        return self.num_cell_slots * (cell_embedding[:, None, :] * assignment[None, :, :])

    def _physical_atom_mask(self, graph):
        physical = torch.ones_like(graph.batch, dtype=torch.bool)
        if self.use_supernode and graph.edge_attr.shape[-1] == 11:
            # GraphCreator marks the incoming virtual-node edges in column 0.
            targets = graph.edge_index[1, graph.edge_attr[:, 0] > 0.5]
            physical[targets] = False
        return physical

    def _balanced_plan(self, similarity, atom_mask):
        """Apply log-space Sinkhorn to uniform atom and slot marginals."""
        log_kernel = similarity / self.temperature
        atom_count = atom_mask.sum(dim=1, keepdim=True)
        denominator = atom_count.clamp_min(1).to(similarity.dtype)
        log_atom_mass = -denominator.log()
        log_slot_mass = -math.log(self.num_cell_slots)
        slot_potential = torch.zeros_like(log_kernel[:, 0, :])
        for _ in range(self.sinkhorn_iterations):
            atom_potential = log_atom_mass - (
                log_kernel + slot_potential[:, None, :]
            ).logsumexp(dim=2)
            atom_potential = atom_potential.masked_fill(~atom_mask, -1e6)
            slot_potential = log_slot_mass - (
                log_kernel + atom_potential[:, :, None]
            ).logsumexp(dim=1)
        plan = (log_kernel + atom_potential[:, :, None] + slot_potential[:, None, :]).exp()
        plan = plan.masked_fill(~atom_mask[:, :, None], 0.0)

        # Round to the target marginals after the fixed iteration budget.
        # Altschuler et al. (NeurIPS 2017), Algorithm 2.
        atom_target = atom_mask.to(similarity.dtype) / denominator
        slot_target = (atom_count > 0).to(similarity.dtype) / self.num_cell_slots
        atom_scale = (atom_target / plan.sum(dim=2).clamp_min(1e-12)).clamp(max=1.0)
        plan = plan * atom_scale[:, :, None]
        slot_scale = (slot_target / plan.sum(dim=1).clamp_min(1e-12)).clamp(max=1.0)
        plan = plan * slot_scale[:, None, :]
        atom_deficit = (atom_target - plan.sum(dim=2)).clamp_min(0.0)
        slot_deficit = (slot_target - plan.sum(dim=1)).clamp_min(0.0)
        missing_mass = atom_deficit.sum(dim=1, keepdim=True).clamp_min(1e-7)
        return plan + atom_deficit[:, :, None] * (slot_deficit / missing_mass)[:, None, :]

    def _transport_covariance(self, atoms, slots, atom_mask):
        atom_values = self.atom_projection(atoms)
        slot_values = self.slot_projection(slots)
        with torch.autocast(device_type=atoms.device.type, enabled=False):
            # The potential updates and cancellation in the covariance need FP32 under AMP.
            if atom_values.dtype in (torch.float16, torch.bfloat16):
                atom_values, slot_values = atom_values.float(), slot_values.float()
            similarity = F.normalize(atom_values, dim=-1, eps=1e-5).bmm(
                F.normalize(slot_values, dim=-1, eps=1e-5).transpose(1, 2)
            )
            plan = self._balanced_plan(similarity, atom_mask)
            # Center with the achieved marginals after the finite number of iterations.
            atom_mass = plan.sum(dim=2, keepdim=True)
            slot_mass = plan.sum(dim=1, keepdim=True)
            total_mass = slot_mass.sum(dim=2, keepdim=True).clamp_min(1e-12)
            centered_plan = plan - atom_mass * (slot_mass / total_mass)
            return (atom_values * centered_plan.bmm(slot_values)).sum(dim=1)

    def forward(self, nodes, cell_embedding, graph):
        dtype = (torch.float64 if torch.float64 in
                 (nodes.dtype, cell_embedding.dtype, self.readout.weight.dtype)
                 else torch.float32)
        # Cast before linear projections, slot scaling and covariance products.
        # Promoting an already-overflowed autocast projection would preserve inf.
        with torch.autocast(device_type=nodes.device.type, enabled=False):
            return self._forward_full_precision(nodes.to(dtype), cell_embedding.to(dtype), graph)

    def _forward_full_precision(self, nodes, cell_embedding, graph):
        physical = self._physical_atom_mask(graph)
        packed = torch.cat((nodes, physical[:, None].to(nodes.dtype)), dim=-1)
        dense, present = to_dense_batch(packed, graph.batch, batch_size=cell_embedding.shape[0])
        atoms = dense[..., :-1]
        atom_mask = present & dense[..., -1].bool()
        atom_sum = atoms.masked_fill(~atom_mask[:, :, None], 0.0).sum(dim=1)
        atom_mean = atom_sum / atom_mask.sum(dim=1, keepdim=True).clamp_min(1)

        interaction = self._transport_covariance(atoms, self.cell_slots(cell_embedding), atom_mask)
        features = torch.cat((atom_mean, cell_embedding, interaction.to(atoms.dtype)), dim=-1)
        return cell_embedding + self.readout(features)
