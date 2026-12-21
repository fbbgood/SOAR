"""Encode cell expression and molecular graphs with atom, bond and motif context."""

from collections import deque
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric import nn as gnn
from torch_geometric.utils import softmax, to_dense_batch


# Expression and molecular graph encoders
# ----------------------------------------------------------------------
def _init_weights(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        module.bias.data.fill_(0.01)


class MLPEncoder(nn.Module):
    def __init__(self, input_dim, output_dim, dropout, hidden_dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(input_dim, output_dim),
            nn.Dropout(hidden_dropout),
        )
        self.layers.apply(_init_weights)

    def forward(self, x):
        return self.layers(x)


class GraphTransformer(nn.Module):
    """The single effective MultiheadAttention layer in legacy GATRes."""

    def __init__(self, hidden_dim, heads, dropout, residual, mix):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            hidden_dim, heads, dropout, batch_first=True)
        self.residual = residual
        self.mix = mix

    def forward(self, x, node_batch):
        dense, mask = to_dense_batch(x, node_batch)
        attended, _ = self.attention(
            dense, dense, dense, key_padding_mask=~mask)
        flat = attended[mask]
        return (self.mix * x + (1 - self.mix) * flat) if self.residual else flat


class GATRes(nn.Module):
    def __init__(self, atom_dim, edge_dim, hidden_dim, layers, heads,
                 initial_heads, transformer_heads, transformer_dropout,
                 transformer_residual, mix):
        super().__init__()
        if initial_heads != 1 or layers < 1:
            raise ValueError("The preserved GAT encoder requires one initial head and at least one layer")
        self.mix = mix
        self.initial = gnn.GATv2Conv(
            atom_dim, hidden_dim, edge_dim=edge_dim, heads=initial_heads)
        self.rest = nn.ModuleList([
            gnn.GATv2Conv(hidden_dim, hidden_dim, edge_dim=edge_dim,
                          heads=heads, concat=False)
            for _ in range(layers - 1)
        ])
        self.transformer = GraphTransformer(
            hidden_dim, transformer_heads, transformer_dropout,
            transformer_residual, mix)

    def forward(self, x, edge_index, edge_attr, node_batch):
        # Legacy GAT convolution was run in full precision under AMP.
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = self.initial(x, edge_index, edge_attr)
            for layer in self.rest:
                x = self.mix * layer(F.relu(x), edge_index, edge_attr) + (1 - self.mix) * x
            return self.transformer(x, node_batch)


# Atom-Bond-Motif enhancement
# ----------------------------------------------------------------------
def _cycle_motifs(adjacency, max_atoms):
    """Find deterministic fundamental cycles of an undirected atom graph."""
    parent = {}
    depth = {}
    tree_edges = set()
    for root in range(len(adjacency)):
        if root in parent:
            continue
        parent[root], depth[root] = -1, 0
        queue = deque([root])
        while queue:
            atom = queue.popleft()
            for neighbor in sorted(adjacency[atom]):
                if neighbor not in parent:
                    parent[neighbor] = atom
                    depth[neighbor] = depth[atom] + 1
                    tree_edges.add(tuple(sorted((atom, neighbor))))
                    queue.append(neighbor)
    cycles = set()
    for atom, neighbors in enumerate(adjacency):
        for neighbor in neighbors:
            if atom >= neighbor or (atom, neighbor) in tree_edges:
                continue
            left, right = atom, neighbor
            cycle = {left, right}
            while depth[left] > depth[right]:
                left = parent[left]
                cycle.add(left)
            while depth[right] > depth[left]:
                right = parent[right]
                cycle.add(right)
            while left != right:
                left, right = parent[left], parent[right]
                cycle.update((left, right))
            if 3 <= len(cycle) <= max_atoms:
                cycles.add(tuple(sorted(cycle)))
    return sorted(cycles)


def _components(adjacency, min_atoms, max_atoms):
    seen = set()
    result = []
    for root in range(len(adjacency)):
        if root in seen or not adjacency[root]:
            continue
        queue = [root]
        seen.add(root)
        for atom in queue:
            for neighbor in sorted(adjacency[atom]):
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        if min_atoms <= len(queue) <= max_atoms:
            result.append(tuple(sorted(queue)))
    return result


def graph_motifs(atom_features, bonds, bond_features, *, max_motifs=32,
                 max_motif_atoms=12, use_hetero_motifs=False):
    """Return (atom indices, bond indices, type) without reconstructing SMILES."""
    count = len(atom_features)
    adjacency = [set() for _ in range(count)]
    conjugated = [set() for _ in range(count)]
    conjugation_column = 5 if bond_features.shape[1] == 11 else 4
    for index, (u, v) in enumerate(bonds):
        adjacency[u].add(v)
        adjacency[v].add(u)
        if bond_features[index, conjugation_column] > 0.5:
            conjugated[u].add(v)
            conjugated[v].add(u)
    typed = [(atoms, 0) for atoms in _cycle_motifs(adjacency, max_motif_atoms)]
    typed += [(atoms, 1) for atoms in _components(conjugated, 3, max_motif_atoms)]
    if use_hetero_motifs:
        for atom in range(count):
            # GraphCreator's first atom feature is the carbon one-hot bit.
            if atom_features[atom, 0] < 0.5 and adjacency[atom]:
                atoms = tuple(sorted({atom} | adjacency[atom]))
                if len(atoms) <= max_motif_atoms:
                    typed.append((atoms, 2))
    seen = set()
    result = []
    for atoms, kind in typed:
        # A conjugated aromatic ring is the same atom set as its ring motif.
        if not atoms or atoms in seen:
            continue
        seen.add(atoms)
        members = set(atoms)
        internal = tuple(i for i, (u, v) in enumerate(bonds)
                         if u in members and v in members)
        result.append((atoms, internal, kind))
        if len(result) == max_motifs:
            break
    return result


class ABMEncoder(nn.Module):
    """Bipartite atom/bond updates and compact substructure attention."""

    def __init__(self, atom_dim, edge_dim, hidden_dim, *, heads=2,
                 max_motifs=32, max_motif_atoms=12, dropout=0.1,
                 fusion_scale=0.05, use_hetero_motifs=True, use_motifs=True,
                 use_global_context=True):
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        if min(max_motifs, max_motif_atoms, heads) < 1:
            raise ValueError("motif limits and heads must be positive")
        if edge_dim not in (10, 11):
            raise ValueError("ABM needs GraphCreator's 10/11-dimensional bond features")
        self.edge_dim = edge_dim
        self.max_motifs = max_motifs
        self.max_motif_atoms = max_motif_atoms
        self.use_hetero_motifs = use_hetero_motifs
        self.use_motifs = use_motifs
        self.use_global_context = use_global_context
        self.atom_input = nn.Linear(atom_dim, hidden_dim)
        self.bond_input = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim))
        self.bond_update = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim))
        self.atom_update = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim))
        self.motif_type = nn.Embedding(3, hidden_dim)
        self.motif_input = nn.Linear(2 * hidden_dim, hidden_dim)
        self.motif_score = nn.Linear(hidden_dim, heads)
        self.motif_dropout = nn.Dropout(dropout)
        self.heads = heads
        self.global_context = nn.Linear(hidden_dim, hidden_dim)
        nn.init.normal_(self.global_context.weight, std=0.02)
        nn.init.zeros_(self.global_context.bias)
        self.cross_update = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim))
        self.projection = nn.Linear(hidden_dim, hidden_dim)
        nn.init.normal_(self.projection.weight, std=0.02)
        nn.init.zeros_(self.projection.bias)
        self.gate = nn.Linear(2 * hidden_dim, hidden_dim)
        nn.init.constant_(self.gate.bias, -2.0)
        self.fusion_scale = nn.Parameter(torch.tensor(float(fusion_scale)))
        self._motif_cache = {}

    def _structures(self, graph, drug_ids, atom_mask, bond_u, bond_v,
                    bond_features):
        ptr = graph.ptr.tolist()
        bond_counts = torch.bincount(
            graph.batch[bond_u], minlength=len(drug_ids)).tolist()
        atom_counts = torch.bincount(
            graph.batch[atom_mask], minlength=len(drug_ids)).tolist()
        structures = []
        bond_offset = 0
        for graph_index, drug_id in enumerate(drug_ids):
            start = ptr[graph_index]
            bond_count = bond_counts[graph_index]
            physical_count = atom_counts[graph_index]
            cached = self._motif_cache.get(drug_id)
            if cached is not None and cached[:2] != (physical_count, bond_count):
                raise ValueError(f"Inconsistent graph for drug {drug_id}")
            if drug_id not in self._motif_cache:
                local_u = (bond_u[bond_offset:bond_offset + bond_count] - start).tolist()
                local_v = (bond_v[bond_offset:bond_offset + bond_count] - start).tolist()
                local_bonds = list(zip(local_u, local_v))
                node_features = graph.x[start:start + physical_count].detach().cpu()
                features = bond_features[bond_offset:bond_offset + bond_count].detach().cpu()
                motifs = graph_motifs(
                    node_features, local_bonds, features,
                    max_motifs=self.max_motifs,
                    max_motif_atoms=self.max_motif_atoms,
                    use_hetero_motifs=self.use_hetero_motifs)
                self._motif_cache[drug_id] = (physical_count, bond_count, motifs)
            structures.append((start, bond_count, self._motif_cache[drug_id][2]))
            bond_offset += bond_count
        return structures

    def forward(self, graph, original_nodes, drug_ids):
        if len(drug_ids) != graph.num_graphs:
            raise ValueError("Drug IDs must align with graph batch")
        with torch.autocast(device_type=original_nodes.device.type, enabled=False):
            return self._forward_full_precision(graph, original_nodes.float(), drug_ids)

    def _forward_full_precision(self, graph, nodes, drug_ids):
        source, target = graph.edge_index
        super_edges = (graph.edge_attr[:, 0] > 0.5 if self.edge_dim == 11
                       else torch.zeros_like(source, dtype=torch.bool))
        super_nodes = torch.zeros(len(nodes), dtype=torch.bool, device=nodes.device)
        super_nodes[target[super_edges]] = True
        atom_mask = ~super_nodes
        physical = ~super_edges & (source < target)
        u, v = source[physical], target[physical]
        edge = graph.edge_attr[physical].float()
        atom = nodes + self.atom_input(graph.x.float())
        bond = self.bond_input(torch.cat((atom[u] + atom[v],
                                          (atom[u] - atom[v]).abs(), edge), dim=-1))
        bond = bond + self.bond_update(torch.cat((bond, atom[u] + atom[v],
                                                  (atom[u] - atom[v]).abs()), dim=-1))
        incident = torch.zeros_like(atom)
        incident.index_add_(0, u, bond)
        incident.index_add_(0, v, bond)
        degree = torch.zeros((len(atom), 1), device=atom.device)
        degree.index_add_(0, u, torch.ones((len(u), 1), device=atom.device))
        degree.index_add_(0, v, torch.ones((len(v), 1), device=atom.device))
        atom = atom + self.atom_update(torch.cat(
            (atom, incident / degree.clamp_min(1)), dim=-1))

        motif_atoms, motif_bonds, motif_kinds = [], [], []
        if self.use_motifs:
            structures = self._structures(graph, drug_ids, atom_mask, u, v, edge)
            bond_offset = 0
            for atom_offset, bond_count, motifs in structures:
                for atoms, bonds, kind in motifs:
                    motif_atoms.append([atom_offset + index for index in atoms])
                    motif_bonds.append([bond_offset + index for index in bonds])
                    motif_kinds.append(kind)
                bond_offset += bond_count
        motif_count = len(motif_atoms)
        context = torch.zeros_like(atom)
        if motif_count:
            motif_atom_ids = torch.tensor([index for atoms in motif_atoms for index in atoms],
                                          device=atom.device, dtype=torch.long)
            motif_atom_owners = torch.tensor([i for i, atoms in enumerate(motif_atoms)
                                              for _ in atoms], device=atom.device)
            atom_sum = atom.new_zeros((motif_count, atom.shape[1]))
            atom_sum.index_add_(0, motif_atom_owners, atom[motif_atom_ids])
            atom_counts = torch.bincount(motif_atom_owners, minlength=motif_count).clamp_min(1)
            atom_mean = atom_sum / atom_counts.unsqueeze(1)
            motif_bond_ids = torch.tensor([index for bonds in motif_bonds for index in bonds],
                                          device=atom.device, dtype=torch.long)
            motif_bond_owners = torch.tensor([i for i, bonds in enumerate(motif_bonds)
                                              for _ in bonds], device=atom.device)
            bond_sum = atom.new_zeros((motif_count, atom.shape[1]))
            if len(motif_bond_ids):
                bond_sum.index_add_(0, motif_bond_owners, bond[motif_bond_ids])
            bond_counts = torch.bincount(motif_bond_owners, minlength=motif_count).clamp_min(1)
            bond_mean = bond_sum / bond_counts.unsqueeze(1)
            kinds = torch.tensor(motif_kinds, device=atom.device)
            motifs = self.motif_input(torch.cat((atom_mean, bond_mean), dim=-1))
            motifs = self.motif_dropout(motifs + self.motif_type(kinds))
            weights = softmax(self.motif_score(motifs)[motif_atom_owners],
                              motif_atom_ids, num_nodes=len(atom))
            values = motifs[motif_atom_owners].reshape(-1, self.heads,
                                                        atom.shape[1] // self.heads)
            context.index_add_(0, motif_atom_ids,
                               (values * weights.unsqueeze(-1)).reshape(-1, atom.shape[1]))
        if self.use_global_context:
            physical_atoms = atom[atom_mask]
            owners = graph.batch[atom_mask].unsqueeze(1).expand_as(physical_atoms)
            pooled = atom.new_full((graph.num_graphs, atom.shape[1]), -torch.inf)
            pooled.scatter_reduce_(0, owners, physical_atoms, reduce="amax",
                                   include_self=True)
            context = context + self.global_context(pooled)[graph.batch]
        delta = self.projection(self.cross_update(torch.cat((atom, context), dim=-1)))
        gate = torch.sigmoid(self.gate(torch.cat((nodes, delta), dim=-1)))
        return nodes + atom_mask.unsqueeze(1) * self.fusion_scale * gate * delta
