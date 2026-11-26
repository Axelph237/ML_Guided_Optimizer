from __future__ import annotations

from torch import Tensor, nn

from qpolicy.data.qasm_graph import NUM_EDGE_TYPES, NUM_NODE_FEATURES


class NodeEmbedding(nn.Module):
    """Gate-type embedding plus a projection of the float node features."""

    def __init__(self, num_gate_types: int, dim: int):
        super().__init__()
        self.gate = nn.Embedding(num_gate_types, dim)
        self.feats = nn.Linear(NUM_NODE_FEATURES, dim)

    def forward(self, gate_type: Tensor, x: Tensor) -> Tensor:
        return self.gate(gate_type) + self.feats(x)


class EdgeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.edge = nn.Embedding(NUM_EDGE_TYPES, dim)

    def forward(self, edge_type: Tensor) -> Tensor:
        return self.edge(edge_type)


def mlp(*dims: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(dims, dims[1:])):
        if i:
            layers.append(nn.GELU())
        layers.append(nn.Linear(a, b))
    return nn.Sequential(*layers)
