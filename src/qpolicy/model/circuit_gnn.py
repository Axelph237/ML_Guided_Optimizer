from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch
from torch_geometric.nn import GINEConv, global_max_pool, global_mean_pool

from qpolicy.model.embeddings import EdgeEmbedding, NodeEmbedding, mlp


@dataclass(frozen=True)
class CircuitEncoding:
    """`h` is per gate (rows follow `batch`); `g` and `v` are per circuit."""

    h: Tensor
    batch: Tensor
    ptr: Tensor
    g: Tensor
    v: Tensor


class CircuitEncoder(nn.Module):
    def __init__(self, node_emb: NodeEmbedding, edge_emb: EdgeEmbedding, dim: int = 128, num_layers: int = 4, dropout: float = 0.1):
        super().__init__()
        self.node_emb = node_emb
        self.edge_emb = edge_emb
        self.virtual_init = nn.Parameter(torch.zeros(dim))
        self.convs = nn.ModuleList(GINEConv(mlp(dim, 2 * dim, dim), train_eps=True) for _ in range(num_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(num_layers))
        self.virtual_mlps = nn.ModuleList(mlp(dim, dim, dim) for _ in range(num_layers))
        self.broadcasts = nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in range(num_layers))
        self.dropout = nn.Dropout(dropout)
        self.readout = mlp(3 * dim, dim, dim)

    def forward(self, circuits: Batch) -> CircuitEncoding:
        batch, size = circuits.batch, circuits.num_graphs
        h = self.node_emb(circuits.gate_type, circuits.x)
        e = self.edge_emb(circuits.edge_type)
        v = self.virtual_init.expand(size, -1)
        for conv, norm, virtual_mlp, broadcast in zip(self.convs, self.norms, self.virtual_mlps, self.broadcasts):
            h = norm(h + self.dropout(conv(h, circuits.edge_index, e)))
            v = virtual_mlp(v + global_mean_pool(h, batch, size))
            h = h + broadcast(v)[batch]
        g = self.readout(torch.cat([global_mean_pool(h, batch, size), global_max_pool(h, batch, size), v], dim=-1))
        return CircuitEncoding(h=h, batch=batch, ptr=circuits.ptr, g=g, v=v)
