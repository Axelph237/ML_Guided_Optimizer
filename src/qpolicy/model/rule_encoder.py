from __future__ import annotations

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch
from torch_geometric.nn import GINEConv, global_mean_pool

from qpolicy.data.rules import NUM_RULE_FEATURES, RuleBatch
from qpolicy.model.embeddings import EdgeEmbedding, NodeEmbedding, mlp


class RuleEncoder(nn.Module):
    """Embeds each rule from its two side graphs and its scalar features."""

    def __init__(self, node_emb: NodeEmbedding, edge_emb: EdgeEmbedding, dim: int = 128, num_layers: int = 2):
        super().__init__()
        self.node_emb = node_emb
        self.edge_emb = edge_emb
        self.convs = nn.ModuleList(GINEConv(mlp(dim, 2 * dim, dim), train_eps=True) for _ in range(num_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(num_layers))
        self.head = mlp(2 * dim + NUM_RULE_FEATURES, dim, dim)

    def _side(self, side: Batch, num_rules: int) -> Tensor:
        h = self.node_emb(side.gate_type, side.x)
        e = self.edge_emb(side.edge_type)
        for conv, norm in zip(self.convs, self.norms):
            h = norm(h + conv(h, side.edge_index, e))
        return global_mean_pool(h, side.batch, num_rules)

    def forward(self, rules: RuleBatch) -> Tensor:
        lhs = self._side(rules.lhs, rules.num_rules)
        rhs = self._side(rules.rhs, rules.num_rules)
        return self.head(torch.cat([lhs, rhs, rules.features], dim=-1))
