from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from qpolicy.model.circuit_gnn import CircuitEncoding
from qpolicy.model.embeddings import mlp


@dataclass(frozen=True)
class RuleScores:
    """Per (circuit, rule) outputs, each of shape `[num_circuits, num_rules]`."""

    match_logit: Tensor
    gain: Tensor


class Scorer(nn.Module):
    def __init__(self, dim: int = 128, num_heads: int = 4):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.trunk = mlp(4 * dim, dim, dim)
        self.match_head = nn.Linear(dim, 1)
        self.gain_head = nn.Linear(dim, 1)

    def _heads(self, t: Tensor) -> Tensor:
        return t.view(t.shape[0], self.num_heads, -1).transpose(0, 1)

    def _attend(self, circuit: CircuitEncoding, rules: Tensor) -> Tensor:
        """Context `c_j` of every rule in every circuit, shape `[B, R, d]`."""
        q = self._heads(self.q(rules))
        contexts = []
        # One dense attention per circuit keeps memory at R x N_b instead of padding every circuit to the largest.
        # The virtual node is an extra key, so a circuit with no gates still has something to attend to.
        for b in range(circuit.g.shape[0]):
            keys = torch.cat([circuit.h[circuit.ptr[b]:circuit.ptr[b + 1]], circuit.v[b:b + 1]])
            c = F.scaled_dot_product_attention(q, self._heads(self.k(keys)), self._heads(self.v(keys)))
            contexts.append(c.transpose(0, 1).reshape(rules.shape[0], -1))
        return self.out(torch.stack(contexts))

    def forward(self, circuit: CircuitEncoding, rules: Tensor) -> RuleScores:
        num_circuits, num_rules = circuit.g.shape[0], rules.shape[0]
        g = circuit.g[:, None, :].expand(-1, num_rules, -1)
        r = rules[None, :, :].expand(num_circuits, -1, -1)
        z = self.trunk(torch.cat([g, r, self._attend(circuit, rules), g * r], dim=-1))
        return RuleScores(match_logit=self.match_head(z).squeeze(-1), gain=self.gain_head(z).squeeze(-1))
