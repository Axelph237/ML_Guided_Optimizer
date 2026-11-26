from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch

from qpolicy.data.rules import RuleBatch
from qpolicy.model.circuit_gnn import CircuitEncoder
from qpolicy.model.embeddings import EdgeEmbedding, NodeEmbedding
from qpolicy.model.rule_encoder import RuleEncoder
from qpolicy.model.scorer import RuleScores, Scorer


@dataclass(frozen=True)
class SamplingConfig:
    beta: float = 1.0
    tau: float = 1.0
    epsilon: float = 0.1


class RulePolicy(nn.Module):
    def __init__(self, num_gate_types: int, dim: int = 128, dropout: float = 0.1):
        super().__init__()
        node_emb = NodeEmbedding(num_gate_types, dim)
        edge_emb = EdgeEmbedding(dim)
        self.circuit_encoder = CircuitEncoder(node_emb, edge_emb, dim, dropout=dropout)
        self.rule_encoder = RuleEncoder(node_emb, edge_emb, dim)
        self.scorer = Scorer(dim)

    def forward(self, circuits: Batch, rules: RuleBatch) -> RuleScores:
        return self.scorer(self.circuit_encoder(circuits), self.rule_encoder(rules))

    @torch.no_grad()
    def propose(self, circuits: Batch, rules: RuleBatch, cfg: SamplingConfig, generator: torch.Generator | None = None) -> Tensor:
        """A full rule order per circuit, shape `[num_circuits, num_rules]`."""
        log_pi = mixture_log_probs(policy_score(self(circuits, rules), cfg.beta), cfg)
        return sample_order(log_pi, generator)


def policy_score(scores: RuleScores, beta: float) -> Tensor:
    r"""$s_j = \log \sigma(\text{match}_j) + \beta \cdot \text{gain}_j$."""
    return nn.functional.logsigmoid(scores.match_logit) + beta * scores.gain


def mixture_log_probs(score: Tensor, cfg: SamplingConfig) -> Tensor:
    r"""$\log\big((1-\varepsilon)\,\text{softmax}(s/\tau) + \varepsilon/R\big)$ over the last dim."""
    terms = []
    if cfg.epsilon < 1:
        terms.append(torch.log_softmax(score / cfg.tau, dim=-1) + math.log1p(-cfg.epsilon))
    if cfg.epsilon > 0:
        terms.append(torch.full_like(score, math.log(cfg.epsilon / score.shape[-1])))
    return torch.logsumexp(torch.stack(terms), dim=0)


def sample_order(log_pi: Tensor, generator: torch.Generator | None = None) -> Tensor:
    """Sample every rule without replacement from `log_pi` (Gumbel top-k), most likely first."""
    gumbel = -torch.empty_like(log_pi).exponential_(generator=generator).log()
    return torch.argsort(log_pi + gumbel, dim=-1, descending=True)
