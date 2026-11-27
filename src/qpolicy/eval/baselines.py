"""Context-free rule policies fit on training labels.

`RuleRates` scores every rule the same way on every circuit, from how often it
matched in training and how much it gained when it did. It is the baseline the
GNN has to beat: c1 showed 10 of 330 rules account for 81% of matches.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from qpolicy.data.dataset import Targets


@dataclass(frozen=True)
class RuleRates:
    match_rate: Tensor
    """Smoothed share of training states each rule matched, shape `[num_rules]`."""
    mean_gain: Tensor
    """Mean known gain of each rule's matches, shrunk toward 0 by one pseudo-match, shape `[num_rules]`."""

    @classmethod
    def fit(cls, train: Targets, alpha: float = 1.0) -> RuleRates:
        n = train.match.shape[0]
        match_rate = (train.match.sum(0) + alpha) / (n + 2 * alpha)
        known = train.gain_mask.sum(0)
        mean_gain = (train.gain * train.gain_mask).sum(0) / (known + 1)
        return cls(match_rate, mean_gain)

    def score(self, beta: float = 1.0) -> Tensor:
        r"""$s_j = \log(\text{match rate}_j) + \beta \cdot \text{mean gain}_j$, the context-free form of the GNN's score."""
        return self.match_rate.log() + beta * self.mean_gain


def oracle_score(targets: Targets) -> Tensor:
    """Matched rules first, highest known gain first: an upper bound no policy can beat on these labels."""
    return targets.match.float() * (1000 + targets.gain * targets.gain_mask)
