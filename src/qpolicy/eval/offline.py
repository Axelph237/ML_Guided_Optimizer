"""Offline evaluation of rule policies on densify labels.

`simulate` replays Qsymb's symbolic thread on each labeled state: try rules in
the policy's order, count every try (a rule skipped for missing gates spends
budget too), and stop at the first match or after `budget` tries.

Usage: python -m qpolicy.eval.offline <dataset.pt> [split] [beta]
Fits the baselines on the train split and reports them on `split` (default val). `beta` weights mean gain in the
"match rate + gain" rows (default 1).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from qpolicy.data.dataset import Targets, load
from qpolicy.data.splits import Split
from qpolicy.eval.baselines import RuleRates, oracle_score
from qpolicy.model.policy import SamplingConfig, mixture_log_probs, sample_order

GREEDY = SamplingConfig(tau=1e-3, epsilon=0.0)
"""Sorts by score; the sampler's noise only breaks near-ties."""


def thread_budget(num_rules: int, coverage: float = 0.20) -> int:
    """Tries per symbolic thread, as `SymbolicThread.run` computes it."""
    return max(1, min(num_rules, round(coverage * num_rules)))


@dataclass(frozen=True)
class ThreadOutcomes:
    """One simulated symbolic thread per row."""

    found: Tensor
    """A match within the budget, bool `[n]`."""
    tries: Tensor
    """Rules tried, including the match, long `[n]`."""
    gain: Tensor
    """Known gain of the first match, 0 when none was found or its gain is unknown, `[n]`."""


def simulate(order: Tensor, targets: Targets, budget: int) -> ThreadOutcomes:
    """Replay one thread per row of `order`, a rule permutation of shape `[n, num_rules]`."""
    head = order[:, :budget]
    hit = targets.match.gather(1, head)
    found = hit.any(1)
    first = hit.int().argmax(1)
    rule = head.gather(1, first[:, None]).squeeze(1)
    rows = torch.arange(order.shape[0])
    gain = torch.where(found & targets.gain_mask[rows, rule], targets.gain[rows, rule], 0.0)
    return ThreadOutcomes(found, torch.where(found, first + 1, budget), gain)


def auroc(score: Tensor, label: Tensor) -> float:
    """Probability that a random positive outscores a random negative, ties counting half."""
    s, y = score.flatten().double(), label.flatten().bool()
    pos, neg = int(y.sum()), int((~y).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = s.argsort()
    _, inverse, counts = torch.unique_consecutive(s[order], return_inverse=True, return_counts=True)
    mean_rank = counts.cumsum(0).double() - (counts.double() - 1) / 2
    ranks = torch.empty_like(s)
    ranks[order] = mean_rank[inverse]
    return ((ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg)).item()


@dataclass(frozen=True)
class PolicyReport:
    found: float
    """Share of threads that find a move."""
    tries: float
    """Mean rules tried per thread."""
    positive: float
    """Share of threads whose move has positive gain."""
    gain: float
    """Mean gain per thread."""

    def row(self, name: str) -> str:
        return f"{name:28s} {self.found:7.1%} {self.tries:7.1f} {self.positive:9.1%} {self.gain:7.3f}"


HEADER = f"{'policy':28s} {'found':>7s} {'tries':>7s} {'positive':>9s} {'gain':>7s}"


def evaluate(score: Tensor, targets: Targets, cfg: SamplingConfig, samples: int = 32, seed: int = 0) -> PolicyReport:
    """Average `samples` sampled threads per state. `score` is `[num_rules]` or `[num_states, num_rules]`."""
    n, r = targets.match.shape
    log_pi = mixture_log_probs(score.expand(n, r), cfg)
    gen = torch.Generator().manual_seed(seed)
    budget = thread_budget(r)
    runs = [simulate(sample_order(log_pi, gen), targets, budget) for _ in range(samples)]
    found = torch.stack([o.found for o in runs]).float()
    gain = torch.stack([o.gain for o in runs])
    return PolicyReport(
        found=found.mean().item(),
        tries=torch.stack([o.tries for o in runs]).float().mean().item(),
        positive=(gain > 0).float().mean().item(),
        gain=gain.mean().item(),
    )


def baseline_reports(train: Targets, held_out: Targets, beta: float = 1.0) -> dict[str, PolicyReport]:
    rates = RuleRates.fit(train)
    sampled = SamplingConfig()
    zeros = torch.zeros(train.match.shape[1])
    return {
        "uniform": evaluate(zeros, held_out, SamplingConfig(epsilon=1.0)),
        "match rate, sampled": evaluate(rates.score(beta=0), held_out, sampled),
        "match rate, greedy": evaluate(rates.score(beta=0), held_out, GREEDY),
        "match rate + gain, sampled": evaluate(rates.score(beta), held_out, sampled),
        "match rate + gain, greedy": evaluate(rates.score(beta), held_out, GREEDY),
        "oracle": evaluate(oracle_score(held_out), held_out, GREEDY),
    }


if __name__ == "__main__":
    ds = load(Path(sys.argv[1]))
    split = Split(sys.argv[2]) if len(sys.argv) > 2 else Split.VAL
    beta = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    held_out = Targets.of(ds.examples[split])
    print(f"{split.value}: {held_out.match.shape[0]} states, budget {thread_budget(held_out.match.shape[1])} tries per thread")
    print(HEADER)
    print(f"match rate + gain uses beta = {beta:g}")
    for name, report in baseline_reports(Targets.of(ds.examples[Split.TRAIN]), held_out, beta).items():
        print(report.row(name))
