"""Compare densify campaigns that labeled the same states in different modes.

Usage: uv run python -m qpolicy.eval.compare_labels runs/densify_<a> runs/densify_<b> ...

Per campaign it reports the labeling cost, and for rollouts how much of the spread between arms the seeds alone
explain. Across each pair of campaigns it reports, over the states both labeled, how well their per-move gains agree.
"""
from __future__ import annotations

import statistics
import sys
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from qpolicy.data.dataset import label_files, source_logs
from qpolicy.data.schema import RuleHit, RuleId, StateHash, StateLabels, load_labels, load_run_dir


@dataclass(frozen=True)
class Campaign:
    name: str
    mode: str
    labels: dict[StateHash, StateLabels]

    def gain(self, lab: StateLabels, rule: RuleId) -> float | None:
        return GAINS[self.mode](lab, rule)

    def arms(self, lab: StateLabels) -> list[RuleId]:
        """Rules the optimizer would accept on the state, the moves every mode labels."""
        return [RuleId(i) for i, r in enumerate(lab.rules) if isinstance(r, RuleHit) and r.cost_after <= lab.state.cost]


GAINS: dict[str, Callable[[StateLabels, RuleId], float | None]] = {
    "tree": lambda lab, r: lab.tree_gain(r),
    "rollouts": lambda lab, r: lab.rollout_gain(r),
    "rollouts, reseeded": lambda lab, r: lab.rollout_gain(r),
    "burst": lambda lab, r: lab.gain(r),
}


def mode_of(lab: StateLabels) -> str:
    if lab.tree is not None:
        return "tree"
    if lab.rollouts is not None:
        return "rollouts, reseeded" if lab.rollouts.reseed else "rollouts"
    if lab.base is not None:
        return "burst"
    return "match"


def load_campaign(root: Path) -> Campaign:
    logs = source_logs(root)
    labels: dict[StateHash, StateLabels] = {}
    modes: set[str] = set()
    for rel, files in label_files(root).items():
        run = load_run_dir(logs / rel)
        for f in files:
            for lab in load_labels(f, run):
                labels[lab.state.thread.state_hash] = lab
                modes.add(mode_of(lab))
    if len(modes) != 1:
        raise ValueError(f"{root} mixes labeling modes {sorted(modes)}")
    return Campaign(root.name.removeprefix("densify_"), modes.pop(), labels)


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2
        i = j + 1
    return out


def spearman(a: list[float], b: list[float]) -> float | None:
    """Rank correlation, or None when either side has no spread."""
    ra, rb = ranks(a), ranks(b)
    if len(set(ra)) < 2 or len(set(rb)) < 2:
        return None
    return statistics.correlation(ra, rb)


@dataclass(frozen=True)
class Noise:
    """For one rollout state: the spread of arm means against what the seeds alone would produce."""

    between: float
    """Standard deviation of the arms' mean gains."""
    seed_only: float
    """Standard deviation an arm's mean gain would have from seed noise alone."""
    identical: float
    """Fraction of (arm, seed) rollouts whose costs match the base rollout with the same seed at every iteration."""


def rollout_noise(lab: StateLabels) -> Noise | None:
    if lab.rollouts is None:
        return None
    base = lab.rollouts.base.costs
    arms = [r.rollout.costs for r in lab.rules if isinstance(r, RuleHit) and r.rollout is not None]
    n = len(base)
    if len(arms) < 2 or n < 2:
        return None
    diffs = [[b[-1] - a[-1] for b, a in zip(base, arm)] for arm in arms]
    within = statistics.mean(statistics.variance(d) for d in diffs)
    identical = sum(b == a for arm in arms for b, a in zip(base, arm)) / (len(arms) * n)
    return Noise(statistics.pstdev([statistics.mean(d) for d in diffs]), (within / n) ** 0.5, identical)


def seconds(lab: StateLabels) -> float:
    ms = sum(r.wall_ms for r in lab.rules)
    if lab.rollouts is not None:
        ms += lab.rollouts.base.wall_ms + sum(r.rollout.wall_ms for r in lab.rules if isinstance(r, RuleHit) and r.rollout)
    if lab.tree is not None:
        ms += lab.tree.base.wall_ms_total() + sum(r.tree.wall_ms_total() for r in lab.rules if isinstance(r, RuleHit) and r.tree)
    if lab.base is not None:
        ms += lab.base.burst.wall_ms + sum(r.burst.wall_ms for r in lab.rules if isinstance(r, RuleHit) and r.burst)
    return ms / 1000


def describe(c: Campaign) -> list[str]:
    secs = [seconds(lab) for lab in c.labels.values()]
    arms = [len(c.arms(lab)) for lab in c.labels.values()]
    gains = [g for lab in c.labels.values() for r in c.arms(lab) if (g := c.gain(lab, r)) is not None]
    lines = [f"{c.name} ({c.mode}): {len(c.labels)} states, {statistics.mean(arms):.1f} accepted moves per state, "
             f"seconds per state median {statistics.median(secs):.0f} max {max(secs):.0f}, total {sum(secs) / 3600:.1f} h"]
    if gains:
        lines.append(f"  gain over accepted moves: mean {statistics.mean(gains):.2f}, "
                     f"{sum(g > 0 for g in gains)}/{len(gains)} positive, {sum(g < 0 for g in gains)} negative")
    noise = [n for lab in c.labels.values() if (n := rollout_noise(lab)) is not None]
    if noise:
        lines.append(f"  spread of arm means {statistics.mean(n.between for n in noise):.2f} vs seed noise alone "
                     f"{statistics.mean(n.seed_only for n in noise):.2f} (mean over {len(noise)} states); "
                     f"{statistics.mean(n.identical for n in noise):.0%} of arm rollouts identical to the base")
    return lines


def agreement(a: Campaign, b: Campaign) -> list[str]:
    shared = sorted(a.labels.keys() & b.labels.keys())
    pooled_a: list[float] = []
    pooled_b: list[float] = []
    per_state: list[float] = []
    top = top_n = 0
    for h in shared:
        la, lb = a.labels[h], b.labels[h]
        pairs = [(ga, gb) for r in a.arms(la)
                 if (ga := a.gain(la, r)) is not None and (gb := b.gain(lb, r)) is not None]
        if not pairs:
            continue
        xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
        pooled_a += xs
        pooled_b += ys
        if (rho := spearman(xs, ys)) is not None:
            per_state.append(rho)
        if max(xs) > min(xs):
            top_n += 1
            top += ys[xs.index(max(xs))] == max(ys)
    head = f"{a.name} vs {b.name}: {len(shared)} shared states, {len(pooled_a)} moves with both gains"
    if not pooled_a:
        return [head]
    pooled = spearman(pooled_a, pooled_b)
    corr = f"  rank correlation of gains: pooled {'n/a' if pooled is None else f'{pooled:.2f}'}"
    if per_state:
        corr += f", within states mean {statistics.mean(per_state):.2f} over {len(per_state)} states"
    lines = [head, corr]
    if top_n:
        lines.append(f"  {a.name}'s best move is also {b.name}'s best in {top}/{top_n} states")
    return lines


def main(roots: list[Path]) -> int:
    campaigns = [load_campaign(r) for r in roots]
    for c in campaigns:
        print("\n".join(describe(c)))
    for a, b in combinations(campaigns, 2):
        print("\n".join(agreement(a, b)))
    return 0


if __name__ == "__main__":
    sys.exit(main([Path(p) for p in sys.argv[1:]]))
