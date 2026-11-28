"""Analyze a many-seed rollout campaign as the reference for other labels and policies (RESULTS.md finding 5).

Usage: uv run python -m qpolicy.eval.reference runs/densify_cmp_stoch32 [--tree runs/densify_cmp_tree]
       [--ranking rankings/c1_burst_b10.json ...]

Per accepted move it takes the paired gain over the no-move rollouts at the full horizon, seed by seed, and calls a
move clearly helpful or harmful when its mean is more than two standard errors from zero. Policies are scored by the
expected reference gain of the move they pick, with ties broken at random. With --tree, the tree campaign's one-move
gain (the burst gain) is compared with the reference. With --ranking, each ranking is replayed through the symbolic
step on the reference states.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from qpolicy.data.schema import RuleHit, RuleId, StateHash, StateLabels
from qpolicy.eval.compare_labels import Campaign, load_campaign, spearman
from qpolicy.eval.offline import thread_budget

Z = 2.0


@dataclass(frozen=True)
class Arm:
    rule: RuleId
    gains: tuple[float, ...]
    """Mean gain over seeds after each iteration."""
    se: float
    """Standard error of the final gain over seeds."""

    @property
    def gain(self) -> float:
        return self.gains[-1]

    @property
    def z(self) -> float:
        if self.se > 0:
            return self.gain / self.se
        return 0.0 if self.gain == 0 else float("inf") * self.gain

    @property
    def unchanged(self) -> bool:
        """Every seed's rollout ended at the base rollout's cost."""
        return self.gain == 0 and self.se == 0


def arms(lab: StateLabels) -> list[Arm]:
    """The accepted moves of a rollout labeling with at least two seeds."""
    assert lab.rollouts is not None
    base = lab.rollouts.base.costs
    n = len(base)
    out = []
    for i, r in enumerate(lab.rules):
        if not (isinstance(r, RuleHit) and r.rollout is not None):
            continue
        rows = r.rollout.costs
        gains = tuple(statistics.mean(b[h] - a[h] for b, a in zip(base, rows)) for h in range(len(base[0])))
        final = [b[-1] - a[-1] for b, a in zip(base, rows)]
        out.append(Arm(RuleId(i), gains, statistics.stdev(final) / n ** 0.5 if n > 1 else 0.0))
    return out


Score = Callable[[StateHash, RuleId], float]


def pick_gain(policy: Score, states: dict[StateHash, list[Arm]]) -> float:
    """Mean over states of the reference gain of the policy's best-scored move, ties split evenly."""
    picks = []
    for h, a in states.items():
        if not a:
            continue
        scores = {x.rule: policy(h, x.rule) for x in a}
        top = max(scores.values())
        picks.append(statistics.mean(x.gain for x in a if scores[x.rule] == top))
    return statistics.mean(picks)


def leave_one_out(states: dict[StateHash, list[Arm]]) -> Score:
    """A context-free score: a rule's mean reference gain over the other states where it was accepted."""
    by_rule: dict[RuleId, dict[StateHash, float]] = {}
    for h, a in states.items():
        for x in a:
            by_rule.setdefault(x.rule, {})[h] = x.gain

    def score(h: StateHash, rule: RuleId) -> float:
        others = [g for k, g in by_rule.get(rule, {}).items() if k != h]
        return statistics.mean(others) if others else 0.0

    return score


def thread_gain(lab: StateLabels, order: list[int], budget: int) -> float:
    """The reference gain the symbolic step gets trying rules in `order`: the first match within the budget, 0 if it
    is rejected or nothing matches."""
    for idx in order[:budget]:
        if isinstance(lab.rules[idx], RuleHit):
            return lab.rollout_gain(RuleId(idx)) or 0.0
    return 0.0


def report(ref: Campaign, tree: Campaign | None, rankings: list[Path], samples: int = 500) -> list[str]:
    states = {h: arms(lab) for h, lab in ref.labels.items()}
    all_arms = [x for a in states.values() for x in a]
    seeds = sorted({len(lab.rollouts.seeds) for lab in ref.labels.values()})
    sd = sorted(statistics.pstdev([b[-1] for b in lab.rollouts.base.costs]) for lab in ref.labels.values())
    dead = [h for h, a in states.items() if all(x.unchanged for x in a)]
    live = {h: a for h, a in states.items() if len(a) >= 2 and max(x.gain for x in a) > min(x.gain for x in a)}
    lines = [
        f"{len(states)} states, {len(all_arms)} accepted moves, seeds per state {seeds}",
        f"seed-to-seed standard deviation of the no-move final cost: median {statistics.median(sd):.2f}, "
        f"range {sd[0]:.2f} to {sd[-1]:.2f}",
        f"states where no move changes anything: {len(dead)}",
        f"moves clearly helpful (z > {Z:g}): {sum(x.z > Z for x in all_arms)}, clearly harmful (z < -{Z:g}): "
        f"{sum(x.z < -Z for x in all_arms)}, unchanged on every seed: {sum(x.unchanged for x in all_arms)}",
    ]
    for name, sel in (("clearly helpful", lambda x: x.z > Z), ("clearly harmful", lambda x: x.z < -Z)):
        group = [x for x in all_arms if sel(x)]
        if group:
            lines.append(f"mean gain of {name} moves after each iteration: "
                         + "  ".join(f"{statistics.mean(x.gains[k] for x in group):+.2f}" for k in range(len(group[0].gains))))

    gain_of = {(h, x.rule): x.gain for h, a in states.items() for x in a}
    policies: list[tuple[str, Score]] = [
        ("oracle (reference best)", lambda h, r: gain_of[(h, r)]),
        ("context-free ranking, leave one state out", leave_one_out(states)),
    ]
    if tree is not None:
        def burst(h: StateHash, r: RuleId) -> float:
            g = tree.labels[h].tree_gain(r, 1) if h in tree.labels else None
            return 0.0 if g is None else float(g)
        policies.append(("burst gain (one-move tree)", burst))
    policies += [("uniform random", lambda h, r: 0.0), ("worst move", lambda h, r: -gain_of[(h, r)])]
    lines.append(f"expected reference gain of each policy's pick: all {len(states)} states / {len(live)} states where moves differ")
    for name, fn in policies:
        lines.append(f"  {name:44s} {pick_gain(fn, states):+.2f}   {pick_gain(fn, live):+.2f}")

    if tree is not None:
        lines += burst_proxy(states, tree)
    rng = random.Random(0)
    budget = thread_budget(len(next(iter(ref.labels.values())).rules))
    for path in rankings:
        order = json.loads(path.read_text())["rule_ids"]
        g = statistics.mean(thread_gain(lab, order, budget) for lab in ref.labels.values())
        lines.append(f"symbolic-step replay, {path.name}: {g:+.2f} per decision")
    if rankings:
        uniform = []
        for lab in ref.labels.values():
            order = list(range(len(lab.rules)))
            total = 0.0
            for _ in range(samples):
                rng.shuffle(order)
                total += thread_gain(lab, order, budget)
            uniform.append(total / samples)
        lines.append(f"symbolic-step replay, uniform: {statistics.mean(uniform):+.2f} per decision")
    return lines


def burst_proxy(states: dict[StateHash, list[Arm]], tree: Campaign) -> list[str]:
    """How well the tree campaign's one-move gain (the burst gain) tracks the reference."""
    rhos, flagged, rest, helpful, harmful_seen = [], [], [], [], []
    for h, a in states.items():
        lt = tree.labels.get(h)
        pairs = [(x, lt.tree_gain(x.rule, 1)) for x in a] if lt else []
        known = [(x, g) for x, g in pairs if g is not None]
        if len(known) >= 2 and (rho := spearman([x.gain for x, _ in known], [g for _, g in known])) is not None:
            rhos.append(rho)
        for x, g in known:
            (flagged if g > 0 else rest).append(x.gain)
            if x.z > Z:
                helpful.append(g > 0)
        harmful_seen += [g is not None and g < 0 for x, g in pairs if x.z < -Z]
    lines = [f"burst gain against the reference: within-state rank correlation {statistics.mean(rhos):.2f} over {len(rhos)} states"]
    if flagged and rest:
        lines.append(f"  moves with burst gain > 0: {len(flagged)}, mean reference gain {statistics.mean(flagged):+.2f}; "
                     f"the rest: {len(rest)}, mean {statistics.mean(rest):+.2f}")
    lines.append(f"  clearly helpful moves with a burst gain > 0: {sum(helpful)} of {len(helpful)} with a tree label; "
                 f"clearly harmful moves with a burst gain < 0: {sum(harmful_seen)} of {len(harmful_seen)}")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference", type=Path)
    parser.add_argument("--tree", type=Path, default=None)
    parser.add_argument("--ranking", type=Path, action="append", default=[])
    args = parser.parse_args()
    ref = load_campaign(args.reference)
    if not ref.mode.startswith("rollouts"):
        print(f"{args.reference} is a {ref.mode} campaign, not rollouts")
        return 1
    print("\n".join(report(ref, load_campaign(args.tree) if args.tree else None, args.ranking)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
