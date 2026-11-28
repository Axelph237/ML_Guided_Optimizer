"""Write a context-free rule ranking for Qsymb's `-policy ranked`.

Usage: uv run python -m qpolicy.eval.ranking <dataset.pt> <out.json> [--beta B] [--epsilon E] [--time-labels DIR]

Rules are ordered by `RuleRates.score(beta)` fit on the dataset's training split, best first. The symbolic thread
tries rules in that order and applies the first that matches, so a high-gain rule that matches rarely still comes
before a common rule with no gain.

With `--time-labels <densify dir>`, rules are instead ordered by expected gain per millisecond of checking, from the
check times Densify recorded on that campaign's training-split states. Some high-gain rules take seconds to check, and
the symbolic step runs while bursts continue, so a slow step delivers fewer moves.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from qpolicy.data.dataset import Targets, labeled_runs, load, load_assignment
from qpolicy.data.splits import Split
from qpolicy.eval.baselines import RuleRates


def mean_check_ms(densify_dir: Path, num_rules: int) -> list[float]:
    """Each rule's mean check time over the campaign's training-split states, counting gate skips as 0 ms."""
    assignment = load_assignment()
    total = [0.0] * num_rules
    n = 0
    for run, labels in labeled_runs(densify_dir):
        if assignment.get(Path(run.run.circuit).stem) is not Split.TRAIN:
            continue
        for lab in labels:
            if len(lab.rules) != num_rules:
                raise ValueError(f"{run.path} has {len(lab.rules)} rules, the dataset has {num_rules}")
            for j, r in enumerate(lab.rules):
                total[j] += r.wall_ms
            n += 1
    if n == 0:
        raise ValueError(f"{densify_dir} has no labeled training-split states")
    return [t / n for t in total]


def time_aware_scores(rates: RuleRates, check_ms: list[float]) -> list[float]:
    """Expected gain per try over expected milliseconds per try. A small match-rate term orders rules with no gain by
    how often, and how cheaply, they match."""
    rate, gain = rates.match_rate.tolist(), rates.mean_gain.tolist()
    return [(r * g + 1e-3 * r) / (ms + 1.0) for r, g, ms in zip(rate, gain, check_ms)]


def ranking(dataset_path: Path, beta: float, epsilon: float, time_labels: Path | None = None) -> dict[str, object]:
    ds = load(dataset_path)
    train = ds.examples[Split.TRAIN]
    if not train:
        raise ValueError(f"{dataset_path} has no training examples")
    rates = RuleRates.fit(Targets.of(train))
    if time_labels is None:
        scores = [float(x) for x in rates.score(beta)]
    else:
        scores = time_aware_scores(rates, mean_check_ms(time_labels, len(ds.rules.rules)))
    order = sorted(range(len(ds.rules.rules)), key=lambda j: -scores[j])
    return {
        "rule_keys": [ds.rules.rules[j].key for j in order],
        "scores": [round(scores[j], 9) for j in order],
        "rule_ids": order,
        "epsilon": epsilon,
        "beta": None if time_labels is not None else beta,
        "objective": "gain per check ms" if time_labels is not None else "log match rate + beta * gain",
        "time_labels": None if time_labels is None else str(time_labels),
        "source": str(dataset_path),
        "gain_source": ds.gain_source,
        "train_states": len(train),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--beta", type=float, default=10.0)
    parser.add_argument("--epsilon", type=float, default=0.0)
    parser.add_argument("--time-labels", type=Path, default=None)
    args = parser.parse_args()
    r = ranking(args.dataset, args.beta, args.epsilon, args.time_labels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(r, indent=1) + "\n")
    print(f"wrote {args.out}: {len(r['rule_keys'])} rules from {r['train_states']} training states "
          f"({r['gain_source']}), top 8 rule ids {r['rule_ids'][:8]}")


if __name__ == "__main__":
    main()
