"""Write a context-free rule ranking for Qsymb's `-policy ranked`.

Usage: uv run python -m qpolicy.eval.ranking <dataset.pt> <out.json> [--beta B] [--epsilon E]

Rules are ordered by `RuleRates.score(beta)` fit on the dataset's training split, best first. The symbolic thread
tries rules in that order and applies the first that matches, so a high-gain rule that matches rarely still comes
before a common rule with no gain.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from qpolicy.data.dataset import Targets, load
from qpolicy.data.splits import Split
from qpolicy.eval.baselines import RuleRates


def ranking(dataset_path: Path, beta: float, epsilon: float) -> dict[str, object]:
    ds = load(dataset_path)
    train = ds.examples[Split.TRAIN]
    if not train:
        raise ValueError(f"{dataset_path} has no training examples")
    scores = RuleRates.fit(Targets.of(train)).score(beta)
    order = sorted(range(len(ds.rules.rules)), key=lambda j: -float(scores[j]))
    return {
        "rule_keys": [ds.rules.rules[j].key for j in order],
        "scores": [round(float(scores[j]), 6) for j in order],
        "rule_ids": order,
        "epsilon": epsilon,
        "beta": beta,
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
    args = parser.parse_args()
    r = ranking(args.dataset, args.beta, args.epsilon)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(r, indent=1) + "\n")
    print(f"wrote {args.out}: {len(r['rule_keys'])} rules from {r['train_states']} training states "
          f"({r['gain_source']}), top 8 rule ids {r['rule_ids'][:8]}")


if __name__ == "__main__":
    main()
