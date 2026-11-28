"""Training examples from a densify campaign.

Each labeled state becomes one circuit graph (`torch_geometric.data.Data`) with
three per-rule targets of shape `[1, num_rules]`, which `Batch` stacks to the
`[num_circuits, num_rules]` shape of `RuleScores`:

- `match`: 1.0 where the rule matched, else 0.0 (`skipped_gates` counts as a miss).
- `gain`: the rule's gain where `gain_mask` is true, else 0.0.
- `gain_mask`: true where the rule's gain is known.

The gain comes from the labeling's rollouts when it has them (the drop in best
cost after `horizon` SA iterations, known for every match) and otherwise from
its gain bursts (known for matches whose bursts both finished). One dataset uses
one gain source throughout.

Usage: python -m qpolicy.data.dataset <out.pt> <densify dir>... [--horizon H]
"""

from __future__ import annotations

import argparse
import json
import warnings
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from torch_geometric.data import Data

from qpolicy.data.qasm_graph import DEFAULT_VOCAB, GateVocab, circuit_from_qasm, to_data
from qpolicy.data.schema import (RuleHit, RuleId, RuleSet, RunDir, StateLabels, load_labels, load_run_dir,
                                 merge_seed_shards)
from qpolicy.data.splits import Split

SPLITS_JSON = Path(__file__).resolve().parents[3] / "splits" / "splits.json"


@dataclass(frozen=True)
class LabeledDataset:
    rules: RuleSet
    examples: dict[Split, list[Data]]
    gain_source: str
    """`"burst"`, `"rollout@<horizon>"`, or `"none"` for match-only labels."""


@dataclass(frozen=True)
class Targets:
    """The per-rule targets of several examples, each of shape `[num_states, num_rules]`."""

    match: Tensor
    gain: Tensor
    gain_mask: Tensor

    @classmethod
    def of(cls, examples: list[Data]) -> Targets:
        return cls(
            match=torch.cat([d.match for d in examples]).bool(),
            gain=torch.cat([d.gain for d in examples]),
            gain_mask=torch.cat([d.gain_mask for d in examples]),
        )


def load_assignment(path: Path = SPLITS_JSON) -> dict[str, Split]:
    raw = json.loads(path.read_text())
    return {name: split for split in Split for name in raw[split.value]}


def label_files(densify_dir: Path) -> dict[Path, list[Path]]:
    """Each labeled run's directory under `<densify dir>/labels`, with its labels files (one per shard)."""
    out: dict[Path, list[Path]] = defaultdict(list)
    for f in sorted((densify_dir / "labels").rglob("labels*.jsonl")):
        out[f.parent.relative_to(densify_dir / "labels")].append(f)
    return dict(sorted(out.items()))


def source_logs(densify_dir: Path) -> Path:
    meta = dict(line.split("=", 1) for line in (densify_dir / "campaign.txt").read_text().splitlines())
    return Path(meta["source"]) / "logs"


def labeled_runs(densify_dir: Path) -> Iterator[tuple[RunDir, tuple[StateLabels, ...]]]:
    """Every labeled run of a densify campaign, loaded against its source run, with seed shards merged."""
    logs = source_logs(densify_dir)
    for rel, files in label_files(densify_dir).items():
        run = load_run_dir(logs / rel)
        merged = merge_seed_shards(lab for f in files for lab in load_labels(f, run))
        if merged.dropped:
            warnings.warn(f"{rel}: dropped {sum(merged.dropped.values())} seed shards that matched different rules "
                          f"from the rest of their state")
        yield run, merged.labels


def gain_source(labels: StateLabels, horizon: int | None = None) -> str:
    if labels.rollouts is not None:
        return f"rollout@{horizon or labels.rollouts.horizon}"
    return "burst" if labels.base is not None else "none"


def example(labels: StateLabels, run: RunDir, horizon: int | None = None, vocab: GateVocab = DEFAULT_VOCAB) -> Data:
    data = to_data(circuit_from_qasm(labels.state.qasm), vocab)
    rule_ids = [RuleId(j) for j in range(len(labels.rules))]
    if labels.rollouts is not None:
        gains = [labels.rollout_gain(j, horizon) for j in rule_ids]
    else:
        gains = [labels.gain(j) for j in rule_ids]
    data.match = torch.tensor([[isinstance(r, RuleHit) for r in labels.rules]], dtype=torch.float32)
    data.gain = torch.tensor([[g or 0 for g in gains]], dtype=torch.float32)
    data.gain_mask = torch.tensor([[g is not None for g in gains]], dtype=torch.bool)
    data.circuit = Path(run.run.circuit).stem
    data.seed = run.run.seed
    data.state_hash = labels.state.thread.state_hash
    return data


def build(densify_dirs: list[Path], assignment: dict[str, Split], horizon: int | None = None,
          vocab: GateVocab = DEFAULT_VOCAB) -> LabeledDataset:
    """One example per distinct state; a state labeled in several runs keeps its first labeling."""
    rules: RuleSet | None = None
    source: str | None = None
    examples: dict[Split, list[Data]] = {split: [] for split in Split}
    seen: set[str] = set()
    for run, labels in (pair for d in densify_dirs for pair in labeled_runs(d)):
        if rules is None:
            rules = run.rules
        elif [r.key for r in run.rules.rules] != [r.key for r in rules.rules]:
            raise ValueError(f"{run.path} has a different rule set from the first run")
        name = Path(run.run.circuit).stem
        if name not in assignment:
            raise ValueError(f"{run.path}: circuit {name} is in no split")
        for lab in labels:
            this = gain_source(lab, horizon)
            if source is None:
                source = this
            elif this != source:
                raise ValueError(f"{run.path} has {this} gains, the dataset so far has {source}")
            if lab.state.thread.state_hash in seen:
                continue
            seen.add(lab.state.thread.state_hash)
            examples[assignment[name]].append(example(lab, run, horizon, vocab))
    if rules is None or source is None:
        raise ValueError(f"no labels under {[str(d / 'labels') for d in densify_dirs]}")
    return LabeledDataset(rules, examples, source)


def save(dataset: LabeledDataset, path: Path) -> None:
    # A plain dict, so a file written by `python -m` does not pickle classes under `__main__`.
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "rules": dataset.rules,
        "examples": {s.value: items for s, items in dataset.examples.items()},
        "gain_source": dataset.gain_source,
    }, path)


def load(path: Path) -> LabeledDataset:
    raw = torch.load(path, weights_only=False)
    return LabeledDataset(raw["rules"], {Split(k): items for k, items in raw["examples"].items()}, raw["gain_source"])


def summary(dataset: LabeledDataset) -> str:
    lines = [f"gain source: {dataset.gain_source}"]
    for split, items in dataset.examples.items():
        if not items:
            lines.append(f"{split.value}: 0 states")
            continue
        t = Targets.of(items)
        circuits = Counter(d.circuit for d in items)
        lines.append(
            f"{split.value}: {len(items)} states from {len(circuits)} circuits, "
            f"{int(t.match.sum())} matches ({t.match.float().mean().item():.2%} of rule checks), "
            f"{int(t.gain_mask.sum())} known gains, {int((t.gain[t.gain_mask] > 0).sum())} positive"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("densify_dirs", type=Path, nargs="+")
    p.add_argument("--horizon", type=int, help="rollout horizon for the gain target (default the full horizon)")
    args = p.parse_args()
    ds = build(args.densify_dirs, load_assignment(), args.horizon)
    save(ds, args.out)
    print(summary(ds))
