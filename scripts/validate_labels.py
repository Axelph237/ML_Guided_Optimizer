"""Load every labeled run of a densify campaign against its source run and summarize it.

Usage: uv run python scripts/validate_labels.py runs/densify_<name>
Reads the source collection campaign from <densify dir>/campaign.txt.
Exits 1 if any labels file fails to load.
"""
import statistics
import sys
from collections import Counter
from pathlib import Path

from qpolicy.data.dataset import label_files, source_logs
from qpolicy.data.schema import (MatchOutcome, RuleHit, RuleId, RunDirError, StateLabels, load_labels, load_run_dir,
                                 merge_seed_shards)


def state_seconds(lab: StateLabels) -> float:
    ms = lab.base.burst.wall_ms if lab.base else 0
    ms += lab.rollouts.base.wall_ms if lab.rollouts else 0
    ms += lab.tree.base.wall_ms_total() if lab.tree else 0
    for r in lab.rules:
        ms += r.wall_ms
        if isinstance(r, RuleHit):
            ms += (r.burst.wall_ms if r.burst else 0) + (r.rollout.wall_ms if r.rollout else 0)
            ms += r.tree.wall_ms_total() if r.tree else 0
    return ms / 1000


def histogram(values: list[float]) -> dict[float, int]:
    return dict(sorted(Counter(round(v, 2) for v in values).items()))


def main(root: Path) -> int:
    logs = source_logs(root)
    runs = label_files(root)
    if not runs:
        print(f"no labels files under {root / 'labels'}")
        return 1
    bad = 0
    outcomes: Counter[str] = Counter()
    burst_gains: list[int] = []
    unknown_burst = 0
    rollout_gains: dict[str, list[float]] = {"first iteration": [], "full horizon": []}
    horizon = None
    reseed = False
    tree_gains: dict[str, list[int]] = {"one move": [], "two moves": []}
    unknown_tree = 0
    bursts = cached = 0
    distinct_first: list[float] = []
    state_s: list[float] = []
    for rel, files in runs.items():
        try:
            run = load_run_dir(logs / rel)
            merged = merge_seed_shards(lab for f in files for lab in load_labels(f, run))
        except (RunDirError, ValueError) as exc:
            bad += 1
            print(f"FAIL {rel}: {exc}")
            continue
        labels = merged.labels
        if merged.dropped:
            print(f"WARN {rel}: dropped {sum(merged.dropped.values())} seed shards that matched different rules "
                  f"from the rest of their state")
        hits = 0
        for lab in labels:
            state_s.append(state_seconds(lab))
            if lab.tree is not None:
                nodes = [lab.tree.base] + [r.tree for r in lab.rules if isinstance(r, RuleHit) and r.tree]
                for n in nodes:
                    bursts += 1 + len(n.next or ())
                    cached += n.cached + sum(leaf.cached for leaf in n.next or ())
                if len(nodes) > 1:
                    distinct_first.append(len({n.hash for n in nodes[1:]}) / (len(nodes) - 1))
            for i, r in enumerate(lab.rules):
                outcomes[r.outcome.value if not isinstance(r, RuleHit) else MatchOutcome.MATCHED.value] += 1
                if not isinstance(r, RuleHit):
                    continue
                hits += 1
                if lab.base is not None:
                    g = lab.gain(RuleId(i))
                    if g is None:
                        unknown_burst += 1
                    else:
                        burst_gains.append(g)
                if lab.tree is not None:
                    g1, g2 = lab.tree_gain(RuleId(i), 1), lab.tree_gain(RuleId(i))
                    if g1 is None or g2 is None:
                        unknown_tree += 1
                    else:
                        tree_gains["one move"].append(g1)
                        tree_gains["two moves"].append(g2)
                if lab.rollouts is not None:
                    horizon = lab.rollouts.horizon
                    reseed = lab.rollouts.reseed
                    rollout_gains["first iteration"].append(lab.rollout_gain(RuleId(i), 1))
                    rollout_gains["full horizon"].append(lab.rollout_gain(RuleId(i)))
        print(f"ok   {rel}: {len(labels)} states in {len(files)} files, {hits} matches")
    print(f"{len(runs) - bad}/{len(runs)} labeled runs load")
    if state_s:
        print(f"seconds per state: median {statistics.median(state_s):.0f}, max {max(state_s):.0f}, "
              f"total {sum(state_s) / 3600:.1f} h")
        print(f"rule outcomes: {dict(outcomes)}")
        if burst_gains or unknown_burst:
            print(f"burst gain over matches: {dict(sorted(Counter(burst_gains).items()))}, unknown (timeout) {unknown_burst}")
        for name, values in rollout_gains.items():
            if values:
                positive = sum(v > 0 for v in values)
                print(f"rollout gain, {name} (horizon {horizon}{', reseeded' if reseed else ''}): "
                      f"mean {statistics.mean(values):.3f}, {positive}/{len(values)} positive, histogram {histogram(values)}")
        for name, ints in tree_gains.items():
            if ints:
                positive = sum(v > 0 for v in ints)
                print(f"tree gain, {name}: mean {statistics.mean(ints):.3f}, {positive}/{len(ints)} positive, "
                      f"histogram {dict(sorted(Counter(ints).items()))}, unknown (timeout) {unknown_tree}")
        if bursts:
            print(f"tree bursts: {bursts}, {cached} reused from cache ({cached / bursts:.0%})")
        if distinct_first:
            print(f"distinct first-move outputs per state: mean {statistics.mean(distinct_first):.0%} of accepted moves")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
