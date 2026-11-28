"""Compare policies from a live evaluation campaign (scripts/slurm/08_online_eval.sh).

Usage: uv run python -m qpolicy.eval.online runs/eval_<name> [runs/eval_<other> ...] [--baseline uniform]

Several campaigns combine, so a policy rerun in its own campaign compares with another campaign's baseline. A run
that finished in one campaign replaces the same (policy, gate set, seed, circuit) left unfinished in another.

Each run's optimizer log gives its starting two-qubit count, every improvement with its time, and its final count.
Policies are compared circuit by circuit: for each circuit, a policy's result is its mean over seeds, and the
headline is the mean over circuits of the two-qubit reduction relative to the circuit's starting count.
"""
from __future__ import annotations

import argparse
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

PROGRESS = re.compile(r"^Progress 2q: (\d+) \(total \d+\) at ([\d.]+)s$")
ORIGINAL = re.compile(r"^Original 2q: (\d+)$")
FINAL = re.compile(r"^Final 2q: (\d+)$")
CHECKPOINTS = (60, 120, 300, 600)


@dataclass(frozen=True)
class Run:
    policy: str
    gateset: str
    seed: str
    circuit: str
    original: int
    final: int
    progress: tuple[tuple[float, int], ...]
    """(seconds, two-qubit count) at every improvement, in time order."""

    def best_at(self, seconds: float) -> int:
        """The best two-qubit count reached by `seconds` into the run."""
        return min([self.original, *(q for t, q in self.progress if t <= seconds)])

    def reduction(self, count: int) -> float:
        return (self.original - count) / self.original if self.original else 0.0


def parse_log(path: Path) -> tuple[int | None, int | None, tuple[tuple[float, int], ...]]:
    original = final = None
    progress: list[tuple[float, int]] = []
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if m := PROGRESS.match(line):
            progress.append((float(m.group(2)), int(m.group(1))))
        elif m := ORIGINAL.match(line):
            original = int(m.group(1))
        elif m := FINAL.match(line):
            final = int(m.group(1))
    return original, final, tuple(sorted(progress))


def load_runs(campaign: Path) -> tuple[list[Run], list[Path]]:
    """Every finished run under `<campaign>/out/<policy>/<gateset>/s<seed>/<circuit>/<circuit>.log`, and the logs
    of runs that did not report a final count."""
    runs: list[Run] = []
    unfinished: list[Path] = []
    for log in sorted((campaign / "out").glob("*/*/s*/*/*.log")):
        circuit_dir = log.parent
        if log.name != f"{circuit_dir.name}.log":
            continue
        policy, gateset, seed = circuit_dir.parts[-4], circuit_dir.parts[-3], circuit_dir.parts[-2].removeprefix("s")
        original, final, progress = parse_log(log)
        if original is None or final is None:
            unfinished.append(log)
            continue
        runs.append(Run(policy, gateset, seed, circuit_dir.name, original, final, progress))
    return runs, unfinished


def load_campaigns(campaigns: list[Path]) -> tuple[list[Run], list[Path]]:
    runs: list[Run] = []
    unfinished: list[Path] = []
    for c in campaigns:
        r, u = load_runs(c)
        runs += r
        unfinished += u
    keys = [(r.policy, r.gateset, r.seed, r.circuit) for r in runs]
    if len(set(keys)) != len(keys):
        raise ValueError("the same (policy, gate set, seed, circuit) finished in more than one campaign")
    done = set(keys)

    def key(log: Path) -> tuple[str, str, str, str]:
        d = log.parent
        return d.parts[-4], d.parts[-3], d.parts[-2].removeprefix("s"), d.name

    return runs, [log for log in unfinished if key(log) not in done]


def by_circuit(runs: list[Run], value) -> dict[str, dict[tuple[str, str], float]]:
    """policy -> (gateset, circuit) -> mean over seeds of `value(run)`."""
    acc: dict[str, dict[tuple[str, str], list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in runs:
        acc[r.policy][(r.gateset, r.circuit)].append(value(r))
    return {p: {c: statistics.mean(v) for c, v in cs.items()} for p, cs in acc.items()}


def paired(a: dict[tuple[str, str], float], b: dict[tuple[str, str], float]) -> list[float]:
    return [a[c] - b[c] for c in sorted(a.keys() & b.keys())]


def mean_se(values: list[float]) -> str:
    if len(values) < 2:
        return f"{statistics.mean(values):+.4f}" if values else "n/a"
    return f"{statistics.mean(values):+.4f} +- {statistics.stdev(values) / len(values) ** 0.5:.4f}"


def report(runs: list[Run], unfinished: list[Path], baseline: str) -> list[str]:
    policies = sorted({r.policy for r in runs})
    counts = defaultdict(int)
    for r in runs:
        counts[r.policy] += 1
    lines = [f"{len(runs)} finished runs ({', '.join(f'{p}: {counts[p]}' for p in policies)}), {len(unfinished)} unfinished"]
    final = by_circuit(runs, lambda r: r.reduction(r.final))
    lines.append("mean two-qubit reduction at the end of the run (mean over circuits of each circuit's mean over seeds):")
    for p in policies:
        lines.append(f"  {p:10s} {statistics.mean(final[p].values()):.2%} over {len(final[p])} circuits")
    for t in CHECKPOINTS:
        at = by_circuit(runs, lambda r, t=t: r.reduction(r.best_at(t)))
        lines.append(f"  at {t:4d}s: " + ", ".join(f"{p} {statistics.mean(at[p].values()):.2%}" for p in policies))
    if baseline in final:
        two_q = by_circuit(runs, lambda r: float(r.final))
        for p in policies:
            if p == baseline:
                continue
            d = paired(final[p], final[baseline])
            q = paired(two_q[p], two_q[baseline])
            wins = sum(x < 0 for x in q)
            losses = sum(x > 0 for x in q)
            lines.append(f"{p} vs {baseline}: reduction difference {mean_se(d)} per circuit, final two-qubit gates "
                         f"{mean_se(q)}; fewer gates on {wins}, more on {losses}, equal on {len(q) - wins - losses} "
                         f"of {len(q)} circuits")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaigns", type=Path, nargs="+")
    parser.add_argument("--baseline", default="uniform")
    args = parser.parse_args()
    runs, unfinished = load_campaigns(args.campaigns)
    if not runs:
        print("no finished runs")
        return 1
    print("\n".join(report(runs, unfinished, args.baseline)))
    for log in unfinished:
        print(f"unfinished: {log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
