"""Compare policies from a live evaluation campaign (scripts/slurm/08_online_eval.sh).

Usage: uv run python -m qpolicy.eval.online runs/eval_<name> [runs/eval_<other> ...] [--baseline uniform] [--diagnostics]

Several campaigns combine, so a policy rerun in its own campaign compares with another campaign's baseline. A run
that finished in one campaign replaces the same (policy, gate set, seed, circuit) left unfinished in another.

Each run's optimizer log gives its starting two-qubit count, every improvement with its time, and its final count.
Policies are compared circuit by circuit: for each circuit, a policy's result is its mean over seeds, and the
headline is the mean over circuits of the two-qubit reduction relative to the circuit's starting count.

With --diagnostics it also reports time to reach the baseline's result, and what the symbolic step did under each
policy, from the trajectory logs under `<campaign>/logs/<policy>/<gateset>/s<seed>/<circuit>/` (RESULTS.md findings
6 and 7).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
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


def time_to(run: Run, target: int) -> float | None:
    """When the run first reached `target` two-qubit gates, or None if it never did."""
    if run.original <= target:
        return 0.0
    return next((t for t, q in run.progress if q <= target), None)


def time_to_baseline(runs: list[Run], baseline: str, timeout: float) -> list[str]:
    """Time to reach the baseline's median final count, on circuits where the baseline makes progress. A run that
    never reaches it counts as `timeout` in the per-circuit comparison."""
    by: dict[tuple[str, str], dict[str, list[Run]]] = defaultdict(lambda: defaultdict(list))
    for r in runs:
        by[(r.gateset, r.circuit)][r.policy].append(r)
    policies = sorted({r.policy for r in runs})
    reached: dict[str, list[bool]] = defaultdict(list)
    diffs: dict[str, list[float]] = defaultdict(list)
    circuits = 0
    for ps in by.values():
        base = ps.get(baseline)
        if not base:
            continue
        target = int(statistics.median(r.final for r in base))
        if target >= base[0].original:
            continue
        circuits += 1
        median = {}
        for p in policies:
            if not ps.get(p):
                continue
            times = [time_to(r, target) for r in ps[p]]
            reached[p] += [t is not None for t in times]
            median[p] = statistics.median(timeout if t is None else t for t in times)
        for p in median:
            if p != baseline:
                diffs[p].append(median[p] - median[baseline])
    lines = [f"time to reach {baseline}'s median final count, on {circuits} circuits where {baseline} makes progress:"]
    for p in policies:
        if reached[p]:
            lines.append(f"  {p:15s} runs reaching it {sum(reached[p]) / len(reached[p]):.0%}")
    for p, d in sorted(diffs.items()):
        se = statistics.stdev(d) / len(d) ** 0.5 if len(d) > 1 else float("nan")
        lines.append(f"  {p:15s} minus {baseline}, per-circuit median time (never = {timeout:g} s): "
                     f"{statistics.mean(d):+.0f} s +- {se:.0f}; faster on {sum(x < 0 for x in d)}, "
                     f"slower on {sum(x > 0 for x in d)} of {len(d)}")
    return lines


@dataclass(frozen=True)
class StepLog:
    """What the symbolic step did in one run, from its trajectory log."""

    step_seconds: tuple[float, ...]
    step_tries: tuple[int, ...]
    moves: tuple[int, ...]
    """Rule ids of the symbolic moves that reached a burst, in order."""
    bursts: int
    states: tuple[str, ...]


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_step_log(run_dir: Path) -> StepLog:
    steps: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for a in _jsonl(run_dir / "attempts.jsonl"):
        steps[(a["state_hash"], a["step"])].append(a)
    bursts = _jsonl(run_dir / "bursts.jsonl")
    return StepLog(tuple(sum(a["wall_ms"] for a in v) / 1000 for v in steps.values()),
                   tuple(len(v) for v in steps.values()),
                   tuple(b["symb_rule_id"] for b in bursts if b.get("symb_rule_id") is not None),
                   len(bursts), tuple(x["state_hash"] for x in _jsonl(run_dir / "states.jsonl")))


def step_logs(campaigns: list[Path]) -> dict[str, list[StepLog]]:
    out: dict[str, list[StepLog]] = defaultdict(list)
    for c in campaigns:
        for d in sorted((c / "logs").glob("*/*/s*/*")):
            if (d / "attempts.jsonl").exists():
                out[d.parts[-4]].append(read_step_log(d))
    return out


def step_report(logs: dict[str, list[StepLog]]) -> list[str]:
    lines = ["symbolic step per policy: tries per step, seconds per step, moves reaching a burst per run (share of "
             "bursts), consecutive moves with the same rule, distinct rules among moves, states revisited"]
    for p in sorted(logs):
        ls = logs[p]
        tries = [t for x in ls for t in x.step_tries]
        secs = [t for x in ls for t in x.step_seconds]
        with_moves = [x for x in ls if x.moves]
        repeat = [sum(a == b for a, b in zip(x.moves, x.moves[1:])) / max(1, len(x.moves) - 1) for x in with_moves]
        distinct = [len(set(x.moves)) / len(x.moves) for x in with_moves]
        revisit = [1 - len(set(x.states)) / len(x.states) for x in ls if x.states]
        share = [len(x.moves) / x.bursts for x in ls if x.bursts]
        top = Counter(m for x in ls for m in x.moves).most_common(3)
        lines.append(f"  {p:15s} {statistics.mean(tries):5.1f}  {statistics.mean(secs):5.1f} s  "
                     f"{statistics.mean(len(x.moves) for x in ls):4.1f} ({statistics.mean(share):.0%})  "
                     f"{statistics.mean(repeat):.0%}  {statistics.mean(distinct):.0%}  {statistics.mean(revisit):.0%}  "
                     f"top rules {top}")
    return lines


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
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--timeout", type=float, default=600.0, help="run length, for runs that never reach the target")
    args = parser.parse_args()
    runs, unfinished = load_campaigns(args.campaigns)
    if not runs:
        print("no finished runs")
        return 1
    print("\n".join(report(runs, unfinished, args.baseline)))
    if args.diagnostics:
        print("\n".join(time_to_baseline(runs, args.baseline, args.timeout)))
        print("\n".join(step_report(step_logs(args.campaigns))))
    for log in unfinished:
        print(f"unfinished: {log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
