"""How long rules take to check, and what that does to the symbolic step (RESULTS.md finding 8).

Usage: uv run python -m qpolicy.eval.check_time --eval runs/densify_v1 [--also runs/densify_m1]
       [--ranking rankings/c1_burst_b10.json ...] [--rules 162 287 243 ...]

Densify records each rule's check time on every labeled state. The first table summarizes those times per rule over
the --eval and --also campaigns, with the rank correlation against the state's gate count. The replay then runs the
symbolic step on the --eval states with the recorded times: rules are tried in order until one matches or the budget
runs out, and the first match's burst gain counts if the optimizer would accept it. It reports gain per step, seconds
per step and gain per minute of symbolic work for uniform order, each ranking, and an oracle that tries the
best-gaining match first (and nothing when no rule matches).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

from qpolicy.data.dataset import labeled_runs
from qpolicy.data.schema import MatchOutcome, RuleHit, RuleId
from qpolicy.eval.compare_labels import spearman
from qpolicy.eval.offline import thread_budget

DEFAULT_RULES = (162, 3, 183, 238, 282, 287, 243, 232, 276, 41, 49, 294)


@dataclass(frozen=True)
class Try:
    matched: bool
    ms: int
    gain: int
    """Burst gain if the optimizer would accept the match, else 0 (also 0 when the gain is unknown)."""
    skipped: bool


@dataclass(frozen=True)
class State:
    gates: int
    tries: tuple[Try, ...]


def gate_count(qasm: str) -> int:
    return sum(1 for line in qasm.splitlines()
               if line.strip().endswith(";") and not line.startswith(("OPENQASM", "include", "qreg", "creg")))


def load_states(densify_dir: Path) -> list[State]:
    out = []
    for _, labels in labeled_runs(densify_dir):
        for lab in labels:
            if lab.base is None:
                raise ValueError(f"{densify_dir} has no burst gains; label it with Densify -gain")
            tries = []
            for i, r in enumerate(lab.rules):
                hit = isinstance(r, RuleHit)
                gain = (lab.gain(RuleId(i)) or 0) if hit and r.cost_after <= lab.state.cost else 0
                tries.append(Try(hit, r.wall_ms, gain, not hit and r.outcome is MatchOutcome.SKIPPED_GATES))
            out.append(State(gate_count(lab.state.qasm), tuple(tries)))
    return out


def replay(state: State, order: list[int], budget: int) -> tuple[int, int]:
    """(gain, milliseconds) of one symbolic step trying rules in `order`."""
    ms = 0
    for i in order[:budget]:
        t = state.tries[i]
        ms += t.ms
        if t.matched:
            return t.gain, ms
    return 0, ms


def oracle(state: State) -> tuple[int, int]:
    hits = [t for t in state.tries if t.matched]
    if not hits:
        return 0, 0
    best = max(hits, key=lambda t: (t.gain, -t.ms))
    return best.gain, best.ms


def summarize(name: str, results: list[tuple[int, int]]) -> str:
    g = statistics.mean(x for x, _ in results)
    s = statistics.mean(y for _, y in results) / 1000
    per_minute = 60 * g / s if s else float("nan")
    return f"  {name:32s} {g:+.3f} per step   {s:6.1f} s per step   {per_minute:+7.2f} per minute"


def report(evaluate: list[State], also: list[State], rankings: list[Path], rules: list[int], samples: int = 50) -> list[str]:
    lines = [f"check time per try in ms over {len(evaluate) + len(also)} states (gate skips excluded): "
             "median, 90th percentile, max, rank correlation with gate count"]
    for j in rules:
        pts = [(s.gates, s.tries[j].ms) for s in evaluate + also if not s.tries[j].skipped]
        ms = sorted(m for _, m in pts)
        rho = spearman([g for g, _ in pts], [m for _, m in pts])
        lines.append(f"  rule {j:3d}: n {len(pts):4d}  median {statistics.median(ms):6.0f}  "
                     f"p90 {ms[int(0.9 * len(ms))]:7.0f}  max {ms[-1]:7.0f}  corr {'n/a' if rho is None else f'{rho:+.2f}'}")
    n = len(evaluate[0].tries)
    budget = thread_budget(n)
    rng = random.Random(0)
    lines.append(f"symbolic-step replay on {len(evaluate)} states, budget {budget} tries")
    uniform = []
    for s in evaluate:
        order = list(range(n))
        runs = []
        for _ in range(samples):
            rng.shuffle(order)
            runs.append(replay(s, order, budget))
        uniform.append((statistics.mean(g for g, _ in runs), statistics.mean(m for _, m in runs)))
    lines.append(summarize("uniform", uniform))
    for path in rankings:
        order = json.loads(path.read_text())["rule_ids"]
        lines.append(summarize(path.name, [replay(s, order, budget) for s in evaluate]))
    lines.append(summarize("oracle (best match first)", [oracle(s) for s in evaluate]))
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eval", type=Path, required=True, dest="evaluate")
    parser.add_argument("--also", type=Path, action="append", default=[])
    parser.add_argument("--ranking", type=Path, action="append", default=[])
    parser.add_argument("--rules", type=int, nargs="+", default=list(DEFAULT_RULES))
    args = parser.parse_args()
    evaluate = load_states(args.evaluate)
    also = [s for d in args.also for s in load_states(d)]
    print("\n".join(report(evaluate, also, args.ranking, args.rules)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
