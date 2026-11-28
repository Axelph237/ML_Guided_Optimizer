"""Load and validate optimizer run directories and Densify labels written by the Qsymb fork.

This module is the only place that sees raw JSON. Everything it returns is a
frozen, typed record that the rest of `qpolicy` trusts without re-checking.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
from functools import cache, cached_property
from pathlib import Path
from typing import Any, Iterable, Literal, NewType

from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match

SCHEMA_DIR = Path(__file__).resolve().parents[3] / "schemas"

StateHash = NewType("StateHash", str)
RuleId = NewType("RuleId", int)


class RunDirError(ValueError):
    """A run directory violates the contract in `schemas/`."""

    def __init__(self, path: Path, line: int | None, message: str):
        where = f"{path}:{line}" if line is not None else str(path)
        super().__init__(f"{where}: {message}")
        self.path = path
        self.line = line


class Objective(Enum):
    TWO_Q = "TWO_Q"
    TOTAL = "TOTAL"


class RuleKind(Enum):
    MONOMIAL = "monomial"
    MATRIX = "matrix"


class Outcome(Enum):
    SKIPPED_GATES = "skipped_gates"
    NO_MATCH = "no_match"
    ACCEPTED = "accepted"
    REJECTED = "rejected"

    @property
    def matched(self) -> bool:
        return self in (Outcome.ACCEPTED, Outcome.REJECTED)


@dataclass(frozen=True)
class GateItem:
    name: str
    qubits: tuple[str, ...]
    params: tuple[str, ...]


@dataclass(frozen=True)
class SymbItem:
    """The symbolic sub-circuit slot $S$ of an anchored rule, acting on rule-local qubits `q0` to `q{max_qubits - 1}`."""

    max_qubits: int


SideItem = GateItem | SymbItem


@dataclass(frozen=True)
class Rule:
    id: RuleId
    key: str
    kind: RuleKind
    lhs: tuple[SideItem, ...]
    rhs: tuple[SideItem, ...]
    lhs_text: str
    rhs_text: str


@dataclass(frozen=True)
class RuleSet:
    gateset: str
    rules: tuple[Rule, ...]


@dataclass(frozen=True)
class RunMeta:
    run_id: str
    gateset: str
    circuit: str
    objective: Objective
    policy: str
    timeout_s: int
    temperature: float
    min_symb_size: int
    max_symb_size: int
    seed: int
    started_at: datetime


@dataclass(frozen=True)
class ThreadKey:
    """One symbolic thread: the logged state it was spawned on and the step it was spawned at."""

    state_hash: StateHash
    step: int


@dataclass(frozen=True)
class State:
    thread: ThreadKey
    cost: int
    qasm: str


@dataclass(frozen=True)
class SymbSource:
    """The accepted symbolic move whose result a burst started from."""

    step: int
    rule_id: RuleId


@dataclass(frozen=True)
class Burst:
    step: int
    cost_in: int
    cost_out: int
    timed_out: bool
    wall_ms: int
    symb: SymbSource | None


@dataclass(frozen=True)
class Missed:
    outcome: Literal[Outcome.SKIPPED_GATES, Outcome.NO_MATCH]


@dataclass(frozen=True)
class Matched:
    outcome: Literal[Outcome.ACCEPTED, Outcome.REJECTED]
    cost_after: int


@dataclass(frozen=True)
class Attempt:
    thread: ThreadKey
    attempt: int
    rule_id: RuleId
    result: Missed | Matched
    wall_ms: int

    @property
    def outcome(self) -> Outcome:
        return self.result.outcome


@dataclass(frozen=True)
class RunDir:
    path: Path
    run: RunMeta
    rules: RuleSet
    states: tuple[State, ...]
    bursts: tuple[Burst, ...]
    attempts: tuple[Attempt, ...]

    def state(self, thread: ThreadKey) -> State:
        return self._states_by_thread[thread]

    @cached_property
    def _states_by_thread(self) -> dict[ThreadKey, State]:
        return {s.thread: s for s in self.states}


@cache
def _validator(schema_name: str) -> Draft202012Validator:
    schema = json.loads((SCHEMA_DIR / schema_name).read_text())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _check(raw: Any, schema_name: str, path: Path, line: int | None) -> dict[str, Any]:
    error = best_match(_validator(schema_name).iter_errors(raw))
    if error is not None:
        loc = "/".join(str(p) for p in error.absolute_path) or "<root>"
        raise RunDirError(path, line, f"{schema_name} at {loc}: {error.message}")
    return raw


def _read_json(path: Path, schema_name: str) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RunDirError(path, None, str(exc)) from exc
    return _check(raw, schema_name, path, None)


def _read_jsonl(path: Path, schema_name: str) -> list[tuple[int, dict[str, Any]]]:
    try:
        text = path.read_text()
    except OSError as exc:
        raise RunDirError(path, None, str(exc)) from exc
    records = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RunDirError(path, lineno, str(exc)) from exc
        records.append((lineno, _check(raw, schema_name, path, lineno)))
    return records


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parse_side(raw: list[dict[str, Any]], path: Path, where: str) -> tuple[SideItem, ...]:
    items: list[SideItem] = [
        SymbItem(item["max_qubits"]) if item["op"] == "symb"
        else GateItem(item["name"], tuple(item["qubits"]), tuple(item["params"]))
        for item in raw
    ]
    n_symb = sum(isinstance(i, SymbItem) for i in items)
    if n_symb != 1:
        raise RunDirError(path, None, f"{where} has {n_symb} symb items, expected exactly 1")
    return tuple(items)


def _parse_rules(path: Path) -> RuleSet:
    raw = _read_json(path, "rules.schema.json")
    rules = []
    for index, r in enumerate(raw["rules"]):
        where = f"rules[{index}]"
        if r["id"] != index:
            raise RunDirError(path, None, f"{where}.id is {r['id']}, expected its index {index}")
        if r["key"] != _sha256(r["lhs_text"] + "\n" + r["rhs_text"]):
            raise RunDirError(path, None, f"{where}.key is not sha256(lhs_text + '\\n' + rhs_text)")
        rules.append(Rule(
            id=RuleId(index),
            key=r["key"],
            kind=RuleKind(r["kind"]),
            lhs=_parse_side(r["lhs"], path, f"{where}.lhs"),
            rhs=_parse_side(r["rhs"], path, f"{where}.rhs"),
            lhs_text=r["lhs_text"],
            rhs_text=r["rhs_text"],
        ))
    return RuleSet(gateset=raw["gateset"], rules=tuple(rules))


def _parse_run(path: Path) -> RunMeta:
    r = _read_json(path, "run.schema.json")
    try:
        started_at = datetime.fromisoformat(r["started_at"])
    except ValueError as exc:
        raise RunDirError(path, None, f"started_at: {exc}") from exc
    return RunMeta(
        run_id=r["run_id"],
        gateset=r["gateset"],
        circuit=r["circuit"],
        objective=Objective(r["objective"]),
        policy=r["policy"],
        timeout_s=r["timeout_s"],
        temperature=float(r["temperature"]),
        min_symb_size=r["min_symb_size"],
        max_symb_size=r["max_symb_size"],
        seed=r["seed"],
        started_at=started_at,
    )


_QREG = re.compile(r"qreg q\[([0-9]+)\];")


def _parse_states(path: Path) -> tuple[State, ...]:
    states: dict[ThreadKey, State] = {}
    run_qubits: int | None = None
    for lineno, r in _read_jsonl(path, "state.schema.json"):
        if r["state_hash"] != _sha256(r["qasm"]):
            raise RunDirError(path, lineno, "state_hash is not sha256(qasm)")
        thread = ThreadKey(StateHash(r["state_hash"]), r["step"])
        if thread in states:
            raise RunDirError(path, lineno, f"duplicate state {thread.state_hash} at step {thread.step}")
        num_qubits = int(_QREG.search(r["qasm"])[1])
        if run_qubits is not None and num_qubits != run_qubits:
            raise RunDirError(path, lineno, f"qreg q[{num_qubits}] differs from the run's q[{run_qubits}]")
        run_qubits = num_qubits
        states[thread] = State(thread, r["cost"], r["qasm"])
    return tuple(states.values())


def _parse_attempts(path: Path, num_rules: int, threads: set[ThreadKey]) -> tuple[Attempt, ...]:
    attempts = []
    for lineno, r in _read_jsonl(path, "attempt.schema.json"):
        if r["rule_id"] >= num_rules:
            raise RunDirError(path, lineno, f"rule_id {r['rule_id']} is not in rules.json ({num_rules} rules)")
        thread = ThreadKey(StateHash(r["state_hash"]), r["step"])
        if thread not in threads:
            raise RunDirError(path, lineno, f"no state {thread.state_hash} at step {thread.step} in states.jsonl")
        outcome = Outcome(r["outcome"])
        result = Matched(outcome, r["cost_after"]) if outcome.matched else Missed(outcome)
        attempts.append(Attempt(thread, r["attempt"], RuleId(r["rule_id"]), result, r["wall_ms"]))
    return tuple(attempts)


def _parse_bursts(path: Path, attempts: tuple[Attempt, ...]) -> tuple[Burst, ...]:
    accepted = {(a.thread.step, a.rule_id) for a in attempts if a.outcome is Outcome.ACCEPTED}
    bursts = []
    for lineno, r in _read_jsonl(path, "burst.schema.json"):
        symb = None
        if "symb_step" in r:
            symb = SymbSource(r["symb_step"], RuleId(r["symb_rule_id"]))
            if (symb.step, symb.rule_id) not in accepted:
                raise RunDirError(path, lineno, f"no accepted attempt of rule {symb.rule_id} at step {symb.step}")
        bursts.append(Burst(r["step"], r["cost_in"], r["cost_out"], r["timed_out"], r["wall_ms"], symb))
    return tuple(bursts)


def load_run_dir(path: str | Path) -> RunDir:
    root = Path(path)
    run = _parse_run(root / "run.json")
    rules = _parse_rules(root / "rules.json")
    if rules.gateset != run.gateset:
        raise RunDirError(root / "rules.json", None, f"gateset {rules.gateset!r} differs from run.json's {run.gateset!r}")
    states = _parse_states(root / "states.jsonl")
    attempts = _parse_attempts(root / "attempts.jsonl", len(rules.rules), {s.thread for s in states})
    bursts = _parse_bursts(root / "bursts.jsonl", attempts)
    return RunDir(root, run, rules, states, bursts, attempts)


class MatchOutcome(Enum):
    SKIPPED_GATES = "skipped_gates"
    NO_MATCH = "no_match"
    MATCHED = "matched"


@dataclass(frozen=True)
class BurstOutcome:
    cost_out: int
    timed_out: bool
    wall_ms: int


@dataclass(frozen=True)
class RuleMiss:
    outcome: Literal[MatchOutcome.SKIPPED_GATES, MatchOutcome.NO_MATCH]
    wall_ms: int


@dataclass(frozen=True)
class RolloutArm:
    costs: tuple[tuple[int, ...], ...]
    """`costs[i][h]`: best cost after SA iteration `h + 1` of the rollout with the labeling's `i`-th seed."""
    wall_ms: int


@dataclass(frozen=True)
class Rollouts:
    """The rollouts of a rollout labeling that start from the state with no symbolic move."""

    horizon: int
    seeds: tuple[int, ...]
    base: RolloutArm
    reseed: bool = False
    """Every iteration reseeded the optimizer from (seed, step), so arms draw the same numbers at the same step."""


@dataclass(frozen=True)
class TreeLeaf:
    """A second move in a tree labeling: `rule_id` matched the first burst's output, then one more burst left `cost`."""

    rule_id: RuleId
    cost_after: int
    cost: int
    timed_out: bool
    wall_ms: int
    hash: str
    cached: bool


@dataclass(frozen=True)
class TreeNode:
    """A first burst in a tree labeling, and every second move the optimizer would accept on its output.

    `next` and `match_ms` are None when the burst timed out, which ends the tree at this node.
    """

    cost: int
    timed_out: bool
    wall_ms: int
    hash: str
    cached: bool
    match_ms: int | None
    next: tuple[TreeLeaf, ...] | None

    def best(self, moves: int) -> int | None:
        """The lowest cost reachable from this node's input within `moves` symbolic moves (1 or 2), each followed by
        a burst. None when the first burst timed out."""
        if self.timed_out:
            return None
        if moves == 1:
            return self.cost
        assert self.next is not None
        return min([self.cost, *(leaf.cost for leaf in self.next)])

    def wall_ms_total(self) -> int:
        return self.wall_ms + (self.match_ms or 0) + sum(leaf.wall_ms for leaf in self.next or ())


@dataclass(frozen=True)
class Tree:
    """The deterministic lookahead of a tree labeling, from the state with no first move."""

    depth: int
    next_depth: int
    chunk_seed: int
    base: TreeNode


@dataclass(frozen=True)
class RuleHit:
    cost_after: int
    burst: BurstOutcome | None
    """Set exactly when the state's labels have a base burst."""
    wall_ms: int
    rollout: RolloutArm | None = None
    """In a rollout labeling, set exactly when the optimizer would accept the move (`cost_after` at most the state's cost)."""
    tree: TreeNode | None = None
    """In a tree labeling, set exactly when the optimizer would accept the move."""


@dataclass(frozen=True)
class BaseBurst:
    """The burst on the state itself in a gain labeling. Every burst on the line shares its depth and chunk seed."""

    depth: int
    chunk_seed: int
    burst: BurstOutcome


@dataclass(frozen=True)
class StateLabels:
    """Every rule tried on one state. A gain labeling adds the burst run after each match and once on the state."""

    state: State
    base: BaseBurst | None
    rules: tuple[RuleMiss | RuleHit, ...]
    rollouts: Rollouts | None = None
    tree: Tree | None = None

    def gain(self, rule_id: RuleId) -> int | None:
        """How many fewer cost units the burst leaves after applying the rule than without it.

        None in a match labeling, or when the rule did not match or either burst timed out.
        """
        label = self.rules[rule_id]
        if self.base is None or not isinstance(label, RuleHit) or label.burst is None:
            return None
        if label.burst.timed_out or self.base.burst.timed_out:
            return None
        return self.base.burst.cost_out - label.burst.cost_out

    def rollout_gain(self, rule_id: RuleId, horizon: int | None = None) -> float | None:
        """How much lower the best cost is after `horizon` SA iterations (default the full horizon) when the rollouts
        start with the rule's move instead of no move, averaged over seeds.

        0 for a match the optimizer would reject, because a rejected move leaves the state unchanged. None without
        rollouts, or when the rule did not match.
        """
        label = self.rules[rule_id]
        if self.rollouts is None or not isinstance(label, RuleHit):
            return None
        if label.rollout is None:
            return 0.0
        h = (horizon or self.rollouts.horizon) - 1
        if not 0 <= h < self.rollouts.horizon:
            raise ValueError(f"horizon {horizon} is outside 1..{self.rollouts.horizon}")
        base = self.rollouts.base.costs
        return sum(b[h] - a[h] for b, a in zip(base, label.rollout.costs)) / len(base)

    def tree_gain(self, rule_id: RuleId, moves: int = 2) -> int | None:
        """How much lower the best cost within `moves` symbolic moves (1 or 2) is when the first move is the rule's
        instead of no move, in a tree labeling.

        0 for a match the optimizer would reject. None without a tree, when the rule did not match, or when either
        side's first burst timed out.
        """
        if moves not in (1, 2):
            raise ValueError(f"moves is {moves}, the tree has 1 or 2")
        label = self.rules[rule_id]
        if self.tree is None or not isinstance(label, RuleHit):
            return None
        if label.tree is None:
            return 0
        base, arm = self.tree.base.best(moves), label.tree.best(moves)
        return None if base is None or arm is None else base - arm


def _burst_outcome(r: dict[str, Any]) -> BurstOutcome:
    return BurstOutcome(r["cost_out"], r["timed_out"], r["wall_ms"])


def _rollout_arm(r: dict[str, Any], seeds: int, horizon: int, path: Path, line: int, where: str) -> RolloutArm:
    costs = tuple(tuple(row) for row in r["costs"])
    if len(costs) != seeds or any(len(row) != horizon for row in costs):
        raise RunDirError(path, line, f"{where}.costs is not {seeds} seeds by {horizon} iterations")
    return RolloutArm(costs, r["wall_ms"])


def _tree_node(r: dict[str, Any]) -> TreeNode:
    nxt = r.get("next")
    leaves = None if nxt is None else tuple(
        TreeLeaf(RuleId(x["rule_id"]), x["cost_after"], x["cost"], x["timed_out"], x["wall_ms"], x["hash"], x["cached"])
        for x in nxt)
    return TreeNode(r["cost"], r["timed_out"], r["wall_ms"], r["hash"], r["cached"], r.get("match_ms"), leaves)


def load_labels(path: str | Path, run: RunDir) -> tuple[StateLabels, ...]:
    """Load a Densify labels.jsonl written for `run`."""
    path = Path(path)
    num_rules = len(run.rules.rules)
    first_state: dict[StateHash, State] = {}
    for state in sorted(run.states, key=lambda s: s.thread.step):
        first_state.setdefault(state.thread.state_hash, state)
    out: list[StateLabels] = []
    seen: set[StateHash] = set()
    for lineno, r in _read_jsonl(path, "labels.schema.json"):
        h = StateHash(r["state_hash"])
        state = first_state.get(h)
        if state is None:
            raise RunDirError(path, lineno, f"state {h} is not in {run.path / 'states.jsonl'}")
        if r["step"] != state.thread.step:
            raise RunDirError(path, lineno, f"step {r['step']} is not the state's first step {state.thread.step}")
        if h in seen:
            raise RunDirError(path, lineno, f"state {h} is labeled twice")
        seen.add(h)
        if len(r["rules"]) != num_rules:
            raise RunDirError(path, lineno, f"{len(r['rules'])} rule labels, run has {num_rules} rules")
        rollouts = None
        if "rollouts" in r:
            ro = r["rollouts"]
            n, horizon = len(ro["seeds"]), ro["horizon"]
            rollouts = Rollouts(horizon, tuple(ro["seeds"]), _rollout_arm(ro["base"], n, horizon, path, lineno, "rollouts.base"),
                                ro.get("reseed", False))
        tree = None
        if "tree" in r:
            t = r["tree"]
            tree = Tree(t["depth"], t["next_depth"], t["chunk_seed"], _tree_node(t["base"]))
        rules: list[RuleMiss | RuleHit] = []
        for index, rule in enumerate(r["rules"]):
            if rule["rule_id"] != index:
                raise RunDirError(path, lineno, f"rules[{index}].rule_id is {rule['rule_id']}, expected {index}")
            outcome = MatchOutcome(rule["outcome"])
            if outcome is not MatchOutcome.MATCHED:
                rules.append(RuleMiss(outcome, rule["wall_ms"]))
                continue
            arm = None
            accepted = rule["cost_after"] <= state.cost
            if tree is not None and accepted != ("tree" in rule):
                raise RunDirError(path, lineno, f"rules[{index}] has cost_after {rule['cost_after']} against state cost "
                                  f"{state.cost}, so it should {'' if accepted else 'not '}have a tree node")
            if rollouts is not None:
                if accepted != ("rollout" in rule):
                    raise RunDirError(path, lineno, f"rules[{index}] has cost_after {rule['cost_after']} against state cost "
                                      f"{state.cost}, so it should {'' if accepted else 'not '}have a rollout")
                if accepted:
                    arm = _rollout_arm(rule["rollout"], len(rollouts.seeds), rollouts.horizon, path, lineno, f"rules[{index}].rollout")
            burst = _burst_outcome(rule["burst"]) if "burst" in rule else None
            rules.append(RuleHit(rule["cost_after"], burst, rule["wall_ms"], arm, _tree_node(rule["tree"]) if "tree" in rule else None))
        base = BaseBurst(r["depth"], r["chunk_seed"], _burst_outcome(r["base"])) if "base" in r else None
        first = out[0] if out else None
        if first and ((base is None) != (first.base is None) or (rollouts is None) != (first.rollouts is None)
                      or (tree is None) != (first.tree is None)
                      or (rollouts is not None and first.rollouts is not None and rollouts.reseed != first.rollouts.reseed)):
            raise RunDirError(path, lineno, "mixes labeling modes; label a run one way")
        if out and rollouts is not None and rollouts.horizon != out[0].rollouts.horizon:
            raise RunDirError(path, lineno, f"rollout horizon {rollouts.horizon} differs from the file's first line")
        out.append(StateLabels(state, base, tuple(rules), rollouts, tree))
    return tuple(out)


@dataclass(frozen=True)
class MergedLabels:
    labels: tuple[StateLabels, ...]
    dropped: dict[StateHash, int]
    """Per state, how many seed shards were left out because they matched different rules from the majority. A state
    with no single largest group of agreeing shards is left out entirely and counts all its shards."""


def _match_signature(lab: StateLabels) -> tuple[object, ...]:
    return tuple(r.outcome if isinstance(r, RuleMiss) else (r.cost_after, r.rollout is not None) for r in lab.rules)


def _join_arms(arms: list[RolloutArm]) -> RolloutArm:
    return RolloutArm(tuple(row for a in arms for row in a.costs), sum(a.wall_ms for a in arms))


def merge_seed_shards(labels: Iterable[StateLabels]) -> MergedLabels:
    """Join the seed shards of each state (Densify -seedshard) into one labeling with all of their seeds.

    A state labeled once passes through. Shards must be rollout labelings with the same horizon and reseed flag and
    disjoint seeds. Shards that matched different rules cannot be paired seed by seed, so only the largest group of
    agreeing shards is merged and the rest are reported in `dropped`. Matching occasionally misses a rule in one
    process, so a lone odd shard should not cost the whole state. Match times add up, since every shard repeats the
    matching.
    """
    groups: dict[StateHash, list[StateLabels]] = {}
    for lab in labels:
        groups.setdefault(lab.state.thread.state_hash, []).append(lab)
    out: list[StateLabels] = []
    dropped: dict[StateHash, int] = {}
    for h, parts in groups.items():
        if len(parts) == 1:
            out.append(parts[0])
            continue
        if any(p.rollouts is None for p in parts):
            raise ValueError(f"state {h} is labeled {len(parts)} times and not as rollout seed shards")
        first = parts[0].rollouts
        assert first is not None
        if any(p.rollouts.horizon != first.horizon or p.rollouts.reseed != first.reseed for p in parts):
            raise ValueError(f"seed shards of state {h} differ in horizon or reseed")
        all_seeds = [seed for p in parts for seed in p.rollouts.seeds]
        if len(set(all_seeds)) != len(all_seeds):
            raise ValueError(f"seed shards of state {h} repeat a seed")
        by_signature: dict[tuple[object, ...], list[StateLabels]] = {}
        for p in parts:
            by_signature.setdefault(_match_signature(p), []).append(p)
        sizes = sorted((len(g) for g in by_signature.values()), reverse=True)
        if len(sizes) > 1 and sizes[0] == sizes[1]:
            dropped[h] = len(parts)
            continue
        if len(sizes) > 1:
            dropped[h] = len(parts) - sizes[0]
        parts = max(by_signature.values(), key=len)
        if len(parts) == 1:
            out.append(parts[0])
            continue
        seeds = tuple(seed for p in parts for seed in p.rollouts.seeds)
        rules: list[RuleMiss | RuleHit] = []
        for i, r in enumerate(parts[0].rules):
            walls = sum(p.rules[i].wall_ms for p in parts)
            if isinstance(r, RuleMiss):
                rules.append(replace(r, wall_ms=walls))
            else:
                arms = [p.rules[i].rollout for p in parts]
                rollout = None if r.rollout is None else _join_arms(arms)
                rules.append(replace(r, wall_ms=walls, rollout=rollout))
        rollouts = replace(first, seeds=seeds, base=_join_arms([p.rollouts.base for p in parts]))
        out.append(replace(parts[0], rules=tuple(rules), rollouts=rollouts))
    return MergedLabels(tuple(out), dropped)
