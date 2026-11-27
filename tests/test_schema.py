from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable
from datetime import timezone
from pathlib import Path

import pytest

from conftest import FIXTURE_RUN
from qpolicy.data.schema import (
    GateItem,
    Matched,
    Missed,
    Objective,
    Outcome,
    RuleKind,
    RunDirError,
    SymbItem,
    SymbSource,
    ThreadKey,
    load_run_dir,
)


def test_fixture_run_loads():
    run = load_run_dir(FIXTURE_RUN)
    assert run.run.objective is Objective.TWO_Q
    assert run.run.started_at.tzinfo == timezone.utc
    assert run.rules.gateset == "ibmnew"
    assert [r.kind for r in run.rules.rules] == [RuleKind.MONOMIAL, RuleKind.MATRIX, RuleKind.MONOMIAL, RuleKind.MATRIX]
    assert run.rules.rules[1].lhs == (GateItem("cx", ("q0", "q1"), ()), SymbItem(2), GateItem("cx", ("q0", "q1"), ()))
    assert run.rules.rules[3].lhs[0] == SymbItem(1)
    assert [a.outcome for a in run.attempts] == [
        Outcome.SKIPPED_GATES, Outcome.NO_MATCH, Outcome.ACCEPTED, Outcome.REJECTED, Outcome.NO_MATCH,
    ]
    assert [type(a.result) for a in run.attempts] == [Missed, Missed, Matched, Matched, Missed]
    assert [a.result.cost_after for a in run.attempts if isinstance(a.result, Matched)] == [0, 1]
    assert run.state(run.attempts[3].thread).cost == 0
    assert [b.timed_out for b in run.bursts] == [False, True, False]
    assert [b.symb for b in run.bursts] == [None, SymbSource(0, 1), None]


def test_same_circuit_at_two_steps_is_two_threads():
    run = load_run_dir(FIXTURE_RUN)
    first, later = run.attempts[0].thread, run.attempts[4].thread
    assert first.state_hash == later.state_hash
    assert (first.step, later.step) == (0, 2)
    assert run.state(first) is not run.state(later)
    assert run.state(later).thread == ThreadKey(later.state_hash, 2)


def test_empty_attempts_file_loads(tmp_path: Path):
    root = tmp_path / "run"
    shutil.copytree(FIXTURE_RUN, root)
    (root / "attempts.jsonl").write_text("")
    _edit_jsonl("bursts.jsonl", 1, lambda r: (r.pop("symb_step"), r.pop("symb_rule_id")))(root)
    assert load_run_dir(root).attempts == ()


def _edit_jsonl(name: str, line: int, edit: Callable[[dict], None]) -> Callable[[Path], None]:
    def apply(root: Path) -> None:
        path = root / name
        records = [json.loads(s) for s in path.read_text().splitlines()]
        edit(records[line])
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return apply


def _edit_json(name: str, edit: Callable[[dict], None]) -> Callable[[Path], None]:
    def apply(root: Path) -> None:
        path = root / name
        doc = json.loads(path.read_text())
        edit(doc)
        path.write_text(json.dumps(doc))
    return apply


def _append_raw(name: str, text: str) -> Callable[[Path], None]:
    def apply(root: Path) -> None:
        with (root / name).open("a") as f:
            f.write(text)
    return apply


def _set_qasm(qasm: str) -> Callable[[dict], None]:
    def edit(record: dict) -> None:
        record.update(qasm=qasm, state_hash=hashlib.sha256(qasm.encode()).hexdigest())
    return edit


MALFORMED = {
    "no_match carries cost_after": ("attempts.jsonl", _edit_jsonl("attempts.jsonl", 1, lambda r: r.update(cost_after=3))),
    "accepted lacks cost_after": ("attempts.jsonl", _edit_jsonl("attempts.jsonl", 2, lambda r: r.pop("cost_after"))),
    "unknown outcome": ("attempts.jsonl", _edit_jsonl("attempts.jsonl", 0, lambda r: r.update(outcome="matched"))),
    "rule_id out of range": ("attempts.jsonl", _edit_jsonl("attempts.jsonl", 0, lambda r: r.update(rule_id=4))),
    "unknown state_hash": ("attempts.jsonl", _edit_jsonl("attempts.jsonl", 0, lambda r: r.update(state_hash="0" * 64))),
    "extra attempt field": ("attempts.jsonl", _edit_jsonl("attempts.jsonl", 0, lambda r: r.update(matched=False))),
    "state hash is not sha256(qasm)": ("states.jsonl", _edit_jsonl("states.jsonl", 0, lambda r: r.update(qasm=r["qasm"] + "x q[0];\n"))),
    "attempt lacks step": ("attempts.jsonl", _edit_jsonl("attempts.jsonl", 0, lambda r: r.pop("step"))),
    "attempt step names no logged state": ("attempts.jsonl", _edit_jsonl("attempts.jsonl", 3, lambda r: r.update(step=0))),
    "duplicate state at one step": ("states.jsonl", _edit_jsonl("states.jsonl", 2, lambda r: r.update(step=0))),
    "qasm without header": ("states.jsonl", _edit_jsonl("states.jsonl", 1, _set_qasm("rz(pi/4) q[1];\n"))),
    "qreg size changes within run": ("states.jsonl", _edit_jsonl("states.jsonl", 1, _set_qasm(
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\nrz(pi/4) q[1];\n'))),
    "negative cost": ("states.jsonl", _edit_jsonl("states.jsonl", 0, lambda r: r.update(cost=-1))),
    "rule id differs from index": ("rules.json", _edit_json("rules.json", lambda d: d["rules"][0].update(id=1))),
    "two symb items": ("rules.json", _edit_json("rules.json", lambda d: d["rules"][1]["lhs"].append({"op": "symb"}))),
    "no symb item": ("rules.json", _edit_json("rules.json", lambda d: d["rules"][0]["rhs"].pop(0))),
    "wrong rule key": ("rules.json", _edit_json("rules.json", lambda d: d["rules"][2].update(key="a" * 64))),
    "gate item extra field": ("rules.json", _edit_json("rules.json", lambda d: d["rules"][1]["lhs"][0].update(arity=2))),
    "symb item lacks max_qubits": ("rules.json", _edit_json("rules.json", lambda d: d["rules"][1]["rhs"][0].pop("max_qubits"))),
    "symb item with qubits": ("rules.json", _edit_json("rules.json", lambda d: d["rules"][1]["rhs"][0].update(qubits=["q0"]))),
    "unknown objective": ("run.json", _edit_json("run.json", lambda d: d.update(objective="DEPTH"))),
    "bad started_at": ("run.json", _edit_json("run.json", lambda d: d.update(started_at="yesterday"))),
    "gateset mismatch": ("rules.json", _edit_json("rules.json", lambda d: d.update(gateset="nam"))),
    "burst symb_rule_id without symb_step": ("bursts.jsonl", _edit_jsonl("bursts.jsonl", 1, lambda r: r.pop("symb_step"))),
    "burst symb names a rule that was not accepted": ("bursts.jsonl", _edit_jsonl("bursts.jsonl", 1, lambda r: r.update(symb_rule_id=0))),
    "burst symb names a step with no accepted move": ("bursts.jsonl", _edit_jsonl("bursts.jsonl", 1, lambda r: r.update(symb_step=1))),
    "truncated burst line": ("bursts.jsonl", _append_raw("bursts.jsonl", '{"step": 2, "cost_in": 0')),
    "missing attempts file": ("attempts.jsonl", lambda root: (root / "attempts.jsonl").unlink()),
}


@pytest.mark.parametrize("case", MALFORMED, ids=list(MALFORMED))
def test_malformed_record_rejected_at_boundary(case: str, tmp_path: Path):
    blamed_file, corrupt = MALFORMED[case]
    root = tmp_path / "run"
    shutil.copytree(FIXTURE_RUN, root)
    load_run_dir(root)
    corrupt(root)
    with pytest.raises(RunDirError) as err:
        load_run_dir(root)
    assert err.value.path.name == blamed_file
