from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from conftest import FIXTURE_LABELS, FIXTURE_RUN
from qpolicy.data.schema import (
    BurstOutcome,
    MatchOutcome,
    RuleHit,
    RuleId,
    RuleMiss,
    RunDirError,
    load_labels,
    load_run_dir,
)


def test_fixture_labels_load():
    run = load_run_dir(FIXTURE_RUN)
    labels = load_labels(FIXTURE_LABELS, run)
    assert [lab.state.thread.step for lab in labels] == [0, 1]
    first = labels[0]
    assert first.state is run.states[0]
    assert first.rules[1] == RuleHit(2, BurstOutcome(0, False, 100), 400)
    assert first.rules[2] == RuleMiss(MatchOutcome.SKIPPED_GATES, 0)
    assert [first.gain(RuleId(i)) for i in range(4)] == [None, 2, None, None]


def test_gain_is_unknown_when_the_base_burst_timed_out():
    labels = load_labels(FIXTURE_LABELS, load_run_dir(FIXTURE_RUN))
    assert isinstance(labels[1].rules[0], RuleHit)
    assert labels[1].gain(RuleId(0)) is None


def _drop_bursts(r: dict) -> None:
    for key in ("depth", "chunk_seed", "base"):
        r.pop(key)
    for rule in r["rules"]:
        rule.pop("burst", None)


def test_match_labeling_loads_without_gains(tmp_path: Path):
    path = tmp_path / "labels.jsonl"
    records = [json.loads(s) for s in FIXTURE_LABELS.read_text().splitlines()]
    for r in records:
        _drop_bursts(r)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    labels = load_labels(path, load_run_dir(FIXTURE_RUN))
    assert labels[0].base is None
    assert labels[0].rules[1] == RuleHit(2, None, 400)
    assert [labels[0].gain(RuleId(i)) for i in range(4)] == [None, None, None, None]


def _edit(line: int, edit: Callable[[dict], None]) -> Callable[[Path], None]:
    def apply(path: Path) -> None:
        records = [json.loads(s) for s in path.read_text().splitlines()]
        edit(records[line])
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return apply


def _duplicate_first(path: Path) -> None:
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], lines[0]]) + "\n")


MALFORMED = {
    "matched without burst": _edit(0, lambda r: r["rules"][1].pop("burst")),
    "matched without cost_after": _edit(0, lambda r: r["rules"][1].pop("cost_after")),
    "no_match with a burst": _edit(0, lambda r: r["rules"][0].update(burst={"cost_out": 0, "timed_out": False, "wall_ms": 1})),
    "attempt outcome instead of label outcome": _edit(0, lambda r: r["rules"][0].update(outcome="accepted")),
    "one rule missing": _edit(0, lambda r: r["rules"].pop()),
    "rules out of order": _edit(0, lambda r: r["rules"].reverse()),
    "state not in the run": _edit(0, lambda r: r.update(state_hash="0" * 64)),
    "step is not the state's first": _edit(0, lambda r: r.update(step=2)),
    "state labeled twice": _duplicate_first,
    "depth zero": _edit(1, lambda r: r.update(depth=0)),
    "base without depth": _edit(0, lambda r: r.pop("depth")),
    "depth without base": _edit(0, lambda r: r.pop("base")),
    "burst in a match labeling": _edit(0, lambda r: [r.pop(k) for k in ("depth", "chunk_seed", "base")]),
    "gain and match labelings mixed": _edit(1, _drop_bursts),
}


@pytest.mark.parametrize("case", MALFORMED, ids=list(MALFORMED))
def test_malformed_labels_rejected(case: str, tmp_path: Path):
    run = load_run_dir(FIXTURE_RUN)
    path = tmp_path / "labels.jsonl"
    shutil.copy(FIXTURE_LABELS, path)
    load_labels(path, run)
    MALFORMED[case](path)
    with pytest.raises(RunDirError) as err:
        load_labels(path, run)
    assert err.value.path == path
