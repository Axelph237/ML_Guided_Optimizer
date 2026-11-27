from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from conftest import FIXTURE_ROLLOUT_LABELS, FIXTURE_RUN
from qpolicy.data.schema import RuleHit, RuleId, RunDirError, load_labels, load_run_dir


def test_rollout_gain_at_each_horizon():
    labels = load_labels(FIXTURE_ROLLOUT_LABELS, load_run_dir(FIXTURE_RUN))
    first = labels[0]
    assert first.rollouts is not None and first.rollouts.seeds == (11, 12)
    assert [first.rollout_gain(RuleId(1), h) for h in (1, 2, 3)] == [0.0, 1.0, 1.0]
    assert first.rollout_gain(RuleId(1)) == 1.0, "default is the full horizon"
    assert first.gain(RuleId(1)) is None, "no burst gain in a rollout labeling"


def test_rejected_match_has_zero_gain_and_misses_have_none():
    first = load_labels(FIXTURE_ROLLOUT_LABELS, load_run_dir(FIXTURE_RUN))[0]
    assert isinstance(first.rules[3], RuleHit) and first.rules[3].rollout is None
    assert first.rollout_gain(RuleId(3)) == 0.0
    assert first.rollout_gain(RuleId(0)) is None
    assert first.rollout_gain(RuleId(2)) is None
    with pytest.raises(ValueError):
        first.rollout_gain(RuleId(1), 4)


def _edit(line: int, edit: Callable[[dict], None]) -> Callable[[Path], None]:
    def apply(path: Path) -> None:
        records = [json.loads(s) for s in path.read_text().splitlines()]
        edit(records[line])
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return apply


ARM = {"costs": [[2, 2, 2], [2, 2, 2]], "wall_ms": 1}

MALFORMED = {
    "one seed missing from an arm": _edit(0, lambda r: r["rules"][1]["rollout"]["costs"].pop()),
    "an arm shorter than the horizon": _edit(0, lambda r: r["rollouts"]["base"]["costs"][0].pop()),
    "accepted match without a rollout": _edit(0, lambda r: r["rules"][1].pop("rollout")),
    "rejected match with a rollout": _edit(0, lambda r: r["rules"][3].update(rollout=ARM)),
    "rule rollout without the label's rollouts": _edit(0, lambda r: r.pop("rollouts")),
    "miss with a rollout": _edit(0, lambda r: r["rules"][0].update(rollout=ARM)),
    "modes mixed in one file": _edit(1, lambda r: [r.pop("rollouts"), r["rules"][0].pop("rollout")]),
    "horizons differ in one file": _edit(1, lambda r: [r["rollouts"].update(horizon=1),
                                                     r["rollouts"]["base"].update(costs=[[0], [0]]),
                                                     r["rules"][0]["rollout"].update(costs=[[0], [0]])]),
}


@pytest.mark.parametrize("case", MALFORMED, ids=list(MALFORMED))
def test_malformed_rollout_labels_rejected(case: str, tmp_path: Path):
    run = load_run_dir(FIXTURE_RUN)
    path = tmp_path / "labels.jsonl"
    shutil.copy(FIXTURE_ROLLOUT_LABELS, path)
    load_labels(path, run)
    MALFORMED[case](path)
    with pytest.raises(RunDirError):
        load_labels(path, run)
