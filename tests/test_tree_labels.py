from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from conftest import FIXTURE_ROLLOUT_LABELS, FIXTURE_RUN, FIXTURE_TREE_LABELS
from qpolicy.data.schema import RuleHit, RuleId, RunDirError, load_labels, load_run_dir
from test_rollout_labels import _edit


def test_tree_gain_sees_the_second_move():
    first = load_labels(FIXTURE_TREE_LABELS, load_run_dir(FIXTURE_RUN))[0]
    assert first.tree is not None and (first.tree.depth, first.tree.next_depth) == (2, 3)
    assert first.tree_gain(RuleId(1), moves=1) == 0, "both first bursts end at cost 2"
    assert first.tree_gain(RuleId(1)) == 1, "after rule 1 a second move reaches 0, after no move only 1"
    assert first.rollout_gain(RuleId(1)) is None and first.gain(RuleId(1)) is None


def test_tree_gain_is_zero_for_rejected_moves_and_none_for_misses_and_timeouts():
    first, second = load_labels(FIXTURE_TREE_LABELS, load_run_dir(FIXTURE_RUN))
    assert isinstance(first.rules[3], RuleHit) and first.rules[3].tree is None
    assert first.tree_gain(RuleId(3)) == 0
    assert first.tree_gain(RuleId(0)) is None and first.tree_gain(RuleId(2)) is None
    assert second.tree_gain(RuleId(0)) is None, "the base's first burst timed out"
    with pytest.raises(ValueError):
        first.tree_gain(RuleId(1), moves=3)


def test_cached_bursts_cost_no_time():
    first = load_labels(FIXTURE_TREE_LABELS, load_run_dir(FIXTURE_RUN))[0]
    hit = first.rules[1]
    assert isinstance(hit, RuleHit) and hit.tree is not None and hit.tree.next is not None
    assert [leaf.cached for leaf in hit.tree.next] == [False, True]
    assert hit.tree.wall_ms_total() == 100 + 40 + 90


NODE = {"cost": 2, "timed_out": False, "wall_ms": 1, "hash": "0" * 16, "cached": False, "match_ms": 1, "next": []}

MALFORMED = {
    "accepted match without a tree node": _edit(0, lambda r: r["rules"][1].pop("tree")),
    "rejected match with a tree node": _edit(0, lambda r: r["rules"][3].update(tree=NODE)),
    "rule tree without the label's tree": _edit(0, lambda r: r.pop("tree")),
    "miss with a tree node": _edit(0, lambda r: r["rules"][0].update(tree=NODE)),
    "timed-out node that expands": _edit(1, lambda r: r["tree"]["base"].update(match_ms=1, next=[])),
    "finished node that does not expand": _edit(0, lambda r: r["tree"]["base"].pop("next")),
    "modes mixed in one file": _edit(1, lambda r: [r.pop("tree"), r["rules"][0].pop("tree")]),
}


@pytest.mark.parametrize("case", MALFORMED, ids=list(MALFORMED))
def test_malformed_tree_labels_rejected(case: str, tmp_path: Path):
    run = load_run_dir(FIXTURE_RUN)
    path = tmp_path / "labels.jsonl"
    shutil.copy(FIXTURE_TREE_LABELS, path)
    load_labels(path, run)
    MALFORMED[case](path)
    with pytest.raises(RunDirError):
        load_labels(path, run)


def test_reseed_defaults_to_false_and_must_agree_within_a_file(tmp_path: Path):
    run = load_run_dir(FIXTURE_RUN)
    assert all(not lab.rollouts.reseed for lab in load_labels(FIXTURE_ROLLOUT_LABELS, run) if lab.rollouts)
    path = tmp_path / "labels.jsonl"
    shutil.copy(FIXTURE_ROLLOUT_LABELS, path)
    _edit(0, lambda r: r["rollouts"].update(reseed=True))(path)
    _edit(1, lambda r: r["rollouts"].update(reseed=True))(path)
    assert all(lab.rollouts.reseed for lab in load_labels(path, run) if lab.rollouts)
    _edit(1, lambda r: r["rollouts"].update(reseed=False))(path)
    with pytest.raises(RunDirError):
        load_labels(path, run)
