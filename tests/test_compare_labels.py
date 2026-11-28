from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from conftest import FIXTURE_ROLLOUT_LABELS, FIXTURE_RUN, FIXTURE_TREE_LABELS
from qpolicy.data.schema import RolloutArm, RuleHit, load_labels, load_run_dir
from qpolicy.eval.compare_labels import agreement, describe, load_campaign, ranks, rollout_noise, spearman
from test_dataset import _campaign


def test_ranks_average_ties():
    assert ranks([3.0, 1.0, 3.0, 2.0]) == [2.5, 0.0, 2.5, 1.0]
    assert spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 1, 1], [1, 2, 3]) is None


def test_noise_separates_seed_spread_from_arm_spread():
    lab = load_labels(FIXTURE_ROLLOUT_LABELS, load_run_dir(FIXTURE_RUN))[0]
    base = RolloutArm(((5, 5), (5, 5)), 1)
    same = RolloutArm(((5, 5), (5, 5)), 1)
    better = RolloutArm(((5, 3), (5, 3)), 1)
    rules = list(lab.rules)
    rules[1] = replace(rules[1], rollout=same)
    rules[3] = replace(rules[3], rollout=better)
    noise = rollout_noise(replace(lab, rules=tuple(rules), rollouts=replace(lab.rollouts, base=base)))
    assert noise is not None
    assert noise.seed_only == 0, "every arm gives the same result on both seeds"
    assert noise.between == pytest.approx(1.0), "arm gains 0 and 2"
    assert noise.identical == 0.5


def test_campaigns_join_on_state_hash(tmp_path: Path):
    rollouts = load_campaign(_campaign(tmp_path / "r", {"ibmnew/s1/tof_3": FIXTURE_ROLLOUT_LABELS}))
    tree = load_campaign(_campaign(tmp_path / "t", {"ibmnew/s1/tof_3": FIXTURE_TREE_LABELS}))
    assert (rollouts.mode, tree.mode) == ("rollouts", "tree")
    assert describe(tree)[0].startswith("densify (tree): 2 states")
    head = agreement(rollouts, tree)[0]
    assert "2 shared states, 1 moves with both gains" in head, "the second state's tree base timed out"


def test_a_campaign_must_use_one_mode(tmp_path: Path):
    root = _campaign(tmp_path, {"ibmnew/s1/tof_3": FIXTURE_ROLLOUT_LABELS, "ibmnew/s2/tof_3": FIXTURE_TREE_LABELS})
    with pytest.raises(ValueError, match="mixes labeling modes"):
        load_campaign(root)


def test_split_half_and_best_agreement():
    from qpolicy.eval.compare_labels import best_agreement, split_half
    lab = load_labels(FIXTURE_ROLLOUT_LABELS, load_run_dir(FIXTURE_RUN))[0]
    rules = list(lab.rules)
    rules[1] = replace(rules[1], rollout=RolloutArm(((5, 4), (5, 3)), 1))
    rules[3] = replace(rules[3], rollout=RolloutArm(((5, 5), (5, 5)), 1))
    halves = split_half(replace(lab, rules=tuple(rules), rollouts=replace(lab.rollouts, base=RolloutArm(((5, 5), (5, 5)), 1))))
    assert halves == ([1.0, 0.0], [2.0, 0.0])
    assert best_agreement([1.0, 0.0], [2.0, 0.0]) == (1.0, 0.5)
    assert best_agreement([1.0, 1.0, 0.0], [0.0, 3.0, 3.0]) == (0.5, 2 / 3), "a's tie is split; one of two is b's best"
    assert best_agreement([1.0, 1.0], [0.0, 1.0]) is None
    assert best_agreement([0.0, 1.0, 1.0], [5.0, 4.0, 0.0]) == (0.0, 1 / 3), "a's ties both miss b's single best"
    assert best_agreement([5.0, 4.0, 0.0], [0.0, 1.0, 1.0]) == (0.0, 2 / 3), "the reverse direction differs"
