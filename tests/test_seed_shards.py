from __future__ import annotations

from dataclasses import replace

import pytest

from conftest import FIXTURE_LABELS, FIXTURE_ROLLOUT_LABELS, FIXTURE_RUN
from qpolicy.data.schema import RolloutArm, RuleHit, RuleId, StateLabels, load_labels, load_run_dir, merge_seed_shards


def _shard(lab: StateLabels, seed: int) -> StateLabels:
    """The part of a rollout labeling that seed index `seed` alone would have produced."""
    def arm(a: RolloutArm) -> RolloutArm:
        return RolloutArm((a.costs[seed],), a.wall_ms // 2)
    rules = tuple(replace(r, rollout=arm(r.rollout)) if isinstance(r, RuleHit) and r.rollout else r for r in lab.rules)
    rollouts = replace(lab.rollouts, seeds=(lab.rollouts.seeds[seed],), base=arm(lab.rollouts.base))
    return replace(lab, rules=rules, rollouts=rollouts)


def test_seed_shards_merge_back_into_the_full_labeling():
    labels = load_labels(FIXTURE_ROLLOUT_LABELS, load_run_dir(FIXTURE_RUN))
    shards = [_shard(lab, s) for s in (0, 1) for lab in labels]
    merged = merge_seed_shards(shards)
    assert merged.dropped == {}
    assert [m.state for m in merged.labels] == [lab.state for lab in labels]
    for m, lab in zip(merged.labels, labels):
        assert m.rollouts.seeds == lab.rollouts.seeds
        assert [m.rollout_gain(RuleId(i)) for i in range(4)] == [lab.rollout_gain(RuleId(i)) for i in range(4)]
    assert merged.labels[0].rules[0].wall_ms == 2 * labels[0].rules[0].wall_ms, "every shard repeats the matching"


def _odd(lab: StateLabels) -> StateLabels:
    rules = list(lab.rules)
    rules[3] = replace(rules[3], cost_after=1)
    return replace(lab, rules=tuple(rules))


def _reseeded(lab: StateLabels, seed: int) -> StateLabels:
    return replace(lab, rollouts=replace(lab.rollouts, seeds=(seed,)))


def test_a_minority_shard_that_matched_differently_is_dropped():
    first = load_labels(FIXTURE_ROLLOUT_LABELS, load_run_dir(FIXTURE_RUN))[0]
    a, b = _shard(first, 0), _shard(first, 1)
    merged = merge_seed_shards([a, b, _odd(_reseeded(a, 99))])
    assert merged.dropped == {first.state.thread.state_hash: 1}
    assert merged.labels[0].rollouts.seeds == first.rollouts.seeds


def test_a_state_with_no_majority_is_dropped():
    first = load_labels(FIXTURE_ROLLOUT_LABELS, load_run_dir(FIXTURE_RUN))[0]
    merged = merge_seed_shards([_shard(first, 0), _odd(_shard(first, 1))])
    assert merged.labels == () and merged.dropped == {first.state.thread.state_hash: 2}


def test_repeated_seeds_and_non_rollout_duplicates_are_errors():
    first = load_labels(FIXTURE_ROLLOUT_LABELS, load_run_dir(FIXTURE_RUN))[0]
    with pytest.raises(ValueError, match="repeat a seed"):
        merge_seed_shards([_shard(first, 0), _shard(first, 0)])
    gain = load_labels(FIXTURE_LABELS, load_run_dir(FIXTURE_RUN))[0]
    with pytest.raises(ValueError, match="not as rollout seed shards"):
        merge_seed_shards([gain, gain])
