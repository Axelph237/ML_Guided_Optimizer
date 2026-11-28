from __future__ import annotations

import pytest

from conftest import FIXTURE_ROLLOUT_LABELS, FIXTURE_RUN
from qpolicy.data.schema import RuleId, StateHash, load_labels, load_run_dir
from qpolicy.eval.check_time import State, Try, gate_count, oracle, replay
from qpolicy.eval.reference import Arm, arms, leave_one_out, pick_gain, thread_gain


def test_arms_pair_each_seed_with_the_base_rollout():
    first = load_labels(FIXTURE_ROLLOUT_LABELS, load_run_dir(FIXTURE_RUN))[0]
    (arm,) = arms(first)
    assert arm.rule == 1, "rule 3 matched but would be rejected, so it has no rollout"
    assert arm.gains == (0.0, 1.0, 1.0), "base [[2,2,1],[2,1,1]] against arm [[2,1,0],[2,0,0]]"
    assert arm.se == 0.0 and arm.z == float("inf")


def test_arm_significance_and_unchanged():
    assert Arm(RuleId(0), (1.0,), 0.4).z == pytest.approx(2.5)
    assert Arm(RuleId(0), (0.0,), 0.0).unchanged and Arm(RuleId(0), (0.0,), 0.0).z == 0.0
    assert not Arm(RuleId(0), (0.5,), 0.1).unchanged


def test_policies_score_their_pick_with_ties_split():
    a, b = StateHash("a"), StateHash("b")
    states = {a: [Arm(RuleId(1), (2.0,), 0.1), Arm(RuleId(2), (0.0,), 0.1)],
              b: [Arm(RuleId(1), (1.0,), 0.1), Arm(RuleId(3), (-1.0,), 0.1)]}
    assert pick_gain(lambda h, r: 0.0, states) == pytest.approx((1.0 + 0.0) / 2), "uniform averages each state's moves"
    loo = leave_one_out(states)
    assert loo(a, RuleId(1)) == 1.0 and loo(b, RuleId(1)) == 2.0, "a rule's score comes from the other states"
    assert loo(a, RuleId(2)) == 0.0, "a rule seen nowhere else scores 0"
    assert pick_gain(loo, states) == pytest.approx((2.0 + 1.0) / 2)


def test_thread_gain_stops_at_the_first_match_within_budget():
    first = load_labels(FIXTURE_ROLLOUT_LABELS, load_run_dir(FIXTURE_RUN))[0]
    assert thread_gain(first, [0, 1, 2, 3], budget=4) == 1.0
    assert thread_gain(first, [3, 1], budget=4) == 0.0, "rule 3 matches first but is rejected"
    assert thread_gain(first, [0, 2, 1], budget=2) == 0.0, "rule 1 is past the budget"


def test_check_time_replay_counts_every_try_until_the_match():
    s = State(10, (Try(False, 5, 0, True), Try(False, 100, 0, False), Try(True, 30, 2, False), Try(True, 1, 1, False)))
    assert replay(s, [0, 1, 2, 3], budget=66) == (2, 135)
    assert replay(s, [1, 0], budget=2) == (0, 105), "nothing matched within the budget"
    assert oracle(s) == (2, 30)
    assert oracle(State(10, (Try(False, 5, 0, False),))) == (0, 0)
    assert gate_count("OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncx q[0],q[1];\nrz(0.5) q[0];\n") == 2
