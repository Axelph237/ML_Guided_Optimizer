from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from conftest import FIXTURE_LABELS
from qpolicy.data.dataset import LabeledDataset, Targets, build, save
from qpolicy.data.splits import Split
from qpolicy.eval import ranking as ranking_mod
from qpolicy.eval.baselines import RuleRates
from test_dataset import _campaign


def test_time_aware_scores_trade_gain_against_check_time():
    rates = RuleRates(match_rate=torch.tensor([0.5, 0.5, 0.5, 0.1]), mean_gain=torch.tensor([2.0, 2.0, 0.0, 0.0]))
    s = ranking_mod.time_aware_scores(rates, [10.0, 1000.0, 1.0, 1.0])
    assert s[0] > s[1], "the same gain checked 100 times faster ranks first"
    assert s[2] > s[3], "with no gain, the rule that matches more often ranks first"
    assert s[1] > s[2], "a slow rule with gain still beats a fast rule without"


def test_rankings_list_every_rule_once_and_check_times_come_from_training_states(tmp_path: Path, monkeypatch):
    densify = _campaign(tmp_path, {"ibmnew/s1/tof_3": FIXTURE_LABELS})
    built = build([densify], {"tof_3": Split.TRAIN})
    path = tmp_path / "ds.pt"
    save(LabeledDataset(built.rules, built.examples, built.gain_source), path)
    n = len(built.rules.rules)

    plain = ranking_mod.ranking(path, beta=10.0, epsilon=0.0)
    assert sorted(plain["rule_ids"]) == list(range(n))
    assert plain["rule_keys"] == [built.rules.rules[j].key for j in plain["rule_ids"]]

    monkeypatch.setattr(ranking_mod, "load_assignment", lambda: {"tof_3": Split.TRAIN})
    timed = ranking_mod.ranking(path, beta=10.0, epsilon=0.0, time_labels=densify)
    assert sorted(timed["rule_ids"]) == list(range(n)) and timed["objective"] == "gain per check ms"

    monkeypatch.setattr(ranking_mod, "load_assignment", lambda: {"tof_3": Split.VAL})
    with pytest.raises(ValueError, match="no labeled training-split states"):
        ranking_mod.mean_check_ms(densify, n)
