from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch

from conftest import FIXTURE_LABELS, FIXTURE_ROLLOUT_LABELS, FIXTURE_RUN
from qpolicy.data.dataset import build, load, load_assignment, save
from qpolicy.data.splits import Split

ASSIGNMENT = {"tof_3": Split.VAL}


def _campaign(root: Path, runs: dict[str, Path], name: str = "labels.jsonl") -> Path:
    """A densify dir whose source campaign holds a copy of the fixture run under each relative path."""
    source = root / "collect"
    densify = root / "densify"
    for rel, labels in runs.items():
        shutil.copytree(FIXTURE_RUN, source / "logs" / rel)
        (densify / "labels" / rel).mkdir(parents=True)
        shutil.copy(labels, densify / "labels" / rel / name)
    (densify / "campaign.txt").write_text(f"source={source}\nstates_per_run=8\n")
    return densify


def test_targets_follow_the_labels(tmp_path: Path):
    ds = build([_campaign(tmp_path, {"ibmnew/s1/tof_3": FIXTURE_LABELS})], ASSIGNMENT)
    assert [len(ds.examples[s]) for s in Split] == [0, 2, 0]
    first, second = ds.examples[Split.VAL]
    assert first.match.tolist() == [[0, 1, 0, 0]]
    assert first.gain_mask.tolist() == [[False, True, False, False]]
    assert first.gain.tolist() == [[0, 2, 0, 0]]
    assert second.match.tolist() == [[1, 0, 0, 0]]
    assert not second.gain_mask.any(), "the base burst timed out, so no gain is known"
    assert first.circuit == "tof_3" and first.seed == 30


def test_batch_stacks_targets_like_rule_scores(tmp_path: Path):
    ds = build([_campaign(tmp_path, {"ibmnew/s1/tof_3": FIXTURE_LABELS})], ASSIGNMENT)
    batch = Batch.from_data_list(ds.examples[Split.VAL])
    assert batch.match.shape == batch.gain.shape == batch.gain_mask.shape == (2, 4)
    assert batch.num_graphs == 2


def test_a_state_labeled_in_two_runs_is_kept_once(tmp_path: Path):
    ds = build([_campaign(tmp_path, {"ibmnew/s1/tof_3": FIXTURE_LABELS, "ibmnew/s2/tof_3": FIXTURE_LABELS})], ASSIGNMENT)
    assert len(ds.examples[Split.VAL]) == 2


def test_campaigns_combine_and_share_the_dedupe(tmp_path: Path):
    a = _campaign(tmp_path / "a", {"ibmnew/s1/tof_3": FIXTURE_LABELS})
    b = _campaign(tmp_path / "b", {"ibmnew/s1/tof_3": FIXTURE_LABELS})
    assert len(build([a, b], ASSIGNMENT).examples[Split.VAL]) == 2


def test_rollout_gains_become_the_target(tmp_path: Path):
    ds = build([_campaign(tmp_path, {"ibmnew/s1/tof_3": FIXTURE_ROLLOUT_LABELS})], ASSIGNMENT)
    assert ds.gain_source == "rollout@3"
    first = ds.examples[Split.VAL][0]
    assert first.gain_mask.tolist() == [[False, True, False, True]], "a rejected match has a known gain of 0"
    assert first.gain.tolist() == [[0, 1, 0, 0]]
    short = build([_campaign(tmp_path / "h1", {"ibmnew/s1/tof_3": FIXTURE_ROLLOUT_LABELS})], ASSIGNMENT, horizon=1)
    assert short.gain_source == "rollout@1"
    assert short.examples[Split.VAL][0].gain.tolist() == [[0, 0, 0, 0]]


def test_one_gain_source_per_dataset(tmp_path: Path):
    a = _campaign(tmp_path / "a", {"ibmnew/s1/tof_3": FIXTURE_LABELS})
    b = _campaign(tmp_path / "b", {"ibmnew/s2/tof_3": FIXTURE_ROLLOUT_LABELS})
    with pytest.raises(ValueError, match="gains"):
        build([b, a], ASSIGNMENT)


def test_shard_files_of_one_run_are_read_together(tmp_path: Path):
    densify = _campaign(tmp_path, {"ibmnew/s1/tof_3": FIXTURE_LABELS}, name="labels_0.jsonl")
    lines = (densify / "labels" / "ibmnew" / "s1" / "tof_3" / "labels_0.jsonl").read_text().splitlines()
    (densify / "labels" / "ibmnew" / "s1" / "tof_3" / "labels_0.jsonl").write_text(lines[0] + "\n")
    (densify / "labels" / "ibmnew" / "s1" / "tof_3" / "labels_1.jsonl").write_text(lines[1] + "\n")
    assert len(build([densify], ASSIGNMENT).examples[Split.VAL]) == 2


def test_runs_must_share_one_rule_set(tmp_path: Path):
    densify = _campaign(tmp_path, {"ibmnew/s1/tof_3": FIXTURE_LABELS, "ibmnew/s2/tof_3": FIXTURE_LABELS})
    rules_path = tmp_path / "collect" / "logs" / "ibmnew" / "s2" / "tof_3" / "rules.json"
    rules = json.loads(rules_path.read_text())
    rules["rules"][0], rules["rules"][1] = rules["rules"][1], rules["rules"][0]
    for i, r in enumerate(rules["rules"]):
        r["id"] = i
    rules_path.write_text(json.dumps(rules))
    with pytest.raises(ValueError, match="different rule set"):
        build([densify], ASSIGNMENT)


def test_circuit_outside_every_split_is_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="in no split"):
        build([_campaign(tmp_path, {"ibmnew/s1/tof_3": FIXTURE_LABELS})], {})


def test_save_load_round_trip(tmp_path: Path):
    ds = build([_campaign(tmp_path, {"ibmnew/s1/tof_3": FIXTURE_LABELS})], ASSIGNMENT)
    save(ds, tmp_path / "out" / "ds.pt")
    back = load(tmp_path / "out" / "ds.pt")
    assert back.rules == ds.rules
    assert torch.equal(back.examples[Split.VAL][0].gain, ds.examples[Split.VAL][0].gain)


def test_file_written_by_the_cli_loads(tmp_path: Path):
    out = tmp_path / "ds.pt"
    densify = _campaign(tmp_path, {"ibmnew/s1/4_49_16": FIXTURE_LABELS})
    run_json = tmp_path / "collect" / "logs" / "ibmnew" / "s1" / "4_49_16" / "run.json"
    run_json.write_text(run_json.read_text().replace("tof_3.qasm", "4_49_16.qasm"))
    subprocess.run([sys.executable, "-m", "qpolicy.data.dataset", str(out), str(densify)], check=True, capture_output=True)
    assert len(load(out).examples[Split.TRAIN]) == 2


def test_committed_splits_cover_every_benchmark_once():
    assignment = load_assignment()
    assert len(assignment) == 135
    assert Counter(assignment.values()) == {Split.TRAIN: 99, Split.VAL: 20, Split.TEST: 16}
