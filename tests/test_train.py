from __future__ import annotations

import json
from pathlib import Path

import torch

from conftest import FIXTURE_LABELS
from qpolicy.data.dataset import LabeledDataset, Targets, build, save
from qpolicy.data.splits import Split
from qpolicy.model.policy import RulePolicy
from qpolicy.model.scorer import RuleScores
from qpolicy.train.train_supervised import TrainConfig, losses, train
from test_dataset import _campaign


def test_gain_loss_only_sees_known_gains():
    t = Targets(torch.tensor([[True, False]]), torch.tensor([[2.0, 0.0]]), torch.tensor([[True, False]]))
    exact = losses(RuleScores(torch.zeros(1, 2), torch.tensor([[2.0, 99.0]])), t)
    assert exact.gain.item() == 0
    none_known = Targets(t.match, t.gain, torch.zeros(1, 2, dtype=torch.bool))
    assert losses(RuleScores(torch.zeros(1, 2), torch.tensor([[5.0, 5.0]])), none_known).gain.item() == 0


def test_training_writes_a_checkpoint_that_reloads(tmp_path: Path):
    built = build([_campaign(tmp_path, {"ibmnew/s1/tof_3": FIXTURE_LABELS})], {"tof_3": Split.TRAIN})
    examples = built.examples[Split.TRAIN]
    path = tmp_path / "ds.pt"
    save(LabeledDataset(built.rules, {Split.TRAIN: examples, Split.VAL: examples, Split.TEST: []}, built.gain_source), path)

    out = tmp_path / "run"
    best = train(path, out, TrainConfig(epochs=2, batch_size=2, dim=16), torch.device("cpu"))
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == [1, 2]
    assert best["sampled_gain"] == max(r["sampled_gain"] for r in rows)

    ckpt = torch.load(out / "best.pt", weights_only=False)
    assert ckpt["rule_keys"] == [r.key for r in built.rules.rules]
    model = RulePolicy(ckpt["num_gate_types"], ckpt["config"]["dim"], ckpt["config"]["dropout"])
    model.load_state_dict(ckpt["model"])
