"""Stage 1: train the rule policy on densify labels.

Each epoch trains on the train split, then replays the symbolic thread on the
validation split with the policy's sampler (`qpolicy.eval.offline`). The
checkpoint with the best validation mean gain per thread is kept.

Usage: python -m qpolicy.train.train_supervised <dataset.pt> <out dir> [options]
Writes <out dir>/config.json, metrics.jsonl (one line per epoch), and best.pt.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from qpolicy.data.dataset import Targets, load
from qpolicy.data.qasm_graph import DEFAULT_VOCAB
from qpolicy.data.rules import RuleBatch, rule_batch
from qpolicy.data.splits import Split
from qpolicy.eval.offline import GREEDY, PolicyReport, auroc, baseline_reports, evaluate
from qpolicy.model.policy import RulePolicy, SamplingConfig, policy_score
from qpolicy.model.scorer import RuleScores


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 40
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-2
    gain_weight: float = 1.0
    clip: float = 1.0
    dim: int = 128
    dropout: float = 0.1
    seed: int = 0


@dataclass(frozen=True)
class Losses:
    match: Tensor
    gain: Tensor

    def total(self, gain_weight: float) -> Tensor:
        return self.match + gain_weight * self.gain


def losses(scores: RuleScores, targets: Targets) -> Losses:
    """BCE on every (state, rule) pair; Huber on the gain of matches whose gain is known."""
    match = F.binary_cross_entropy_with_logits(scores.match_logit, targets.match.float())
    mask = targets.gain_mask
    gain = F.huber_loss(scores.gain[mask], targets.gain[mask]) if mask.any() else scores.gain.sum() * 0
    return Losses(match, gain)


def rules_to(rules: RuleBatch, device: torch.device) -> RuleBatch:
    return RuleBatch(rules.lhs.to(device), rules.rhs.to(device), rules.features.to(device))


@torch.no_grad()
def score_states(model: RulePolicy, examples: list[Data], rules: RuleBatch, batch_size: int, device: torch.device) -> RuleScores:
    model.eval()
    parts = [model(b.to(device), rules) for b in DataLoader(examples, batch_size=batch_size)]
    return RuleScores(torch.cat([p.match_logit for p in parts]).cpu(), torch.cat([p.gain for p in parts]).cpu())


def validate(scores: RuleScores, targets: Targets, cfg: SamplingConfig = SamplingConfig()) -> dict[str, float]:
    s = policy_score(scores, cfg.beta)
    sampled, greedy = evaluate(s, targets, cfg), evaluate(s, targets, GREEDY)
    return {
        "match_auroc": auroc(scores.match_logit, targets.match),
        **{f"sampled_{k}": v for k, v in asdict(sampled).items()},
        **{f"greedy_{k}": v for k, v in asdict(greedy).items()},
    }


def train(dataset_path: Path, out: Path, cfg: TrainConfig, device: torch.device) -> dict[str, float]:
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps({"dataset": str(dataset_path), **asdict(cfg)}, indent=2) + "\n")
    torch.manual_seed(cfg.seed)
    ds = load(dataset_path)
    train_set, val_set = ds.examples[Split.TRAIN], ds.examples[Split.VAL]
    if not val_set:
        raise ValueError(f"{dataset_path} has no validation states")
    val_targets = Targets.of(val_set)
    for name, report in baseline_reports(Targets.of(train_set), val_targets).items():
        print(report.row(name))

    rules = rules_to(rule_batch(ds.rules.rules), device)
    model = RulePolicy(len(DEFAULT_VOCAB), cfg.dim, cfg.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs * len(loader))

    best: dict[str, float] | None = None
    with (out / "metrics.jsonl").open("w") as log:
        for epoch in range(1, cfg.epochs + 1):
            t0 = time.time()
            model.train()
            sums = {"match_loss": 0.0, "gain_loss": 0.0}
            for batch in loader:
                batch = batch.to(device)
                part = losses(model(batch, rules), Targets(batch.match.bool(), batch.gain, batch.gain_mask))
                opt.zero_grad()
                part.total(cfg.gain_weight).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
                opt.step()
                sched.step()
                sums["match_loss"] += part.match.item()
                sums["gain_loss"] += part.gain.item()
            val_scores = score_states(model, val_set, rules, cfg.batch_size, device)
            val_part = losses(val_scores, val_targets)
            row = {
                "epoch": epoch,
                **{k: v / len(loader) for k, v in sums.items()},
                "val_match_loss": val_part.match.item(),
                "val_gain_loss": val_part.gain.item(),
                **validate(val_scores, val_targets),
                "seconds": time.time() - t0,
            }
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(f"epoch {epoch:3d}  loss {row['match_loss']:.4f}+{row['gain_loss']:.4f}  "
                  f"val auroc {row['match_auroc']:.3f}  "
                  + PolicyReport(row["sampled_found"], row["sampled_tries"], row["sampled_positive"], row["sampled_gain"]).row("sampled")
                  + f"  greedy gain {row['greedy_gain']:.3f}  {row['seconds']:.0f}s")
            if best is None or row["sampled_gain"] > best["sampled_gain"]:
                best = row
                torch.save({
                    "model": model.state_dict(),
                    "config": asdict(cfg),
                    "num_gate_types": len(DEFAULT_VOCAB),
                    "rule_keys": [r.key for r in ds.rules.rules],
                    "val": row,
                }, out / "best.pt")
    assert best is not None
    print(f"best epoch {best['epoch']}: sampled gain {best['sampled_gain']:.3f}, greedy gain {best['greedy_gain']:.3f}")
    return best


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    for f in fields(TrainConfig):
        p.add_argument(f"--{f.name.replace('_', '-')}", type=type(f.default), default=f.default)
    args = vars(p.parse_args())
    cfg = TrainConfig(**{f.name: args[f.name] for f in fields(TrainConfig)})
    train(args["dataset"], args["out"], cfg, torch.device(args["device"]))


if __name__ == "__main__":
    main()
