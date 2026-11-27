"""Load every labels.jsonl of a densify campaign against its source run and summarize it.

Usage: uv run python scripts/validate_labels.py runs/densify_<name>
Reads the source collection campaign from <densify dir>/campaign.txt.
Exits 1 if any labels file fails to load.
"""
import statistics
import sys
from collections import Counter
from pathlib import Path

from qpolicy.data.schema import MatchOutcome, RuleHit, RuleId, RunDirError, load_labels, load_run_dir


def main(root: Path) -> int:
    meta = dict(line.split("=", 1) for line in (root / "campaign.txt").read_text().splitlines())
    logs = Path(meta["source"]) / "logs"
    files = sorted((root / "labels").rglob("labels.jsonl"))
    if not files:
        print(f"no labels.jsonl under {root / 'labels'}")
        return 1
    bad = 0
    outcomes: Counter[str] = Counter()
    gains: list[int] = []
    unknown_gain = 0
    state_s: list[float] = []
    for f in files:
        rel = f.parent.relative_to(root / "labels")
        try:
            labels = load_labels(f, load_run_dir(logs / rel))
        except RunDirError as exc:
            bad += 1
            print(f"FAIL {rel}: {exc}")
            continue
        hits = 0
        for lab in labels:
            ms = (lab.base.burst.wall_ms if lab.base else 0) + sum(
                r.wall_ms + (r.burst.wall_ms if isinstance(r, RuleHit) and r.burst else 0) for r in lab.rules)
            state_s.append(ms / 1000)
            for i, r in enumerate(lab.rules):
                outcomes[r.outcome.value if not isinstance(r, RuleHit) else MatchOutcome.MATCHED.value] += 1
                if isinstance(r, RuleHit):
                    hits += 1
                    g = lab.gain(RuleId(i))
                    if g is None:
                        unknown_gain += 1
                    else:
                        gains.append(g)
        print(f"ok   {rel}: {len(labels)} states, {hits} matches")
    print(f"{len(files) - bad}/{len(files)} labels files load")
    if state_s:
        print(f"seconds per state: median {statistics.median(state_s):.0f}, max {max(state_s):.0f}")
        print(f"rule outcomes: {dict(outcomes)}")
        print(f"gain over matches: {dict(sorted(Counter(gains).items()))}, unknown (timeout or no bursts) {unknown_gain}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
