"""Load every run directory under a folder with qpolicy and summarize it.

Usage: uv run python scripts/validate_runs.py runs/forklog_<jobid>/logs
Exits 1 if any run directory fails to load or convert.
"""
import sys
from collections import Counter
from pathlib import Path

from qpolicy.data.qasm_graph import circuit_from_qasm, to_data
from qpolicy.data.schema import RunDirError, load_run_dir


def main(root: Path) -> int:
    dirs = sorted(p.parent for p in root.rglob("run.json"))
    if not dirs:
        print(f"no run directories under {root}")
        return 1
    bad = 0
    for d in dirs:
        try:
            run = load_run_dir(d)
            for state in run.states:
                to_data(circuit_from_qasm(state.qasm))
        except RunDirError as exc:
            bad += 1
            print(f"FAIL {d.relative_to(root)}: {exc}")
            continue
        outcomes = Counter(a.outcome.value for a in run.attempts)
        print(f"ok   {d.relative_to(root)}: {len(run.rules.rules)} rules, {len(run.states)} states, "
              f"{len(run.bursts)} bursts, {len(run.attempts)} attempts {dict(outcomes)}")
    print(f"{len(dirs) - bad}/{len(dirs)} run directories load and convert")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
