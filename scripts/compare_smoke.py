"""Compare a smoke run's summary.csv with the paper's per-benchmark results.

Usage: python3 compare_smoke.py <ours/summary.csv> <paper_results/qsymb_ibmnew_results.csv>
Exits 1 if any benchmark failed or ended more than TOLERANCE two-qubit gates
worse than the paper.
"""
import csv
import sys

TOLERANCE = 1


def load(path):
    with open(path, newline="") as f:
        return {row["benchmark"]: row for row in csv.DictReader(f)}


def main(ours_path, paper_path):
    ours, paper = load(ours_path), load(paper_path)
    print(f"{'benchmark':<14}{'exit':>5}{'orig_2q':>9}{'ours_2q':>9}{'paper_2q':>10}  verdict")
    bad = 0
    for name, row in sorted(ours.items()):
        ref = paper.get(name)
        ours_2q = int(row["final_2q"]) if row["final_2q"] not in ("", "?") else None
        ref_2q = int(ref["final_2q"]) if ref else None
        ok = row["exit"] == "0" and ours_2q is not None and ref_2q is not None and ours_2q <= ref_2q + TOLERANCE
        bad += not ok
        print(f"{name:<14}{row['exit']:>5}{row['original_2q']:>9}{str(ours_2q):>9}{str(ref_2q):>10}  {'ok' if ok else 'FAIL'}")
    print(f"{len(ours) - bad}/{len(ours)} within {TOLERANCE} two-qubit gate(s) of the paper")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
