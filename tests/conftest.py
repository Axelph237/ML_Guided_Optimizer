from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "third_party" / "qsymb" / "qsymb_benchmarks"
FIXTURE_RUN = Path(__file__).resolve().parent / "fixtures" / "run_small"
FIXTURE_LABELS = FIXTURE_RUN.parent / "labels_small.jsonl"
FIXTURE_ROLLOUT_LABELS = FIXTURE_RUN.parent / "labels_rollout_small.jsonl"
FIXTURE_TREE_LABELS = FIXTURE_RUN.parent / "labels_tree_small.jsonl"
BENCHMARKS = sorted([*BENCH_DIR.glob("ibmnew/*.qasm"), *BENCH_DIR.glob("nam_rz/*.qasm")])


def gate_line_count(path: Path) -> int:
    return sum(
        1
        for line in path.read_text().splitlines()
        if (s := line.strip()) and not s.startswith(("OPENQASM", "include", "qreg", "creg", "barrier", "measure", "//"))
    )


@pytest.fixture(scope="session")
def largest_benchmark() -> Path:
    return max(BENCHMARKS, key=gate_line_count)


@pytest.fixture(scope="session")
def small_benchmarks() -> list[Path]:
    return sorted(BENCHMARKS, key=gate_line_count)[:3]
