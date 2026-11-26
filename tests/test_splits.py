from __future__ import annotations

from conftest import BENCH_DIR

from qpolicy.data.splits import Split, assign, family

NAMES = sorted(p.stem for p in (BENCH_DIR / "ibmnew").glob("*.qasm"))


def test_every_circuit_lands_in_exactly_one_split():
    assignment = assign(NAMES)
    assert sorted(assignment) == NAMES


def test_no_family_spans_two_splits():
    assignment = assign(NAMES)
    seen: dict[str, Split] = {}
    for name, split in assignment.items():
        assert seen.setdefault(family(name), split) is split, name


def test_split_sizes_are_near_their_targets():
    assignment = assign(NAMES)
    counts = {s: sum(1 for v in assignment.values() if v is s) for s in Split}
    assert 0.60 * len(NAMES) <= counts[Split.TRAIN] <= 0.80 * len(NAMES)
    assert counts[Split.VAL] >= 0.10 * len(NAMES)
    assert counts[Split.TEST] >= 0.10 * len(NAMES)


def test_assignment_is_deterministic():
    assert assign(NAMES) == assign(list(reversed(NAMES)))


def test_size_variants_share_a_family():
    assert family("gf2^4_mult") == family("gf2^10_mult")
    assert family("heisenberg_step_5_4") == family("heisenberg_step_50_4")
    assert family("qpeexact_nativegates_ibm_tket_8") == family("qpeinexact_nativegates_ibm_tket_8")
    assert family("barenco_tof_3") == family("tof_5")
    assert family("cm152a_212") == "cm152a"
