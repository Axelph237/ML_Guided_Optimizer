"""Split benchmark circuits into train, val, and test by circuit family.

Circuits from one family (for example every gf2^n_mult size) land in the same
split, so evaluation never sees a size variant of a training circuit.

Usage: python -m qpolicy.data.splits <benchmark_dir> <out_dir>
Writes <out_dir>/splits.json and <out_dir>/{train,val,test}.txt.
"""

from __future__ import annotations

import json
import random
import re
import sys
from enum import Enum
from pathlib import Path


class Split(Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


FRACTIONS = {Split.TRAIN: 0.70, Split.VAL: 0.15, Split.TEST: 0.15}
SEED = 0

# Checked in order; the first prefix that matches names the family.
_PREFIX_FAMILIES = (
    ("heisenberg", "heisenberg"),
    ("tfim", "tfim"),
    ("xy_step", "xy"),
    ("ising", "ising"),
    ("qaoa", "qaoa"),
    ("portfolio", "portfolio"),
    ("vqe", "vqe"),
    ("qe_qft", "qft"),
    ("qft", "qft"),
    ("qpe", "qpe"),
    ("gf2^", "gf2_mult"),
    ("barenco_tof", "tof"),
    ("tof_", "tof"),
    ("qcla_adder", "adder"),
    ("rc_adder", "adder"),
    ("adder", "adder"),
    ("radd", "adder"),
    ("muliply", "multiply"),
    ("multiply", "multiply"),
    ("4mod", "mod"),
    ("mod", "mod"),
    ("qiskit-alu", "alu"),
    ("mini-alu", "alu"),
    ("alu", "alu"),
    ("4gt", "4gt"),
    ("rd", "rd"),
    ("hwb", "hwb"),
    ("ham", "ham"),
    ("sym", "sym"),
    ("one-two-three", "one-two-three"),
    ("decod", "decod"),
)
_SUFFIX = re.compile(r"([-_](v\d+|bdd|\d+))+$")


def family(name: str) -> str:
    base = name.lower().removesuffix("_nativegates_ibm_tket_8")
    for prefix, fam in _PREFIX_FAMILIES:
        if base.startswith(prefix):
            return fam
    return _SUFFIX.sub("", base)


def assign(names: list[str], seed: int = SEED) -> dict[str, Split]:
    by_family: dict[str, list[str]] = {}
    for name in names:
        by_family.setdefault(family(name), []).append(name)
    families = sorted(by_family)
    random.Random(seed).shuffle(families)

    targets = {split: frac * len(names) for split, frac in FRACTIONS.items()}
    counts = {split: 0 for split in Split}
    out: dict[str, Split] = {}
    for fam in families:
        split = max(Split, key=lambda s: targets[s] - counts[s])
        for name in by_family[fam]:
            out[name] = split
        counts[split] += len(by_family[fam])
    return out


def write(benchmark_dir: Path, out_dir: Path) -> dict[Split, list[str]]:
    names = sorted(p.stem for p in benchmark_dir.glob("*.qasm"))
    assignment = assign(names)
    groups = {split: sorted(n for n, s in assignment.items() if s is split) for split in Split}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "splits.json").write_text(json.dumps({
        "seed": SEED,
        "families": {n: family(n) for n in names},
        **{split.value: groups[split] for split in Split},
    }, indent=2) + "\n")
    for split, members in groups.items():
        (out_dir / f"{split.value}.txt").write_text("".join(f"{n}\n" for n in members))
    return groups


if __name__ == "__main__":
    groups = write(Path(sys.argv[1]), Path(sys.argv[2]))
    for split, members in groups.items():
        print(f"{split.value}: {len(members)} circuits, {len({family(n) for n in members})} families")
