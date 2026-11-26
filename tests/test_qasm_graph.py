from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

import pytest
import torch

from conftest import BENCHMARKS
from qpolicy.data.qasm_graph import (
    DEFAULT_VOCAB,
    LAYER,
    TOUCHED,
    AngleChannel,
    Direction,
    Port,
    angle_col,
    circuit_from_qasm,
    edge_type_id,
    to_data,
)

_STATEMENT = re.compile(r"^([a-z_]\w*)\s*(?:\(([^)]*)\))?\s+(.+);$")


def reference_parse(text: str) -> tuple[int, list[tuple[str, tuple[int, ...], tuple[float, ...]]]]:
    """A line-oriented QASM reader written independently of qiskit, for the benchmark subset."""
    offsets: dict[str, int] = {}
    num_qubits = 0
    gates = []
    for raw in text.splitlines():
        line = raw.split("//")[0].strip()
        if not line or line.startswith(("OPENQASM", "include", "creg")):
            continue
        if m := re.fullmatch(r"qreg\s+(\w+)\[(\d+)\];", line):
            offsets[m[1]] = num_qubits
            num_qubits += int(m[2])
            continue
        name, params, args = _STATEMENT.fullmatch(line).groups()
        if name in ("barrier", "measure"):
            continue
        operands = [a.strip() for a in args.split(",")]
        qubits = tuple(offsets[r] + int(i) for r, i in (re.fullmatch(r"(\w+)\[(\d+)\]", a).groups() for a in operands))
        angles = tuple(float(eval(p, {"__builtins__": {}, "pi": math.pi})) for p in params.split(",")) if params else ()
        gates.append((name, qubits, angles))
    return num_qubits, gates


def reference_port(qubits: tuple[int, ...], operand: int) -> Port:
    if len(qubits) == 1:
        return Port.SINGLE
    return Port.TARGET if operand == len(qubits) - 1 else Port.CONTROL


def expected_forward_edges(num_qubits: int, gates) -> Counter:
    per_qubit: list[list[tuple[int, Port]]] = [[] for _ in range(num_qubits)]
    for i, (_, qubits, _) in enumerate(gates):
        for operand, q in enumerate(qubits):
            per_qubit[q].append((i, reference_port(qubits, operand)))
    return Counter(
        (a, b, edge_type_id(pa, pb, Direction.FORWARD))
        for wire in per_qubit
        for (a, pa), (b, pb) in zip(wire, wire[1:])
    )


def edges_with_direction(data, direction: Direction) -> Counter:
    directions = data.edge_type % len(Direction)
    keep = directions == direction
    src, dst = data.edge_index[:, keep].tolist()
    return Counter(zip(src, dst, data.edge_type[keep].tolist()))


def mirrored(forward: Counter) -> Counter:
    flipped = Counter()
    for (a, b, t), n in forward.items():
        pair = (t // len(Direction))
        src_port, dst_port = Port(pair // len(Port)), Port(pair % len(Port))
        flipped[(b, a, edge_type_id(dst_port, src_port, Direction.BACKWARD))] += n
    return flipped


@pytest.mark.parametrize("path", BENCHMARKS, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_benchmark_converts_with_file_gate_and_wire_order(path: Path):
    text = path.read_text()
    num_qubits, ref = reference_parse(text)
    graph = circuit_from_qasm(text)
    data = to_data(graph)

    assert graph.num_qubits == num_qubits
    assert data.num_nodes == len(ref)
    assert [(g.name, g.qubits) for g in graph.gates] == [(name, qubits) for name, qubits, _ in ref]
    assert (data.gate_type != DEFAULT_VOCAB.id("<unk>")).all(), "every benchmark gate is in the vocab"

    forward = edges_with_direction(data, Direction.FORWARD)
    assert forward == expected_forward_edges(num_qubits, ref)
    assert edges_with_direction(data, Direction.BACKWARD) == mirrored(forward)

    rows, cols_sin, cols_cos, thetas = [], [], [], []
    for i, (_, _, angles) in enumerate(ref):
        for slot, theta in enumerate(angles):
            rows.append(i)
            cols_sin.append(angle_col(slot, AngleChannel.SIN))
            cols_cos.append(angle_col(slot, AngleChannel.COS))
            thetas.append(theta)
    theta = torch.tensor(thetas, dtype=torch.float64)
    assert torch.allclose(data.x[rows, cols_sin].double(), torch.sin(theta), atol=1e-6)
    assert torch.allclose(data.x[rows, cols_cos].double(), torch.cos(theta), atol=1e-6)


HAND_CIRCUIT = """OPENQASM 2.0;
include "qelib1.inc";
qreg a[2];
qreg b[1];
creg c[3];
h a[0];
cx a[0],a[1];
rz(pi/4) b[0];
barrier a[0],a[1],b[0];
rz(0.3) a[1];
cx b[0],a[0];
measure a[0] -> c[0];
"""


def test_hand_circuit_layers_ports_and_flags():
    graph = circuit_from_qasm(HAND_CIRCUIT)
    assert [g.name for g in graph.gates] == ["h", "cx", "rz", "rz", "cx"]
    assert graph.layers == (0, 1, 0, 2, 2)
    assert graph.depth == 3

    data = to_data(graph, touched=[3])
    assert torch.allclose(data.x[:, LAYER], torch.tensor([0, 1 / 3, 0, 2 / 3, 2 / 3]))
    assert data.x[:, TOUCHED].tolist() == [0, 0, 0, 1, 0]
    assert to_data(graph).x[:, TOUCHED].sum() == 0, "touched defaults to 0"

    pi4 = data.x[:, angle_col(0, AngleChannel.PI4_MULTIPLE)].tolist()
    present = data.x[:, angle_col(0, AngleChannel.PRESENT)].tolist()
    assert present == [0, 0, 1, 1, 0]
    assert pi4 == [0, 0, 1, 0, 0]

    a0, a1, b0 = 0, 1, 2
    assert {(w.src, w.dst, w.qubit, w.src_port, w.dst_port) for w in graph.wires} == {
        (0, 1, a0, Port.SINGLE, Port.CONTROL),
        (1, 3, a1, Port.TARGET, Port.SINGLE),
        (2, 4, b0, Port.SINGLE, Port.CONTROL),
        (1, 4, a0, Port.CONTROL, Port.TARGET),
    }
