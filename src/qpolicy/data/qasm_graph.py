"""Circuits as gate graphs.

A `CircuitGraph` is a gate sequence in circuit order plus the derived wire
structure: each gate's layer and one `WireEdge` per pair of consecutive gates
on a qubit. Circuits parsed from QASM and rule sides (see `rules.py`) share this
type, so they share the featurization in `to_data`.

Node feature layout of `Data.x` (float, `NUM_NODE_FEATURES` columns):

| columns | meaning |
|---|---|
| `ARITY` | number of qubit operands |
| `angle_col(k, c)` for `k < MAX_ANGLES` | per angle slot `k`, channel `c` in `AngleChannel` |
| `LAYER` | layer index divided by circuit depth, in $[0, 1)$ |
| `TOUCHED` | 1 if the last rewrite touched the gate, else 0 |

`Data.gate_type` holds the `GateVocab` id of each node. `Data.edge_type` holds
`edge_type_id(src_port, dst_port, direction)` for each directed edge.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
import torch
from qiskit import qasm2
from torch_geometric.data import Data

UNK = "<unk>"
SYMB = "<symb>"

SKIPPED_OPS = frozenset({"barrier", "measure"})

KNOWN_GATES = (
    "rz", "sx", "x", "cx", "h",
    "id", "y", "z", "s", "sdg", "t", "tdg", "sxdg",
    "rx", "ry", "p", "u1", "u2", "u3", "u",
    "cz", "cy", "ch", "swap", "ccx", "cswap", "crz", "cp", "cu1", "cu3", "rzz", "rxx", "ecr",
    "gpi", "gpi2", "vz", "ms",
)


@dataclass(frozen=True)
class GateVocab:
    """Gate-name to id map. Id 0 is `UNK`, id 1 is the rule slot `SYMB`."""

    names: tuple[str, ...]
    _index: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_index", {n: i for i, n in enumerate(self.names)})

    @classmethod
    def of(cls, gate_names: Iterable[str]) -> GateVocab:
        return cls((UNK, SYMB, *gate_names))

    def id(self, name: str) -> int:
        return self._index.get(name, 0)

    def __len__(self) -> int:
        return len(self.names)


DEFAULT_VOCAB = GateVocab.of(KNOWN_GATES)


class Port(IntEnum):
    SINGLE = 0
    CONTROL = 1
    TARGET = 2
    SYMB = 3


class Direction(IntEnum):
    FORWARD = 0
    BACKWARD = 1


NUM_EDGE_TYPES = len(Port) * len(Port) * len(Direction)


def edge_type_id(src_port: Port, dst_port: Port, direction: Direction) -> int:
    return (src_port * len(Port) + dst_port) * len(Direction) + direction


class AngleChannel(IntEnum):
    SIN = 0
    COS = 1
    PRESENT = 2
    SYMBOLIC = 3
    PI4_MULTIPLE = 4


MAX_ANGLES = 3
ARITY = 0


def angle_col(slot: int, channel: AngleChannel) -> int:
    return 1 + slot * len(AngleChannel) + channel


LAYER = 1 + MAX_ANGLES * len(AngleChannel)
TOUCHED = LAYER + 1
NUM_NODE_FEATURES = TOUCHED + 1

Angle = float | None
"""A numeric angle in radians, or None for a symbolic angle (rule sides only)."""


@dataclass(frozen=True)
class GateNode:
    name: str
    qubits: tuple[int, ...]
    angles: tuple[Angle, ...] = ()

    def port(self, operand: int) -> Port:
        if self.name == SYMB:
            return Port.SYMB
        if len(self.qubits) == 1:
            return Port.SINGLE
        return Port.TARGET if operand == len(self.qubits) - 1 else Port.CONTROL


@dataclass(frozen=True)
class WireEdge:
    """Gate `src` is the gate immediately before gate `dst` on `qubit`."""

    src: int
    dst: int
    qubit: int
    src_port: Port
    dst_port: Port


@dataclass(frozen=True)
class CircuitGraph:
    num_qubits: int
    gates: tuple[GateNode, ...]
    layers: tuple[int, ...]
    depth: int
    wires: tuple[WireEdge, ...]


def build_graph(num_qubits: int, gates: Sequence[GateNode]) -> CircuitGraph:
    last_gate: list[int | None] = [None] * num_qubits
    last_port: list[Port] = [Port.SINGLE] * num_qubits
    qubit_layer = [0] * num_qubits
    layers: list[int] = []
    wires: list[WireEdge] = []
    for i, gate in enumerate(gates):
        layer = max((qubit_layer[q] for q in gate.qubits), default=0)
        layers.append(layer)
        for operand, q in enumerate(gate.qubits):
            port = gate.port(operand)
            prev = last_gate[q]
            if prev is not None:
                wires.append(WireEdge(prev, i, q, last_port[q], port))
            last_gate[q], last_port[q], qubit_layer[q] = i, port, layer + 1
    return CircuitGraph(num_qubits, tuple(gates), tuple(layers), max(qubit_layer, default=0), tuple(wires))


def circuit_from_qasm(text: str) -> CircuitGraph:
    qc = qasm2.loads(text, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    qubit_index = {bit: i for i, bit in enumerate(qc.qubits)}
    gates = [
        GateNode(
            inst.operation.name,
            tuple(qubit_index[b] for b in inst.qubits),
            tuple(float(p) for p in inst.operation.params),
        )
        for inst in qc.data
        if inst.operation.name not in SKIPPED_OPS
    ]
    return build_graph(qc.num_qubits, gates)


def _is_pi4_multiple(theta: float) -> bool:
    k = theta / (math.pi / 4)
    return abs(k - round(k)) < 1e-6


def to_data(graph: CircuitGraph, vocab: GateVocab = DEFAULT_VOCAB, touched: Iterable[int] = ()) -> Data:
    """Featurize a graph. Angles beyond `MAX_ANGLES` per gate are dropped."""
    n = len(graph.gates)
    x = np.zeros((n, NUM_NODE_FEATURES), dtype=np.float32)
    for i, gate in enumerate(graph.gates):
        x[i, ARITY] = len(gate.qubits)
        for slot, theta in enumerate(gate.angles[:MAX_ANGLES]):
            x[i, angle_col(slot, AngleChannel.PRESENT)] = 1.0
            if theta is None:
                x[i, angle_col(slot, AngleChannel.SYMBOLIC)] = 1.0
                continue
            x[i, angle_col(slot, AngleChannel.SIN)] = math.sin(theta)
            x[i, angle_col(slot, AngleChannel.COS)] = math.cos(theta)
            x[i, angle_col(slot, AngleChannel.PI4_MULTIPLE)] = _is_pi4_multiple(theta)
    x[:, LAYER] = np.asarray(graph.layers, dtype=np.float32) / max(graph.depth, 1)
    x[list(touched), TOUCHED] = 1.0

    src = np.fromiter((w.src for w in graph.wires), dtype=np.int64, count=len(graph.wires))
    dst = np.fromiter((w.dst for w in graph.wires), dtype=np.int64, count=len(graph.wires))
    fwd_type = [edge_type_id(w.src_port, w.dst_port, Direction.FORWARD) for w in graph.wires]
    bwd_type = [edge_type_id(w.dst_port, w.src_port, Direction.BACKWARD) for w in graph.wires]
    edge_index = np.stack([np.concatenate([src, dst]), np.concatenate([dst, src])])

    return Data(
        x=torch.from_numpy(x),
        gate_type=torch.tensor([vocab.id(g.name) for g in graph.gates], dtype=torch.long),
        edge_index=torch.from_numpy(edge_index),
        edge_type=torch.tensor(fwd_type + bwd_type, dtype=torch.long),
        num_nodes=n,
    )
