"""Symbolic rules as small graphs, featurized like circuits.

Each rule side becomes a `CircuitGraph` over rule-local qubits. The symbolic slot
$S$ with `max_qubits = k` becomes one `SYMB` node on rule-local qubits `q0` to
`q{k-1}`, matching Qsymb's `(SYMB k)`, whose highest qubit index is $k - 1$.
"""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

import torch
from torch import Tensor
from torch_geometric.data import Batch

from qpolicy.data.qasm_graph import DEFAULT_VOCAB, SYMB, Angle, CircuitGraph, GateNode, GateVocab, build_graph, to_data
from qpolicy.data.schema import GateItem, Rule, RuleKind, SideItem


class RuleFeature(IntEnum):
    LHS_GATES = 0
    RHS_GATES = 1
    DELTA_GATES = 2
    LHS_2Q = 3
    RHS_2Q = 4
    DELTA_2Q = 5
    IS_MATRIX = 6


NUM_RULE_FEATURES = len(RuleFeature)

_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}


class _Symbolic(Exception):
    pass


def parse_angle(text: str) -> Angle:
    """Evaluate a numeric angle expression in `pi`, or return None if it names a symbol."""

    def ev(node: ast.expr) -> float:
        match node:
            case ast.Constant(value=int() | float() as v):
                return float(v)
            case ast.Name(id="pi"):
                return math.pi
            case ast.BinOp(op=op, left=left, right=right) if type(op) in _BINOPS:
                return _BINOPS[type(op)](ev(left), ev(right))
            case ast.UnaryOp(op=op, operand=operand) if type(op) in _UNARY:
                return _UNARY[type(op)](ev(operand))
        raise _Symbolic

    try:
        return ev(ast.parse(text.strip(), mode="eval").body)
    except (_Symbolic, SyntaxError, ZeroDivisionError):
        return None


def _item_qubits(item: SideItem) -> tuple[str, ...]:
    if isinstance(item, GateItem):
        return item.qubits
    return tuple(f"q{i}" for i in range(item.max_qubits))


def side_graph(side: Sequence[SideItem]) -> CircuitGraph:
    qubit_index: dict[str, int] = {}
    for item in side:
        for q in _item_qubits(item):
            qubit_index.setdefault(q, len(qubit_index))
    def node(item: SideItem) -> GateNode:
        qubits = tuple(qubit_index[q] for q in _item_qubits(item))
        if isinstance(item, GateItem):
            return GateNode(item.name, qubits, tuple(parse_angle(p) for p in item.params))
        return GateNode(SYMB, qubits)

    return build_graph(len(qubit_index), [node(item) for item in side])


def rule_features(rule: Rule) -> list[float]:
    def counts(side: Sequence[SideItem]) -> tuple[int, int]:
        gates = [i for i in side if isinstance(i, GateItem)]
        return len(gates), sum(len(g.qubits) == 2 for g in gates)

    (lhs_n, lhs_2q), (rhs_n, rhs_2q) = counts(rule.lhs), counts(rule.rhs)
    feats = [0.0] * NUM_RULE_FEATURES
    feats[RuleFeature.LHS_GATES] = lhs_n
    feats[RuleFeature.RHS_GATES] = rhs_n
    feats[RuleFeature.DELTA_GATES] = rhs_n - lhs_n
    feats[RuleFeature.LHS_2Q] = lhs_2q
    feats[RuleFeature.RHS_2Q] = rhs_2q
    feats[RuleFeature.DELTA_2Q] = rhs_2q - lhs_2q
    feats[RuleFeature.IS_MATRIX] = float(rule.kind is RuleKind.MATRIX)
    return feats


@dataclass(frozen=True)
class RuleBatch:
    """All candidate rules, row `j` of every field describing rule `j`."""

    lhs: Batch
    rhs: Batch
    features: Tensor

    @property
    def num_rules(self) -> int:
        return self.features.shape[0]


def rule_batch(rules: Sequence[Rule], vocab: GateVocab = DEFAULT_VOCAB) -> RuleBatch:
    return RuleBatch(
        lhs=Batch.from_data_list([to_data(side_graph(r.lhs), vocab) for r in rules]),
        rhs=Batch.from_data_list([to_data(side_graph(r.rhs), vocab) for r in rules]),
        features=torch.tensor([rule_features(r) for r in rules], dtype=torch.float32).reshape(len(rules), NUM_RULE_FEATURES),
    )
