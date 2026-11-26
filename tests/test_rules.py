from __future__ import annotations

import math

import pytest

from conftest import FIXTURE_RUN
from qpolicy.data.qasm_graph import ARITY, DEFAULT_VOCAB, SYMB, AngleChannel, Port, angle_col, to_data
from qpolicy.data.rules import RuleFeature, parse_angle, rule_batch, rule_features, side_graph
from qpolicy.data.schema import load_run_dir


@pytest.fixture(scope="module")
def rules():
    return load_run_dir(FIXTURE_RUN).rules.rules


@pytest.mark.parametrize(
    ("text", "value"),
    [("pi/2", math.pi / 2), ("-pi/4.0", -math.pi / 4), ("3*pi/2", 3 * math.pi / 2), ("0.25", 0.25), ("theta1", None), ("theta1+pi", None)],
)
def test_parse_angle(text, value):
    assert parse_angle(text) == (None if value is None else pytest.approx(value))


def wires(graph):
    return {(w.src, w.dst, w.qubit, w.src_port, w.dst_port) for w in graph.wires}


def test_symb_slot_spans_only_its_max_qubits(rules):
    graph = side_graph(rules[3].lhs)  # (SYMB 1); x q1; cx q1,q0
    assert [g.name for g in graph.gates] == [SYMB, "x", "cx"]
    assert [g.qubits for g in graph.gates] == [(0,), (1,), (1, 0)]
    assert wires(graph) == {(0, 2, 0, Port.SYMB, Port.TARGET), (1, 2, 1, Port.SINGLE, Port.CONTROL)}
    assert to_data(graph).gate_type[0].item() == DEFAULT_VOCAB.id(SYMB) != DEFAULT_VOCAB.id("<unk>")


def test_symb_slot_can_span_qubits_no_gate_names(rules):
    graph = side_graph(rules[2].lhs)  # sx q0; rz(pi/2) q0; (SYMB 2)
    assert graph.num_qubits == 2
    assert graph.gates[2].qubits == (0, 1)
    assert wires(graph) == {(0, 1, 0, Port.SINGLE, Port.SINGLE), (1, 2, 0, Port.SINGLE, Port.SYMB)}
    assert to_data(graph).x[2, ARITY] == 2


def test_symbolic_and_numeric_angles_featurize_differently(rules):
    symbolic = to_data(side_graph(rules[0].lhs)).x[0]  # rz(theta1)
    numeric = to_data(side_graph(rules[2].lhs)).x[1]  # rz(pi/2)
    col = lambda c: angle_col(0, c)
    assert symbolic[col(AngleChannel.PRESENT)] == 1 and symbolic[col(AngleChannel.SYMBOLIC)] == 1
    assert symbolic[col(AngleChannel.PI4_MULTIPLE)] == 0
    assert numeric[col(AngleChannel.PRESENT)] == 1 and numeric[col(AngleChannel.SYMBOLIC)] == 0
    assert numeric[col(AngleChannel.SIN)].item() == pytest.approx(1.0)
    assert numeric[col(AngleChannel.PI4_MULTIPLE)] == 1


def test_rule_scalar_features(rules):
    feats = rule_features(rules[3])  # lhs: S; x; cx   rhs: cx; x; x; S
    assert feats[RuleFeature.LHS_GATES] == 2
    assert feats[RuleFeature.RHS_GATES] == 3
    assert feats[RuleFeature.DELTA_GATES] == 1
    assert feats[RuleFeature.LHS_2Q] == 1
    assert feats[RuleFeature.RHS_2Q] == 1
    assert feats[RuleFeature.DELTA_2Q] == 0
    assert feats[RuleFeature.IS_MATRIX] == 1
    assert rule_features(rules[1])[RuleFeature.DELTA_2Q] == -2


def test_rule_batch_rows_follow_rule_order(rules):
    batch = rule_batch(rules)
    assert batch.num_rules == len(rules) == batch.lhs.num_graphs == batch.rhs.num_graphs
    assert [batch.lhs[j].num_nodes for j in range(len(rules))] == [len(r.lhs) for r in rules]
    assert [batch.rhs[j].num_nodes for j in range(len(rules))] == [len(r.rhs) for r in rules]
    assert batch.features[1].tolist() == rule_features(rules[1])
