from __future__ import annotations

import pytest
from qiskit import qasm2

from qpolicy.data.registers import normalize_registers
from conftest import BENCHMARKS


def _ops(text: str) -> list[tuple[str, tuple[int, ...], tuple[str, ...]]]:
    circuit = qasm2.loads(text, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    return [
        (inst.operation.name, tuple(circuit.find_bit(q).index for q in inst.qubits), tuple(map(str, inst.operation.params)))
        for inst in circuit.data
    ]


@pytest.mark.parametrize("path", BENCHMARKS, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_normalized_benchmark_has_one_q_register_and_same_ops(path):
    text = path.read_text()
    new = normalize_registers(text)
    assert [line for line in new.splitlines() if line.startswith("qreg")] == [
        f"qreg q[{qasm2.loads(text, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS).num_qubits}];"
    ]
    assert _ops(new) == _ops(text)


def test_registers_concatenate_in_declaration_order():
    text = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg eval[2];\nqreg q[1];\ncreg c[3];\ncx eval[1],q[0];\nh q[0];\n'
    new = normalize_registers(text)
    assert "qreg q[3];" in new
    assert "cx q[1],q[2];" in new
    assert "h q[2];" in new
    assert "creg c[3];" in new


def test_single_q_register_is_unchanged():
    text = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncx q[0],q[1];\n'
    assert normalize_registers(text) == text


def test_whole_register_operand_is_rejected():
    text = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg node[2];\nh node;\n'
    with pytest.raises(ValueError, match="whole-register"):
        normalize_registers(text)
