"""Rewrite an OpenQASM 2.0 program so all its qubits live in one register named q.

The Java trajectory log requires that layout. Registers are concatenated in
declaration order, which is also the order qiskit numbers qubits in, so the
rewritten program has the same flat qubit indices as the original.

Usage: python -m qpolicy.data.registers <src_root> <dst_root>
Copies every .qasm file under <src_root> to the same relative path under
<dst_root>, rewriting the ones that need it. Uses only the standard library so
it can also run with the container's Python.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_QREG = re.compile(r"^\s*qreg\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\s*;\s*$")


def normalize_registers(text: str) -> str:
    lines = text.splitlines()
    regs = [(m.group(1), int(m.group(2))) for line in lines if (m := _QREG.match(line))]
    if len(regs) == 1 and regs[0][0] == "q":
        return text

    offset: dict[str, int] = {}
    total = 0
    for name, size in regs:
        offset[name] = total
        total += size

    names = "|".join(map(re.escape, offset))
    indexed = re.compile(rf"\b({names})\[(\d+)\]")
    bare = re.compile(rf"\b({names})\b(?!\[)")

    out: list[str] = []
    declared = False
    for line in lines:
        if _QREG.match(line):
            if not declared:
                out.append(f"qreg q[{total}];")
                declared = True
            continue
        if line.lstrip().startswith(("creg", "OPENQASM", "include")):
            out.append(line)
            continue
        if bare.search(line):
            raise ValueError(f"whole-register operand is not supported: {line.strip()}")
        out.append(indexed.sub(lambda m: f"q[{offset[m.group(1)] + int(m.group(2))}]", line))
    return "\n".join(out) + "\n"


def normalize_tree(src_root: Path, dst_root: Path) -> list[Path]:
    changed = []
    for src in sorted(src_root.rglob("*.qasm")):
        dst = dst_root / src.relative_to(src_root)
        dst.parent.mkdir(parents=True, exist_ok=True)
        text = src.read_text()
        new = normalize_registers(text)
        dst.write_text(new)
        if new != text:
            changed.append(src.relative_to(src_root))
    return changed


if __name__ == "__main__":
    changed = normalize_tree(Path(sys.argv[1]), Path(sys.argv[2]))
    for path in changed:
        print(f"rewrote {path}")
    print(f"{len(changed)} files rewritten")
