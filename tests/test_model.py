from __future__ import annotations

import time

import pytest
import torch
from torch_geometric.data import Batch, Data

from conftest import BENCH_DIR, FIXTURE_RUN
from qpolicy.data.qasm_graph import DEFAULT_VOCAB, circuit_from_qasm, to_data
from qpolicy.data.rules import rule_batch
from qpolicy.data.schema import load_run_dir
from qpolicy.model.policy import RulePolicy


@pytest.fixture(scope="module")
def model() -> RulePolicy:
    torch.manual_seed(0)
    return RulePolicy(len(DEFAULT_VOCAB)).eval()


@pytest.fixture(scope="module")
def rules():
    return rule_batch(load_run_dir(FIXTURE_RUN).rules.rules)


def load(path) -> Data:
    return to_data(circuit_from_qasm(path.read_text()))


def permute_nodes(data: Data, perm: torch.Tensor) -> Data:
    """Node `perm[k]` of `data` becomes node `k` of the result."""
    new_index = torch.empty_like(perm)
    new_index[perm] = torch.arange(perm.numel())
    return Data(
        x=data.x[perm],
        gate_type=data.gate_type[perm],
        edge_index=new_index[data.edge_index],
        edge_type=data.edge_type,
        num_nodes=data.num_nodes,
    )


@torch.no_grad()
def scores(model, graphs: list[Data], rules) -> torch.Tensor:
    out = model(Batch.from_data_list(graphs), rules)
    return torch.stack([out.match_logit, out.gain], dim=-1)


def test_scores_invariant_to_node_order(model, rules):
    data = load(BENCH_DIR / "ibmnew" / "tof_5.qasm")
    other = load(BENCH_DIR / "ibmnew" / "barenco_tof_3.qasm")
    perm = torch.randperm(data.num_nodes, generator=torch.Generator().manual_seed(1))

    base = scores(model, [data], rules)
    permutation_error = (scores(model, [permute_nodes(data, perm)], rules) - base).abs().max()
    circuit_gap = (scores(model, [other], rules) - base).abs().max()
    # Untrained heads output values near zero, so compare against how much scores move between circuits.
    assert permutation_error < 1e-3 * circuit_gap, f"{permutation_error=} {circuit_gap=}"


def test_mixed_batch_matches_each_circuit_alone(model, rules, small_benchmarks, largest_benchmark, capsys):
    paths = [small_benchmarks[0], largest_benchmark, *small_benchmarks[1:]]
    graphs = [load(p) for p in paths]
    batched = scores(model, graphs, rules)
    assert batched.shape == (len(graphs), rules.num_rules, 2)
    for b, graph in enumerate(graphs):
        assert torch.allclose(batched[b], scores(model, [graph], rules)[0], atol=1e-4), paths[b].name

    many_rules = rule_batch(load_run_dir(FIXTURE_RUN).rules.rules * 64)
    start = time.perf_counter()
    largest = load(largest_benchmark)
    parse_s = time.perf_counter() - start
    timings = {}
    for label, rb in (("4 rules", rules), ("256 rules", many_rules)):
        scores(model, [largest], rb)
        start = time.perf_counter()
        scores(model, [largest], rb)
        timings[label] = time.perf_counter() - start
    with capsys.disabled():
        detail = ", ".join(f"forward {k} {v * 1e3:.0f} ms" for k, v in timings.items())
        print(f"\n[timing] {largest_benchmark.parent.name}/{largest_benchmark.name} ({largest.num_nodes} gates, "
              f"{torch.get_num_threads()} threads): QASM to Data {parse_s * 1e3:.0f} ms, {detail}")
