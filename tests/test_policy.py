from __future__ import annotations

import torch
from torch_geometric.data import Batch

from conftest import FIXTURE_RUN
from qpolicy.data.qasm_graph import DEFAULT_VOCAB, circuit_from_qasm, to_data
from qpolicy.data.rules import rule_batch
from qpolicy.data.schema import load_run_dir
from qpolicy.model.policy import RulePolicy, SamplingConfig, mixture_log_probs, policy_score, sample_order

# Upper 0.1% points of the chi-square distribution.
CHI2_999 = {3: 16.266, 7: 24.322}


def chi_square_uniform(first: torch.Tensor, num_rules: int) -> float:
    counts = torch.bincount(first, minlength=num_rules).double()
    expected = first.numel() / num_rules
    return (((counts - expected) ** 2) / expected).sum().item()


def test_epsilon_one_ignores_scores():
    num_rules, draws = 8, 8000
    skewed = torch.tensor([6.0, 3.0, 0, 0, 0, 0, 0, -4.0]).expand(draws, -1)
    gen = torch.Generator().manual_seed(0)

    uniform = sample_order(mixture_log_probs(skewed, SamplingConfig(epsilon=1.0)), gen)
    assert chi_square_uniform(uniform[:, 0], num_rules) < CHI2_999[num_rules - 1]

    greedy = sample_order(mixture_log_probs(skewed, SamplingConfig(epsilon=0.0)), gen)
    assert chi_square_uniform(greedy[:, 0], num_rules) > 100 * CHI2_999[num_rules - 1]
    assert (greedy[:, 0] == 0).float().mean() > 0.9


def test_first_pick_follows_mixture():
    score = torch.tensor([2.0, 1.0, 0, 0, 0, 0, 0, -1.0])
    cfg = SamplingConfig(tau=0.5, epsilon=0.3)
    expected_pi = (1 - cfg.epsilon) * torch.softmax(score / cfg.tau, dim=0) + cfg.epsilon / score.numel()
    log_pi = mixture_log_probs(score, cfg)
    assert torch.allclose(log_pi.exp(), expected_pi, atol=1e-6)

    draws = 20000
    first = sample_order(log_pi.expand(draws, -1), torch.Generator().manual_seed(0))[:, 0]
    counts = torch.bincount(first, minlength=score.numel()).double()
    expected = draws * expected_pi.double()
    assert (((counts - expected) ** 2) / expected).sum().item() < CHI2_999[score.numel() - 1]


def test_orders_are_permutations():
    log_pi = mixture_log_probs(torch.randn(50, 6), SamplingConfig())
    order = sample_order(log_pi, torch.Generator().manual_seed(0))
    assert torch.equal(order.sort(dim=-1).values, torch.arange(6).expand(50, -1))


def test_policy_propose_honors_epsilon():
    run = load_run_dir(FIXTURE_RUN)
    rules = rule_batch(run.rules.rules)
    circuit = to_data(circuit_from_qasm(run.states[0].qasm))
    torch.manual_seed(0)
    model = RulePolicy(len(DEFAULT_VOCAB)).eval()
    # An untrained model scores all rules almost equally; spread them so ignoring epsilon would be visible.
    model.scorer.gain_head.weight.data *= 2000
    draws = 4000
    batch = Batch.from_data_list([circuit] * draws)
    gen = torch.Generator().manual_seed(0)

    first = model.propose(batch, rules, SamplingConfig(epsilon=1.0), gen)[:, 0]
    assert chi_square_uniform(first, rules.num_rules) < CHI2_999[rules.num_rules - 1]

    skewed = model.propose(batch, rules, SamplingConfig(epsilon=0.0), gen)[:, 0]
    assert chi_square_uniform(skewed, rules.num_rules) > 10 * CHI2_999[rules.num_rules - 1]

    best = policy_score(model(Batch.from_data_list([circuit]), rules), beta=1.0).argmax().item()
    sharp = model.propose(batch, rules, SamplingConfig(epsilon=0.0, tau=1e-6), gen)[:, 0]
    assert (sharp == best).all()
