from __future__ import annotations

import torch

from qpolicy.data.dataset import Targets
from qpolicy.eval.baselines import RuleRates, oracle_score
from qpolicy.eval.offline import GREEDY, evaluate, simulate, thread_budget
from qpolicy.model.policy import SamplingConfig


def targets(match: list[list[int]], gain: list[list[float]] | None = None, known: list[list[int]] | None = None) -> Targets:
    m = torch.tensor(match, dtype=torch.bool)
    g = torch.tensor(gain, dtype=torch.float32) if gain else torch.zeros(m.shape)
    k = torch.tensor(known, dtype=torch.bool) if known else m.clone()
    return Targets(m, g, k)


def test_budget_matches_symbolic_thread():
    assert thread_budget(330) == 66
    assert thread_budget(3) == 1
    assert thread_budget(1) == 1


def test_simulate_stops_at_the_first_match_and_counts_every_try():
    t = targets([[0, 1, 0, 1], [0, 0, 0, 0], [0, 0, 0, 1]], gain=[[0, 2, 0, 5], [0, 0, 0, 0], [0, 0, 0, 3]])
    order = torch.tensor([[0, 3, 1, 2], [0, 1, 2, 3], [0, 1, 2, 3]])
    out = simulate(order, t, budget=2)
    assert out.found.tolist() == [True, False, False], "row 2's only match is past the budget"
    assert out.tries.tolist() == [2, 2, 2]
    assert out.gain.tolist() == [5, 0, 0], "row 0 applies rule 3, the first match in its order"


def test_unknown_gain_counts_as_zero():
    t = targets([[1, 0]], gain=[[4, 0]], known=[[0, 0]])
    assert simulate(torch.tensor([[0, 1]]), t, budget=1).gain.tolist() == [0]


def test_rates_are_smoothed_and_gain_is_shrunk():
    t = targets([[1, 0], [1, 0], [0, 0]], gain=[[3, 0], [1, 0], [0, 0]])
    rates = RuleRates.fit(t)
    assert torch.allclose(rates.match_rate, torch.tensor([3 / 5, 1 / 5]))
    assert torch.allclose(rates.mean_gain, torch.tensor([4 / 3, 0]))
    assert torch.allclose(rates.score(beta=0), rates.match_rate.log())


def test_policies_rank_uniform_below_rate_below_oracle():
    gen = torch.Generator().manual_seed(1)
    match = torch.rand(200, 30, generator=gen) < torch.linspace(0.6, 0.01, 30)
    gain = torch.randint(-1, 3, (200, 30), generator=gen).float() * match
    t = Targets(match, gain, match.clone())
    uniform = evaluate(torch.zeros(30), t, SamplingConfig(epsilon=1.0))
    rate = evaluate(RuleRates.fit(t).score(beta=0), t, GREEDY)
    oracle = evaluate(oracle_score(t), t, GREEDY)
    assert oracle.found >= rate.found > uniform.found
    assert rate.tries < uniform.tries
    assert oracle.gain >= max(rate.gain, uniform.gain)
    assert oracle.tries <= rate.tries


def test_evaluate_is_seeded():
    t = targets([[1, 0, 1, 0, 0]] * 4)
    a = evaluate(torch.zeros(5), t, SamplingConfig(epsilon=1.0), seed=3)
    b = evaluate(torch.zeros(5), t, SamplingConfig(epsilon=1.0), seed=3)
    assert a == b


def test_auroc_counts_ties_as_half():
    from qpolicy.eval.offline import auroc
    assert auroc(torch.tensor([0.1, 0.9, 0.8, 0.2]), torch.tensor([0, 1, 1, 0])) == 1.0
    assert auroc(torch.tensor([0.9, 0.1]), torch.tensor([0, 1])) == 0.0
    assert auroc(torch.tensor([0.5, 0.5, 0.5]), torch.tensor([1, 0, 0])) == 0.5
    assert auroc(torch.tensor([0.3, 0.7, 0.7, 0.1]), torch.tensor([1, 1, 0, 0])) == 0.625
