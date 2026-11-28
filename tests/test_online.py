from __future__ import annotations

from pathlib import Path

import pytest

from qpolicy.eval.online import load_campaigns, load_runs, report


def _log(root: Path, policy: str, seed: int, circuit: str, original: int, progress: list[tuple[float, int]],
         final: int | None) -> None:
    d = root / "out" / policy / "ibmnew" / f"s{seed}" / circuit
    d.mkdir(parents=True)
    lines = ["[10:00:00] launching", *(f"Progress 2q: {q} (total {q + 10}) at {t}s" for t, q in progress),
             f"Original 2q: {original}"]
    if final is not None:
        lines.append(f"Final 2q: {final}")
    (d / f"{circuit}.log").write_text("\n".join(lines) + "\n")


def test_runs_parse_and_best_count_follows_time(tmp_path: Path):
    _log(tmp_path, "uniform", 1, "a", 20, [(50.0, 18), (400.0, 15)], 15)
    _log(tmp_path, "uniform", 2, "a", 20, [], None)
    runs, unfinished = load_runs(tmp_path)
    assert len(runs) == 1 and len(unfinished) == 1
    r = runs[0]
    assert (r.policy, r.seed, r.circuit, r.original, r.final) == ("uniform", "1", "a", 20, 15)
    assert [r.best_at(t) for t in (10, 60, 600)] == [20, 18, 15]
    assert r.reduction(15) == pytest.approx(0.25)


def test_report_pairs_policies_by_circuit(tmp_path: Path):
    for seed in (1, 2):
        _log(tmp_path, "uniform", seed, "a", 20, [(100.0, 16)], 16)
        _log(tmp_path, "ranked", seed, "a", 20, [(30.0, 14)], 14)
        _log(tmp_path, "uniform", seed, "b", 10, [], 10)
        _log(tmp_path, "ranked", seed, "b", 10, [(500.0, 9)], 9)
    runs, unfinished = load_runs(tmp_path)
    lines = report(runs, unfinished, "uniform")
    assert lines[0].startswith("8 finished runs")
    assert "ranked     20.00%" in lines[2] and "uniform    10.00%" in lines[3]
    assert "at   60s: ranked 15.00%, uniform 0.00%" in lines[4], "ranked reached 14 of 20 by 30 s on circuit a"
    head = lines[-1]
    assert head.startswith("ranked vs uniform")
    assert "fewer gates on 2, more on 0, equal on 0 of 2 circuits" in head
    assert "final two-qubit gates -1.5000 +- 0.5000" in head


def test_a_rerun_campaign_replaces_unfinished_runs(tmp_path: Path):
    first, rerun = tmp_path / "first", tmp_path / "rerun"
    _log(first, "uniform", 1, "a", 20, [], 18)
    _log(first, "ranked", 1, "a", 20, [], None)
    _log(rerun, "ranked", 1, "a", 20, [(10.0, 16)], 16)
    runs, unfinished = load_campaigns([first, rerun])
    assert sorted(r.policy for r in runs) == ["ranked", "uniform"] and unfinished == []
    with pytest.raises(ValueError, match="more than one campaign"):
        load_campaigns([rerun, rerun])
