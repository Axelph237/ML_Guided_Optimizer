<p align="center">
  <img src="assets/quell-anim.svg" alt="Letter tiles flip from SMART to RULES to QUELL">
</p>

# Quell

Quell learns which rewrite rule to try next inside [Qsymb](https://github.com/VeriGu/QSymb), an optimizer that reduces the gate count of quantum circuits. It is a course final project, and a great Wordle word :)

## The problem and the idea

Qsymb rewrites a quantum circuit into an equivalent one with fewer two-qubit gates. It alternates two kinds of steps:

- A **burst** runs bounded equality saturation with egglog. Equality saturation applies many concrete rewrite rules at once and keeps the cheapest equivalent circuit it finds. Qsymb caps the depth and time of each burst.
- A **symbolic step** tries one symbolic rule. A symbolic rule contains a placeholder that stands for many subcircuits. Qsymb tries these rules in a uniformly random order until one matches, up to a budget of 20% of the rule set. A simulated-annealing test then decides whether to keep the result.

Qsymb's authors name a better rule choice as future work. Quell replaces the random order with a learned one. A graph neural network (GNN) reads the circuit as a graph of gates and scores every symbolic rule. The annealing test stays unchanged, so the policy changes only the order in which the optimizer tries rules.

## How it works

1. **Collect.** Run our fork of Qsymb with its usual random choice. It logs every circuit state handed to the symbolic step, every rule attempt, and every burst.
2. **Label.** Replay logged states offline and try every symbolic rule on each one. Most symbolic moves leave the gate count unchanged, so their value shows up in the bursts that follow. We measure a matching rule's gain through that next burst, or through a rollout, which runs several optimizer iterations and averages over random seeds.
3. **Train.** Fit the GNN to the labels. One head predicts whether a rule matches the circuit. A second head predicts how many gates a match saves.
4. **Evaluate.** Score policies offline by replaying the symbolic step on labeled states. Then run a policy live inside the optimizer and compare it with uniform choice.

The fork can already run a fixed rule ranking live (`-policy ranked`). Serving the GNN to the running optimizer is still to do.

## Results so far

We took 19 states from the validation circuits. From each one, we applied every move the optimizer would accept, then ran 5 optimizer iterations with each of 32 random seeds. The table gives the expected gain of each policy's pick over making no move, in gates per decision. "Burst gain" picks the move that saves the most in the next burst alone.

| Policy | All 19 states | 12 states where moves differ |
|---|---|---|
| Oracle (32-seed best) | $+0.54$ | $+0.86$ |
| Context-free rule ranking, fit on the other 18 states | $+0.48$ | $+0.77$ |
| Burst gain, ties at random | $+0.39$ | $+0.62$ |
| Uniform random, Qsymb's current choice | $+0.01$ | $+0.02$ |
| Worst move | $-0.33$ | $-0.53$ |

Uniform choice, which Qsymb uses today, gains almost nothing. A context-free ranking uses the same rule order for every circuit. It still captures about 90% of the available gain where moves differ. That leaves at most about 0.09 gates per decision for the circuit-aware GNN to add, and with only 12 such states that margin is not settled.

A live evaluation is in progress, and its results are pending. It compares two versions of the full optimizer on the 20 validation circuits of the IBM-Eagle gate set, with 5 seeds and 10 minutes per run. One version uses a rule ranking fit only on training circuits. The other uses Qsymb's uniform choice. Training the GNN on 32-seed rollout labels, which also capture moves that hurt, waits on that result.

## Repository layout

| Path | Contents |
|---|---|
| `src/qpolicy/` | The Python package. `data/` builds circuit and rule graphs and loads labels. `model/` is the GNN. `train/` is the supervised training script. `eval/` has the baselines, the offline replay, the ranking fit, and the live-evaluation analysis. |
| `third_party/qsymb/` | Git submodule with our Qsymb fork. It adds pluggable rule proposers, trajectory logging, and `Densify`, the offline labeler. |
| `scripts/` | Validators for run logs and labels. `slurm/` holds the cluster jobs for collection, labeling, rollouts, and live evaluation. |
| `schemas/` | JSON Schemas for the logs the fork writes and `qpolicy` reads. |
| `benchmarks/` | Qsymb's IBM-Eagle and Nam benchmarks, with every circuit using one register `q`. |
| `splits/` | Train, validation, and test circuits, split by circuit family. |
| `rankings/` | Rule rankings for the live ranked policy. |
| `tests/` | The pytest suite. |

## Getting started

Clone with the submodule:

```sh
git clone --recurse-submodules https://github.com/Axelph237/ML_Guided_Optimizer.git
cd ML_Guided_Optimizer
```

The Python package uses [uv](https://docs.astral.sh/uv/) and Python 3.11.

```sh
uv sync
uv run pytest
```

The Java fork needs JDK 17 and Maven.

```sh
cd third_party/qsymb/SymbolicOptimizer
mvn package -Dmaven.test.skip
```

Optimizer runs also need the Qsymb artifact container and `egglog-experimental`. We run them on a Slurm cluster. [scripts/slurm/README.md](scripts/slurm/README.md) lists the jobs in the order they run.

## Further reading

- [PLAN.md](PLAN.md) has the design, the GNN layer by layer, and every result in detail, including the offline baselines and the first GNN run.
- [DECISIONS.md](DECISIONS.md) records each project decision, the reason for it, and who made it.
- [scripts/slurm/README.md](scripts/slurm/README.md) describes each cluster job and its arguments.
- [schemas/README.md](schemas/README.md) defines the log and label files that Java writes and Python reads.
- [QSymb-Learned](https://github.com/Axelph237/QSymb-Learned/tree/learned-policy) is our Qsymb fork, on branch `learned-policy`.
- [VeriGu/QSymb](https://github.com/VeriGu/QSymb) is the original Qsymb.

[PROJECT.md](PROJECT.md) describes an earlier plan that this project replaced. [OVERVIEW.md](OVERVIEW.md) and [DIRECTIONS.md](DIRECTIONS.md) are background notes on related papers and on the directions considered before this one.
