# Design: a learned rule policy for Qsymb

This file describes the system as built. [RESULTS.md](RESULTS.md) holds the findings, each tied to its campaign, seeds and Slurm job. [DECISIONS.md](DECISIONS.md) records why each choice was made and what replaced it.

## Context

This project replaces the egglog plan in `PROJECT.md`. Qsymb's optimizer alternates bounded equality saturation, using concrete rules, with symbolic rewrites chosen at random. A learned policy that picks which symbolic rule to try should reach the same circuits faster, or better circuits in the same time. Qsymb's authors name this as future work in their Section 8.

The goal was a GNN policy over the circuit graph, plugged into Qsymb's optimizer in place of its uniform random choice. Simulated annealing's acceptance test stays as it is. Every campaign used the IBM-Eagle gate set. The Nam gate set was planned and not run.

## Status and results

The experiment is finished. Live, on 20 held-out IBM-Eagle circuits over 5 seeds, no learned rule order beat uniform choice in final two-qubit count or in speed (mean reduction at 600 s of 7.14% for uniform and 6.68% for the trained ranking). The GNN was trained and evaluated offline only, where it did not beat a context-free ranking. It never ran inside Qsymb. [RESULTS.md](RESULTS.md) has every finding and its limits.

## What the released Qsymb code does

From `github.com/VeriGu/QSymb` (JDK 17, Maven, `egglog-experimental` binary, Python 3.10):

- Rule choice happens in `run()` of `SymbolicOptimizer/src/main/java/SymbolicThread.java`. It samples rules without replacement with `rand.nextInt(total)`, up to `SYMB_COVERAGE = 0.20` of the rule set ($0.2 \times 330 = 66$ tries on IBM-Eagle), and stops at the first rule that matches. `applySAaccept` then performs the annealing acceptance. This is the hook point.
- `Optimizer.optimize_SA` spawns the thread after each egglog burst. It runs as a daemon thread, unlike the paper's sequential Algorithm 3, and the main thread uses its move only if it finished before the next burst.
- Each match candidate is checked with a Qiskit equivalence subprocess (`checkEquivalenceWithQiskit`), so failed attempts are expensive.
- The code's acceptance rule is $\min(1, e^{-T \cdot c_{\text{new}}/c_{\text{cur}}})$, not the paper's $e^{-\Delta c/T}$. The project keeps the code's version so the baseline stays identical.
- `optimize.sh` selects rule files per gate set, `-r rules_ibmnew_q3_5.txt -sr anchored_ibmnew_q3.txt` for `ibmnew`.
- Paths are hard-coded for the artifact Docker image (`/root/...`), so every run happens inside that image, under Apptainer on the cluster.

## Languages, packages, frameworks

| Layer | Choice | Why |
|---|---|---|
| Optimizer | Java 17 fork of Qsymb, built with Maven | the rule matcher and annealing loop live here |
| E-graph | `egglog-experimental` 1.0.0, unchanged | Qsymb already drives it |
| ML | Python 3.11, PyTorch 2.x, PyTorch Geometric | GNN layers, batching of graphs of any size |
| Circuit I/O | `qiskit` (`qasm2` loader) | parses the QASM states that Java logs |
| Java and Python | Files only. Java writes run logs and labels against the JSON Schemas in `schemas/`. Python writes ranking files that the fork reads | no runtime coupling, and every exchange can be inspected |
| Data | JSONL logs and labels. `qpolicy.data.dataset` builds torch `.pt` datasets, such as `data/c1v1.pt` | append-only logging, one file per training set |
| Tracking, config | `config.json` and `metrics.jsonl` per training run, `argparse` flags (training flags come from `TrainConfig`), and `uv` for the environment | no external service |
| Tests | `pytest` for Python, JUnit for Java | |
| Compute | RCC Slurm CPU arrays for collection, labeling and live evaluation. Stage 1 trains on a laptop CPU | parallel runs over circuits and seeds |

## Java changes (the fork)

The fork is the submodule `third_party/qsymb`, branch `learned-policy` of `github.com/Axelph237/QSymb-Learned`. The JSON Schemas in `schemas/` fix the log and label formats (see `schemas/README.md`).

1. `policy/RuleProposer.java`. `start(circuit, ruleCount, rand)` returns a lazy stream of rule indices. `SymbolicThread` keeps the budget, the repeat check and the first-match rule, so a policy only orders rules.
2. `policy/UniformProposer.java` makes the same `Random` calls as the original loop, so a fixed seed gives the same attempt order.
3. `policy/RankedProposer.java` proposes rules in a fixed order, best first, cycling so the budget fills, with an optional uniform $\varepsilon$. A ranking file lists `rule_ids` and `rule_keys`. Rules are identified by index because 13 pairs of rules in `anchored_ibmnew_q3.txt` are exact duplicates. The key only checks that the ranking fits the run's rule set.
4. `trajectory/` writes `run.json`, `rules.json`, `states.jsonl`, `bursts.jsonl` and `attempts.jsonl` per run, each from one thread. `rules.json` comes from the exact list the symbolic thread samples, so every `rule_id` resolves. Each burst names the symbolic move that fed it.
5. `SAControl.java`. `optimize_SA` takes an `SAControl`. `normal()` is an ordinary run. `rollout()` starts from a logged state with the run's step count and depth schedule, joins the symbolic thread so the result depends only on the seed, and stops after $H$ iterations. Reusing the real loop keeps dequeue, long rules, ILP and bursts as in a real run.
6. `Densify.java` labels logged states offline (see Stage 0).
7. `Optimizer.main` gains `-policy uniform|ranked`, `-ranking <file>`, `-seed` and `-log-dir`, all SA mode only. `optimize.sh` reads `QSYMB_JAR`, `QSYMB_BENCH_ROOT` and `QSYMB_LOG_DIR`, which default to the original behavior.

Normal runs never take the rollout path, and the fork reproduces the paper's results (RESULTS.md, finding 1).

## GNN design, layer by layer

The model has three parts. A circuit encoder embeds the current circuit. A rule encoder embeds each symbolic rule. A scorer combines them into one score per rule. The hidden size is $d = 128$ throughout.

**Input graph.** Nodes are gates. Each gate links to the next gate on the same qubit, plus reverse edges carrying a direction flag. A virtual node connects to every gate. Node features are the gate-type id, arity, $\sin\theta$ and $\cos\theta$ for each angle, a flag for "$\theta$ is a multiple of $\pi/4$", the normalized layer index $\ell / \text{depth}$, and a flag for "touched by the last rewrite". Edge features are the operand ports at each end (control, target, or single) and the direction.

### Circuit encoder

| # | Layer | Output |
|---|---|---|
| 1 | Gate embedding: `Embedding(n_gate_types, d)` + `Linear(angle/position feats -> d)`, then sum | $h_i^{(0)} \in \mathbb{R}^d$ |
| 2 | Edge embedding: `Embedding(port pairs x direction, d)` | $e_{ij} \in \mathbb{R}^d$ |
| 3 | Virtual node init: learned vector | $v^{(0)} \in \mathbb{R}^d$ |
| 4 to 7 | $L = 4$ blocks, each with: (a) `GINEConv` with an edge-aware MLP $d \to 2d \to d$; (b) residual, `LayerNorm`, dropout $0.1$; (c) virtual-node update $v \leftarrow \text{MLP}(v + \text{mean}_i h_i)$; (d) broadcast $h_i \leftarrow h_i + W v$ | $h_i^{(L)}$, $v^{(L)}$ |
| 8 | Readout: $g = \text{MLP}([\text{mean}_i h_i;\ \max_i h_i;\ v^{(L)}])$ | $g \in \mathbb{R}^d$ |

Four message-passing layers capture local structure, and the virtual node gives every gate a whole-circuit summary after one hop. Depth stays shallow to avoid over-smoothing.

### Rule encoder

| # | Layer | Output |
|---|---|---|
| 9 | Encode the LHS and RHS as small graphs, with $S$ as a special node type, using 2 `GINEConv` layers | node vectors |
| 10 | Pool each side, then concatenate $[\text{LHS};\ \text{RHS};\ \text{feats}]$, where feats are the gate counts of $L$ and $R$, the anchor length, and $\Delta$size; apply an MLP | $r_j \in \mathbb{R}^d$ |

The rule encoder shares layers 1 and 2 with the circuit encoder. Rule vectors are recomputed for each batch, which is cheap because rule graphs are tiny. Because rules are inputs, the model is not tied to one rule set.

### Scorer

| # | Layer | Output |
|---|---|---|
| 11 | Rule-to-gate cross-attention: $a_{ji} = \text{softmax}_i\big((W_q r_j)^\top W_k h_i / \sqrt{d}\big)$, then $c_j = \sum_i a_{ji} W_v h_i$, using 4 heads | $c_j$: where in the circuit rule $j$ could fire |
| 12 | Shared trunk: $z_j = \text{MLP}([g;\ r_j;\ c_j;\ g \odot r_j])$ | $z_j$ |
| 13a | Match head: `Linear(d -> 1)` | logit of $P(\text{match}_j)$ |
| 13b | Gain head: `Linear(d -> 1)` | predicted gain of rule $j$ given a match |

The policy score is $s_j = \log \sigma(\text{match}_j) + \beta \cdot \text{gain}_j$, and the next rule is sampled from

$$\pi = (1-\varepsilon)\,\text{softmax}(s/\tau) + \varepsilon \cdot \text{uniform}$$

with defaults $\beta = 1$, $\tau = 1$, $\varepsilon = 0.1$. At $\varepsilon = 1$ this is exactly the baseline. One encoder pass, linear in the number of edges, plus attention costing $O(R \cdot N)$ for $R$ rules and $N$ gates, ranks every rule for one symbolic step.

## Training approach

**Benchmarks and splits.** `benchmarks/qsymb_benchmarks/` copies Qsymb's IBM-Eagle and Nam benchmarks with each circuit in a single register `q`, which the trajectory log requires (`qpolicy.data.registers` rewrites 20 of 270 files without changing any gate). `qpolicy.data.splits` assigns the 135 circuits to train, validation and test by family, so size variants of one family never cross splits. `splits/` holds 99 training, 20 validation and 16 test circuits. The test split was held back and never used.

**Stage 0: collect and label.** `scripts/slurm/05_collect.sh` runs the instrumented optimizer with `UniformProposer` on a split, over several seeds at 600 s. Those runs cannot label rules directly. A run applies at most one move per state, so it never compares the alternatives. Symbolic rules also reorder gates without changing the cost, so a move's value shows only in the following burst. `Densify` therefore labels logged states offline. It tries every rule on a state and records each outcome and check time. Its modes are:

- `-gain` (`06_densify.sh`) runs the burst the optimizer would run next on the rewritten circuit and on the state, with the same depth and chunk window. The difference is the rule's burst gain, the training target. Without `-gain`, Densify records matches only.
- `-rollouts N -horizon H` (`07_rollouts.sh`, mode `stochastic`) continues the real optimizer for $H$ iterations under `SAControl.rollout()`, once per seed with no move and once per seed after each match the optimizer would accept. Arms share seeds, so they differ only in the first move. Rollouts need tens of seeds, and a 32-seed state takes hours in one process. `-seedshard i/n` runs every $n$-th seed, so one seed per process fits small 2-CPU, 16 GB tasks that start sooner on the shared cluster. Wall time falls while CPU time stays the same. Loaders merge a state's shards, keeping the largest group that agrees on which rules matched. A `-reseed` variant did not reduce seed noise and was removed from the fork.
- `-tree` (`07_rollouts.sh`, mode `tree`) is a deterministic two-move lookahead with no long rules, no ILP and one chunk window.

Campaigns after `m1` skip states over 5000 gates (`-maxgates`), because matching time grows with circuit size. `scripts/slurm/README.md` documents every cluster job and its resource requests.

**Stage 1: supervised training (contextual bandit).** `python -m qpolicy.data.dataset <out.pt> <densify dirs>` turns label campaigns into one file. Each state becomes one graph with `match`, `gain` and `gain_mask` targets, and a gain is masked out when either burst timed out. `python -m qpolicy.train.train_supervised <dataset.pt> <out dir>` then runs:

```
for epoch in 1..E:                              # E = 40
  for batch in loader(train_states):            # PyG Batch of circuits and their per-rule targets
    enc = circuit_encoder(batch.graph)          # once per state
    r = rule_encoder(rule_graphs)               # every rule in the gate set
    m_logit, gain = scorer(enc, r)
    loss = BCE(m_logit, match)                  # every (state, rule) pair
         + λ * Huber(gain[gain_mask], target_gain[gain_mask])
    loss.backward(); clip_grad_norm(1.0); AdamW.step()   # lr 3e-4, wd 1e-2, cosine schedule
  validate: replay the thread on validation states (qpolicy.eval.offline); match AUROC
  checkpoint on best validation mean gain per thread, under the deployed sampler
```

Checkpoints are chosen by gain, not recall, because a context-free policy already finds a move in every state that has one.

**Offline evaluation.** `qpolicy.eval.offline` replays the symbolic thread on labeled states. It tries rules in a policy's order, counts every try against the 66-try budget (skipped rules included, as in the Java loop), and applies the first match. The context-free baselines in `qpolicy.eval.baselines` score rules by training match rate, optionally plus mean gain. An oracle that applies the highest-gain match gives the ceiling. `qpolicy.eval.compare_labels` compares campaigns that labeled the same states in different modes.

**Live evaluation.** `qpolicy.eval.ranking` writes a context-free ranking from training states. It orders rules by $\log(\text{match rate}_j) + \beta \cdot \text{mean gain}_j$, or with `--time-labels` by expected gain per millisecond of checking. The three in `rankings/` ran live. The control, `c1_burst_bneg10.json`, sets $\beta = -10$ so that it still tries common rules but prefers the worst gain. A literally reversed order would try rules that never match first and switch symbolic moves off. `08_online_eval.sh` runs one full optimizer run per policy, seed and circuit as its own task (defaults are seeds 1 to 5, 600 s, validation circuits). `qpolicy.eval.online` compares policies circuit by circuit from each run's log, and combines campaigns so later policies compare with earlier uniform runs.

**Not built.** There is no `RemotePolicy` or ZeroMQ inference server, so the GNN never ran inside Qsymb. Stage 2, which would collect runs with the GNN, relabel and retrain, never ran. The 32-seed rollout labels on training states are held for the shared SU budget (DECISIONS 80). A GNN check-time head depended on the time-aware ranking beating uniform live, which it did not. The stretch goals, gate-set conditioning and PPO, were not started.

## File layout

```
final_proj/
├── PLAN.md  RESULTS.md  DECISIONS.md
├── PROJECT.md                     # the original egglog proposal, replaced by this project
├── OVERVIEW.md  DIRECTIONS.md  references/   # reading notes; the PDFs are gitignored
├── third_party/qsymb/             # git submodule: the fork (optimize.sh, SymbolicOptimizer/)
│   └── SymbolicOptimizer/src/main/java/
│       ├── policy/{RuleProposer,UniformProposer,RankedProposer}.java
│       ├── trajectory/{TrajectoryLog,FileTrajectoryLog,AttemptOutcome}.java
│       └── Densify.java  SAControl.java  SymbolicThread.java  Optimizer.java
├── benchmarks/qsymb_benchmarks/   splits/   schemas/   rankings/
├── src/qpolicy/
│   ├── data/      schema.py  qasm_graph.py  rules.py  registers.py  splits.py  dataset.py
│   ├── model/     embeddings.py  circuit_gnn.py  rule_encoder.py  scorer.py  policy.py
│   ├── train/     train_supervised.py
│   └── eval/      baselines.py  offline.py  compare_labels.py  ranking.py  online.py
│                  reference.py  check_time.py    # analyses behind RESULTS.md
├── scripts/       validate_runs.py  validate_labels.py  compare_smoke.py  slurm/
├── tests/         pytest suite and fixtures
└── data/ runs/    # gitignored: datasets, campaign logs and labels, checkpoints
```

## Verification

- **Python tests** (`uv run pytest`). Graph conversion keeps gate and wire order. Scores do not change when node order is permuted. At $\varepsilon = 1$ the policy ignores scores. Loaders, datasets, shard merging, the offline replay, rankings and the live-log parser have tests on `tests/fixtures/`.
- **Java tests.** `UniformProposerParityTest` checks the original attempt order for a fixed seed. `RankedProposerTest`, `TrajectoryLogTest` and `DensifyTest` cover the other additions.
- **Log validation.** `scripts/validate_runs.py` and `scripts/validate_labels.py` load every file of a campaign.
- **Parity with the paper.** Jobs `03_smoke_baseline` and `04_fork_logging` run 5 small circuits, and `scripts/compare_smoke.py` checks each final two-qubit count against the paper's, within one gate.
- **Soundness.** Qsymb checks every symbolic match with Qiskit before applying it. A separate check of final circuits with `qiskit_equivalence_checker.py` was planned and not run.
- **Evaluation.** The live comparison in RESULTS.md replaced the planned test-split evaluation at 10 and 60 minutes (DECISIONS 78).
