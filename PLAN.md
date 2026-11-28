# Plan: a learned rule-application policy for Qsymb

## Context

This project replaces the one in `PROJECT.md`. Qsymb's optimizer alternates bounded equality saturation, using concrete rules, with symbolic rewrites chosen at random. A learned policy that picks which symbolic rule to try should reach the same circuits faster, or better circuits in the same time. Qsymb's authors name this as future work in their Section 8.

The goal is to train a GNN policy over the circuit graph and plug it into Qsymb's optimizer. Simulated annealing's acceptance test stays as it is. The policy is compared against Qsymb's uniform random choice on the IBM-Eagle and Nam gate sets.

### What the released Qsymb code actually does

From `github.com/VeriGu/QSymb` (JDK 17, Maven, `egglog-experimental` binary, Python 3.10):

- Rule choice happens in `SymbolicOptimizer/src/main/java/SymbolicThread.java`, in `run()`:
  - `idx = rand.nextInt(total)` samples rules without replacement, up to a budget of `SYMB_COVERAGE = 0.20` of the rule set, and stops at the first rule that matches.
  - `applySAaccept` performs the annealing acceptance.
  - This is the hook point.
- The thread is spawned from `Optimizer.optimize_SA` (`Optimizer.java`, around line 2589) after each egglog burst. It runs as a daemon thread, which differs from the paper's sequential Algorithm 3.
- Each match candidate is checked with a Qiskit equivalence subprocess (`checkEquivalenceWithQiskit` in `Optimizer.java`). Failed attempts are therefore expensive, and skipping rules that won't match is a direct win.
- The acceptance rule in the code is $\min(1, e^{-T \cdot c_{\text{new}}/c_{\text{cur}}})$, which is not the paper's $e^{-\Delta c/T}$. The project keeps the code's version so the baseline stays identical.
- `optimize.sh` selects rule files per gate set, for example:

  ```
  ibmnew: -r rules_ibmnew_q3_5.txt  -sr anchored_ibmnew_q3.txt
  nam:    -r rules_nam_q3_5.txt     -sr anchored_nam_q3.txt
  ```

  The `ion` and `rigetti` gate sets also exist and are held back for the gate-set-conditioning stretch goal.
- Paths are hard-coded for the artifact Docker image (`/root/...`), so the project runs inside that image (Apptainer on the cluster).

## Languages, packages, frameworks

| Layer | Choice | Why |
|---|---|---|
| Optimizer | Java 17 fork of Qsymb, built with Maven | the rule matcher and annealing loop live here |
| E-graph | `egglog-experimental` 1.0.0, unchanged | Qsymb already drives it |
| ML | Python 3.11, PyTorch 2.x, PyTorch Geometric | GNN layers, batching of graphs of any size |
| Circuit I/O | `qiskit` (`qasm2` loader) | Qsymb already depends on it, and it parses the QASM states that Java logs |
| Java ↔ Python | ZeroMQ REQ/REP (JeroMQ in Java, `pyzmq` in Python) with JSON messages | one round trip per symbolic step, with no build-time coupling |
| Data | JSONL logs from Java, converted to Parquet with `pyarrow`/`pandas` | append-only logging, fast columnar training reads |
| Experiment tracking | `metrics.jsonl` per training run (TensorBoard not used yet) | no external service |
| Config, environment | YAML configs plus `argparse`, managed with `uv` | simple and reproducible |
| Tests | `pytest` for Python, JUnit (already in the fork) for Java | |
| Compute | university cluster with Slurm: CPU arrays for data collection and evaluation. Stage 1 trains on a laptop CPU at the current data size; larger runs move to an RCC GPU | parallel runs over circuits and seeds |

## Java changes (fork, kept as a git submodule)

Built on branch `learned-policy` of `github.com/Axelph237/QSymb-Learned`. The log format is fixed by the JSON Schemas in `schemas/` (see `schemas/README.md`).

1. `policy/RuleProposer.java`: `start(circuit, ruleCount, rand)` returns a lazy stream of rule indices. A `BY_NAME` registry maps `-policy` values to proposers. `SymbolicThread` keeps the budget and the repeat check.
2. `policy/UniformProposer.java`: makes the same `Random` calls as the original loop, so a fixed seed gives the same attempt order. `UniformProposerParityTest` proves this against a copy of the original loop.
3. `RemotePolicy` (to do): asks the Python server for an order and falls back to `UniformProposer` on timeout.
4. `trajectory/`: `TrajectoryLog` and `FileTrajectoryLog` write `run.json`, `rules.json`, `states.jsonl`, `bursts.jsonl` from the main thread and `attempts.jsonl` from the symbolic thread. A disabled log is used when `-log-dir` is absent. `rules.json` comes from the exact rule lists the symbolic thread samples, so `rule_id` always resolves.
5. CLI flags on `Optimizer.main`: `-policy` (only `uniform` so far) and `-log-dir`, both SA mode only.
6. `-log-dir` needs an input with exactly one register named `q`. 14 of the 270 benchmark files have other register names; normalize them before data collection.

## GNN design, layer by layer

The model has three parts. A circuit encoder embeds the current circuit. A rule encoder embeds each symbolic rule. A scorer combines them into one score per rule. The hidden size is $d = 128$ throughout.

**Input graph.**
- **Nodes:** gates.
- **Edges:** each gate links to the next gate on the same qubit, plus reverse edges carrying a direction flag.
- **Global node:** a virtual node connected to every gate.

**Node features.**
- gate-type id
- arity
- $\sin\theta$ and $\cos\theta$ for each angle
- a flag for "$\theta$ is a multiple of $\pi/4$"
- normalized layer index $\ell / \text{depth}$
- a flag for "touched by the last rewrite"

**Edge features:** the operand ports at each end (control, target, or single) and the direction.

### Circuit encoder

| # | Layer | Output |
|---|---|---|
| 1 | Gate embedding: `Embedding(n_gate_types, d)` + `Linear(angle/position feats -> d)`, then sum | $h_i^{(0)} \in \mathbb{R}^d$ |
| 2 | Edge embedding: `Embedding(port pairs x direction, d)` | $e_{ij} \in \mathbb{R}^d$ |
| 3 | Virtual node init: learned vector | $v^{(0)} \in \mathbb{R}^d$ |
| 4–7 | $L = 4$ blocks, each with: (a) `GINEConv` with an edge-aware MLP $d \to 2d \to d$; (b) residual, `LayerNorm`, dropout $0.1$; (c) virtual-node update $v \leftarrow \text{MLP}(v + \text{mean}_i h_i)$; (d) broadcast $h_i \leftarrow h_i + W v$ | $h_i^{(L)}$, $v^{(L)}$ |
| 8 | Readout: $g = \text{MLP}([\text{mean}_i h_i;\ \max_i h_i;\ v^{(L)}])$ | $g \in \mathbb{R}^d$ |

The four message-passing layers capture local structure, and the virtual node gives every gate a whole-circuit summary after one hop. Depth stays shallow to avoid over-smoothing.

### Rule encoder

The rule encoder shares layers 1 and 2 with the circuit encoder.

| # | Layer | Output |
|---|---|---|
| 9 | Encode the LHS and RHS as small graphs, with $S$ as a special node type, using 2 `GINEConv` layers | node vectors |
| 10 | Pool each side, then concatenate $[\text{LHS};\ \text{RHS};\ \text{feats}]$, where feats are the gate counts of $L$ and $R$, the anchor length, and $\Delta$size; apply an MLP | $r_j \in \mathbb{R}^d$ |

The rule vectors are recomputed for each batch, which is cheap because rule graphs are tiny. This also keeps the model working when the rule set changes, as gate-set conditioning will require.

### Scorer

| # | Layer | Output |
|---|---|---|
| 11 | Rule-to-gate cross-attention: $a_{ji} = \text{softmax}_i\big((W_q r_j)^\top W_k h_i / \sqrt{d}\big)$, then $c_j = \sum_i a_{ji} W_v h_i$, using 4 heads | $c_j$: where in the circuit rule $j$ could fire |
| 12 | Shared trunk: $z_j = \text{MLP}([g;\ r_j;\ c_j;\ g \odot r_j])$ | $z_j$ |
| 13a | Match head: `Linear(d -> 1)` | logit of $P(\text{match}_j)$ |
| 13b | Gain head: `Linear(d -> 1)` | predicted $-\Delta\text{cost}_j$ given a match |

The policy score is

$$s_j = \log \sigma(\text{match}_j) + \beta \cdot \text{gain}_j$$

and the next rule is sampled from

$$\pi = (1-\varepsilon)\,\text{softmax}(s/\tau) + \varepsilon \cdot \text{uniform}$$

with defaults $\beta = 1$, $\tau = 1$, $\varepsilon = 0.1$. At $\varepsilon = 1$ this is exactly the baseline.

**Cost per step:** one encoder pass, linear in the number of edges, plus attention costing $O(R \cdot N)$ for $R$ rules and $N$ gates. The server makes one call per symbolic step and returns a full ranking.

## Training loop

**Benchmarks.** Every run uses `benchmarks/qsymb_benchmarks/`, a copy of Qsymb's IBM-Eagle and Nam benchmarks in which each circuit has a single register `q` (`qpolicy.data.registers`; 20 of 270 files are rewritten, with identical gates and flat qubit indices). The trajectory log requires that layout.

**Data splits.** `qpolicy.data.splits` assigns Qsymb's 135 circuits to train, validation, and test by circuit family, so every `gf2^n_mult` size, every Heisenberg step count, and so on lands in one split. The result is in `splits/`: 99 training circuits in 35 families, 20 validation circuits in 8 families, and 16 test circuits in 7 families. The same split applies to both gate sets. Training circuits made from random windows of training benchmarks are a later addition.

**Stage 0: collect data under the uniform policy.**
- Run the instrumented Qsymb on the training circuits with `UniformProposer`, using several seeds (`-seed`) and a 10-minute budget, as a Slurm array (`scripts/slurm/05_collect.sh`).
- Densify the labels (`Densify -gain` in the fork, `scripts/slurm/06_densify.sh`). For a sample of logged states with at most 5000 gates, try every rule offline and record whether it matches. For each rule that matches, run the burst the optimizer would run next, on the rewritten circuit and on the state itself, with the same `opt1` depth and chunk window. A rule's gain is the difference between the two burst results. The uniform runs alone only label the rules they happened to try, and they cannot measure gain (see below). Labels follow `schemas/labels.schema.json`. Without `-gain`, `Densify` records matches only.
- Rollout labels (`Densify -rollouts N -horizon H`, `scripts/slurm/07_rollouts.sh`) measure what a move leads to over many iterations instead of one burst. From a logged state, `Densify` continues the optimizer itself (`optimize_SA` under an `SAControl`) for $H$ iterations: dequeue, long rules, burst, and a uniform symbolic move, with the depth schedule and step count where the run left them. It does this once per seed with no symbolic move, and once per seed after each match the optimizer would accept. Every arm uses the same seeds, so arms differ only in the first move. A rule's rollout gain at horizon $h$ is the drop in best cost after $h$ iterations, averaged over seeds. A rejected match (cost after the move above the state's cost) leaves the state unchanged, so its gain is 0 without a rollout. The symbolic thread runs synchronously inside a rollout, so a rollout depends only on its seed.

**What the first live logs showed.** A 10-minute run on 5 small circuits (job `04`) logged 28,121 attempts. About 99% were `no_match` or `skipped_gates`, every match was accepted, and only about 25% of symbolic threads found any move before using up their 20% budget. All symbolic attempts together took 4 to 11% of the run's wall time, and they overlap with egglog. So the policy's lever is the share of threads that find a move and the value of the move chosen, not CPU time saved.

**What the first collection campaign showed.** Campaign `c1` (99 training circuits, IBM-Eagle, seeds 1 and 2, 600 s) produced 198 valid runs with 2,628 states and 101,363 attempts. Of the attempts, 89.5% were `no_match`, 8.9% `skipped_gates`, and 1.7% accepted; 65% of threads found a move. Three facts shaped the next steps:
- Every one of the 1,706 matched moves left the cost unchanged. Symbolic rules reorder gates, and the saving appears only in the following burst, so a rule's value has to be measured through that burst. The c1 burst log cannot attribute a burst to the move that fed it, which is why bursts now record `symb_step` and `symb_rule_id`, and why densify measures gain directly.
- Only 54 of the 330 rules ever matched, and 10 rules account for 81% of matches. A context-free policy that samples rules by their match rate is therefore a required baseline: the GNN has to beat it, not just uniform.
- Bursts after a successful thread removed 2.02 gates on average, against 1.80 after a thread that found nothing. That gap is weak evidence, because the log could not say which burst used the move.

**What the densify campaign showed.** A smoke test on 10 states found gain on only 5 of 109 matches, which briefly suggested labeling matches only. The full campaign `m1` (all 198 c1 runs, up to 8 states each, with gain bursts) contradicts that:
- 1,332 states, 439,560 rule checks, and 10,097 matches. Of the 9,518 matches with a known gain, 8,301 had gain 0, 1,157 had positive gain, and 60 had negative gain. 500 of the 1,332 states (38%) have at least one rule with positive gain, across 74 circuits. The smoke test's sample was too small.
- Labeling took a median of 222 s per state and at most 1,795 s. The gain bursts are 80 to 95% of that time. 3 of the 40 tasks hit the 1 h limit and lost the state they were working on.
- Matching alone took 0.33 s per rule on a 1,500-gate state and about 23 s per rule on a 17,000-gate one, so later campaigns skip states over 5000 gates. That cap is a guess at about 15 minutes per state.
- Stage 1 trains both heads. The gain labels are sparse (12% of matches are positive), so the gain loss covers matched rules only, as planned.
- c1 and m1 cover only the training circuits. Validating Stage 1 needs a collection and densify campaign on the validation circuits (`05_collect.sh <name> ibmnew "1 2" 600 val`).

**What the baselines showed.** `qpolicy.eval.offline` replays the symbolic thread on each labeled state. It tries rules in a policy's order, counts every try against the 66-try budget (skipped rules included), and applies the first match. On the 275 validation states, with rates fit on the training split:

| Policy | Threads that find a move | Tries per thread | First move has positive gain | Mean gain per thread |
|---|---|---|---|---|
| uniform | 74.7% | 35.2 | 5.7% | 0.092 |
| match rate, sampled | 94.2% | 5.9 | 6.9% | 0.107 |
| match rate, greedy | 94.2% | 4.8 | 5.7% | 0.081 |
| match rate + gain, sampled | 94.2% | 6.0 | 9.0% | 0.146 |
| match rate + gain, greedy | 94.2% | 5.6 | 18.2% | 0.297 |
| oracle (matched rules first, highest gain first) | 94.2% | 4.8 | 24.7% | 0.444 |

The rest of the states (5.8%) have no matching rule at all. Two mirror-image rules that move an `rz` past the symbolic slot (rules 232 and 276) match 88% of training states and 94% of validation states. So a context-free policy already finds a move in every state where one exists, in about 5 tries. Context can only help with which move to apply. The gap between the best baseline and the oracle is 0.15 gain per thread, and that gap is what the GNN has to close. Stage 1 therefore picks checkpoints by mean gain per thread in this replay, not by recall@k.

**Stage 1: supervised training (contextual bandit).**

```
for epoch in 1..E:
  for batch in loader(train_states):          # PyG Batch of circuits + their labeled (rule, outcome) pairs
    g, h, v = circuit_encoder(batch.graph)    # once per state
    r = rule_encoder(rule_graphs)             # all rules in the gate set
    m_logit, gain = scorer(g, h, r[batch.rule_ids])
    loss = BCE(m_logit, batch.matched)
         + λ * Huber(gain[matched], -batch.delta_cost[matched])
    loss.backward(); clip_grad_norm(1.0); AdamW.step()   # lr 3e-4, wd 1e-2, cosine schedule
  validate: replay the thread on validation states (qpolicy.eval.offline); match AUROC
  checkpoint on best validation mean gain per thread
```

**What the first Stage 1 run showed.** `qpolicy.train.train_supervised` trained on the 1,328 training states for 40 epochs on a laptop CPU (11 s per epoch). The best checkpoint (epoch 9) on the 275 validation states:
- Match AUROC 0.982, the same as the context-free match rate. The GNN's match head adds nothing yet.
- Its gain head separates positive-gain matches better than per-rule mean gain does (AUROC 0.903 against 0.849).
- Mean gain per thread 0.162 sampled and 0.238 greedy, against 0.146 and 0.297 for match rate plus gain. The 95% bootstrap intervals over states overlap, and they are optimistic because states cluster in 19 circuits.
- The default $\beta = 1$ underweights gain for every policy. At $\beta = 10$, chosen on validation and so optimistic, match rate plus gain reaches 0.418 greedy against the oracle's 0.444, and the GNN reaches 0.321.

With single-burst gain labels, a context-free policy is within 0.03 gain per thread of the oracle. The offline labels leave the GNN almost no room to win, so an offline win cannot be the project's evidence. The next steps are an online comparison of uniform and the context-free policy inside Qsymb, and gain labels that look further ahead than one burst.

**Labels that look ahead.** The policy should learn which move leads somewhere better later, not which move pays off in the next burst. So the next labels are rollout labels, starting with $H = 10$ iterations and $N = 4$ seeds. A smoke campaign measures their cost and noise before the full campaign is sized. Stage 1 then trains its gain head on the rollout gain at horizon $H$ (`python -m qpolicy.data.dataset --horizon`), and the offline replay scores policies by that gain.

**Rollout noise, and two fixes under test.** The smoke campaign (5 states, 2 seeds, $H = 5$) ran cleanly but measured no signal. In every state, the spread between arms' mean gains was smaller than seed noise alone would produce. In `C17_204` the same start ended at 176 or 189 gates depending only on the seed. Arms share seeds, but the optimizer draws from one random stream, so once an arm's circuit differs its later draws no longer line up with the base's. Two labelings now run on the same states for comparison (`07_rollouts.sh ... <mode>`, `qpolicy.eval.compare_labels`):

- `reseed` keeps the rollouts but reseeds every iteration from the seed and the step, so arms draw the same numbers at the same step.
- `tree` drops the randomness instead. It skips long rules and ILP, fixes the chunk window, and expands two symbolic moves, each followed by a burst at the run's depth schedule. A move's label is the best cost within two moves. It has no noise, but it describes a simplified optimizer, so it is only useful if its rankings agree with the real optimizer's.

**What the comparison showed** (19 states of v1, 4 seeds, $H = 5$). Reseeding did not reduce the noise. The stochastic and reseeded campaigns pick the same best move in 4.7 of 12 states (chance 2.5), so at 4 seeds a rollout label is mostly noise. The tree's best move matched the stochastic campaign's in 9.0 of 12 states (chance 5.9), and its one-move gain, which equals the burst gain, matched slightly better (9.7). The tree cost about a fifth as much. In 7 of 19 states no move changed anything. The tree campaign also matched a slightly different set of rules than the two rollout campaigns in 10 of 19 states, while those two matched identically; the cause is not yet known. A 32-seed stochastic campaign on the same states (`cmp_stoch32`, one seed per process, about 2 hours of wall time for 282 CPU-hours) is the reference.

**What 32 seeds showed.** One seed's final cost varies with a standard deviation of 0.4 to 2.3 gates in most states, and 8.5 on the 594-gate state, so a rollout gain needs tens of seeds to resolve differences of one gate. In 7 of 19 states no move changes anything over 5 iterations. Of 161 accepted moves, 17 have a gain more than two standard errors above 0 (mostly 0.5 to 2.3 gates) and 10 more than two below. The one-move tree, which is the burst gain, ranks moves with a within-state rank correlation of 0.73 against 32 seeds, and the second move adds nothing. Moves it marks as gaining average $+0.95$ at 32 seeds, against $-0.08$ for the rest, and it marks 11 of the 15 clearly gaining moves that have a tree label. Its blind spot is harm: all 10 clearly harmful moves have a burst gain of 0 or none. (An earlier note said it picks the 32-seed best move in 11 of 12 states; that counted whether the 32-seed best was among the tree's tied best moves, which is easy when the tree ties several moves. A policy must pick one.)

What matters for a policy is the expected 32-seed gain of the move it picks, with ties broken at random, per decision over 5 iterations:

| Policy | All 19 states | 12 states where moves differ |
|---|---|---|
| Oracle (32-seed best) | $+0.54$ | $+0.86$ |
| Context-free rule ranking, fit on the other 18 states | $+0.48$ | $+0.77$ |
| Burst gain, ties at random | $+0.39$ | $+0.62$ |
| Uniform random, Qsymb's current choice | $+0.01$ | $+0.02$ |
| Worst move | $-0.33$ | $-0.53$ |

The choice of move matters (about 1.4 gates between best and worst where moves differ), uniform choice captures none of it, and a context-free ranking captures about 90%. Context can add at most about 0.09 gates per decision on these states. Gains appear in the first iteration and persist, while harm grows after it: clearly helpful moves average $+1.33$ after iteration 1 and $+1.13$ after 5, clearly harmful ones $-0.27$ then $-0.70$. Rules 243 and 287 help on average ($+0.56$, $+0.60$) and rule 294 hurts ($-0.26$), while the most common rules (232, 276, 41, 49) average near zero but help in some states and hurt in others. These are 12 states, so the margin between the context-free ranking and the oracle is not settled.

**Next: a live test, and rollout labels for the GNN.** A ranking fit only on the training split's burst gains (`rankings/c1_burst_b10.json`, top rules 162, 3, 183, 238, 282, 287, 243, 232) reaches $+0.47$ per decision on the 19 validation states in a simulation of the symbolic thread (budget 66, first match applied, a rejected match is no move), against $+0.56$ for the oracle and $+0.02$ for uniform. The fork's `-policy ranked -ranking <file>` runs it live, and `08_online_eval.sh` compares it with uniform on the validation circuits over 5 seeds at 600 s. In parallel, a 32-seed, 5-iteration rollout campaign on the training circuits gives the GNN labels that include harm.

**What the live test showed** (`eval_v1rank` and `eval_v1rank2`, 20 validation circuits, 5 seeds, 600 s). The ranked policy did not beat uniform. Mean two-qubit reduction was 6.68% for ranked against 7.14% for uniform, a per-circuit difference of $-0.46 \pm 0.61$ percentage points; ranked ended with fewer gates on 6 circuits, more on 6, and the same on 8. Ranked was no faster either: 3.12% against 3.13% at 60 s and 5.42% against 5.67% at 300 s. The ranking did change the moves: ranked mostly applied rules 232 and 287, uniform spread its moves over 276, 232, 49, 41 and 294. Both applied about the same number of symbolic moves per run (9.0 against 9.9), but ranked symbolic threads took more than twice as long (39 s against 17 s), because its top rules are slow to match (287 averages 12 s per try, 243 about 10 s), so a smaller share of bursts started from a symbolic move (33% against 42%). The offline estimate measured one decision followed by uniform play for 5 iterations; it did not carry over to a policy applied at every decision over a whole run.

**Time explains the tie, and gives the GNN headroom.** Densify records how long every rule takes to check on every labeled state. Replaying the symbolic step with those times on the 275 validation states (burst gain): uniform gains $+0.094$ per step in 4.4 s, the live ranking $+0.418$ in 19.8 s, so per minute of symbolic work they are equal ($+1.29$ and $+1.27$), as the live test found. Check time depends strongly on the circuit: rules 287 and 243 take a median of 2.4 s per try but 33 s at the 90th percentile and up to 200 s, with a rank correlation of about 0.7 with gate count. A fixed ranking ordered by expected gain per millisecond of checking (`qpolicy.eval.ranking --time-labels runs/densify_m1`, fit on training states only) reaches $+10.3$ per minute, about 8 times uniform, and an oracle that tries the best match first reaches $+28.9$. Under a time-aware objective, context matters: the oracle is about 3 times the best fixed ranking, because only a circuit-aware policy can predict which rules will be slow. The GNN can learn check time from the labels that already exist, with no new labeling.

Two live runs test this, each about 40 SU against the existing uniform runs: the time-aware ranking (`rankings/c1_burst_time.json`), and a control that tries common rules with the worst training gain first (`rankings/c1_burst_bneg10.json`, $\beta = -10$; $+0.007$ per step offline, also fast). A literal reversal of the ranking was rejected as the control, because its first 66 rules match nothing on any validation state, so it would switch symbolic moves off rather than make bad ones.

**What those runs showed** (`eval_v1time`, `eval_v1inv`, same circuits, seeds and budget). No fixed ranking beat uniform. Mean two-qubit reduction at 600 s:

| Policy | Reduction | Difference from uniform per circuit | Fewer / more gates than uniform (of 20) |
|---|---|---|---|
| Uniform | 7.14% | | |
| Time-aware ranking | 6.76% | $-0.38 \pm 0.32$ points | 3 / 8 |
| Trained ranking | 6.68% | $-0.46 \pm 0.61$ points | 6 / 6 |
| Inverted-gain control | 6.47% | $-0.67 \pm 0.34$ points | 1 / 10 |

The time-aware ranking did what it was built for: symbolic steps of 3.3 s against 3.8 s for uniform, and 14.2 symbolic moves reaching a burst per run against 9.9 (55% of bursts against 42%). It still did not help, because it spent those moves almost entirely on rule 276 (1,252 of them), a common rule with no gain. The bad-policy control is the only one that looks worse than uniform, by about two standard errors, and it was slowest early (2.64% at 60 s against 3.13%). Every fixed ranking repeats itself: consecutive symbolic moves use the same rule 78 to 85% of the time, and only 14 to 28% of the moves in a run use distinct rules, against 11% and 67% for uniform. States are rarely revisited under any policy (1 to 2%).

Reading: at the run level the order of symbolic rules is a weak lever. A deliberately bad order costs a little, and none of the good orders tested beats uniform. Per-decision gains measured offline, per try or per second, did not add up over a run. One explanation consistent with the logs, not tested, is that a fixed order keeps applying the same rule and gives up the variety of moves that uniform choice provides.

**Stage 2: iterate on the policy's own data.**
1. Serve the current checkpoint and collect new runs with `RemotePolicy`, keeping $\varepsilon = 0.1$ so every rule is still tried sometimes.
2. Relabel the new states, add them to the dataset, and retrain.
3. Repeat 2 or 3 rounds.

This corrects distribution shift without the complexity of full reinforcement learning. PPO with an entropy bonus, with reward equal to the cost reduction per step under a fixed time budget, is a stretch goal.

**Stretch goal: gate-set conditioning.** Train on IBM-Eagle and Nam together, feeding the gate set to the model through the rule encoder and gate-type features, and evaluate zero-shot on `ion` or `rigetti`.

## Project file layout

```
final_proj/
├── PROJECT.md                 # rewritten for this project
├── OVERVIEW.md  DIRECTIONS.md  references/
├── third_party/qsymb/         # git submodule: our fork of VeriGu/QSymb
│   └── SymbolicOptimizer/src/main/java/
│       ├── policy/{RuleProposer,UniformProposer,RemoteProposer}.java
│       ├── trajectory/{TrajectoryLog,FileTrajectoryLog,AttemptOutcome}.java
│       ├── Densify.java                            # offline labels for logged states
│       └── SymbolicThread.java  Optimizer.java     # small edits
├── pyproject.toml  uv.lock
├── src/qpolicy/
│   ├── data/      schema.py  qasm_graph.py  rules.py  registers.py  splits.py  dataset.py
│   ├── model/     embeddings.py  circuit_gnn.py  rule_encoder.py  scorer.py  policy.py
│   ├── train/     train_supervised.py  iterate.py
│   ├── serve/     server.py                       # ZeroMQ inference server
│   ├── run/       qsymb.py                        # launches Java runs (collect / eval)
│   └── eval/      baselines.py  offline.py  run_eval.py  plots.py
├── configs/       model.yaml  train.yaml  collect.yaml  eval.yaml
├── schemas/       JSON Schemas for the run logs (the Java/Python contract)
├── scripts/slurm/ 00_pull_image … 07_rollouts (written); train, eval (to do)
├── tests/         test_qasm_graph.py  test_model.py  test_server.py  test_rules.py
└── data/ runs/    # gitignored: logs, parquet datasets, checkpoints, TensorBoard
```

## Milestones

1. Done. Reproduce the uniform baseline on 5 small benchmarks on RCC. All 5 matched the paper's two-qubit-gate counts exactly (job `03`).
2. Done. Add `RuleProposer`, `UniformProposer`, and the trajectory log, then run them live. Job `04` produced 5 valid run logs.
3. Nearly done. Python data pipeline: schema loader, circuit and rule graphs, register normalization, family splits, the labels loader, and `dataset.py` are done. Collection campaign `c1` and densify campaign `m1` are done. Next is a collection and densify campaign on the validation circuits.
4. In progress. Model, baselines, offline replay, and the Stage 1 training script are done. The first run does not beat the context-free baseline (see above).
5. Add `server.py` and `RemotePolicy`, then run an end-to-end smoke test.
6. Run Stage 2 iterations, then the full evaluation on IBM-Eagle and Nam.
7. Stretch goals: gate-set conditioning, PPO.

## Verification

- **Unit tests:**
  - QASM to graph conversion preserves gate count and wire order.
  - The model's output is unchanged when the input node order is permuted.
  - Rule JSON loads correctly for every gate set.
  - The server round trip works.
- **Parity:** with `-policy uniform` and a fixed seed, the fork's output matches the unmodified build's.
- **Soundness:** every final circuit passes Qsymb's `qiskit_equivalence_checker.py` against its input.
- **End-to-end smoke test:**
  - Train on one small circuit family for a few minutes.
  - Start `server.py`, then run `Optimizer -policy remote` on `tof_3` for 60 s.
  - Confirm that the logs show policy calls and that the output passes the equivalence check.
- **Evaluation:** run the test split with 3 seeds at 10-minute and 60-minute budgets, comparing the policy with uniform and with a match-rate baseline that samples rules by their training match frequency, and report:
  - 2-qubit-gate count at fixed times
  - time to reach the uniform policy's 60-minute result
  - share of symbolic threads that find a move, and moves found per run
  - server latency per call
