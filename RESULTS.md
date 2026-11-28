# Results

This file collects the project's main findings and ties each one to the campaign, seeds and Slurm job that produced it. [PLAN.md](PLAN.md) describes the system's design and [DECISIONS.md](DECISIONS.md) the reasoning behind each step.

## Summary

The project asked whether learning which symbolic rule Qsymb tries next would make it reach smaller circuits, or reach them sooner. Offline labels predicted a large gain per decision for a learned rule order over Qsymb's uniform random choice. Live, on 20 held-out IBM-Eagle circuits, no learned rule order beat uniform choice, either in final two-qubit count or in time to reach uniform's result. A deliberately bad order did slightly worse, so rule order matters, but only weakly. The learned orders did make the symbolic step find a match in fewer tries. The circuit-aware GNN was trained and evaluated offline, where it did not beat a context-free ranking. It was not tested live.

## Common settings

Unless a row says otherwise:

- Gate set `ibmnew` (IBM Eagle). Objective: two-qubit gate count (`TWO_Q` in every logged run).
- Optimizer runs last 600 s, with Qsymb's settings from `optimize.sh` (reversed long rules, ILP, symbolic rules `anchored_ibmnew_q3.txt`).
- Circuits come from `splits/`: training circuits for collection campaign `c1`, validation circuits (20) for `v1` and every live evaluation.
- The symbolic step tries at most 66 rules ($0.2 \times 330$), skipped rules included, and applies the first match. A match that raises the cost is rejected.
- "Gain" is two-qubit gates saved relative to making no symbolic move.

## Campaigns

| Campaign (`runs/`) | What it is | Size | Slurm job | Commits (project / fork) | SU |
|---|---|---|---|---|---|
| `forklog_64084490` | Parity check of the fork against the paper | 5 circuits | 64084490 | `bb31f77` / `b28e2e6c` | 2 |
| `collect_c1` | Logged uniform runs, training circuits | 99 circuits, seeds 1 and 2 | 64031670 | `ccdd491` / `ba4b02ea` | 69 |
| `collect_v1` | Logged uniform runs, validation circuits | 20 circuits, seeds 1 and 2 | 64081217 | `d0b1ef6` / `f6d73ba7` | 14 |
| `densify_m1` | Burst-gain labels on `c1` states | 8 states per run | 64040892 | `76ae0ed` / `bbab68ff` | 324 |
| `densify_v1` | Burst-gain labels on `v1` states | 8 states per run | 64081662 | `d0b1ef6` / `f6d73ba7` | 65 |
| `train_s1a` | Stage 1 GNN training on `data/c1v1.pt` | 1,328 training, 275 validation states | local | | 0 |
| `densify_rsmoke` | Rollout smoke test | 5 states, 2 seeds, 5 iterations | 64084487 | `bb31f77` / `b28e2e6c` | 15 |
| `densify_cmp_stoch` | Stochastic rollouts | 19 states, 4 seeds, 5 iterations | 64109099 | `84aca82` / `7d3d16df` | 124 |
| `densify_cmp_reseed` | Rollouts reseeded every iteration (option since removed) | same 19 states, 4 seeds | 64109105 | `84aca82` / `7d3d16df` | 134 |
| `densify_cmp_tree` | Deterministic two-move lookahead | same 19 states | 64109123 | `84aca82` / `7d3d16df` | 36 |
| `densify_cmp_stoch32` | Reference rollouts | same 19 states, 32 seeds, one seed per process | 64141028 | `f588813` / `1a650f83` | 607 |
| `eval_v1rank` | Live: uniform (the ranked half crashed, see below) | 20 circuits, seeds 1 to 5 | 64146744 | `19665fa` / `fab12121` | about 40 |
| `eval_v1rank2` | Live: trained ranking `rankings/c1_burst_b10.json` | 20 circuits, seeds 1 to 5 | 64149847 | `4fc7d19` / `3bb3da6d` | about 40 |
| `eval_v1time` | Live: time-aware ranking `rankings/c1_burst_time.json` | 20 circuits, seeds 1 to 5 | 64152051 | `b8e6244` / `3bb3da6d` | about 40 |
| `eval_v1inv` | Live: inverted-gain control `rankings/c1_burst_bneg10.json` | 20 circuits, seeds 1 to 5 | 64152056 | `b8e6244` / `3bb3da6d` | about 40 |

SU values come from Slurm's billing records, except the live evaluations, which are estimates. The 19 rollout states are one state from each of 20 evenly spaced `v1` runs; `hwb6_56` has no state under 5000 gates. All four rollout campaigns label exactly the same states.

## Findings

### 1. The fork reproduces the paper

`forklog_64084490` ran 5 small circuits with the fork's logging and control code in place. All 5 ended within one two-qubit gate of the paper's results (4 matched exactly). Normal runs never use the rollout or reseeding paths, so later fork changes do not affect them.

### 2. Offline, a context-free ranking is close to the best possible choice

Replaying the symbolic step on burst-gain labels (`densify_m1` for fitting, `densify_v1` for evaluation, 275 validation states; `python -m qpolicy.eval.offline`):

| Policy | Threads that find a move | Mean gain per thread |
|---|---|---|
| Uniform | 74.7% | 0.092 |
| Match rate plus gain, greedy ($\beta = 1$) | 94.2% | 0.297 |
| Match rate plus gain, greedy ($\beta = 10$, chosen on validation) | 94.2% | 0.418 |
| Oracle | 94.2% | 0.444 |

Rules 232 and 276 match 94% of validation states, so any context-free policy finds a move whenever one exists, in about 5 tries.

### 3. The Stage 1 GNN did not beat the context-free ranking offline

`train_s1a` (40 epochs, best checkpoint at epoch 9). On the 275 validation states, its mean gain per thread was 0.162 sampled and 0.238 greedy, against 0.146 and 0.297 for match rate plus gain at the same $\beta = 1$ (finding 2). Its match head scored an AUROC of 0.982.

### 4. Rollout labels need tens of seeds

The same 19 states, labeled four ways (`python -m qpolicy.eval.compare_labels runs/densify_cmp_stoch runs/densify_cmp_reseed runs/densify_cmp_tree runs/densify_cmp_stoch32`):

- At 4 seeds, the stochastic and reseeded campaigns, which measure nearly the same quantity, had a within-state rank correlation of only 0.29. Reseeding every iteration did not reduce seed noise: the noise on an arm's mean gain from seeds alone was 0.54, against 0.61 without reseeding.
- At 32 seeds, the seed-to-seed standard deviation of a no-move rollout's final cost has a median of 0.91 gates over the 19 states and reaches 8.48 on the 594-gate state. The split-half best-move agreement rose to 6.5 of 12 states (chance 2.1).
- The deterministic tree cost 7.5 CPU-hours for the 19 states, against 299 for 32-seed rollouts.

### 5. Uniform choice gains nothing per decision, and burst gain is a partial proxy

From `densify_cmp_stoch32` (32 seeds, 5 iterations, 161 accepted moves over 19 states):

- In 7 of 19 states, no move changed anything. 17 moves had a gain more than two standard errors above zero (mostly 0.5 to 2.3 gates), and 10 more than two below.
- Expected 32-seed gain of each policy's pick, ties broken at random:

| Policy | All 19 states | 12 states where moves differ |
|---|---|---|
| Oracle (32-seed best) | $+0.54$ | $+0.86$ |
| Context-free rule ranking, fit on the other 18 states | $+0.48$ | $+0.77$ |
| Burst gain | $+0.39$ | $+0.62$ |
| Uniform random | $+0.01$ | $+0.02$ |
| Worst move | $-0.33$ | $-0.53$ |

- The ranking fit only on training burst gains (`rankings/c1_burst_b10.json`) reaches $+0.47$ per decision on these states in a simulation of the symbolic step.
- Burst gain ranks moves with a within-state rank correlation of 0.73 against 32 seeds, and the moves it marks as gaining average $+0.95$ against $-0.08$ for the rest. It misses harm: all 10 clearly harmful moves have a burst gain of 0 or none. Helpful moves pay off at once ($+1.33$ after one iteration, $+1.13$ after five), while harm grows ($-0.27$, then $-0.70$).

### 6. Live, no learned rule order beat uniform

The four live campaigns, compared circuit by circuit with each circuit's mean over seeds 1 to 5 (`python -m qpolicy.eval.online runs/eval_v1rank runs/eval_v1rank2 runs/eval_v1time runs/eval_v1inv`; all 400 runs finished):

| Policy | Reduction at 60 s | at 300 s | at 600 s | Difference from uniform at 600 s, per circuit | Fewer / more gates than uniform (of 20) |
|---|---|---|---|---|---|
| Uniform | 3.13% | 5.67% | 7.14% | | |
| Time-aware ranking | 3.10% | 5.51% | 6.76% | $-0.38 \pm 0.32$ points | 3 / 8 |
| Trained ranking | 3.12% | 5.42% | 6.68% | $-0.46 \pm 0.61$ points | 6 / 6 |
| Inverted-gain control | 2.64% | 4.96% | 6.47% | $-0.67 \pm 0.34$ points | 1 / 10 |

No learned order was faster either. On the 10 circuits where uniform makes progress, with uniform's median final count as the target, uniform reached it in 64% of runs, the trained ranking in 50% and the time-aware ranking in 36%. Per circuit, time to reach it differed from uniform by $-8 \pm 45$ s and $-1 \pm 50$ s.

### 7. Learned orders make the symbolic step efficient but repetitive

From the trajectory logs of the same campaigns:

| Policy | Tries per step | Seconds per step | Symbolic moves reaching a burst, per run | Consecutive moves with the same rule | Distinct rules among moves |
|---|---|---|---|---|---|
| Uniform | 48.5 | 3.8 | 9.9 (42% of bursts) | 11% | 67% |
| Trained ranking | 35.7 | 12.4 | 9.0 (33%) | 80% | 28% |
| Time-aware ranking | 23.1 | 3.3 | 14.2 (55%) | 85% | 14% |
| Inverted-gain control | 24.7 | 2.7 | 13.0 (55%) | 78% | 18% |

The trained ranking's top rules are slow to check (287 averages about 12 s per try, 243 about 10 s). The time-aware ranking fixed that and delivered more moves, but spent 1,252 of them on rule 276, which gains nothing. Runs rarely revisit a state under any policy (1 to 2%).

### 8. Check time explains the first tie, and depends on the circuit

From the check times Densify recorded on `densify_m1` and `densify_v1` (1,607 states). Rules 287 and 243 take a median of 2.4 s per try, 33 s at the 90th percentile and up to 200 s, with a rank correlation of about 0.7 with gate count. Replaying the symbolic step on the 275 validation states with these times:

| Policy | Gain per step | Seconds per step | Gain per minute of symbolic work |
|---|---|---|---|
| Uniform | $+0.089$ | 4.4 | $+1.22$ |
| Trained ranking | $+0.418$ | 19.8 | $+1.27$ |
| Time-aware ranking | $+0.218$ | 1.3 | $+10.32$ |
| Inverted-gain control | $+0.007$ | 1.4 | $+0.31$ |
| Oracle (best match first, nothing when no rule matches) | $+0.444$ | 0.9 | $+29.05$ |

Per minute, the trained ranking and uniform are about equal, as the live test found. The time-aware ranking's large offline advantage did not carry over live (finding 6).

### 9. Engineering findings

- 13 pairs of rules in `anchored_ibmnew_q3.txt` are exact duplicates, so 330 rules have 317 distinct keys. The first live ranked campaign crashed on this before any run started; rankings now identify rules by index.
- The matcher occasionally misses one of rules 36, 41, 49 or 55 in one process while others find it. It changed match sets in 10 of 19 states between the tree and rollout campaigns, and in one of 32 seed processes for two states of `densify_cmp_stoch32`. The cause is not known.
- With no logging configuration, the fork logs at DEBUG level, and one statement made labeling logs gigabytes per campaign against megabytes of labels.

## Conclusion and limits

In this setting, learning which symbolic rule to try, the improvement Qsymb's authors suggest, did not improve Qsymb's results or speed. Offline per-decision gains, measured per try or per second, did not add up over full runs. One explanation consistent with finding 7, not tested, is that deterministic orders give up the variety of moves that random choice provides.

The evidence has limits. The circuit-aware GNN never ran live. Twenty circuits with 5 seeds cannot detect differences below about one percentage point. Every live order was deterministic, so a sampled order (for example the time-aware ranking with $\varepsilon = 0.3$) is untested. Only the IBM-Eagle gate set, 600 s runs and states under 5000 gates were studied.

## Reproducing the numbers

Every number above comes from these commands, run from the repository root on the synced campaign directories. Uniform figures that average over random rule orders use a fixed seed but can differ slightly from one-off runs.

| Finding | Command |
|---|---|
| 1 | `uv run python scripts/validate_runs.py runs/forklog_64084490/logs` and the job's own summary in `runs/slurm/qsymb-forklog_64084490.out` |
| 2 | `uv run python -m qpolicy.eval.offline data/c1v1.pt val` and, for the $\beta = 10$ row, the same with a trailing `10` |
| 3 | `runs/train_s1a/metrics.jsonl` (epoch 9), against the $\beta = 1$ rows of finding 2 |
| 4 | `uv run python -m qpolicy.eval.compare_labels runs/densify_cmp_stoch runs/densify_cmp_reseed runs/densify_cmp_tree runs/densify_cmp_stoch32` |
| 5 | `uv run python -m qpolicy.eval.reference runs/densify_cmp_stoch32 --tree runs/densify_cmp_tree --ranking rankings/c1_burst_b10.json` |
| 6, 7 | `uv run python -m qpolicy.eval.online runs/eval_v1rank runs/eval_v1rank2 runs/eval_v1time runs/eval_v1inv --diagnostics` |
| 8 | `uv run python -m qpolicy.eval.check_time --eval runs/densify_v1 --also runs/densify_m1 --ranking rankings/c1_burst_b10.json --ranking rankings/c1_burst_time.json --ranking rankings/c1_burst_bneg10.json` |

The rankings themselves come from `uv run python -m qpolicy.eval.ranking data/c1v1.pt <out.json>`, with `--beta 10` (trained), `--beta -10` (control) or `--time-labels runs/densify_m1` (time-aware).
