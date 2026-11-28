# Data contracts between the Qsymb fork and `qpolicy`

The Java optimizer writes these files when it is run with `-log-dir <dir>`. The Python package reads them. Both sides validate against the JSON Schemas in this folder. Changing a field means changing the schema, the Java writer, and the Python reader in the same commit.

One optimizer run writes one directory. All five files are created when the run starts, so a run that never reaches a symbolic attempt still has an empty `attempts.jsonl`. Each file has exactly one writer thread, so no file is shared between threads.

| File | Writer | One line per | Schema |
|---|---|---|---|
| `run.json` | main thread, once at start | run | `run.schema.json` |
| `rules.json` | main thread, once at start | rule set | `rules.schema.json` |
| `states.jsonl` | main thread | circuit handed to the symbolic thread | `state.schema.json` |
| `bursts.jsonl` | main thread | egglog saturation burst | `burst.schema.json` |
| `attempts.jsonl` | symbolic thread | symbolic rule attempt | `attempt.schema.json` |

`Densify` writes one more file per run, outside the run directory: `labels.jsonl`, with one line per labeled state (`labels.schema.json`). Each line lists every rule's match outcome on that state, and each match's `cost_after`. With `Densify -gain`, each match also gives the result of the burst the optimizer would run next on the rewritten circuit, and `base` gives the same burst on the unrewritten state. Every burst on a line uses the same `depth` and `chunk_seed`, so a rule's gain is `base.cost_out - burst.cost_out` unless either burst timed out. Without `-gain`, a line has no `depth`, `chunk_seed`, `base`, or `burst`. With `Densify -rollouts`, a line has `rollouts`: the `horizon`, the `seeds`, and `base`, the best cost after each iteration of the rollouts that start with no symbolic move. Every match the optimizer would accept (`cost_after` at most the state's cost) has a `rollout` with the same shape, one row per seed. `rollouts.reseed` is true in files written by a since-removed `Densify -reseed` option, which reseeded the optimizer every iteration (only `densify_cmp_reseed`); other files lack it or set it false. With `Densify -tree`, a line has `tree` instead: a deterministic two-move lookahead with no long rules, no ILP and one chunk window (`chunk_seed`). `tree.base` is the burst on the state at `depth`, with `next` listing every move the optimizer would accept on that burst's output and the cost after one more burst at `next_depth`. Every accepted match has a `tree` node of the same shape, starting from the rewritten circuit. A node whose burst timed out has no `next`. `hash` names a burst's output circuit, and `cached` marks a burst whose input already appeared in the state's tree, so its `wall_ms` is 0. A rule's tree gain is the best cost within two moves without it minus the best with it. A rollout or tree campaign writes one file per shard, `labels_<shard>.jsonl`. One file uses one mode throughout.

## Rule ids

`rule_id` is the index into the exact list `SymbolicThread` samples from. That list is the valid monomial rules followed by the valid matrix rules, after `optimize_SA` filters them. `rules.json` is written from that same list, so ids in `attempts.jsonl` always resolve against the `rules.json` in the same directory.

Ids are only meaningful within one run directory. To compare rules across runs, use `rules[i].key`, a SHA-256 hex digest of the rule's `lhs_text`, a newline, and its `rhs_text`.

## Costs

Every `cost_*` field is the run's optimization objective (`objective` in `run.json`). The default objective is the two-qubit-gate count.

## States

Each `states.jsonl` line holds a complete OpenQASM 2.0 program with one `qreg q[n]`, where `n` is the input circuit's qubit count. The count stays fixed for the run even if rewrites leave some qubits idle. The same circuit can be logged at several steps, so an attempt names its thread by `(state_hash, step)`.

## Bursts and symbolic moves

The symbolic thread runs in the background. The main thread picks up its result only if the thread has finished by the next burst, so a move can feed a later burst or none at all. When a burst's input is the result of an accepted move, the burst record names it with `symb_step` (the step of the thread that made the move) and `symb_rule_id`. Runs logged before this field existed, such as campaign `c1`, have neither field.
