# Decisions

This file records each project decision, why it was made, and who made it. New decisions are added at the end of the matching section.

**Who** takes one of three values:

- **Independent**: the assistant chose without input from the user on that choice. Choices inside an approved plan count as independent: the user approved the whole plan, not each item.
- **With user**: the user asked, picked an option, corrected the assistant, or the two worked it out together.
- **User directive**: the user stated it as a requirement.

**Status** is current, superseded (wholly or partly), on hold, or not pursued. A status other than current names the later decision or result behind it. Dates are UTC. Sources are the two project chat logs (November 17, and November 19 to 27, 2026), extracted by a separate agent and checked against the assistant's own record of the session.

## Reading and directions

1. **References named after their titles** (Nov 17). The PDFs in `references/` were renamed to snake_case versions of the paper titles. User directive. Superseded by 9.
2. **`OVERVIEW.md` with a citation graph** (Nov 17). It has a Mermaid graph (a solid arrow means "builds on or uses", a dotted arrow means "cites only"), an edge table, and a section per paper. User directive. The assistant chose the format and the arrow styles. Current.
3. **Reading order** (Nov 17). Each paper comes after every paper it cites. In a tie, egglog goes before QUESO so that QUESO sits next to Quasar. Independent. Superseded by 7 and 8.
4. **Quartz file name** (Nov 17). The name leaves out "(Extended Version)" so that it is exactly the snake_case title. Independent. Current.
5. **Adversarial review of `OVERVIEW.md`** (Nov 17). Three reviewers on different models checked the document against the PDFs, using a rubric that checks claims against the sources. Fable had no credits, so the review ran on Opus and Sonnet. The assistant verified the findings before applying them. Independent. The user asked for a reviewer but not for this setup. Current.
6. **Mechanism table and pipeline diagram** (Nov 19). These show which papers use e-graphs, SMT, probabilistic checks, ILP or PB solvers, other search, or rule synthesis. User directive. The assistant chose the columns and colors. Current.
7. **Remove AI-artifact passages from `OVERVIEW.md`** (Nov 19). The reading-order section, the rename note, and the edge-count lines were removed. One sentence explaining the arrows stays. User directive. The assistant kept the arrow sentence. Current.
8. **Add GUOQ as paper 6** (Nov 19). It sits between QUESO and Quasar, using the arXiv v1 copy from Zotero. A "Unitary resynthesis" column was added. User directive. The assistant chose the placement from the citation rule. Current.
9. **`<TOOL>_<title>` file names** (Nov 19). Each reference starts with its tool name in capitals. User directive. Current.
10. **Background on the reference graph** (Nov 19). The graph is wrapped in a styled outer subgraph, because theme backgrounds render unreliably. User directive. The assistant chose the method. Current.
11. **The saturate-then-resynthesize direction in `DIRECTIONS.md`** (Nov 19). Only the stronger version of the pipeline was kept. The assistant corrected two points: BQSKit is approximate, not exact, and a one-way pipeline brings back phase ordering. With user. Current.
12. **Three neural-network directions** (Nov 19). They are learned proposals for Qsymb, learned warm starts for Quasar, and distilling saturation into a policy. With user. Decision 16 picks the first one as the project.
13. **Gate-set-conditioned rule policy** (Nov 19). The rules have to be inputs as well as the gate set, because a fixed output layer ties the model to one rule set. With user. Not pursued: the experiment ended (RESULTS.md) before a second gate set was tried. The rule encoder in 21 still takes rules as inputs.
14. **Gates as direct input tokens** (Nov 19). This is the default for that direction, with a separate gate-set encoder as the option to compare against. With user. Current.
15. **One diagram per row in `DIRECTIONS.md`** (Nov 19). User directive. Current.

## Project choice and plan

16. **A GNN rule policy for Qsymb** (Nov 26). A small graph neural network was chosen over an LLM for speed in the inner loop, free training data, and graph-shaped input. Qsymb was chosen over Quasar because its random rule choice is an explicit decision to replace and its reward is immediate. With user. Current.
17. **Keep the annealing acceptance test** (Nov 26). The policy replaces only the proposal step. It samples rather than taking the argmax, and it mixes in a uniform choice with weight $\varepsilon$, so $\varepsilon = 1$ is the original optimizer. A global node gives the GNN a summary of the whole circuit. With user: the user suggested the global node and keeping annealing as a source of randomness. Current.
18. **This project replaces `PROJECT.md`** (Nov 26). The egglog and Quasar plan in `PROJECT.md` is dropped. With user. Current. `PROJECT.md` still has to be rewritten.
19. **The released code is the baseline** (Nov 26). The project keeps the code's acceptance rule $\min(1, e^{-T c_{new}/c_{cur}})$ rather than the paper's, hooks in at `SymbolicThread.run()`, and runs inside the authors' image, because its paths are hard-coded. Independent, in the approved plan. Current.
20. **Stack** (Nov 26). A Java 17 fork as a git submodule, built with Maven. `egglog-experimental` unchanged. Python 3.11, PyTorch, PyTorch Geometric, and Qiskit. ZeroMQ with JSON between Java and Python. TensorBoard, YAML, and uv. pytest and JUnit. Slurm. Independent, in the approved plan. Partly superseded by 48, which saves a torch file instead of Parquet, and by 54, which dropped YAML and TensorBoard. ZeroMQ was never built.
21. **GNN architecture** (Nov 26). The hidden size is $d = 128$.
    - Circuit encoder: 4 `GINEConv` blocks with a virtual node.
    - Rule encoder: 2 `GINEConv` layers over the two sides of a rule.
    - Scorer: 4-head cross-attention from rules to gates, with a match head and a gain head.
    - Policy: score $s_j = \log\sigma(\text{match}_j) + \beta\,\text{gain}_j$, with defaults $\beta = 1$, $\tau = 1$, $\varepsilon = 0.1$.

    Independent, in the approved plan. Current.
22. **Training loop** (Nov 26).
    - Splits: 70/15/15 by circuit family.
    - Stage 0: collect under the uniform policy and densify the labels.
    - Stage 1: BCE on match plus Huber loss on gain, with AdamW at lr $3 \times 10^{-4}$.
    - Stage 2: 2 or 3 rounds of collecting with the policy and retraining.

    Independent, in the approved plan. Partly superseded by 52, which replaced recall@k checkpointing. Decisions 42 and 47 changed the labeling. Stage 2 was never run.
23. **Evaluation** (Nov 26). The test split, 3 seeds, 10-minute and 60-minute budgets, policy against uniform. Plus a parity check and a soundness check. Independent, in the approved plan. Superseded by 78, after 38 and 42 changed the metric and baselines. The parity check stands.
24. **`PLAN.md` holds the approved plan** (Nov 26). User directive. Partly superseded by 85: PLAN.md now describes the design as built, and findings live in RESULTS.md.

## Working rules

25. **Parallel delegates against a schema contract** (Nov 26). The Java logging and the Python model were built in parallel, against JSON Schemas in `schemas/`. User directive for the working style. The split and the contract were independent. Current.
26. **The user supplies cluster details** (Nov 26). The user chose to provide a list of what was needed rather than pick a starting order. The user then gave the fork repository and Slurm access. With user. Current.
27. **Report every script that uses partition names** (Nov 26). The user wants to update partitions themselves. User directive. Current.
28. **Commit only when asked, push only on "push"** (Nov 26 onward). The assistant commits finished work and the user pushes or says "push". This was never stated as a rule. It is the practice both sides have followed. With user. Current.
29. **Keep the user's email out of the repos** (Nov 26). Slurm mail uses `SBATCH_MAIL_USER` from `~/.bashrc` on RCC, because both repos are public. With user: the user asked for notifications and the assistant chose this method. Current.
30. **Public remotes, PDFs not published** (Nov 26). Both repos are pushed to public GitHub. `references/` is gitignored because the PDFs are the publishers' copies. Every sbatch script uses partition `caslake` and account `mpcs56430`. With user. Current.
31. **Never commit the fork's ANTLR files** (Nov 26). `QASM.interp`, `QASM.tokens`, and `QASMLexer.tokens` show as modified on macOS only because of file-name case collisions. Independent. Current.
32. **RCC workflow** (Nov 26 onward). The user runs jobs and copies `runs/` back with `rsync -avz --exclude=image/`. The assistant analyzes. Jobs that build the fork wait on each other with `--dependency=afterok`, because two builds in one folder corrupt each other. `06_densify.sh` cannot be chained on a collection, because it builds its task list from logs that already exist. With user. Current.
33. **Keep this file** (Nov 27). Record each decision with who made it. User directive. Current.

## Cluster and baseline

34. **Right-sized Slurm requests** (Nov 26). The worst case dropped from about 408 to about 31 CPU-hours. Apptainer's cache lives under `runs/image/cache` to protect the home quota. With user. Current, except for the memory change in 36.
35. **Container setup** (Nov 26). Load `apptainer/1.4.1`, put the egglog binary on `PATH` inside the container, and skip `02_kick_start` because the image already ships the rule files. With user: the user gave the module list. Current.
36. **Milestone 1 passed without a rerun** (Nov 26). Job 03 had two out-of-memory kills, but a killed check can only reject a match, and the results already matched the paper. Later jobs request 64 GB instead. With user. Current.
37. **Job 04 and the run validator** (Nov 26). Job 04 builds the fork in the container and reruns the 5 smoke circuits with logging on. `scripts/validate_runs.py` checks the logs. Independent. Current.
38. **Main metric: the share of threads that find a move** (Nov 26). The job 04 logs showed that failed attempts take only 4 to 11% of run time and overlap with egglog. So the policy's value lies in finding moves, not in saving CPU time. Independent. The user then said "go for it". Superseded by 52 offline and by 78 live.

## Data

39. **Benchmarks with a single register `q`** (Nov 26). A script rewrote 20 of the 270 benchmark files into `benchmarks/qsymb_benchmarks/`, and a test checks the gates are unchanged. Independent, offered to the user and approved. Current.
40. **Family split** (Nov 26). 99 training, 20 validation, and 16 test circuits. Size variants of one family never cross splits, so the test split is below its 15% target. Independent. Current.
41. **Collection design** (Nov 26). A `-seed` flag, because the optimizer hard-coded its seeds. The build job copies the jar into the campaign folder, so a rebuild can't change a running campaign. 5 circuits per task, 10 minutes each, 10 tasks at a time. The default is IBM-Eagle with seeds 1 and 2. Independent. Current. The split argument was added in 49.
42. **Measure gain through the next burst, log the burst's source, add a frequency baseline** (Nov 27).
    - c1 showed every matched move leaving the cost unchanged, so densify runs one burst on the rewritten circuit and one on the state at the same depth and chunk window. Gain is the difference.
    - Bursts now record the symbolic move that fed them.
    - Only 54 of 330 rules ever matched, so a match-rate baseline is required.

    With user: the assistant recommended it and the user said "go for it". Current.
43. **Densify implementation** (Nov 27).
    - Reuse the optimizer's own burst code through a scripted refactor.
    - Label each distinct state once, at its first step.
    - Resume after a kill, dropping a partial last line.
    - Refuse rule files that don't match the logged rule keys.

    Independent. Current.
44. **Labels match only by default, gain behind a flag** (Nov 27). In the 10-state smoke test, 104 of 109 matches had zero gain, and the gain bursts took 80 to 95% of each state's time. With user: the user said "go for it". The launcher part of this was superseded by 47. The `-gain` flag and the default without it are still current.
45. **Gate cap of 5000** (Nov 27). The assistant proposed 2000, then chose 5000, because 2000 left 37 runs with no labels. The cap is an estimate of about 15 minutes per state. Independent, within an approved change. Current. In campaigns that use it, it excludes every state of `grover_pigeon3`, `hwb6_56`, and 5 other circuits. `m1` ran without the cap.
46. **One labeling mode per file** (Nov 27). `depth`, `chunk_seed`, `base`, and the burst on each match appear together or not at all, and one `labels.jsonl` never mixes modes. Independent. Current.
47. **Gain labeling restored** (Nov 27). The full campaign `m1` (1332 states) showed that 38% of states have at least one rule with positive gain. The smoke test's sample was too small. The launcher passes `-gain` again and Stage 1 trains both heads. With user: the user said "do that". Current.
48. **`dataset.py` design** (Nov 27).
    - Each state becomes one circuit graph with `match`, `gain`, and `gain_mask` targets, shaped like the model's scores.
    - Rules skipped for missing gates count as misses.
    - Gains are masked out when either burst timed out.
    - A state labeled in more than one run or campaign is kept once.
    - The file is saved as a plain dict, so a file written from the command line can be loaded again.
    - Several campaigns build into one file (`data/c1v1.pt`).

    Independent. Current.
49. **Collect and label the validation circuits before Stage 1** (Nov 27). c1 and m1 covered only training circuits, so `05_collect.sh` gained a split argument, and campaigns `v1` were run on the validation split. With user: the assistant recommended it and the user ran it. Current.

## Baselines and evaluation

50. **Offline replay of the symbolic thread** (Nov 27). `qpolicy.eval.offline` tries rules in a policy's order on each labeled state, counts every try against the thread's budget of $0.2 \times 330 = 66$, counts rules skipped for missing gates as tries (the Java loop does), and applies the first match. A match whose gain is unknown counts as gain 0. Policies are sampled with the same sampler the GNN will use. Independent. Current.
51. **Context-free baselines** (Nov 27). Match rate (smoothed with one pseudo-count on each side) and match rate plus mean gain (shrunk toward 0 by one pseudo-match), each sampled and greedy, fit on the training split only. An oracle that applies the highest-gain match gives the ceiling. Independent. Current.
52. **Checkpoint on gain, not recall** (Nov 27). The match-rate baseline finds a move in 94.2% of validation states, which is every state that has one, in about 5 tries. Only the choice of move is left for context to improve, so Stage 1 selects checkpoints by mean gain per thread in the replay. This replaces recall@k from decision 22. Independent. Current.
53. **Stage 1 trains on the local CPU** (Nov 27). One step on 16 states took 0.13 s, so 40 epochs take about 8 minutes. RCC has no Python environment yet, and queueing and syncing would cost more than the run. Larger runs, sweeps, and Stage 2 move to an RCC GPU. Independent, explained to the user. Current.
54. **Training script interface** (Nov 27). Command-line flags generated from a `TrainConfig` dataclass, with no YAML. One `metrics.jsonl` line per epoch instead of TensorBoard. The checkpoint stores the rule keys so a server can check its rule set. Independent. Current.
55. **Select checkpoints with the deployed sampler** (Nov 27). The best checkpoint maximizes validation mean gain per thread under the sampler the policy will run with ($\tau = 1$, $\varepsilon = 0.1$, $\beta = 1$). Greedy results are reported too. Independent. Current.
56. **Offline labels leave little room for a contextual policy** (Nov 27). The first run did not beat match rate plus gain, and at $\beta = 10$ that baseline is within 0.03 of the oracle. An offline win is therefore not the project's evidence. Independent. The user chose the next step in 57.

## Lookahead labels

57. **Label gain with multi-iteration rollouts** (Nov 27). The user chose better labels over tuning or an online test: "the whole point of the GNN will be to create a prophet that can foresee what decisions might lead to a better outcome down the line." The user also said the RCC budget allows an expensive campaign. With user. On hold, see 80. Rollout labels judged other labels (75) but never trained the GNN.
58. **Rollouts run the real optimizer loop** (Nov 27). `optimize_SA` takes an `SAControl`. `SAControl.normal()` reproduces an ordinary run. `SAControl.rollout()` starts from a logged state with the run's step count and depth schedule, applies an optional first symbolic move, joins the symbolic thread so the result depends only on the seed, stops after $H$ iterations, and reports the best cost after each one. Reusing the loop keeps dequeue, long rules, ILP, and bursts identical to a real run. Independent. Current.
59. **How a rollout label is defined** (Nov 27).
    - Every arm is compared with the no-move arm.
    - All arms share the same seeds, so they differ only in the first move.
    - Labels keep the best cost after every iteration, so any horizon up to $H$ can be the target.
    - A match the optimizer would reject has gain 0 and gets no rollout, because a rejected move returns the state unchanged.
    - Long rules are rebuilt in Java exactly as `optimize.sh` builds its `-lr` file, and a test checks this against the shell loop's output.

    Independent. Current.
60. **Rollout campaign defaults** (Nov 27). $H = 10$ iterations, $N = 4$ seeds, and 4 states per run. Each state is one Java process, chosen from a shard of the run's state hashes, so resuming never duplicates work. Tasks run 5 processes on 10 CPUs and 96 GB for up to 12 hours. These defaults are a guess until the smoke campaign measures cost. Independent. Partly superseded by 71 and 72, which replaced the task sizing and time limit. The campaign it sized never ran, see 62 and 80.
61. **Close each run's egglog process** (Nov 27). `optimize_SA` now stops its egglog process when it returns, because rollouts call it many times in one JVM. This also runs at the end of a normal run, so job 04 must be rerun to confirm a normal run still matches the paper. Independent. Current.

62. **Rollout seeds alone explain the smoke campaign's spread** (Nov 27). Over 5 states with 2 seeds and $H = 5$, the spread between arms' mean gains was below what seed noise alone produces, in every state. The full $H = 10$, $N = 4$ campaign from decision 60 is on hold until the noise is reduced. Independent, reported to the user. Current.
63. **Full equality saturation is not a labeling option** (Nov 27). The user asked whether to saturate fully at each step and train on the whole exploration tree. Saturation with these rules never finishes, which is why Qsymb bounds it and why bursts already time out near depth 13. Symbolic rules stand for infinitely many concrete rewrites. The tree grows as about $10^H$ bursts. The part kept is removing randomness from labeling (64). With user. Current.
64. **Compare three labelings on the same states** (Nov 27). The user asked for a deterministic labeling and per-iteration reseeding, run side by side with the stochastic rollouts for a bird's-eye comparison before continuing. `Densify -tree` and `Densify -reseed` implement them, `07_rollouts.sh` takes the mode as its third argument, and `qpolicy.eval.compare_labels` joins campaigns on state hash. User directive. Current.
65. **How the tree labeling is defined** (Nov 27).
    - No long rules, no ILP, and one chunk window per state, so each burst is a function of its input.
    - Two symbolic moves, each followed by a burst. The first burst uses the run's depth after the state's step, the second the depth the schedule moves to after a burst finishes.
    - Only moves the optimizer would accept are expanded, as in the rollouts.
    - A move's gain is the best cost within two moves without it minus the best with it. A timed-out first burst ends that branch, and its gain is unknown.
    - Bursts are memoized on input and depth, and match sweeps on the circuit. Each burst records its output hash and whether it was reused, so the comparison can measure how many moves lead to the same circuit.

    Independent. Current.
66. **Reseed from the seed and the step** (Nov 27). With `-reseed`, each iteration sets the three random streams of `optimize_SA` from $s + \phi k$, where $s$ is the rollout seed, $k$ the step and $\phi$ the 64-bit golden-ratio constant. Normal runs never reseed, so parity with the paper is unaffected. The symbolic solver's own unseeded generator only sets its test points once per JVM, so it adds no noise within a labeling run. Independent. Superseded by 67.
67. **Drop reseeding** (Nov 28). On 19 states, reseeded rollouts had about the same seed noise as plain ones (0.54 against 0.61) and agreed with them no better than chance would suggest for noisy labels. Independent, reported to the user. Current.
68. **A 16-seed stochastic campaign is the reference** (Nov 28). The user proposed more seeds to see whether rollouts show a reliable pattern. At 16 seeds the noise on an arm's mean gain should halve. The campaign labels the same 19 states, so the tree, burst gain and 4-seed labels are all judged against it. With user. Current. The reference campaign ran with 32 seeds, not 16 (`densify_cmp_stoch32`).
69. **Split seeds across processes to keep wall time short** (Nov 28). The user can afford compute but not long waits. `Densify -seedshard i/n` runs every $n$-th seed, `07_rollouts.sh` takes `seed_shards` as its 10th argument, and the loaders merge shards back into one labeling. Shards that matched different rules cannot be paired seed by seed, so such a state is dropped with a warning. `MAX_PARALLEL` sets how many tasks run at once. User directive (wall time); implementation independent. Partly superseded by 74, which replaced the drop rule.
70. **Agreement metrics count ties and report chance** (Nov 28). Best-move agreement now credits a tied best move by the fraction of ties that hit, and prints the rate a random move would get, because mostly-zero tree gains made agreement look better than it was. A split-half check compares gains from the first and second halves of a campaign's seeds. Independent. Current.
71. **One process per rollout task, sized from measured memory** (Nov 28). The user noted that RCC is shared, so long wall times and large requests wait longer, and that SUs are plentiful, so parallelism should be used whenever it saves time. The 4-seed campaign's 5-process tasks peaked at 35 to 72 GB, about 7 to 9 GB per process, with the 72 GB tasks holding the largest circuits. Caslake nodes have 48 CPUs and 164 GB. A rollout task is now one process with 2 CPUs and 16 GB (`PER_TASK`, `MEM_PER_UNIT`), at most 1000 at once, and `07c_retry.sh` reruns tasks that run out of memory with 64 GB. User directive (shared-cluster policy); sizing independent. Partly superseded by 80, which replaced the guidance that SUs are plentiful.
72. **Short default task time, one seed per process by default** (Nov 28). The user asked to lower 07b's default time. `07b_rollout_task.sbatch` and `07_rollouts.sh` now default to 4 hours, and `seed_shards` defaults to the seed count, so the default 4-seed, 10-iteration campaign runs one seed per process. Its slowest process should take about 2.2 hours, extrapolated from the 4-seed campaign. User directive (time); default seed sharding independent. Current.
73. **Densify logs at INFO, and local clutter removed** (Nov 28). The user asked for the cleanup the assistant recommended. Densify processes now load `scripts/slurm/logback-densify.xml`, because logback's default DEBUG level dumped every circuit the matcher canonicalizes: about 90% of a 20 MB log came from that one statement, and campaigns wrote gigabytes of logs for megabytes of labels. Normal optimizer runs keep their logging, so parity is unaffected. Locally, 948 Densify logs, the early smoke runs, two superseded parity runs, `data/m1.pt`, a stray `egg_run.egg` and the old `todo.md` were deleted, freeing 10 GB; every campaign still loads. With user. Current.
74. **Merge the majority of a state's seed shards** (Nov 28). Two states of the 32-seed campaign each had one shard that missed a single match (rule 49 in one, rule 55 in the other) while every other shard agreed. Dropping the whole state for that discarded 39 good rollouts, so the merge now keeps the largest group of agreeing shards and drops only the rest, and drops a state only when no group is largest. This replaces the drop rule in decision 69. Independent. Current.
75. **Judge labels and policies by the gain of the move they pick** (Nov 28). Best-move agreement had been reported as "is the reference's best among the label's tied best", which flattered the burst gain because it ties several moves at its top score; picking the reference's best was in fact far rarer. `compare_labels` now prints both directions, and the label comparison is summarized by the expected 32-seed gain of each policy's pick, with ties broken at random. The 32-seed results in PLAN.md are corrected accordingly. Independent, reported to the user with the correction. Current.
76. **Test a context-free ranking live, and label training states with 32-seed rollouts** (Nov 28). The 32-seed results showed uniform choice gains nothing, a context-free ranking captures most of the available gain, and burst gain misses harm. The user agreed to both next steps in parallel: a live comparison of a ranked policy with uniform, and a 32-seed rollout campaign on training states as GNN labels. With user. Partly on hold. The live test ran (78). The 32-seed training campaign is on hold, see 80.
77. **The ranked policy and its first ranking** (Nov 28). `RankedProposer` proposes rules in a fixed order, best first, cycling so the thread's budget fills, with an optional uniform $\varepsilon$; `-policy ranked -ranking <file>` loads it, matching rules by their rules.json key. The ranking is `RuleRates.score` with $\beta = 10$. The rule rates are fit on c1v1's training split (burst gain), but $\beta = 10$ is the value picked on the 275 validation states, and the live evaluation also runs on the validation circuits, so the ranking's validation and live results may be optimistic. On the 19 validation states it reaches $+0.47$ per decision in a simulation of the thread, against $+0.56$ for the oracle. The `-policy` name map was removed, since `ranked` needs a file. Independent. Partly superseded by 81, which identifies rules by index instead of key.
78. **Live evaluation design** (Nov 28). One full run per (policy, seed, circuit) as its own 2-CPU, 16 GB task, with trajectory logging on, 5 seeds at 600 s on the 20 validation circuits. Both policies run in the same campaign with the same code and seeds. Results come from each run's own log (starting count, timed improvements, final count), compared circuit by circuit as the mean over seeds, with checkpoints at 60, 120, 300 and 600 s. Independent. Partly superseded by 81, which compares later ranked campaigns with the first campaign's uniform runs.
79. **Split large rollout campaigns over several arrays** (Nov 28). Slurm commonly caps an array at 1000 tasks, and a 32-seed campaign on training states needs about 12,700. `07_rollouts.sh` submits arrays of at most `MAX_ARRAY` tasks, each with its offset into `tasks.txt`, and records them in `arrays.txt`; `07c_retry.sh` now reads that file instead of taking one job ID. Independent. Current.
80. **The SU budget is shared by the class, so hold the training rollouts** (Nov 28). `accounts balance` showed 4,489 of 7,500 SU left on `mpcs56430`, and the user noted the allocation is shared across the class. This replaces the guidance in decision 71 that SUs are plentiful: every campaign is now sized against the balance. The 32-seed training rollout campaign from decision 76 (about 12,700 SU) is on hold; the live evaluation (about 90 SU) goes first, and burst-gain labels remain the training target until it reports. Splitting work across processes still stands where it does not add core-hours. User directive. Current.
81. **Rank rules by index, because rule keys repeat** (Nov 28). All 100 ranked runs of the first live evaluation died at startup: 13 pairs of rules in the symbolic rule file are exact duplicates, so 330 rules have 317 distinct keys, and `RankedProposer` rejected the repeated key. Rankings now identify rules by index and use the key only to check that the ranking fits the run's rule set. The real ranking was checked against the rule sets logged by the evaluation's own uniform runs, and `08_online_eval.sh` now checks a ranking against a logged `rules.json` before submitting. Only the ranked arm is rerun, and `qpolicy.eval.online` combines campaigns so it compares with the first campaign's uniform runs. Independent. Current.
82. **Use an inverted-gain ranking as the bad-policy control** (Nov 28). The user asked for a reversed-ranking run to test whether rule choice matters at all. Reversing the full order puts rules that never match first, and on every validation state the first 66 match nothing, so it would switch symbolic moves off instead of choosing bad ones. The control keeps the preference for rules that match often and flips the gain term ($\beta = -10$), which tries common rules with the worst training gain first. `08_online_eval.sh` now runs a ranking under a `ranked-<label>` name, so such runs combine with earlier campaigns. With user (the run); control design independent. Current.
83. **Rank by gain per millisecond of checking, and give the GNN a time target** (Nov 28). The user asked how to give the GNN more offline headroom. Replaying the symbolic step with Densify's recorded check times showed the live ranking and uniform gain the same per minute of symbolic work, matching the live tie, and that check time varies by circuit by orders of magnitude. Under gain per check time, the oracle is about 3 times the best fixed ranking, so circuit-aware choice has real room there. `qpolicy.eval.ranking --time-labels` builds the time-aware fixed ranking from training states. Its live run comes first; if it beats uniform, the GNN gains a check-time head trained on the existing labels. With user. Current. The time-aware ranking did not beat uniform live (RESULTS.md, finding 6), so the check-time head was not built.
84. **Package the findings in RESULTS.md and drop the README** (Nov 28). The user asked for the most important findings tied to their campaigns, seeds and runs, and for the README to be removed because the project is not meant for publication. RESULTS.md indexes every campaign with its Slurm job, commits and SU, and states the conclusion and its limits. It notes which numbers come from repository tools and which from one-off analyses not yet in the repository. User directive. Current.
85. **Clean up after the experiment** (Nov 28). The user approved the assistant's cleanup proposals.
    - Every number in RESULTS.md now comes from a repository command. `qpolicy.eval.reference` analyzes the 32-seed reference, `qpolicy.eval.check_time` replays the symbolic step with recorded check times, `qpolicy.eval.online --diagnostics` adds time to target and symbolic-step behavior, and `qpolicy.eval.offline` takes $\beta$. Rerunning them moved two figures (uniform $+1.22$ per minute, oracle $+29.05$), and two Stage 1 claims with no saved artifact were removed.
    - PLAN.md was cut to the design as built, with findings in RESULTS.md, and stale statuses in this log were corrected.
    - The reseeding option was removed from the fork and the campaign scripts; reseeded labels still load. The fork's `optimize.sh` comment on long rules was corrected.
    - Unused Python dependencies (pandas, pyarrow, pyzmq, pyyaml) were removed.
    - `PROJECT.md` (the original proposal) and `scripts/compare_smoke.py` (used by jobs 03 and 04) were kept, contrary to the first proposal, which wrongly called them empty and dead.

    With user. Current.
86. **Move the logo assets out of the repository** (Nov 28). `assets/quell-anim.svg` and `assets/quell-logo.svg` were only used by the README removed in 84. The user had them moved to `~/Downloads`, outside the repository. User directive. Current.
