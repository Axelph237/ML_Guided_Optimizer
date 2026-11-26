# Reading overview: equality saturation and quantum-circuit optimization

The set follows two lines of work that meet in 2026. The first line builds equality saturation, a way to optimize a program by recording many equivalent versions of it at once and choosing the best version at the end. The second line builds quantum-circuit optimizers whose rewrite rules a tool synthesizes and verifies, instead of an expert writing them by hand. The two 2026 papers apply equality saturation to quantum circuits. GUOQ sits between the two lines. It keeps rewrite rules and a search procedure, and adds unitary resynthesis, a separate technique that rebuilds small subcircuits from their matrices.

## Papers at a glance

| # | Paper | Authors | Venue | System | File in `references/` | DOI or arXiv ID |
|---|---|---|---|---|---|---|
| 1 | Equality Saturation: a New Approach to Optimization | Tate, Stepp, Tatlock, Lerner | POPL 2009 | Peggy | `PEGGY_equality_saturation_a_new_approach_to_optimization.pdf` | DOI 10.1145/1594834.1480915 |
| 2 | egg: Fast and Extensible Equality Saturation | Willsey, Nandi, Wang, Flatt, Tatlock, Panchekha | POPL 2021 | egg | `EGG_egg_fast_and_extensible_equality_saturation.pdf` | arXiv 2004.03082v3 |
| 3 | Quartz: Superoptimization of Quantum Circuits | M. Xu, Li, Padon, Lin, Pointing, Hirth, Ma, Palsberg, Aiken, Acar, Jia | PLDI 2022 | Quartz | `QUARTZ_quartz_superoptimization_of_quantum_circuits.pdf` | arXiv 2204.09033v2 |
| 4 | Better Together: Unifying Datalog and Equality Saturation | Zhang, Wang, Flatt, Cao, Zucker, Rosenthal, Tatlock, Willsey | PLDI 2023 | egglog | `EGGLOG_better_together_unifying_datalog_and_equality_saturation.pdf` | arXiv 2304.04332v4 |
| 5 | Synthesizing Quantum-Circuit Optimizers | A. Xu, Molavi, Pick, Tannu, Albarghouthi | PLDI 2023 | QUESO | `QUESO_synthesizing_quantum_circuit_optimizers.pdf` | DOI 10.1145/3591254 |
| 6 | Optimizing Quantum Circuits, Fast and Slow | A. Xu, Molavi, Tannu, Albarghouthi | ASPLOS 2025 | GUOQ | `GUOQ_optimizing_quantum_circuits_fast_and_slow.pdf` | arXiv 2411.04104v1 |
| 7 | Equality Saturation for Quantum Circuit Optimization | Yang, Raun, Tao, Gu | PLDI 2026 | Quasar | `QUASAR_equality_saturation_for_quantum_circuit_optimization.pdf` | DOI 10.1145/3808254 |
| 8 | Synthesis of Compact and Expressive Quantum-Circuit Optimizations | Qiang, Gu | OOPSLA 2026 | Qsymb | `QSYMB_synthesis_of_compact_and_expressive_quantum_circuit_optimizations.pdf` | DOI 10.1145/3839450 |

The Quartz file is the extended version of the PLDI 2022 paper, with an extra appendix of detailed results. The GUOQ file is the arXiv preprint from November 2024. The ASPLOS 2025 version has DOI 10.1145/3669940.3707240.

## Reference graph

An arrow from A to B means that B cites A. Solid: B builds on or uses A. Dotted: B cites A only as background, contrast, or concurrent work.

```mermaid
flowchart TD
    subgraph BG[" "]
    subgraph EQ["Equality saturation"]
        P1["(1) Equality Saturation<br/>Tate et al., POPL 2009"]
        P2["(2) egg<br/>Willsey et al., POPL 2021"]
        P4["(4) egglog: Better Together<br/>Zhang et al., PLDI 2023"]
    end
    subgraph QC["Quantum-circuit superoptimization"]
        P3["(3) Quartz<br/>M. Xu et al., PLDI 2022"]
        P5["(5) QUESO<br/>A. Xu et al., PLDI 2023"]
        P6["(6) GUOQ<br/>A. Xu et al., ASPLOS 2025"]
    end
    subgraph MEET["Equality saturation for quantum circuits"]
        P7["(7) Quasar<br/>Yang et al., PLDI 2026"]
        P8["(8) Qsymb<br/>Qiang and Gu, OOPSLA 2026"]
    end

    P1 --> P2
    P1 --> P4
    P2 --> P4
    P2 -.-> P5
    P3 --> P5
    P3 --> P6
    P5 --> P6
    P1 --> P7
    P2 --> P7
    P3 --> P7
    P5 --> P7
    P6 --> P7
    P1 --> P8
    P2 -.-> P8
    P3 --> P8
    P4 --> P8
    P5 --> P8
    P6 --> P8
    P7 -.-> P8
    end

    style BG fill:#f4f6f8,stroke:#adb5bd,color:#000
```

Quartz cites none of the other seven papers, and Tate et al. predates all of them. GUOQ cites only Quartz and QUESO, none of the equality-saturation papers. Qsymb cites all seven of the others.

| Citing paper | Cited paper | How the citing paper uses it |
|---|---|---|
| 2. egg | 1. Tate et al. | Names it as an origin of equality saturation and as one of the projects that had to build an e-graph from scratch. egg is a reusable engine for the technique. |
| 4. egglog | 1. Tate et al. | Credits it with equality saturation in the background section (Section 2.2) and in related work. egglog implements the technique inside a Datalog engine. |
| 4. egglog | 2. egg | Bases its rebuilding procedure on egg's. Replaces egg's e-class analyses with ordinary rules. Uses egg as the baseline on egg's math benchmark. |
| 5. QUESO | 2. egg | Contrast. A footnote in Section 6 says that equality saturation, as egg implements it, cannot scale to large numbers of rules, especially multi-pattern ones, and cannot apply symbolic rules natively. |
| 5. QUESO | 3. Quartz | Adopts two of Quartz's pruning techniques. Compares against Quartz head to head. |
| 6. GUOQ | 3. Quartz | Takes its definition of a subcircuit, a convex subgraph of the circuit DAG, from Quartz. Uses Quartz as a baseline. |
| 6. GUOQ | 5. QUESO | Takes all its rewrite rules from QUESO. Reuses QUESO's beam search in an ablation, and uses QUESO as a baseline. Four of QUESO's five authors wrote GUOQ. |
| 7. Quasar | 1. Tate et al. | Uses equality saturation as its optimization method and cites Tate et al. for it. |
| 7. Quasar | 2. egg | Built on egg. Uses egg's e-class analyses and multi-pattern rewrites. |
| 7. Quasar | 3. Quartz | Feeds 13,812 Quartz-synthesized rules into its rule inference. Uses Quartz as a baseline. |
| 7. Quasar | 5. QUESO | Feeds 8,734 QUESO-synthesized rules into its rule inference. Uses QUESO as a baseline. |
| 7. Quasar | 6. GUOQ | Uses GUOQ as a baseline, restricted to rewriting, so GUOQ's resynthesis is switched off. Describes GUOQ as simulated annealing that schedules QUESO's rules. |
| 8. Qsymb | 1. Tate et al. | Uses equality saturation, cited to Tate et al., both to synthesize rules and to optimize circuits. |
| 8. Qsymb | 2. egg | Background. Cites egg as one of the fast equality-saturation engines. |
| 8. Qsymb | 3. Quartz | Follows Quartz's handling of global phase, its SMT-based validation, and its pruning techniques. Uses Quartz as a baseline. Its ECC and $(n, q)$-completeness definitions match the ones Quartz introduced, though Qsymb states them without a citation. |
| 8. Qsymb | 4. egglog | Uses egglog as its equality-saturation engine. |
| 8. Qsymb | 5. QUESO | Builds its rule enumerator on QUESO's and reuses QUESO's polynomial identity filter. Uses QUESO as a baseline. |
| 8. Qsymb | 6. GUOQ | Uses GUOQ's rewrite engine as a baseline and leaves out its resynthesis "for fairness". Notes that the engine is adapted from QUESO. |
| 8. Qsymb | 7. Quasar | Calls Quasar concurrent work in its related-work section. Does not use it or compare against it. |

## Mechanisms in each paper

| # | System | E-graph | SMT solver | Probabilistic equivalence check | ILP or Pseudo-Boolean solver | Search outside an e-graph | Unitary resynthesis | Synthesizes rules |
|---|---|---|---|---|---|---|---|---|
| 1 | Peggy | Yes. The E-PEG. | No | No | Yes. A Pseudo-Boolean solver picks the cheapest program. | No | No | No. The axioms are written by hand. |
| 2 | egg | Yes. Adds rebuilding and e-class analyses. | No | No | No. Extraction is greedy and bottom-up. | No | No | No |
| 3 | Quartz | No | Yes. Z3 proves every rule. | Yes. Random fingerprints group candidates before Z3 runs. | No | Yes. Cost-based backtracking search, adapted from TASO. | No | Yes. RepGen enumeration. |
| 4 | egglog | Yes. Built into a Datalog engine, with relational e-matching and semi-naïve evaluation. | No | No | No | No | No | No |
| 5 | QUESO | No. A footnote argues against it. | No | Yes. Schwartz-Zippel polynomial identity testing on path sums, and the PIF for grouping. This check is the final one. | No | Yes. Beam search. | No | Yes. Includes symbolic rules. |
| 6 | GUOQ | No | No. Its rules come from QUESO. | No | No | Yes. A search inspired by simulated annealing. | Yes. BQSKit for the NISQ gate sets, Synthetiq for Clifford + $T$. | No. Uses QUESO's rules. |
| 7 | Quasar | Yes. Two egg e-graphs, Dag-EG and Seq-EG. Also used for rule inference. | No. Its input rules come from Quartz and QUESO. | No | Yes. The CBC solver extracts from Dag-EG and reorders gates in Seq-EG. | No | No | Partly. Distills existing rules down to 40 atomic rules. |
| 8 | Qsymb | Yes. egglog, for both rule synthesis and optimization. | Yes. SMT validates every concrete rule. Z3 also checks eigenvalues for symbolic rules. | Yes. QUESO's PIF, but only to group candidates before SMT runs. | No | Yes. Simulated annealing applies the symbolic rules. | No | Yes. Concrete and symbolic rules. |

- Quartz and Qsymb run a cheap probabilistic test to find candidate rules and an SMT solver to prove them. QUESO stops at the probabilistic test, which is why Qsymb says QUESO can admit rare false positives.
- The three quantum systems without an e-graph, Quartz, QUESO, and GUOQ, each need a search procedure to apply their rules. Quasar replaces search with equality saturation. Qsymb uses equality saturation for concrete rules and keeps a search, simulated annealing, for symbolic rules.
- GUOQ is the only system here that changes a circuit's meaning at all. Resynthesis may return a subcircuit that is only close to the original, and GUOQ bounds the total error. Every other system rewrites exactly.
- Only Peggy and Quasar hand extraction to an integer solver. egg, Quasar's Seq-EG, and Qsymb extract greedily or through egglog.

```mermaid
flowchart TB
    subgraph LEG["Legend"]
        direction LR
        K1["E-graph or equality saturation"]:::eg
        K2["SMT solver"]:::smt
        K3["Probabilistic check"]:::prob
        K4["ILP or Pseudo-Boolean solver"]:::ilp
        K5["Search outside an e-graph"]:::search
        K7["Unitary resynthesis"]:::resynth
        K6["Other"]:::other
    end

    subgraph M1["(1) Peggy"]
        direction LR
        A1["Hand-written axioms<br/>as equality analyses"]:::other --> A2["Saturate an E-PEG"]:::eg --> A3["Pseudo-Boolean solver<br/>picks the cheapest program"]:::ilp
    end

    subgraph M2["(2) egg"]
        direction LR
        B1["Rewrites plus<br/>e-class analyses"]:::eg --> B2["Saturate with rebuilding<br/>and a backoff scheduler"]:::eg --> B3["Greedy bottom-up<br/>extraction"]:::eg
    end

    subgraph M3["(3) Quartz"]
        direction LR
        C1["RepGen enumerates circuits<br/>from ECC representatives"]:::other --> C2["Random fingerprints<br/>group candidates"]:::prob --> C3["Z3 proves<br/>each rule"]:::smt --> C4["Prune redundant<br/>rules"]:::other --> C5["Cost-based backtracking<br/>search, from TASO"]:::search
    end

    subgraph M4["(4) egglog"]
        direction LR
        D1["Datalog rules<br/>and rewrites"]:::other --> D2["E-matching as a relational query,<br/>semi-naive evaluation"]:::eg --> D3["Merge expressions:<br/>congruence or lattice join"]:::eg --> D4["Extract a term"]:::eg
    end

    subgraph M5["(5) QUESO"]
        direction LR
        E1["Enumerate circuits,<br/>including symbolic gates"]:::other --> E2["Path-sum<br/>semantics"]:::other --> E3["Schwartz-Zippel test,<br/>grouped by the PIF"]:::prob --> E4["Beam search over<br/>tens of thousands of rules"]:::search
    end

    subgraph M6["(6) GUOQ"]
        direction LR
        H1["QUESO rules, without<br/>size-increasing ones"]:::other --> H2["Pick a random transformation:<br/>rewrite rule 98.5%, resynthesis 1.5%"]:::search
        H2 --> H3["Rewrite pass from a random node,<br/>exact"]:::other
        H2 --> H4["Resynthesize a random subcircuit of<br/>at most 3 qubits with BQSKit, within error"]:::resynth
        H3 --> H5["Accept if cost does not rise,<br/>otherwise with a small probability"]:::search
        H4 --> H5
        H5 -->|"repeat until time or error budget runs out"| H2
    end

    subgraph M7["(7) Quasar"]
        direction LR
        F1["22,546 rules from<br/>Quartz and QUESO"]:::other --> F2["Equality-saturation rule inference<br/>keeps 40 atomic rules"]:::eg
        F2 --> F3["Dag-EG in egg, with a<br/>qubit-inference analysis"]:::eg --> F4["ILP extraction<br/>with CBC"]:::ilp
        F2 --> F5["ILP gate reordering<br/>with CBC"]:::ilp --> F6["Seq-EG in egg"]:::eg --> F7["Greedy extraction"]:::eg
        F4 --> F8["Best circuit<br/>from both"]:::other
        F7 --> F8
    end

    subgraph M8["(8) Qsymb"]
        direction LR
        G1["Enumerate circuits,<br/>built on QUESO's enumerator"]:::other --> G2["PIF groups<br/>candidates"]:::prob --> G3["Ruler-style equality saturation<br/>in egglog drops derivable rules"]:::eg --> G4["SMT validates<br/>each kept rule"]:::smt
        G5["Solve L;S = S;R as linear systems<br/>over symbolic matrices, in SymPy"]:::other --> G6["Z3 checks<br/>eigenvalues"]:::smt --> G7["Rule anchoring"]:::other
        G4 --> G8["egglog saturation with<br/>concrete rules, k iterations"]:::eg
        G7 --> G9["Simulated annealing<br/>with symbolic rules"]:::search
        G8 <-->|alternate| G9
    end

    LEG ~~~ M1
    M1 ~~~ M2
    M2 ~~~ M3
    M3 ~~~ M4
    M4 ~~~ M5
    M5 ~~~ M6
    M6 ~~~ M7
    M7 ~~~ M8

    classDef eg fill:#cfe2ff,stroke:#084298,color:#000
    classDef smt fill:#f8d7da,stroke:#842029,color:#000
    classDef prob fill:#e2d9f3,stroke:#432874,color:#000
    classDef ilp fill:#d1e7dd,stroke:#0f5132,color:#000
    classDef search fill:#ffe5d0,stroke:#984c0c,color:#000
    classDef resynth fill:#fff3cd,stroke:#997404,color:#000
    classDef other fill:#e9ecef,stroke:#495057,color:#000
```

Z3 runs on a symbolic rule only when its eigenvalue check needs it. Quasar can also enumerate its own base rules when no rule set is supplied, but its evaluation feeds it the Quartz and QUESO rules. GUOQ skips any transformation that would push the summed error past the budget, and runs resynthesis asynchronously while rewrites continue. For Clifford + $T$, GUOQ uses Synthetiq instead of BQSKit.

## The papers in reference order

### 1. Equality saturation: a new approach to optimization

Ross Tate, Michael Stepp, Zachary Tatlock, and Sorin Lerner. POPL 2009.

**The problem.** A traditional compiler runs its optimizations one after another, and each optimization destructively rewrites the program before passing it on. The order matters, because one pass can remove a pattern that a later pass needed. This is the phase-ordering problem. Profitability heuristics have a related weakness. Each heuristic decides on one optimization at a time, so it cannot account for what later passes would do.

**The idea.** Optimizations become equality analyses. Instead of rewriting the program, each analysis adds an equality to a shared intermediate representation (IR). The original program and the transformed program both stay in the IR. The optimizer applies analyses until no new equalities appear, a state the paper calls saturation. A global profitability heuristic then picks the cheapest program that the saturated IR represents. The prototype makes this choice with a Pseudo-Boolean solver and a static cost model.

The IR is the Program Expression Graph (PEG), which represents loops and branches as expressions. A PEG that groups equal nodes into equivalence classes is an E-PEG. Because equal nodes share a class, an E-PEG can represent exponentially many versions of a program in compact form. An equality analysis can be as simple as an axiom such as $a \times 4 = a \ll 2$.

**The results.** The authors built Peggy, an optimizer for Java bytecode. The evaluation shows that the approach is practical in time and space and that it finds intricate optimizations, such as loop-induction-variable strength reduction. The same machinery performs translation validation. If the original program and an optimized program land in the same equivalence class, they are equivalent. Peggy validated 98% of the runs of the Soot optimizer, and in the remaining 2% it found a bug in Soot.

**Why it matters for the rest of the set.** Every paper here that uses equality saturation cites this one for the technique. Quasar (paper 7) opens with the same complaint about sequential rewriting, applied to quantum circuits instead of Java. The paper ends by proposing to generalize correctness proofs into new optimizations so that a compiler could learn optimizations as it compiles. That goal resembles the rule-synthesis work in papers 3, 5, and 8, though those papers do not draw the connection.

**Read first.** Section 1 states the motivation and the three benefits. Section 2 walks through the running example in Figure 2. Section 5 describes PEGs. Section 4 holds the formalization, which you can skip on a first read.

### 2. egg: fast and extensible equality saturation

Max Willsey, Chandrakana Nandi, Yisu Remy Wang, Oliver Flatt, Zachary Tatlock, and Pavel Panchekha. POPL 2021.

**The problem.** Equality saturation runs on an e-graph. An e-graph stores equivalence classes of expressions, called e-classes, and keeps the equivalence relation closed under congruence: if $a \equiv b$, then $f(a) \equiv f(b)$. E-graphs come from automated theorem provers, which need to backtrack and so repair the e-graph's invariants after every operation. That repair gets expensive as the e-graph grows. Also, many applications need domain-specific reasoning that purely syntactic rewrites cannot express, such as constant folding. Without a general way to add that reasoning, earlier projects, Tate et al. among them, each built their own e-graph with ad hoc extensions.

**The idea.** The paper makes two contributions.

- Rebuilding. Equality saturation never backtracks, and it splits into a phase that finds all rewrite matches and a phase that applies them. egg defers invariant repair to the boundary between the phases. This gives asymptotic speedups in practice.
- E-class analyses. Each e-class carries a fact from a semilattice, such as the constant value of the e-class. Facts are joined when e-classes merge. Rewrites can read facts and can add equalities that create new facts. This is the general extension mechanism that earlier systems lacked.

**The results.** egg is an open-source Rust library. The case studies reimplement three published tools: Herbie for floating-point accuracy, Spores for linear-algebra optimization, and Szalinski for decompiling CAD models into structured programs. Where an earlier implementation existed, egg was orders of magnitude faster.

**Why it matters for the rest of the set.** Quasar is built on egg. egglog bases its rebuilding procedure on egg's and benchmarks against it. QUESO cites egg to explain why it does not use equality saturation. Qsymb uses egglog rather than egg.

**Read first.** Section 2 is the clearest introduction to e-graphs and equality saturation in the set. Read it even if you skim everything else. Then read Section 3 on rebuilding and Section 4 on e-class analyses.

### 3. Quartz: superoptimization of quantum circuits

Mingkuan Xu, Zikun Li, Oded Padon, Sina Lin, Jessica Pointing, Auguste Hirth, Henry Ma, Jens Palsberg, Alex Aiken, Umut A. Acar, and Zhihao Jia. PLDI 2022.

**The problem.** Quantum compilers such as Qiskit and tket optimize circuits with rewrite rules that experts design and apply greedily. Hand-written rules take effort and miss subtle optimizations. They also do not carry over between devices, because each device supports a different gate set. The paper's example is that rules tailored for the IBMQX5 device cannot optimize circuits on the Rigetti Agave device.

**The idea.** For a given gate set, Quartz generates rewrite rules and proves them correct without human input. It groups functionally equivalent circuits into equivalent circuit classes (ECCs). Any two circuits in one ECC form a valid rewrite. An ECC set is $(n, q)$-complete if it covers every valid rewrite between circuits with at most $n$ gates and $q$ qubits. The RepGen algorithm builds larger circuits only by extending representatives of smaller ECCs. It finds candidate equivalences by fingerprinting each circuit on random inputs. The Z3 SMT solver then verifies each candidate symbolically, including circuits with parametric gates such as rotations by an angle $\theta$. Quartz prunes redundant rules and applies the rest with a cost-based backtracking search adapted from TASO.

**The results.** Quartz generates and verifies rules for three gate sets in under 30 minutes on 128 cores. On 26 benchmark circuits, it reduces gate count by 29%, 30%, and 49% on average for the Nam, IBM, and Rigetti gate sets. The existing optimizers reach 27%, 23%, and 39%.

**Why it matters for the rest of the set.** Quartz cites none of the other papers here and does not use e-graphs. Its related-work section calls equality saturation for quantum circuits, as in TENSAT, "an interesting avenue for future work". Papers 7 and 8 take that direction. Quartz introduces ECCs and $(n, q)$-completeness, which Qsymb adopts. QUESO and Qsymb adopt its pruning techniques, and Qsymb follows its SMT-based equivalence check. GUOQ takes its definition of a subcircuit from Quartz. Quasar feeds Quartz's rules into its own rule inference. Papers 5 through 8 all use Quartz as a baseline.

**Read first.** Section 1 has the overview figure. Then read Section 2 on ECC sets and Section 4 on the equivalence verifier. Section 6 describes the optimizer.

### 4. Better together: unifying Datalog and equality saturation

Yihong Zhang, Yisu Remy Wang, Oliver Flatt, David Cao, Philip Zucker, Eli Rosenthal, Zachary Tatlock, and Max Willsey. PLDI 2023.

**The problem.** Datalog and equality saturation both start from rules and initial facts and derive new facts until they reach a fixpoint. Each one has features that the other lacks. Datalog has efficient incremental evaluation, cooperating analyses, and lattice-based reasoning. Equality saturation has term rewriting, efficient congruence closure, and extraction of an optimized term. Applications in each community have been held back by features that only the other community had.

**The idea.** egglog is a Datalog engine with two extensions. First, it has built-in equality. After the user asserts that two terms are equal, the system cannot tell them apart. Second, it has functions, which are relations whose output the arguments determine. Merging two terms can make one function call produce two different outputs. A merge expression, written by the user, resolves that conflict. The merge can assert that the outputs are equal, which gives congruence, or it can take a lattice join. egglog also turns e-matching into a relational query, and Datalog's semi-naïve evaluation makes that query incremental.

**The results.** A Steensgaard-style points-to analysis in egglog runs $4.96\times$ faster than the same analysis in the Soufflé Datalog system, and porting it exposed two bugs in the original cclyzer++ encoding. egglog's reimplementation of Herbie's equality saturation makes Herbie's rewrites sound and returns results faster at the same error tolerance. On egg's math benchmark, egglog without semi-naïve evaluation grows the same e-graph as egg $3.34\times$ faster.

**Why it matters for the rest of the set.** egglog shares four authors with egg and reuses egg's rebuilding procedure. Qsymb (paper 8) uses egglog for equality saturation.

**Read first.** Sections 1 and 2 introduce Datalog and equality saturation side by side, which is a good second explanation of e-graphs after egg's Section 2. Section 3 shows how egglog covers both. You can skip the fixpoint semantics on a first read.

### 5. Synthesizing quantum-circuit optimizers

Amanda Xu, Abtin Molavi, Lauren Pick, Swamit Tannu, and Aws Albarghouthi. PLDI 2023. The system is QUESO.

**The problem.** Quantum hardware changes fast, and every new device needs a new or modified optimizer. Quartz synthesizes rules for any gate set, but the paper argues that Quartz synthesizes only simple rules and relies on hand-written, device-specific passes, without which its rules have little effect. Some important rewrites need symbolic parts. Figure 1 shows two rotations that merge even when arbitrarily many gates sit between them.

**The idea.** QUESO describes circuit semantics with path sums, an algebraic form that can represent circuits with unknown parameters and unknown subcircuits. This lets it synthesize symbolic, long-range rules. Checking that two circuits are equivalent reduces to a constrained form of polynomial identity testing. The Schwartz-Zippel randomized algorithm solves that with one random instantiation of the variables. The polynomial identity filter (PIF) applies the same idea to group circuits into equivalence classes without comparing every pair. The correctness guarantee holds with high probability. It is not a proof. A beam search applies the tens of thousands of synthesized rules, because no developer could hand-tune a schedule for that many.

**The results.** QUESO synthesizes an optimizer for IBM computers in 1.2 minutes. That optimizer beats Qiskit and tket on 85% of the benchmark circuits and matches or beats VOQC on 72%. On the IBM gate set, comparing synthesized rules alone without Quartz's preprocessing passes, QUESO synthesizes rules an order of magnitude faster than Quartz and outperforms it on 97% of the benchmarks.

**Why it matters for the rest of the set.** The footnote in Section 6 says that egg-style equality saturation cannot scale to large numbers of rules, especially multi-pattern ones, and cannot apply symbolic rules natively. Both 2026 papers work around this limit, though neither cites the footnote. Quasar shrinks the rule set to 40 atomic rules before saturation. Qsymb applies its symbolic rules outside the e-graph, and gives its own reason, e-node explosion on large circuits. GUOQ, from the same group, takes all its rewrite rules from QUESO and replaces beam search with a randomized search. Qsymb builds its rule enumerator on QUESO's and reuses the PIF. It also names two weaknesses of QUESO. The probabilistic check can admit rare false positives, and QUESO's symbolic gates are monomial, so they cover only a finite set of subcircuits.

QUESO's related-work section also admits that it cannot discover some optimizations that resynthesis finds. GUOQ (paper 6) combines the two.

**Read first.** Section 2 gives the overview. Sections 3 and 4 hold the main idea, path sums and the polynomial equivalence check. Section 7 has the comparison with Quartz.

### 6. Optimizing quantum circuits, fast and slow

Amanda Xu, Abtin Molavi, Swamit Tannu, and Aws Albarghouthi. ASPLOS 2025. The system is GUOQ.

**The problem.** Two families of quantum optimizers have complementary strengths. Rewrite rules are fast but local. Each rule matches only a small pattern with few gates, and it must preserve the circuit's meaning exactly. Unitary resynthesis computes the matrix of a small subcircuit and searches for a shorter circuit that implements it, or comes within a tolerance $\epsilon$ of it. Resynthesis can collapse a deep subcircuit in one step, but it is slow, and the matrix grows exponentially with the number of qubits. Resynthesis-based optimizers such as BQSKit partition the circuit once and resynthesize each block, so they miss optimizations that cross block boundaries. Deciding when to apply which transformation is a phase-ordering problem.

**The idea.** GUOQ treats a rewrite rule and a resynthesis call as the same kind of object, a closed-box transformation $\tau_\epsilon$ that returns a circuit within distance $\epsilon$ of its input. Distance is the Hilbert–Schmidt distance between unitaries, which ignores global phase. A rewrite rule has $\epsilon = 0$. Theorem 4.2 proves that errors add: $n$ transformations, each within $\epsilon$, give a circuit within $n\epsilon$ of the original, even when later transformations overlap earlier ones. GUOQ can therefore resynthesize any subcircuit at any time, not only the blocks of a fixed partition.

The search is a simple algorithm inspired by simulated annealing. GUOQ keeps one candidate circuit. Each step picks a random transformation, a rewrite rule 98.5% of the time and resynthesis 1.5% of the time, and applies it at a random place. A step that does not raise the cost is always accepted, and a worse step is accepted with a small probability. A step that would push the summed error past the budget $\epsilon_f$ is skipped. Resynthesis calls run asynchronously while rewrites continue.

**The results.** The benchmark suite has 247 circuits on 4 to 36 qubits, across five gate sets, including the IBM and IonQ gate sets and Clifford + $T$. Each tool gets 1 hour on 1 CPU core, and approximate tools get an error bound of $10^{-8}$. GUOQ uses QUESO's rules, without size-increasing ones, and BQSKit for resynthesis on subcircuits of at most 3 qubits. On the IBM-Eagle gate set, it reduces two-qubit gate count by 28% on average. Quarl, a reinforcement-learning optimizer that needs a GPU, reaches 18%, and tket reaches 7%. In the worst case across gate sets, GUOQ beats each other tool on 69% of benchmarks in two-qubit gate reduction and on 74% in fidelity.

The ablations support both halves of the design. Removing rewrite rules or resynthesis hurts, and most of the reduction comes from resynthesis. Interleaving the two tightly beats running one after the other. A beam-search version built on QUESO's MaxBeam does worse, because its queue fills with near-identical candidates. On Clifford + $T$, GUOQ uses Synthetiq for resynthesis. It beats every tool except PyZX on $T$-count, and it beats all tools, PyZX included, on CX count. Run on PyZX's output, it cuts CX count by 32% on average without raising $T$-count.

**Why it matters for the rest of the set.** GUOQ is the only paper here that uses resynthesis and the only one that allows approximation. Quasar and Qsymb both use it as a baseline but switch off its resynthesis, so their comparisons measure only GUOQ's rewrite engine. That engine is simulated annealing over QUESO's rules. GUOQ also leaves out size-increasing rewrite rules, which is one of the two problems Quasar names in sequential optimizers. Qsymb also uses simulated annealing for its symbolic rules, though it cites the original simulated-annealing paper rather than GUOQ. GUOQ's conclusion proposes symbolic unitary synthesis as future work, so that transformations learned during search apply beyond specific angles.

**Read first.** Section 2, especially Table 1 and Figures 4 to 7, which compare rewriting and resynthesis on small examples. Then Section 4 for the transformation framework and Theorem 4.2, and Section 5 for Algorithm 1. Questions Q2 and Q3 in Section 6 hold the ablations.

### 7. Equality saturation for quantum circuit optimization

Ganxiang Yang, Paige Raun, Runzhou Tao, and Ronghui Gu. PLDI 2026. The system is Quasar.

**The problem.** All earlier quantum optimizers apply rewrites in sequence, and each rewrite takes the circuit that the previous one produced. Quasar names two problems that classical compiler research has studied, citing Tate et al. among other works. One is phase ordering. The other is size-increasing rewrites, which grow a circuit for a while before a later rewrite shrinks it. Sequential optimizers accept such size-increasing rewrites only rarely or leave them out entirely. Larger rule sets make bad early choices more common.

**The idea.** Quasar optimizes circuits with equality saturation in three parts.

1. Rule inference distills a small set of atomic rules, where no rule is a composition of the others. The union of 13,812 Quartz rules and 8,734 QUESO rules for the IBM gate set reduces to 40 atomic rules with the same expressive power. This offline step takes under 10 minutes.
2. A circuit is both a directed acyclic graph (DAG) of gates and a sequence of gates, so Quasar builds two e-graphs. Dag-EG works on the DAG view and Seq-EG works on the sequence view. Quasar extracts the best circuit across both.
3. Semantic constraints keep exploration and extraction sound. A scheduler limits the growth that size-increasing rewrites cause. An Integer Linear Programming (ILP) formulation reorders gates in Seq-EG to reduce the combinations that commuting gates produce.

The guarantee is step-limited optimality. Given a limit of $N$ rewrite iterations, Quasar returns the cheapest circuit that some sequence of at most $N$ rewrites from its rule set can reach. Seq-EG's optimality guarantee holds only for additive cost models.

**The results.** The evaluation uses 176 circuits from 10 benchmark suites, the IBM gate set, and a 2-hour budget per circuit. Quasar's geometric-mean reductions are 20.2% in two-qubit gate count, 33.5% in total gate count, and 24.2% in circuit depth, with a 21.4% fidelity improvement over unoptimized circuits. The best rewrite-based optimizers reach 19.1%, 26.3%, 16.7%, and 19.6%. The baselines are Qiskit, tket, Quartz, QUESO, and GUOQ, each restricted to rewriting. For GUOQ, that means its resynthesis is off.

Watch for one inconsistency in the paper. Sections 1 and 8.1 say Quasar outperforms or matches the baselines on 92% of benchmarks for two-qubit gates and 75% for total gates. The abstract swaps those two numbers.

**Limits.** Extraction from Dag-EG is NP-hard here and is the main bottleneck. E-graphs with more than a million e-nodes can take over 2 hours to extract. Quasar handles only exact, fixed-qubit, purely unitary circuits with unconditional rewrites. It works before qubit mapping. Its related work calls resynthesis an orthogonal approach that cannot exploit optimizations across partition boundaries.

**Read first.** Section 1, where Figures 1 and 2 show phase ordering on a real benchmark circuit. Then Section 3 for the overview and Section 4 for atomic rule inference. Sections 5 and 6 cover the two e-graphs, and Section 7 covers the scheduler and the gate reordering.

### 8. Synthesis of compact and expressive quantum-circuit optimizations

Wei Qiang and Ronghui Gu. OOPSLA 2026. The system is Qsymb.

**The problem.** Rule synthesizers produce hundreds or thousands of rules, many of them derivable from others, and they still miss long-distance rewrites. Quartz's symbolic rules have only symbolic angle parameters. QUESO's symbolic gates are monomial, which means they create no superposition, so they cover only a finite set of subcircuits.

**The idea.** Qsymb formalizes symbolic rules in which a symbolic gate $S$ stands for infinitely many subcircuits that satisfy a constraint, including subcircuits that create superposition. It defines canonical symbolic rules of the form $L; S = S; R$ and proves that every symbolic rule reduces to a canonical rule and can be derived from it. Given a gate set, Qsymb synthesizes two rule sets.

1. A small set of concrete rules that no other rule in the set derives, complete up to chosen size and qubit bounds. Synthesis combines Ruler-style rule inference, which uses equality saturation, with QUESO's PIF and Quartz's pruning. An SMT solver validates every rule.
2. A small set of canonical symbolic rules, whose constraints Qsymb solves as linear systems over symbolic matrices.

Many canonical rules do not shrink a circuit. A step called rule anchoring extends them with concrete gates. After an anchored rule fires, some concrete rule can always apply to the result, so optimization can make progress again. The optimizer is deliberately simple. Equality saturation in egglog applies the concrete rules, and simulated annealing applies the symbolic rules.

**The results.** Qsymb's concrete rule sets are $26\times$ to $191\times$ smaller than those of QUESO and Quartz and still derive all of their rules. For the IBM-Eagle gate set, 179 rules replace QUESO's 4,615. On IBM-Eagle, Qsymb reduces two-qubit gate count by 27.44% on average. It strictly beats Qiskit, GUOQ, Quartz, tket, and QUESO on 90%, 67%, 82%, 85%, and 83% of benchmarks. On the Nam gate set, the average reduction is 29.95%. The GUOQ comparison uses only GUOQ's rewrite engine, without resynthesis.

**How it relates to Quasar.** Qsymb calls Quasar concurrent work, and neither paper's evaluation includes the other system. Both report results on the IBM gate set, but on different benchmark suites, 176 circuits for Quasar and 135 for Qsymb, and with different statistics. Their numbers are not directly comparable. Both papers optimize with equality saturation over a small rule set, and both use equality saturation to build that rule set. The difference is the starting point. In Qsymb's words, Quasar "uses equality saturation to filter concrete rules from prior work". Qsymb instead synthesizes concrete rules bottom-up for any gate set and adds symbolic rules. Qsymb applies the symbolic rules outside the e-graph because, as its Section 6 notes, the e-graph fills with e-nodes before it saturates on large circuits.

**How it relates to GUOQ.** Both run simulated annealing, GUOQ over rewrite rules and resynthesis, Qsymb over symbolic rules. Qsymb lists combining its rewrite engine with resynthesis as future work.

**Read first.** Section 1 and the overview in Section 3. Section 5 covers symbolic rules and anchoring, the paper's main new idea. Table 1 in Section 7.1 shows the rule-set sizes.

## Ideas that run through the set

- **Non-destructive rewriting.** Tate et al. replace sequential, destructive passes with equalities in a shared IR. egg makes the data structure fast and extensible, and egglog makes it a general fixpoint language. Quasar moves the same argument to quantum circuits.
- **Synthesized and verified rules.** Quartz enumerates circuits and proves rules with an SMT solver. QUESO trades proof for a fast probabilistic check and adds rules with symbolic subcircuits. Qsymb returns to SMT validation, keeps bounded completeness, adds a non-derivability guarantee, and widens what a symbolic rule can express.
- **Search versus saturation.** Rule-based quantum optimizers without an e-graph must choose an order in which to apply rules. Quartz uses backtracking search, QUESO uses beam search, and GUOQ uses randomized search close to simulated annealing, which beat beam search in its own ablation. Quasar avoids choosing an order by saturating an e-graph. Qsymb saturates for concrete rules and anneals for symbolic ones.
- **Rewriting versus resynthesis.** Rewrite rules are exact, fast, and limited to a few gates. Resynthesis is approximate, slow, and limited to a few qubits. GUOQ combines them under a bounded error budget. Quasar and Qsymb stay exact and rewrite-only. Both evaluate GUOQ with its resynthesis off, and Qsymb lists resynthesis as future work.
- **Rule-set size.** Quartz and QUESO produce thousands to tens of thousands of rules. QUESO notes that egg cannot scale to that many. GUOQ reports that QUESO's rules for the IonQ gate set are limited to 3 gates to avoid a combinatorial explosion, and that resynthesis makes up for it. The 2026 papers shrink the rule set by orders of magnitude, to 40 atomic rules in Quasar and to 46 to 194 concrete rules per gate set in Qsymb. Both then run equality saturation over quantum circuits with those small sets.
- **E-graph growth.** Every equality-saturation system here has to keep the e-graph from exploding. Tate et al. bound saturation. egg ships a backoff scheduler that temporarily bans rewrites matching in exponentially growing places. Quasar adds its own scheduler and an ILP-based gate reordering. Qsymb runs only 9 equality-saturation iterations in its experiments and applies symbolic rules outside the e-graph.
