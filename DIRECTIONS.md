# Directions

```mermaid
flowchart LR
    K1["Exact rewriting"]:::exact ~~~ K2["Approximate step"]:::approx ~~~ K3["Learned model"]:::learned ~~~ K4["Solver"]:::solver ~~~ K5["Search loop"]:::search

    classDef exact fill:#cfe2ff,stroke:#084298,color:#000
    classDef approx fill:#fff3cd,stroke:#997404,color:#000
    classDef learned fill:#e2d9f3,stroke:#432874,color:#000
    classDef solver fill:#d1e7dd,stroke:#0f5132,color:#000
    classDef search fill:#ffe5d0,stroke:#984c0c,color:#000
```

```mermaid
flowchart LR
    QS["Qsymb<br/>rule synthesis + annealing"]:::exact
    QA["Quasar<br/>saturation + ILP extraction"]:::exact
    GQ["GUOQ<br/>rewrites + resynthesis"]:::approx

    D1["Saturate -> resynthesize"]:::other
    D2["Learned proposals<br/>for Qsymb's annealing"]:::learned
    D3["Learned warm starts<br/>for Quasar's extraction"]:::learned
    D4["Distilling saturation<br/>into a fast policy"]:::learned
    D5["Gate-set-conditioned<br/>rule policy"]:::learned

    QA -->|step 1| D1
    QS -->|step 1| D1
    D1 -->|step 2| GQ
    D2 -->|guides annealing| QS
    D3 -->|speeds extraction| QA
    QA -->|teacher labels| D4
    D4 -->|drives a loop like| GQ
    QS -->|rules for synthetic gate sets| D5
    D5 -.->|generalizes across gate sets| D2
    D5 -.->|generalizes across gate sets| D4

    classDef exact fill:#cfe2ff,stroke:#084298,color:#000
    classDef approx fill:#fff3cd,stroke:#997404,color:#000
    classDef learned fill:#e2d9f3,stroke:#432874,color:#000
    classDef other fill:#e9ecef,stroke:#495057,color:#000
```

## Saturate -> resynthesize

1. Run exact saturation with Quasar, or with Qsymb, whose symbolic rules add long-range rewrites, on a short budget. Extract several cheap candidates.
2. Run GUOQ with resynthesis on each candidate, under the error budget $\epsilon_f$.
3. Run exact saturation again on the best result, and repeat steps 2 and 3 while they keep improving it.
4. Map and route, then run a final exact cleanup pass.

```mermaid
flowchart LR
    IN["Input circuit"]:::other --> S1["1. Exact saturation<br/>Quasar or Qsymb, short budget"]:::exact
    S1 --> C1["Candidate 1"]:::other
    S1 --> C2["Candidate 2"]:::other
    S1 --> CK["Candidate k"]:::other
    C1 --> G1["2. GUOQ with resynthesis<br/>spends error budget"]:::approx
    C2 --> G2["2. GUOQ with resynthesis<br/>spends error budget"]:::approx
    CK --> GK["2. GUOQ with resynthesis<br/>spends error budget"]:::approx
    G1 --> B["Best result"]:::other
    G2 --> B
    GK --> B
    B --> S3["3. Exact saturation again"]:::exact
    S3 --> Q{"Improved?"}:::other
    Q -->|yes| G3["2. GUOQ with resynthesis<br/>on the new best"]:::approx
    G3 --> S3
    Q -->|no| R["4. Map and route"]:::other
    R --> F["Final exact cleanup"]:::exact
    F --> OUT["Optimized circuit"]:::other

    classDef exact fill:#cfe2ff,stroke:#084298,color:#000
    classDef approx fill:#fff3cd,stroke:#997404,color:#000
    classDef other fill:#e9ecef,stroke:#495057,color:#000
```

## Learned proposals for Qsymb's annealing

Replace the random choice in Qsymb's simulated annealing, which picks a symbolic rule and a place to apply it, with a learned proposal distribution. Every rule is SMT-validated, so any move the model picks is sound. The model only changes which sound moves get tried first.

```mermaid
flowchart LR
    CUR["Current circuit"]:::other --> P{"Propose a move:<br/>symbolic rule + location"}:::other
    RND["Random choice<br/>in Qsymb today"]:::other -.->|replaced by| NN
    NN["Learned model<br/>scores candidate moves"]:::learned ==> P
    P --> APP["Apply the rule<br/>SMT-validated, always sound"]:::exact
    APP --> ACC["Accept or reject<br/>by the annealing rule"]:::search
    ACC --> EQ["egglog saturation<br/>with concrete rules"]:::exact
    EQ --> CUR

    classDef exact fill:#cfe2ff,stroke:#084298,color:#000
    classDef learned fill:#e2d9f3,stroke:#432874,color:#000
    classDef search fill:#ffe5d0,stroke:#984c0c,color:#000
    classDef other fill:#e9ecef,stroke:#495057,color:#000
```

## Learned warm starts for Quasar's extraction

Predict a good circuit and give it to the Dag-EG integer program as a warm start, or prioritize which parts of the e-graph to grow first instead of banning rules. This targets extraction, Quasar's stated bottleneck. If the solver still finishes, Quasar's step-limited optimality guarantee holds.

```mermaid
flowchart LR
    IN["Input circuit"]:::other --> SAT["Dag-EG saturation<br/>all rules still applied"]:::exact
    PRI["Learned model<br/>prioritizes where to grow"]:::learned -.-> SAT
    SAT --> EG["Saturated e-graph"]:::exact
    EG --> PRED["Learned model<br/>predicts a good circuit"]:::learned
    EG --> ILP["CBC integer program<br/>extracts the cheapest circuit"]:::solver
    PRED -->|warm start| ILP
    ILP --> OUT["Optimal within N steps,<br/>if the solver finishes"]:::other

    classDef exact fill:#cfe2ff,stroke:#084298,color:#000
    classDef learned fill:#e2d9f3,stroke:#432874,color:#000
    classDef solver fill:#d1e7dd,stroke:#0f5132,color:#000
    classDef other fill:#e9ecef,stroke:#495057,color:#000
```

## Distilling saturation into a fast policy

Use Quasar as a teacher. After extraction, trace which rewrites produced the e-nodes in the chosen circuit, and use those rewrite paths as training labels. Train a policy over Quasar's 40 atomic rules to imitate them, then use the policy to drive a cheap sequential optimizer like GUOQ's loop, with no e-graph at run time.

Training, offline:

```mermaid
flowchart LR
    TC["Training circuits"]:::other --> QA["Quasar saturation<br/>and extraction"]:::exact
    QA --> TR["Trace the rewrites behind<br/>the chosen e-nodes"]:::other
    TR --> LB["Rewrite-path labels"]:::other
    LB --> TP["Train a policy over<br/>40 atomic rules"]:::learned
    TP --> W["Trained policy"]:::learned

    classDef exact fill:#cfe2ff,stroke:#084298,color:#000
    classDef learned fill:#e2d9f3,stroke:#432874,color:#000
    classDef other fill:#e9ecef,stroke:#495057,color:#000
```

Deployment, with no e-graph:

```mermaid
flowchart LR
    IN["Input circuit"]:::other --> POL["Trained policy picks<br/>rule + location"]:::learned
    POL --> AP["Apply the exact rewrite"]:::exact
    AP --> AC["Accept or reject,<br/>like GUOQ's loop"]:::search
    AC -->|repeat| POL
    AC -->|time up| OUT["Optimized circuit"]:::other

    classDef exact fill:#cfe2ff,stroke:#084298,color:#000
    classDef learned fill:#e2d9f3,stroke:#432874,color:#000
    classDef search fill:#ffe5d0,stroke:#984c0c,color:#000
    classDef other fill:#e9ecef,stroke:#495057,color:#000
```

## Gate-set-conditioned rule policy

Train one model that works across gate sets, so new hardware does not need a new model. The model scores each candidate pair of a rule and a place in the circuit, given the gate set and cost model. It encodes each rule as its pattern and replacement circuits, so it does not depend on any fixed rule set. It describes each gate by what the gate does: its unitary with global phase removed, the generator $G$ for parametric gates $e^{-i\theta G/2}$, its qubit count, structural features such as being diagonal or Clifford, and its cost. For training data, sample synthetic gate sets, synthesize their rules with Qsymb, and label the best rewrite paths with Quasar. Evaluate on real gate sets, such as IonQ, that were held out of training.

Training and evaluation:

```mermaid
flowchart LR
    SY["Sample synthetic gate sets<br/>from a pool of gates"]:::other --> QS["Qsymb synthesizes<br/>each set's rules"]:::exact
    QS --> QA["Quasar labels the<br/>best rewrite paths"]:::exact
    QA --> TR["Train the policy"]:::learned
    TR --> HO["Test on held-out real<br/>gate sets, such as IonQ"]:::other

    classDef exact fill:#cfe2ff,stroke:#084298,color:#000
    classDef learned fill:#e2d9f3,stroke:#432874,color:#000
    classDef other fill:#e9ecef,stroke:#495057,color:#000
```

Model inputs:

```mermaid
flowchart LR
    GS["Gate set<br/>per gate: unitary, generator,<br/>qubits, structure, cost"]:::other --> M["Policy model"]:::learned
    CM["Cost model"]:::other --> M
    CI["Circuit"]:::other --> M
    CA["Candidate move<br/>rule pattern + replacement,<br/>location"]:::other --> M
    M --> SC["Score for the move"]:::other

    classDef learned fill:#e2d9f3,stroke:#432874,color:#000
    classDef other fill:#e9ecef,stroke:#495057,color:#000
```

### Gate-set input: direct or separate encoder

There are two ways to give the gate set to the policy.

- **Direct (default).** Pass the gates to the policy as a few extra input tokens, and let every circuit and rule token attend to them. This gives each gate an embedding that depends on the rest of the set, with no bottleneck. Gate sets have 4 to 7 gates, so the extra attention is cheap.
- **Separate encoder.** A permutation-invariant set model, such as Deep Sets or a set transformer, encodes the gate set once into per-gate embeddings $e_1, \dots, e_k$ and a gate-set vector $z$. The per-gate embeddings serve as the policy's token embeddings, and $z$ conditions the policy globally. Keep the cost model as a separate input from $z$. The encoder can be pretrained on targets computed automatically: whether two circuits are equivalent, the two-qubit cost of standard unitaries such as SWAP and Toffoli, and statistics of the Qsymb rule set. It then gets fine-tuned jointly with the policy.

The separate encoder is about as expressive as the direct approach, because it amounts to the first layers of one model. Use it only if several models share it, such as the Qsymb proposal model, the Quasar warm-start model, and a GUOQ move selector, or if an inspectable gate-set embedding space is wanted. If the direct model generalizes poorly, first add the pretraining targets to it as auxiliary losses.

Compare three options on held-out real gate sets:

1. Gates given directly to the policy.
2. A separate pretrained encoder.
3. A hand-built $z$: the synthesized costs of a fixed set of benchmark unitaries, computed with BQSKit.

Option 1, direct:

```mermaid
flowchart LR
    GT["Gate tokens"]:::other --> TF["One policy model<br/>circuit and rule tokens<br/>attend to gate tokens"]:::learned
    CT["Circuit + rule tokens"]:::other --> TF
    CM["Cost model"]:::other --> TF
    TF --> S["Score"]:::other

    classDef learned fill:#e2d9f3,stroke:#432874,color:#000
    classDef other fill:#e9ecef,stroke:#495057,color:#000
```

Option 2, separate encoder:

```mermaid
flowchart LR
    GS["Gate set"]:::other --> SE["Set encoder<br/>Deep Sets or set transformer"]:::learned
    PT["Pretraining targets:<br/>equivalence, standard-unitary cost,<br/>rule-set statistics"]:::other -.->|pretrains| SE
    SE --> EI["Per-gate embeddings e_i"]:::other
    SE --> Z["Gate-set vector z,<br/>cached"]:::other
    EI -->|token embeddings| POL["Policy model"]:::learned
    Z -->|global conditioning| POL
    CT["Circuit + rule tokens"]:::other --> POL
    CM["Cost model,<br/>separate from z"]:::other --> POL
    POL --> S["Score"]:::other

    classDef learned fill:#e2d9f3,stroke:#432874,color:#000
    classDef other fill:#e9ecef,stroke:#495057,color:#000
```

Option 3, hand-built vector:

```mermaid
flowchart LR
    BU["Benchmark unitaries<br/>such as SWAP and Toffoli"]:::other --> BQ["BQSKit synthesis costs"]:::approx
    BQ --> Z["z"]:::other
    Z --> P["Policy model"]:::learned
    P --> S["Score"]:::other

    classDef approx fill:#fff3cd,stroke:#997404,color:#000
    classDef learned fill:#e2d9f3,stroke:#432874,color:#000
    classDef other fill:#e9ecef,stroke:#495057,color:#000
```
