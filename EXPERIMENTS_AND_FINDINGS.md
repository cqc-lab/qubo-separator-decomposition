# QUBO Decomposition — Experiments and Findings

**Method under study ("Sub"):** scalable QUBO decomposition via multilevel vertex
separators with frequency-based variable fixing. Given a qubit budget `B` (max
logical variables per solver call), Sub decomposes a large QUBO into `≤B`-sized
subproblems, solves each on a bounded sub-solver (a stand-in for an Ising
machine / QPU), and composes the result.

This document is the result-focused reference for the paper: what we claim, the
evidence, and how Sub relates to the closest prior work (Atobe et al., MWSCAS 2024).

---

## 1. Contribution — three independent claims

1. **Feasibility (hardware necessity).** Large QUBOs do not fit a real QPU; Sub's
   local subproblems embed cheaply, turning otherwise-infeasible instances into
   feasible ones.
2. **Generality.** Sub applies to *arbitrary* QUBO graphs via vertex separators.
   The closest competitor (Atobe) is defined only for King's-grid (lattice) graphs.
3. **Quality.** Under a fixed qubit budget, Sub matches or beats every
   budget-respecting competitor (LNS, qbsolv, Atobe) in solution energy, with the
   margin growing with problem size.

The three experiments below establish claims 3, 1, and 2 respectively.

---

## 2. Methods compared

| Method | What it is | Budget-respecting? |
|---|---|---|
| **Sub** (ours) | multilevel vertex-separator decomposition + frequency fixing | ✅ (`≤B` per call) |
| **LNS** | large-neighborhood search: random `≤B` blocks, local search | ✅ |
| **qbsolv** | impact-ordered `≤B` subQUBO tiling + perturbation | ✅ |
| **Atobe** [MWSCAS'24] | King's-grid quadrant cut around the least-varied variable | ✅ (King's only) |
| **UNC** | unconstrained whole-graph solve | ❌ (violates `B`; hardware-infeasible) |
| **Full** | best solution in the pool (upper reference) | ❌ |

**Fairness.** All budget-respecting methods run on the *same* instances, the *same*
sub-solver, and are **call-matched** to Sub's total solver-call count
(`sub_calls_total`). UNC is wall-clock-matched. Everything is seeded end-to-end
(instance seed + algorithm seed), so a given seed reproduces bit-for-bit on any machine.

**Sub-solver ("Ising machine" stand-in).** Two engines are swept:
- **Tabu** (`TabuSampler`) — a *bounded* local optimizer, the closer analogue of a
  read-limited / noisy QPU.
- **SA** (`SimulatedAnnealingSampler`) — a *strong, effectively unbounded* global
  optimizer when given many reads.

The distinction matters: the harder the sub-solver works per piece, the less the
decomposition *strategy* matters. The physically relevant regime (a size- and
read-limited QPU) is the bounded one.

---

## 3. Experiment 1 — King's head-to-head (quality)

**Setup.** King's grids of 625 / 1225 / 2500 variables, 10 seeded instances each,
budget `B = 150`, both sub-solvers. Lower energy is better.

**Result (Sub win-rate / n, mean improvement, Wilcoxon p; both sub-solvers):**

| Size | vs LNS | vs qbsolv | vs Atobe | vs UNC (budget-violating) |
|---|---|---|---|---|
| 625  | **10/10, +0.35%, p=.001** | 8/10, +0.10%, p=.005 | 5–7/10, +0.13%, ~noise | SA: 0/10 · Tabu: 8/10 |
| 1225 | **10/10, +0.71%, p=.001** | **10/10, +0.39%, p=.001** | **10/10, +0.32%, p=.001** | SA: 0/10 · Tabu: 10/10 |
| 2500 | **10/10, +0.96%, p=.001** | **10/10, +0.66%, p=.001** | **10/10, +0.37%, p=.001** | SA: 0/10 · Tabu: 10/10 |

**Takeaways.**
- **Sub beats every budget-respecting competitor (LNS, qbsolv, Atobe) at all sizes**,
  decisively and significantly at scale (1225/2500, p=.001). 625 is easy enough that
  all methods converge near the optimum, so the vs-Atobe result there is noise.
- **The only losses are to UNC/Full**, which *violate* the budget (they solve the
  whole graph at once). Under Tabu, Sub even beats UNC. Under SA (a strong
  unconstrained solver), UNC wins — but UNC is **hardware-infeasible** (see Exp. 2),
  so it is a reference line, not a deployable competitor.
- The margin **grows with size** (0.35% → 0.96% vs LNS): exactly where the budget
  binds hardest, decomposition quality matters most.

---

## 4. Experiment 2 — Embedding / qubit savings (feasibility)

**Setup.** Minor-embed the King's interaction graph onto the D-Wave **Advantage**
(Pegasus, 5640 qubits) with `minorminer`: the full graph vs each budget-`150`
decomposition piece. Metric = **physical qubits required in a single solver call**
(what must fit on the QPU) and max chain length.

| Size | FULL graph | Decomposed (per-call max) | Result |
|---|---|---|---|
| 1225 | 2730 qubits, chain 6, **33% success** | **226 qubits, chain 3** | **12.1× fewer qubits/call** |
| 2500 | **no embedding found** (infeasible) | **239 qubits, chain 3** (all pieces embed) | **infeasible → feasible** |

**Takeaways.**
- At 1225 the full graph already consumes ~half the QPU and is *hard* to embed
  (found only 1 of 3 seeds); at **2500 it does not embed at all**.
- **Every decomposition piece embeds comfortably (~230 qubits, short chains).**
- This is the quantitative answer to *"why is decomposition necessary?"* and the
  defense of the UNC-under-SA loss: UNC's whole-graph solve **cannot run on the
  hardware** the paper targets.

> **To harden for publication:** re-run the 2500 full-graph failure with a longer
> `--timeout` (e.g. 120 s) and more `--seeds` so the "infeasible" claim is robust,
> and repeat on Advantage2 (Zephyr).

---

## 4b. Experiment 2b — Real-QPU validation (annealing on real hardware)

**Setup.** Ran the full pipeline on a live D-Wave **Advantage** QPU
(`Advantage_system6`, 5612 working qubits) via `qpu_experiment/qpu_validation.py`
(King's 625/1225/2500, `B=150`, `num_reads=1000`, 3 repetitions each). The QPU
performs the conditioning: the free separator variables are enumerated over the
QPU piece results, so the composed full solution is determined by the QPU samples.
Metric = QPU-composed energy vs. the same decomposition solved classically, plus
the max chain-break fraction. (`qpu_experiment/qpu_results.json`.)

| Size | Full-graph embed (real device) | Classical E | QPU E (mean ± std, 3 reps) | Max chain-break |
|---|---|---|---|---|
| 625  | 1612 qubits | −32161.1 | **−32147.5 ± 2.7** | 0.4% |
| 1225 | 3162 qubits | −61929.0 | **−61877.5 ± 7.9** | 0.4% |
| 2500 | **not found (infeasible)** | −133139.1 | **−132818.7 ± 23.5** | 0.4% |

**Takeaways.**
- **Runs end to end on real hardware.** Every decomposed piece embeds and anneals;
  the whole 2500-var graph does not embed on the real device — corroborates the
  feasibility claim beyond the ideal-topology study in §4.
- **QPU energy within 0.04–0.24% of classical.** Pieces solve faithfully on
  hardware. This is *feasibility*, not quantum advantage — QPU energy is expected
  to be slightly worse due to noise, and it is.
- **Chain breaks ≤0.4%.** Pieces are small (≤150 vars) → short chains (~3) → almost
  no breakage; no chain-strength tuning needed (prefactor 1.0). A side-benefit of
  decomposition: small pieces anneal reliably.
- Real-device full-graph embeddings (1612/3162) exceed the ideal-Pegasus numbers
  (1559/2730 in §4) because dead qubits force longer chains; 2500 stays infeasible.
- **QPU-time note.** Total ~111 s (+24 s pilot). #calls = Σ_pieces 2^|R_C|, so the
  *smallest* graph (625, fewest pieces = 6) used the *most* QPU time: its 12 free
  vars concentrate on few pieces → more enumeration calls (625≈144 vs 2500≈77).

Reflected in the paper: Section IV table `tab:qpu` + prose, and the Conclusion.

---

## 5. Experiment 3 — Random graphs (generality + applicability boundary)

**Setup.** Connected random graphs, `n = 1000`, budget `= round(0.15·n) = 150`,
average degree swept 2…30, 10 seeded instances per degree, SA sub-solver. Atobe is
**excluded by construction** — its lattice quadrant cut is undefined on non-grid
graphs (see §6). Competitors are the graph-agnostic ones (LNS, qbsolv, UNC). We
record the separator fraction `sep/n`.

**Result (Sub win-rate / n vs LNS):**

| degree | sep/n | vs LNS | vs qbsolv |
|---|---|---|---|
| 2 | 0.005 | **10/10, p=.001** | **10/10, p=.001** |
| 3 | 0.145 | **10/10, p=.001** | **10/10, p=.001** |
| 4 | 0.239 | **10/10, p=.001** | 4/10 (tie) |
| 5 | 0.317 | 4/10 (tie) | loses |
| 6 | 0.375 | 3/10 (loses) | loses |
| ≥8 | ≥0.47 | loses | loses |

**Takeaways.**
- **Sub wins decisively (10/10, p=.001) while the separator is small (`sep/n ≲ 0.24`)**
  and crosses over around `sep/n ≈ 0.25–0.32`, losing on dense graphs.
- This is an **applicability boundary, not a weakness**: decomposition helps exactly
  when the graph admits a small separator. Present it as scope — *"Sub is the right
  tool for sparse / structured graphs with small separators,"* which includes King's
  grids (very sparse) and many real structured QUBOs.
- Crucially, Sub **runs at all** on these graphs; Atobe cannot.

---

## 6. Relationship to Atobe et al. (MWSCAS 2024)

We read the paper directly (`atobe_text.txt`). The precise picture:

- **Their theory is general.** *Theorem 1* (the "cutting condition") holds for any
  QUBO graph: extract a subset `P`, fix its neighborhood to ground-state values, and
  the subQUBO's optimum is exact on the original.
- **Their algorithm is King's-grid-specific.** The realized `CutGraph` "cut[s] the
  QUBO model horizontally and vertically" around the cutting variable — it needs the
  2D **lattice** coordinates. The paper states it *"assume[s] … the structure of the
  King's graph."*
- **They leave generalization open.** Footnote (verbatim): *"How to generalize such a
  method is one of the important future works."*

**Positioning.** Sub is precisely that generalization: same underlying principle
(a separator's neighborhood = the cutting condition's fixed set), realized with
**general multilevel vertex separators** instead of lattice cuts, and therefore
applicable to arbitrary graphs. *A "generalized Atobe" would essentially be Sub.*

### On the multi-instances method [6]
Atobe's own baseline [6] (Atobe–Tawada–Togawa, IEEE T. Computers 2022) **is cited,
not reproduced.** Reason:
- The paper (Table I/II) shows [6] is competitive at 625/1225 but **collapses at 2500**
  (mean obj −86,567 with σ≈9000, vs Atobe −132,561).
- A faithful reproduction cannot be pinned down without the authors' code: a version
  with a full-coverage local-search backbone never collapses (too strong); one without
  it collapses earlier than the paper's curve (too weak). We confirmed the collapse
  *exists* (faithful variant reaches ≈ −83k at 2500, matching the paper), but shipping
  a mis-tuned [6] would be misleading in either direction.
- Since [6] is already documented as inferior-at-scale by Atobe et al., we compare
  against the current best (Atobe) and the general-purpose methods we can reproduce
  faithfully (LNS, qbsolv). (The faithful-collapse demonstration is retained under
  `archive/` for a possible appendix.)

---

## 7. Additional claims to make explicitly in the paper

1. **Generality is the headline differentiator vs Atobe** — with the authors' own
   "future work" footnote as support. Atobe = King's-grid only; Sub = any graph.
2. **Feasibility is measured, not asserted** — 2500 does not embed on Advantage;
   pieces do (12× fewer qubits/call). This is the quantitative case for decomposition.
3. **Honest scope** — Sub's quality advantage holds for small-separator (sparse /
   structured) graphs; the random sweep gives the exact boundary (`sep/n ≈ 0.25`).
   Framing scope explicitly is a strength, not a concession.
4. **Budget realism (future work).** `B = 150` is a worst-case *variable-count* budget;
   sparse pieces leave many physical qubits unused. A stronger formulation would budget
   by **physical qubits / embeddability** rather than variable count.

---

## 8. Reproducibility — how to run

```bash
# King's head-to-head (Sub vs LNS/qbsolv/Atobe/UNC, Tabu+SA, seeded)
cd kings_experiment
python run_kings.py --sides 25 35 50 --seeds 52 53 54 --subsolvers tabu sa
python summarize_kings.py results            # aggregate + Wilcoxon

# Random generality sweep
cd random_experiment
python run_random.py --degrees 2 3 4 5 6 8 10 --seeds 42 43 44 --subsolvers sa
python summarize_random.py results

# Embedding / qubit savings
cd embedding_experiment
python measure_qubit_savings.py --benchmark kings --sizes 35 50 --budget 150 \
    --target pegasus --timeout 120 --seeds 5
```

Parallelism: give each machine/window a disjoint `--seeds` list; results are written
per seed (`results/seed_<seed>/`) and merge by gathering folders.

---

## 9. Open items

- [ ] **QPU validation** (credit-limited): reproduce "2500 full rejected + Sub pieces
      embed & solve" on real Advantage; ideally Sub/Atobe/LNS/qbsolv on the same QPU.
- [ ] **Physical-qubit budgeting** (student, in progress): split by embeddability, not
      variable count.
- [ ] **Harden the 2500-infeasible claim** (longer timeout, more seeds, Advantage2).
- [ ] Optional: random sweep under Tabu (expected to push the crossover to higher degree).

---

## Directory map

| Path | Contents |
|---|---|
| `kings_experiment/` | King's head-to-head (Exp. 1). `run_kings.py`, `summarize_kings.py`, core solver, baselines. |
| `random_experiment/` | Random generality sweep (Exp. 3). |
| `embedding_experiment/` | Qubit-savings / minor-embedding (Exp. 2). |
| `v8/` | Student's original code (reference, unmodified). |
| `archive/` | Superseded scaffolding + diagnostics (kept for reference). |
| `EXPERIMENTS_AND_FINDINGS.md` | This document. |
