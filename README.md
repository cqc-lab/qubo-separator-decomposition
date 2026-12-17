# Scalable QUBO Decomposition via Multilevel Vertex Separators — Code & Data

Anonymized artifact for double-blind review. It contains the code and the result
files behind every table of the paper.

The method (**Sub**) decomposes a large QUBO by finding a multilevel vertex
separator of its interaction graph, fixing most separator variables by their
frequency in a pool of budget-respecting low-energy solutions, and enumerating only
the remaining `r_max` free variables, so that every solver call stays within a
per-call variable budget `B`.

## Layout

| Path | Contents |
|---|---|
| `core/` | The decomposition and all baselines (shared by every experiment). |
| `kings_experiment/` | Table I (King's-graph head-to-head, SA + Tabu) and Table II (`r_max` ablation). |
| `random_experiment/` | Table III (random-graph degree sweep). |
| `qpu_experiment/` | Table IV (D-Wave Advantage QPU: decomposition vs. whole-graph annealing), size-limited hybrid baselines under the same QPU budget, and further 2500-variable instances. |
| `benchmark_experiment/` | Public benchmark instances (G-set MaxCut, DIMACS 3D torus) and coefficient variants; restart pool and hybrid pool. |

`kings_experiment/` additionally holds the per-stage timing breakdown, the
wall-clock control, the fixing-rule ablation and the pool-agreement probe (see its
README).

### `core/`

| File | Role |
|---|---|
| `multilevelSeparator.py` | Multilevel vertex separator (coarsening, initial separator, uncoarsening + refinement). |
| `calculateGraph.py` | The proposed pipeline: budgeted pool (restart pool, or `pool_mode="hybrid"`: restart pool with an agreement probe and a trajectory pool when restarts disagree) → separator → frequency fixing → conditioning → pool-best safeguard; plus the call-matched LNS and wall-clock-matched UNC baselines. |
| `atobe_qbsolv.py` | The qbsolv-style and Atobe et al. (MWSCAS 2024) baselines, call-matched. |
| `kingsGraph.py`, `generateRandomGraph_v2.py`, `generateGraph.py` | Seeded instance generators (King's grids, connected random graphs) and instance I/O. |

## Requirements

```bash
pip install -r requirements.txt      # numpy, scipy, networkx, dimod, dwave-samplers, minorminer, dwave-networkx
```

Python 3.10+. The QPU experiment additionally needs `dwave-system` and a D-Wave
Leap token (`DWAVE_API_TOKEN`); everything else runs on a CPU.

## Reproducing the tables

Instances are regenerated deterministically from their seeds by the run scripts
(the generated `graph/` folders are not checked in). The result files used in the
paper are included, so every table can be re-derived without re-running.

| Table | Re-derive from the included results | Re-run from scratch |
|---|---|---|
| I | `python kings_experiment/summarize_kings.py kings_experiment/results_atobefixed.ndjson` | `cd kings_experiment && python run_kings.py --seeds 52 53 54 55 56 57 58 59 60 61` |
| II | `python kings_experiment/summarize_ablation.py kings_experiment/results_ablation.ndjson kings_experiment/results_atobefixed.ndjson` | `cd kings_experiment && python run_ablation.py` |
| III | `python random_experiment/summarize_random.py random_experiment/results_random_sa.ndjson` | `cd random_experiment && python run_random.py --subsolvers sa` |
| IV | `qpu_experiment/qpu_results.json`, `qpu_experiment/qpu_wholegraph.json` (see that folder's README) | `cd qpu_experiment && python qpu_validation.py ...` (needs QPU access) |

Every run is seeded (instance seed + algorithm seed derived from it), so a re-run
reproduces the stored records exactly on the same software versions. The
experiments added after the first version (timing, wall-clock control, fixing-rule
ablation, public benchmarks, hybrid pool) were run with Python 3.10.5, NumPy 2.2.6
and dwave-samplers 1.8.0. With these versions a re-run of the King's benchmark
(`kings_experiment/results_timing/`) reproduced all 30 SA records of Table I exactly
(Sub, LNS, qbsolv and Atobe energies). The Tabu sub-solver stops on a time limit, so
its results depend on machine load: in the same re-run, part of which shared the CPU
with other jobs, 26 of the 30 Tabu Sub energies were identical.
