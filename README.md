# Decomposition methods for size-limited QUBO solvers — Code & Data

Code and result files for the paper *Decomposition methods for size-limited QUBO solvers:
An equal-budget comparison on lattice, random and MaxCut benchmark graphs*.

The paper compares five decomposition methods that keep every solver call within a
per-call variable budget `B = 150`, all with the same sub-solver and the same number of
calls, and a whole-graph reference that ignores the budget.

| Paper | In this repository | Method |
|---|---|---|
| RB-LNS | `LNS` | Large-neighbourhood search over random blocks, with restarts. |
| qbsolv-style | `qbsolv` | Field-ordered blocks in the manner of qbsolv, without its global tabu search. |
| Atobe | `Atobe` | Re-implementation of the lattice cut of Atobe et al. (King's graphs only). |
| SepCond | `Sub` | Separator conditioning: a multilevel vertex separator is computed, most separator variables are fixed to their majority value in a pool of budget-respecting solutions, the remaining `r_max` are enumerated, and the independent pieces are solved. |
| CB-LNS | `CB` | Large-neighbourhood search over connected blocks grown breadth-first, single trajectory. |
| UNC | `UNC` | The sub-solver on the whole graph, for SepCond's wall-clock time (ignores `B`). |

The call budget of every method on an instance is the number of calls SepCond used there.
The code and the result files keep the names in the middle column.

## Layout

| Path | Contents |
|---|---|
| `core/` | The decomposition and all baselines (shared by every experiment). |
| `kings_experiment/` | King's-graph benchmark, 1.5×-call control, `r_max` and fixing-rule ablations, timing, pool-agreement probe. |
| `control_connected_block/` | Connected-block LNS on all instances, the script behind Tables 1–3 and S4 Table, and the block statistics of Table 4. |
| `random_experiment/` | Random-graph degree sweep. |
| `benchmark_experiment/` | Public benchmarks (G-set MaxCut, DIMACS 3D torus) and coefficient variants; restart pool and exploratory trajectory pool. |
| `qpu_experiment/` | D-Wave Advantage QPU runs of the conditioning step (and further QPU data not used in the paper). |

### `core/`

| File | Role |
|---|---|
| `multilevelSeparator.py` | Multilevel vertex separator (coarsening, initial separator, uncoarsening + refinement). |
| `calculateGraph.py` | Sub: budgeted pool (restart pool; `pool_mode="hybrid"` adds the exploratory trajectory pool) → separator → frequency fixing → conditioning (→ optional pool-best fallback); plus the call-matched random-block LNS and the wall-clock-matched UNC reference. |
| `atobe_qbsolv.py` | The qbsolv-style and Atobe et al. (MWSCAS 2024) baselines, call-matched. |
| `kingsGraph.py`, `generateRandomGraph_v2.py`, `generateGraph.py` | Seeded instance generators (King's grids, connected random graphs) and instance I/O. |

## Requirements

```bash
pip install -r requirements.txt      # numpy, scipy, networkx, dimod, dwave-samplers, minorminer, dwave-networkx
```

Python 3.10+. The QPU experiment additionally needs `dwave-system` and a D-Wave Leap token
(`DWAVE_API_TOKEN`); everything else runs on a CPU.

## Reproducing the tables

Instances are regenerated deterministically from their seeds by the run scripts (the
generated `graph/` folders are not checked in); the G-set and DIMACS files must be
downloaded (see `benchmark_experiment/README.md`). The result files used in the paper are
included, so every table can be re-derived without re-running. Commands are run from the
repository root unless stated otherwise.

| Paper | Re-derive from the included results | Re-run from scratch |
|---|---|---|
| Tables 1–3 and S4 Table (all methods against CB-LNS: King's graphs, random graphs, benchmark families, benchmarks per instance) | `python control_connected_block/make_tables.py` | CB-LNS: see `control_connected_block/README.md`; the other methods: the three rows below |
| Table 4 (internal coupling fraction of a block) | `control_connected_block/block_stats.json` | `python control_connected_block/block_stats.py` |
| S1 Table (King's graphs, Tabu sub-solver) | `python kings_experiment/summarize_kings.py kings_experiment/results_atobefixed.ndjson` | `cd kings_experiment && python run_kings.py --seeds 52 53 54 55 56 57 58 59 60 61` |
| SepCond against the other methods on random graphs (text) | `python random_experiment/summarize_random.py random_experiment/results_random_sa.ndjson --raw` | `cd random_experiment && python run_random.py --subsolvers sa` |
| S2 Table (benchmarks per instance, SepCond) | `python benchmark_experiment/summarize_bench.py --results-dir results --raw` | `cd benchmark_experiment && python run_bench.py ...` (see its README) |
| S3 Table (exploratory pool variant) | `python benchmark_experiment/summarize_bench.py --results-dir results_hybrid` | `cd benchmark_experiment && python run_bench.py --pool-mode hybrid --results-dir results_hybrid --instances ...` |
| S5 Table (ablations of SepCond) | `python kings_experiment/summarize_ablation.py kings_experiment/results_ablation.ndjson kings_experiment/results_atobefixed.ndjson` and `python kings_experiment/summarize_fixrule.py` | `cd kings_experiment && python run_ablation.py` and `python run_fixrule.py` |
| S6 Table (cost of SepCond) | `python kings_experiment/summarize_timematched.py` and `python kings_experiment/summarize_timing.py` | `cd kings_experiment && python run_timematched.py --factor 1.5` and `python run_timing.py` |
| S7 Table (QPU) | energies: `qpu_experiment/qpu_results.json`, `qpu_experiment/qpu_wholegraph.json`; pool-best values: `qpu_experiment/README.md`. Qubit counts per piece come from `qpu_validation.py --decomp-embed-probe` (needs Leap access, no QPU time); that output is not stored. The pool and classical reference use the Tabu sampler. | `cd qpu_experiment && python qpu_validation.py ...` (needs QPU access) |
| Pool disagreement | `kings_experiment/pool_probe.ndjson` (King's and random graphs); field `pool_disagreement` in `benchmark_experiment/results_hybrid/*/results.ndjson` | `cd kings_experiment && python check_pool_probe.py --kings --random` |

`summarize_kings.py` and `summarize_random.py` print one-sided Wilcoxon p-values from Sub's side; the
p-values in the paper are two-sided and come from `make_tables.py`.

`--raw` reports Sub's conditioning result as defined in the paper; without it the summary
scripts report the better of the conditioning result and the best pool solution. The core
solver's `pool_best_safeguard` option (default on) returns that better value; the King's-graph
and random-graph run scripts switch it off, so their records store the raw conditioning
result. The benchmark records store both values, and Tables 3, S2 and S4 use the raw one.

Every run is seeded (instance seed + algorithm seed derived from it), so a re-run
reproduces the stored records exactly on the same software versions. The experiments were
checked with Python 3.10.5, NumPy 2.2.6, SciPy 1.15.2, NetworkX 3.4.2, dimod 0.12.22 and
dwave-samplers 1.8.0: a re-run of the King's benchmark (`kings_experiment/results_timing/`)
reproduced all 30 SA records of Table 1 exactly (Sub, LNS, qbsolv-style and Atobe
energies), and re-runs of the connected-block LNS on two random graphs and on the ten runs
of one benchmark instance reproduced the stored energies exactly. The Tabu sub-solver stops on a time limit, so its results depend on machine
load: in the same re-run, part of which shared the CPU with other jobs, 26 of the 30 Tabu
Sub energies were identical.

## License

MIT (see `LICENSE`). The G-set and DIMACS instances are not redistributed; they remain
under the terms of their original sources.
