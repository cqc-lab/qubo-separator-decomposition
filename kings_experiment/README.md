# Scalable QUBO Decomposition — King's-graph experiments

Reproducibility artifact for the King's-graph benchmark: the proposed
separator-conditioning method (**Sub**) is compared against four baselines under
two classical Ising-machine subsolvers, on identical instances, with matched
budgets and fixed random seeds.

## Methods

| Method | Description |
|---|---|
| **Sub** | Proposed method: budgeted good-solution pool → multilevel vertex separator → frequency-based variable fixing → conditioning over the remaining free separator variables. |
| **LNS** | Budget-respecting block local search, given the **same number of solver calls** as Sub. |
| **UNC** | Whole-graph solve with no decomposition (ignores the per-call budget), given the **same wall-clock time** as Sub. |
| **Atobe** | Atobe et al., "QUBO model cutting": least-varied cutting variable → recursive King's-grid partition → piecewise solve. Given the **same number of solver calls** as Sub. |
| **qbsolv** | Standard decomposition solver (impact-ordered subQUBO tiling with perturbation). Given the **same number of solver calls** as Sub. |

The per-call budget is `B = 150` logical variables (matching the Ising-machine
size used in the benchmark). Each subproblem is solved by the classical Ising
machine, selectable as **Tabu search** (`tabu`) or **Simulated Annealing** (`sa`);
running both shows the ranking is robust to the subsolver.

**Fairness.** Every baseline is matched to the proposed method on the resource it
should be compared on: solver calls for the decomposition baselines (LNS, Atobe,
qbsolv) and wall-clock for the unconstrained baseline (UNC). Solver calls are the
relevant currency because, on the target quantum hardware, each call is one QPU
submission; classical orchestration is negligible there.

## Headline result

Across 10 seeded instances per size, under **both** subsolvers, Sub beats every
budget-respecting competitor (Sub win-rate / n, paired Wilcoxon p):

| Size | vs LNS | vs qbsolv | vs Atobe |
|---|---|---|---|
| 625  | 10/10, p=.001 | 8/10, p=.005 | 5–7/10 (easy → near-optimal, noise) |
| 1225 | 10/10, p=.001 | 10/10, p=.001 | 10/10, p=.001 |
| 2500 | 10/10, p=.001 | 10/10, p=.001 | 10/10, p=.001 |

The margin grows with size. Sub loses only to the budget-**violating** references
(UNC / Full) and only under the strong SA subsolver — and those solve the whole
graph at once, which does not embed on the target QPU (see `../embedding_experiment/`).
The multi-instances method [6] is cited, not reproduced (see `../EXPERIMENTS_AND_FINDINGS.md` §6).

## Instances

King's-graph QUBOs, side `L ∈ {25, 35, 50}` (625 / 1225 / 2500 variables), with
linear and quadratic coefficients drawn i.i.d. from `U(−100, 100)`. Each instance
is fully determined by its seed, so results are exactly reproducible and can be
generated independently on any machine.

## Requirements

```
pip install -r requirements.txt
```
(numpy, scipy, networkx, dimod, dwave-samplers; Python 3.10+.)

## Reproducing the results

```
python run_kings.py                    # L ∈ {25,35,50}, seeds 42..61 (20 instances), Tabu + SA
python summarize_kings.py              # aggregate results/ : win rates, improvement, Wilcoxon
```
Parameters: `B = 150`, pool restarts `= 20`, kept good solutions `= 10`, free
separator variables `= 12`, `num_reads = 10`. Each instance seed writes to its own
folder, `results/seed_<seed>/results.ndjson` (one JSON line per size × subsolver).

Quick check on a subset:
```
python run_kings.py --sides 25 --seeds 42 43 44 --subsolvers tabu
```

## Running across several machines

Because each instance is fully determined by its seed, the workload splits cleanly
by seed: give each machine a disjoint `--seeds` list. Results are written per seed
under `results/seed_<seed>/`, so different machines never write the same file and
the outputs merge simply by collecting the folders.

```
python run_kings.py --seeds 42 43 44 45 46
python run_kings.py --seeds 47 48 49 50 51
python run_kings.py --seeds 52 53 54 55 56 57 58 59 60 61
```
The Simulated-Annealing subsolver is roughly an order of magnitude faster per call
than Tabu, so the Tabu runs (especially at `L = 50`) dominate wall-clock; place
those on the faster machines. The workload can also be split by size, e.g.
`--sides 50` on one machine and `--sides 25 35` on another.

Once every machine's `results/seed_*/` folders are gathered into one `results/`
directory, summarize:
```
python summarize_kings.py              # or: python summarize_kings.py <results-dir>
```

## Output

`results/seed_<seed>/results.ndjson` — one record per `(size, subsolver)` for that
instance, with the energy of each method (`Sub`, `LNS`, `UNC`, `Atobe`, `qbsolv`,
`Full`), the matched solver-call budget, and the seeds used. `summarize_kings.py`
reads the whole `results/` tree and aggregates into per-size, per-subsolver win
rates, mean improvement percentages, and paired Wilcoxon significance tests.

## Files

- `run_kings.py` — experiment runner.
- `summarize_kings.py` — aggregation and significance testing.
- `atobe_qbsolv.py` — the Atobe and qbsolv baselines.
- `calculateGraph.py`, `multilevelSeparator.py`, `kingsGraph.py`, `generateGraph.py`
  — the proposed method, the multilevel separator, and instance generation.
