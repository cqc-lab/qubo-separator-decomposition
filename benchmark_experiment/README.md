# Public benchmark instances

Head-to-head of **Sub** (SepCond in the paper), **LNS** (RB-LNS in the paper), **qbsolv** (both call-matched to Sub) and **UNC**
(whole graph, wall-clock-matched) on fixed public instances, with the settings of
the King's and random-graph experiments: `B = 150`, pool budget of 20 restarts,
10 pool members kept, `r_max = 12`, 10 reads per sub-solver call, SA sub-solver.
The instances are fixed, so the 10 repetitions differ only in the algorithm seed
(`1000 + run`). Atobe et al. is excluded because its cut is defined only for
King's grids.

## Instances

The instance files are not redistributed. Download them into `instances/`:

| Folder | Source | Files |
|---|---|---|
| `instances/gset/` | G-set, `https://web.stanford.edu/~yyye/yyye/Gset/` | `G11`, `G12`, … (plain text, no extension) |
| `instances/dimacs_torus/` | 7th DIMACS Challenge, `https://dimacs.rutgers.edu/archive/Challenges/Seventh/Instances/TORUS/` | `toruspm3-8-50.dat.gz`, `torusg3-8.dat.gz`, … |
| `instances/orlib/` | OR-Library, `https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/` | `bqp2500.gz` (optional; not used in the reported runs) |

MaxCut is mapped to a minimisation QUBO with `E(x) = −cut(x)` (`bench_io.py`), so
the tables report `−E` (cut value, higher is better).

Besides the original instances, `bench_io.py` defines seeded variants that keep
an instance's edge set and replace the coefficients:

| Suffix | Coefficients | Purpose |
|---|---|---|
| `rf` (e.g. `G11rf`) | every linear and quadratic QUBO coefficient `U(−100, 100)`, as in the King's benchmark | same topology with linear terms |
| `pm` (e.g. `G48pm`) | MaxCut with every edge weight `+1` or `−1` (probability 1/2) | separates instance size from weight type |
| `u` (e.g. `G32u`) | MaxCut with every edge weight `+1` | separates instance size from weight type |

## Pool modes

`run_bench.py --pool-mode` selects how the low-energy pool is built:

| Mode | Pool | Results |
|---|---|---|
| `budgeted` | 20 independent budgeted restarts (the pool of the King's and random-graph experiments) | `results/` |
| `hybrid` | 4 restarts are run first and their mean pairwise disagreement is measured; at or below 0.25 the remaining restarts run unchanged (bit-identical to `budgeted`), above it the remaining pool budget is spent on one search trajectory whose local optima form the pool | `results_hybrid/` |

In both modes the returned solution is the better of the conditioning result and
the best pool member (no extra sub-solver call). Each record stores both values
(`Sub_cond`, `Full`), the pool kind and the measured disagreement.

## Files

| File | Contents |
|---|---|
| `bench_io.py` | Loaders (G-set, DIMACS torus, OR-Library) and the seeded coefficient variants. |
| `run_bench.py` | Runs Sub, LNS, qbsolv, UNC; one NDJSON record per (instance, run), with per-stage wall-clock times. |
| `summarize_bench.py` | Mean values, win/tie/loss and mean gain against each baseline, pool kind, disagreement, and how often the pool best was returned. |
| `results/<instance>/results.ndjson` | Restart pool (`--pool-mode budgeted`). |
| `results_hybrid/<instance>/results.ndjson` | Hybrid pool (`--pool-mode hybrid`). |

## Commands

```bash
python summarize_bench.py --results-dir results_hybrid          # hybrid pool
python summarize_bench.py --results-dir results                 # restart pool
python summarize_bench.py --results-dir results_hybrid --raw    # conditioning result without the pool-best safeguard

python run_bench.py --instances G11 G12 G13 --runs 10 --subsolvers sa --pool-mode hybrid --results-dir results_hybrid
python run_bench.py --instances G11 --runs 1 --subsolvers sa    # quick check
```

Runs are resumable, and several processes can run in parallel on disjoint
`--instances` lists. Instance files are read-only inputs; `graph/` (the instances
converted to the solver's format) is generated on first use and not checked in.
