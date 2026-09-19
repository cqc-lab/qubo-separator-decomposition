# King's-graph experiments (Table I and Table II)

## Setting

King's-graph QUBOs of side `L ∈ {25, 35, 50}` (625 / 1225 / 2500 variables) with
linear and quadratic coefficients i.i.d. `U(−100, 100)`; ten instances per size
(instance seeds 52–61, algorithm seed = 1000 + instance seed). Per-call budget
`B = 150`, pool of 20 budgeted LNS restarts keeping the 10 best, `r_max = 12` free
separator variables, `num_reads = 10` per sub-solver call.

| Method | Budget matching |
|---|---|
| **Sub** (proposed) | pool → multilevel separator → frequency fixing → conditioning |
| **LNS** | same block local search as the pool, restarted until it has used Sub's total call count (pool + conditioning) |
| **qbsolv** | impact-ordered sub-QUBO tiling, run until it has used Sub's call count |
| **Atobe** | reimplementation of Atobe et al. (MWSCAS 2024), run until it has used Sub's call count |
| **UNC** | the block's sub-solver on the whole graph (ignores `B`), re-run for Sub's wall-clock time |

Each configuration is run under two sub-solvers, `SimulatedAnnealingSampler` (sa)
and `TabuSampler` (tabu).

## Files

| File | Contents |
|---|---|
| `run_kings.py` | Runs Sub, LNS, UNC, Atobe, qbsolv on the same instances; one NDJSON record per (instance, size, sub-solver). |
| `summarize_kings.py` | Win rates, mean improvement, paired Wilcoxon p; reproduces Table I. |
| `results_atobefixed.ndjson` | The 60 records behind Table I. |
| `run_ablation.py` | Re-runs only Sub with `r_max ∈ {0, 4, 8, 12}` (SA), same seeds; `r_max = 12` reproduces Table I's Sub exactly. |
| `summarize_ablation.py` | Mean energy and calls per `r_max`; reproduces Table II. |
| `results_ablation.ndjson` | The 120 records behind Table II. |

## Commands

```bash
python summarize_kings.py results_atobefixed.ndjson                      # Table I
python summarize_ablation.py results_ablation.ndjson results_atobefixed.ndjson   # Table II

python run_kings.py --seeds 52 53 54 55 56 57 58 59 60 61               # full re-run (both sub-solvers)
python run_kings.py --sides 25 --seeds 52 --subsolvers sa               # quick check (~1 min)
python run_ablation.py                                                  # full ablation (SA)
python run_ablation.py --seeds 52 53 --resume                           # one process per seed group; --resume skips finished combos
```

`run_kings.py` and `run_ablation.py` write per-seed folders under `results/` and
`results_ablation/`; the summarizers accept either a folder or a single NDJSON
file. To parallelize across machines give each machine a disjoint `--seeds` list
and concatenate the per-seed files afterwards.
