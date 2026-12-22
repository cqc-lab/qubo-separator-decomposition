# King's-graph experiments (Table 1 and S1, S5, S6 Tables)

## Setting

King's-graph QUBOs of side `L ∈ {25, 35, 50}` (625 / 1225 / 2500 variables) with
linear and quadratic coefficients i.i.d. `U(−100, 100)`; ten instances per size
(instance seeds 52–61, algorithm seed = 1000 + instance seed). Per-call budget
`B = 150`, pool of 20 budgeted LNS restarts keeping the 10 best, `r_max = 12` free
separator variables, `num_reads = 10` per sub-solver call.

| Method | Budget matching |
|---|---|
| **Sub** (SepCond in the paper) | pool → multilevel separator → frequency fixing → conditioning |
| **LNS** (RB-LNS in the paper) | same block local search as the pool, restarted until it has used Sub's total call count (pool + conditioning) |
| **qbsolv** | impact-ordered sub-QUBO tiling, run until it has used Sub's call count |
| **Atobe** | reimplementation of Atobe et al. (MWSCAS 2024), run until it has used Sub's call count |
| **UNC** | the block's sub-solver on the whole graph (ignores `B`), re-run for Sub's wall-clock time |

Each configuration is run under two sub-solvers, `SimulatedAnnealingSampler` (sa)
and `TabuSampler` (tabu).

## Files

| File | Contents |
|---|---|
| `run_kings.py` | Runs Sub, LNS, UNC, Atobe, qbsolv on the same instances; one NDJSON record per (instance, size, sub-solver). |
| `summarize_kings.py` | Win rates, mean improvement, paired Wilcoxon p; the SA rows are the columns of Table 1 other than CB-LNS, the Tabu rows are S1 Table. |
| `results_atobefixed.ndjson` | The 60 records behind Table 1 and S1 Table. |
| `run_ablation.py` | Re-runs only Sub with `r_max ∈ {0, 4, 8, 12}` (SA), same seeds; `r_max = 12` reproduces Table 1's Sub exactly. |
| `summarize_ablation.py` | Mean energy and calls per `r_max`; first part of S5 Table. |
| `results_ablation.ndjson` | The 120 records behind the first part of S5 Table. |

## Commands

```bash
python summarize_kings.py results_atobefixed.ndjson                      # Table 1 (without CB-LNS), S1 Table
python summarize_ablation.py results_ablation.ndjson results_atobefixed.ndjson   # S5 Table

python run_kings.py --seeds 52 53 54 55 56 57 58 59 60 61               # full re-run (both sub-solvers)
python run_kings.py --sides 25 --seeds 52 --subsolvers sa               # quick check (~1 min)
python run_ablation.py                                                  # full ablation (SA)
python run_ablation.py --seeds 52 53 --resume                           # one process per seed group; --resume skips finished combos
```

`run_kings.py` and `run_ablation.py` write per-seed folders under `results/` and
`results_ablation/`; the summarizers accept either a folder or a single NDJSON
file. To parallelize across machines give each machine a disjoint `--seeds` list
and concatenate the per-seed files afterwards.

## Additional experiments on the same instances

All use the instances, seeds and settings above (seeds 52–61).

| File | Contents |
|---|---|
| `run_timing.py`, `summarize_timing.py`, `results_timing/` | S6 Table, second part. Per-stage wall-clock breakdown (pool, separator, conditioning; baselines call-matched). `results_timing/CLEAN_BOUNDARY.txt` states which records were measured on an idle machine; the summary uses only those by default (`--all` for every record). |
| `run_timematched.py`, `summarize_timematched.py`, `results_timematched/` | S6 Table, first part. Wall-clock control (SA): LNS, qbsolv and Atobe are rerun with 1.5× the calls Sub used, which exceeds every measured Sub/baseline wall-clock ratio. `--factor 1.0` reproduces the call-matched energies exactly. |
| `run_fixrule.py`, `summarize_fixrule.py`, `results_fixrule/` | S5 Table, second part. Fixing-rule ablation (SA): the paper rule (most confident variables, majority value) against random choice, least-confident choice, and best-pool-solution values, on the same pool and separator. |
| `check_pool_probe.py`, `pool_probe.ndjson` | Replays only the 4 probe restarts of the hybrid pool (see `benchmark_experiment/README.md`) on the King's instances (SA and Tabu) and the random-graph instances, and records their disagreement. Every instance stays below the 0.25 threshold, so the hybrid pool reduces to the restart pool on these experiments and the stored records are unchanged. |

```bash
python summarize_timing.py                       # per-stage timing table (clean records)
python summarize_timematched.py                  # win/tie/loss against baselines with 1.5x calls
python summarize_fixrule.py                      # fixing-rule ablation
python check_pool_probe.py --kings --subsolvers sa tabu
python check_pool_probe.py --random              # needs ../random_experiment/graph (written by run_random.py)
```

`run_timing.py` must run alone on an otherwise idle machine. The stored timings
were measured on an Intel Core i5-8500 (6 cores, 16 GB RAM, Windows 10).
