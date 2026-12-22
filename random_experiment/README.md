# Random-graph degree sweep (Table 2)

## Setting

Connected random graphs with `n = 1000` nodes and average degree
`d ∈ {2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30}`: a random spanning tree guarantees
connectivity, then random edges are added until the edge count reaches
`floor(d·n/2)`. Quadratic coefficients `U(−5, 5)`, linear `U(−1, 1)`. Per-call
budget `B = floor(0.15·n) = 150`. Ten seeded instances per degree (seeds 42–51),
SA sub-solver.

Methods: **Sub** (SepCond in the paper), **LNS** (RB-LNS in the paper) and **qbsolv** (both call-matched to Sub) and **UNC** (whole graph,
wall-clock-matched). Atobe et al. is excluded because its lattice cut is defined
only for grids. The mean separator fraction `sep/n` is recorded because the
advantage of decomposition is expected to track how small a separator the graph
admits.

## Files

| File | Contents |
|---|---|
| `run_random.py` | Runs Sub, LNS, qbsolv, UNC on the same instances; one NDJSON record per (instance, degree, sub-solver). |
| `summarize_random.py` | Win rate, mean improvement, paired Wilcoxon p, mean `sep/n` per degree. |
| `results_random_sa.ndjson` | The 110 records behind Table 2 (the connected-block LNS records are in `control_connected_block/`). |

`summarize_random.py` reports Sub as the better of the conditioning result and the
best pool member (both are stored in every record; no extra sub-solver call).
`--raw` shows the conditioning result alone. The two differ only at average degree
8 and above, where they change the size of the loss but no win count.

Table 2 of the paper is printed by `control_connected_block/make_tables.py`, which
compares every method with the connected-block LNS. `summarize_random.py` compares
Sub with the other methods; the paper quotes these numbers in the text.

## Commands

```bash
python summarize_random.py results_random_sa.ndjson --raw           # Sub against the other methods (conditioning result, as in the paper)
python run_random.py --subsolvers sa                                # full re-run
python run_random.py --degrees 2 --seeds 42 --subsolvers sa         # quick check
```

Per-seed folders are written under `results/`; the summarizer accepts a folder or
a single NDJSON file. Very dense graphs that trip the conditioning cost guard are
recorded with `ok=false` and skipped in the summary.
