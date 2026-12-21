# Connected-block LNS control (Table 3)

A budget-respecting control without separator, pool or vote. It differs from the
random-block LNS baseline in two respects: its blocks are connected, and it never restarts
(blocks are drawn one at a time rather than in partition passes). It keeps a single
trajectory: from a random assignment it repeatedly
picks a uniformly random start vertex, grows a block of at most `B = 150` variables by
breadth-first search (random neighbour order), re-optimizes the block with the rest
clamped, and accepts the update if it lowers the energy. It uses the same sub-solver as
Sub (SA, 10 reads per call) and exactly Sub's stored call count on each King's instance
(`kings_experiment/results_atobefixed.ndjson`, SA records, seeds 52–61).

The control was added after the main experiments as a check of what the comparison with
the connectivity-agnostic baselines supports. It was run once per instance with this one
configuration and was not tuned.

## Files

| File | Contents |
|---|---|
| `ctrl_bfs_lns.py` | The control. |
| `summarize_control.py` | Prints Table 3 from the records (exact one-sided Wilcoxon test on the non-draw pairs; differences below 1e-6 count as draws). |
| `results_connected_block.ndjson` | The 30 records used in the paper (one per instance; `CB` = control energy; Sub, LNS, qbsolv, Atobe, UNC copied from the King's records). |
| `run_*.log` | Console output of the runs that produced the records. |

## Commands

```bash
python control_connected_block/summarize_control.py          # Table 3 from the stored records

mkdir tmp && cd tmp                                           # re-run (writes ctrl_bfs_lns_f1.0.ndjson here)
python ../control_connected_block/ctrl_bfs_lns.py .. 25,35,50
```

A re-run with the software versions listed in the top-level README reproduces the stored
energies.
