# Connected-block LNS (Tables 1–4 and S4 Table)

Connected-block LNS (**CB-LNS** in the paper, `CB` in the records) respects the per-call
budget and uses no separator, pool or vote. It keeps a single trajectory: from a random
assignment it repeatedly picks a uniformly random start vertex, grows a block of at most
`B = 150` variables by breadth-first search (random neighbour order), re-optimizes the
block with the rest clamped, and accepts the update only if it lowers the energy. It
differs from the random-block LNS in two respects: its blocks are connected, and it never
restarts (blocks are drawn one at a time rather than in partition passes).

It uses the SA sub-solver with 10 reads per call and, on every instance and run, exactly
the call count that Sub (SepCond in the paper) used there:

| Instances | Call counts taken from | Runs |
|---|---|---|
| King's graphs (30) | `kings_experiment/results_atobefixed.ndjson`, SA records, seeds 52–61 | 1 per instance |
| Random graphs (110) | `random_experiment/results_random_sa.ndjson` | 1 per instance |
| Public benchmarks and variants (34) | `benchmark_experiment/results/<instance>/results.ndjson` (restart pool, SA) | every stored run: 10 per instance, 5 for `G14rf` and `G51rf` |

CB-LNS was added after the other methods had been run, first on the King's graphs and then
on the random graphs and benchmarks. It was run once per instance and run with this one
configuration and was not tuned; the grouping of the benchmark instances into families was
fixed before the benchmark runs. All of its results are in the files below.

## Files

| File | Contents |
|---|---|
| `ctrl_bfs_lns.py` | CB-LNS on the King's graphs. |
| `ctrl_bfs_lns_ext.py` | CB-LNS on the random graphs and the public benchmarks (same algorithm). |
| `instance_files.py` | Locates the instance files of the random graphs and benchmarks, and generates them if they do not exist yet. |
| `results_connected_block.ndjson` | King's graphs: 30 records (`CB` = CB-LNS energy; Sub, LNS, qbsolv, Atobe, UNC copied from the King's records). |
| `results_ext_random.ndjson` | Random graphs: 110 records (`CB`; Sub, LNS, qbsolv, UNC copied from the random-graph records; `Full` = best pool solution of Sub). |
| `results_ext_bench.ndjson` | Benchmarks: 330 records, one per instance and run (`CB`; `Sub` = raw conditioning result; LNS, qbsolv, UNC copied from the benchmark records). Energies are `−cut`. |
| `run_*.log` | Console output of the runs that produced the records (the random-graph and benchmark runs were split into two shards). |
| `make_tables.py` | Prints Tables 1–3 and the rows of S4 Table from the records: means, relative differences to CB-LNS, W/D/L of CB-LNS against each method (differences below 1e-6 count as draws) and two-sided exact Wilcoxon signed-rank p-values on the non-draw pairs. It also prints the comparison with the exploratory pool variant of Sub quoted in the text. |
| `block_stats.py`, `block_stats.json` | Table 4: internal coupling fraction of breadth-first and random blocks (sum of in-block degrees over sum of degrees, 100 blocks per graph, fixed seed). Needs no solver. |

## Commands

Run from the repository root.

```bash
python control_connected_block/make_tables.py                 # Tables 1-3, S4 Table from the stored records
python control_connected_block/block_stats.py                 # Table 4 (rewrites block_stats.json)

# re-run CB-LNS
mkdir tmp && cd tmp
python ../control_connected_block/ctrl_bfs_lns.py .. 25,35,50                       # King's graphs (writes ctrl_bfs_lns_f1.0.ndjson here)
python ../control_connected_block/ctrl_bfs_lns_ext.py random random.ndjson          # random graphs
python ../control_connected_block/ctrl_bfs_lns_ext.py bench bench.ndjson            # benchmarks
python ../control_connected_block/ctrl_bfs_lns_ext.py random random.ndjson --only N1000K2S42   # quick check (under a minute)
```

`ctrl_bfs_lns_ext.py` skips records already in its output file, and `--shard I N` runs
every N-th instance, so several processes can share the work. The random graphs are
regenerated from their seeds; `block_stats.py` and the benchmark mode need the downloaded
benchmark files (see `benchmark_experiment/README.md`).

A re-run with the software versions listed in the top-level README reproduces the stored
energies.
