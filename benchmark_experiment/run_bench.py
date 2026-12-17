# -*- coding: utf-8 -*-
"""
run_bench.py - head-to-head on public benchmark instances
=========================================================
Runs Sub, LNS, qbsolv and UNC on fixed public instances (G-set MaxCut, DIMACS
3D-torus Ising, Beasley bqp), with exactly the settings of the King's and
random-graph experiments (B = 150, 20 pool restarts, keep 10, r_max = 12,
10 reads per sub-solver call). Atobe is excluded: its cut needs a King's grid.

The instances are fixed, so repetitions differ only in the algorithm seed
(1000 + run index). One NDJSON record per (instance, run, sub-solver), with the
per-stage wall-clock times.

Usage:
    python -I run_bench.py --instances G11 G12 G13 --runs 10 --subsolvers sa
Output: results/<instance>/results.ndjson (resumable; safe to run several
        processes in parallel on disjoint --instances lists).
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "core"))  # shared decomposition modules

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402

import bench_io  # noqa: E402
import calculateGraph as cg  # noqa: E402
import generateGraph as gg  # noqa: E402
from calculateGraph import calculate, _make_piece_solver, _load_qubo_matrix  # noqa: E402
import atobe_qbsolv as aq  # noqa: E402

GRAPH_DIR = os.path.join(HERE, "graph")
cg.GRAPH_DIR = gg.GRAPH_DIR = GRAPH_DIR

B = 150
NUM_READS = 10
POOL_RUNS = 20
N_GOOD = 10
MAX_FREE = 12

TIME_KEYS = ("t_pool_wall", "t_sep_wall", "t_probe_wall", "t_cond_wall",
             "t_sub_wall", "t_lns_wall", "t_unc")
CALL_KEYS = ("pool_calls", "sub_calls_total", "lns_calls", "unc_calls")


def materialise(name, thunk):
    """Write the instance in the solver's graph/<name>/ layout (once)."""
    folder = os.path.join(GRAPH_DIR, name)
    qpath = os.path.join(folder, "%s_originGraph.txt" % name)
    gpath = os.path.join(folder, "%s_groundTruth.json" % name)
    if os.path.exists(qpath) and os.path.exists(gpath):
        with open(gpath, encoding="utf-8") as f:
            data = json.load(f)
        return data["n_nodes"], data["params"]
    Q, meta = thunk()
    os.makedirs(folder, exist_ok=True)
    n = Q.shape[0]
    iu, ju = np.nonzero(np.triu(Q, 1))
    with open(qpath, "w") as f:
        for i, j in zip(iu, ju):
            f.write("%.17g %d %d\n" % (Q[i, j], i, j))
        for i in range(n):
            if Q[i, i] != 0.0:
                f.write("%.17g %d %d\n" % (Q[i, i], i, i))
    params = dict(kind=meta["kind"], n_nodes=n, m=meta["m"], sign=meta["sign"],
                  source=name)
    with open(gpath, "w", encoding="utf-8") as f:
        json.dump(dict(n_nodes=n, n_edges=meta["m"], boundary_vars=[], clusters={},
                       tree_edges=[], params=params), f)
    return n, params


def zero_field(Q):
    """True if the Ising form of the QUBO has no linear term (spin-flip symmetric)."""
    S = np.triu(Q, 1)
    S = S + S.T
    h = np.diag(Q) / 2.0 + S.sum(axis=1) / 4.0
    return bool(np.abs(h).max() < 1e-9)


def run_one(name, n, run, tabu, pool_mode="budgeted"):
    algo_seed = 1000 + run
    rec = dict(name=name, n=n, run=run, algo_seed=algo_seed,
               subsolver=("tabu" if tabu else "sa"), B=B, pool_mode=pool_mode)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            stats = calculate(name, usingSimulator=True, num_reads=NUM_READS, tabu=tabu,
                              max_block_size=B, pool_runs=POOL_RUNS, n_good=N_GOOD,
                              max_free=MAX_FREE, max_calls=500000, force_fix=False,
                              pool_mode=pool_mode, pool_budget=B,
                              lns_baseline=True, unconstrained_baseline=True,
                              seed=algo_seed)
            tc = stats["sub_calls_total"]
            Q = _load_qubo_matrix(
                os.path.join(GRAPH_DIR, name, "%s_originGraph.txt" % name), n)
            sp = _make_piece_solver(True, NUM_READS, tabu, [],
                                    base_seed=algo_seed * 100000 + 80000)
            t0 = time.perf_counter()
            e_qb, _ = aq.qbsolv_solve(Q, B, sp, tc, seed=algo_seed)
            t_qb = time.perf_counter() - t0
        rec.update(Sub=stats["sub_energy"], Full=stats["f_full"], LNS=stats["E_lns"],
                   UNC=stats["E_unc"], qbsolv=e_qb, sep=stats.get("s"),
                   sub_calls=tc, t_qbsolv_wall=t_qb, ok=True,
                   Sub_cond=stats["sub_energy_cond"],
                   safeguard_used=bool(stats["safeguard_used"]),
                   pool_kind=stats["pool_kind"],
                   pool_disagreement=stats["pool_disagreement"],
                   tie_rule=stats["tie_rule"], zero_field=zero_field(Q))
        for k in TIME_KEYS + CALL_KEYS:
            v = stats.get(k)
            rec[k] = float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v
    except Exception as e:
        rec.update(ok=False, error=("%s: %s" % (type(e).__name__, e))[:300])
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", nargs="+", required=True)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--subsolvers", nargs="+", default=["sa"], choices=["sa", "tabu"])
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--max-n", type=int, default=5000)
    ap.add_argument("--pool-mode", default="budgeted", choices=["budgeted", "hybrid"],
                    help="budgeted = restart pool (paper v1); hybrid = restart pool with "
                         "an agreement probe, trajectory pool when restarts disagree")
    args = ap.parse_args()

    cat = {name: (thunk, n) for name, thunk, _, n in bench_io.catalogue(args.max_n)}
    for name in args.instances:
        thunk, n = cat[name]
        materialise(name, thunk)
        out_dir = os.path.join(HERE, args.results_dir, name)
        os.makedirs(out_dir, exist_ok=True)
        out_file = os.path.join(out_dir, "results.ndjson")
        cg.TESTRESULT_PATH = os.path.join(out_dir, "Testresult.json")
        done = set()
        if os.path.exists(out_file):
            with open(out_file, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        done.add((r["run"], r["subsolver"]))
        for nm in args.subsolvers:
            for run in range(args.runs):
                if (run, nm) in done:
                    continue
                rec = run_one(name, n, run, nm == "tabu", args.pool_mode)
                with open(out_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                if not rec["ok"]:
                    print("%s run%d %s | FAILED: %s" % (name, run, nm, rec["error"]),
                          flush=True)
                    continue
                print("%-14s run%d %-4s | Sub=%.0f LNS=%.0f qbsolv=%.0f UNC=%.0f "
                      "Full=%.0f | sep=%s calls=%d | %.0fs | pool=%s%s%s"
                      % (name, run, nm, -rec["Sub"], -rec["LNS"], -rec["qbsolv"],
                         -rec["UNC"], -rec["Full"], rec["sep"], rec["sub_calls"],
                         rec["t_sub_wall"], rec["pool_kind"],
                         "" if rec["pool_disagreement"] is None
                         else " (disagreement %.2f)" % rec["pool_disagreement"],
                         " SAFEGUARD" if rec["safeguard_used"] else ""), flush=True)


if __name__ == "__main__":
    main()
