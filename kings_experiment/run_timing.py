# -*- coding: utf-8 -*-
"""
run_timing.py - per-stage wall-clock breakdown on the King's benchmark
======================================================================
Same instances, seeds and settings as run_kings.py, but records where the time
goes instead of only the final energies:

  Sub    : pool / separator / probe / conditioning wall-clock, and the part of
           each stage spent inside the sub-solver (sampler time)
  LNS    : wall-clock and sampler time (call-matched to Sub)
  UNC    : wall-clock budget it was given (= Sub's wall-clock) and calls used
  Atobe  : wall-clock (call-matched)
  qbsolv : wall-clock (call-matched)

Run it alone on an otherwise idle machine; one process, no parallel jobs.

Usage:
    python run_timing.py                              # 25/35/50, seeds 52..61, sa+tabu
    python run_timing.py --sides 25 --seeds 52 --subsolvers sa
Output: results_timing/seed_<seed>/timing.ndjson (one record per run).
"""
import argparse
import contextlib
import io
import json
import os
import platform
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402

import sys  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))  # shared decomposition modules
import calculateGraph as cg  # noqa: E402
from calculateGraph import calculate, _make_piece_solver, _load_qubo_matrix  # noqa: E402
import atobe_qbsolv as aq  # noqa: E402
import run_kings as rk  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

TIME_KEYS = ("t_pool_wall", "t_sep_wall", "t_probe_wall", "t_cond_wall",
             "t_sub_wall", "t_lns_wall", "t_unc",
             "sampler_time_pool", "sampler_time_probe", "sampler_time_cond",
             "sampler_time_sub", "sampler_time_lns", "sampler_time_unc")
CALL_KEYS = ("pool_calls", "probe_calls", "sub_calls_total", "lns_calls", "unc_calls")


def run_one(n_side, inst_seed, tabu):
    n = n_side * n_side
    algo_seed = 1000 + inst_seed
    with contextlib.redirect_stdout(io.StringIO()):
        name = rk.build_instance(n_side, inst_seed)
        stats = calculate(name, usingSimulator=True, num_reads=rk.NUM_READS, tabu=tabu,
                          max_block_size=rk.B, pool_runs=rk.POOL_RUNS, n_good=rk.N_GOOD,
                          max_free=rk.MAX_FREE, max_calls=200000, force_fix=False,
                          pool_mode="budgeted", pool_budget=rk.B,
                          lns_baseline=True, unconstrained_baseline=True,
                          seed=algo_seed,
                          pool_best_safeguard=False)
        target_calls = stats["sub_calls_total"]
        Q = _load_qubo_matrix(
            os.path.join(HERE, "graph", name, "%s_originGraph.txt" % name), n)

        sp_a = _make_piece_solver(True, rk.NUM_READS, tabu, [],
                                  base_seed=algo_seed * 100000 + 70000)
        t0 = time.perf_counter()
        e_atobe, _ = aq.atobe_solve(Q, n_side, rk.B, sp_a, target_calls, seed=algo_seed)
        t_atobe = time.perf_counter() - t0

        sp_q = _make_piece_solver(True, rk.NUM_READS, tabu, [],
                                  base_seed=algo_seed * 100000 + 80000)
        t0 = time.perf_counter()
        e_qb, _ = aq.qbsolv_solve(Q, rk.B, sp_q, target_calls, seed=algo_seed)
        t_qb = time.perf_counter() - t0

    rec = dict(inst_seed=inst_seed, n=n, side=n_side,
               subsolver=("tabu" if tabu else "sa"), algo_seed=algo_seed,
               Sub=stats["sub_energy"], Full=stats["f_full"], LNS=stats["E_lns"],
               UNC=stats["E_unc"], Atobe=e_atobe, qbsolv=e_qb,
               t_atobe_wall=t_atobe, t_qbsolv_wall=t_qb)
    for k in TIME_KEYS + CALL_KEYS:
        v = stats.get(k)
        rec[k] = (float(v) if isinstance(v, (int, float, np.floating, np.integer))
                  else v)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sides", type=int, nargs="+", default=[25, 35, 50])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(52, 62)))
    ap.add_argument("--subsolvers", nargs="+", default=["sa", "tabu"],
                    choices=["tabu", "sa"])
    ap.add_argument("--results-dir", default="results_timing")
    args = ap.parse_args()

    print("host: %s | python %s | numpy %s | cpus %s"
          % (platform.processor(), platform.python_version(), np.__version__,
             os.cpu_count()), flush=True)
    for inst_seed in args.seeds:
        seed_dir = os.path.join(HERE, args.results_dir, "seed_%d" % inst_seed)
        os.makedirs(seed_dir, exist_ok=True)
        out_file = os.path.join(seed_dir, "timing.ndjson")
        cg.TESTRESULT_PATH = os.path.join(seed_dir, "Testresult.json")
        done = set()
        if os.path.exists(out_file):
            with open(out_file, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        done.add((r["side"], r["subsolver"]))
        for n_side in args.sides:
            for nm in args.subsolvers:
                if (n_side, nm) in done:
                    continue
                t0 = time.perf_counter()
                rec = run_one(n_side, inst_seed, nm == "tabu")
                rec["t_total_run"] = time.perf_counter() - t0
                with open(out_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print("inst%d %dx%d %-4s | Sub=%.1f calls=%d | pool %.1fs sep %.2fs "
                      "probe %.2fs cond %.1fs = %.1fs | LNS %.1fs UNC %.1fs "
                      "Atobe %.1fs qbsolv %.1fs"
                      % (inst_seed, n_side, n_side, nm, rec["Sub"],
                         rec["sub_calls_total"], rec["t_pool_wall"], rec["t_sep_wall"],
                         rec["t_probe_wall"], rec["t_cond_wall"], rec["t_sub_wall"],
                         rec["t_lns_wall"], rec["t_unc"] or 0.0,
                         rec["t_atobe_wall"], rec["t_qbsolv_wall"]), flush=True)


if __name__ == "__main__":
    main()
