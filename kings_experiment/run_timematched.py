# -*- coding: utf-8 -*-
"""
run_timematched.py - baselines with a larger call budget (wall-clock control)
============================================================================
With a cheap sub-solver (SA) the separator search is a visible part of Sub's
wall-clock time, so call-matched baselines finish earlier than Sub (measured
ratio Sub/baseline up to 1.45 at 2500 variables, results_timing/).  This script
reruns LNS, qbsolv and Atobe with FACTOR x the calls Sub used (default 1.5,
above every measured ratio), so the baselines get at least Sub's wall-clock.

Sub itself is not rerun: its energy and call count are read from
results_timing/seed_<seed>/timing.ndjson (same instances, seeds and settings).
The baselines use the same seeds as in calculate()/run_timing.py, so
--factor 1.0 reproduces the recorded call-matched energies exactly.

Usage:
    python run_timematched.py                      # sides 25/35/50, seeds 52..61, sa
    python run_timematched.py --factor 1.0 --sides 25 --seeds 52   # reproduction check
Output: results_timematched/seed_<seed>/tm.ndjson
"""
import argparse
import contextlib
import io
import json
import math
import os
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402,F401

import sys  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))  # shared decomposition modules
from calculateGraph import (_make_piece_solver, _load_qubo_matrix,  # noqa: E402
                            collect_good_solutions_budgeted)
import atobe_qbsolv as aq  # noqa: E402
import run_kings as rk  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def load_timing(seed):
    out = {}
    p = os.path.join(HERE, "results_timing", "seed_%d" % seed, "timing.ndjson")
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[(r["side"], r["subsolver"])] = r
    return out


def run_one(n_side, inst_seed, tabu, ref, factor):
    n = n_side * n_side
    algo_seed = 1000 + inst_seed
    calls = int(math.ceil(factor * ref["sub_calls_total"]))
    with contextlib.redirect_stdout(io.StringIO()):
        name = rk.build_instance(n_side, inst_seed)
        Q = _load_qubo_matrix(
            os.path.join(HERE, "graph", name, "%s_originGraph.txt" % name), n)

        # LNS: same seeds as calculate() (sampler stage 4, restart seed = seed + 1)
        sp_l = _make_piece_solver(True, rk.NUM_READS, tabu, [],
                                  base_seed=algo_seed * 100000 + 40000)
        t0 = time.perf_counter()
        _xs, lns_es, _t, _nm, lns_calls = collect_good_solutions_budgeted(
            Q, budget=rk.B, solve_piece=sp_l, pool_runs=10 ** 6, n_good=1,
            sweeps=10 ** 6, seed=algo_seed + 1, max_calls=calls)
        t_lns = time.perf_counter() - t0

        sp_a = _make_piece_solver(True, rk.NUM_READS, tabu, [],
                                  base_seed=algo_seed * 100000 + 70000)
        t0 = time.perf_counter()
        e_atobe, _ = aq.atobe_solve(Q, n_side, rk.B, sp_a, calls, seed=algo_seed)
        t_atobe = time.perf_counter() - t0

        sp_q = _make_piece_solver(True, rk.NUM_READS, tabu, [],
                                  base_seed=algo_seed * 100000 + 80000)
        t0 = time.perf_counter()
        e_qb, _ = aq.qbsolv_solve(Q, rk.B, sp_q, calls, seed=algo_seed)
        t_qb = time.perf_counter() - t0

    return dict(inst_seed=inst_seed, n=n, side=n_side,
                subsolver=("tabu" if tabu else "sa"), algo_seed=algo_seed,
                factor=factor, sub_calls=int(ref["sub_calls_total"]),
                baseline_calls=calls, lns_calls=int(lns_calls),
                Sub=ref["Sub"], UNC=ref["UNC"],
                LNS_cm=ref["LNS"], qbsolv_cm=ref["qbsolv"], Atobe_cm=ref["Atobe"],
                LNS=lns_es[0], qbsolv=e_qb, Atobe=e_atobe,
                t_sub_wall_ref=ref["t_sub_wall"], t_lns_wall_ref=ref["t_lns_wall"],
                t_qbsolv_wall_ref=ref["t_qbsolv_wall"],
                t_atobe_wall_ref=ref["t_atobe_wall"],
                t_lns_wall=t_lns, t_qbsolv_wall=t_qb, t_atobe_wall=t_atobe)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sides", type=int, nargs="+", default=[25, 35, 50])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(52, 62)))
    ap.add_argument("--subsolvers", nargs="+", default=["sa"], choices=["tabu", "sa"])
    ap.add_argument("--factor", type=float, default=1.5)
    ap.add_argument("--results-dir", default="results_timematched")
    args = ap.parse_args()

    for inst_seed in args.seeds:
        timing = load_timing(inst_seed)
        seed_dir = os.path.join(HERE, args.results_dir, "seed_%d" % inst_seed)
        os.makedirs(seed_dir, exist_ok=True)
        out_file = os.path.join(seed_dir, "tm.ndjson")
        done = set()
        if os.path.exists(out_file):
            with open(out_file, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        done.add((r["side"], r["subsolver"], r["factor"]))
        for n_side in args.sides:
            for nm in args.subsolvers:
                if (n_side, nm, args.factor) in done:
                    continue
                ref = timing[(n_side, nm)]
                rec = run_one(n_side, inst_seed, nm == "tabu", ref, args.factor)
                with open(out_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print("inst%d %dx%d %-4s x%.2f calls %d->%d | Sub=%.1f | "
                      "LNS %.1f (cm %.1f) qbsolv %.1f (cm %.1f) Atobe %.1f (cm %.1f)"
                      % (inst_seed, n_side, n_side, nm, args.factor,
                         rec["sub_calls"], rec["baseline_calls"], rec["Sub"],
                         rec["LNS"], rec["LNS_cm"], rec["qbsolv"], rec["qbsolv_cm"],
                         rec["Atobe"], rec["Atobe_cm"]), flush=True)


if __name__ == "__main__":
    main()
