# -*- coding: utf-8 -*-
"""
check_pool_probe.py - which pool would the hybrid method choose on existing instances?
=====================================================================================
pool_mode="hybrid" runs 4 restarts, measures their disagreement and keeps the
restart pool when it is <= 0.25 (then the run is bit-identical to pool_mode=
"budgeted").  This script replays only those 4 probe restarts, with the seeds the
recorded experiments used, and reports the disagreement.  If every instance of an
experiment stays at or below the threshold, its recorded results are also the
results of the hybrid method and need no rerun.

  --kings   : King's benchmark (run_kings.py settings; seeds 52..61, sides 25/35/50)
  --random  : random-graph degree sweep (random_experiment/graph/N1000K<d>S<seed>)

Usage:
    python check_pool_probe.py --kings --subsolvers sa
    python check_pool_probe.py --random
Output: pool_probe.ndjson (appended; resumable)
"""
import argparse
import contextlib
import io
import json
import os
import re
import warnings

warnings.filterwarnings("ignore")

import sys  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))  # shared decomposition modules
from calculateGraph import (collect_good_solutions_budgeted, pool_disagreement,  # noqa: E402
                            _make_piece_solver, _load_qubo_matrix)
import run_kings as rk  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "pool_probe.ndjson")
PROBE_RUNS = 4
THRESH = 0.25


def probe(Q, budget, seed, tabu):
    info = {}

    def hook(k, sols, _calls):
        if k == PROBE_RUNS:
            info["d"] = pool_disagreement([x for _, x in sols])
            return True
        return False

    sp = _make_piece_solver(True, rk.NUM_READS, tabu, [], base_seed=seed * 100000 + 10000)
    collect_good_solutions_budgeted(Q, budget=budget, solve_piece=sp,
                                    pool_runs=rk.POOL_RUNS, n_good=rk.N_GOOD, seed=seed,
                                    after_restart=hook)
    return float(info["d"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kings", action="store_true")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--sides", type=int, nargs="+", default=[25, 35, 50])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(52, 62)))
    ap.add_argument("--subsolvers", nargs="+", default=["sa"], choices=["sa", "tabu"])
    args = ap.parse_args()

    done = set()
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as f:
            done = {json.loads(l)["key"] for l in f if l.strip()}

    jobs = []   # (key, path, n, budget, seed, tabu)
    if args.kings:
        for inst_seed in args.seeds:
            for side in args.sides:
                for nm in args.subsolvers:
                    key = "kings:KP%dS%d:%s" % (side, inst_seed, nm)
                    if key in done:
                        continue
                    with contextlib.redirect_stdout(io.StringIO()):
                        name = rk.build_instance(side, inst_seed)
                    path = os.path.join(HERE, "graph", name, name + "_originGraph.txt")
                    jobs.append((key, path, side * side, rk.B, 1000 + inst_seed,
                                 nm == "tabu"))
    if args.random:
        gdir = os.path.join(os.path.dirname(HERE), "random_experiment", "graph")
        names = [d for d in os.listdir(gdir) if re.fullmatch(r"N1000K[0-9p]+S\d+", d)]
        names.sort(key=lambda s: (float(re.search(r"K([0-9p]+)S", s).group(1).replace("p", ".")),
                                  int(s.rsplit("S", 1)[1])))
        for name in names:
            for nm in args.subsolvers:
                key = "random:%s:%s" % (name, nm)
                if key in done:
                    continue
                path = os.path.join(gdir, name, name + "_originGraph.txt")
                jobs.append((key, path, 1000, 150, 1000 + int(name.rsplit("S", 1)[1]),
                             nm == "tabu"))

    for key, path, n, budget, seed, tabu in jobs:
        Q = _load_qubo_matrix(path, n)
        with contextlib.redirect_stdout(io.StringIO()):
            d = probe(Q, budget, seed, tabu)
        r = dict(key=key, n=n, seed=seed, subsolver="tabu" if tabu else "sa",
                 disagreement=d, kind="trajectory" if d > THRESH else "restart")
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        print("%-28s n=%-5d disagreement %.3f -> %s" % (key, n, d, r["kind"]), flush=True)


if __name__ == "__main__":
    main()
