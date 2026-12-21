# -*- coding: utf-8 -*-
"""
run_ablation.py - ablation of the enumeration step (free separator variables r_max)
=================================================================================
Runs ONLY the proposed method (Sub) on the Table I instances (seeds 52..61,
sides 25/35/50) while sweeping max_free (= r_max, the number of separator
variables left free and enumerated as 2^r). Pool collection and the separator
are seeded identically across r, so the sweep isolates the enumeration step:
  r_max = 0  -> every separator variable is frequency-fixed, pieces solved once
  r_max = 12 -> the paper setting (must reproduce Table I's Sub exactly)

Instances must already exist in graph/ (they are written by run_kings.py); this
script never touches graph/GraphList.json, so seeds can run in parallel processes.

    python run_ablation.py --seeds 52 53          # one process per seed group
    python summarize_ablation.py results_ablation
"""
import argparse
import contextlib
import io
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")
import sys  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))  # shared decomposition modules
import calculateGraph as cg  # noqa: E402
from calculateGraph import calculate  # noqa: E402
from run_kings import B, NUM_READS, POOL_RUNS, N_GOOD  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
import generateGraph as _gg  # noqa: E402
cg.GRAPH_DIR = _gg.GRAPH_DIR = os.path.join(HERE, "graph")  # instances are written next to this script


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sides", type=int, nargs="+", default=[25, 35, 50])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(52, 62)))
    ap.add_argument("--subsolvers", nargs="+", default=["sa"], choices=["tabu", "sa"])
    ap.add_argument("--max-free", type=int, nargs="+", default=[0, 4, 8, 12])
    ap.add_argument("--results-dir", default="results_ablation")
    ap.add_argument("--resume", action="store_true",
                    help="skip (side, subsolver, max_free) combos already in ablation.ndjson")
    args = ap.parse_args()

    for inst_seed in args.seeds:
        seed_dir = os.path.join(HERE, args.results_dir, "seed_%d" % inst_seed)
        os.makedirs(seed_dir, exist_ok=True)
        out_file = os.path.join(seed_dir, "ablation.ndjson")
        cg.TESTRESULT_PATH = os.path.join(seed_dir, "Testresult.json")
        done = set()
        if args.resume and os.path.exists(out_file):
            with open(out_file, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        done.add((r["side"], r["subsolver"], r["max_free"]))
        for n_side in args.sides:
            name = "KP%dS%d" % (n_side, inst_seed)
            assert os.path.isdir(os.path.join(HERE, "graph", name)), "missing instance " + name
            for nm in args.subsolvers:
                tabu = (nm == "tabu")
                for mf in args.max_free:
                    if (n_side, nm, mf) in done:
                        continue
                    t0 = time.perf_counter()
                    with contextlib.redirect_stdout(io.StringIO()):
                        st = calculate(name, usingSimulator=True, num_reads=NUM_READS,
                                       tabu=tabu, max_block_size=B, pool_runs=POOL_RUNS,
                                       n_good=N_GOOD, max_free=mf, max_calls=200000,
                                       force_fix=False, pool_mode="budgeted",
                                       pool_budget=B, lns_baseline=False,
                                       unconstrained_baseline=False,
                                       seed=1000 + inst_seed,
                                       pool_best_safeguard=False)
                    rec = dict(inst_seed=inst_seed, n=n_side * n_side, side=n_side,
                               subsolver=nm, max_free=mf,
                               Sub=st["sub_energy"], Full=st["f_full"],
                               sub_calls=st.get("sub_calls_total"),
                               cond_calls=st.get("piece_solves"),
                               pool_calls=st.get("pool_calls"),
                               s=st.get("s"), s_fixed=st.get("s_fixed"),
                               s_free=st.get("s_free"),
                               algo_seed=1000 + inst_seed,
                               wall=round(time.perf_counter() - t0, 2))
                    with open(out_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    print("inst%d %dx%d %s r_max=%-2d | Sub=%.1f Full=%.1f calls=%s "
                          "(cond %s) s=%s free=%s  %.0fs"
                          % (inst_seed, n_side, n_side, nm, mf, rec["Sub"], rec["Full"],
                             rec["sub_calls"], rec["cond_calls"], rec["s"],
                             rec["s_free"], rec["wall"]), flush=True)


if __name__ == "__main__":
    main()
