# -*- coding: utf-8 -*-
"""
run_random.py - random-graph head-to-head (Sub vs LNS, qbsolv, UNC)
===================================================================
Sweeps the average degree at fixed n and block ratio, over several instances per
degree, to map where the proposed method's advantage holds. Reproducible (seeded),
Tabu + SA subsolvers, one NDJSON record per (instance, degree, subsolver).

- Sub / LNS / UNC / Full : the core solver calculate() (call-matched LNS,
                           wall-clock-matched UNC), budget = round(n * ratio).
- qbsolv                 : call-matched to Sub.
- Atobe is EXCLUDED: its King's-grid quadrant cut does not apply to general graphs.
- The separator size (`sep`) is recorded, since the method's advantage is expected
  to track how small a separator the graph admits (sparse -> small -> Sub wins).

Usage:
    python run_random.py                          # n=1000, ratio=0.15, deg 2..30, 10 inst, tabu+sa
    python run_random.py --degrees 2 4 8 16 30 --seeds 42 43
    python summarize_random.py                    # aggregate results/ by degree
Parallel: give each machine/window a disjoint --seeds list (results are per-seed).
"""
import argparse
import contextlib
import io
import json
import os
import warnings

warnings.filterwarnings("ignore")
import networkx as nx  # noqa: E402

import sys  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))  # shared decomposition modules
import calculateGraph as cg  # noqa: E402
from calculateGraph import calculate, _make_piece_solver, _load_qubo_matrix  # noqa: E402
from generateRandomGraph_v2 import build_random_instance, graph_name  # noqa: E402
from generateGraph import save_instance  # noqa: E402
import atobe_qbsolv as aq  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
import generateGraph as _gg  # noqa: E402
cg.GRAPH_DIR = _gg.GRAPH_DIR = os.path.join(HERE, "graph")  # instances are written next to this script
NUM_READS = 10
POOL_RUNS = 20
N_GOOD = 10
MAX_FREE = 12


def build_instance(n, degree, seed):
    name = graph_name(n, degree, seed)
    inst = build_random_instance(n, degree, seed=seed)
    G = inst.G
    save_instance(inst, name, params=dict(
        kind="exact_degree_connected_random", n_nodes=n, requested_degree=degree,
        actual_degree=2 * G.number_of_edges() / max(1, n),
        actual_density=nx.density(G), actual_edges=G.number_of_edges(),
        connected=nx.is_connected(G), seed=seed))
    return name


def run_one(n, degree, ratio, seed, tabu):
    budget = max(2, int(round(n * ratio)))
    algo_seed = 1000 + seed
    base = dict(n=n, degree=degree, ratio=ratio, budget=budget, seed=seed,
                subsolver=("tabu" if tabu else "sa"), algo_seed=algo_seed)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            name = build_instance(n, degree, seed)
            stats = calculate(name, usingSimulator=True, num_reads=NUM_READS, tabu=tabu,
                              max_block_size=budget, pool_runs=POOL_RUNS, n_good=N_GOOD,
                              max_free=MAX_FREE, max_calls=500000, force_fix=False,
                              pool_mode="budgeted", pool_budget=budget,
                              lns_baseline=True, unconstrained_baseline=True,
                              seed=algo_seed,
                              pool_best_safeguard=False)
            tc = stats["sub_calls_total"]
            Q = _load_qubo_matrix(
                os.path.join(HERE, "graph", name, "%s_originGraph.txt" % name), n)
            sp = _make_piece_solver(True, NUM_READS, tabu, [],
                                    base_seed=algo_seed * 100000 + 80000)
            e_qb, _ = aq.qbsolv_solve(Q, budget, sp, tc, seed=algo_seed)
        # Atobe et al.'s multiple-solution-instances method (IEEE Trans Comput 2022) is NOT
        # reproduced here: a faithful reproduction cannot be pinned down without the
        # authors' code, so its known scale-collapse is cited instead; the head-to-head
        # uses LNS / qbsolv / UNC.
        base.update(Sub=stats["sub_energy"], Full=stats["f_full"], LNS=stats["E_lns"],
                    UNC=stats["E_unc"], qbsolv=e_qb, sep=stats.get("s"),
                    sub_calls=tc, ok=True)
    except Exception as e:                    # dense graphs can trip the cost guard
        base.update(ok=False, error=str(e)[:200])
    return base


def rank_line(rec):
    ms = sorted(((m, rec[m]) for m in ("Sub", "LNS", "qbsolv", "UNC")),
                key=lambda t: t[1])
    best = ms[0][1]
    parts = [ms[0][0]]
    for m, e in ms[1:]:
        gap = e - best
        pct = 100.0 * gap / abs(best) if best else 0.0
        parts.append("%s(+%.1f, +%.3f%%)" % (m, gap, pct))
    return " > ".join(parts)


def main():
    ap = argparse.ArgumentParser(
        description="Random-graph degree sweep. Run several machines/windows in "
                    "parallel by giving each a disjoint --seeds list.")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--ratio", type=float, default=0.15)
    ap.add_argument("--degrees", type=float, nargs="+",
                    default=[2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30])
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--instances", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=42)
    ap.add_argument("--subsolvers", nargs="+", default=["tabu", "sa"],
                    choices=["tabu", "sa"])
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()

    seeds = args.seeds if args.seeds else \
        [args.seed_start + i for i in range(args.instances)]
    subs = [("tabu", True), ("sa", False)]
    subs = [(nm, tb) for nm, tb in subs if nm in args.subsolvers]
    print("n=%d ratio=%.2f budget=%d degrees=%s seeds=%s subsolvers=%s"
          % (args.n, args.ratio, int(round(args.n * args.ratio)), args.degrees,
             seeds, [s for s, _ in subs]), flush=True)

    for seed in seeds:
        seed_dir = os.path.join(args.results_dir, "seed_%d" % seed)
        os.makedirs(seed_dir, exist_ok=True)
        out_file = os.path.join(seed_dir, "results.ndjson")
        cg.TESTRESULT_PATH = os.path.join(seed_dir, "Testresult.json")
        for degree in args.degrees:
            for nm, tabu in subs:
                rec = run_one(args.n, degree, args.ratio, seed, tabu)
                with open(out_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                if not rec["ok"]:
                    print("seed%d d=%-4g %-4s | FAILED: %s"
                          % (seed, degree, nm, rec.get("error", "")), flush=True)
                    continue
                vs = ("Sub<LNS WIN" if rec["Sub"] < rec["LNS"] - 1e-6 else
                      ("tie" if abs(rec["Sub"] - rec["LNS"]) < 1e-6 else "Sub>LNS LOSES"))
                print("seed%d d=%-4g %-4s | Sub=%.1f LNS=%.1f qbsolv=%.1f "
                      "UNC=%.1f | sep=%s | vsLNS: %s"
                      % (seed, degree, nm, rec["Sub"], rec["LNS"], rec["qbsolv"],
                         rec["UNC"], rec["sep"], vs), flush=True)
                print("           rank: %s" % rank_line(rec), flush=True)


if __name__ == "__main__":
    main()
