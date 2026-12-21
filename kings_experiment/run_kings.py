# -*- coding: utf-8 -*-
"""
run_kings.py - King's-graph head-to-head runner (clean edition)
===============================================================
Runs Sub, LNS, UNC, Atobe, qbsolv on the SAME King's instances, under BOTH the
Tabu and SA subsolvers, over multiple (reproducible) instances, writing one NDJSON
record per (instance, size, subsolver).

- Sub / LNS / UNC / Full : the core solver `calculate()` (call-matched LNS,
                           wall-clock-matched UNC).
- Atobe / qbsolv         : `atobe_qbsolv.py` - same Q, same solve_piece,
                           CALL-MATCHED (target_calls = Sub's sub_calls_total).
- subsolver = TabuSampler (tabu) or SimulatedAnnealingSampler (sa), same num_reads.
- Fully reproducible: instance seed + algorithm seed (1000+inst) seed every RNG
  and sampler, so the same seed gives identical results on any machine.

Usage:
    python run_kings.py                        # 25/35/50, seeds 42..61 (20), tabu+sa
    python run_kings.py --sides 25 --seeds 42 43 44 --subsolvers tabu
    python summarize_kings.py results_kings.ndjson    # aggregate + Wilcoxon

Parallel across machines: give each machine a disjoint --seeds list; results are
written per seed under results/seed_<seed>/, so the outputs merge by gathering the
folders (see README).
"""
import argparse
import contextlib
import io
import json
import os
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402

import sys  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))  # shared decomposition modules
import calculateGraph as cg  # noqa: E402
from calculateGraph import calculate, _make_piece_solver, _load_qubo_matrix  # noqa: E402
from kingsGraph import build_kings_graph_qubo_uniform  # noqa: E402
from generateGraph import save_instance  # noqa: E402
import atobe_qbsolv as aq  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
import generateGraph as _gg  # noqa: E402
cg.GRAPH_DIR = _gg.GRAPH_DIR = os.path.join(HERE, "graph")  # instances are written next to this script

B = 150               # paper subQUBO / hardware budget
NUM_READS = 10
POOL_RUNS = 20
N_GOOD = 10
MAX_FREE = 12         # number of free separator variables (enumerate 2^12)


def build_instance(n_side, inst_seed):
    name = "KP%dS%d" % (n_side, inst_seed)
    inst = build_kings_graph_qubo_uniform(n_side, seed=inst_seed, coef_range=100.0)
    save_instance(inst, name, params=dict(
        kind="kings_paper_uniform", n_side=n_side, n_nodes=n_side * n_side,
        seed=inst_seed, coef_range=100.0,
        actual_degree=inst.G.graph["actual_degree"], connected=True))
    return name


def run_one(n_side, inst_seed, tabu):
    n = n_side * n_side
    algo_seed = 1000 + inst_seed

    # The core solver and instance builder print their own progress lines; silence
    # them so the runner emits exactly one clean values line + one ranking line.
    with contextlib.redirect_stdout(io.StringIO()):
        name = build_instance(n_side, inst_seed)

        # --- Sub / Full / LNS / UNC : core solver calculate() (call-matched LNS,
        #     wall-clock-matched UNC) ---
        stats = calculate(name, usingSimulator=True, num_reads=NUM_READS, tabu=tabu,
                          max_block_size=B, pool_runs=POOL_RUNS, n_good=N_GOOD,
                          max_free=MAX_FREE, max_calls=200000, force_fix=False,
                          pool_mode="budgeted", pool_budget=B,
                          lns_baseline=True, unconstrained_baseline=True,
                          seed=algo_seed,
                          pool_best_safeguard=False)
        target_calls = stats["sub_calls_total"]

        # --- load the same Q that calculate() used ---
        Q = _load_qubo_matrix(
            os.path.join(HERE, "graph", name, "%s_originGraph.txt" % name), n)

        # --- Atobe (stage-7 seed) : call-matched ---
        sp_a = _make_piece_solver(True, NUM_READS, tabu, [],
                                  base_seed=algo_seed * 100000 + 70000)
        e_atobe, _ = aq.atobe_solve(Q, n_side, B, sp_a, target_calls, seed=algo_seed)

        # --- qbsolv (stage-8 seed) : call-matched ---
        sp_q = _make_piece_solver(True, NUM_READS, tabu, [],
                                  base_seed=algo_seed * 100000 + 80000)
        e_qb, _ = aq.qbsolv_solve(Q, B, sp_q, target_calls, seed=algo_seed)

    # Atobe et al.'s multiple-solution-instances method (IEEE Trans Comput 2022) is NOT reproduced here.
    # A faithful reproduction cannot be pinned down without the authors' code (our
    # attempts either never collapse or collapse earlier than the reported curve), so
    # its known large-scale collapse is cited instead; the head-to-head compares the
    # methods we can reproduce faithfully.
    return dict(
        inst_seed=inst_seed, n=n, side=n_side,
        subsolver=("tabu" if tabu else "sa"),
        Sub=stats["sub_energy"], Full=stats["f_full"],
        LNS=stats["E_lns"], UNC=stats["E_unc"],
        Atobe=e_atobe, qbsolv=e_qb,
        sub_calls=target_calls, algo_seed=algo_seed)


def rank_line(rec):
    """Rank the five methods (excluding Full) by energy, best first, and annotate
    each with its gap from the winner in absolute value and percent."""
    ms = sorted(((m, rec[m]) for m in
                 ("Sub", "LNS", "qbsolv", "Atobe", "UNC")),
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
        description="King's head-to-head runner. To run on several machines in "
                    "parallel, give each machine a disjoint --seeds list; results are "
                    "written per seed under results/seed_<seed>/, so the outputs merge "
                    "simply by gathering the folders (instances are fully reproducible "
                    "from the seed).")
    ap.add_argument("--sides", type=int, nargs="+", default=[25, 35, 50])
    # instance seeds: an explicit --seeds list (recommended for parallel) or a range
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="explicit instance-seed list (e.g. --seeds 42 43 44); "
                         "takes precedence over --seed-start/--instances")
    ap.add_argument("--instances", type=int, default=20,
                    help="if --seeds is omitted: this many seeds from --seed-start")
    ap.add_argument("--seed-start", type=int, default=42)
    ap.add_argument("--subsolvers", nargs="+", default=["tabu", "sa"],
                    choices=["tabu", "sa"])
    ap.add_argument("--results-dir", default="results",
                    help="output root; each instance seed writes to "
                         "results/seed_<seed>/results.ndjson, so parallel runs on "
                         "different seeds never collide and just merge by folder.")
    args = ap.parse_args()

    seeds = args.seeds if args.seeds else \
        [args.seed_start + i for i in range(args.instances)]

    subs = [("tabu", True), ("sa", False)]
    subs = [(nm, tb) for nm, tb in subs if nm in args.subsolvers]

    print("seeds=%s | sides=%s | subsolvers=%s | results-dir=%s"
          % (seeds, args.sides, [s for s, _ in subs], args.results_dir),
          flush=True)

    for inst_seed in seeds:
        # each seed gets its own folder: results/seed_<seed>/
        seed_dir = os.path.join(args.results_dir, "seed_%d" % inst_seed)
        os.makedirs(seed_dir, exist_ok=True)
        out_file = os.path.join(seed_dir, "results.ndjson")
        # per-seed internal bookkeeping JSON (never collides across seeds/machines)
        cg.TESTRESULT_PATH = os.path.join(seed_dir, "Testresult.json")
        for n_side in args.sides:
            for nm, tabu in subs:
                rec = run_one(n_side, inst_seed, tabu)
                with open(out_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                print("inst%d %dx%d %-4s | Sub=%.1f LNS=%.1f qbsolv=%.1f "
                      "Atobe=%.1f UNC=%.1f Full=%.1f"
                      % (inst_seed, n_side, n_side, nm, rec["Sub"], rec["LNS"],
                         rec["qbsolv"], rec["Atobe"], rec["UNC"],
                         rec["Full"]), flush=True)
                print("           rank: %s" % rank_line(rec), flush=True)


if __name__ == "__main__":
    main()
