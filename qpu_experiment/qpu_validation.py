#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
qpu_validation.py - run the proposed decomposition on a REAL D-Wave Advantage QPU.

For each King's-graph instance we:

  [Phase 1]  (no QPU time)  try to minor-embed the FULL interaction graph onto the
             deployed device's working graph.  We expect this to FAIL for the larger
             sizes -- the whole problem does not fit the hardware.  (Minor-embedding
             is a classical search, so it costs no QPU time.)

  [Phase 2]  (uses QPU time)  run the decomposition: find the vertex separator and
             fix most of it from a classical low-energy pool, then solve the resulting
             pieces on the QPU.  Each piece (a small, <= B-variable conditioned
             sub-QUBO) is embedded on the device and annealed; the piece solutions are
             combined into a full solution.  The separator's remaining free variables
             are enumerated, so the QPU actually performs the conditioning -- the full
             solution is determined by the QPU's piece results.
             We report the QPU-composed energy alongside the same decomposition solved
             entirely classically, plus the maximum chain-break fraction.

This is a FEASIBILITY / VALIDATION experiment: it shows the method runs on real
hardware and that the whole problem cannot be mapped onto the device while its pieces
can.  It is NOT a claim that the QPU produces lower energy than a classical solver
(hardware noise and chain breaks can make the QPU energy worse -- that is expected).

Safety (QPU time is irreversible):
  --dry     : run everything with a classical stand-in for the QPU (no QPU time).
              Run this FIRST to confirm the pipeline works locally.
  --pilot   : run only the smallest instance on the QPU, then stop.
  budget    : after every QPU call we accumulate qpu_access_time and stop once 80%
              of --budget-seconds is reached.

Usage
-----
    python qpu_validation.py --dry                       # local check, no QPU time
    python qpu_validation.py --token TOKEN --pilot       # smallest instance, then stop
    python qpu_validation.py --token TOKEN --num-reads 1000 --repeats 3
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import calculateGraph as cg
from calculateGraph import (
    find_separator, collect_good_solutions_budgeted, select_fixed_by_budget,
    condition_solve, connected_components, energy, _make_piece_solver, _sym,
    _load_qubo_matrix,
)
from kingsGraph import build_kings_graph_qubo_uniform
from generateGraph import save_instance

HERE = os.path.dirname(os.path.abspath(__file__))
cg.TESTRESULT_PATH = os.path.join(HERE, "graph", "Testresult_qpu.json")


class StopBudget(Exception):
    pass


# --------------------------------------------------------------------------- #
# King's instance -> upper-triangular QUBO matrix Q (n x n)
# --------------------------------------------------------------------------- #
def build_Q_kings(side, seed):
    inst = build_kings_graph_qubo_uniform(side, seed=seed, coef_range=100.0)
    name = "QK%dS%d" % (side, seed)
    save_instance(inst, name, params=dict(
        kind="kings_paper_uniform", n_side=side, n_nodes=side * side, seed=seed,
        coef_range=100.0, actual_degree=inst.G.graph["actual_degree"], connected=True))
    Q = _load_qubo_matrix(os.path.join(HERE, "graph", name, name + "_originGraph.txt"),
                          side * side)
    return Q


# --------------------------------------------------------------------------- #
# classical decomposition: separator + frequency fixing, solved classically.
# Returns the separator, the fixed values, and the classical baseline energy.
# --------------------------------------------------------------------------- #
def decompose_and_solve_classically(Q, B, seed, max_free=12, pool_runs=20, n_good=10):
    sep, _comps = find_separator(Q, B, seed=seed)
    sp_pool = _make_piece_solver(True, 10, True, [], base_seed=seed * 100000 + 1000)
    good_xs, _e, _t, _nm, _nc = collect_good_solutions_budgeted(
        Q, budget=B, solve_piece=sp_pool, pool_runs=pool_runs, n_good=n_good, seed=seed)
    fixed, _free, _freq, _nb, _ncf = select_fixed_by_budget(
        Q, sep, good_xs, max_free=max_free, max_calls=200000)
    sp_cond = _make_piece_solver(True, 10, True, [], base_seed=seed * 100000 + 3000)
    E_classical, _x, stats = condition_solve(Q, sep, sp_cond, fixed=fixed,
                                             max_free=max_free)
    return list(sep), fixed, E_classical, stats


# --------------------------------------------------------------------------- #
# piece solvers
# --------------------------------------------------------------------------- #
def _qubo_dict(Qb):
    m = Qb.shape[0]
    d = {}
    for i in range(m):
        if Qb[i, i] != 0.0:
            d[(i, i)] = float(Qb[i, i])
        for j in range(i + 1, m):
            if Qb[i, j] != 0.0:
                d[(i, j)] = float(Qb[i, j])
    return d


def _solve_piece_classical(Qb, num_reads):
    """Classical Tabu solve of one piece -> (x, chain_break=0, qpu_us=0)."""
    from dwave.samplers import TabuSampler
    import dimod
    qd = _qubo_dict(Qb)
    if not qd:
        return np.zeros(Qb.shape[0], dtype=int), 0.0, 0.0
    ss = TabuSampler().sample(dimod.BinaryQuadraticModel.from_qubo(qd),
                              num_reads=min(num_reads, 50))
    best = ss.first.sample
    return np.array([int(best.get(i, 0)) for i in range(Qb.shape[0])], dtype=int), 0.0, 0.0


def _make_qpu_piece_solver(qpu, target_graph, target_adj, chain_prefactor):
    """Low-level QPU solve of one piece -> (x, max_chain_break, qpu_access_us)."""
    import dimod
    import minorminer
    from dwave.embedding import embed_qubo, unembed_sampleset, chain_break_frequency
    from dwave.embedding.chain_strength import uniform_torque_compensation

    # One conditioned piece is re-solved once per free-separator pattern, but its
    # coupling topology is identical across patterns (only linear terms change).
    # Embedding and chain strength depend only on the couplings, so compute them
    # once per piece topology and reuse them to avoid redundant embedding search.
    emb_cache = {}   # (m, frozenset(src_edges)) -> (embedding, chain_strength)

    def solve(Qb, num_reads):
        m = Qb.shape[0]
        qd = _qubo_dict(Qb)
        bqm = dimod.BinaryQuadraticModel.from_qubo(qd)
        if len(bqm.quadratic) == 0:                 # no couplings -> trivial, no QPU time
            lin = {v: bqm.linear.get(v, 0.0) for v in range(m)}
            return np.array([1 if lin[v] < 0 else 0 for v in range(m)], dtype=int), 0.0, 0.0
        src_edges = [(i, j) for (i, j) in qd if i != j]
        key = (m, frozenset(src_edges))
        if key not in emb_cache:
            emb = minorminer.find_embedding(src_edges, target_graph,
                                            random_seed=0, timeout=30)
            if not emb or len(emb) < m:
                raise RuntimeError("piece failed to embed on the device (|V|=%d)" % m)
            cs = uniform_torque_compensation(bqm, emb, prefactor=chain_prefactor)
            emb_cache[key] = (emb, cs)
        emb, cs = emb_cache[key]
        target_qubo = embed_qubo(qd, emb, target_adj, chain_strength=cs)
        ss_phys = qpu.sample_qubo(target_qubo, num_reads=num_reads)
        us = float(ss_phys.info.get("timing", {}).get("qpu_access_time", 0.0))
        cbf = chain_break_frequency(ss_phys, emb)
        max_cb = float(max(cbf.values())) if cbf else 0.0
        ss_log = unembed_sampleset(ss_phys, emb, bqm)
        best = ss_log.first.sample
        return np.array([int(best.get(i, 0)) for i in range(m)], dtype=int), max_cb, us

    return solve


def make_conditioning_piece_solver(qpu, target_graph, target_adj, chain_prefactor,
                                   num_reads, state, dry):
    """A solve_piece(Qb) -> (energy, x) closure to pass INTO condition_solve, so the QPU
    performs the conditioning. Accumulates qpu time / max chain-break into `state` and
    raises StopBudget when the budget is hit."""
    raw = None if dry else _make_qpu_piece_solver(qpu, target_graph, target_adj,
                                                  chain_prefactor)

    def solve(Qb):
        if dry:
            x, cb, us = _solve_piece_classical(Qb, num_reads)
        else:
            if state["us"] > 0.8 * state["budget_us"]:
                raise StopBudget("80%% of the QPU-time budget reached")
            x, cb, us = raw(Qb, num_reads)
        state["us"] += us
        state["max_cb"] = max(state["max_cb"], cb)
        state["calls"] += 1
        return energy(Qb, x), x

    return solve


# --------------------------------------------------------------------------- #
# prepare one instance: classical decomposition + Phase 1 (full-graph embed test)
# + build its QPU piece solver. No QPU time is spent here (Phase 1 is classical).
# --------------------------------------------------------------------------- #
def prepare_instance(label, Q, args, qpu, target_graph, target_adj, state):
    n = Q.shape[0]
    print("\n" + "=" * 74)
    print("PREPARE %s  |  n=%d, B=%d" % (label, n, args.B))
    print("=" * 74, flush=True)

    # --- classical decomposition (host) + classical baseline energy ---
    t0 = time.time()
    sep, fixed, E_classical, stats = decompose_and_solve_classically(
        Q, args.B, seed=1000 + args.seed)
    print("  decomposition: separator |S|=%d (%d fixed, %d free), %d pieces; "
          "classical energy=%.1f  (%.1fs)"
          % (stats["s"], stats["s_fixed"], stats["s_free"], stats["num_components"],
             E_classical, time.time() - t0), flush=True)

    # --- Phase 1: try to embed the WHOLE graph on the device (no QPU time) ---
    if args.phase1 and not args.dry:
        import minorminer
        Qu = np.triu(Q, 1)
        full_edges = [(i, j) for i in range(n) for j in range(i + 1, n) if Qu[i, j] != 0.0]
        print("  [Phase 1] embedding the full %d-variable graph (%d edges), timeout %ds..."
              % (n, len(full_edges), args.phase1_timeout), flush=True)
        emb = minorminer.find_embedding(full_edges, target_graph,
                                        timeout=args.phase1_timeout, tries=3)
        if emb and len(emb) >= n:
            print("            embedded: %d physical qubits."
                  % sum(len(c) for c in emb.values()))
        else:
            print("            NO embedding found -> the whole problem does not fit; "
                  "decomposition is required.")

    # --- build the QPU piece solver (conditioning on the device); no QPU time yet ---
    piece_solver = make_conditioning_piece_solver(
        qpu, target_graph, target_adj, args.chain_prefactor, args.num_reads, state, args.dry)

    return dict(label=label, n=n, Q=Q, sep=sep, fixed=fixed, E_classical=E_classical,
                separator=stats["s"], pieces=stats["num_components"],
                piece_solver=piece_solver, energies=[])


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry", action="store_true",
                    help="classical stand-in for the QPU (no QPU time); run this FIRST")
    ap.add_argument("--pilot", action="store_true",
                    help="run only the smallest instance on the QPU, then stop")
    ap.add_argument("--token", default=os.environ.get("DWAVE_API_TOKEN"),
                    help="Leap API token (or set the DWAVE_API_TOKEN env var)")
    ap.add_argument("--solver", default="Advantage_system6",
                    help="QPU solver name substring (Pegasus, ~5640 qubits)")
    ap.add_argument("--num-reads", type=int, default=1000)
    ap.add_argument("--repeats", type=int, default=3,
                    help="QPU repeats per instance, to report the spread")
    ap.add_argument("--budget-seconds", type=float, default=300.0,
                    help="QPU access-time budget; stop at 80%% of this")
    ap.add_argument("--chain-prefactor", type=float, default=1.0,
                    help="chain-strength multiplier (uniform torque compensation)")
    ap.add_argument("--B", type=int, default=150, help="per-call variable budget")
    ap.add_argument("--seed", type=int, default=52)
    ap.add_argument("--phase1", action="store_true", default=True)
    ap.add_argument("--no-phase1", dest="phase1", action="store_false")
    ap.add_argument("--phase1-timeout", type=int, default=120)
    ap.add_argument("--resume", action="store_true",
                    help="continue from an existing qpu_results.json of the same config "
                         "(same --num-reads/--seed), topping up each size to --repeats; "
                         "reuses already-spent QPU results instead of recomputing them")
    args = ap.parse_args()

    sizes = [("Kings-625", 25), ("Kings-1225", 35), ("Kings-2500", 50)]
    if args.pilot:
        sizes = sizes[:1]

    qpu = target_graph = target_adj = None
    if not args.dry:
        from dwave.system import DWaveSampler
        import networkx as nx
        print("connecting to a QPU solver matching '%s' ..." % args.solver, flush=True)
        qpu = DWaveSampler(solver=dict(name__contains=args.solver, qpu=True),
                           token=args.token)
        print("  solver: %s  (%d working qubits, %d couplers)"
              % (qpu.solver.id, len(qpu.nodelist), len(qpu.edgelist)))
        target_graph = nx.Graph()
        target_graph.add_nodes_from(qpu.nodelist)
        target_graph.add_edges_from(qpu.edgelist)
        target_adj = {q: set(target_graph.neighbors(q)) for q in target_graph.nodes}

    state = dict(us=0.0, max_cb=0.0, calls=0, budget_us=args.budget_seconds * 1e6)
    out = os.path.join(HERE, "qpu_results%s.json" % ("_dry" if args.dry else ""))

    # --- resume: reuse already-computed reps from a previous run of the SAME config ---
    loaded = {}
    if args.resume and os.path.exists(out):
        try:
            prev = json.load(open(out, encoding="utf-8"))
            cfg_ok = all(r.get("num_reads", args.num_reads) == args.num_reads
                         and r.get("seed", args.seed) == args.seed for r in prev)
            if cfg_ok:
                loaded = {r["label"]: list(r.get("energy_qpu", [])) for r in prev}
                print("[resume] reusing: " + ", ".join("%s=%d rep(s)" % (k, len(v))
                                                       for k, v in loaded.items()))
            else:
                print("[resume] config in %s differs (num_reads/seed); starting fresh." % out)
        except Exception as e:
            print("[resume] could not read %s (%s); starting fresh." % (out, e))

    # --- prepare every instance (classical decomposition + Phase 1 + piece solver) ---
    insts = []
    for label, side in sizes:
        inst = prepare_instance(label, build_Q_kings(side, args.seed), args, qpu,
                                target_graph, target_adj, state)
        inst["energies"] = list(loaded.get(label, []))
        insts.append(inst)

    def save():
        rows = [dict(label=i["label"], n=i["n"], separator=i["separator"],
                     pieces=i["pieces"], energy_classical=i["E_classical"],
                     energy_qpu=i["energies"], qpu_time_s=state["us"] / 1e6,
                     num_reads=args.num_reads, seed=args.seed) for i in insts]
        with open(out, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)

    # --- round-robin: top up each size to --repeats, breadth-first (every size gets
    #     rep 1 before any gets rep 2), so a budget stop still covers every size.
    #     Each completed rep is saved immediately, so nothing is lost on stop/crash. ---
    stopped = False
    for rep in range(args.repeats):
        if stopped:
            break
        for inst in insts:
            if len(inst["energies"]) >= rep + 1:
                continue                       # already have this rep (resumed or earlier)
            state["max_cb"] = 0.0
            try:
                E_q, x_q, _st = condition_solve(inst["Q"], inst["sep"], inst["piece_solver"],
                                                fixed=inst["fixed"], max_free=12)
            except StopBudget as e:
                print("  [budget] %s -> stopping." % e)
                stopped = True
                break
            E_q = energy(inst["Q"], np.asarray(x_q, dtype=int))
            inst["energies"].append(E_q)
            print("  [%s %s rep %d] QPU energy=%.1f | classical=%.1f | "
                  "max chain-break=%.1f%% | QPU time used=%.2fs"
                  % ("dry" if args.dry else "QPU", inst["label"], len(inst["energies"]),
                     E_q, inst["E_classical"], 100 * state["max_cb"],
                     state["us"] / 1e6), flush=True)
            save()                             # incremental: never lose a completed rep
            if args.pilot and not args.dry:
                print("\n[pilot] one QPU solve done. Check the chain-break and QPU time "
                      "above, then re-run without --pilot (add --resume to keep this).")
                stopped = True
                break

    print("\n" + "#" * 74)
    print("SUMMARY  (total QPU access time this run: %.2fs / budget %.0fs)"
          % (state["us"] / 1e6, args.budget_seconds))
    print("#" * 74)
    for i in insts:
        eq = np.mean(i["energies"]) if i["energies"] else float("nan")
        es = np.std(i["energies"]) if len(i["energies"]) > 1 else 0.0
        print("  %-12s n=%-4d pieces=%-3d | classical=%.1f | QPU=%.1f (+-%.1f) [%d rep]"
              % (i["label"], i["n"], i["pieces"], i["E_classical"], eq, es,
                 len(i["energies"])))
    save()
    print("\nsaved -> %s" % out)


if __name__ == "__main__":
    main()
