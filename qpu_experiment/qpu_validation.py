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

import sys  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))  # shared decomposition modules
import calculateGraph as cg
from calculateGraph import (
    find_separator, collect_good_solutions_budgeted, select_fixed_by_budget,
    condition_solve, connected_components, energy, _make_piece_solver, _sym,
    _load_qubo_matrix,
)
from kingsGraph import build_kings_graph_qubo_uniform
from generateGraph import save_instance

HERE = os.path.dirname(os.path.abspath(__file__))
import generateGraph as _gg  # noqa: E402
cg.GRAPH_DIR = _gg.GRAPH_DIR = os.path.join(HERE, "graph")  # instances are written next to this script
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
# Option A: whole-graph baseline on the QPU, resource-matched to the decomposition.
# The full graph violates the per-call budget B (it is one big call), so -- like the
# UNC reference -- we give it the SAME resource as our method: we anneal the full graph
# the same number of times the decomposition issued QPU calls (n_calls), each with the
# same num_reads, and keep the BEST energy (equal total anneal-reads). This makes the
# quality comparison fair; the scale claim (2500 does not embed at all) is resource-free.
# --------------------------------------------------------------------------- #
def _embed_whole_graph(target_graph, Q, chain_prefactor, timeout, n_seeds=1):
    """Embed the full QUBO, trying ALL n_seeds minorminer random seeds and KEEPING THE
    BEST embedding (minimum max-chain-length). Selecting the best gives the whole-graph
    baseline its fairest shot and makes the reported qubits/chain-length match the
    embedding actually annealed (energy, qubits, and chain metrics all from one embedding).
    A heuristic 'not found' is search-budget-bound. Returns
    (emb, cs, qd, bqm, n_qubits, max_chain_len) or None."""
    import dimod
    import minorminer
    from dwave.embedding.chain_strength import uniform_torque_compensation
    m = Q.shape[0]
    qd = _qubo_dict(Q)
    bqm = dimod.BinaryQuadraticModel.from_qubo(qd)
    src_edges = [(i, j) for (i, j) in qd if i != j]
    best_emb = None
    best_mcl = None                                    # best (smallest) max-chain-length so far
    for rs in range(max(1, n_seeds)):
        e = minorminer.find_embedding(src_edges, target_graph, random_seed=rs,
                                      timeout=timeout, tries=2)
        if e and len(e) >= m:
            mcl = max(len(c) for c in e.values())
            nq = sum(len(c) for c in e.values())
            print("      [embed] seed %d: EMBEDS (%d qubits, max-chain %d)" % (rs, nq, mcl),
                  flush=True)
            if best_mcl is None or mcl < best_mcl:
                best_emb, best_mcl = e, mcl
        else:
            print("      [embed] seed %d: no embedding" % rs, flush=True)
    if best_emb is None:
        return None                                   # whole graph does not fit -> no QPU time spent
    emb = best_emb
    cs = uniform_torque_compensation(bqm, emb, prefactor=chain_prefactor)
    n_qubits = sum(len(c) for c in emb.values())
    max_chain_len = max(len(c) for c in emb.values())
    print("      [embed] BEST across %d seeds: %d qubits, max-chain %d"
          % (max(1, n_seeds), n_qubits, max_chain_len), flush=True)
    return emb, cs, qd, bqm, n_qubits, max_chain_len


def _sample_embedded(qpu, target_qubo, emb, bqm, m, num_reads):
    """One anneal of an already-embedded whole graph. Returns (x, max_chain_break, qpu_us)."""
    from dwave.embedding import unembed_sampleset, chain_break_frequency
    ss_phys = qpu.sample_qubo(target_qubo, num_reads=num_reads)
    us = float(ss_phys.info.get("timing", {}).get("qpu_access_time", 0.0))
    cbf = chain_break_frequency(ss_phys, emb)
    max_cb = float(max(cbf.values())) if cbf else 0.0
    ss_log = unembed_sampleset(ss_phys, emb, bqm)
    best = ss_log.first.sample
    x = np.array([int(best.get(i, 0)) for i in range(m)], dtype=int)
    return x, max_cb, us


def run_whole_graph(label, Q, args, qpu, target_graph, target_adj, state):
    n = Q.shape[0]
    print("\n" + "=" * 74)
    print("WHOLE-GRAPH %s  |  n=%d" % (label, n))
    print("=" * 74, flush=True)
    row = dict(label=label, n=n, energy_qpu_best=None,
               chain_break_at_best=None, max_chain_break=0.0,
               energy_qpu_mean=None, energy_qpu_std=None,
               full_embed_qubits=None, max_chain_len=None, full_embed="ok",
               n_calls_matched=None, calls_done=0, classical_energy=None,
               num_reads=args.num_reads, seed=args.seed)

    if args.dry:                                       # dry: one classical whole-graph solve (plumbing check)
        x, cb, _us = _solve_piece_classical(Q, args.num_reads)
        row["energy_qpu_best"] = float(energy(Q, np.asarray(x, dtype=int)))
        print("  [dry %s] whole-graph energy=%.1f (classical stand-in)"
              % (label, row["energy_qpu_best"]), flush=True)
        return row

    # 1) embed the whole graph once (classical; no QPU time)
    emb_info = _embed_whole_graph(target_graph, Q, args.chain_prefactor,
                                  args.phase1_timeout, args.embed_seeds)
    if emb_info is None:
        print("  NO embedding found -> the whole graph does not fit; decomposition is required.")
        row["full_embed"] = "not found"
        return row
    emb, cs, qd, bqm, n_qubits, max_chain_len = emb_info
    row["full_embed_qubits"], row["max_chain_len"] = n_qubits, max_chain_len
    print("  embedded: %d qubits, chain-len %d" % (n_qubits, max_chain_len), flush=True)

    # 2) match the decomposition's QPU-call count (deterministic for the same seed; no QPU time)
    _sep, _fixed, _Ec, stats = decompose_and_solve_classically(Q, args.B, seed=1000 + args.seed)
    n_calls = int(stats["piece_solves"])
    row["n_calls_matched"] = n_calls
    row["classical_energy"] = float(_Ec)
    print("  matching the decomposition's %d QPU calls (each %d reads); keeping best..."
          % (n_calls, args.num_reads), flush=True)

    # 3) anneal the whole graph n_calls times, keep the best (equal total anneal-reads)
    from dwave.embedding import embed_qubo
    target_qubo = embed_qubo(qd, emb, target_adj, chain_strength=cs)
    best_E = float("inf")
    best_cb = None          # chain-break of the SAME anneal that gave best_E (fair; not the worst over all calls)
    all_E = []
    for _c in range(n_calls):
        if state["us"] > 0.8 * state["budget_us"]:
            print("  [budget] 80%% of the QPU-time budget reached -> stopping at %d/%d calls."
                  % (row["calls_done"], n_calls))
            break
        x, cb, us = _sample_embedded(qpu, target_qubo, emb, bqm, n, args.num_reads)
        state["us"] += us
        E = float(energy(Q, np.asarray(x, dtype=int)))
        all_E.append(E)
        row["max_chain_break"] = max(row["max_chain_break"], cb)   # kept for reference only
        if E < best_E:
            best_E = E
            best_cb = cb                                           # B2: report the chain-break at the best sample
        row["calls_done"] += 1
    if all_E:
        row["energy_qpu_best"] = best_E
        row["chain_break_at_best"] = best_cb
        row["energy_qpu_mean"] = float(np.mean(all_E))
        row["energy_qpu_std"] = float(np.std(all_E))
        print("  [QPU %s] best=%.1f (chain-break %.1f%% at that sample; worst %.1f%%) | "
              "mean=%.1f std=%.1f over %d/%d calls | QPU time used=%.2fs"
              % (label, best_E, 100 * best_cb, 100 * row["max_chain_break"],
                 row["energy_qpu_mean"], row["energy_qpu_std"],
                 row["calls_done"], n_calls, state["us"] / 1e6), flush=True)
    else:
        print("  [QPU %s] no anneals completed (budget exhausted before first call)." % label,
              flush=True)
    return row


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
    ap.add_argument("--whole-graph", action="store_true",
                    help="Option A: anneal the FULL graph on the QPU (where it embeds) and "
                         "compare against the existing decomposed results. Writes a SEPARATE "
                         "file qpu_wholegraph.json and NEVER reruns or overwrites "
                         "qpu_results.json (it is only read, for the comparison).")
    ap.add_argument("--sizes", default=None,
                    help="comma-separated grid side lengths L to run (e.g., 30,40,45); "
                         "default is 25,35,50 = 625/1225/2500 variables.")
    ap.add_argument("--embed-probe", action="store_true",
                    help="classical only (0 QPU time): try hard to minor-embed the FULL graph "
                         "for each --sizes across several minorminer random seeds, to locate "
                         "the embedding ceiling (a heuristic 'not found' is search-budget-bound).")
    ap.add_argument("--embed-seeds", type=int, default=6,
                    help="number of minorminer random seeds to try in --embed-probe")
    ap.add_argument("--decomp-embed-probe", action="store_true",
                    help="classical only (0 QPU time): decompose each --sizes instance and "
                         "minor-embed each piece on the REAL device exactly as the run does "
                         "(seed 0, timeout 30), reporting the max physical qubits and chain "
                         "length per call (the decomposition's single-call qubit demand).")
    args = ap.parse_args()

    if args.sizes:
        sides = [int(s) for s in args.sizes.split(",")]
        sizes = [("Kings-%d" % (L * L), L) for L in sides]
    else:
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

    # --- embedding-ceiling probe (classical, 0 QPU time): try several minorminer random
    #     seeds to see whether the FULL graph embeds; 'not found' is search-budget-bound. ---
    if args.embed_probe:
        import minorminer
        print("\n[embed-probe] full-graph embeddability (classical, 0 QPU time); "
              "%d random seeds, %ds timeout each:" % (args.embed_seeds, args.phase1_timeout))
        for label, side in sizes:
            Q = build_Q_kings(side, args.seed)
            n = Q.shape[0]
            qd = _qubo_dict(Q)
            src_edges = [(i, j) for (i, j) in qd if i != j]
            found_q = None
            for rs in range(args.embed_seeds):
                emb = minorminer.find_embedding(src_edges, target_graph, random_seed=rs,
                                                timeout=args.phase1_timeout, tries=2)
                if emb and len(emb) >= n:
                    found_q = sum(len(c) for c in emb.values())
                    print("  %-11s n=%-5d: EMBEDS (minorminer seed %d, %d qubits)"
                          % (label, n, rs, found_q), flush=True)
                    break
                print("  %-11s n=%-5d: seed %d -> no embedding" % (label, n, rs), flush=True)
            if found_q is None:
                print("  => %-11s n=%-5d: NOT FOUND across %d seeds (search-budget-bound)"
                      % (label, n, args.embed_seeds), flush=True)
        return

    # --- decomposition per-piece embedding on the REAL device (classical, 0 QPU time).
    #     Embeds each conditioned piece exactly as the run does (seed 0, timeout 30) and
    #     reports the largest single-call qubit demand -- the honest decomposition cost
    #     (we do NOT best-of-N our own pieces, so this is conservative for us). ---
    if args.decomp_embed_probe:
        import minorminer
        from calculateGraph import find_separator
        print("\n[decomp-embed-probe] per-piece embedding of the decomposition on the real "
              "device (0 QPU time; seed 0, timeout 30, as in the run):")
        for label, side in sizes:
            Q = build_Q_kings(side, args.seed)
            n = Q.shape[0]
            Qu = np.triu(Q, 1)
            sep, comps = find_separator(Q, args.B, seed=1000 + args.seed)
            max_q = max_chain = worst_v = 0
            for comp in comps:
                comp = list(comp)
                edges = [(i, j) for a, i in enumerate(comp) for j in comp[a + 1:]
                         if Qu[min(i, j), max(i, j)] != 0.0]
                if not edges:
                    q, ch = len(comp), 1
                else:
                    emb = minorminer.find_embedding(edges, target_graph,
                                                    random_seed=0, timeout=30)
                    if not emb or len(emb) < len(comp):
                        print("  %-11s piece |V|=%d FAILED to embed" % (label, len(comp)),
                              flush=True)
                        continue
                    q = sum(len(c) for c in emb.values())
                    ch = max(len(c) for c in emb.values())
                if q > max_q:
                    max_q, max_chain, worst_v = q, ch, len(comp)
            print("  %-11s n=%-5d: %d pieces; max %d qubits/call (chain %d) on the largest "
                  "embedded piece (|V|=%d)"
                  % (label, n, len(comps), max_q, max_chain, worst_v), flush=True)
        return

    # --- Option A (whole-graph on the QPU): SEPARATE path. Reads qpu_results.json read-only
    #     for the side-by-side comparison, writes qpu_wholegraph.json, and never runs or
    #     overwrites the decomposed experiment. ---
    if args.whole_graph:
        out_wg = os.path.join(HERE, "qpu_wholegraph%s.json" % ("_dry" if args.dry else ""))
        decomp = {}
        dec_path = os.path.join(HERE, "qpu_results.json")
        if os.path.exists(dec_path):
            try:
                for r in json.load(open(dec_path, encoding="utf-8")):
                    decomp[r["label"]] = dict(decomposed_energy_qpu=r.get("energy_qpu"),
                                              classical_energy=r.get("energy_classical"))
                print("[whole-graph] loaded decomposed results for comparison (read-only).")
            except Exception as e:
                print("[whole-graph] could not read qpu_results.json (%s); comparison omitted." % e)
        existing = {}
        if args.resume and os.path.exists(out_wg):
            try:
                for r in json.load(open(out_wg, encoding="utf-8")):
                    existing[r["label"]] = r
                print("[whole-graph] resume: reusing already-done sizes -> %s"
                      % ", ".join(existing.keys()))
            except Exception as e:
                print("[whole-graph] could not read %s (%s); not resuming." % (out_wg, e))
        rows = []
        for label, side in sizes:
            if label in existing and existing[label].get("energy_qpu_best") is not None:
                rows.append(existing[label])               # completed energy -> do NOT re-spend credit
                # (rows with full_embed=="not found" are RETRIED, in case a longer search embeds them)
                with open(out_wg, "w", encoding="utf-8") as f:
                    json.dump(rows, f, indent=2)
                continue
            row = run_whole_graph(label, build_Q_kings(side, args.seed), args, qpu,
                                  target_graph, target_adj, state)
            if label in decomp:
                row.update(decomp[label])
            rows.append(row)
            with open(out_wg, "w", encoding="utf-8") as f:
                json.dump(rows, f, indent=2)                # incremental save
        print("\n" + "#" * 74)
        print("WHOLE-GRAPH SUMMARY  (QPU access time this run: %.2fs / budget %.0fs)"
              % (state["us"] / 1e6, args.budget_seconds))
        print("#" * 74)
        for r in rows:
            wg = ("%.1f" % r["energy_qpu_best"]) if r.get("energy_qpu_best") is not None \
                 else r.get("full_embed", "-")
            cl = ("%.1f" % r["classical_energy"]) if r.get("classical_energy") is not None else "-"
            dec = r.get("decomposed_energy_qpu")
            decm = ("%.1f" % np.mean(dec)) if dec else "-"
            print("  %-12s n=%-5d | whole-graph=%s | decomp(classical)=%s | decomp(QPU)=%s | calls=%s"
                  % (r["label"], r["n"], wg, cl, decm, r.get("n_calls_matched")))
        print("\nsaved -> %s" % out_wg)
        print("(qpu_results.json was NOT modified.)")
        return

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
