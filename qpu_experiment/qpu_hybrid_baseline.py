# -*- coding: utf-8 -*-
"""
qpu_hybrid_baseline.py - size-limited HYBRID baselines under the same QPU-access budget
======================================================================================
Answers: "how would a size-limited hybrid baseline perform under the same QPU budget?"

For each King's instance (seed 52, the Table IV instances) the proposed pipeline does
    classical pool  ->  separator + frequency fixing  ->  n_calls QPU piece solves.
The baselines here receive EXACTLY the same resources:
    the same classical pool (identical seeds -> identical best pooled solution x0), then
    the same number n_calls of QPU calls (<= B variables each, same num_reads),
but spend those QPU calls the way the budgeted baselines of the classical study do:

  lns     random-block local search from x0 (blocks = random permutation split into
          ceil(n/B) blocks; a block is re-solved on the QPU with the rest clamped;
          accepted if the energy improves)
  qbsolv  qbsolv-style impact-ordered blocks from x0, with perturbation when a full
          pass stalls (same logic as atobe_qbsolv.qbsolv_solve, started from x0)

Never touches qpu_results.json / qpu_wholegraph.json. Results -> qpu_hybrid.json
(or qpu_hybrid_dry.json with --dry, where a classical Tabu stands in for the QPU).

    python qpu_hybrid_baseline.py --dry                 # 0 QPU time: validates call counts
    python qpu_hybrid_baseline.py --check               # 0 QPU time: connect, print solver
    python qpu_hybrid_baseline.py --max-seconds 95      # real run, hard stop at 95 s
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

import qpu_validation as qv  # noqa: E402  (reuses the validated QPU piece solver)
from calculateGraph import (  # noqa: E402
    collect_good_solutions_budgeted, energy, _make_piece_solver, clamp_subproblem,
)

HERE = os.path.dirname(os.path.abspath(__file__))


class StopBudget(Exception):
    pass


# --------------------------------------------------------------------------- #
# classical part shared with the proposed pipeline: pool best x0 and n_calls
# --------------------------------------------------------------------------- #
def prepare(side, seed, B):
    cache = os.path.join(HERE, "graph", "hybrid_cache_L%d_S%d_B%d.npz" % (side, seed, B))
    Q = qv.build_Q_kings(side, seed)
    if os.path.exists(cache):
        z = np.load(cache)
        return Q, z["x0"].astype(int), float(z["E0"]), int(z["n_calls"]), float(z["E_classical"])
    algo = 1000 + seed
    # identical to the pool inside qv.decompose_and_solve_classically (same seeds)
    sp_pool = _make_piece_solver(True, 10, True, [], base_seed=algo * 100000 + 1000)
    good_xs, good_Es, _t, _nm, _nc = collect_good_solutions_budgeted(
        Q, budget=B, solve_piece=sp_pool, pool_runs=20, n_good=10, seed=algo)
    x0 = np.array(good_xs[0], dtype=int)
    E0 = float(good_Es[0])
    assert abs(energy(Q, x0) - E0) < 1e-6
    _sep, _fixed, E_classical, stats = qv.decompose_and_solve_classically(Q, B, algo)
    n_calls = int(stats["piece_solves"])
    np.savez(cache, x0=x0, E0=E0, n_calls=n_calls, E_classical=float(E_classical))
    return Q, x0, E0, n_calls, float(E_classical)


# --------------------------------------------------------------------------- #
# QPU (or dry) block solver with a hard budget stop
# --------------------------------------------------------------------------- #
def make_block_solver(qpu, target_graph, target_adj, chain_prefactor, num_reads, state, dry):
    raw = None if dry else qv._make_qpu_piece_solver(qpu, target_graph, target_adj,
                                                     chain_prefactor)

    def solve(Qb):
        # A random / impact-ordered block (unlike a separator piece) can contain variables
        # with no coupling inside the block. With the rest of the problem clamped they are
        # independent, so they are set exactly from the sign of their linear term and only
        # the coupled part is sent to the sub-solver (minorminer embeds edges, not isolated
        # nodes).
        m = Qb.shape[0]
        off = (Qb != 0)
        np.fill_diagonal(off, False)
        coupled = np.where(off.any(axis=0) | off.any(axis=1))[0]
        x = (np.diag(Qb) < 0).astype(int)
        cb, us = 0.0, 0.0
        if len(coupled):
            Qs = Qb[np.ix_(coupled, coupled)]
            if dry:
                xs, cb, us = qv._solve_piece_classical(Qs, num_reads)
            else:
                if state["us"] >= state["cap_us"]:
                    raise StopBudget("QPU-time cap reached (%.1fs)" % (state["us"] / 1e6))
                xs, cb, us = raw(Qs, num_reads)
            x[coupled] = xs
        state["us"] += us
        state["max_cb"] = max(state["max_cb"], cb)
        state["calls"] += 1
        return energy(Qb, x), x

    return solve


# --------------------------------------------------------------------------- #
# the two baselines, started from x0, exactly n_calls block solves
# --------------------------------------------------------------------------- #
def lns_from(Q, B, x0, solve_block, n_calls, seed, progress):
    n = Q.shape[0]
    rng = np.random.default_rng(seed)
    Qu = np.triu(Q, 1); dg = np.diag(Q)
    x = x0.copy(); cur = energy(Q, x)
    calls = 0
    k = int(np.ceil(n / max(1, B)))
    while calls < n_calls:
        perm = rng.permutation(n)
        for block in np.array_split(perm, k):
            if calls >= n_calls:
                break
            Qb, blk = clamp_subproblem(Q, np.sort(block), x, Qu, dg)
            _, xb = solve_block(Qb); calls += 1
            cand = x.copy(); cand[blk] = xb
            e = energy(Q, cand)
            if e < cur - 1e-12:
                x, cur = cand, e
            progress(calls, cur)
    return cur, x, calls


def qbsolv_from(Q, B, x0, solve_block, n_calls, seed, progress):
    n = Q.shape[0]
    rng = np.random.default_rng(seed)
    Qu = np.triu(Q, 1); dg = np.diag(Q)
    x = x0.copy(); cur = energy(Q, x)
    best_x, best_e = x.copy(), cur
    calls = 0
    while calls < n_calls:
        xf = x.astype(float)
        field = dg + Qu @ xf + xf @ Qu
        order = np.argsort(-np.abs(field))
        improved = False
        for s in range(0, n, B):
            if calls >= n_calls:
                break
            Qb, blk = clamp_subproblem(Q, np.sort(order[s:s + B]), x, Qu, dg)
            _, xb = solve_block(Qb); calls += 1
            cand = x.copy(); cand[blk] = xb
            e = energy(Q, cand)
            if e < cur - 1e-12:
                x, cur, improved = cand, e, True
                if e < best_e:
                    best_x, best_e = x.copy(), e
            progress(calls, best_e)
        if not improved:
            m = max(1, B // 4)
            flip = rng.choice(n, size=min(m, n), replace=False)
            x = x.copy(); x[flip] ^= 1
            cur = energy(Q, x)
    return best_e, best_x, calls


METHODS = {"lns": lns_from, "qbsolv": qbsolv_from}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="classical Tabu instead of the QPU")
    ap.add_argument("--check", action="store_true", help="connect and print the solver, then exit")
    ap.add_argument("--token", default=os.environ.get("DWAVE_API_TOKEN"),
                    help="omit to use the D-Wave config file")
    ap.add_argument("--solver", default="Advantage_system6")
    ap.add_argument("--num-reads", type=int, default=1000)
    ap.add_argument("--max-seconds", type=float, default=95.0,
                    help="hard cap on cumulative QPU access time for this run")
    ap.add_argument("--chain-prefactor", type=float, default=1.0)
    ap.add_argument("--B", type=int, default=150)
    ap.add_argument("--seed", type=int, default=52)
    ap.add_argument("--sizes", default="25,35,50")
    ap.add_argument("--methods", nargs="+", default=["qbsolv", "lns"], choices=list(METHODS))
    args = ap.parse_args()

    sides = [int(s) for s in args.sizes.split(",")]
    out = os.path.join(HERE, "qpu_hybrid%s.json" % ("_dry" if args.dry else ""))
    results = json.load(open(out, encoding="utf-8")) if os.path.exists(out) else []
    done = {(r["method"], r["n"]) for r in results if r.get("complete")}

    qpu = target_graph = target_adj = None
    if not args.dry:
        from dwave.system import DWaveSampler
        import networkx as nx
        print("connecting to a QPU solver matching '%s' ..." % args.solver, flush=True)
        qpu = DWaveSampler(solver=dict(name__contains=args.solver, qpu=True), token=args.token)
        print("  solver: %s  (%d working qubits, %d couplers)"
              % (qpu.solver.id, len(qpu.nodelist), len(qpu.edgelist)), flush=True)
        if args.check:
            return
        target_graph = nx.Graph()
        target_graph.add_nodes_from(qpu.nodelist)
        target_graph.add_edges_from(qpu.edgelist)
        target_adj = {q: set(target_graph.neighbors(q)) for q in target_graph.nodes}

    prepared = {}
    for side in sides:
        t0 = time.time()
        prepared[side] = prepare(side, args.seed, args.B)
        _Q, _x0, E0, n_calls, E_cl = prepared[side]
        print("prepared n=%d: pool best E0=%.1f, n_calls=%d, classical conditioning=%.1f (%.0fs)"
              % (side * side, E0, n_calls, E_cl, time.time() - t0), flush=True)

    state = dict(us=0.0, max_cb=0.0, calls=0, cap_us=args.max_seconds * 1e6)
    stopped = False
    for method in args.methods:
        for side in sides:
            n = side * side
            if (method, n) in done:
                print("skip %s n=%d (already complete)" % (method, n)); continue
            if stopped:
                break
            Q, x0, E0, n_calls, E_cl = prepared[side]
            us0, calls0 = state["us"], state["calls"]
            state["max_cb"] = 0.0
            last = {"calls": 0, "e": E0}

            def progress(c, e, _last=last):
                _last["calls"], _last["e"] = c, e
                if c % 20 == 0:
                    print("    %s n=%d: call %d/%d  E=%.1f  qpu=%.1fs"
                          % (method, n, c, n_calls, e, state["us"] / 1e6), flush=True)

            solve_block = make_block_solver(qpu, target_graph, target_adj,
                                            args.chain_prefactor, args.num_reads, state, args.dry)
            t0 = time.time()
            complete, err = True, None
            try:
                E, _x, calls = METHODS[method](Q, args.B, x0, solve_block, n_calls,
                                               1000 + args.seed, progress)
            except StopBudget as ex:
                complete, err = False, str(ex)
                E, calls = last["e"], last["calls"]
                stopped = True
            except Exception as ex:  # embedding failure, network error, ...
                complete, err = False, "%s: %s" % (type(ex).__name__, ex)
                E, calls = last["e"], last["calls"]
                stopped = True
            rec = dict(method=method, n=n, side=side, seed=args.seed, B=args.B,
                       num_reads=args.num_reads, dry=bool(args.dry),
                       solver=(None if args.dry else qpu.solver.id),
                       n_calls_target=n_calls, calls_done=calls, complete=complete,
                       energy_start_pool=E0, energy_final=E,
                       classical_conditioning=E_cl,
                       qpu_time_s=(state["us"] - us0) / 1e6,
                       max_chain_break=state["max_cb"],
                       wall_s=round(time.time() - t0, 1), error=err)
            results = [r for r in results if not (r["method"] == method and r["n"] == n)]
            results.append(rec)
            with open(out, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=1)
            print("%s n=%d: E=%.1f (start %.1f) calls %d/%d  qpu %.1fs  max chain-break %.3f%s"
                  % (method, n, E, E0, calls, n_calls, rec["qpu_time_s"],
                     rec["max_chain_break"], "" if complete else "  [INCOMPLETE: %s]" % err),
                  flush=True)
    print("\ntotal QPU access time this run: %.1fs (cap %.0fs); saved -> %s"
          % (state["us"] / 1e6, args.max_seconds, out), flush=True)


if __name__ == "__main__":
    main()
