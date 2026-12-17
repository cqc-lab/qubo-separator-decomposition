# -*- coding: utf-8 -*-
"""
qpu_multi_instance.py - more King's instances on the QPU under one hard time cap
================================================================================
Extends the single-instance QPU study (seed 52) to further instances of the same
size, with exactly the protocol of qpu_validation.py / qpu_hybrid_baseline.py:

  ours    classical pool -> separator + confidence fixing -> conditioning with every
          piece solved on the QPU (qpu_validation.make_conditioning_piece_solver)
  qbsolv  same pool best x0, the same number of QPU calls, impact-ordered blocks
  lns     same pool best x0, the same number of QPU calls, random blocks

Jobs run in the order given by --plan ("method:side:seed", comma separated).  A
persistent ledger (qpu_multi_ledger.json) accumulates the QPU access time over ALL
invocations of this script, and no QPU call is submitted once the ledger is within
one call of --cap-seconds.  An instance (ours + qbsolv) is only started if the
estimated cost of both fits in what is left; the first instance that does not fit
ends the run (instances are taken in order, none is skipped in favour of a cheaper
one).

Never touches qpu_results.json / qpu_wholegraph.json / qpu_hybrid.json.
Results -> qpu_multi.json (qpu_multi_dry.json with --dry: classical Tabu, 0 QPU time).

    python qpu_multi_instance.py --validate          # 0 QPU time: prepare() reproduces seed 52
    python qpu_multi_instance.py --dry               # 0 QPU time: exact call counts
    python qpu_multi_instance.py --check             # 0 QPU time: connect, print solver
    python qpu_multi_instance.py --cap-seconds 140   # real run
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

import qpu_validation as qv  # noqa: E402
import qpu_hybrid_baseline as hb  # noqa: E402
from calculateGraph import (  # noqa: E402
    find_separator, collect_good_solutions_budgeted, select_fixed_by_budget,
    condition_solve, energy, _make_piece_solver,
)

HERE = os.path.dirname(os.path.abspath(__file__))
LEDGER = os.path.join(HERE, "qpu_multi_ledger.json")
DEFAULT_PLAN = ("lns:50:52,ours:50:53,qbsolv:50:53,ours:50:54,qbsolv:50:54,"
                "ours:50:55,qbsolv:50:55,ours:50:56,qbsolv:50:56")
ONE_CALL_US = 0.30e6          # upper bound assumed for a single QPU call (cap margin)


class CapReached(Exception):
    pass


# --------------------------------------------------------------------------- #
# classical part: same calls and seeds as qv.decompose_and_solve_classically,
# in one pass, also keeping the pool best x0 (needed by the baselines)
# --------------------------------------------------------------------------- #
def prepare(side, seed, B, max_free=12, pool_runs=20, n_good=10):
    cache = os.path.join(HERE, "graph", "multi_cache_L%d_S%d_B%d.npz" % (side, seed, B))
    Q = qv.build_Q_kings(side, seed)
    if os.path.exists(cache):
        z = np.load(cache)
        fixed = {int(k): int(v) for k, v in zip(z["fixed_k"], z["fixed_v"])}
        return dict(Q=Q, sep=[int(v) for v in z["sep"]], fixed=fixed,
                    x0=z["x0"].astype(int), E0=float(z["E0"]), n_calls=int(z["n_calls"]),
                    E_classical=float(z["E_classical"]), pieces=int(z["pieces"]))
    algo = 1000 + seed
    sep, _comps = find_separator(Q, B, seed=algo)
    sp_pool = _make_piece_solver(True, 10, True, [], base_seed=algo * 100000 + 1000)
    good_xs, good_Es, _t, _nm, _nc = collect_good_solutions_budgeted(
        Q, budget=B, solve_piece=sp_pool, pool_runs=pool_runs, n_good=n_good, seed=algo)
    fixed, _free, _freq, _nb, _ncf = select_fixed_by_budget(
        Q, sep, good_xs, max_free=max_free, max_calls=200000)
    sp_cond = _make_piece_solver(True, 10, True, [], base_seed=algo * 100000 + 3000)
    E_classical, _x, stats = condition_solve(Q, sep, sp_cond, fixed=fixed,
                                             max_free=max_free)
    x0 = np.array(good_xs[0], dtype=int)
    E0 = float(good_Es[0])
    assert abs(energy(Q, x0) - E0) < 1e-6
    sep = [int(v) for v in sep]
    np.savez(cache, sep=np.array(sep), fixed_k=np.array(list(fixed.keys()), dtype=int),
             fixed_v=np.array(list(fixed.values()), dtype=int), x0=x0, E0=E0,
             n_calls=int(stats["piece_solves"]), E_classical=float(E_classical),
             pieces=int(stats["num_components"]))
    return dict(Q=Q, sep=sep, fixed={int(k): int(v) for k, v in fixed.items()}, x0=x0,
                E0=E0, n_calls=int(stats["piece_solves"]),
                E_classical=float(E_classical), pieces=int(stats["num_components"]))


def load_ledger():
    if os.path.exists(LEDGER):
        with open(LEDGER, encoding="utf-8") as f:
            return json.load(f)
    return dict(used_us=0.0, calls=0)


def save_ledger(led):
    tmp = LEDGER + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(led, f)
    os.replace(tmp, LEDGER)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="classical Tabu instead of the QPU")
    ap.add_argument("--check", action="store_true", help="connect, print the solver, exit")
    ap.add_argument("--validate", action="store_true",
                    help="0 QPU time: prepare(50, 52) must reproduce the recorded seed-52 values")
    ap.add_argument("--solver", default="Advantage_system6")
    ap.add_argument("--num-reads", type=int, default=1000)
    ap.add_argument("--cap-seconds", type=float, default=140.0,
                    help="hard cap on the cumulative QPU access time in the ledger")
    ap.add_argument("--chain-prefactor", type=float, default=1.0)
    ap.add_argument("--B", type=int, default=150)
    ap.add_argument("--plan", default=DEFAULT_PLAN)
    args = ap.parse_args()

    if args.validate:
        t0 = time.time()
        p = prepare(50, 52, args.B)
        z = np.load(os.path.join(HERE, "graph", "hybrid_cache_L50_S52_B150.npz"))
        print("prepare(50,52): |S|=%d pieces=%d E0=%.4f n_calls=%d E_classical=%.4f (%.0fs)"
              % (len(p["sep"]), p["pieces"], p["E0"], p["n_calls"], p["E_classical"],
                 time.time() - t0))
        print("recorded      : |S|=368 pieces=20 E0=%.4f n_calls=%d E_classical=%.4f"
              % (float(z["E0"]), int(z["n_calls"]), float(z["E_classical"])))
        ok = (len(p["sep"]) == 368 and p["pieces"] == 20
              and abs(p["E0"] - float(z["E0"])) < 1e-6
              and p["n_calls"] == int(z["n_calls"])
              and abs(p["E_classical"] - float(z["E_classical"])) < 1e-6
              and np.array_equal(p["x0"], z["x0"].astype(int)))
        print("VALIDATION %s" % ("PASSED" if ok else "FAILED"))
        return

    jobs = []
    for tok in args.plan.split(","):
        m, side, seed = tok.strip().split(":")
        jobs.append((m, int(side), int(seed)))

    out = os.path.join(HERE, "qpu_multi%s.json" % ("_dry" if args.dry else ""))
    results = json.load(open(out, encoding="utf-8")) if os.path.exists(out) else []
    done = {(r["method"], r["side"], r["seed"]) for r in results if r.get("complete")}

    led = load_ledger()
    cap_us = args.cap_seconds * 1e6
    qpu = target_graph = target_adj = None
    if not args.dry:
        from dwave.system import DWaveSampler
        import networkx as nx
        print("connecting to a QPU solver matching '%s' ..." % args.solver, flush=True)
        qpu = DWaveSampler(solver=dict(name__contains=args.solver, qpu=True))
        print("  solver: %s  (%d working qubits, %d couplers)"
              % (qpu.solver.id, len(qpu.nodelist), len(qpu.edgelist)), flush=True)
        print("  ledger: %.2fs used so far, cap %.0fs" % (led["used_us"] / 1e6,
                                                         args.cap_seconds), flush=True)
        if args.check:
            return
        target_graph = nx.Graph()
        target_graph.add_nodes_from(qpu.nodelist)
        target_graph.add_edges_from(qpu.edgelist)
        target_adj = {q: set(target_graph.neighbors(q)) for q in target_graph.nodes}

        # every QPU call of every method goes through this guard
        _orig_factory = qv._make_qpu_piece_solver

        def guarded_factory(qpu_, tg_, ta_, cp_):
            raw = _orig_factory(qpu_, tg_, ta_, cp_)

            def solve(Qb, num_reads):
                if led["used_us"] + ONE_CALL_US > cap_us:
                    raise CapReached("ledger %.2fs is within one call of the %.0fs cap"
                                     % (led["used_us"] / 1e6, args.cap_seconds))
                x, cb, us = raw(Qb, num_reads)
                if us > 0:
                    led["used_us"] += us
                    led["calls"] += 1
                    save_ledger(led)
                return x, cb, us
            return solve

        qv._make_qpu_piece_solver = guarded_factory

    # classical preparation of every instance in the plan (0 QPU time)
    prepared = {}
    for m, side, seed in jobs:
        if (side, seed) in prepared:
            continue
        t0 = time.time()
        if m == "lns" and seed == 52:
            Q, x0, E0, n_calls, E_cl = hb.prepare(side, seed, args.B)
            prepared[(side, seed)] = dict(Q=Q, x0=x0, E0=E0, n_calls=n_calls,
                                          E_classical=E_cl)
        else:
            prepared[(side, seed)] = prepare(side, seed, args.B)
        p = prepared[(side, seed)]
        print("prepared n=%d seed=%d: pool best E0=%.1f, n_calls=%d, classical "
              "conditioning=%.1f (%.0fs)" % (side * side, seed, p["E0"], p["n_calls"],
                                             p["E_classical"], time.time() - t0), flush=True)

    rate = dict(ours=0.20e6, block=0.16e6)       # us per call, replaced by measurements
    meas = dict(ours=[0.0, 0], block=[0.0, 0])

    def est(kind, n_calls):
        return 1.05 * n_calls * rate[kind]

    stopped = False
    for idx, (m, side, seed) in enumerate(jobs):
        n = side * side
        if (m, side, seed) in done:
            print("skip %s n=%d seed=%d (already complete)" % (m, n, seed), flush=True)
            continue
        if stopped:
            break
        p = prepared[(side, seed)]
        kind = "ours" if m == "ours" else "block"
        if not args.dry:
            need = est(kind, p["n_calls"])
            if m == "ours":                       # an instance = ours + its qbsolv run
                partner = ("qbsolv", side, seed)
                if partner in jobs and partner not in done:
                    need += est("block", p["n_calls"])
            left = cap_us - led["used_us"]
            if need > left:
                print("STOP before %s n=%d seed=%d: estimated %.1fs needed, %.1fs left "
                      "under the cap" % (m, n, seed, need / 1e6, left / 1e6), flush=True)
                break

        state = dict(us=0.0, max_cb=0.0, calls=0, budget_us=1e18, cap_us=1e18)
        t0 = time.time()
        complete, err, E, calls = True, None, None, 0
        last = {"calls": 0, "e": p["E0"]}

        def progress(c, e, _last=last, _m=m, _n=n, _seed=seed, _p=p):
            _last["calls"], _last["e"] = c, e
            if c % 20 == 0:
                print("    %s n=%d seed=%d: call %d/%d  E=%.1f  ledger=%.1fs"
                      % (_m, _n, _seed, c, _p["n_calls"], e, led["used_us"] / 1e6),
                      flush=True)

        try:
            if m == "ours":
                solver = qv.make_conditioning_piece_solver(
                    qpu, target_graph, target_adj, args.chain_prefactor, args.num_reads,
                    state, args.dry)
                _E, x_q, _st = condition_solve(p["Q"], p["sep"], solver, fixed=p["fixed"],
                                               max_free=12)
                E = float(energy(p["Q"], np.asarray(x_q, dtype=int)))
                calls = state["calls"]
            else:
                solve_block = hb.make_block_solver(qpu, target_graph, target_adj,
                                                   args.chain_prefactor, args.num_reads,
                                                   state, args.dry)
                E, _x, calls = hb.METHODS[m](p["Q"], args.B, p["x0"], solve_block,
                                             p["n_calls"], 1000 + seed, progress)
                E = float(E)
        except CapReached as ex:
            complete, err, stopped = False, str(ex), True
            E, calls = (None if m == "ours" else last["e"]), state["calls"]
        except Exception as ex:                   # embedding failure, network error, ...
            complete, err, stopped = False, "%s: %s" % (type(ex).__name__, ex), True
            E, calls = (None if m == "ours" else last["e"]), state["calls"]

        if not args.dry and state["calls"]:
            meas[kind][0] += state["us"]
            meas[kind][1] += state["calls"]
            rate[kind] = meas[kind][0] / meas[kind][1]
        rec = dict(method=m, n=n, side=side, seed=seed, B=args.B,
                   num_reads=args.num_reads, dry=bool(args.dry),
                   solver=(None if args.dry else qpu.solver.id),
                   n_calls_target=p["n_calls"], calls_done=int(calls), complete=complete,
                   energy_start_pool=p["E0"], energy_final=E,
                   classical_conditioning=p["E_classical"],
                   qpu_time_s=state["us"] / 1e6, max_chain_break=state["max_cb"],
                   ledger_after_s=led["used_us"] / 1e6,
                   wall_s=round(time.time() - t0, 1), error=err)
        results = [r for r in results
                   if not (r["method"] == m and r["side"] == side and r["seed"] == seed)]
        results.append(rec)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
        print("%s n=%d seed=%d: E=%s (pool %.1f, classical conditioning %.1f) calls %d/%d  "
              "qpu %.2fs  max chain-break %.3f  ledger %.2fs%s"
              % (m, n, seed, "%.1f" % E if E is not None else "-", p["E0"],
                 p["E_classical"], calls, p["n_calls"], rec["qpu_time_s"],
                 rec["max_chain_break"], led["used_us"] / 1e6,
                 "" if complete else "  [INCOMPLETE: %s]" % err), flush=True)

    print("\nledger: %.2fs of QPU access time used in total (cap %.0fs); saved -> %s"
          % (led["used_us"] / 1e6, args.cap_seconds, out), flush=True)


if __name__ == "__main__":
    main()
