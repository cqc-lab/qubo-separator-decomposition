# Connected-block LNS on the random graphs and the public benchmarks (Tables 2 and 3, S4 Table).
# Same algorithm and settings as ctrl_bfs_lns.py (King's graphs): a single trajectory, blocks
# of at most B = 150 variables grown breadth-first from a random start vertex, SA sub-solver
# with 10 reads per call, updates accepted only if they lower the energy. The call budget of
# every run is Sub's stored call count for the same instance and run:
#   random     random_experiment/results_random_sa.ndjson            (one run per instance)
#   bench      benchmark_experiment/results/<instance>/results.ndjson (restart pool, SA, all runs)
#
#   python control_connected_block/ctrl_bfs_lns_ext.py random out.ndjson [--shard I N] [--only KEY ...]
#   python control_connected_block/ctrl_bfs_lns_ext.py bench  out.ndjson [--shard I N] [--only NAME ...]
#
# Appends one record per run to the output file and skips keys already in it, so several
# shards can run in parallel. The records used in the paper are in results_ext_random.ndjson
# and results_ext_bench.ndjson.
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import instance_files as inst  # noqa: E402
from calculateGraph import energy, clamp_subproblem, _make_piece_solver  # noqa: E402

B, NUM_READS = 150, 10
ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["random", "bench"])
ap.add_argument("out")
ap.add_argument("--shard", type=int, nargs=2, default=[0, 1], metavar=("I", "N"))
ap.add_argument("--only", nargs="+", default=None,
                help="random: record keys such as N1000K2S42; bench: instance names such as G11")
args = ap.parse_args()
MODE, OUT = args.mode, args.out
SHARD, NSHARDS = args.shard


def load_q(path, n):
    Q = np.zeros((n, n))
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            c, i, j = line.split()
            a, b = sorted((int(i), int(j)))
            Q[a, b] += float(c)
    return Q


def bfs_block(adj, n, rng):
    s = int(rng.integers(n))
    seen = {s}
    order = [s]
    i = 0
    while len(order) < B and i < len(order):
        nb = [u for u in adj[order[i]] if u not in seen]
        rng.shuffle(nb)
        for u in nb:
            if len(order) >= B:
                break
            seen.add(u)
            order.append(u)
        i += 1
    return np.sort(np.array(order))


def run(Q, calls, algo_seed):
    n = Q.shape[0]
    W = (Q + Q.T) != 0
    np.fill_diagonal(W, False)
    adj = [list(np.nonzero(W[v])[0]) for v in range(n)]
    rng = np.random.default_rng([int(algo_seed), 77])
    solve = _make_piece_solver(True, NUM_READS, False, [], base_seed=algo_seed * 100000 + 90000)
    Qu = np.triu(Q, 1)
    dg = np.diag(Q).copy()
    x = rng.integers(0, 2, n).astype(int)
    t0 = time.perf_counter()
    for _ in range(calls):
        blk = bfs_block(adj, n, rng)
        Qb, blk = clamp_subproblem(Q, blk, x, Qu=Qu, dg=dg)
        e_old = energy(Qb, x[blk])
        e_new, xb = solve(Qb)
        if e_new < e_old - 1e-12:
            x[blk] = xb
    return energy(Q, x), time.perf_counter() - t0


def done_keys():
    keys = set()
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    keys.add(json.loads(line)["key"])
    return keys


def emit(rec):
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print("%-22s calls %5d | CB %.3f | Sub %.3f (CB-Sub %+.3f) | qbsolv %.3f LNS %.3f UNC %.3f | %.0fs"
          % (rec["key"], rec["calls"], rec["CB"], rec["Sub"], rec["CB"] - rec["Sub"],
             rec["qbsolv"], rec["LNS"], rec["UNC"], rec["t"]), flush=True)


seen = done_keys()
if MODE == "random":
    src = os.path.join(inst.RANDOM_DIR, "results_random_sa.ndjson")
    recs = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    recs = [r for r in recs if r.get("ok")]
    recs.sort(key=lambda r: (r["seed"], r["degree"]))
    for idx, r in enumerate(recs):
        if idx % NSHARDS != SHARD:
            continue
        name = inst.random_name(r["n"], r["degree"], r["seed"])
        if name in seen or (args.only and name not in args.only):
            continue
        path = inst.random_file(r["n"], r["degree"], r["seed"])[1]
        Q = load_q(path, r["n"])
        e, t = run(Q, int(r["sub_calls"]), r["algo_seed"])
        emit(dict(key=name, degree=r["degree"], seed=r["seed"], calls=int(r["sub_calls"]), CB=e, t=t,
                  Sub=r["Sub"], Full=r["Full"], qbsolv=r["qbsolv"], LNS=r["LNS"], UNC=r["UNC"]))
else:
    hdir = os.path.join(inst.BENCH_DIR, "results")
    for idx, name in enumerate(sorted(os.listdir(hdir))):
        if idx % NSHARDS != SHARD or (args.only and name not in args.only):
            continue
        fp = os.path.join(hdir, name, "results.ndjson")
        if not os.path.exists(fp):
            continue
        recs = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
        recs = [r for r in recs if r.get("ok") and r.get("subsolver", "sa") == "sa"]
        Q = None
        for r in sorted(recs, key=lambda r: r["run"]):
            key = "%s#%d" % (name, r["run"])
            if key in seen:
                continue
            if Q is None:
                Q = load_q(inst.bench_file(name), r["n"])
            # Sub = raw conditioning result (Sub_cond), as in the paper
            e, t = run(Q, int(r["sub_calls"]), r["algo_seed"])
            emit(dict(key=key, name=name, run=r["run"], n=r["n"], calls=int(r["sub_calls"]), CB=e, t=t,
                      Sub=r.get("Sub_cond", r["Sub"]), Full=r["Full"], qbsolv=r["qbsolv"], LNS=r["LNS"],
                      UNC=r["UNC"]))
