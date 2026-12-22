# Connected-block LNS on the King's graphs (Table 1 of the paper).
# Single-trajectory LNS with CONNECTED (breadth-first-grown) blocks of <= B variables, the same
# sub-solver settings as Sub (SA, 10 reads per call), and a call budget equal to Sub's stored call
# count on each King's instance (kings_experiment/results_atobefixed.ndjson).
#
#   python ctrl_bfs_lns.py <artifact_root> <sides, e.g. 25,35,50> [call_factor=1.0]
#
# Appends one record per instance to ctrl_bfs_lns_f<factor>.ndjson in the current directory.
# The records used in the paper are in results_connected_block.ndjson.
import json, os, sys, time
import numpy as np
A = sys.argv[1]; sides = [int(s) for s in sys.argv[2].split(",")]; factor = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
sys.path.insert(0, os.path.join(A, "core"))
import calculateGraph as cg
from calculateGraph import energy, clamp_subproblem, _make_piece_solver
from kingsGraph import build_kings_graph_qubo_uniform
B, NUM_READS = 150, 10
K = [json.loads(l) for l in open(os.path.join(A, "kings_experiment", "results_atobefixed.ndjson"), encoding="utf-8") if l.strip()]
ref = {(r["side"], r["inst_seed"]): r for r in K if r["subsolver"] == "sa"}

def qmat(inst, n):
    Q = np.zeros((n, n))
    for (u, v), c in inst.bqm.to_qubo()[0].items():
        a, b = sorted((u, v)); Q[a, b] += c
    return Q

def check_instance():
    # Optional sanity check: the regenerated instance equals the stored KP25S52 file
    # (only possible after run_kings.py has written kings_experiment/graph/).
    path = os.path.join(A, "kings_experiment", "graph", "KP25S52", "KP25S52_originGraph.txt")
    if not os.path.exists(path):
        print("instance check skipped (kings_experiment/graph/ not generated)", flush=True)
        return
    inst = build_kings_graph_qubo_uniform(25, seed=52, coef_range=100.0)
    Q = np.zeros((625, 625))
    for u, v, d in inst.G.edges(data=True):
        a, b = sorted((u, v)); Q[a, b] = d["b"]
    for v in inst.G.nodes: Q[v, v] = inst.G.nodes[v]["a"]
    F = np.zeros((625, 625))
    for line in open(path):
        c, i, j = line.split(); a, b = sorted((int(i), int(j))); F[a, b] += float(c)
    print("instance regeneration matches stored KP25S52 file:", np.allclose(Q, F), flush=True)

def build_Q(side, seed):
    inst = build_kings_graph_qubo_uniform(side, seed=seed, coef_range=100.0)
    n = side * side; Q = np.zeros((n, n))
    for u, v, d in inst.G.edges(data=True):
        a, b = sorted((u, v)); Q[a, b] = d["b"]
    for v in inst.G.nodes: Q[v, v] = inst.G.nodes[v]["a"]
    return Q

def bfs_block(adj, n, rng):
    s = int(rng.integers(n)); seen = {s}; order = [s]; i = 0
    while len(order) < B and i < len(order):
        nb = [u for u in adj[order[i]] if u not in seen]; rng.shuffle(nb)
        for u in nb:
            if len(order) >= B: break
            seen.add(u); order.append(u)
        i += 1
    return np.sort(np.array(order))

def run(side, seed, calls):
    Q = build_Q(side, seed); n = side * side
    W = (Q + Q.T) != 0; np.fill_diagonal(W, False)
    adj = [list(np.nonzero(W[v])[0]) for v in range(n)]
    rng = np.random.default_rng(7000 + seed)
    solve = _make_piece_solver(True, NUM_READS, False, [], base_seed=(1000 + seed) * 100000 + 90000)
    Qu = np.triu(Q, 1); dg = np.diag(Q).copy()
    x = rng.integers(0, 2, n).astype(int)
    t0 = time.perf_counter()
    for _ in range(calls):
        blk = bfs_block(adj, n, rng)
        Qb, blk = clamp_subproblem(Q, blk, x, Qu=Qu, dg=dg)
        e_old = energy(Qb, x[blk]); e_new, xb = solve(Qb)
        if e_new < e_old - 1e-12: x[blk] = xb
    return energy(Q, x), time.perf_counter() - t0

check_instance()
out = open("ctrl_bfs_lns_f%s.ndjson" % factor, "a")
for side in sides:
    for seed in range(52, 62):
        r = ref[(side, seed)]; calls = int(round(r["sub_calls"] * factor))
        e, t = run(side, seed, calls)
        rec = dict(side=side, seed=seed, calls=calls, CB=e, t=t, Sub=r["Sub"], LNS=r["LNS"], qbsolv=r["qbsolv"], Atobe=r["Atobe"], UNC=r["UNC"])
        out.write(json.dumps(rec) + "\n"); out.flush()
        print("side %d seed %d calls %d | CB-LNS %.1f | Sub %.1f (CB-Sub %+.1f) | Atobe %.1f qbsolv %.1f LNS %.1f UNC %.1f | %.0fs" % (
            side, seed, calls, e, r["Sub"], e - r["Sub"], r["Atobe"], r["qbsolv"], r["LNS"], r["UNC"], t), flush=True)
