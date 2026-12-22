# Internal coupling fraction of a block: of all couplings incident to the block's variables,
# the fraction whose other end is also in the block (sum of in-block degrees / sum of degrees).
# Breadth-first blocks as in the connected-block control (<= 150 variables, random start, random
# neighbour order) against uniform random blocks of the size used by random-block LNS.
# Table 4 of the paper. Needs no solver; the stored output is block_stats.json
# (label, mean degree, breadth-first block, random block).
#   python control_connected_block/block_stats.py
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import instance_files as inst  # noqa: E402
from kingsGraph import build_kings_graph_qubo_uniform
B, NBLK = 150, 100

def adj_from_file(path, n):
    adj = [set() for _ in range(n)]
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        _, i, j = line.split()
        i, j = int(i), int(j)
        if i != j:
            adj[i].add(j); adj[j].add(i)
    return [sorted(a) for a in adj]

def bfs_block(adj, n, rng):
    s = int(rng.integers(n)); seen = {s}; order = [s]; i = 0
    while len(order) < B and i < len(order):
        nb = [u for u in adj[order[i]] if u not in seen]; rng.shuffle(nb)
        for u in nb:
            if len(order) >= B: break
            seen.add(u); order.append(u)
        i += 1
    return order

def stats(adj, rng):
    n = len(adj); deg = np.array([len(a) for a in adj])
    f = []
    for _ in range(NBLK):
        blk = bfs_block(adj, n, rng); s = set(blk)
        f.append(sum(sum(1 for u in adj[v] if u in s) for v in blk) / deg[blk].sum())
    b = int(np.ceil(n / np.ceil(n / B)))            # block size of a random partition pass
    return np.mean(f), (b - 1) / (n - 1), deg.mean()

rng = np.random.default_rng(20261222)
out = []
def report(label, adjs):
    r = np.array([stats(a, rng) for a in adjs])
    out.append((label, r[:, 2].mean(), r[:, 0].mean(), r[:, 1].mean()))
    print("%-26s mean degree %5.2f | BFS block %.3f | random block %.3f | ratio %.1f" % (label, r[:, 2].mean(), r[:, 0].mean(), r[:, 1].mean(), r[:, 0].mean() / r[:, 1].mean()), flush=True)

for side in (25, 35, 50):
    adjs = []
    for seed in range(52, 62):
        G = build_kings_graph_qubo_uniform(side, seed=seed, coef_range=100.0).G
        adjs.append([sorted(G.neighbors(v)) for v in range(side * side)])
    report("King's %d" % (side * side), adjs)
for d in (2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30):
    report("random d=%d" % d, [adj_from_file(inst.random_file(1000, d, s)[1], 1000) for s in range(42, 52)])
bn = {"G11": 800, "G12": 800, "G13": 800, "G32": 2000, "G33": 2000, "G34": 2000, "G48": 3000, "G49": 3000, "G50": 3000,
      "G14": 800, "G15": 800, "G16": 800, "G17": 800, "G18": 800, "G19": 800, "G20": 800, "G21": 800, "G51": 1000, "G52": 1000, "G53": 1000, "G54": 1000,
      "toruspm3-8-50": 512, "torusg3-8": 512}
def bfile(k): return inst.bench_file(k)
report("2D torus (9 graphs)", [adj_from_file(bfile(k), bn[k]) for k in ("G11", "G12", "G13", "G32", "G33", "G34", "G48", "G49", "G50")])
report("planar-type (12 graphs)", [adj_from_file(bfile(k), bn[k]) for k in ["G%d" % i for i in list(range(14, 22)) + [51, 52, 53, 54]]])
report("3D torus (2 graphs)", [adj_from_file(bfile(k), bn[k]) for k in ("toruspm3-8-50", "torusg3-8")])
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "block_stats.json"), "w"), indent=1)
