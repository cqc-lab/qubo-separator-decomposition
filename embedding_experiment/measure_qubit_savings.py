#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
measure_qubit_savings.py
========================

Quantify the *physical-qubit* benefit of the proposed QUBO decomposition by
minor-embedding onto a real QPU topology (Pegasus / Zephyr / Chimera) with
minorminer, and comparing:

    (A) FULL      : embed the entire N-variable QUBO interaction graph at once.
    (B) DECOMPOSED: embed each subproblem produced by the separator-conditioning
                    method separately (each has <= B logical variables).

The headline metric for the paper is the **maximum number of physical qubits
required in a single solver call**, because that is what must fit on the QPU.
If the FULL graph fails to embed within the time budget (or exceeds the QPU
qubit count) while every subproblem embeds comfortably, that is a direct,
quantitative demonstration of why decomposition is necessary -- exactly the
claim the current draft asserts but never measures.

Minor-embedding depends only on the *connectivity* of the interaction graph,
not on the QUBO coefficient values, so this script works purely on graph
structure.

--------------------------------------------------------------------------
Dependencies:  pip install minorminer dwave-networkx networkx numpy
--------------------------------------------------------------------------

Typical use
-----------
# Quick built-in demo on King's graphs, Advantage (Pegasus) target:
    python measure_qubit_savings.py --benchmark kings --sizes 25 35 50 \
        --budget 150 --target pegasus --timeout 60 --seeds 3

# Use YOUR method's real decomposition instead of the built-in one:
#   dump a JSON  {"nodes": [...all node ids...],
#                 "edges": [[i,j],...],
#                 "subproblems": [[node ids of piece 1], [piece 2], ...]}
# then:
    python measure_qubit_savings.py --from-json my_instance.json \
        --target pegasus --timeout 120 --seeds 5

Notes
-----
* The target is the *ideal* hardware graph. Real QPUs have ~5% inoperable
  qubits, so real embeddings are slightly harder -- report this as an
  optimistic (lower) bound on the qubit requirement.
* find_embedding is a stochastic heuristic. A FAILURE within the time budget
  is reported as "no embedding found within T s", which is itself a legitimate,
  citable result. Run several --seeds and report success rate + mean/std.
* Long chains (max_chain) degrade solution quality even when an embedding
  "fits", so it is reported alongside the qubit count.
"""

import argparse
import json
import statistics
import sys
import time
from itertools import product

import networkx as nx

try:
    import minorminer
    import dwave_networkx as dnx
except ImportError as e:  # pragma: no cover
    sys.exit(
        "Missing Ocean packages: %s\n"
        "Install with:  pip install minorminer dwave-networkx networkx numpy" % e
    )

import qubo_decompose  # reproduced multilevel nested dissection (paper's method)


# --------------------------------------------------------------------------- #
# 1. Source graphs (interaction graphs of the QUBO)
# --------------------------------------------------------------------------- #
def kings_graph(L):
    """L x L King's-graph interaction graph (degree up to 8). Nodes 0..L*L-1."""
    G = nx.Graph()
    G.add_nodes_from(range(L * L))
    idx = lambda r, c: r * L + c
    for r in range(L):
        for c in range(L):
            for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:  # 4 gives all 8 edges
                nr, nc = r + dr, c + dc
                if 0 <= nr < L and 0 <= nc < L:
                    G.add_edge(idx(r, c), idx(nr, nc))
    return G


def random_connected_graph(n, avg_degree, seed):
    """Connected random graph: spanning tree + random edges up to avg_degree.

    Mirrors Benchmark 2 in the draft (tree for connectivity, then fill to d*n/2).
    """
    import random

    rng = random.Random(seed)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    nodes = list(range(n))
    rng.shuffle(nodes)
    for i in range(1, n):  # random spanning tree
        G.add_edge(nodes[i], nodes[rng.randrange(i)])
    target_edges = int(round(avg_degree * n / 2))
    guard = 0
    while G.number_of_edges() < target_edges and guard < 50 * target_edges:
        u, v = rng.randrange(n), rng.randrange(n)
        if u != v:
            G.add_edge(u, v)
        guard += 1
    return G


# --------------------------------------------------------------------------- #
# 2. Built-in decomposition (illustrative nested dissection).
#    Replace with YOUR method's subproblems via --from-json for the paper.
# --------------------------------------------------------------------------- #
def geometric_nested_dissection_kings(L, budget):
    """Recursive geometric bisection of an L x L grid into pieces of size<=budget.

    Cuts the longer axis; the cut line of nodes is the vertex separator. Returns
    (subproblem_node_lists, separator_nodes). This is a fast, faithful stand-in
    for a small-separator nested dissection on structured (grid) graphs; it is
    NOT the paper's multilevel method -- use --from-json to plug that in.
    """
    idx = lambda r, c: r * L + c
    separator = set()
    pieces = []

    def rect_size(r0, r1, c0, c1):
        return (r1 - r0) * (c1 - c0)

    def recurse(r0, r1, c0, c1):
        if rect_size(r0, r1, c0, c1) <= budget:
            pieces.append([idx(r, c) for r in range(r0, r1) for c in range(c0, c1)])
            return
        if (r1 - r0) >= (c1 - c0):  # cut horizontally: separator row = rc
            rc = (r0 + r1) // 2
            for c in range(c0, c1):
                separator.add(idx(rc, c))
            recurse(r0, rc, c0, c1)
            recurse(rc + 1, r1, c0, c1)
        else:  # cut vertically: separator column = cc
            cc = (c0 + c1) // 2
            for r in range(r0, r1):
                separator.add(idx(r, cc))
            recurse(r0, r1, c0, cc)
            recurse(r0, r1, cc + 1, c1)

    recurse(0, L, 0, L)
    return pieces, separator


def kl_nested_dissection(G, budget, seed=0):
    """Generic nested dissection via Kernighan-Lin bisection (for arbitrary graphs).

    WARNING: O(n^2)-ish per level; slow for n in the thousands. Use --from-json
    with your own separator for large/dense instances.
    """
    separator = set()
    pieces = []

    def recurse(H):
        if H.number_of_nodes() <= budget:
            pieces.append(list(H.nodes()))
            return
        try:
            A, B = nx.algorithms.community.kernighan_lin_bisection(H, seed=seed)
        except Exception:
            pieces.append(list(H.nodes()))
            return
        cut = [(u, v) for u, v in H.edges() if (u in A) != (v in A)]
        sep = set()
        for u, v in cut:  # greedy vertex cover of the cut = a vertex separator
            if u not in sep and v not in sep:
                sep.add(v if v in B else u)
        separator.update(sep)
        for side in (A - sep, B - sep):
            H2 = H.subgraph(side)
            for comp in nx.connected_components(H2):
                recurse(H.subgraph(comp).copy())

    recurse(G.copy())
    return pieces, separator


# --------------------------------------------------------------------------- #
# 3. Embedding + metrics
# --------------------------------------------------------------------------- #
def make_target(name):
    name = name.lower()
    if name == "pegasus":  # D-Wave Advantage
        T = dnx.pegasus_graph(16)
    elif name == "zephyr":  # D-Wave Advantage2
        T = dnx.zephyr_graph(15)
    elif name == "chimera":  # D-Wave 2000Q
        T = dnx.chimera_graph(16)
    else:
        raise ValueError("unknown target %r (pegasus|zephyr|chimera)" % name)
    return T


def embed_metrics(source_G, target_G, tries, timeout, seed):
    """Return dict of embedding metrics for one attempt (or feasible=False)."""
    n_src = source_G.number_of_nodes()
    # Edgeless source (e.g. a singleton component left by the separator): every
    # variable trivially maps to one physical qubit. minorminer works on edge
    # lists and returns {} here, so handle it explicitly to avoid a false FAIL.
    if source_G.number_of_edges() == 0:
        return dict(feasible=True, logical=n_src, phys=n_src, max_chain=1,
                    mean_chain=1.0, seconds=0.0)
    t0 = time.time()
    emb = minorminer.find_embedding(
        list(source_G.edges()),
        target_G,
        tries=tries,
        timeout=timeout,
        random_seed=seed,
    )
    elapsed = time.time() - t0
    n_src = source_G.number_of_nodes()
    if not emb or len(emb) < n_src:
        return dict(feasible=False, logical=n_src, phys=None, max_chain=None,
                    mean_chain=None, seconds=elapsed)
    chains = list(emb.values())
    phys = sum(len(c) for c in chains)
    return dict(
        feasible=True,
        logical=n_src,
        phys=phys,
        max_chain=max(len(c) for c in chains),
        mean_chain=phys / len(chains),
        seconds=elapsed,
    )


def best_over_seeds(source_G, target_G, tries, timeout, seeds):
    """Try several seeds; return the best (fewest phys qubits) feasible result,
    plus the success rate across seeds."""
    results = [embed_metrics(source_G, target_G, tries, timeout, s) for s in seeds]
    feas = [r for r in results if r["feasible"]]
    success_rate = len(feas) / len(results)
    if not feas:
        best = dict(results[0])
        best["success_rate"] = success_rate
        return best
    best = min(feas, key=lambda r: r["phys"])
    best = dict(best)
    best["success_rate"] = success_rate
    return best


# --------------------------------------------------------------------------- #
# 4. Driver
# --------------------------------------------------------------------------- #
def analyze_instance(label, G, subproblems, target_G, target_name,
                     tries, timeout, seeds, full=True):
    """Embed the full graph and each subproblem; print + return a comparison."""
    Q = target_G.number_of_nodes()
    print("\n" + "=" * 72)
    print("INSTANCE: %s   | N=%d nodes, %d edges | target=%s (%d qubits)"
          % (label, G.number_of_nodes(), G.number_of_edges(), target_name, Q))
    print("=" * 72)

    row = dict(label=label, N=G.number_of_nodes(), edges=G.number_of_edges(),
               target=target_name, target_qubits=Q)

    # ---- (A) FULL -------------------------------------------------------- #
    if full:
        print("[A] FULL embedding of the whole graph ...", flush=True)
        f = best_over_seeds(G, target_G, tries, timeout, seeds)
        row["full"] = f
        if f["feasible"]:
            print("    feasible: %d physical qubits, max_chain=%d, mean_chain=%.2f, "
                  "success=%.0f%%, %.1fs"
                  % (f["phys"], f["max_chain"], f["mean_chain"],
                     100 * f["success_rate"], f["seconds"]))
        else:
            print("    NO EMBEDDING within %ds x %d seeds  <-- full problem infeasible"
                  % (timeout, len(seeds)))
    else:
        row["full"] = None
        print("[A] FULL embedding skipped (--no-full)")

    # ---- (B) DECOMPOSED -------------------------------------------------- #
    print("[B] DECOMPOSED: embedding %d subproblems (budget pieces) ..."
          % len(subproblems), flush=True)
    sub_results = []
    for i, nodes in enumerate(subproblems):
        subG = G.subgraph(nodes).copy()
        r = best_over_seeds(subG, target_G, tries, timeout, seeds)
        sub_results.append(r)
        tag = "ok " if r["feasible"] else "FAIL"
        print("    piece %2d/%2d  |V|=%3d  %s  phys=%s  max_chain=%s"
              % (i + 1, len(subproblems), subG.number_of_nodes(), tag,
                 r["phys"], r["max_chain"]))

    feas_sub = [r for r in sub_results if r["feasible"]]
    all_ok = len(feas_sub) == len(sub_results)
    per_call_max = max((r["phys"] for r in feas_sub), default=None)
    per_call_maxchain = max((r["max_chain"] for r in feas_sub), default=None)
    total_phys = sum((r["phys"] for r in feas_sub), 0)
    largest_piece = max(len(s) for s in subproblems)
    row["decomp"] = dict(
        n_pieces=len(subproblems),
        largest_piece=largest_piece,
        all_feasible=all_ok,
        per_call_max_phys=per_call_max,
        per_call_max_chain=per_call_maxchain,
        total_phys=total_phys,
    )

    print("    --> all pieces embeddable: %s | per-call max = %s qubits "
          "(max_chain=%s) | largest piece = %d vars"
          % (all_ok, per_call_max, per_call_maxchain, largest_piece))

    # ---- Verdict --------------------------------------------------------- #
    print("-" * 72)
    full_r = row["full"]
    if full_r is not None and per_call_max is not None:
        if not full_r["feasible"] and all_ok:
            print("  RESULT: full graph does NOT embed, but every subproblem does.")
            print("          Decomposition makes an otherwise-infeasible problem feasible.")
        elif full_r["feasible"] and all_ok:
            ratio = full_r["phys"] / per_call_max
            print("  RESULT: per-call physical qubits  %d (full)  ->  %d (decomposed)"
                  % (full_r["phys"], per_call_max))
            print("          = %.1fx reduction in single-call qubit demand "
                  "(chain %d -> %d)."
                  % (ratio, full_r["max_chain"], per_call_maxchain))
    return row


def build_subproblems(args, G):
    """Return list of node-lists for the decomposed pieces."""
    if args.decomp == "multilevel":  # reproduced paper method (default)
        pieces, sep = qubo_decompose.decompose(G, args.budget)
    elif args.benchmark == "kings" and args.decomp == "geometric":
        L = int(round(G.number_of_nodes() ** 0.5))
        pieces, sep = geometric_nested_dissection_kings(L, args.budget)
    else:
        pieces, sep = kl_nested_dissection(G, args.budget, seed=0)
    print("    decomposition (%s): %d pieces, separator |S|=%d (largest piece=%d)"
          % (args.decomp, len(pieces), len(sep), max(len(p) for p in pieces)))
    return pieces


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", choices=["kings", "random"], default="kings")
    ap.add_argument("--sizes", type=int, nargs="+", default=[25, 35],
                    help="kings: grid side lengths L (LxL vars). random: node counts n.")
    ap.add_argument("--degree", type=float, default=6.0,
                    help="random benchmark: target average degree")
    ap.add_argument("--budget", type=int, default=150,
                    help="max logical variables per solver call (piece size cap)")
    ap.add_argument("--decomp", choices=["multilevel", "geometric", "kl"],
                    default="multilevel",
                    help="decomposition: multilevel = reproduced paper method "
                    "(default); geometric = grid-only stand-in; kl = generic")
    ap.add_argument("--target", choices=["pegasus", "zephyr", "chimera"],
                    default="pegasus", help="QPU topology (pegasus=Advantage, "
                    "zephyr=Advantage2, chimera=2000Q)")
    ap.add_argument("--tries", type=int, default=10, help="minorminer tries per seed")
    ap.add_argument("--timeout", type=int, default=60,
                    help="minorminer timeout (seconds) per attempt")
    ap.add_argument("--seeds", type=int, default=3,
                    help="number of random seeds per embedding (report best + success rate)")
    ap.add_argument("--no-full", action="store_true",
                    help="skip the full-graph embedding (useful once it is known to fail)")
    ap.add_argument("--from-json", type=str, default=None,
                    help="JSON with {nodes, edges, subproblems} from YOUR method")
    ap.add_argument("--out", type=str, default=None, help="write results as JSON here")
    args = ap.parse_args()

    seeds = list(range(1, args.seeds + 1))
    target_G = make_target(args.target)
    print("Target %s has %d qubits, %d couplers."
          % (args.target, target_G.number_of_nodes(), target_G.number_of_edges()))

    rows = []

    if args.from_json:
        with open(args.from_json, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        G = nx.Graph()
        G.add_nodes_from(data["nodes"])
        G.add_edges_from(tuple(e) for e in data["edges"])
        subproblems = data["subproblems"]
        rows.append(analyze_instance(
            "from-json", G, subproblems, target_G, args.target,
            args.tries, args.timeout, seeds, full=not args.no_full))
    else:
        for s in args.sizes:
            if args.benchmark == "kings":
                G = kings_graph(s)
                label = "King %dx%d (%d vars)" % (s, s, s * s)
            else:
                G = random_connected_graph(s, args.degree, seed=42)
                label = "Random n=%d d=%.1f" % (s, args.degree)
            print("\n>>> building decomposition for %s ..." % label)
            subproblems = build_subproblems(args, G)
            rows.append(analyze_instance(
                label, G, subproblems, target_G, args.target,
                args.tries, args.timeout, seeds, full=not args.no_full))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=2)
        print("\nSaved results -> %s" % args.out)


if __name__ == "__main__":
    main()
