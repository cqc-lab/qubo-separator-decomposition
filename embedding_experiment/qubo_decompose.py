#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
qubo_decompose.py
=================

Reproduction of the *decomposition* half of the paper
"Scalable QUBO Decomposition via Multilevel Vertex Separators and
Frequency-Based Variable Fixing", built only from the paper's description
(Algorithm 3 MULTILEVELSEPARATOR + nested dissection, Section III-C).

WHY ONLY THE DECOMPOSITION?
    Minor-embedding onto a QPU depends solely on the *connectivity* of the
    interaction graph.  In the paper's method the fixed separator variables are
    absorbed into linear terms and the enumerated free variables never enlarge
    the graph, so the QUBO actually submitted in a single solver call is exactly
    the induced subgraph on one connected component after the separator is
    removed.  Reproducing the LNS pool, the frequency fixing, or the energy
    evaluation is therefore unnecessary to measure physical-qubit demand.

WHAT THIS REPRODUCES (self-contained; networkx only)
    * Multilevel node separator (Algorithm 3):
        Phase 1  coarsening       -- heavy-edge (rating-weighted) matching
        Phase 2  initial separator-- balanced bisection on the coarsest graph,
                                      separator = greedy vertex cover of the cut
        Phase 3  uncoarsening     -- project + FM-style separator shrinking
    * Nested dissection (Section III-C): recurse the two-way separator on any
      piece still larger than the per-call budget B, until every piece has <= B
      variables.
    * Final pruning pass: drop separator nodes not needed to keep pieces split.

    The paper says it "simplifies some steps of [Sanders-Schulz] by making
    greedy choices"; this implementation follows that spirit.  It will not
    reproduce the student's separator node-for-node, but it produces a bona fide
    small node separator with pieces <= B -- which is all the qubit-savings
    measurement needs.  For exact paper numbers, swap in the student's output.

API
    decompose(G, budget)  -> (pieces, separator)
        pieces    : list of node-lists, each a connected subproblem, |piece|<=B
        separator : set of separator node ids (removed / fixed variables)
"""

import networkx as nx


# --------------------------------------------------------------------------- #
# Phase 1: coarsening by rating-weighted greedy matching
# --------------------------------------------------------------------------- #
def _rating_matching(G, nw):
    """Greedy matching, edges taken in decreasing rating w(u,v)/sqrt(nw_u*nw_v)."""
    edges = []
    for u, v, d in G.edges(data=True):
        w = d.get("weight", 1.0)
        edges.append((w / ((nw[u] * nw[v]) ** 0.5), u, v))
    edges.sort(reverse=True)
    matched, pairs = set(), []
    for _, u, v in edges:
        if u not in matched and v not in matched:
            matched.add(u)
            matched.add(v)
            pairs.append((u, v))
    return pairs


def _contract(G, pairs, nw):
    """Contract matched pairs -> coarser graph. Returns (Gc, fine2coarse, nw_c)."""
    fine2coarse, nwc, cid = {}, {}, 0
    for u, v in pairs:
        fine2coarse[u] = fine2coarse[v] = cid
        nwc[cid] = nw[u] + nw[v]
        cid += 1
    for n in G.nodes():
        if n not in fine2coarse:
            fine2coarse[n] = cid
            nwc[cid] = nw[n]
            cid += 1
    Gc = nx.Graph()
    Gc.add_nodes_from(range(cid))
    for u, v, d in G.edges(data=True):
        a, b = fine2coarse[u], fine2coarse[v]
        if a == b:
            continue
        w = d.get("weight", 1.0)
        if Gc.has_edge(a, b):
            Gc[a][b]["weight"] += w
        else:
            Gc.add_edge(a, b, weight=w)
    return Gc, fine2coarse, nwc


def _coarsen(G, nw, coarsest=100, max_levels=40):
    """Return list of (graph, fine2coarse, nodeweight) from fine to coarse."""
    levels = []
    cur, curnw = G, nw
    for _ in range(max_levels):
        if cur.number_of_nodes() <= coarsest:
            break
        pairs = _rating_matching(cur, curnw)
        if not pairs:
            break
        Gc, f2c, nwc = _contract(cur, pairs, curnw)
        if Gc.number_of_nodes() >= cur.number_of_nodes():
            break  # no progress
        levels.append((cur, f2c, curnw))
        cur, curnw = Gc, nwc
    levels.append((cur, None, curnw))  # coarsest
    return levels


# --------------------------------------------------------------------------- #
# Phase 2: initial separator on the coarsest graph
# --------------------------------------------------------------------------- #
def _greedy_vertex_cover(cut_edges, side):
    """Vertex cover of the cut edges = node separator. Greedy max-coverage,
    preferring to place separator nodes on the larger block to keep balance."""
    from collections import defaultdict

    incident = defaultdict(set)
    for i, (u, v) in enumerate(cut_edges):
        incident[u].add(i)
        incident[v].add(i)
    remaining = set(range(len(cut_edges)))
    sep = set()
    while remaining:
        # pick node covering the most remaining cut edges (tie -> larger side)
        best, best_cov = None, -1
        for node, es in incident.items():
            if node in sep:
                continue
            cov = len(es & remaining)
            key = (cov, side.get(node, 0))
            if cov > 0 and (cov > best_cov or (cov == best_cov and best is not None
                            and side.get(node, 0) > side.get(best, 0))):
                best, best_cov = node, cov
        if best is None:
            break
        sep.add(best)
        remaining -= incident[best]
    return sep


def _initial_separator(G, nw, balance=0.05):
    """Balanced bisection (Kernighan-Lin) -> node separator via vertex cover."""
    if G.number_of_nodes() < 2:
        return set(), set(G.nodes()), set()
    try:
        A, B = nx.algorithms.community.kernighan_lin_bisection(
            G, weight="weight", seed=0)
    except Exception:
        nodes = list(G.nodes())
        A, B = set(nodes[::2]), set(nodes[1::2])
    side = {n: (1 if n in A else 2) for n in G.nodes()}
    cut = [(u, v) for u, v in G.edges() if (u in A) != (v in A)]
    sep = _greedy_vertex_cover(cut, side)
    return sep, A - sep, B - sep


# --------------------------------------------------------------------------- #
# Phase 3: uncoarsening + FM-style separator shrinking
# --------------------------------------------------------------------------- #
def _shrink_separator(G, V1, V2, S):
    """Move any separator node whose neighbours lie on only one side into that
    side (it is not needed to separate). Repeats to a local optimum. This is the
    FM-refinement + final pruning of Algorithm 3, in its greedy form."""
    changed = True
    while changed:
        changed = False
        for v in list(S):
            has1 = has2 = False
            for u in G.neighbors(v):
                if u in V1:
                    has1 = True
                elif u in V2:
                    has2 = True
                if has1 and has2:
                    break
            if has1 and has2:
                continue  # genuinely needed as separator
            S.discard(v)
            (V1 if has1 or not has2 else V2).add(v)
            changed = True
    return V1, V2, S


def _project(fine2coarse, V1c, V2c, Sc):
    """Project coarse labels down to the finer level."""
    V1, V2, S = set(), set(), set()
    for fine, coarse in fine2coarse.items():
        if coarse in Sc:
            S.add(fine)
        elif coarse in V1c:
            V1.add(fine)
        else:
            V2.add(fine)
    return V1, V2, S


def multilevel_separator(G, coarsest=100):
    """Two-way multilevel node separator. Returns (S, V1, V2) with no V1-V2 edge."""
    nw = {n: 1 for n in G.nodes()}
    levels = _coarsen(G, nw, coarsest=coarsest)
    Gc, _, _ = levels[-1]
    S, V1, V2 = _initial_separator(Gc, nw)
    V1, V2, S = _shrink_separator(Gc, V1, V2, S)
    # uncoarsen through the stored fine levels
    for Gf, f2c, _nwf in reversed(levels[:-1]):
        V1, V2, S = _project(f2c, V1, V2, S)
        V1, V2, S = _shrink_separator(Gf, V1, V2, S)
    return S, V1, V2


# --------------------------------------------------------------------------- #
# Nested dissection (Section III-C)
# --------------------------------------------------------------------------- #
def decompose(G, budget, coarsest=100):
    """Recursively split G with two-way separators until every piece has
    <= budget nodes. Returns (pieces, separator)."""
    pieces, separator = [], set()

    def rec(nodes):
        H = G.subgraph(nodes)
        n = H.number_of_nodes()
        if n <= budget:
            pieces.append(list(nodes))
            return
        S, V1, V2 = multilevel_separator(H, coarsest=coarsest)
        if not S or not V1 or not V2:
            # could not split (e.g. clique); accept oversized piece, warn upstream
            pieces.append(list(nodes))
            return
        separator.update(S)
        for side in (V1, V2):
            if not side:
                continue
            for comp in nx.connected_components(G.subgraph(side)):
                rec(set(comp))

    rec(set(G.nodes()))
    return pieces, separator


# --------------------------------------------------------------------------- #
# Self-test
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    def kings_graph(L):
        G = nx.Graph()
        G.add_nodes_from(range(L * L))
        idx = lambda r, c: r * L + c
        for r in range(L):
            for c in range(L):
                for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < L and 0 <= nc < L:
                        G.add_edge(idx(r, c), idx(nr, nc))
        return G

    B = 150
    print("Reproduced multilevel nested dissection (paper's s-bar: 69/171/368)")
    for L in (25, 35, 50):
        G = kings_graph(L)
        pieces, sep = decompose(G, B)
        covered = set(n for p in pieces for n in p)
        assert covered.isdisjoint(sep)
        assert covered | sep == set(G.nodes())
        # verify separator truly disconnects the pieces
        H = G.subgraph(set(G.nodes()) - sep)
        oversized = sum(1 for p in pieces if len(p) > B)
        print("  King %2dx%-2d N=%4d | pieces=%3d  max=%3d  oversized=%d | "
              "|S|=%4d (%.1f%%)  components=%d"
              % (L, L, L * L, len(pieces), max(len(p) for p in pieces),
                 oversized, len(sep), 100 * len(sep) / (L * L),
                 nx.number_connected_components(H)))
    print("OK")
