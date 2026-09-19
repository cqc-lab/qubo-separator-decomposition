# -*- coding: utf-8 -*-
"""
kingsGraph.py (v5)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Generates a King's graph Ising spin glass instance by converting it to QUBO.

King's graph:
  On an n×n grid, each node connects to its 8-directional neighbors (up/down/left/right + 4 diagonals).
  The native topology of the Hitachi CMOS annealer. Being quasi-planar, a natural
  vertex separator (a middle row, size n) exists, making it friendly to partitioning algorithms.

Ising spin glass:
  E(s) = Σ_{(i,j)∈E} J_ij · s_i · s_j     (s_i ∈ {-1, +1})
  J_ij ~ Gaussian(0, 1)  (external magnetic field h_i = 0)

Ising → QUBO conversion (s = 2x - 1, x ∈ {0,1}):
  Q_ij = 4 · J_ij                                  (i < j)
  Q_ii = -2 · Σ_{j ∈ N(i)} J_ij                    (linear term)
  The constant term is an energy shift, so it is ignored.

Graph name: K{n}S{seed}  e.g.) K20S42 (20×20 grid, seed=42, 400 nodes total)
"""

import os
import numpy as np
import networkx as nx
import dimod

from generateGraph import BenchmarkInstance, save_instance   # reuse the save pipeline


def build_kings_graph_qubo_uniform(n_side, seed=None, coef_range=100.0):
    """
    [King's graph QUBO of the same 'kind' as in the paper]  Atobe–Tawada–Togawa, MWSCAS 2024,
    "A Novel Classical-Ising Hybrid Annealing Method with QUBO Model Cutting"
    Builds a King's graph QUBO of the **same family** as the instances in Section IV.
    ※ This is NOT a 'reproduction of the paper's instances' — see the caution below.

    Paper's original text (this is all that is specified about the coefficients):
      "The external magnetic field coefficients and interaction coefficients are
       set randomly so that they have the values from -100.0 to +100.0."

    ⚠️ Caution — what the paper does not specify (so this function is merely 'one reasonable implementation'):
      · Distribution: continuous uniform vs. integer uniform vs. some other distribution → unspecified
      · Whether the endpoints (-100, +100) are included, whether 0 is allowed → unspecified
      · Coefficient precision/rounding, RNG type/seed, coefficient generation order → unspecified
      Among these, this function uses the **continuous uniform distribution U(-100,+100)** as one choice.
      Therefore one must not judge the algorithms' superiority by comparing the 'absolute objective
      function values' of the paper's Table I against the results here. (The instances are different.)

    Graph naming convention (main_kings_paper.py): KP{n_side}S{seed}
    """
    rng = np.random.default_rng(seed)
    N = n_side * n_side
    G = nx.Graph()
    G.add_nodes_from(range(N))

    def idx(r, c):
        return r * n_side + c

    Q = {}
    # coupling term b_ij ~ U(-100, +100)  (King's graph: up/down/left/right + diagonal, 8 directions)
    for r in range(n_side):
        for c in range(n_side):
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < n_side and 0 <= nc < n_side:
                        u, v = idx(r, c), idx(nr, nc)
                        if u < v:                    # each pair only once
                            b = float(rng.uniform(-coef_range, coef_range))
                            G.add_edge(u, v, b=b, weight=abs(b))
                            Q[(u, v)] = b

    # linear term a_i ~ U(-100, +100)  — independent of the coupling terms
    for v in range(N):
        a = float(rng.uniform(-coef_range, coef_range))
        G.nodes[v]["a"] = a
        Q[(v, v)] = a

    G.graph["n_side"] = n_side
    G.graph["seed"] = seed
    G.graph["coef_range"] = coef_range
    G.graph["connected"] = nx.is_connected(G) if N else False
    G.graph["actual_degree"] = 2 * G.number_of_edges() / max(1, N)

    bqm = dimod.BinaryQuadraticModel.from_qubo(Q)
    return BenchmarkInstance(G=G, bqm=bqm)
