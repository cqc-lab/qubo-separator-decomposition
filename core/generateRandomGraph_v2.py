# -*- coding: utf-8 -*-
"""
generateRandomGraph_v2.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Usage:
  python generateRandomGraph_v2.py <n_nodes> <degree>

  e.g. python generateRandomGraph_v2.py 300 3

  → Unlike v1, takes the **average degree** instead of a density.
  → Generates a connected random graph with a fixed number of edges so that the
    average degree over all nodes matches the input.
  → Saves it under graph/N{nodes}K{degree}S{seed}/.
  → If RUN_EXPERIMENT=True, runs the Full vs Sub experiment right after generation.

Graph generation (same procedure as v1; only the edge count differs):
  1. The target number of edges is

       target_edges = round(DEGREE × N_NODES / 2)

     (in an undirected graph the average degree is 2 × edges / nodes, so fixing
      the edge count to this value fixes the average degree to DEGREE.)

  2. N_NODES - 1 edges forming a random spanning tree are created first, so that
     every node is connected.

  3. The node pairs not yet connected are shuffled and edges are added until the
     target edge count is reached.

Therefore:
  - The number of nodes is exactly N_NODES.
  - The number of edges equals target_edges exactly.
  - The average degree is 2 × target_edges / N_NODES, which matches the requested
    DEGREE up to rounding.
  - The graph is always connected.

Note:
  A connected graph needs at least N_NODES - 1 edges, so the smallest average degree
  a connected graph can have is

      minimum_degree = 2 × (N_NODES - 1) / N_NODES  ≈ 2

  e.g.
      N_NODES = 150
      minimum average degree ≈ 2 × 149 / 150 ≈ 1.987

  The largest average degree of a simple graph is N_NODES - 1 (complete graph).

Decomposability (measured with an earlier version, v6):
  average degree 2.4 → s ≈ 0.035n   (comfortable)
  average degree 3.1 → s ≈ 0.10n    (borderline)
  average degree 4.0 → s ≈ 0.15n    (fails: s > 22)
  For exact conditioning (2^s), DEGREE ≤ ~3 is recommended.

QUBO generation (same as v1):
  - quadratic terms Q_ij ~ U(-5, 5)
  - linear terms Q_ii ~ U(-1, 1)
  - no planted structure
  - the graph edge weight stores abs(Q_ij).
"""

import sys
from itertools import combinations

sys.stdout.reconfigure(encoding="utf-8")

import dimod
import networkx as nx
import numpy as np

from generateGraph import BenchmarkInstance, save_instance

import argparse

# ════════════════════════════════════════════════════════════
# [User settings]
# ════════════════════════════════════════════════════════════
SEED = 42

RUN_EXPERIMENT = False
NUM_READS = 10    # for solving the pieces


def parse_arguments():
    """Read the graph-generation settings from the command line."""

    parser = argparse.ArgumentParser(
        description=(
            "Generate a connected random QUBO graph with the given number of nodes "
            "and average degree."
        )
    )

    parser.add_argument(
        "n_nodes",
        type=int,
        help="number of nodes of the graph to generate"
    )

    parser.add_argument(
        "degree",
        type=float,
        help="average degree over all nodes (about 2 or more, at most n_nodes-1)"
    )

    return parser.parse_args()


# ════════════════════════════════════════════════════════════
# Target edge count
# ════════════════════════════════════════════════════════════
def calculate_target_edges(n_nodes, degree):
    """
    Compute the integer edge count closest to the requested average degree.

    In an undirected graph:
        average degree = 2 × edges / nodes
      → edges         = average degree × nodes / 2
    """

    max_edges = n_nodes * (n_nodes - 1) // 2

    target_edges = int(round(degree * n_nodes / 2))

    return target_edges, max_edges


# ════════════════════════════════════════════════════════════
# Connected random graph
# ════════════════════════════════════════════════════════════
def build_connected_random_graph(n_nodes, degree, rng):
    """
    Generate a connected random graph with the given number of nodes and average degree.

    1. Build a random spanning tree to guarantee connectivity.
    2. Shuffle the remaining candidate edges.
    3. Add edges up to the target edge count.
    """

    target_edges, max_edges = calculate_target_edges(
        n_nodes,
        degree
    )

    # A single node counts as a connected graph without edges.
    if n_nodes == 1:
        G = nx.Graph()
        G.add_node(0)
        return G, target_edges, max_edges

    minimum_edges = n_nodes - 1
    minimum_degree = 2 * minimum_edges / n_nodes

    # The target edge count is below the minimum for a connected graph
    if target_edges < minimum_edges:
        raise ValueError(
            "\nNo connected graph exists for the requested degree.\n"
            f"  nodes                        : {n_nodes}\n"
            f"  requested average degree     : {degree:.6f}\n"
            f"  requested target edges       : {target_edges}\n"
            f"  minimum edges for connection : {minimum_edges}\n"
            f"  minimum possible avg. degree : {minimum_degree:.6f}\n"
            f"\nSet DEGREE to at least {minimum_degree:.6f}."
        )

    # More edges requested than a complete graph has
    if target_edges > max_edges:
        raise ValueError(
            "The requested average degree exceeds that of the complete graph: "
            f"target edges {target_edges} > maximum {max_edges}"
        )

    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))

    # ────────────────────────────────────────────────────────
    # 1. Random spanning tree
    # ────────────────────────────────────────────────────────
    #
    # Shuffle the node order, then connect every node except the first to one of
    # the nodes that appear before it.
    #
    # Therefore the result
    #   - has no cycle,
    #   - has exactly n-1 edges,
    #   - connects all nodes.
    #
    node_order = list(range(n_nodes))
    rng.shuffle(node_order)

    for index in range(1, n_nodes):
        current_node = node_order[index]

        parent_index = int(rng.integers(0, index))
        parent_node = node_order[parent_index]

        G.add_edge(
            current_node,
            parent_node,
            creation_type="connectivity"
        )

    # ────────────────────────────────────────────────────────
    # 2. All candidate edges not yet present
    # ────────────────────────────────────────────────────────
    remaining_candidates = [
        (u, v)
        for u, v in combinations(range(n_nodes), 2)
        if not G.has_edge(u, v)
    ]

    # Shuffle the candidate edges.
    rng.shuffle(remaining_candidates)

    # ────────────────────────────────────────────────────────
    # 3. Add edges up to the target edge count
    # ────────────────────────────────────────────────────────
    edges_to_add = target_edges - G.number_of_edges()

    for u, v in remaining_candidates[:edges_to_add]:
        G.add_edge(
            u,
            v,
            creation_type="degree"
        )

    # ────────────────────────────────────────────────────────
    # 4. Check the result
    # ────────────────────────────────────────────────────────
    if G.number_of_edges() != target_edges:
        raise RuntimeError(
            "The actual edge count differs from the target: "
            f"target={target_edges}, actual={G.number_of_edges()}"
        )

    if not nx.is_connected(G):
        raise RuntimeError("The generated graph is not connected.")

    return G, target_edges, max_edges


# ════════════════════════════════════════════════════════════
# QUBO instance
# ════════════════════════════════════════════════════════════
def build_random_instance(
    n_nodes,
    degree,
    seed=None,
    weight_range=(-5.0, 5.0),
    linear_range=(-1.0, 1.0)
):
    """
    Generate a connected random graph with the requested average degree and assign
    random QUBO coefficients to every edge and vertex.

    No planted solution is used.
    """

    rng = np.random.default_rng(seed)

    # Connected random graph with the requested average degree
    G, target_edges, max_edges = build_connected_random_graph(
        n_nodes,
        degree,
        rng
    )

    Q = {}

    # ────────────────────────────────────────────────────────
    # Quadratic terms
    # ────────────────────────────────────────────────────────
    for u, v in G.edges():
        w = float(rng.uniform(*weight_range))

        # A value extremely close to 0 would remove the interaction, so correct it
        if abs(w) < 1e-12:
            w = 0.1

        # Graph partitioning uses only the strength of the interaction
        G[u][v]["weight"] = abs(w)

        # Also store the signed QUBO coefficient on the graph
        G[u][v]["qubo_weight"] = w

        # Always order the QUBO key by node index
        a, b = (u, v) if u < v else (v, u)

        Q[(a, b)] = w

    # ────────────────────────────────────────────────────────
    # Linear terms
    # ────────────────────────────────────────────────────────
    for v in G.nodes():
        linear_bias = float(rng.uniform(*linear_range))
        Q[(v, v)] = linear_bias

        # Store the linear term on the graph as well
        G.nodes[v]["linear_bias"] = linear_bias

    bqm = dimod.BinaryQuadraticModel.from_qubo(Q)

    # Generation metadata
    G.graph["requested_degree"] = degree
    G.graph["actual_degree"] = 2 * G.number_of_edges() / max(1, n_nodes)
    G.graph["actual_density"] = nx.density(G)
    G.graph["target_edges"] = target_edges
    G.graph["max_edges"] = max_edges
    G.graph["seed"] = seed

    return BenchmarkInstance(
        G=G,
        bqm=bqm
    )


# ════════════════════════════════════════════════════════════
# Graph name
# ════════════════════════════════════════════════════════════
def graph_name(n_nodes, degree, seed):
    """
    Naming convention:
      N{nodes}K{average degree}S{seed}   (K = degree; a decimal point is written as p)

    e.g.
      n_nodes=300, degree=3,   seed=42 → N300K3S42
      n_nodes=300, degree=2.5, seed=42 → N300K2p5S42
    """

    if float(degree).is_integer():
        degree_str = str(int(degree))
    else:
        degree_str = str(degree).replace(".", "p")

    return f"N{n_nodes}K{degree_str}S{seed}"


# ════════════════════════════════════════════════════════════
# Run: generate → save → optional experiment
# ════════════════════════════════════════════════════════════
if __name__ == "__main__":
    args = parse_arguments()

    N_NODES = args.n_nodes
    DEGREE = args.degree

    name = graph_name(
        N_NODES,
        DEGREE,
        SEED
    )

    inst = build_random_instance(
        N_NODES,
        DEGREE,
        seed=SEED
    )

    n = inst.G.number_of_nodes()
    m = inst.G.number_of_edges()

    actual_degree = 2 * m / max(1, n)
    actual_density = nx.density(inst.G)

    requested_edges, max_edges = calculate_target_edges(
        N_NODES,
        DEGREE
    )

    print()
    print("════════════════════════════════════════════════════")
    print("[generateRandomGraph_v2] graph generated")
    print("════════════════════════════════════════════════════")
    print(f"name                  : {name}")
    print(f"nodes                 : {n}")
    print(f"maximum possible edges: {max_edges}")
    print(f"target edges          : {requested_edges}")
    print(f"actual edges          : {m}")
    print(f"requested avg. degree : {DEGREE:.6f}")
    print(f"actual avg. degree    : {actual_degree:.6f}")
    print(f"actual density        : {actual_density:.6f}")
    print(f"connected             : {nx.is_connected(inst.G)}")
    print("════════════════════════════════════════════════════")
    print()

    save_instance(
        inst,
        name,
        params={
            "kind": "exact_degree_connected_random",
            "n_nodes": N_NODES,
            "requested_degree": DEGREE,
            "actual_degree": actual_degree,
            "actual_density": actual_density,
            "target_edges": requested_edges,
            "actual_edges": m,
            "connected": nx.is_connected(inst.G),
            "seed": SEED,
        }
    )

    if RUN_EXPERIMENT:
        from calculateGraph import calculate

        try:
            # max_block_size is not set (None → 0.65n automatically).
            # Forcing a small value (e.g. 100) deepens the recursive splitting and
            # enlarges the separator: at n=300, d=0.1, lowering it from 195 to 100
            # was measured to grow s from 99 to 196.
            calculate(
                name,
                usingSimulator=True,
                num_reads=NUM_READS
            )

        except Exception as e:
            print(
                "[generateRandomGraph_v2] experiment failed: "
                f"{type(e).__name__}: {e}"
            )

    else:
        print(
            "To run the experiment:\n"
            "from calculateGraph import calculate\n"
            f"calculate('{name}')"
        )
