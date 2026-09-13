"""
Benchmark QUBO graph automatic generator
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PDF procedure implementation:
  [1] Generate random tree (start at root, repeatedly create a random number of children per node)
  [2] Select some nodes as boundary variables
  [3] Merge unselected nodes if they are adjacent (using DFS)
  [4] Replace each merged blob with a dense cluster (multiple internal nodes)
  [5] Add random edges between boundary variables
  [6] Assign QUBO weights to all edges → return BQM

The ground truth structure is also returned:
  - boundary_vars : set of boundary variable nodes
  - clusters      : {cluster id: set of member nodes}
  → used to evaluate whether the partitioning algorithm (PPR, etc.) recovers the planted structure

Run: pip install networkx dimod numpy
"""

import os
import networkx as nx
import dimod
import numpy as np
from dataclasses import dataclass, field

# Always use the graph/ folder next to this script, regardless of where it is run from
GRAPH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graph")


# ══════════════════════════════════════════════════════════════
# Result container
# ══════════════════════════════════════════════════════════════
@dataclass
class BenchmarkInstance:
    G: nx.Graph                              # final graph (with weights)
    bqm: dimod.BinaryQuadraticModel          # QUBO model
    boundary_vars: set = field(default_factory=set)   # boundary variable nodes
    clusters: dict = field(default_factory=dict)      # {cid: set of nodes}
    tree_edges: list = field(default_factory=list)    # original tree structure (for reference)

    def summary(self):
        n_cluster_nodes = sum(len(m) for m in self.clusters.values())
        intra = inter = bnd = 0
        node2cid = {v: cid for cid, mem in self.clusters.items() for v in mem}
        for u, v in self.G.edges():
            cu, cv = node2cid.get(u), node2cid.get(v)
            if cu is not None and cu == cv:
                intra += 1                    # intra-cluster edge
            elif cu is None and cv is None:
                bnd += 1                      # boundary-boundary edge
            else:
                inter += 1                    # cluster-boundary edge
        return (f"{self.G.number_of_nodes()} nodes "
                f"({len(self.clusters)} clusters/{n_cluster_nodes} nodes, "
                f"{len(self.boundary_vars)} boundary) | "
                f"{self.G.number_of_edges()} edges "
                f"(intra {intra}, cluster-boundary {inter}, boundary-boundary {bnd})")


# ══════════════════════════════════════════════════════════════
# [1] Generate random tree
# ══════════════════════════════════════════════════════════════
def random_tree(n_nodes, max_children, rng):
    """
    Start at root(0) and expand in BFS order, attaching a random number
    (1~max_children) of children to each node until a total of n_nodes is reached.
    """
    T = nx.Graph()
    T.add_node(0)
    frontier = [0]
    next_id = 1
    while next_id < n_nodes and frontier:
        parent = frontier.pop(0)
        k = rng.integers(1, max_children + 1)
        for _ in range(k):
            if next_id >= n_nodes:
                break
            T.add_edge(parent, next_id)
            frontier.append(next_id)
            next_id += 1
    return T


# ══════════════════════════════════════════════════════════════
# [2] Select boundary variables
# ══════════════════════════════════════════════════════════════
def select_boundary(T, boundary_prob, rng):
    """Independently designate each node as a boundary variable with probability boundary_prob."""
    boundary = {v for v in T.nodes() if rng.random() < boundary_prob}
    # If all are boundary or all are non-boundary, readjust (guarantee at least 1 on each side)
    nodes = list(T.nodes())
    if len(boundary) == len(nodes):
        boundary.discard(nodes[rng.integers(len(nodes))])
    if not boundary:
        boundary.add(nodes[rng.integers(len(nodes))])
    return boundary


# ══════════════════════════════════════════════════════════════
# [3] Merge unselected nodes (find connected components via DFS)
# ══════════════════════════════════════════════════════════════
def merge_unselected(T, boundary):
    """
    Find connected components via DFS in the subgraph containing only non-boundary nodes.
    Each component = a bundle of tree nodes that will be merged into one cluster.
    """
    non_boundary = [v for v in T.nodes() if v not in boundary]
    sub = T.subgraph(non_boundary)
    components = []
    seen = set()
    for start in non_boundary:               # DFS
        if start in seen:
            continue
        stack, comp = [start], set()
        while stack:
            v = stack.pop()
            if v in seen:
                continue
            seen.add(v)
            comp.add(v)
            stack.extend(u for u in sub.neighbors(v) if u not in seen)
        components.append(comp)
    return components


# ══════════════════════════════════════════════════════════════
# [4]+[5] Replace clusters + random edges between boundaries → assemble final graph
# ══════════════════════════════════════════════════════════════
def build_instance(n_tree_nodes=12,
                   max_children=3,
                   boundary_prob=0.35,
                   cluster_size_range=(6, 12),
                   intra_density=0.8,
                   extra_boundary_edges=2,
                   weight_range=(-5.0, 5.0),
                   linear_range=(-1.0, 1.0),
                   seed=None):
    """
    Perform the entire PDF procedure and return a BenchmarkInstance.

    cluster_size_range : range of the number of internal nodes per cluster.
                         The smaller it is, the closer to a 'general graph' (PDF p.19)
    intra_density      : intra-cluster edge density (1.0 = complete graph)
    extra_boundary_edges : number of random edges to add between pairs of boundary variables
    """
    rng = np.random.default_rng(seed)

    # [1] tree
    T = random_tree(n_tree_nodes, max_children, rng)
    # [2] boundary selection
    boundary_tree_nodes = select_boundary(T, boundary_prob, rng)
    # [3] merge unselected
    components = merge_unselected(T, boundary_tree_nodes)

    # ── assemble final graph ──
    G = nx.Graph()
    next_id = 0
    clusters = {}                            # cid -> actual set of nodes
    tree2final = {}                          # tree node -> final graph node(s)

    # boundary variables: placed as-is as single nodes
    boundary_vars = set()
    for t in sorted(boundary_tree_nodes):
        G.add_node(next_id)
        tree2final[t] = {next_id}
        boundary_vars.add(next_id)
        next_id += 1

    # [4] Replace each merged component -> a dense cluster
    for cid, comp in enumerate(components):
        k = int(rng.integers(cluster_size_range[0], cluster_size_range[1] + 1))
        members = set(range(next_id, next_id + k))
        next_id += k
        G.add_nodes_from(members)
        # internal edges: random graph of density intra_density (path first to guarantee connectivity)
        mlist = sorted(members)
        for a, b in zip(mlist, mlist[1:]):   # ensure connectivity via spanning path
            G.add_edge(a, b)
        for i in range(len(mlist)):
            for j in range(i + 2, len(mlist)):
                if rng.random() < intra_density:
                    G.add_edge(mlist[i], mlist[j])
        clusters[cid] = members
        for t in comp:                       # map the tree nodes belonging to the component
            tree2final[t] = members

    # Restore tree edges: boundary-cluster / boundary-boundary connections
    for (a, b) in T.edges():
        A, B = tree2final[a], tree2final[b]
        if A is B:
            continue                         # edges merged into the same cluster disappear
        u = int(sorted(A)[rng.integers(len(A))])   # pick a contact node on each side
        v = int(sorted(B)[rng.integers(len(B))])
        G.add_edge(u, v)

    # [5] Add random edges between boundary variables
    bl = sorted(boundary_vars)
    added = 0
    attempts = 0
    while added < extra_boundary_edges and attempts < 50 and len(bl) >= 2:
        attempts += 1
        u, v = rng.choice(bl, size=2, replace=False)
        u, v = int(u), int(v)
        if not G.has_edge(u, v):
            G.add_edge(u, v)
            added += 1

    # [6] Assign weights -> QUBO
    Q = {}
    for (u, v) in G.edges():
        w = float(rng.uniform(*weight_range))
        if w == 0.0:
            w = 0.1
        G[u][v]["weight"] = abs(w)           # graph weight for PPR = |Q_ij|
        Q[(u, v)] = w
    for v in G.nodes():
        Q[(v, v)] = float(rng.uniform(*linear_range))

    bqm = dimod.BinaryQuadraticModel.from_qubo(Q)
    return BenchmarkInstance(G=G, bqm=bqm,
                             boundary_vars=boundary_vars,
                             clusters=clusters,
                             tree_edges=list(T.edges()))


# ══════════════════════════════════════════════════════════════
# txt save / load
# format: one line per "coefficient variable1 variable2"
#   quadratic term  Q_ij·x_i·x_j  →  "Q_ij i j"
#   linear term     h_i·x_i       →  "h_i i i"   (omitted if include_linear=False)
# ══════════════════════════════════════════════════════════════
def save_txt(inst, path, include_linear=True):
    """Save the BenchmarkInstance's QUBO in 'coefficient variable1 variable2' format."""
    lines = []
    for (u, v), coef in sorted(inst.bqm.quadratic.items(),
                               key=lambda kv: (min(kv[0]), max(kv[0]))):
        a, b = (u, v) if u < v else (v, u)
        lines.append(f"{coef:.17g} {a} {b}")
    if include_linear:
        for v, h in sorted(inst.bqm.linear.items()):
            if h != 0.0:
                lines.append(f"{h:.17g} {v} {v}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


def load_txt(path):
    """Read a txt in 'coefficient variable1 variable2' format and restore it as a BQM."""
    Q = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            coef, a, b = line.split()
            key = (int(a), int(b))
            Q[key] = Q.get(key, 0.0) + float(coef)
    return dimod.BinaryQuadraticModel.from_qubo(Q)


# ══════════════════════════════════════════════════════════════
# ground truth save / load (JSON)
#   boundary_vars : list of planted boundary variables
#   clusters      : {cluster id: list of member nodes}
#   tree_edges    : original tree edges (for reference)
#   params        : generation parameters (for reproduction, the values passed to build_instance)
# ══════════════════════════════════════════════════════════════
import json

def save_ground_truth(inst, path, params=None):
    """Save the BenchmarkInstance's ground truth structure as JSON."""
    data = {
        "n_nodes": inst.G.number_of_nodes(),
        "n_edges": inst.G.number_of_edges(),
        "boundary_vars": sorted(int(v) for v in inst.boundary_vars),
        "clusters": {str(cid): sorted(int(v) for v in members)
                     for cid, members in inst.clusters.items()},
        "tree_edges": [[int(a), int(b)] for a, b in inst.tree_edges],
    }
    if params is not None:
        data["params"] = params
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return path


def load_ground_truth(path):
    """Restore the ground truth structure from JSON. (boundary_vars: set, clusters: {int: set})"""
    with open(path) as f:
        data = json.load(f)
    return {
        "boundary_vars": set(data["boundary_vars"]),
        "clusters": {int(cid): set(members)
                     for cid, members in data["clusters"].items()},
        "tree_edges": [tuple(e) for e in data["tree_edges"]],
        "params": data.get("params"),
        "n_nodes": data["n_nodes"],
        "n_edges": data["n_edges"],
    }


# ══════════════════════════════════════════════════════════════
# Save with the graph/{name}/ folder convention (format read by calculateGraph.py)
#   graph/{name}/{name}_originGraph.txt    (QUBO, "coefficient i j")
#   graph/{name}/{name}_groundTruth.json   (ground truth structure)
#   graph/GraphList.json                   (graph list)
# ══════════════════════════════════════════════════════════════
def save_instance(inst, graph_name, params=None):
    """Save the instance to the graph/{graph_name}/ folder and return its name."""
    folder = os.path.join(GRAPH_DIR, graph_name)
    os.makedirs(folder, exist_ok=True)
    save_txt(inst, os.path.join(folder, f"{graph_name}_originGraph.txt"))
    save_ground_truth(inst, os.path.join(folder, f"{graph_name}_groundTruth.json"),
                      params=params)

    list_path = os.path.join(GRAPH_DIR, "GraphList.json")
    if os.path.exists(list_path):
        with open(list_path, encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {"list": []}
    if graph_name not in data["list"]:
        data["list"].append(graph_name)
    with open(list_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

    print(f"[generateGraph] {graph_name} save complete  → {folder}")
    return graph_name


# ══════════════════════════════════════════════════════════════
# Demo: generate with various settings to check the structure
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 70)
    print("  Benchmark instance automatic generation demo")
    print("=" * 70)

    configs = [
        dict(n_tree_nodes=8,  boundary_prob=0.3,
             cluster_size_range=(8, 12), seed=1),   # PDF p.1~7 style
        dict(n_tree_nodes=15, boundary_prob=0.4,
             cluster_size_range=(6, 10), extra_boundary_edges=4, seed=2),
        dict(n_tree_nodes=30, boundary_prob=0.35,
             cluster_size_range=(3, 5),  seed=3),   # small clusters = close to a general graph (p.19)
    ]
    for i, cfg in enumerate(configs, 1):
        inst = build_instance(**cfg)
        print(f"\n[config {i}] {cfg}")
        print(f"  → {inst.summary()}")
        print(f"  → BQM: variables {len(inst.bqm.variables)}, "
              f"interactions {len(inst.bqm.quadratic)}")

    # Large-scale example (scale for LNS experiments)
    print("\n" + "=" * 70)
    big = build_instance(n_tree_nodes=200, max_children=4,
                         boundary_prob=0.35,
                         cluster_size_range=(10, 20),
                         extra_boundary_edges=30, seed=42)
    print(f"[large-scale] {big.summary()}")
    print(f"  → BQM: variables {len(big.bqm.variables)}, "
          f"interactions {len(big.bqm.quadratic)}")

    # ── txt save/load verification ──
    print("\n" + "=" * 70)
    small = build_instance(n_tree_nodes=8, boundary_prob=0.3,
                           cluster_size_range=(3, 4), seed=1)
    path = save_txt(small, "instance_small.txt")
    print(f"[save] {path}  ({len(small.bqm.quadratic)} quadratic terms "
          f"+ linear terms)")
    with open(path) as f:
        head = [next(f).rstrip() for _ in range(5)]
    print("  first 5 lines of file:")
    for line in head:
        print(f"    {line}")

    restored = load_txt(path)
    # round-trip verification: energy must be identical for an arbitrary assignment
    rng = np.random.default_rng(0)
    x = {v: int(rng.integers(0, 2)) for v in small.bqm.variables}
    e1, e2 = small.bqm.energy(x), restored.energy(x)
    print(f"[load verification] original E={e1:.4f}  restored E={e2:.4f}  "
          f"match={abs(e1-e2) < 1e-9}")

    # ── ground truth JSON save/load verification ──
    print("\n" + "=" * 70)
    gt_params = dict(n_tree_nodes=8, boundary_prob=0.3,
                     cluster_size_range=[3, 4], seed=1)
    gt_path = save_ground_truth(small, "instance_small_gt.json",
                                params=gt_params)
    print(f"[GT save] {gt_path}")
    gt = load_ground_truth(gt_path)
    ok_b = gt["boundary_vars"] == small.boundary_vars
    ok_c = gt["clusters"] == small.clusters
    print(f"[GT verification] boundary match={ok_b}  clusters match={ok_c}")
    print(f"  boundary variables: {sorted(gt['boundary_vars'])}")
    print(f"  clusters: " + ", ".join(
        f"{cid}:{sorted(m)}" for cid, m in sorted(gt["clusters"].items())))
