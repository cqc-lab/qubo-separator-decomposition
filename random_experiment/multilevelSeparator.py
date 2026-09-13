# -*- coding: utf-8 -*-
"""
multilevelSeparator.py (v6)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Implementation of the multilevel vertex(node) separator scheme from the paper
"Advanced Multilevel Node Separator Algorithms"
(Peter Sanders, Christian Schulz, arXiv:1509.01190, SEA 2016 / KaHIP).

Problem definition (paper §2.1):
  Partition V into disjoint V1, V2, S such that there is no edge between V1 and V2
  (S = node separator). Objective: minimize |S| (or the sum of node weights),
  constraint: |Vi| ≤ (1+ε)·⌈|V|/2⌉ (there is no balance constraint on the separator).

3-phase multilevel scheme:
  [1] Coarsening (§3.1)
      Build a matching in descending order of the edge rating exp*(e) = ω(e)/(d(u)d(v))
      and contract the edges — node weights are summed, parallel edges have their weights summed.
      This guides the coarse graph to preserve the small-separator structure.
      (The paper uses GPA matching, but here it is simplified to a greedy matching in
       descending rating order — the only difference from GPA is the presence/absence of the path/cycle DP.)
  [2] Initial separator (§3.2)
      On the coarsest graph, do an edge bisection (FM) → from the bipartite graph of the
      cut edges, pick a vertex cover to induce a node separator (Pothen–Fan style + node weights).
      Change the random seed and repeat several times, keeping the best (the paper does 25 times, adjustable here).
      (The paper solves the minimum-weight VC via max-flow, but here it is simplified to a weighted greedy VC.)
  [3] Uncoarsening + FM local search (§3.3)
      Unwind the matching in reverse (uncontract), project the separator, and at each level
      apply FM refinement specialized for node separators:
        - Moving v ∈ S into V1 requires that all of N(v) ∩ V2 come into S.
          gain(v→V1) = w(v) − w(N(v) ∩ V2)   (the V2 direction is symmetric)
        - Repeatedly perform the maximum-gain move that respects the balance constraint,
          one move per node per pass, and newly-arrived S nodes are added as move candidates.
        - When the pass ends, roll back to the point (prefix) where the separator weight was minimal.
      (The paper's flow-based local search and localized search are additional improvement techniques;
       here we implement up to the core FM refinement — a configuration on par with Metis/Scotch.)

Interface:
  multilevel_node_separator(adj, seed=0, ...) → (S, V1, V2)  (3 node sets)
  adj: {v: {u: weight}} undirected adjacency dict. Node weights are managed internally (finest=1).
"""

import numpy as np


# ─────────────────────────────────────────────────────────────
# Utility: matrix ↔ adjacency dict
# ─────────────────────────────────────────────────────────────

def adj_from_matrix(W, nodes=None):
    """Convert the (sub)graph of a symmetric weight matrix W (np.ndarray) into a {v:{u:w}} dict."""
    if nodes is None:
        nodes = range(W.shape[0])
    node_set = set(int(v) for v in nodes)
    adj = {v: {} for v in node_set}
    for v in node_set:
        for u in np.nonzero(W[v])[0]:
            u = int(u)
            if u in node_set and u != v:
                adj[v][u] = float(W[v, u])
    return adj


# ─────────────────────────────────────────────────────────────
# [1] Coarsening — edge rating matching + contraction
# ─────────────────────────────────────────────────────────────

def _rating_matching(adj, rng):
    """
    rating(u, v) = ω(u, v) / (d(u)*d(v)) descending greedy matching (uses the rating from §3.1).

    ω(u, v): the weight of the edge between nodes u and v
    d(u): the sum of the weights of all edges connected to node u (weighted degree of u)
    d(v): the sum of the weights of all edges connected to node v (weighted degree of v)

    d = weighted degree. Heavy internal edges (inside a dense cluster) are contracted first,
    and low-degree nodes (potential separators) tend to remain — the property the paper wants.

    For example, suppose the edge weight between two nodes u, v is 5.
    case1) the overall connectivity of the two nodes is weak
        ω(u, v)=5, d(u)=6, d(v)=7. rating(u,v)=0.119
    case2) the two nodes are also very strongly connected elsewhere
        ω(u, v)=5, d(u)=6, d(v)=7. rating(u,v)=0.000625
    Even for an edge of the same weight 5, the first case receives a much higher rating.
    The first edge is likely an important connection from the perspective of the two nodes, whereas
    the second edge is just one of the many strong connections the two nodes have.

    A-(10)-B / C-(8)-D
    At first glance 10 looks stronger, but if A and B are each connected to many other edges, (A,B) may not be a particularly important internal edge.
    """
    # Compute the weighted degree of each node
    deg = {v: (sum(nb.values()) or 1e-12) for v, nb in adj.items()}
    # Store each edge as a tuple (edge rating score, start node, end node).
    edges = [(w / (deg[u] * deg[v]), u, v)
             for u, nb in adj.items() for v, w in nb.items() if u < v]

    # Shuffle the edge list randomly and then sort again.
    # why? to randomize the processing order of edges that have the same score
    rng.shuffle(edges)
    edges.sort(key=lambda t: -t[0])

    """
    being matched = at the coarsening step, the two nodes are later merged into a single blob.
    If matched[u]=v, matched[v]=u, then u and v are lumped together into one blob.
    """
    matched = {}
    for _, u, v in edges:
        if u not in matched and v not in matched:
            matched[u] = v
            matched[v] = u
    return matched


def _contract(adj, node_w, matching):
    """
    Function that actually merges matched node pairs into a single coarse node.
    Contract the matching edges and return (coarse_adj, coarse_node_w, fine2coarse).

    [input]
    adj: the current graph
    node_w: the size or cost representing how many nodes of the original graph a single coarse node stands for.
        Initially the weight of every node is set to 1.
    matching: the node pairs to merge

    [return]
    coarse_adj: the contracted graph
    coarse_w: the contracted node weights
    fine2coarse: which coarse node each original node went to.
    """

    # ex. { 0:0, 1:0, 2:1, 3:1 } -> means 0 and 1 were merged into coarse node 0, and 2 and 3 into coarse node 1.
    fine2coarse = {}
    # The number to assign to a new coarse node.
    next_id = 0

    for v in adj:
        # If a coarse node was already assigned while processing another node, skip.
        if v in fine2coarse:
            continue

        # Assign the current node v to a new coarse node
        fine2coarse[v] = next_id

        # Assign the other nodes matched with the current node to the same coarse node as well
        if v in matching:
            fine2coarse[matching[v]] = next_id

        next_id += 1

    # Store the coarse node weights. That is, a dict recording how many nodes each coarse node is made of.
    coarse_w = {}
    # Create an empty neighbor dict for each coarse node.
    coarse_adj = {c: {} for c in range(next_id)}

    # Iterate over all nodes and neighbors of the original graph.
    for v, nb in adj.items():
        # Find which coarse node the original node v went into.
        cv = fine2coarse[v]
        # Add the original node weight to the coarse node weight.
        coarse_w[cv] = coarse_w.get(cv, 0) + node_w[v]

        for u, w in nb.items():
            cu = fine2coarse[u]
            # Merge the multiple edges between two coarse nodes into one.
            # ex. in a situation with 0-(3)-2 / 1-(4)-3, if 0,1 merge into A and 2,3 merge into B, it becomes A-(7)-B.
            if cu != cv:
                coarse_adj[cv][cu] = coarse_adj[cv].get(cu, 0.0) + w
    return coarse_adj, coarse_w, fine2coarse


# ─────────────────────────────────────────────────────────────
# [2] Initial separator — edge bisection + vertex cover
# ─────────────────────────────────────────────────────────────

def _fm_bisect(adj, node_w, rng, epsilon, max_passes=15):
    """
    FM-style algorithm that splits the graph into two blocks (block 0, block 1)

    Edge-cut FM bisection under a node-weight balance constraint → side dict {v: 0|1}.
    """
    nodes = list(adj)
    total = sum(node_w[v] for v in nodes)

    # Compute the maximum weight each block can hold
    # For example, if total=100 and epsilon=0.3 then l_max = 65. That is, splits up to 65/35 are allowed; from 66/34 on it is not.
    l_max = (1 + epsilon) * total / 2

    # Copy the node list and shuffle the order randomly
    order = list(nodes)
    rng.shuffle(order)

    # side: the block number per node (either block 0 or block 1)
    # ex. side = {1:0, 2:0, 3:1} -> nodes 1 and 2 are in block 0, and 3 is in block 1
    # acc: the sum of weights currently placed in block 0
    side, acc = {}, 0.0
    for v in order:
        # If the accumulated weight of block 0 is less than (total/2), put the current node v into block 0.
        side[v] = 0 if acc < total / 2 else 1
        if side[v] == 0:
            acc += node_w[v]

    def gain(v):
        """
        Function that computes how much the cut weight decreases when node v is moved to the opposite block.

        return value g: the disappearing cut weight - the newly created cut weight.
            Moving node v to the opposite block reduces the total cut weight by g. The larger g, the more the total cut weight decreases when v is moved to the other side, so the better.
        """
        g = 0.0
        # Check all neighbors u of node v and the edge weight w.
        for u, w in adj[v].items():
            # If the current neighbor is in the opposite block (side[u] != side[v]), that edge is a cut edge that must be cut.
            #   Moving v makes them the same block, so it disappears from the cut. Hence +w.
            # Conversely, a neighbor currently in the same block becomes a new cut edge when v is moved.
            #   Hence -w.
            g += w if side[u] != side[v] else -w
        return g

    # Perform FM refinement at most max_passes times.
    #   FM: Fiduccia-Mattheyses
    #   refinement: polishing an already-made result to be better
    for _ in range(max_passes):
        # Nodes already moved in this pass are stored so that the same node is not moved multiple times.
        locked = set()
        # Compute the current weight sum of the two blocks
        # sw[0]: block 0 / sw[1]: block 1
        sw = [sum(node_w[v] for v in nodes if side[v] == 0),
              sum(node_w[v] for v in nodes if side[v] == 1)]

        # Store the moves performed in this pass and the gain of each move.
        # Needed later to undo moves after the best point.
        moves, gains = [], []
        while True:
            # Store the best move candidate and gain at the current step.
            best_v, best_g = None, None

            for v in nodes:
                # Skip nodes already moved in this pass
                if v in locked:
                    continue
                # The block opposite to the current node
                tgt = 1 - side[v]

                # If moving the node to the opposite side would make the target block exceed the maximum allowed weight, do not move it.
                if sw[tgt] + node_w[v] > l_max:
                    continue                 # balance-violating move forbidden

                g = gain(v)
                if best_g is None or g > best_g:
                    best_v, best_g = v, g

            # If we looked through all nodes and there is no movable node, end the while loop
            if best_v is None:
                break

            locked.add(best_v)
            sw[side[best_v]] -= node_w[best_v]
            sw[1 - side[best_v]] += node_w[best_v]
            side[best_v] = 1 - side[best_v]
            moves.append(best_v)
            gains.append(best_g)

        # If there were no moves at all in this pass, end the entire refinement process
        if not gains:
            break

        # Compute the cumulative sum of gains
        # ex. gains = [3, -2, 5] then cum = [3, 1, 6]
        cum = np.cumsum(gains)

        # Find the position with the largest cumulative gain
        kbest = int(cum.argmax())

        # No net gain → roll everything back and end
        if cum[kbest] <= 1e-12:
            for v in moves:
                side[v] = 1 - side[v]
            break
        for v in moves[kbest + 1:]:
            side[v] = 1 - side[v]
    return side


def _separator_from_cut(adj, node_w, side):
    """
    Convert the edge bisection result into a node separator
    ex. in a situation with v1: A, B / v2: C,D / cut edges: A-C, B-C, B-D,
        picking B and C as the separator (fixing their values) resolves all cut edges.

    Weighted greedy vertex cover on the bipartite graph of cut edges → separator labels.
    (paper §3.2 Pothen–Fan style; the flow solution of the minimum-weight VC is simplified to greedy.)
    return: labels {v: 0(V1) | 1(V2) | 2(S)}
    """
    # Make a list to store the cut edges.
    # Put all edges between the two blocks into the list.
    cut = [(u, v) for u, nb in adj.items() for v in nb if u < v
           and side[u] != side[v]]

    # Copy the bisection result. Initially all labels are 0 or 1.
    # Later, nodes chosen as the separator become 2.
    labels = dict(side)

    # Make a list of cut edges not yet covered.
    remaining = list(cut)

    # Repeat until all cut edges are cut.
    while remaining:
        # Count how many remaining cut edges each node can cover.
        cnt = {}
        for u, v in remaining:
            cnt[u] = cnt.get(u, 0) + 1
            cnt[v] = cnt.get(v, 0) + 1
        # Select the node with the maximum [number of covered edges / node weight] (weighted greedy)
        # That is, select the node that covers many cut edges at low cost
        pick = max(cnt, key=lambda v: cnt[v] / node_w[v])
        # Convert the selected node into a separator
        labels[pick] = 2
        # Remove all cut edges connected to the selected node
        remaining = [(u, v) for u, v in remaining if pick not in (u, v)]
    return labels


# ─────────────────────────────────────────────────────────────
# [3] FM local search for node separators (§3.3)
# ─────────────────────────────────────────────────────────────

def _sep_weight(labels, node_w):
    """
    Compute the sum of weights of the nodes included in the separator
    """
    return sum(node_w[v] for v, l in labels.items() if l == 2)


def _fm_separator_refine(adj, node_w, labels, epsilon, max_passes=10,
                         stall_limit=50):
    """
    FM refinement specialized for node separators.
    Reduce the separator weight by trying to send current separator nodes into V_1 or V_2.

    Moving v ∈ S into block b brings the neighbors in the opposite block into S:
        gain(v→b) = w(v) − Σ w(u), u ∈ N(v) ∩ (opposite block)
        ex. consider the following structure: V1[node A]-S[node X]-V2[node B]
        Moving X into V1 gives V1[node A, node X]-V2[node B]. V1 and V2 must not be directly connected.
        A separator node must be wedged in between, so we pull node B in V2 into S: V1[node A, node X]-S[node B]-V2[]

    Repeatedly perform the maximum-gain move that respects the balance constraint (block weight ≤ (1+ε)·total/2).
    A node can leave S only once per pass (locking), and a node newly brought into S
    becomes a move candidate. After the pass ends, roll back to the point of minimum separator weight.

    stopping criterion (paper §3.3): if there are stall_limit consecutive moves with no improvement,
    end the pass early — this prevents the negative-gain search from dragging on indefinitely.
    """

    # Compute the sum of all node weights.
    total = sum(node_w[v] for v in labels)
    l_max = (1 + epsilon) * total / 2

    for _ in range(max_passes):
        # blk_w[0]: compute the current weight of block 0
        # blk_w[1]: compute the current weight of block 1
        blk_w = [sum(node_w[v] for v, l in labels.items() if l == 0),
                 sum(node_w[v] for v, l in labels.items() if l == 1)]
        # Build the current separator node set.
        sep_now = {v for v, l in labels.items() if l == 2}
        # Nodes that left S in this pass. Within one pass the same node can leave the separator only once.
        moved = set()
        # For rollback: record of (v, previous label) changes
        history = []

        # Compute the current separator weight.
        # That is, the total count of nodes forming the separator
        cur = _sep_weight(labels, node_w)
        # (sep weight, history length) at the best point
        best_w, best_len = cur, 0
        # Number of consecutive moves without improvement. (remaining lives)
        stall = 0

        while stall < stall_limit:
            # Store the best move candidate at the current step
            best = None                      # (gain, v, target_block)

            # Examine the current separator nodes as candidates
            for v in sep_now:
                # A node already moved out of the separator in this pass is not moved again.
                if v in moved:
                    continue

                # For the current separator node v, examine both
                #   1. the case of sending it to block 0
                #   2. the case of sending it to block 1
                # .
                for b in (0, 1):
                    # If putting v into the target block would exceed the balance limit, this move is forbidden.
                    if blk_w[b] + node_w[v] > l_max:
                        continue

                    # Compute the sum of weights of the neighbors on the opposite side of the target block.
                    # These neighbors must be pulled into the separator when v moves to the block.
                    pull = sum(node_w[u] for u in adj[v]
                               if labels[u] == 1 - b)
                    # Compute the amount of separator weight reduction.
                    # The larger g the better. It means the number of nodes leaving the separator (node_w[v]) is large,
                    #   and the number of nodes dragged in (pull) is small.
                    g = node_w[v] - pull

                    if best is None or g > best[0]:
                        best = (g, v, b)

            # If there is no move candidate satisfying the balance condition, end the search
            if best is None:
                break

            # best = (gain, v, target_block)
            g, v, b = best
            moved.add(v)
            history.append((v, 2))
            labels[v] = b
            sep_now.discard(v)
            blk_w[b] += node_w[v]

            # Iterate over the neighbors of node v.
            for u in list(adj[v]):
                # Check whether neighbor u is in the block opposite to the target block.
                # Leaving such a neighbor as-is would create a direct edge between V1 and V2,
                # so pull neighbor u into the separator.
                if labels[u] == 1 - b:
                    history.append((u, labels[u]))
                    labels[u] = 2
                    sep_now.add(u)
                    blk_w[1 - b] -= node_w[u]

            # Compute the current weight.
            cur -= g
            if cur < best_w - 1e-12:
                best_w, best_len = cur, len(history)
                stall = 0
            else:
                stall += 1

        # Undo the changes after the best point in reverse order
        for v, prev in reversed(history[best_len:]):
            if prev == 2:
                blk_w[labels[v]] -= node_w[v]
            else:
                blk_w[prev] += node_w[v]
            labels[v] = prev
        if best_len == 0:                    # no improvement in this pass
            break
    return labels


# ─────────────────────────────────────────────────────────────
# Overall: multilevel pipeline
# ─────────────────────────────────────────────────────────────

def multilevel_node_separator(adj, seed=0, epsilon=0.3, coarsest_size=60,
                              init_tries=10, verbose=False):
    """Take an adjacency dict and return 3 node sets (S, V1, V2).

    epsilon      : block balance tolerance. On cluster graphs it is better to give it
                   generously so that the cut aligns with cluster boundaries (the lesson of v4).
    coarsest_size: the size at which to stop coarsening (the paper uses 10k nodes, scaled down for our scale).
    init_tries   : the number of initial-separator repetitions (the paper does 25 times).
    """
    rng = np.random.default_rng(seed)
    if len(adj) < 2:
        only = set(adj)
        return set(), only, set()

    # ── [1] coarsening: record (adj, node_w, fine2coarse) per level ──
    levels = []                              # [(adj, node_w)] fine → coarse
    maps = []                                # fine2coarse dicts
    cur_adj = adj
    cur_w = {v: 1 for v in adj}
    while len(cur_adj) > coarsest_size:
        matching = _rating_matching(cur_adj, rng)
        if len(matching) < 2:                # cannot coarsen further (0~1 matching edges)
            break
        levels.append((cur_adj, cur_w))
        cur_adj, cur_w, f2c = _contract(cur_adj, cur_w, matching)
        maps.append(f2c)
        if verbose:
            print(f"    [coarsen] {len(levels[-1][0])} → {len(cur_adj)} nodes")

    # ── [2] initial separator (coarsest graph, init_tries repetitions) ──
    best_labels, best_key = None, None
    for t in range(init_tries):
        side = _fm_bisect(cur_adj, cur_w, rng, epsilon)
        labels = _separator_from_cut(cur_adj, cur_w, side)
        labels = _fm_separator_refine(cur_adj, cur_w, labels, epsilon)
        sw = _sep_weight(labels, cur_w)
        bal = abs(sum(cur_w[v] for v, l in labels.items() if l == 0)
                  - sum(cur_w[v] for v, l in labels.items() if l == 1))
        if best_key is None or (sw, bal) < best_key:
            best_key, best_labels = (sw, bal), dict(labels)
    labels = best_labels
    if verbose:
        print(f"    [initial] coarsest {len(cur_adj)} nodes, sep weight {best_key[0]}")

    # ── [3] uncoarsening + FM refinement ──
    for (fine_adj, fine_w), f2c in zip(reversed(levels), reversed(maps)):
        labels = {v: labels[f2c[v]] for v in fine_adj}   # projection
        labels = _fm_separator_refine(fine_adj, fine_w, labels, epsilon)
        if verbose:
            print(f"    [refine ] {len(fine_adj)} node level: "
                  f"sep weight {_sep_weight(labels, fine_w)}")

    S = {v for v, l in labels.items() if l == 2}
    V1 = {v for v, l in labels.items() if l == 0}
    V2 = {v for v, l in labels.items() if l == 1}
    return S, V1, V2
