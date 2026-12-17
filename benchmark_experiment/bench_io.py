# -*- coding: utf-8 -*-
"""
bench_io.py - loaders for the public benchmark instances
========================================================
Every loader returns (Q, meta) where Q is an (n, n) upper-triangular + diagonal
numpy matrix in MINIMISATION form, E(x) = sum_i Q_ii x_i + sum_{i<j} Q_ij x_i x_j,
the convention used by the core solver.

  MaxCut  (G-set, DIMACS torus):  cut(x) = sum_{ij} w_ij (x_i + x_j - 2 x_i x_j)
           Q_ii = -sum_j w_ij,  Q_ij = 2 w_ij        ->  E(x) = -cut(x)
  Beasley (OR-Library bqp):       maximise x^T M x with symmetric M
           Q_ii = -m_ii,        Q_ij = -2 m_ij       ->  E(x) = -objective(x)

`meta["sign"] = -1` records that the published objective equals -E.
"""
import gzip
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INST = os.path.join(HERE, "instances")


def _open(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path, "r")


def read_edge_list(path):
    """'n m' header then 'i j w' lines (1-indexed). Returns n, list of (i, j, w)."""
    with _open(path) as f:
        tok = f.read().split()
    n, m = int(tok[0]), int(tok[1])
    body = tok[2:]
    edges = []
    for k in range(m):
        i, j, w = int(body[3 * k]) - 1, int(body[3 * k + 1]) - 1, float(body[3 * k + 2])
        edges.append((i, j, w))
    return n, edges


def maxcut_qubo(n, edges):
    Q = np.zeros((n, n))
    for i, j, w in edges:
        if i == j:
            continue
        a, b = (i, j) if i < j else (j, i)
        Q[a, b] += 2.0 * w
        Q[a, a] -= w
        Q[b, b] -= w
    return Q


def load_maxcut(path, name):
    n, edges = read_edge_list(path)
    Q = maxcut_qubo(n, edges)
    ws = sorted(set(w for _, _, w in edges))
    meta = dict(name=name, kind="maxcut", n=n, m=len(edges), sign=-1,
                weights=(ws if len(ws) <= 4 else [ws[0], ws[-1]]),
                n_weight_values=len(ws))
    return Q, meta


def load_topology_random_qubo(path, name, seed=0, coef_range=100.0):
    """Topology of a public MaxCut instance, coefficients drawn as in the King's
    benchmark: every linear and quadratic QUBO coefficient ~ U(-100, 100)."""
    n, edges = read_edge_list(path)
    rng = np.random.default_rng(seed)
    Q = np.zeros((n, n))
    pairs = sorted(set((min(i, j), max(i, j)) for i, j, _ in edges if i != j))
    for a, b in pairs:
        Q[a, b] = rng.uniform(-coef_range, coef_range)
    Q[np.diag_indices(n)] = rng.uniform(-coef_range, coef_range, n)
    return Q, dict(name=name, kind="topology_random_qubo", n=n, m=len(pairs), sign=-1,
                   weights=[-coef_range, coef_range], n_weight_values=None)


def load_topology_maxcut(path, name, weights="pm", seed=0):
    """Topology of a public MaxCut instance with other edge weights (diagnostic):
    weights="pm" -> every edge +1 or -1 with probability 1/2 (seeded);
    weights="u"  -> every edge +1."""
    n, edges = read_edge_list(path)
    rng = np.random.default_rng(seed)
    pairs = sorted(set((min(i, j), max(i, j)) for i, j, _ in edges if i != j))
    if weights == "pm":
        ws = rng.choice([-1.0, 1.0], size=len(pairs))
    elif weights == "u":
        ws = np.ones(len(pairs))
    else:
        raise ValueError(weights)
    new_edges = [(a, b, float(w)) for (a, b), w in zip(pairs, ws)]
    Q = maxcut_qubo(n, new_edges)
    vals = sorted(set(float(w) for w in ws))
    return Q, dict(name=name, kind="maxcut_topology_" + weights, n=n, m=len(pairs),
                   sign=-1, weights=vals, n_weight_values=len(vals))


def load_beasley(path, index, name):
    """index-th (0-based) instance of an OR-Library bqp file."""
    with _open(path) as f:
        tok = f.read().split()
    pos = 1
    for k in range(int(tok[0])):
        n, nnz = int(tok[pos]), int(tok[pos + 1])
        pos += 2
        if k == index:
            Q = np.zeros((n, n))
            for t in range(nnz):
                i = int(tok[pos + 3 * t]) - 1
                j = int(tok[pos + 3 * t + 1]) - 1
                v = float(tok[pos + 3 * t + 2])
                if i == j:
                    Q[i, i] -= v
                else:
                    a, b = (i, j) if i < j else (j, i)
                    Q[a, b] -= 2.0 * v
            m = int(np.count_nonzero(np.triu(Q, 1)))
            return Q, dict(name=name, kind="beasley", n=n, m=m, sign=-1,
                           weights=[-100, 100], n_weight_values=None)
        pos += 3 * nnz
    raise IndexError(index)


def catalogue(max_n=5000):
    """All candidate instances as (name, loader-thunk, family-hint)."""
    out = []
    gdir = os.path.join(INST, "gset")
    for fn in sorted(os.listdir(gdir), key=lambda s: int(s[1:])):
        p = os.path.join(gdir, fn)
        with open(p) as f:
            n = int(f.readline().split()[0])
        if n <= max_n:
            out.append((fn, (lambda p=p, fn=fn: load_maxcut(p, fn)), "gset", n))
            # same topology, King's-style random QUBO coefficients (diagnostic)
            out.append((fn + "rf",
                        (lambda p=p, fn=fn: load_topology_random_qubo(p, fn + "rf")),
                        "gset_rf", n))
            # same topology, +-1 or all-+1 MaxCut weights (diagnostic: weight type vs size)
            out.append((fn + "pm",
                        (lambda p=p, fn=fn: load_topology_maxcut(p, fn + "pm", "pm")),
                        "gset_pm", n))
            out.append((fn + "u",
                        (lambda p=p, fn=fn: load_topology_maxcut(p, fn + "u", "u")),
                        "gset_u", n))
    tdir = os.path.join(INST, "dimacs_torus")
    for fn in sorted(os.listdir(tdir)):
        if not fn.endswith(".dat.gz"):
            continue
        p = os.path.join(tdir, fn)
        nm = fn[:-7]
        with _open(p) as f:
            n = int(f.readline().split()[0])
        if n <= max_n:
            out.append((nm, (lambda p=p, nm=nm: load_maxcut(p, nm)), "torus3d", n))
    bp = os.path.join(INST, "orlib", "bqp2500.gz")
    if os.path.exists(bp):
        out.append(("bqp2500-1", (lambda: load_beasley(bp, 0, "bqp2500-1")),
                    "beasley", 2500))
    return out


def energy(Q, x):
    x = np.asarray(x, dtype=float)
    return float(np.diag(Q) @ x + x @ np.triu(Q, 1) @ x)
