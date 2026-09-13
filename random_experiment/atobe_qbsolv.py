# -*- coding: utf-8 -*-
"""
atobe_qbsolv.py  -  [added baselines] Atobe et al. (QUBO model cutting) & qbsolv-style
======================================================================================
This module adds two baselines to the King's-graph comparison without modifying the
core solver (calculateGraph.py); it reuses that module's helpers (`energy`,
`clamp_subproblem`, `_make_piece_solver`) so the baselines run on the SAME instances,
SAME subsolver, and the SAME solver-call budget as the proposed method.

- qbsolv_solve : qbsolv-family standard decomposition solver. Tiles the variables into
  budget-sized subQUBOs ordered by their local-field IMPACT, solves each with the
  subsolver, iterates, and perturbs when a full pass stalls. (v8's LNS uses RANDOM
  blocks; qbsolv uses IMPACT-ordered blocks -- that is the distinction.)
- atobe_solve  : Atobe-Tawada-Togawa (MWSCAS 2024). From a set of tentative solutions,
  picks the least-varied variable as the cutting variable, cuts the King's grid into
  4 quadrants around its row/column (recursively), solves each piece, and composes.
  Parameters NI / NE / NS.

Both take `solve_piece` (a closure built by v8's `_make_piece_solver`; the caller
chooses Tabu vs SA) and run only until `solve_piece.n_calls < target_calls`, so they
are CALL-MATCHED (target_calls = Sub's sub_calls_total). Fully reproducible from `seed`
(np.random.default_rng + seeded subsolver). Returns (best_energy, best_x). Energy is
recomputed with v8's `energy(Q, x) = x^T Q x`.
"""
import numpy as np

from calculateGraph import energy, clamp_subproblem


# --------------------------------------------------------------------------- #
# Shared: one budget-respecting block sweep (random blocks) -- to improve a start
# --------------------------------------------------------------------------- #
def _budgeted_pass(Q, budget, x, solve_piece, rng, Qu, dg):
    n = Q.shape[0]
    perm = rng.permutation(n)
    k = int(np.ceil(n / max(1, budget)))
    cur = energy(Q, x)
    for block in np.array_split(perm, k):
        if len(block) == 0:
            continue
        block = np.sort(block)
        Qb, blk = clamp_subproblem(Q, block, x, Qu, dg)
        _, xb = solve_piece(Qb)
        cand = x.copy(); cand[blk] = xb
        e = energy(Q, cand)
        if e < cur - 1e-12:
            x, cur = cand, e
    return x, cur


# --------------------------------------------------------------------------- #
# qbsolv-style: impact-ordered subQUBO tiling + perturbation, call-matched
# --------------------------------------------------------------------------- #
def qbsolv_solve(Q, budget, solve_piece, target_calls, seed):
    n = Q.shape[0]
    rng = np.random.default_rng(seed)
    Qu = np.triu(Q, 1); dg = np.diag(Q)
    x = rng.integers(0, 2, n).astype(int)
    cur = energy(Q, x)
    best_x, best_e = x.copy(), cur
    start = solve_piece.n_calls

    while solve_piece.n_calls - start < target_calls:
        xf = x.astype(float)
        field = dg + Qu @ xf + xf @ Qu          # per-variable local field (both couplings)
        order = np.argsort(-np.abs(field))       # descending |field|
        improved = False
        for s in range(0, n, budget):
            if solve_piece.n_calls - start >= target_calls:
                break
            block = np.sort(order[s:s + budget])
            Qb, blk = clamp_subproblem(Q, block, x, Qu, dg)
            _, xb = solve_piece(Qb)
            cand = x.copy(); cand[blk] = xb
            e = energy(Q, cand)
            if e < cur - 1e-12:
                x, cur, improved = cand, e, True
                if e < best_e:
                    best_x, best_e = x.copy(), e
        if not improved:                          # stalled -> perturb (escape)
            m = max(1, budget // 4)
            flip = rng.choice(n, size=min(m, n), replace=False)
            x = x.copy(); x[flip] ^= 1
            cur = energy(Q, x)
    return best_e, best_x


# --------------------------------------------------------------------------- #
# Atobe: recursive King's-grid 4-way cut (cutting variable = least-varied variable)
# --------------------------------------------------------------------------- #
def _kings_cut_blocks(n_side, varied, budget):
    """Recursive quadrant cut removing the row/column of the least-varied node.
    Returns (blocks, fixed)."""
    idx = lambda r, c: r * n_side + c
    fixed, blocks = set(), []
    stack = [(0, n_side, 0, n_side)]
    while stack:
        r0, r1, c0, c1 = stack.pop()
        if (r1 - r0) * (c1 - c0) <= budget:
            blocks.append([idx(r, c) for r in range(r0, r1) for c in range(c0, c1)])
            continue
        best, bestv = None, 2.0
        for r in range(r0, r1):
            for c in range(c0, c1):
                v = varied[idx(r, c)]
                if v < bestv:
                    bestv, best = v, (r, c)
        rc, cc = best
        for c in range(c0, c1):
            fixed.add(idx(rc, c))
        for r in range(r0, r1):
            fixed.add(idx(r, cc))
        for a0, a1 in ((r0, rc), (rc + 1, r1)):
            for b0, b1 in ((c0, cc), (cc + 1, c1)):
                if a1 > a0 and b1 > b0:
                    stack.append((a0, a1, b0, b1))
    blocks = [[v for v in b if v not in fixed] for b in blocks]
    return [b for b in blocks if b], fixed


def atobe_solve(Q, n_side, budget, solve_piece, target_calls, seed,
                NI=20, NE=10, NS=5):
    """Atobe Algorithm 1: a pool of NI tentative solutions that are (line 6-7)
    improved by local search every outer loop, and (line 8-22) used NE times to
    define a tentative solution + variedness, cut the King's grid around the
    least-varied variable, solve the pieces, and compose. Keep the best NI."""
    n = Q.shape[0]
    assert n_side * n_side == n, "atobe_solve requires a King's grid QUBO"
    rng = np.random.default_rng(seed)
    Qu = np.triu(Q, 1); dg = np.diag(Q)
    start = solve_piece.n_calls

    def budget_left():
        return solve_piece.n_calls - start < target_calls

    pool = []                                     # [line 1-3] NI initial solutions
    for _ in range(NI):
        x = rng.integers(0, 2, n).astype(int)
        x, e = _budgeted_pass(Q, budget, x, solve_piece, rng, Qu, dg)
        pool.append((e, x))
    pool.sort(key=lambda t: t[0])
    best_e, best_x = pool[0]

    while budget_left():
        # [line 6-7] local search on EVERY pool member (this is what keeps the
        # tentative solutions -- and hence the cut -- accurate; missing it makes
        # the method markedly weaker).
        improved = []
        for e, x in pool:
            if budget_left():
                x, e = _budgeted_pass(Q, budget, x.copy(), solve_piece, rng, Qu, dg)
            improved.append((e, x))
            if e < best_e - 1e-12:
                best_e, best_x = e, x
        pool = improved

        # [line 8-22] NE cut-and-solve extractions
        for _ in range(NE):
            if not budget_left():
                break
            sel = np.array([pool[int(rng.integers(0, len(pool)))][1]
                            for _ in range(NS)])
            freq = sel.mean(axis=0)
            varied = 1.0 - np.abs(2.0 * freq - 1.0)   # 0 = never varies, 1 = most varied
            tent = (freq >= 0.5).astype(int)
            blocks, _fixed = _kings_cut_blocks(n_side, varied, budget)
            x = tent.copy()
            for block in blocks:
                if not budget_left():
                    break
                block = np.sort(block)
                Qb, blk = clamp_subproblem(Q, block, tent, Qu, dg)
                _, xb = solve_piece(Qb)
                x[blk] = xb
            e = energy(Q, x)
            pool.append((e, x))
            if e < best_e - 1e-12:
                best_e, best_x = e, x

        pool.sort(key=lambda t: t[0])
        pool = pool[:NI]                          # [line 24] keep the best NI
    return best_e, best_x
