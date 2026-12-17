# -*- coding: utf-8 -*-
"""
calculateGraph.py (v7)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Keeps the v6 structure, but mitigates conditioning's 2^s explosion with
"good-solution-based separator value fixing".

Core idea of v7 (relaxing the separator count constraint):
  [P] Solve the Full graph many times with a strong classical solver
      (TabuSampler — the internal engine of the deprecated qbsolv) to
      collect a pool of good solutions with low objective values.
  [F] After finding the separator, **fix the search amount** and fix values:
        free variables = min(s, max_free)  (default 12) — given identically to every graph.
        The remaining (s − free) variables are fixed to their majority value,
        **starting from the variables whose frequency is most concentrated
        (highest confidence)** in the good-solution pool.
      Why a fixed count: previously the free variables were decided by a time
      budget, so larger (= harder) pieces got fewer free variables (n=300 is 2^13,
      n=2000 is 2^9), and grid cells could not be compared against each other.
      Why 12: calls ≈ 2·2^r, and time per call ∝ piece size. Measured at n=2000,
      r=12 takes about 21 minutes per case, the upper bound that finishes the
      whole grid within a day.
  [C] conditioning enumerates only the free variables → cost drops from 2^s to
      2^{s_free}. Even if s is large, it is runnable as long as s_free is small.

Structure:
  Part 1. File loading      — originGraph / groundTruth parsing
  Part 2. separator search  — Multilevel Node Separator (Sanders–Schulz,
                              arXiv:1509.01190) — same as v6
  Part 3. conditioning solver — enumerate only 2^{s_free} free separator
                              variables + solve each piece independently
                              (fixed variables absorbed by clamp)
  Part 4. experiment driver  — [P] collect good-solution pool → [F] frequency
                              fixing → [C] conditioning, contrasted with
                              Full (pool best)

Energy convention:
  E(x) = sum_i Q[i,i] * x_i  +  sum_{i<j} Q[i,j] * x_i * x_j   (x_i in {0,1})
  Q is stored in upper triangular + diagonal form.

Saved files:
  graph/{name}/{name}_result.txt   (detailed experiment results + separator comparison)
  graph/Testresult.json            (experiment result summary)

Usage:
  from generateGraph import build_instance, save_instance
  from calculateGraph import calculate
  save_instance(build_instance(seed=1), "T8B03S1")
  calculate("T8B03S1", usingSimulator=True, num_reads=10)
"""

import os
import json
import time
import dimod
import numpy as np
from itertools import product
from datetime import datetime

try:
    from dwave.system import LeapHybridSampler
except ImportError:
    LeapHybridSampler = None

try:
    from dwave.samplers import TabuSampler
except ImportError:
    try:
        from tabu import TabuSampler
    except ImportError:
        TabuSampler = None

# C++ implementation of SA (formerly neal). If unavailable, fall back to the pure-Python reference (dimod).
try:
    from dwave.samplers import SimulatedAnnealingSampler
except ImportError:
    SimulatedAnnealingSampler = dimod.SimulatedAnnealingSampler

# Always use the graph/ folder next to this script, regardless of the run location
GRAPH_DIR       = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graph")
TESTRESULT_PATH = os.path.join(GRAPH_DIR, "Testresult.json")
SEP  = "═" * 70
THIN = "─" * 70

# ════════════════════════════════════════════════════════════
# Output verbosity
#   True  → print the entire progress (pool / separator / fixing / conditioning / result table)
#   False → print only one starting line and one result line
# To change it from a script:  import calculateGraph; calculateGraph.isDebug = True
# ════════════════════════════════════════════════════════════
isDebug = False


def _dprint(*a, **kw):
    """Print only when isDebug is True."""
    if isDebug:
        print(*a, **kw)


# ════════════════════════════════════════════════════════════
# Verdict (v7.1)
#   WIN  — the decomposition (Sub) has lower energy than the comparison target (= better)
#   DRAW — equal
#   LOSE — the decomposition is worse
# Previously there were only VERIFIED / NOT_VERIFIED, so "lost" and "tied" were
# lumped into one cell. A substantial portion of actual results are ties, so
# these two must be separated to be interpretable.
# A mapping is kept so old result files remain readable.
# ════════════════════════════════════════════════════════════
VERDICTS = ("WIN", "DRAW", "LOSE")
_LEGACY_VERDICT = {"VERIFIED": "WIN", "NOT_VERIFIED": "LOSE"}


def verdict_of(sub_energy, ref_energy, tol=1e-9):
    """Compare Sub vs reference energy → 'WIN'/'DRAW'/'LOSE' (lower energy is better)."""
    if sub_energy < ref_energy - tol:
        return "WIN"
    if ref_energy < sub_energy - tol:
        return "LOSE"
    return "DRAW"


def normalize_verdict(v):
    """Migrate old VERIFIED/NOT_VERIFIED notation to WIN/LOSE."""
    return _LEGACY_VERDICT.get(v, v)


def load_testresult_record(name, path=None):
    """Read (record, verdict) for a single graph from Testresult.json.
    Supports both the v7.1 win/draw/lose buckets and the old verified/not_verified buckets."""
    path = path or TESTRESULT_PATH
    if not os.path.exists(path):
        return None, None
    with open(path, encoding='utf-8') as f:
        tr = json.load(f)
    for bucket in ("win", "draw", "lose", "verified", "not_verified"):
        rec = (tr.get(bucket) or {}).get(name)
        if rec:
            return rec, normalize_verdict(rec.get("verdict")
                                          or normalize_verdict(bucket.upper()))
    return None, None


# ============================================================
# Part 1. File loading
# ============================================================

from generateGraph import load_ground_truth


def _load_qubo_matrix(path: str, n: int) -> np.ndarray:
    """Read originGraph.txt ("coefficient i j", i==j is a linear term) into an (n,n) upper-triangular+diagonal matrix."""
    Q = np.zeros((n, n))
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            c, i, j = line.split()
            a, b = sorted((int(i), int(j)))
            Q[a, b] += float(c)
    return Q


def _ground_truth_from_structure(path: str) -> dict:
    """Read the old GraphStructure.txt, converting it into a ground truth dict.
    (the old generator's planted separator = bridge nodes → corresponds to boundary_vars)"""
    params, clusters, planted = {}, [], []
    mode = None
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if line.startswith('PARAMS:'):
                params = json.loads(line.split(':', 1)[1])
            elif line.startswith('PLANTED_SEPARATOR:'):
                planted = [int(v) for v in line.split(':', 1)[1].split()]
                mode = None
            elif line.startswith('CLUSTERS:'):
                mode = 'clusters'
            elif mode == 'clusters':
                start, stop = line.split()
                clusters.append(list(range(int(start), int(stop))))
    return {"boundary_vars": set(planted),
            "clusters": {i: set(c) for i, c in enumerate(clusters)},
            "tree_edges": [], "params": params,
            "n_nodes": params["n"], "n_edges": None}


def _load_instance(graph_name: str):
    """Read (Q, ground_truth dict) from the graph/{name}/ folder.
    New format (groundTruth.json) takes priority; if absent, fall back to the old format (GraphStructure.txt)."""
    folder = os.path.join(GRAPH_DIR, graph_name)
    gt_path = os.path.join(folder, f"{graph_name}_groundTruth.json")
    if os.path.exists(gt_path):
        gt = load_ground_truth(gt_path)
    else:
        gt = _ground_truth_from_structure(
            os.path.join(folder, f"{graph_name}_GraphStructure.txt"))
    Q = _load_qubo_matrix(os.path.join(folder, f"{graph_name}_originGraph.txt"),
                          gt["n_nodes"])
    return Q, gt


# ============================================================
# Part 2. separator search  (Multilevel Node Separator, Sanders–Schulz)
#   Recursively applies the coarsening → initial separator → FM refinement
#   scheme of the paper "Advanced Multilevel Node Separator Algorithms"
#   (arXiv:1509.01190) (nested dissection style) to make every piece
#   max_block_size or smaller. The algorithm body is in multilevelSeparator.py.
# ============================================================

from multilevelSeparator import multilevel_node_separator, adj_from_matrix


def _sym(Q):
    """Convert upper-triangular Q into a symmetric weight matrix W (diagonal removed).
    The partition algorithm only needs the 'coupling strength', so absolute values are used."""
    W = np.abs(Q + Q.T)
    np.fill_diagonal(W, 0)
    return W




def connected_components(W, removed):
    """Collect the connected components of the remaining graph after removing the removed nodes, via BFS."""
    n = W.shape[0]
    removed = set(removed)
    seen = set(removed)
    comps = []
    for s in range(n):
        if s in seen:
            continue
        stack, comp = [s], []
        while stack:
            v = stack.pop()
            if v in seen:
                continue
            seen.add(v)
            comp.append(v)
            stack.extend(int(u) for u in np.nonzero(W[v])[0] if u not in seen)
        comps.append(sorted(comp))
    return comps


def prune_separator(W, sep, max_piece_size):
    """
    separator minimization (pruning).

    Why it is needed: greedy vertex cover gives a node set that "cuts all
    inter-block edges", but some of those nodes can be removed while the pieces
    stay small enough. Because conditioning cost is 2^s, removing one node halves
    the cost — minimizing s yields more benefit than any other optimization.

    Method: "put each separator node v back into the graph", and if all piece
    sizes remain max_piece_size or smaller after putting it back, definitively
    exclude it.
    (Putting v back merges the pieces adjacent to v into one through v; if the
     merged piece is still a solvable size, then v was never needed in the first place.)

    Traversal order: try nodes with the **smaller** coupling-strength sum first.
    If a strongly-coupled node (bridge) is put back first, the pieces are still
    fragmented so merging stays small and passes → the bridge drops out of the
    separator, and a piece forms in which fragments of different clusters are
    connected through that bridge. Then, each time a cluster fragment is put back,
    a "huge piece merged all the way to the neighboring cluster" is created, hits
    the size bound, and a cascading failure occurs that leaves the separator with
    hundreds of nodes
    (observed on the high-density bridge graphs K5C435, K8C403, K8C473).
    If weakly-coupled nodes (cluster fragments) are put back first, the clusters
    are reassembled first, and the bridge tried last becomes "merging two clusters",
    hits the bound, and stays in the separator — the planted structure is naturally restored.
    """
    sep = set(sep)
    order = sorted(sep, key=lambda v: W[v].sum())      # try putting back weakly-coupled nodes first
    for v in order:
        candidate = sep - {v}
        comps = connected_components(W, candidate)
        if comps and max(len(c) for c in comps) <= max_piece_size:
            sep = candidate                            # pieces stay small enough without v → confirm exclusion
    return sorted(sep)


def find_separator(Q, max_block_size, max_piece_size=None, seed=0):
    """Convenience function bundling all of Part 2: Q → (separator, piece list).

    Recursively applies the multilevel node separator (Sanders–Schulz)
    (nested dissection): if a piece is larger than max_block_size, compute a
    2-way multilevel separator on that piece again to split it, then merge all
    the separated separator nodes and minimize s with prune_separator.

    max_piece_size: the size upper bound for solving a single piece in conditioning.
    """
    if max_piece_size is None:
        max_piece_size = max_block_size                # default: same as the block size upper bound
    W = _sym(Q)
    n = Q.shape[0]

    sep_total = set()
    stack = [sorted(range(n))]                         # pieces still needing partitioning
    sub_seed = seed
    while stack:
        piece = stack.pop()
        if len(piece) <= max_block_size:
            continue
        adj = adj_from_matrix(W, piece)
        S, V1, V2 = multilevel_node_separator(adj, seed=sub_seed)
        sub_seed += 1
        if not S or not V1 or not V2:                  # cannot split further → leave as is
            continue
        sep_total |= S
        # Recursively process the two split blocks (as actual connected components after removing the separator)
        stack.append(sorted(V1))
        stack.append(sorted(V2))

    sep = prune_separator(W, sep_total, max_piece_size)  # ★ minimize s
    comps = connected_components(W, sep)
    return sep, comps


# ============================================================
# Part 3. conditioning solver  (piece solving = D-Wave sampler)
# ============================================================

def _run_sampler(bqm, label: str, usingSimulator: bool, num_reads: int,
                 tabu: bool = False, seed=None):
    """Solve a single BQM with a sampler. Returns (best_sample, elapsed_time, time_limit).

    seed: random seed passed to TabuSampler / SimulatedAnnealingSampler.
      If None, it is not passed (= previous behavior, non-deterministic). If given,
      it fixes the sampler's internal randomness with that seed, making it
      reproducible — to create paper-style 'independent repeated runs', a different
      seed must be given per trial (#3)."""
    if usingSimulator and tabu:
        if TabuSampler is None:
            raise ImportError("TabuSampler not found. Install 'pip install dwave-tabu' or the latest dwave-ocean-sdk.")
        sampler = TabuSampler()
        kw = {} if seed is None else {"seed": int(seed) & 0x7FFFFFFF}
        t0 = time.time()
        sampleset = sampler.sample(bqm, num_reads=num_reads, **kw)
        elapsed = time.time() - t0
        return sampleset.first, elapsed, None
    elif usingSimulator:
        sampler = SimulatedAnnealingSampler()
        kw = {} if seed is None else {"seed": int(seed) & 0x7FFFFFFF}
        t0 = time.time()
        sampleset = sampler.sample(bqm, num_reads=num_reads, **kw)
        elapsed = time.time() - t0
        return sampleset.first, elapsed, None
    else:
        if LeapHybridSampler is None:
            raise ImportError("dwave-ocean-sdk is not installed.")
        with LeapHybridSampler() as sampler:
            tmin = sampler.min_time_limit(bqm)
            t0 = time.time()
            sampleset = sampler.sample(bqm, time_limit=tmin, label=label)
            elapsed = time.time() - t0
        return sampleset.first, elapsed, tmin


def _mat_to_qubo_dict(Q) -> dict:
    """Convert an upper-triangular+diagonal numpy matrix into a QUBO dict for dimod."""
    n = Q.shape[0]
    Qd = {(i, i): float(Q[i, i]) for i in range(n) if Q[i, i] != 0}
    iu, ju = np.triu(Q, 1).nonzero()
    for i, j in zip(iu, ju):
        Qd[(int(i), int(j))] = float(Q[i, j])
    return Qd


def _make_piece_solver(usingSimulator, num_reads, tabu, time_acc, base_seed=None):
    """
    Build the closure that goes in condition_solve's solve_piece slot.
    It takes a piece QUBO (numpy matrix), solves it with a D-Wave sampler, and returns (energy, assignment).
    Accumulates sampler call times into the time_acc list.

    base_seed: if None, no seed is passed to the sampler (previous behavior). If given,
      each call uses base_seed + (0,1,2,...) as the seed, so even solving the same
      piece multiple times uses different (but reproducible) random sequences.
      solve.n_calls holds the number of calls so far (used for the probe count, etc.)."""
    def solve(Qc):
        n = Qc.shape[0]
        Qd = _mat_to_qubo_dict(Qc)
        if not Qd:                                     # a piece with no coupling/linear terms at all
            solve.n_calls += 1
            return 0.0, np.zeros(n, dtype=int)
        bqm = dimod.BinaryQuadraticModel.from_qubo(Qd)
        s = None if base_seed is None else base_seed + solve.n_calls
        best, elapsed, _ = _run_sampler(bqm, "piece", usingSimulator, num_reads,
                                        tabu, seed=s)
        solve.n_calls += 1
        time_acc.append(elapsed)
        x = np.array([int(best.sample.get(i, 0)) for i in range(n)], dtype=int)
        # The energy reported by the sampler is an incremental accumulation during annealing, so on
        # problems with large coefficient sums it has floating-point error around ~1e-6. Recompute it
        # by definition for the solution.
        e = energy(Qc, x)
        return e, x
    solve.n_calls = 0
    return solve


def unconstrained_full_tabu(Q, time_budget_s, usingSimulator, num_reads,
                            tabu, base_seed=None):
    """[v8] Unconstrained baseline — solve the original (full) graph with tabu, without a budget constraint.

    Unlike LNS (budget-respecting) or pool (budget-respecting), this function
    submits **all n variables at once** in a single sampler call. That is, it is a
    strong baseline that **deliberately ignores** the hardware assumption of "you can
    only submit up to 150 logical variables". The goal is to measure "how close/superior
    our budget-respecting Sub is to standard tabu that ignores the budget".

    Fairness: since it would obviously win if run indefinitely, it repeatedly restarts
    only until reaching the wall-clock time time_budget_s (in seconds) that Sub actually
    used, and takes the best of those
    (= 'who finds lower energy under the same time budget').

    Returns: (best_E, best_x, t_unc, n_calls)
    """
    n = Q.shape[0]
    Qd = _mat_to_qubo_dict(Q)
    if not Qd:
        return 0.0, np.zeros(n, dtype=int), 0.0, 0
    bqm = dimod.BinaryQuadraticModel.from_qubo(Qd)
    best_E, best_x, calls = float("inf"), None, 0
    t0 = time.perf_counter()
    while True:
        s = None if base_seed is None else base_seed + calls
        best, _elapsed, _ = _run_sampler(bqm, "unc_full", usingSimulator,
                                         num_reads, tabu, seed=s)
        calls += 1
        x = np.array([int(best.sample.get(i, 0)) for i in range(n)], dtype=int)
        e = energy(Q, x)                           # recompute by definition (floating-point stability)
        if e < best_E:
            best_E, best_x = e, x
        if time.perf_counter() - t0 >= time_budget_s:
            break
    return best_E, best_x, time.perf_counter() - t0, calls


# ============================================================
# Part 3-P. good-solution pool collection  +  frequency-based separator value fixing
# ============================================================

def collect_good_solutions(Q, pool_runs=20, n_good=10, pool_tabu=True,
                           verbose=False):
    """
    Solve the Full graph many times with a strong classical solver to collect good solutions.

    Solver choice: TabuSampler (qbsolv was deprecated in 2022 — the engine qbsolv used
    internally to solve subproblems was exactly tabu search, so it is effectively the
    same performance family, and it also outperformed SA in the King's graph comparison
    experiments). Falls back to SA if not installed.

    Returns: (good_xs, good_Es, t_pool, solver_name)
      good_xs : the top n_good solutions in ascending energy order (list of np.ndarray)
      good_Es : corresponding energies
    """
    n = Q.shape[0]
    bqm = dimod.BinaryQuadraticModel.from_qubo(_mat_to_qubo_dict(Q))

    if pool_tabu and TabuSampler is not None:
        sampler, solver_name = TabuSampler(), "TabuSampler"
    else:
        sampler, solver_name = SimulatedAnnealingSampler(), "SimulatedAnnealingSampler"

    t0 = time.perf_counter()
    # num_reads=pool_runs → restart pool_runs times from different random initial solutions
    sampleset = sampler.sample(bqm, num_reads=pool_runs)
    t_pool = time.perf_counter() - t0

    sols = []
    for rec in sampleset.record:
        x = np.zeros(n, dtype=int)
        for var, val in zip(sampleset.variables, rec.sample):
            x[int(var)] = int(val)
        sols.append((energy(Q, x), x))         # recompute energy by definition
    sols.sort(key=lambda t: t[0])
    good = sols[:n_good]
    good_Es = [e for e, _ in good]
    good_xs = [x for _, x in good]
    if verbose:
        _dprint(f"  [pool] {solver_name} ran {pool_runs} times ({t_pool:.2f}s) → "
              f"adopted {len(good_xs)} good solutions, energy "
              f"[{good_Es[0]:.4f} ~ {good_Es[-1]:.4f}]")
    return good_xs, good_Es, t_pool, solver_name


def clamp_subproblem(Q, block, x, Qu=None, dg=None):
    """Build a sub-QUBO with variables outside block clamped to the values in x.

    The math is identical to condition_solve's 'absorbing fixed separator variables':
    when an outside variable j is frozen to x_j, the coupling term Q_ij·x_i·x_j is
    absorbed into x_i's linear term (Q_ij·x_j). Coupling between outside variables is
    a constant that does not change however block is solved, so it is discarded — the
    returned sub-solution is substituted into the full x and compared relatively with
    energy(), so the constant term is not needed.

    Qu / dg: if np.triu(Q, 1) and np.diag(Q) are precomputed and passed, they are reused.
      LNS calls this function thousands of times, and at n=2000 np.triu(Q,1) newly
      allocates 32MB per call (measured 18ms each). The caller was made to build them
      once and pass them in.

    Returns: (Qb, block_sorted)  — Qb is upper-triangular+diagonal, size |block|
    """
    block = sorted(int(v) for v in block)
    if Qu is None:
        Qu = np.triu(Q, 1)
    if dg is None:
        dg = np.diag(Q)
    Qb = Qu[np.ix_(block, block)].copy()               # coupling inside block (block sorted → keeps upper-triangular)
    Qb[np.diag_indices(len(block))] = dg[block]        # block's original linear terms
    outside = np.setdiff1d(np.arange(Q.shape[0]), block)
    if len(outside):
        coup = Qu[np.ix_(block, outside)] + Qu[np.ix_(outside, block)].T
        Qb[np.diag_indices(len(block))] += coup @ np.asarray(x, dtype=float)[outside]
    return Qb, block


def _random_blocks(n, budget, rng):
    """Randomly shuffle 0..n-1 and evenly partition into blocks of size ≤ budget."""
    perm = rng.permutation(n)
    k = int(np.ceil(n / max(1, budget)))               # even partition → prevents the last block from being left as a single element
    return [np.sort(b) for b in np.array_split(perm, k) if len(b)]


def collect_good_solutions_budgeted(Q, budget, solve_piece, pool_runs=20,
                                    n_good=10, sweeps=5, seed=0,
                                    max_calls=None, verbose=False,
                                    after_restart=None):
    """
    [v7.1] Budget-respecting good-solution pool collection (block coordinate descent / LNS).

    Why it is needed — the fatal flaw of the original collect_good_solutions:
      The original approach feeds the **entire n-variable QUBO** into TabuSampler at once.
      But this whole experiment stands on the hardware constraint of "you can only solve
      up to budget logical variables at a time". Solving the whole thing at once breaks
      that premise, and moreover, since that result is both (a) the comparison reference
      f_full and (b) the basis for separator value fixing, it becomes a circularity of
      "copying the comparison target's answer and then comparing against that target".

    What it does instead:
      Starting from a random initial solution, it randomly partitions the variables into
      blocks of size ≤ budget and solves one block at a time with the sampler (the rest
      clamped at their current values). The number of logical variables submitted in a
      single call **never once** exceeds budget.
      This has the same structure as qbsolv's outer loop, and since it is "a method
      anyone would use when the budget is limited", it also serves as a fair baseline.

    Monotonicity: discard a sub-solution if it is worse than the current one (possible
      since the sampler is a heuristic). The block portion of the current solution is
      always a feasible candidate, so the energy decreases monotonically.

    Termination: if there is no improvement during a sweep, that restart is considered
      converged and stopped, moving on to the next restart. It stops at whichever comes
      first: pool_runs (number of restarts) or max_calls (total number of calls).

    Parameters
      budget    : max number of logical variables that can be fed to the sampler at once (hardware constraint)
      solve_piece: piece solver with the same signature as condition_solve (Qc → (E, x))
      pool_runs : number of random restarts
      sweeps    : max sweeps per restart (1 sweep = one traversal of all blocks)
      max_calls : upper bound on total sampler calls. Used for call-count-matched fair comparison.

    Returns: (good_xs, good_Es, t_pool, solver_name, n_calls)
    """
    n = Q.shape[0]
    rng = np.random.default_rng(seed)
    budget = max(1, min(int(budget), n))
    if budget >= n:
        # If there is only one block, every call is the full problem, so "budget-respecting" becomes meaningless.
        raise ValueError(
            f"budget({budget}) >= n({n}) — there is only 1 block, which is the same as "
            f"solving the whole problem at once. To respect the hardware budget assumption, budget < n is required.")
    # LNS spins the loop below thousands of times. If np.triu(Q,1) is newly built per call,
    # a 32MB allocation + 18ms is incurred each time at n=2000, so build it only once here.
    Qu = np.triu(Q, 1)
    dg = np.diag(Q).copy()
    calls = 0
    sols = []
    t0 = time.perf_counter()

    for _ in range(pool_runs):
        if max_calls is not None and calls >= max_calls:
            break
        x = rng.integers(0, 2, n).astype(int)
        E = energy(Q, x)
        for _ in range(sweeps):
            improved = False
            for blk in _random_blocks(n, budget, rng):
                if max_calls is not None and calls >= max_calls:
                    break
                Qb, blk = clamp_subproblem(Q, blk, x, Qu=Qu, dg=dg)
                # Outside the block is fixed, so the total energy change = the block-part energy change.
                # There is no need to recompute the full energy(Q,·) (O(n²) → O(|blk|²)).
                e_old = energy(Qb, x[blk])
                e_new, xb = solve_piece(Qb)
                calls += 1
                if e_new < e_old - 1e-12:              # accept only on monotone improvement
                    x[blk] = xb
                    E += e_new - e_old
                    improved = True
            if not improved:
                break                                  # converged → move to next restart
            if max_calls is not None and calls >= max_calls:
                break
        # Incremental accumulation (E += Δ) can pile up floating-point error after thousands of steps,
        # so recompute once by definition at the end of each restart to correct it.
        sols.append((energy(Q, x), x))
        # [v9] optional hook after every restart: after_restart(k, sols, calls) -> True
        # stops the restarts early (used by the hybrid pool to probe the agreement).
        # With the default None the loop is exactly the original one.
        if after_restart is not None and after_restart(len(sols), sols, calls):
            break

    t_pool = time.perf_counter() - t0
    if not sols:
        raise RuntimeError(
            f"LNS produced no solutions at all (pool_runs={pool_runs}, "
            f"max_calls={max_calls}). Check that the budget is not 0.")
    sols.sort(key=lambda t: t[0])
    good = sols[:n_good]
    good_Es = [e for e, _ in good]
    good_xs = [x for _, x in good]
    solver_name = f"BudgetedLNS(B={budget})"
    if verbose:
        _dprint(f"  [pool/budget-respecting] {solver_name} {len(sols)} restarts, "
                f"{calls} sampler calls ({t_pool:.2f}s) → {len(good_xs)} good solutions, "
                f"energy [{good_Es[0]:.4f} ~ {good_Es[-1]:.4f}]")
    return good_xs, good_Es, t_pool, solver_name, calls


def pool_disagreement(xs):
    """[v9] Mean pairwise normalised Hamming distance of the solutions xs, each pair
    counted modulo a global complement (min(d, 1 - d)), so that two solutions that
    are bitwise complements of each other (equivalent in a spin-flip-symmetric
    problem) count as agreeing. 0 = identical, 0.5 = unrelated."""
    X = [np.asarray(x, dtype=int) for x in xs]
    ds = []
    for i in range(len(X)):
        for j in range(i + 1, len(X)):
            d = float((X[i] != X[j]).mean())
            ds.append(min(d, 1.0 - d))
    return float(np.mean(ds)) if ds else 0.0


def trajectory_pool(Q, budget, solve_piece, x_start, call_cap, n_good, rng):
    """[v9] Pool built along ONE search trajectory started at x_start.

    Each pass orders the variables by decreasing |local field|, cuts that order into
    blocks of <= budget variables and re-solves every block with the rest clamped
    (accepted on improvement) - the block choice of qbsolv. When a full pass brings
    no improvement the current solution is a local optimum of that move: it is
    recorded as a pool member and budget // 4 random variables are flipped before
    the search continues. The distinct recorded optima, best first, form the pool.
    Members therefore share one basin, so the per-variable vote over them is
    informative even when independent restarts would end in unrelated optima.

    Returns (good_xs, good_Es, calls)."""
    n = Q.shape[0]
    Qu = np.triu(Q, 1)
    dg = np.diag(Q).copy()
    x = np.array(x_start, dtype=int).copy()
    cur = energy(Q, x)
    sols = {x.tobytes(): (cur, x.copy())}
    calls = 0
    while calls < call_cap:
        xf = x.astype(float)
        field = dg + Qu @ xf + xf @ Qu
        order = np.argsort(-np.abs(field))
        improved = False
        for s0 in range(0, n, budget):
            if calls >= call_cap:
                break
            block = np.sort(order[s0:s0 + budget])
            Qb, blk = clamp_subproblem(Q, block, x, Qu=Qu, dg=dg)
            _, xb = solve_piece(Qb)
            calls += 1
            cand = x.copy()
            cand[blk] = xb
            e = energy(Q, cand)
            if e < cur - 1e-12:
                x, cur, improved = cand, e, True
        if not improved:
            sols.setdefault(x.tobytes(), (cur, x.copy()))
            flip = rng.choice(n, size=max(1, min(budget // 4, n)), replace=False)
            x = x.copy()
            x[flip] ^= 1
            cur = energy(Q, x)
    sols.setdefault(x.tobytes(), (cur, x.copy()))
    good = sorted(sols.values(), key=lambda t: t[0])[:n_good]
    return [g[1] for g in good], [g[0] for g in good], calls


def collect_good_solutions_hybrid(Q, budget, solve_piece, pool_runs=20, n_good=10,
                                  sweeps=5, seed=0, probe_runs=4, agree_thresh=0.25,
                                  verbose=False):
    """[v9] Restart pool with an agreement probe; trajectory pool when restarts disagree.

    The restart pool (collect_good_solutions_budgeted) is started as usual. After
    probe_runs restarts the mean pairwise disagreement of those restarts is measured
    (pool_disagreement, no sampler call):

      disagreement <= agree_thresh : the remaining restarts run unchanged, so the
          result is bit-identical to collect_good_solutions_budgeted;
      disagreement >  agree_thresh : independent restarts end in unrelated optima and
          their vote would be noise. The restarts stop, and the rest of the pool's
          call budget (pool_runs x sweeps x number of blocks, minus the calls already
          spent) goes to trajectory_pool, started from the best probe restart.

    Returns (good_xs, good_Es, t_pool, solver_name, n_calls, info) with
    info = dict(kind='restart'|'trajectory', disagreement, probe_runs, agree_thresh)."""
    info = dict(kind="restart", disagreement=None, probe_runs=probe_runs,
                agree_thresh=agree_thresh)

    def hook(k, sols, _calls):
        if k == probe_runs:
            info["disagreement"] = pool_disagreement([x for _, x in sols])
            if info["disagreement"] > agree_thresh:
                info["kind"] = "trajectory"
                return True
        return False

    good_xs, good_Es, t_pool, name, calls = collect_good_solutions_budgeted(
        Q, budget=budget, solve_piece=solve_piece, pool_runs=pool_runs, n_good=n_good,
        sweeps=sweeps, seed=seed, verbose=verbose, after_restart=hook)
    if info["kind"] == "restart":
        return good_xs, good_Es, t_pool, name, calls, info

    n = Q.shape[0]
    b = max(1, min(int(budget), n))
    cap = pool_runs * sweeps * int(np.ceil(n / b)) - calls
    t0 = time.perf_counter()
    rng = np.random.default_rng([int(seed), 9])
    xs, Es, tcalls = trajectory_pool(Q, b, solve_piece, good_xs[0], cap, n_good, rng)
    t_pool += time.perf_counter() - t0
    if verbose:
        _dprint(f"  [pool/hybrid] restarts disagree ({info['disagreement']:.3f} > "
                f"{agree_thresh}) → trajectory pool, {tcalls} more calls, "
                f"energy [{Es[0]:.4f} ~ {Es[-1]:.4f}]")
    return xs, Es, t_pool, f"TrajectoryPool(B={b})", calls + tcalls, info


def separator_value_frequencies(sep, good_xs):
    """For each separator variable v, the fraction of the good-solution pool in which x_v=1."""
    n_pool = len(good_xs)
    return {v: sum(int(x[v]) for x in good_xs) / n_pool for v in sep}


def select_fixed_by_budget(Q, sep, good_xs, max_free=12, max_calls=None,
                           enforce_calls=False, verbose=False, tie_rule="index"):
    """
    [v7 fixing policy — fixed-search-amount version]

    Gives **the same search amount** to every graph:
        free variables = min(s, max_free)  (fixed = s − free)
    The fixing targets are chosen **starting from the variables whose frequency is
    most concentrated (highest confidence)** in the good-solution pool, and fixed to
    that majority value. Removing the highest-confidence ones first minimizes the risk
    of excluding the optimal solution.
    Fixed value: frequency1 > 0.5 → 1, < 0.5 → 0, exactly 0.5 → the value in the pool's best solution.

    Why it was changed this way (problems with the previous 'time budget' approach):
      Previously the number of free variables was decided by "measure the time to solve
      one piece → time budget ÷ that time". As a result, free variables ended up varying
      per graph from 9 to 13, and larger (= harder) pieces actually received less search
      (n=300 is 2^13 = 8,192 cases, n=2000 is 2^9 = 512 cases).
      Since grid cells could not be compared by "how much they improved", it was changed
      to the fixed-count approach.

    Rationale for the max_free value (measured time to solve one piece, num_reads=10):
      Call count ≈ 2·2^r, and time per call is proportional to piece size.
        r=11 → 11 min/case at n=2000,  r=12 → 21 min,  r=13 → 43 min,  r=14 → 86 min
      To finish the whole grid (63 cells) within a day, r=12 is the upper bound.

    max_calls / enforce_calls: a safety mechanism. If enforce_calls=True, it fixes
      additional variables when the expected calls exceed max_calls, but **the default is
      False** — because if additional fixing occurs, the search amount varies per graph
      and the comparison purpose breaks.

    tie_rule: how variables of EQUAL confidence are ordered when the group straddles
      the fixed/free cut-off.
        "index"  (default, the rule of all restart-pool experiments) - by node number.
        "spread" [v9, used with the trajectory pool] - the free slots inside the tied
                 group go to the variables that add the fewest sub-solver calls, i.e.
                 free variables are spread over different pieces instead of piling up
                 around one. A trajectory pool is close to unanimous, so large tied
                 groups are the rule there, and node order would put all free
                 variables in one corner of the separator.

    Returns: (fixed, free, freq, n_budget, n_calls)
      n_budget : number fixed by the count rule
      n_calls  : number additionally fixed by the safety mechanism (always 0 in the default policy)
    """
    freq = separator_value_frequencies(sep, good_xs)
    W = _sym(Q)
    comps = connected_components(W, sep)
    comp_adj = [[v for v in sep if (W[np.ix_(comp, [v])] != 0).any()]
                for comp in comps]

    def est_calls(fixed_now):
        return sum(2 ** len([v for v in adj if v not in fixed_now])
                   for adj in comp_adj)

    def value_of(v):
        f1 = freq[v]
        return 1 if f1 > 0.5 else 0 if f1 < 0.5 else int(good_xs[0][v])

    # descending by confidence (frequency concentration) — ties broken deterministically by node number
    order = sorted(sep, key=lambda v: (-max(freq[v], 1.0 - freq[v]), v))

    # set the free variables to exactly min(s, max_free)
    n_budget = max(0, len(sep) - max_free)
    if tie_rule not in ("index", "spread"):
        raise ValueError(f"tie_rule must be 'index' or 'spread': {tie_rule!r}")
    if tie_rule == "spread" and 0 < n_budget < len(order):
        conf = {v: max(freq[v], 1.0 - freq[v]) for v in sep}
        c = conf[order[n_budget - 1]]
        if abs(conf[order[n_budget]] - c) < 1e-12:           # a tie straddles the cut-off
            a = next(i for i, v in enumerate(order) if abs(conf[v] - c) < 1e-12)
            b = max(i for i, v in enumerate(order) if abs(conf[v] - c) < 1e-12) + 1
            group = order[a:b]
            n_free_in_group = b - n_budget
            comps_of = {v: [k for k, adj in enumerate(comp_adj) if v in adj] for v in group}
            cnt = [0] * len(comp_adj)                       # free variables next to each piece
            for v in order[b:]:
                for k, adj in enumerate(comp_adj):
                    if v in adj:
                        cnt[k] += 1
            freed, cand = [], list(group)
            for _ in range(n_free_in_group):
                best = min(cand, key=lambda v: (sum(2 ** cnt[k] for k in comps_of[v]), v))
                cand.remove(best)
                freed.append(best)
                for k in comps_of[best]:
                    cnt[k] += 1
            order = order[:a] + sorted(cand) + freed + order[b:]
    fixed = {v: value_of(v) for v in order[:n_budget]}
    free = [v for v in sep if v not in fixed]
    if verbose:
        _dprint(f"        [search-amount fixing] s={len(sep)} → {len(free)} free"
              f"(2^{len(free)} = {2 ** len(free):,} cases), {n_budget} fixed, "
              f"expected calls {est_calls(fixed):,}")

    # safety mechanism (disabled by default — enabling it makes the search amount vary per graph)
    n_calls = 0
    if enforce_calls and max_calls:
        for v in order[n_budget:]:
            if est_calls(fixed) <= max_calls:
                break
            fixed[v] = value_of(v)
            free.remove(v)
            n_calls += 1
        if verbose and n_calls:
            _dprint(f"        [safety] expected calls exceeded {max_calls:,}, so "
                  f"{n_calls} additionally fixed → {len(free)} free")
    return fixed, free, freq, n_budget, n_calls


def condition_solve(Q, separator, solve_piece, fixed=None,
                    max_free=25, max_calls=100_000, verbose=False):
    """
    separator + conditioning body (v7: supports frequency-fixed variables).

    Idea recap:
      Removing the separator variable set S splits the graph into pieces C_1..C_m.
      Fixing one value z of S makes each piece a small QUBO that is completely
      independent of the others (since all paths between pieces go through S), and
      the global optimum is
          min_z [ const(z) + sum_c  min_{x_c} E_c(x_c ; z) ]

    v7 extension — fixed:
      separator variables passed in as fixed = {v: 0|1} are clamped to that value and
      excluded from enumeration. Only the free variables R = S − fixed are enumerated
      over 2^{|R|} cases, so the cost drops from 2^s → 2^{s_free}. The coupling terms of
      fixed variables are absorbed as constants into the piece linear terms and the
      const(z) computation.

    Key optimization (memoization, same principle as v6):
      Piece c's lookup table is indexed only by the value pattern of the **free**
      separator variables adjacent to c (adjacent fixed variables are absorbed into base
      in advance). Number of sampler calls = Σ_c 2^{|S_c ∩ R|}.

    Returns: (best_energy, best_x(full assignment), stats)
    """
    n = Q.shape[0]
    S = list(separator)
    s = len(S)
    fixed = dict(fixed or {})
    free = [v for v in S if v not in fixed]
    r = len(free)
    Qu = np.triu(Q, 1)
    W = _sym(Q)
    comps = connected_components(W, S)

    # ---- (a) determine each piece's adjacent separator set S_c (split free/fixed) ----
    comp_sep, comp_free = [], []
    for comp in comps:
        adj = [v for v in S
               if (W[np.ix_(comp, [v])] != 0).any()]   # adjacent if any piece node couples with v
        comp_sep.append(adj)
        comp_free.append([v for v in adj if v not in fixed])

    # ---- cost pre-check: judged by free variables ----
    # (v7: even if s is large, runnable as long as s_free is small via fixing. The limit applies only to free variables.)
    est_calls = sum(2 ** len(a) for a in comp_free)
    if r > max_free or est_calls > max_calls:
        raise RuntimeError(
            f"conditioning cost explosion — s={s} ({r} free), "
            f"expected sampler calls {est_calls:.3g} "
            f"(limits: free variables ≤ {max_free}, calls {max_calls:,}). Aborting.")

    # ---- (b) per-piece lookup table: value pattern of (S_c ∩ R) → (optimal energy, assignment) ----
    tables = []
    piece_solves = 0
    for comp, adj, adjF in zip(comps, comp_sep, comp_free):
        comp = list(comp)
        Qc_base = Qu[np.ix_(comp, comp)].copy()        # coupling terms inside the piece (upper-triangular)
        Qc_base[np.diag_indices(len(comp))] = np.diag(Q)[comp]  # the piece's original linear terms

        # coupling of adjacent **fixed** separator variables is absorbed into base linear terms in advance
        adj_fixed = [v for v in adj if v in fixed]
        if adj_fixed:
            coupX = Qu[np.ix_(comp, adj_fixed)] + Qu[np.ix_(adj_fixed, comp)].T
            zx = np.array([fixed[v] for v in adj_fixed], dtype=float)
            Qc_base[np.diag_indices(len(comp))] += coupX @ zx

        # coupling coefficients of adjacent **free** separator variables
        coup = Qu[np.ix_(comp, adjF)] + Qu[np.ix_(adjF, comp)].T  # (|comp|, |adjF|)

        table = {}
        for zc in product((0, 1), repeat=len(adjF)):   # enumerate only free patterns (2^|S_c∩R|)
            zc_arr = np.array(zc, dtype=float)
            Qc = Qc_base.copy()
            # clamp absorption: Q_fv * x_f * z_v → put (Q_fv * z_v) into x_f's linear term (diagonal)
            if len(adjF):
                Qc[np.diag_indices(len(comp))] += coup @ zc_arr
            table[zc] = solve_piece(Qc)                # solve the piece independently (sampler)
            piece_solves += 1
        tables.append(table)

    # ---- (c) prepare separator-internal constant term: const(z) ----
    # coupling among separators + separator linear terms are determined by z alone, independent of pieces.
    Qss = Qu[np.ix_(S, S)]                             # coupling inside the separator (upper-triangular)
    dss = np.diag(Q)[S]                                # separator linear terms

    # ---- (d) global enumeration: 2^{s_free} free-variable cases (numpy vectorized + chunked) ----
    #
    # Naively computing z^T Qss z per pattern is O(s^2) per pattern, so even with just 20
    # free variables it becomes 1 million × s^2 operations and effectively never finishes.
    # Instead, split z = (fixed part) + (free part) into a **free-variable-only reduced form**
    #     const(z) = C0 + a·p + p^T B p        (p ∈ {0,1}^r)
    # and build the patterns as chunk-wise bit matrices to compute them all at once with numpy.
    # Piece energies are also converted to numpy arrays in the table and fetched with a single indexing.
    S_pos = {v: i for i, v in enumerate(S)}
    free_pos = {v: i for i, v in enumerate(free)}

    zf = np.zeros(s, dtype=float)                      # vector filled with fixed variables only
    for v, val in fixed.items():
        zf[S_pos[v]] = val
    ridx = [S_pos[v] for v in free]                    # positions of free variables within S
    C0 = float(zf @ dss + zf @ Qss @ zf)               # fixed-part constant
    # linear coefficient of free i = own linear term + cross term with fixed variables (both directions)
    a = (dss[ridx] + Qss[np.ix_(ridx, range(s))] @ zf
         + Qss[np.ix_(range(s), ridx)].T @ zf) if r else np.zeros(0)
    B = Qss[np.ix_(ridx, ridx)] if r else np.zeros((0, 0))   # free-free coupling

    # per-piece energy tables as numpy arrays (product order = first bit is MSB)
    tab_E, tab_cols, tab_w = [], [], []
    for table, adjF in zip(tables, comp_free):
        k = len(adjF)
        tab_E.append(np.array([table[zc][0]
                               for zc in product((0, 1), repeat=k)], dtype=float))
        tab_cols.append(np.array([free_pos[v] for v in adjF], dtype=np.int64))
        tab_w.append((1 << np.arange(k - 1, -1, -1)).astype(np.int64))

    total = 1 << r
    CHUNK = 1 << 18
    best_E, best_p = np.inf, 0
    for start in range(0, total, CHUNK):
        stop = min(start + CHUNK, total)
        pat = np.arange(start, stop, dtype=np.int64)
        # pattern integer → bit matrix (column 0 is MSB = free[0])
        bits = ((pat[:, None] >> np.arange(r - 1, -1, -1, dtype=np.int64)) & 1
                ).astype(np.int8) if r else np.zeros((1, 0), dtype=np.int8)
        P = bits.astype(np.float64)
        E = np.full(len(pat), C0)
        if r:
            E += P @ a + ((P @ B) * P).sum(1)          # const(z)
        for Ec, cols, w in zip(tab_E, tab_cols, tab_w):
            if len(cols):
                idx = bits[:, cols].astype(np.int64) @ w
            else:
                idx = np.zeros(len(pat), dtype=np.int64)
            E += Ec[idx]                               # piece energy (table lookup)
        j = int(E.argmin())
        if E[j] < best_E:
            best_E, best_p = float(E[j]), int(pat[j])

    # restore the best pattern
    best_bits = [(best_p >> (r - 1 - i)) & 1 for i in range(r)]
    z_full = zf.copy()
    for v, val in zip(free, best_bits):
        z_full[S_pos[v]] = val
    best_z = tuple(int(t) for t in z_full)
    best_parts = []
    for table, adjF in zip(tables, comp_free):
        zc = tuple(best_bits[free_pos[v]] for v in adjF)
        best_parts.append(table[zc][1])

    # ---- (e) restore the full assignment ----
    x = np.zeros(n, dtype=int)
    for v, zv in zip(S, best_z):
        x[v] = zv
    for comp, xc in zip(comps, best_parts):
        x[list(comp)] = xc

    naive = (2 ** s) * len(comps) if s <= 30 else f"2^{s}×{len(comps)}"
    stats = {'s': s, 's_fixed': s - r, 's_free': r,
             'num_components': len(comps),
             'component_sizes': [len(c) for c in comps],
             'component_sep_sizes': [len(a) for a in comp_sep],
             'component_free_sizes': [len(a) for a in comp_free],
             'piece_solves': piece_solves,             # actual number of piece solves (sampler calls)
             'naive_piece_solves': naive}              # number that would have been needed if naive without fixing
    if verbose:
        _dprint(f"  [conditioning] s={s} ({s - r} fixed, {r} free), "
              f"{len(comps)} pieces {stats['component_sizes']}, "
              f"{piece_solves} sampler calls (naive {naive})")
    return best_E, x, stats


# ============================================================
# Part 4. experiment driver + result saving
# ============================================================

def energy(Q, x):
    """QUBO energy of the binary assignment x.

    In this codebase Q is always stored as upper-triangular+diagonal (diagonal =
    linear terms, upper-triangular = coupling terms) and x is always binary (0/1).
    In the binary case x_i² = x_i, so
        xᵀ Q x = Σ Q_ii x_i²  + Σ_{i<j} Q_ij x_i x_j
               = Σ Q_ii x_i    + Σ_{i<j} Q_ij x_i x_j   (= linear terms + coupling terms)
    which is exactly equal to computing the diagonal separately. So it finishes in a
    single xᵀ Q x, without building a new matrix via np.triu(Q,1) (faster).
    """
    x = np.asarray(x, dtype=float)
    return float(x @ Q @ x)


def _compare_separator(sep, planted):
    """Compare the computed separator against the ground truth (boundary variables)."""
    sep_set, planted_set = set(sep), set(planted)
    return {
        "match":   sep_set == planted_set,           # whether they match exactly
        "missing": sorted(planted_set - sep_set),    # nodes in the ground truth but not found
        "extra":   sorted(sep_set - planted_set),    # nodes not in the ground truth but additionally found
        "common":  sorted(sep_set & planted_set),    # nodes in both
    }


def _write_result_txt(folder, graph_name, sampler_str, verdict,
                      f_full, t_full, tmin_full,
                      E_cond, sep, planted, cmp, stats, t_sep, t_sub_total,
                      E_planted=None, t_planted=None, fixinfo=None,
                      poolinfo=None, E_lns=None, t_lns=None, lns_calls=None,
                      verdict_lns=None):
    path = os.path.join(folder, f"{graph_name}_result.txt")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tmin_str = f"{tmin_full}s" if tmin_full is not None else "N/A"

    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"Experiment graph : {graph_name}\n")
        f.write(f"Experiment time  : {now}\n")
        f.write(f"Sampler          : {sampler_str}\n")
        f.write(f"Conclusion       : {verdict}\n")
        f.write(f"\n{SEP}\n[Full Problem (best of the good-solution pool)]\n{THIN}\n")
        f.write(f"  Energy       : {f_full:.6f}\n")
        f.write(f"  Run time     : {t_full:.2f}s  (time_limit={tmin_str})\n")
        if poolinfo is not None:
            f.write(f"  Pool collection method : {poolinfo['pool_solver']} "
                    f"(mode={poolinfo['pool_mode']})\n")
            if poolinfo['budget_respected']:
                f.write(f"  Budget respected : YES — submits only ≤{poolinfo['budget']} variables "
                        f"at a time ({poolinfo['pool_calls']} sampler calls)\n")
            else:
                f.write(f"  Budget respected : NO — solved all n variables at once. "
                        f"Violates the {poolinfo['budget']}-variable budget assumption, reference upper bound only\n")
        f.write(f"\n{SEP}\n[Sub Problem (frequency fixing + conditioning)]\n{THIN}\n")
        f.write(f"  Optimal energy  : {E_cond:.6f}\n")
        if fixinfo is not None:
            f.write(f"  Value fixing    : of s={stats['s']}, fixed "
                    f"{stats['s_fixed']} / free {stats['s_free']} "
                    f"(limits: free ≤{fixinfo['max_free']}, "
                    f"calls ≤{fixinfo['max_calls']:,} / "
                    f"based on {fixinfo['n_good']} good solutions, "
                    f"count budget {fixinfo['n_budget']} + "
                    f"call budget {fixinfo['n_forced']})\n")
            if fixinfo['fixed']:
                f.write(f"  Fixed variables : "
                        + ", ".join(f"x{v}={val}"
                                    for v, val in sorted(fixinfo['fixed'].items()))
                        + "\n")
            if fixinfo['free']:
                f.write(f"  Free variables  : {sorted(fixinfo['free'])}\n")
        f.write(f"  Piece sizes     : {stats['component_sizes']}\n")
        f.write(f"  Sampler calls   : conditioning {stats['piece_solves']} "
                f"(naive {stats['naive_piece_solves']})\n")
        if poolinfo is not None:
            # Sub does not hold without the pool's fixed values, so the pool is also a cost of Sub
            f.write(f"  Sub total calls : {poolinfo['sub_calls_total']} "
                    f"(= pool {poolinfo['pool_calls'] if poolinfo['pool_calls'] is not None else 'unmeasurable'}"
                    f" + conditioning {stats['piece_solves']})\n")
            f.write(f"  Time breakdown  : pool {poolinfo['t_pool']:.2f}s + "
                    f"separator {poolinfo['t_sep']:.2f}s + "
                    f"conditioning {poolinfo['t_cond']:.2f}s\n")
        else:
            f.write(f"  separator search : {t_sep:.2f}s\n")
        f.write(f"  Total run time : {t_sub_total:.2f}s  (pool included)\n")
        if E_lns is not None:
            f.write(f"\n{SEP}\n[Baseline — budget-respecting LNS (same call count)]\n{THIN}\n")
            f.write(f"  Energy       : {E_lns:.6f}\n")
            f.write(f"  Run time     : {t_lns:.2f}s\n")
            f.write(f"  Sampler calls : {lns_calls} "
                    f"(same budget as Sub total calls)\n")
            f.write(f"  Sub - LNS    : {E_cond - E_lns:+.6f}\n")
            f.write(f"  Verdict(vs LNS): {verdict_lns}\n")
        f.write(f"\n{SEP}\n[Separator comparison (ground truth vs computed)]\n{THIN}\n")
        f.write(f"  Ground truth (boundary vars) : {sorted(planted)}  (s*={len(planted)})\n")
        f.write(f"  Computed separator : {sorted(sep)}  (s={len(sep)})\n")
        f.write(f"  Match            : {'MATCH' if cmp['match'] else 'MISMATCH'}\n")
        if not cmp['match']:
            f.write(f"  Common nodes     : {cmp['common']}  ({len(cmp['common'])})\n")
            f.write(f"  Not-found nodes  : {cmp['missing']}  ({len(cmp['missing'])})\n")
            f.write(f"  Extra-found nodes : {cmp['extra']}  ({len(cmp['extra'])})\n")
            if E_planted is not None:
                f.write(f"\n{SEP}\n[Sub Problem — re-run with the ground-truth (planted) separator]\n{THIN}\n")
                f.write(f"  Optimal energy : {E_planted:.6f}\n")
                f.write(f"  Run time       : {t_planted:.2f}s\n")


def _update_testresult_json(graph_name, f_full, E_cond, usingSimulator, num_reads,
                            t_full=None, t_sub_total=None, sep=None, planted=None,
                            cmp=None, E_planted=None, t_planted=None,
                            fixinfo=None, stats=None,
                            poolinfo=None, E_lns=None, t_lns=None, lns_calls=None,
                            verdict=None, verdict_lns=None):
    if os.path.exists(TESTRESULT_PATH):
        with open(TESTRESULT_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
    else:
        data = {}
    for b in ("win", "draw", "lose"):                  # v7.1: three-way buckets
        data.setdefault(b, {})

    record = {
        "full":        round(f_full, 6),
        "fullTime":    round(t_full, 2)      if t_full      is not None else None,
        "sub":         round(E_cond, 6),
        "subTime":     round(t_sub_total, 2) if t_sub_total is not None else None,
        "isSimulator": usingSimulator,
        "read_nums":   num_reads if usingSimulator else None,
        # v7: good-solution pool + frequency fixing info
        "pool_runs":     fixinfo["pool_runs"]  if fixinfo else None,
        "n_good":        fixinfo["n_good"]     if fixinfo else None,
        "max_free":      fixinfo["max_free"]   if fixinfo else None,
        "s_fixed":       stats["s_fixed"]      if stats   else None,
        "s_free":        stats["s_free"]       if stats   else None,
        "n_forced":      fixinfo["n_forced"]   if fixinfo else None,
        "separator":         sorted(sep)     if sep     is not None else None,
        "planted_separator": sorted(planted) if planted is not None else None,
        "separator_match":   cmp["match"]    if cmp     is not None else None,
        # result of running with the ground-truth (planted) separator on separator mismatch (null on match)
        "subPlanted":     round(E_planted, 6) if E_planted is not None else None,
        "subPlantedTime": round(t_planted, 2) if t_planted is not None else None,
        # v7.1: whether the hardware budget is respected + same-call LNS baseline
        "pool_mode":        poolinfo["pool_mode"]        if poolinfo else None,
        "budget":           poolinfo["budget"]           if poolinfo else None,
        "budget_respected": poolinfo["budget_respected"] if poolinfo else None,
        "pool_calls":       poolinfo["pool_calls"]       if poolinfo else None,
        # sampler calls Sub actually used = pool + conditioning (pool is also Sub's preprocessing)
        "subCallsTotal":    poolinfo["sub_calls_total"]  if poolinfo else None,
        "lns":              round(E_lns, 6) if E_lns is not None else None,
        "lnsTime":          round(t_lns, 2) if t_lns is not None else None,
        "lns_calls":        lns_calls,
        # v7.1: the verdict is one of WIN / DRAW / LOSE (verdict = Sub vs Full,
        #       verdictLns = Sub vs same-call budget-respecting LNS)
        "verdict":          verdict or verdict_of(E_cond, f_full),
        "verdictLns":       verdict_lns,
    }

    bucket = (verdict or verdict_of(E_cond, f_full)).lower()
    for b in list(data):                               # remove from all buckets including old-version ones
        if isinstance(data[b], dict):
            data[b].pop(graph_name, None)
    data[bucket][graph_name] = record

    # Atomic write: first write the complete JSON to a temp file, then rename in one shot with os.replace.
    # Without this, if the process dies during a 4MB dump or another process has the file open,
    # you get a corrupted file mixing "the previous dump's tail + the new dump's body", which causes
    # JSONDecodeError: Extra data on the next run.
    tmp_path = TESTRESULT_PATH + ".tmp"
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, TESTRESULT_PATH)


def calculate(graph_name: str, usingSimulator: bool = True, num_reads: int = 10,
              tabu: bool = False, max_block_size: int = None,
              pool_runs: int = 20, n_good: int = 10,
              pool_tabu: bool = True, max_free: int = 12,
              max_calls: int = 100_000, time_budget: float = 300.0,
              force_fix: bool = False,
              pool_mode: str = "full", pool_budget: int = None,
              pool_sweeps: int = 5, lns_baseline: bool = False,
              unconstrained_baseline: bool = False,
              seed: int = None,
              pool_best_safeguard: bool = True):
    """
    Read the files in the graph/{graph_name}/ folder (outputs of
    generateGraph.save_instance), run the Full (best of the good-solution pool) vs
    Sub (frequency fixing + conditioning) experiment, compare the computed separator
    with the ground truth (boundary variables), and save the results.

    Parameters
      graph_name    : name of the graph to experiment on (folder name under graph/)
      usingSimulator: True → simulator for piece solving / False → LeapHybridSampler
      num_reads     : num_reads value for the piece-solving simulator
      tabu          : solve pieces with TabuSampler (default SA)
      max_block_size: recursive bisection stop size. If None, use the largest ground-truth cluster size
      pool_runs     : [v7] how many times to solve the Full graph to build the solution pool
      n_good        : [v7] how many of the good solutions to compute frequencies from
      pool_tabu     : [v7] pool collection solver — True: TabuSampler / False: SA
      max_free      : [v7] number of free separator variables. Used as a fixed count to
                      give every graph the same search amount (2^min(s,max_free)).
                      Default 12 — measured, at n=2000 one piece solve is about 21 min per
                      case, the upper bound that finishes the whole grid within a day.
      max_calls     : [v7] upper bound on expected sampler calls (absolute limit).
      time_budget   : [v7] for reporting expected elapsed time (seconds). Under the
                      fixed-search-amount policy, it does not limit execution; it only
                      computes and prints the expected time from a one-piece-solve
                      measurement (acts as an actual limit only when force_fix=True).
      force_fix     : [v7] safety mechanism. If True, additionally fix when expected calls
                      exceed the limit. **Default False** — because if additional fixing
                      occurs, the search amount varies per graph and the grid comparison breaks.
      pool_mode     : [v7.1] how to collect the good-solution pool.
                      "full"     — the original approach. Solve all n variables with TabuSampler.
                                   **Violates the hardware budget assumption** (reference upper bound).
                      "budgeted" — budget-respecting. Uses block coordinate descent (LNS)
                                   that submits only up to pool_budget variables to the
                                   sampler at a time. Paper experiments should use this.
                      "hybrid"   — [v9] budget-respecting like "budgeted", but after 4
                                   restarts it measures how much they agree; if they
                                   agree it continues exactly as "budgeted", otherwise
                                   it switches to a trajectory pool (see
                                   collect_good_solutions_hybrid).
      pool_budget   : [v7.1] number of logical variables solvable at once (hardware budget).
                      If None, uses max_block_size — the same value as conditioning's piece
                      upper bound, so both methods are subject to exactly the same constraint.
      pool_sweeps   : [v7.1] max sweeps per restart in budgeted mode.
      lns_baseline  : [v7.1] If True, give the budget-respecting LNS **the same call count**
                      as the sampler calls conditioning actually used (stats['piece_solves'])
                      and run it separately for comparison. This is the core of the fair
                      comparison: both methods use "≤pool_budget variable solves" the same number of times.
      seed          : [v8] algorithm random seed override.
                      None (default) → use the seed stored in the instance and do not pass
                        a seed to the sampler (previous behavior, non-deterministic).
                      If given → the pool initial solution, block partitioning, separator
                        search, LNS, and piece sampler are all derived from this seed. When
                        running the same instance multiple times independently (paper-style
                        trials), giving a different seed per trial makes them different (but
                        reproducible) runs (#3).
      pool_best_safeguard : [v9] If True (default), Sub returns the better of the
                        conditioning result and the pool's best solution. The pool is
                        part of Sub and its calls are already counted, so this costs no
                        extra sampler call. The raw conditioning energy is still
                        reported as stats['sub_energy_cond'], and stats['safeguard_used']
                        says whether the pool best was returned.
    """
    folder = os.path.join(GRAPH_DIR, graph_name)

    if isDebug:
        print(f"\n{SEP}")
        print(f"  Experiment start: {graph_name}")
    else:
        print(f"[start] {graph_name}", flush=True)

    # ── data loading ──────────────────────────────────────────────
    Q, gt = _load_instance(graph_name)
    n = gt["n_nodes"]
    # graphs with no planted structure (e.g. King's graph) have empty boundary_vars/clusters
    planted = sorted(gt.get("boundary_vars") or [])    # ground-truth separator = boundary variables (only when present)
    clusters = gt.get("clusters") or {}
    gt_params = gt.get("params") or {}
    # [v8] algorithm seed: use the explicit override if given, otherwise the instance seed.
    #   Only when an override is given is the sampler's internal randomness also fixed with the seed (reproducibility + trial independence).
    #   Otherwise sampler_base=None → sampler non-deterministic (exactly the previous behavior).
    _seed_given = seed is not None
    seed = int(seed) if _seed_given else (gt_params.get("seed") or 0)
    # base to avoid per-stage sampler seed collisions (separates pool/probe/cond/lns/planted)
    sampler_base = (lambda stage: (seed * 100000 + stage * 10000)) if _seed_given \
        else (lambda stage: None)

    piece_sampler = ("TabuSampler" if (usingSimulator and tabu)
                     else "SimulatedAnnealingSampler" if usingSimulator
                     else "LeapHybridSampler")
    if planted:
        _dprint(f"  n={n}, ground-truth separator (boundary vars): {planted} (s*={len(planted)}), "
              f"{len(clusters)} clusters {sorted(len(m) for m in clusters.values())}")
    else:
        _dprint(f"  n={n}  (no planted separator)")

    # ── [0] determine the hardware budget (= piece size upper bound) ──────────────────
    # v7.1: pool collection needs to know this value, so decide it **before** the pool.
    # max_block_size: when to stop recursive bisection.
    # default = the largest ground-truth cluster + bridge-width margin.
    # Without the margin, a balanced bisection block (n/2^d) slightly exceeds the bound
    # and gets split one more level, and a cut cutting through a cluster can explode
    # (e.g. K8C403W2 n=3238 → should stop at 405 blocks, but with a 403 bound it splits down to 202).
    if max_block_size is None:
        if clusters:
            max_block_size = (max(len(m) for m in clusters.values())
                              + gt_params.get('bridge_width', 1))
        else:
            # no planted structure (e.g. King's graph) → match the bound with multilevel's
            # balance tolerance (1+ε)/2 = 0.65 (ε=0.3) so it finishes in a single bisection.
            # Giving n/2 makes an imbalanced cut within the ε tolerance (e.g. a single-line
            # cut of K15 → 90/120) exceed the bound, forcing an unnecessary second cut and exploding s.
            max_block_size = max(int(n * 0.65), 1)
    budget = int(pool_budget) if pool_budget else max_block_size

    # ── [1] Full Problem = good-solution pool collection ──────────────────
    # v7: solve Full to collect n_good good solutions.
    #   - f_full (comparison reference) = the lowest energy in the pool
    #   - value frequencies of the good solutions → used to fix separator variables
    # v7.1: pool_mode chooses "whether the budget is respected". "full" solves all n
    #       variables at once and violates the hardware assumption, so use it only as a reference upper bound.
    if pool_mode not in ("full", "budgeted", "hybrid"):
        raise ValueError(f"pool_mode must be 'full', 'budgeted' or 'hybrid': {pool_mode!r}")
    # [v9] 'hybrid' respects the budget exactly like 'budgeted'; it only decides, after a
    # few restarts, whether to continue the restarts or to switch to a trajectory pool.
    budgeted_pool = pool_mode in ("budgeted", "hybrid")
    pool_extra = dict(kind="restart", disagreement=None)
    if pool_mode == "hybrid":
        pool_times = []
        pool_piece_solver = _make_piece_solver(usingSimulator, num_reads, tabu,
                                               pool_times, base_seed=sampler_base(1))
        (good_xs, good_Es, t_full, pool_solver, pool_calls,
         pool_extra) = collect_good_solutions_hybrid(
            Q, budget=budget, solve_piece=pool_piece_solver,
            pool_runs=pool_runs, n_good=n_good, sweeps=pool_sweeps,
            seed=seed, verbose=isDebug)
    elif pool_mode == "budgeted":
        pool_times = []
        pool_piece_solver = _make_piece_solver(usingSimulator, num_reads, tabu,
                                               pool_times, base_seed=sampler_base(1))
        good_xs, good_Es, t_full, pool_solver, pool_calls = collect_good_solutions_budgeted(
            Q, budget=budget, solve_piece=pool_piece_solver,
            pool_runs=pool_runs, n_good=n_good, sweeps=pool_sweeps,
            seed=seed, verbose=isDebug)
    else:
        good_xs, good_Es, t_full, pool_solver = collect_good_solutions(
            Q, pool_runs=pool_runs, n_good=n_good, pool_tabu=pool_tabu,
            verbose=isDebug)
        pool_calls = None
        _dprint(f"  [warning] pool_mode='full': solved all of n={n} at once. "
                f"Violates the {budget}-variable budget assumption, so use it only as a reference upper bound.")
    tmin_full = None
    f_full = good_Es[0]

    # ── [2] separator search ───────────────────────────────────────
    t0 = time.perf_counter()
    sep, comps = find_separator(Q, max_block_size=max_block_size, seed=seed)
    t_sep = time.perf_counter() - t0
    _dprint(f"  found separator: {sep} (s={len(sep)}), pieces: {stats_sizes(comps)}")

    # ── separator comparison: ground truth (boundary vars) vs computed result ──────────────
    if planted:
        cmp = _compare_separator(sep, planted)
        if cmp['match']:
            _dprint(f"  separator comparison : MATCH  s=s*={len(planted)}")
        else:
            _dprint(f"  separator comparison : MISMATCH  "
                  f"{len(cmp['common'])} common, missing {cmp['missing']}, "
                  f"extra found {cmp['extra']}")
    else:
        cmp = {"match": None, "missing": [], "extra": sorted(sep), "common": []}
        _dprint(f"  separator comparison : skipped (no planted)")

    # ── [2b] v7: budget-based separator value fixing ──────────────────────
    # if s ≤ max_free, compare all 2^s without fixing; if it exceeds, fix only the excess.
    # The call limit is converted to a time budget by measuring "the time to solve one piece".
    W_probe = _sym(Q)
    big = max(connected_components(W_probe, sep), key=len)
    Qp = np.triu(Q, 1)[np.ix_(big, big)].copy()
    Qp[np.diag_indices(len(big))] = np.diag(Q)[big]
    probe_times = []
    t0 = time.perf_counter()
    _make_piece_solver(usingSimulator, num_reads, tabu, probe_times,
                       base_seed=sampler_base(2))(Qp)
    t_probe = max(time.perf_counter() - t0, 1e-6)
    eff_calls = (max(1, min(max_calls, int(time_budget / t_probe)))
                 if force_fix else max_calls)
    _dprint(f"  [measured] one piece solve {t_probe * 1000:.1f}ms (largest piece {len(big)} nodes)")

    # [v9] ties are spread over pieces only with a trajectory pool; the restart pool keeps
    # the node-order rule of all earlier experiments.
    tie_rule = "spread" if pool_extra["kind"] == "trajectory" else "index"
    fixed, free_vars, freq, n_budget, n_calls_fixed = select_fixed_by_budget(
        Q, sep, good_xs, max_free=max_free, max_calls=eff_calls,
        enforce_calls=force_fix, verbose=isDebug, tie_rule=tie_rule)
    if not fixed:
        _dprint(f"  [fixing] s={len(sep)} ≤ limit {max_free} → "
              f"0 fixed, {len(free_vars)} free (2^{len(free_vars)} full comparison)")
    else:
        _dprint(f"  [fixing] based on {len(good_xs)} good solutions: s={len(sep)} → "
              f"{len(fixed)} fixed, {len(free_vars)} free "
              f"(count budget {n_budget} + call budget {n_calls_fixed})")
        fixed_str = ", ".join(f"x{v}={val}({max(freq[v], 1 - freq[v]):.2f})"
                              for v, val in sorted(fixed.items()))
        _dprint(f"        fixed: {fixed_str}")
    if n_calls_fixed:
        _dprint(f"  [forced fixing] {n_calls_fixed} additionally fixed → "
              f"{len(fixed)} fixed / {len(free_vars)} free")

    sampler_str = (f"pool: {pool_solver}×{pool_runs} ({n_good} good solutions) / "
                   f"fixing budget: free ≤{max_free}, calls ≤{max_calls:,} / "
                   f"piece: {piece_sampler} (num_reads={num_reads})")

    # ── [3] conditioning: enumerate only free variables while solving pieces with the sampler ──
    piece_times = []
    solve_piece = _make_piece_solver(usingSimulator, num_reads, tabu, piece_times,
                                     base_seed=sampler_base(3))
    t0 = time.perf_counter()
    E_cond, x_cond, stats = condition_solve(Q, sep, solve_piece=solve_piece,
                                            fixed=fixed, max_free=max_free,
                                            max_calls=eff_calls, verbose=isDebug)
    t_cond = time.perf_counter() - t0
    # v7.1 cost accounting correction: Sub does not hold without the pool.
    # Since all fixed separator values come from the pool, the pool is Sub's preprocessing,
    # not a cost of Full alone. Previously only t_sep + t_cond was counted, which
    # under-counts the resources Sub actually used and also throws off the same-call baseline.
    t_sub_total = t_full + t_sep + t_cond
    # [v8] the probe sampler call (measuring the time to solve the largest piece once) also uses
    #   real resources, so include it in Sub's call count (#6). The LNS baseline below receives
    #   the same total call count, so the probe must be matched too for 'exactly the same calls' to hold.
    probe_calls = 1
    sub_calls_total = stats['piece_solves'] + (pool_calls or 0) + probe_calls
    assert abs(energy(Q, x_cond) - E_cond) < 1e-6      # verify the recomputed energy of the restored solution matches

    # ── [3a] v9: pool-best safeguard ───────────────────────────────
    # The fixed separator values come from a vote over the pool. When the vote is
    # uninformative (pool members disagree), conditioning can end below the best pool
    # member. That member is already paid for (the pool's calls are part of Sub's
    # call count), so Sub returns whichever of the two is better. No extra calls.
    E_cond_raw = E_cond
    safeguard_used = False
    if pool_best_safeguard and f_full < E_cond - 1e-9:
        E_cond, x_cond = f_full, np.asarray(good_xs[0]).copy()
        safeguard_used = True
        _dprint(f"  [safeguard] conditioning {E_cond_raw:.4f} is worse than the pool best "
                f"{f_full:.4f} → returning the pool best")

    # ── [3b] on separator mismatch: re-run with the ground-truth (planted) separator ──
    # If the computed separator differs from the ground truth, also record the result when
    # using the ground truth, so "the effect of separator quality on energy" can be compared.
    E_planted, t_planted = None, None
    if planted and not cmp['match']:
        _dprint(f"  → mismatch, so re-running with the ground-truth separator (s*={len(planted)})")
        try:
            # apply the same budget rule to the ground-truth separator too
            fixed_p, _, _, _, _ = select_fixed_by_budget(
                Q, planted, good_xs, max_free=max_free, max_calls=eff_calls,
                enforce_calls=force_fix)
            planted_times = []
            solve_p = _make_piece_solver(usingSimulator, num_reads, tabu,
                                         planted_times, base_seed=sampler_base(5))
            t0 = time.perf_counter()
            E_planted, x_planted, stats_p = condition_solve(
                Q, planted, solve_piece=solve_p, fixed=fixed_p,
                max_free=max_free, max_calls=eff_calls, verbose=isDebug)
            t_planted = time.perf_counter() - t0
            assert abs(energy(Q, x_planted) - E_planted) < 1e-6
        except RuntimeError as e:                      # cost explosion, etc.
            _dprint(f"  ground-truth separator re-run failed: {e}")

    # ── [3c] v7.1: call-count-matched budget-respecting baseline (core of the fair comparison) ──
    # Give the LNS **exactly the same number** of sampler calls as conditioning actually used
    # and run it. Both methods use only "≤budget variable solves", so it is the same hardware
    # constraint and the same amount of computation. Winning here is what lets us say "decomposition is beneficial".
    E_lns, t_lns, lns_calls = None, None, None
    if lns_baseline:
        # calls Sub used = pool + conditioning. Omitting the pool makes the baseline run with
        # that much less budget, tilting the comparison in Sub's favor.
        target_calls = sub_calls_total
        _dprint(f"  [baseline] giving the budget-respecting LNS the same {target_calls} calls "
                f"(= pool {pool_calls or 0} + probe {probe_calls} + "
                f"conditioning {stats['piece_solves']}, B={budget})")
        if pool_calls is None:
            _dprint("  [note] pool_mode='full', so the pool's call count cannot be counted "
                    "(the whole thing was solved at once). The LNS receives that much less budget "
                    "— a fair comparison only holds with pool_mode='budgeted'.")
        lns_times = []
        lns_piece_solver = _make_piece_solver(usingSimulator, num_reads, tabu,
                                              lns_times, base_seed=sampler_base(4))
        t0 = time.perf_counter()
        # leave the number of restarts effectively unlimited and cut off only by call count (restart on convergence)
        _lns_xs, lns_Es, _t, _name, lns_calls = collect_good_solutions_budgeted(
            Q, budget=budget, solve_piece=lns_piece_solver,
            pool_runs=10 ** 6, n_good=1, sweeps=10 ** 6,
            seed=seed + 1, max_calls=target_calls, verbose=isDebug)
        t_lns = time.perf_counter() - t0
        E_lns = lns_Es[0]
        _dprint(f"  [baseline] LNS energy {E_lns:.4f} "
                f"({lns_calls} calls, {t_lns:.2f}s) vs Sub {E_cond:.4f} "
                f"→ {verdict_of(E_cond, E_lns)}")

    # ── [3b] unconstrained baseline: tabu on the full graph without a budget (same time as Sub wall) ──
    E_unc, t_unc, unc_calls = None, None, None
    unc_times = []
    if unconstrained_baseline:
        # Give it exactly the wall-clock time Sub actually used (t_sub_total = pool + sep + cond).
        # A strong baseline that ignores the budget constraint and feeds all n variables into tabu at once.
        _dprint(f"  [unconstrained] searching all {n} variables with tabu, no budget, for {t_sub_total:.1f}s (=Sub wall)")
        E_unc, _x_unc, t_unc, unc_calls = unconstrained_full_tabu(
            Q, time_budget_s=t_sub_total, usingSimulator=usingSimulator,
            num_reads=num_reads, tabu=tabu, base_seed=sampler_base(6))
        unc_times.append(t_unc)
        _dprint(f"  [unconstrained] energy {E_unc:.4f} ({unc_calls} restarts, {t_unc:.2f}s) "
                f"vs Sub {E_cond:.4f} → {verdict_of(E_cond, E_unc)}")

    # ── [4] result printing and saving ────────────────────────────────────
    # v7.1: the verdict is one of WIN / DRAW / LOSE based on Sub vs Full.
    v = verdict_of(E_cond, f_full)
    verdict = {
        "WIN":  f"WIN   decomposition energy {E_cond:.4f} < Full energy {f_full:.4f}",
        "LOSE": f"LOSE  Full energy {f_full:.4f} < decomposition energy {E_cond:.4f}",
        "DRAW": f"DRAW  same energy ({f_full:.4f})",
    }[v]
    # if there is an LNS baseline, also record the verdict against it (core of the fair comparison)
    v_lns = verdict_of(E_cond, E_lns) if E_lns is not None else None
    # verdict against the unconstrained baseline (how close/superior Sub is to budget-ignoring tabu)
    v_unc = verdict_of(E_cond, E_unc) if E_unc is not None else None

    if isDebug:
        print(f"\n{SEP}")
        print(f"  {'':38} {'energy':>14}   {'run time':>10}")
        print(f"  {THIN}")
        full_tag = ("[Full (pool best, budget-respecting)]" if budgeted_pool
                    else "[Full (pool best, budget-violating)]")
        print(f"  {full_tag:<38} {f_full:>14.4f}   {t_full:>8.2f}s"
              + (f" ({pool_calls} calls)" if pool_calls is not None else ""))
        print(f"  {'[Sub  (fixed ' + str(len(fixed)) + '/free ' + str(len(free_vars)) + ')]':<38} "
              f"{E_cond:>14.4f}   {t_sub_total:>8.2f}s "
              f"({sub_calls_total} calls = pool {pool_calls or 0} + cond {stats['piece_solves']})")
        if E_lns is not None:
            print(f"  {'[LNS  (same-call baseline)]':<38} {E_lns:>14.4f}   "
                  f"{t_lns:>8.2f}s ({lns_calls} calls)  → Sub {v_lns}")
        if E_unc is not None:
            print(f"  {'[unconstrained (full tabu, same wall)]':<38} {E_unc:>14.4f}   "
                  f"{t_unc:>8.2f}s ({unc_calls} restarts)  → Sub {v_unc}")
        if E_planted is not None:
            print(f"  {'[Sub (ground-truth separator)]':<38} {E_planted:>14.4f}   {t_planted:>8.2f}s")
        print(f"  {THIN}")
        print(f"  {verdict}")
        if planted:
            print(f"  separator: ground truth {planted} (s*={len(planted)}) / "
                  f"computed {sorted(sep)} (s={len(sep)}) → "
                  f"{'match' if cmp['match'] else 'mismatch'}")
        else:
            print(f"  separator: computed (s={len(sep)}) — no planted")
        print(SEP)
    else:
        # minimal output: one result line per graph
        print(f"  {graph_name}: s={len(sep)}(free {len(free_vars)})  "
              f"Full {f_full:.4f} / Sub {E_cond:.4f} ({f_full - E_cond:+.4f})  "
              + (f"/ LNS {E_lns:.4f} (Sub {v_lns}) " if E_lns is not None else "")
              + f" {v}  {t_sub_total:.1f}s")

    fixinfo = {"pool_runs": pool_runs, "n_good": n_good,
               "max_free": max_free, "max_calls": eff_calls,
               "time_budget": time_budget, "t_probe": t_probe,
               "fixed": fixed, "free": free_vars,
               "force_fix": force_fix, "n_budget": n_budget,
               "n_forced": n_calls_fixed}
    poolinfo = {"pool_mode": pool_mode, "budget": budget,
                "pool_sweeps": pool_sweeps, "pool_solver": pool_solver,
                "pool_calls": pool_calls,
                "sub_calls_total": sub_calls_total,
                "t_pool": t_full, "t_sep": t_sep, "t_cond": t_cond,
                "budget_respected": budgeted_pool}
    _write_result_txt(folder, graph_name, sampler_str, verdict,
                      f_full, t_full, tmin_full,
                      E_cond, sep, planted, cmp, stats, t_sep, t_sub_total,
                      E_planted=E_planted, t_planted=t_planted, fixinfo=fixinfo,
                      poolinfo=poolinfo, E_lns=E_lns, t_lns=t_lns,
                      lns_calls=lns_calls, verdict_lns=v_lns)
    _update_testresult_json(graph_name, f_full, E_cond, usingSimulator, num_reads,
                            t_full=t_full, t_sub_total=t_sub_total,
                            sep=sep, planted=planted, cmp=cmp,
                            E_planted=E_planted, t_planted=t_planted,
                            fixinfo=fixinfo, stats=stats,
                            poolinfo=poolinfo, E_lns=E_lns, t_lns=t_lns,
                            lns_calls=lns_calls, verdict=v, verdict_lns=v_lns)
    # [v8] expose time split per the paper's definitions (#5):
    #   - sampler-only: the time the CPU-simulated Ising machine (sampler) actually ran.
    #     What corresponds to the paper's "Total annealing time" is this value, not the wall below.
    #   - wall        : the whole Python wall-clock (may include preprocessing, saving, comparison baseline).
    #   Sub's sampler-only = the sum of pool + probe + conditioning sampler times.
    #   LNS is a separate run, so LNS's sampler-only/wall are kept separately.
    sampler_time_pool = sum(pool_times) if budgeted_pool else None
    sampler_time_probe = sum(probe_times)
    sampler_time_cond = sum(piece_times)
    sampler_time_sub = (sampler_time_pool or 0) + sampler_time_probe + sampler_time_cond
    sampler_time_lns = sum(lns_times) if lns_baseline else None
    sampler_time_unc = sum(unc_times) if unconstrained_baseline else None

    stats = dict(stats)
    stats.update(pool_mode=pool_mode, budget=budget, pool_calls=pool_calls,
                 probe_calls=probe_calls, sub_calls_total=sub_calls_total,
                 E_lns=E_lns, t_lns=t_lns, lns_calls=lns_calls, f_full=f_full,
                 E_unc=E_unc, t_unc=t_unc, unc_calls=unc_calls, verdict_unc=v_unc,
                 sampler_time_unc=sampler_time_unc,
                 verdict=v, verdict_lns=v_lns,
                 # expose the Sub energy in the returned stats
                 # (also written to result.txt / the JSON files)
                 sub_energy=E_cond,
                 # [v9] raw conditioning energy (before the pool-best safeguard)
                 sub_energy_cond=E_cond_raw, safeguard_used=safeguard_used,
                 # [v9] which pool was used (hybrid mode) and how the probe restarts agreed
                 pool_kind=pool_extra["kind"],
                 pool_disagreement=pool_extra["disagreement"], tie_rule=tie_rule,
                 # [v8] record the seed (#3)
                 seed=seed, seed_overridden=_seed_given,
                 # [v8] wall-clock decomposition (#5)
                 t_pool_wall=t_full, t_sep_wall=t_sep, t_probe_wall=t_probe,
                 t_cond_wall=t_cond, t_sub_wall=t_sub_total, t_lns_wall=t_lns,
                 # [v8] sampler-only time = corresponds to the paper's annealing time (#5)
                 sampler_time_pool=sampler_time_pool,
                 sampler_time_probe=sampler_time_probe,
                 sampler_time_cond=sampler_time_cond,
                 sampler_time_sub=sampler_time_sub,
                 sampler_time_lns=sampler_time_lns)
    return stats


def stats_sizes(comps):
    """Piece list → size list (for output)."""
    return [len(c) for c in comps]
