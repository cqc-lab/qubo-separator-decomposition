# -*- coding: utf-8 -*-
"""
run_fixrule.py - ablation of the separator FIXING RULE (which variables, which values)
=====================================================================================
Same pool, same separator, same seeds as Table I (seeds 52..61, SA); only the rule
that decides which separator variables are fixed and to which value is swapped:

  conf   (paper)  fix the k most confident variables, each to its majority value
  random          fix k variables chosen uniformly at random, majority value
  least           fix the k LEAST confident variables, majority value (adversarial order)
  best            confidence order, but each fixed to its value in the best pooled solution

With r_max = 12 the order rule decides which 12 variables stay free; with r_max = 0
every variable is fixed, so only the value rule (conf vs best) matters.
`conf` must reproduce results_ablation.ndjson exactly.

The core solver is not modified: the rule is swapped by replacing
calculateGraph.select_fixed_by_budget for the duration of one calculate() call.

    python run_fixrule.py --seeds 52 53          # one process per seed group
    python summarize_fixrule.py results_fixrule
"""
import argparse
import contextlib
import io
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import sys  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))  # shared decomposition modules
import calculateGraph as cg  # noqa: E402
from calculateGraph import calculate  # noqa: E402
from run_kings import B, NUM_READS, POOL_RUNS, N_GOOD  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
_ORIG = cg.select_fixed_by_budget


def make_rule(rule, rng_seed):
    """Return a drop-in replacement for select_fixed_by_budget implementing `rule`."""
    if rule == "conf":
        return _ORIG

    def select(Q, sep, good_xs, max_free=12, max_calls=None,
               enforce_calls=False, verbose=False):
        freq = cg.separator_value_frequencies(sep, good_xs)

        def majority(v):
            f1 = freq[v]
            return 1 if f1 > 0.5 else 0 if f1 < 0.5 else int(good_xs[0][v])

        conf_order = sorted(sep, key=lambda v: (-max(freq[v], 1.0 - freq[v]), v))
        if rule == "random":
            order = list(sorted(sep))
            np.random.default_rng(rng_seed).shuffle(order)
            value_of = majority
        elif rule == "least":
            order = conf_order[::-1]
            value_of = majority
        elif rule == "best":
            order = conf_order
            value_of = lambda v: int(good_xs[0][v])  # noqa: E731
        else:
            raise ValueError(rule)
        n_budget = max(0, len(sep) - max_free)
        fixed = {v: value_of(v) for v in order[:n_budget]}
        free = [v for v in sep if v not in fixed]
        return fixed, free, freq, n_budget, 0

    return select


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sides", type=int, nargs="+", default=[25, 35, 50])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(52, 62)))
    ap.add_argument("--rules", nargs="+", default=["random", "least", "best"],
                    choices=["conf", "random", "least", "best"])
    ap.add_argument("--max-free", type=int, nargs="+", default=[12, 0])
    ap.add_argument("--results-dir", default="results_fixrule")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    for inst_seed in args.seeds:
        seed_dir = os.path.join(HERE, args.results_dir, "seed_%d" % inst_seed)
        os.makedirs(seed_dir, exist_ok=True)
        out_file = os.path.join(seed_dir, "fixrule.ndjson")
        cg.TESTRESULT_PATH = os.path.join(seed_dir, "Testresult.json")
        done = set()
        if args.resume and os.path.exists(out_file):
            with open(out_file, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        done.add((r["side"], r["rule"], r["max_free"]))
        for n_side in args.sides:
            name = "KP%dS%d" % (n_side, inst_seed)
            assert os.path.isdir(os.path.join(HERE, "graph", name)), "missing instance " + name
            for mf in args.max_free:
                for rule in args.rules:
                    # with every variable fixed, the ORDER rules coincide with `conf`
                    if mf == 0 and rule in ("random", "least"):
                        continue
                    if (n_side, rule, mf) in done:
                        continue
                    cg.select_fixed_by_budget = make_rule(rule, 1000 + inst_seed)
                    t0 = time.perf_counter()
                    try:
                        with contextlib.redirect_stdout(io.StringIO()):
                            st = calculate(name, usingSimulator=True, num_reads=NUM_READS,
                                           tabu=False, max_block_size=B, pool_runs=POOL_RUNS,
                                           n_good=N_GOOD, max_free=mf, max_calls=200000,
                                           force_fix=False, pool_mode="budgeted",
                                           pool_budget=B, lns_baseline=False,
                                           unconstrained_baseline=False,
                                           seed=1000 + inst_seed,
                                           pool_best_safeguard=False)
                    finally:
                        cg.select_fixed_by_budget = _ORIG
                    rec = dict(inst_seed=inst_seed, n=n_side * n_side, side=n_side,
                               subsolver="sa", rule=rule, max_free=mf,
                               Sub=st["sub_energy"], Full=st["f_full"],
                               sub_calls=st.get("sub_calls_total"),
                               cond_calls=st.get("piece_solves"),
                               s=st.get("s"), s_free=st.get("s_free"),
                               algo_seed=1000 + inst_seed,
                               wall=round(time.perf_counter() - t0, 2))
                    with open(out_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    print("inst%d %dx%d rule=%-6s r_max=%-2d | Sub=%.1f calls=%s  %.0fs"
                          % (inst_seed, n_side, n_side, rule, mf, rec["Sub"],
                             rec["sub_calls"], rec["wall"]), flush=True)


if __name__ == "__main__":
    main()
