# -*- coding: utf-8 -*-
"""
summarize_bench.py - aggregate results/<instance>/results.ndjson
================================================================
Per instance and sub-solver: mean objective (published sign, larger is better)
of every method over the runs, Sub's win/draw/loss count against each baseline,
the separator ratio s/n and Sub's mean call count and wall-clock time.

Sub is reported WITH the pool-best safeguard: Sub = better of the conditioning
result and the pool's best solution. Records written before the safeguard was
added to the solver hold the raw conditioning energy; for them the safeguarded
value is min(Sub, Full), which is exact (the safeguard uses no sampler call).
--raw shows the conditioning result without the safeguard.

Usage:  python -I summarize_bench.py [--results-dir results] [--subsolver sa] [--raw]
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
METHODS = ("Sub", "LNS", "qbsolv", "UNC", "Full")


def load(results_dir):
    recs = []
    root = os.path.join(HERE, results_dir)
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name, "results.ndjson")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                recs += [json.loads(l) for l in f if l.strip()]
    return recs


def wdl(a, b):
    """a, b = energies (lower is better). Returns wins/draws/losses of a."""
    a, b = np.asarray(a), np.asarray(b)
    return int((a < b - 1e-9).sum()), int((np.abs(a - b) <= 1e-9).sum()), \
        int((a > b + 1e-9).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--subsolver", default="sa")
    ap.add_argument("--raw", action="store_true",
                    help="conditioning result without the pool-best safeguard")
    args = ap.parse_args()

    recs = [r for r in load(args.results_dir)
            if r.get("ok") and r["subsolver"] == args.subsolver]
    for r in recs:
        cond = r.get("Sub_cond", r["Sub"])            # raw conditioning energy
        r["_saved"] = cond > r["Full"] + 1e-9         # safeguard returns the pool best
        r["Sub"] = cond if args.raw else min(cond, r["Full"])
    names = []
    for r in recs:
        if r["name"] not in names:
            names.append(r["name"])
    rows = []
    for name in names:
        rs = [r for r in recs if r["name"] == name]
        n = rs[0]["n"]
        row = dict(name=name, n=n, runs=len(rs),
                   s_over_n=float(np.mean([r["sep"] for r in rs])) / n,
                   calls=float(np.mean([r["sub_calls"] for r in rs])),
                   t_sub=float(np.mean([r["t_sub_wall"] for r in rs])),
                   saved=sum(r["_saved"] for r in rs),
                   pool="/".join(sorted({(r.get("pool_kind") or "restart")[:4] for r in rs})),
                   dis=(float(np.mean([r["pool_disagreement"] for r in rs]))
                        if all(r.get("pool_disagreement") is not None for r in rs)
                        else float("nan")))
        for m in METHODS:
            row[m] = -float(np.mean([r[m] for r in rs]))
        for m in ("LNS", "qbsolv", "UNC"):
            row["wdl_" + m] = wdl([r["Sub"] for r in rs], [r[m] for r in rs])
            row["gain_" + m] = 100.0 * (row["Sub"] - row[m]) / abs(row[m])
        rows.append(row)

    rows.sort(key=lambda r: r["s_over_n"])
    print("%-15s %5s %4s %5s | %9s %9s %9s %9s %9s | %-9s %7s | %-9s %7s | %-9s %7s | %6s %6s | %-9s %5s %4s"
          % ("instance", "n", "runs", "s/n", "Sub", "LNS", "qbsolv", "UNC", "pool",
             "vs LNS", "gain%", "vs qbsolv", "gain%", "vs UNC", "gain%", "calls", "t(s)",
             "pool kind", "disag", "safe"))
    for r in rows:
        print("%-15s %5d %4d %5.3f | %9.1f %9.1f %9.1f %9.1f %9.1f | %-9s %+7.2f | %-9s %+7.2f | %-9s %+7.2f | %6.0f %6.1f | %-9s %5.2f %4d"
              % (r["name"], r["n"], r["runs"], r["s_over_n"], r["Sub"], r["LNS"],
                 r["qbsolv"], r["UNC"], r["Full"],
                 "%d/%d/%d" % r["wdl_LNS"], r["gain_LNS"],
                 "%d/%d/%d" % r["wdl_qbsolv"], r["gain_qbsolv"],
                 "%d/%d/%d" % r["wdl_UNC"], r["gain_UNC"], r["calls"], r["t_sub"],
                 r["pool"], r["dis"], r["saved"]))


if __name__ == "__main__":
    main()
