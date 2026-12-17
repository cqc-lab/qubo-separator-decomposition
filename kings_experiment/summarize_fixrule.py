# -*- coding: utf-8 -*-
"""
summarize_fixrule.py - aggregate the fixing-rule ablation written by run_fixrule.py
===================================================================================
The paper rule `conf` (fix the most confident separator variables, each to its
majority value) is taken from the r_max ablation (results_ablation.ndjson: same
pool, separator and seeds), the other rules from results_fixrule/.

For each size and each alternative rule: mean energy of both rules, the number of
instances in which `conf` is better / equal / worse, the mean gain of `conf`
(positive = `conf` lower energy), and the mean number of sub-solver calls.

  random  fix randomly chosen variables (majority value)         r_max = 12
  least   fix the LEAST confident variables (majority value)     r_max = 12
  best    confidence order, values of the best pooled solution   r_max = 12 and 0

    python summarize_fixrule.py [results_fixrule] [results_ablation.ndjson]
"""
import glob
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    files = ([path] if os.path.isfile(path)
             else sorted(glob.glob(os.path.join(path, "**", "*.ndjson"), recursive=True)))
    recs = []
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            recs += [json.loads(l) for l in f if l.strip()]
    return recs


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results_fixrule")
    ref_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "results_ablation.ndjson")
    conf = {(r["side"], r["subsolver"], r["max_free"], r["inst_seed"]): r
            for r in load(ref_path)}
    recs = load(path)
    groups = sorted({(r["side"], r["subsolver"], r["max_free"], r["rule"]) for r in recs},
                    key=lambda g: (g[0], g[1], -g[2], g[3]))
    print("conf = paper rule; W/T/L and gain are conf versus the alternative rule "
          "(lower energy better)")
    print("%-5s %-4s %-5s %-7s %3s | %12s %12s | %-8s %8s | %9s %9s"
          % ("n", "sub", "r_max", "rule", "k", "E(conf)", "E(rule)", "W/T/L", "gain%",
             "calls conf", "calls rule"))
    print("-" * 104)
    for side, sub, mf, rule in groups:
        g = [r for r in recs if (r["side"], r["subsolver"], r["max_free"], r["rule"])
             == (side, sub, mf, rule)]
        pairs = [(conf[(side, sub, mf, r["inst_seed"])], r) for r in g
                 if (side, sub, mf, r["inst_seed"]) in conf]
        if not pairs:
            continue
        w = sum(1 for c, r in pairs if c["Sub"] < r["Sub"] - 1e-6)
        l = sum(1 for c, r in pairs if c["Sub"] > r["Sub"] + 1e-6)
        gain = statistics.mean(100.0 * (r["Sub"] - c["Sub"]) / abs(r["Sub"]) for c, r in pairs)
        print("%-5d %-4s %-5d %-7s %3d | %12.1f %12.1f | %-8s %+8.3f | %9.0f %9.0f"
              % (side * side, sub, mf, rule, len(pairs),
                 statistics.mean(c["Sub"] for c, _ in pairs),
                 statistics.mean(r["Sub"] for _, r in pairs),
                 "%d/%d/%d" % (w, len(pairs) - w - l, l), gain,
                 statistics.mean(c["sub_calls"] for c, _ in pairs),
                 statistics.mean(r["sub_calls"] for _, r in pairs)))


if __name__ == "__main__":
    main()
