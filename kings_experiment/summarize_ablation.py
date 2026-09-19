# -*- coding: utf-8 -*-
"""
summarize_ablation.py - aggregate the r_max ablation written by run_ablation.py
===============================================================================
For each (size, subsolver, r_max): mean Sub energy, mean total calls
(pool + probe + conditioning), mean conditioning calls, and the number of
instances in which that setting is beaten by the paper setting (r_max = 12).
If results_atobefixed.ndjson (Table I) is present, also counts how many
instances each setting beats the call-matched LNS baseline of Table I (same
seeds), and checks that r_max = 12 reproduces Table I's Sub exactly.

    python summarize_ablation.py [results_ablation] [results_atobefixed.ndjson]
"""
import glob
import json
import os
import statistics
import sys


def load(path):
    recs = []
    files = ([path] if os.path.isfile(path)
             else sorted(glob.glob(os.path.join(path, "**", "*.ndjson"), recursive=True)))
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    recs.append(json.loads(line))
    return recs


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results_ablation"
    ref_path = sys.argv[2] if len(sys.argv) > 2 else "results_atobefixed.ndjson"
    recs = load(path)
    ref = {}
    if os.path.exists(ref_path):
        for r in load(ref_path):
            ref[(r["side"], r["subsolver"], r["inst_seed"])] = r
    subs = sorted({r["subsolver"] for r in recs})
    sides = sorted({r["side"] for r in recs})
    rs = sorted({r["max_free"] for r in recs})
    for sub in subs:
        print("\n--- subsolver: %s ---" % sub)
        print("%-6s %-6s %-5s %-12s %-8s %-8s %-9s %-9s %s"
              % ("grid", "n", "rmax", "Sub mean", "calls", "cond", "lost/r12", "beatsLNS", "matchesTableI"))
        for side in sides:
            for rmax in rs:
                g = sorted([r for r in recs if r["subsolver"] == sub and r["side"] == side
                            and r["max_free"] == rmax], key=lambda r: r["inst_seed"])
                if not g:
                    continue
                g12 = {r["inst_seed"]: r for r in recs if r["subsolver"] == sub
                       and r["side"] == side and r["max_free"] == max(rs)}
                lost = sum(1 for r in g if r["inst_seed"] in g12
                           and r["Sub"] > g12[r["inst_seed"]]["Sub"] + 1e-6)
                beats = "-"
                match = "-"
                if ref:
                    have = [r for r in g if (side, sub, r["inst_seed"]) in ref]
                    if have:
                        beats = "%d/%d" % (sum(1 for r in have
                                               if r["Sub"] < ref[(side, sub, r["inst_seed"])]["LNS"] - 1e-6),
                                           len(have))
                        if rmax == 12:
                            match = all(abs(r["Sub"] - ref[(side, sub, r["inst_seed"])]["Sub"]) < 1e-6
                                        for r in have)
                print("%-6s %-6d %-5d %-12.1f %-8.1f %-8.1f %-9s %-9s %s"
                      % ("%dx%d" % (side, side), side * side, rmax,
                         statistics.mean(r["Sub"] for r in g),
                         statistics.mean(r["sub_calls"] for r in g),
                         statistics.mean(r["cond_calls"] for r in g),
                         "%d/%d" % (lost, len(g)), beats, match))
        # LaTeX-ready block: rows = r_max, cols = per size (mean E, mean calls)
        print("\nLaTeX rows (%s): r_max & " % sub
              + " & ".join("E_%d & calls" % (s * s) for s in sides))
        for rmax in rs:
            cells = []
            for side in sides:
                g = [r for r in recs if r["subsolver"] == sub and r["side"] == side
                     and r["max_free"] == rmax]
                if g:
                    cells.append("$%.1f$ & %d" % (statistics.mean(r["Sub"] for r in g),
                                                   round(statistics.mean(r["sub_calls"] for r in g))))
                else:
                    cells.append("- & -")
            print("%d & %s \\\\" % (rmax, " & ".join(cells)))


if __name__ == "__main__":
    main()
