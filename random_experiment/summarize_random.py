# -*- coding: utf-8 -*-
"""
summarize_random.py - aggregate the random-graph degree sweep
=============================================================
For each (degree, subsolver), reports Sub vs {LNS, qbsolv, UNC}: win/n, mean
improvement (%), Wilcoxon paired one-sided p (H1: Sub better), and the mean
separator fraction (sep/n). This maps where Sub's advantage holds: it should win
at low degree (small separator) and fade / lose as the graph gets denser.

    python summarize_random.py [results]
"""
import glob
import json
import os
import statistics
import sys

try:
    from scipy.stats import wilcoxon
except Exception:
    wilcoxon = None

BASELINES = ["LNS", "qbsolv", "UNC"]  # the multi-instance method is not reproduced (see run_random.py)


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


def wilcox_p(sub, base):
    if wilcoxon is None or len(sub) < 6:
        return None
    diff = [b - s for s, b in zip(sub, base)]
    diff = [0.0 if abs(d) < 1e-6 else d for d in diff]   # float noise counts as a draw
    if all(d == 0 for d in diff):
        return None
    try:
        _, p = wilcoxon(diff, alternative="greater")
        return p
    except Exception:
        return None


def main():
    args = [a for a in sys.argv[1:] if a != "--raw"]
    raw = "--raw" in sys.argv[1:]   # --raw: conditioning result without the pool-best safeguard
    path = args[0] if args else "results"
    recs = [r for r in load(path) if r.get("ok", True)]
    if not recs:
        print("no (ok) records found in %s" % path)
        return
    n = recs[0]["n"]
    ratio = recs[0].get("ratio")
    subs = sorted({r["subsolver"] for r in recs})
    degrees = sorted({r["degree"] for r in recs})
    print("=" * 108)
    print("Random-graph degree sweep  (n=%s, ratio=%s, budget=%s; lower energy better)"
          % (n, ratio, recs[0].get("budget")))
    print("cell = Sub win/n (+improvement%%, Wilcoxon p);  sep/n = mean separator fraction")
    print("Sub = %s" % ("raw conditioning result (--raw)" if raw
                        else "min(conditioning, pool best)  [pool-best safeguard]"))
    print("=" * 108)
    for sub in subs:
        print("\n--- subsolver: %s ---" % sub)
        print("%-7s %-4s %-7s | %s" % ("degree", "n", "sep/n",
              " | ".join("%-24s" % ("vs " + b) for b in BASELINES)))
        print("-" * 100)
        for d in degrees:
            g = [r for r in recs if r["subsolver"] == sub and r["degree"] == d]
            if not g:
                continue
            m = len(g)
            # Sub returns the better of the conditioning result and the pool best
            # (pool-best safeguard, zero extra calls); old records store both.
            subE = [r["Sub"] if raw or r.get("Full") is None else min(r["Sub"], r["Full"])
                    for r in g]
            sepfrac = statistics.mean((r["sep"] or 0) / r["n"] for r in g)
            cells = []
            for b in BASELINES:
                baseE = [r[b] for r in g]
                w = sum(1 for s, v in zip(subE, baseE) if s < v - 1e-6)
                imp = statistics.mean(100.0 * (v - s) / abs(v) if v else 0.0
                                      for s, v in zip(subE, baseE))
                p = wilcox_p(subE, baseE)
                pstr = ("p=%.4f" % p) if p is not None else ("n<6" if m < 6 else "-")
                cells.append("%-24s" % ("%d/%d %+.2f%% %s" % (w, m, imp, pstr)))
            print("%-7g %-4d %-7.3f | %s" % (d, m, sepfrac, " | ".join(cells)))
    print("=" * 108)
    print("Read the 'vs LNS' column top-to-bottom: Sub should win (positive, low p) at "
          "low degree and\nlose (negative) as degree grows -- the crossover is the "
          "method's applicability boundary.")


if __name__ == "__main__":
    main()
