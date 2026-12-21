# -*- coding: utf-8 -*-
"""
summarize_kings.py - aggregate results_kings.ndjson
===================================================
For each (size, subsolver), prints Sub vs {LNS, Atobe, qbsolv, UNC, Full}:
win/n, mean improvement (%), and the Wilcoxon paired one-sided p-value
(H1: Sub < baseline, i.e. Sub is better).

    python summarize_kings.py [results]          # reads results/seed_*/results.ndjson
    python summarize_kings.py results/seed_42/results.ndjson   # a single file also works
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

BASELINES = ["LNS", "qbsolv", "Atobe", "UNC", "Full"]


def _load_file(path, recs):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))


def load(path):
    """Accept either a results directory (reads every seed_*/results.ndjson, and
    any *.ndjson under it) or a single NDJSON file."""
    recs = []
    if os.path.isdir(path):
        files = sorted(set(glob.glob(os.path.join(path, "**", "*.ndjson"),
                                     recursive=True)))
        for fp in files:
            _load_file(fp, recs)
    else:
        _load_file(path, recs)
    return recs


def wilcox_p(sub, base):
    if wilcoxon is None or len(sub) < 6:
        return None
    diff = [b - s for s, b in zip(sub, base)]     # > 0 means Sub is better (lower)
    diff = [0.0 if abs(d) < 1e-6 else d for d in diff]   # float noise counts as a draw
    if all(d == 0 for d in diff):
        return None
    try:
        _, p = wilcoxon(diff, alternative="greater")
        return p
    except Exception:
        return None


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results"
    recs = load(path)
    keys = sorted({(r["side"], r["subsolver"]) for r in recs})
    print("=" * 100)
    print("King's Head-to-Head  (lower energy is better; cell = Sub win/n, "
          "+improvement%, Wilcoxon p)")
    print("=" * 100)
    header = "%-9s %-8s %-4s | " % ("Grid", "Sub mean", "n") + " | ".join(
        "%-22s" % ("vs " + b) for b in BASELINES)
    print(header)
    print("-" * 100)
    for side, sub in keys:
        g = [r for r in recs if r["side"] == side and r["subsolver"] == sub]
        n = len(g)
        subE = [r["Sub"] for r in g]
        cells = []
        for b in BASELINES:
            if not all(b in r for r in g):
                cells.append("%-22s" % "-")
                continue
            baseE = [r[b] for r in g]
            w = sum(1 for s, v in zip(subE, baseE) if s < v - 1e-6)
            m = statistics.mean(100.0 * (v - s) / abs(v) if v else 0.0
                                for s, v in zip(subE, baseE))
            p = wilcox_p(subE, baseE)
            pstr = ("p=%.4f" % p) if p is not None else ("n<6" if n < 6 else "-")
            cells.append("%-22s" % ("%d/%d +%.2f%% %s" % (w, n, m, pstr)))
        print("%-9s %-8.0f %-4d | %s"
              % ("%dx%d" % (side, side), statistics.mean(subE), n,
                 " | ".join(cells)))
    print("=" * 100)
    print("LNS = budgeted local search | qbsolv = impact-based decomposition | "
          "Atobe = competitor cutting | UNC = whole-graph (time-matched) | "
          "Full = best pool solution")


if __name__ == "__main__":
    main()
