# -*- coding: utf-8 -*-
"""Summarize the connected-block LNS control (Table 3 of the paper).

    python control_connected_block/summarize_control.py [results_connected_block.ndjson]

W/D/L are counted from the control's side (lower energy is better); p is a one-sided
Wilcoxon signed-rank test on the non-draw pairs (differences below 1e-6 count as draws)."""
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results_connected_block.ndjson")
R = {}
for line in open(path, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        R[(r["side"], r["seed"])] = r          # one record per instance


def wdl(a, b, tol=1e-6):
    w = sum(x < y - tol for x, y in zip(a, b))
    l = sum(x > y + tol for x, y in zip(a, b))
    return "%d/%d/%d" % (w, len(a) - w - l, l)


def p_less(a, b, tol=1e-6):
    d = np.asarray(a) - np.asarray(b)
    d = d[np.abs(d) >= tol]                     # differences below tol are draws (float noise)
    if d.size == 0:
        return float("nan")
    return wilcoxon(d, alternative="less").pvalue   # exact distribution for small samples


print("n      k   control      Sub          UNC          | ctrl vs Sub  p       | ctrl vs UNC  p       | calls")
for side in sorted({s for s, _ in R}):
    S = [R[k] for k in sorted(R) if k[0] == side]
    cb = np.array([r["CB"] for r in S]); sub = np.array([r["Sub"] for r in S]); unc = np.array([r["UNC"] for r in S])
    print("%-6d %-3d %-12.1f %-12.1f %-12.1f | %-12s %-7.4f | %-12s %-7.4f | %.0f" % (
        side * side, len(S), cb.mean(), sub.mean(), unc.mean(),
        wdl(cb, sub), p_less(cb, sub), wdl(cb, unc), p_less(cb, unc), np.mean([r["calls"] for r in S])))
