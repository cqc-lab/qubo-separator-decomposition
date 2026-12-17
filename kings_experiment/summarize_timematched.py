# -*- coding: utf-8 -*-
"""Sub against baselines that received FACTOR x Sub's calls
(results_timematched/seed_*/tm.ndjson). Energies: lower is better.
'cm' = the call-matched result of the same baseline (from results_timing)."""
import glob
import json
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def wdl(a, b):
    w = sum(x < y - 1e-9 for x, y in zip(a, b))
    l = sum(x > y + 1e-9 for x, y in zip(a, b))
    return "%d/%d/%d" % (w, len(a) - w - l, l)


def mean(v):
    return sum(v) / len(v)


def main():
    rows = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(HERE, "results_timematched", "seed_*",
                                           "tm.ndjson"))):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows[(r["subsolver"], r["n"], r["factor"])].append(r)
    for key in sorted(rows):
        rs = rows[key]
        S = [r["Sub"] for r in rs]
        print("%s n=%d factor=%.2f k=%d | Sub mean %.1f | calls %.0f -> %.0f"
              % (key[0], key[1], key[2], len(rs), mean(S),
                 mean([r["sub_calls"] for r in rs]),
                 mean([r["baseline_calls"] for r in rs])))
        for b in ("LNS", "qbsolv", "Atobe"):
            cm = [r[b + "_cm"] for r in rs]
            tm = [r[b] for r in rs]
            print("   %-6s call-matched: mean %.1f, Sub W/D/L %s, gain %+.3f%% | "
                  "x%.2f calls: mean %.1f, Sub W/D/L %s, gain %+.3f%%"
                  % (b, mean(cm), wdl(S, cm), 100 * (mean(cm) - mean(S)) / abs(mean(cm)),
                     key[2], mean(tm), wdl(S, tm),
                     100 * (mean(tm) - mean(S)) / abs(mean(tm))))


if __name__ == "__main__":
    main()
