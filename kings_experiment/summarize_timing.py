"""Per-stage wall-clock table from results_timing/seed_*/timing.ndjson.

Clean records (idle machine, see results_timing/CLEAN_BOUNDARY.txt):
seeds 52-55 all sizes, seed 56 sides 25 and 35.  --all includes the rest.
"""
import argparse
import glob
import json
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def is_clean(r):
    s = r["inst_seed"]
    return s <= 55 or (s == 56 and r["side"] in (25, 35))


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--results-dir", default=os.path.join(HERE, "results_timing"))
    a = ap.parse_args()

    rows = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(a.results_dir, "seed_*", "timing.ndjson"))):
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if a.all or is_clean(r):
                    rows[(r["subsolver"], r["side"])].append(r)

    cols = [("pool", "t_pool_wall"), ("sep", "t_sep_wall"), ("probe", "t_probe_wall"),
            ("cond", "t_cond_wall"), ("Sub", "t_sub_wall"), ("LNS", "t_lns_wall"),
            ("qbsolv", "t_qbsolv_wall"), ("Atobe", "t_atobe_wall"), ("UNC", "t_unc")]
    print("%-5s %5s %3s %6s | " % ("solv", "n", "k", "calls")
          + " ".join("%7s" % c for c, _ in cols) + " | sep%  Sub/LNS Sub/qbs")
    for key in sorted(rows):
        rs = rows[key]
        m = {c: mean([r[k] for r in rs]) for c, k in cols}
        calls = mean([r["sub_calls_total"] for r in rs])
        print("%-5s %5d %3d %6.0f | " % (key[0], rs[0]["n"], len(rs), calls)
              + " ".join("%7.2f" % m[c] for c, _ in cols)
              + " | %4.1f  %7.2f %7.2f" % (100 * m["sep"] / m["Sub"], m["Sub"] / m["LNS"],
                                           m["Sub"] / m["qbsolv"]))


if __name__ == "__main__":
    main()
