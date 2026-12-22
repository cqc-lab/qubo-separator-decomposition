# Tables 1-3 and S4 Table of the paper from the stored records: mean values, relative
# differences to the connected-block LNS (CB), W/D/L of CB against each method (differences
# below 1e-6 are draws) and two-sided exact Wilcoxon signed-rank p-values on the non-draw pairs.
# In the records, Sub is separator conditioning (SepCond in the paper) and LNS is the
# random-block LNS (RB-LNS).
#   python control_connected_block/make_tables.py
import glob, json, os
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.dirname(HERE)
def load(p): return [json.loads(l) for f in sorted(glob.glob(p)) for l in open(f, encoding="utf-8") if l.strip()]
rnd, bench = load(os.path.join(HERE, "results_ext_random.ndjson")), load(os.path.join(HERE, "results_ext_bench.ndjson"))
kings = load(os.path.join(ART, "control_connected_block", "results_connected_block.ndjson"))
EPS = 1e-6
def wdl(units, m):
    d = [u["CB"] - u[m] for u in units]
    w = sum(x < -EPS for x in d); l = sum(x > EPS for x in d)
    nz = [x for x in d if abs(x) >= EPS]
    p = wilcoxon(nz, alternative="two-sided", method="exact").pvalue if nz else float("nan")
    return w, len(d) - w - l, l, p
def rel_ratio_of_means(units, m):   # negative = method m worse than CB
    a, b = np.mean([u["CB"] for u in units]), np.mean([u[m] for u in units])
    return (a - b) / abs(a) * 100
def rel_mean_of_ratios(units, m):
    return np.mean([(u["CB"] - u[m]) / abs(u["CB"]) for u in units]) * 100
def cell(units, m, rel):
    w, d, l, p = wdl(units, m)
    return "$%+.2f$ (%d/%d/%d)" % (rel(units, m), w, d, l), p

print("== King's")
for side in (25, 35, 50):
    u = [r for r in kings if r["side"] == side]
    ms = ["LNS", "qbsolv", "Atobe", "Sub", "CB", "UNC"]
    print(side * side, " & ".join("$%.1f$" % np.mean([r[m] for r in u]) for m in ms), "| CB W/D/L:",
          " ".join("%s %d/%d/%d p=%.3f" % ((m,) + wdl(u, m)) for m in ms if m != "CB"),
          "| rel:", " ".join("%s %+.2f" % (m, rel_ratio_of_means(u, m)) for m in ms if m != "CB"), "| calls %.0f" % np.mean([r["calls"] for r in u]))

print("\n== Random (rows: d & s/n & LNS & qbsolv & Sub & UNC)")
src = {(r["degree"], r["seed"]): r for r in load(os.path.join(ART, "random_experiment", "results_random_sa.ndjson")) if r.get("ok")}
for d in sorted({r["degree"] for r in rnd}):
    u = [r for r in rnd if r["degree"] == d]
    sn = np.mean([src[(d, r["seed"])]["sep"] / src[(d, r["seed"])]["n"] for r in u])
    cells = [cell(u, m, rel_ratio_of_means) for m in ("LNS", "qbsolv", "Sub", "UNC")]
    print("%g & %.3f & " % (d, sn) + " & ".join(c for c, _ in cells) + r"\\   %% p: " + " ".join("%.3f" % p for _, p in cells) + " calls %.0f" % np.mean([r["calls"] for r in u]))

print("\n== Benchmarks by family")
fam = [("2D torus, rf (9)", [f"G{i}rf" for i in (11,12,13,32,33,34,48,49,50)]), ("2D torus MaxCut (9)", [f"G{i}" for i in (11,12,13,32,33,34,48,49,50)]),
       ("planar-type MaxCut (12)", [f"G{i}" for i in list(range(14,22)) + [51,52,53,54]]), ("planar-type, rf (2)", ["G14rf", "G51rf"]), ("3D torus MaxCut (2)", ["toruspm3-8-50", "torusg3-8"])]
by = defaultdict(list)
for r in bench: by[r["name"]].append(r)
inst = {k: {m: np.mean([r[m] for r in v]) for m in ["CB", "LNS", "qbsolv", "Sub", "UNC"]} for k, v in by.items()}
for name, ins in fam:
    u = [inst[i] for i in ins]
    cells = [cell(u, m, rel_mean_of_ratios) for m in ("LNS", "qbsolv", "Sub", "UNC")]
    print(name + " & " + " & ".join(c for c, _ in cells) + r"\\   %% p: " + " ".join("%.3f" % p for _, p in cells))
    runs = [r for i in ins for r in by[i]]
    print("     run-level CB W/D/L: " + " ".join("%s %d/%d/%d" % ((m,) + wdl(runs, m)[:3]) for m in ("LNS", "qbsolv", "Sub", "UNC")), "runs", len(runs))

print("\n== S4 rows (per instance): instance & n & runs & calls & LNS & qbsolv & Sub & CB & UNC & CB vs LNS & vs qbsolv & vs Sub & vs UNC")
rows = []
for k in sorted(by, key=lambda s: (by[s][0]["n"], s)):
    v = by[k]
    def c(m):
        w, d, l, _ = wdl(v, m)
        return "%d/%d/%d ($%+.2f$)" % (w, d, l, -rel_ratio_of_means(v, m))   # positive = CB better
    rows.append("%s & %d & %d & %.0f & %s & %s \\\\" % (k.replace("_", "\\_"), v[0]["n"], len(v), np.mean([r["calls"] for r in v]),
                " & ".join("%.1f" % -np.mean([r[m] for r in v]) for m in ("LNS", "qbsolv", "Sub", "CB", "UNC")),
                " & ".join(c(m) for m in ("LNS", "qbsolv", "Sub", "UNC"))))
print("\n".join(rows))

print("\n== Exploratory trajectory-pool variant of Sub vs CB (not call-matched: CB used the restart-pool call counts)")
for k in sorted(os.listdir(os.path.join(ART, "benchmark_experiment", "results_hybrid"))):
    h = [r for r in load(os.path.join(ART, "benchmark_experiment", "results_hybrid", k, "results.ndjson")) if r.get("ok") and r.get("subsolver", "sa") == "sa"]
    if k not in by: print("  %-14s (no CB run)" % k); continue
    print("  %-14s hybrid Sub %.1f (calls %.0f) | CB %.1f (calls %.0f) | CB better by %+.2f%%" % (k, -np.mean([r["Sub"] for r in h]), np.mean([r["sub_calls"] for r in h]),
          -inst[k]["CB"], np.mean([r["calls"] for r in by[k]]), (np.mean([r["Sub"] for r in h]) - inst[k]["CB"]) / abs(inst[k]["CB"]) * 100))
