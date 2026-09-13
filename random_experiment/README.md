# random_experiment - random-graph degree sweep (independent verification)

Independent re-run of the random-graph benchmark ("Table II") with **multiple
instances per configuration** (the original used a single seed), to map where the
proposed method's advantage over budget-respecting baselines holds.

## What it does
Sweeps the average **degree** at fixed **n** and **block ratio** (budget = round(n*ratio)),
several instances per degree, under **Tabu** and **SA** subsolvers. Methods:

| Method | Note |
|---|---|
| **Sub** | proposed: pool -> multilevel separator -> frequency fixing -> conditioning |
| **LNS** | budgeted local search, same solver-call budget as Sub |
| **qbsolv** | impact-ordered decomposition, same call budget |
| **UNC** | whole-graph, no decomposition, time-matched (classical-only reference) |

**Atobe is excluded**: its King's-grid quadrant cut does not apply to general graphs.

The **separator fraction (sep/n)** is recorded because Sub's advantage is expected to
track it: sparse graphs admit a small separator (Sub wins); dense graphs do not (Sub fades).

## Headline result (SA, n=1000, 10 instances/degree)

Sub beats the general-purpose budget-respecting methods while the separator is small,
and crosses over as the graph densifies:

| degree | sep/n | vs LNS | vs qbsolv |
|---|---|---|---|
| 2–3 | ≤0.15 | 10/10, p=.001 | 10/10, p=.001 |
| 4 | 0.24 | 10/10, p=.001 | tie |
| 5 | 0.32 | tie | loses |
| ≥6 | ≥0.38 | loses | loses |

**Applicability boundary ≈ sep/n 0.25.** Sub is the right tool for sparse /
small-separator graphs — King's grids sit well inside the winning regime — and is
not intended for dense graphs where no small separator exists. This is scope, not a
flaw: it is exactly where decomposition can help. See `../EXPERIMENTS_AND_FINDINGS.md` §5.

## Run
```
pip install -r requirements.txt
python run_random.py                       # n=1000, ratio=0.15, degree 2..30, 10 instances, tabu+sa
python run_random.py --degrees 2 4 8 16 30 --seeds 42 43   # quick subset
python summarize_random.py                 # aggregate results/ by degree (win rate, %, Wilcoxon)
```
Each instance seed writes to `results/seed_<seed>/results.ndjson` (fully reproducible).

## Parallel across machines / windows
Give each a disjoint `--seeds` list; results merge by folder:
```
python run_random.py --seeds 42 43 44
python run_random.py --seeds 45 46 47
python summarize_random.py                 # after gathering all results/seed_*/
```

## Reading the result
In `summarize_random.py`, read the **vs LNS** column down the degree axis: Sub should
**win at low degree** (small separator, positive %, low Wilcoxon p) and **lose as degree
grows** (dense, negative %). That crossover is the method's honest applicability boundary.

## Notes
- Very dense graphs may trip the conditioning cost guard; such runs are recorded with `ok=false` and skipped in the summary.
- Coefficients follow the random-graph generator: quadratic U(-5,5), linear U(-1,1).
