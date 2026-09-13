# Scalable QUBO Decomposition via Multilevel Vertex Separators — Code & Data

Anonymized artifact for double-blind review. Code and experimental data for the
paper *Scalable QUBO Decomposition for Size-Limited Quantum Annealers via
Multilevel Vertex Separators*.

The method decomposes a large QUBO by finding a **multilevel vertex separator** of
its interaction graph, fixing most separator variables by their frequency in a
pool of low-energy solutions, and enumerating only the few remaining free
variables — so each resulting subproblem fits a per-call size budget `B` and can
be solved on a size-limited Ising machine / quantum annealer.

## Repository layout

| Folder | What it does |
|---|---|
| `kings_experiment/` | Quality head-to-head on King's-graph QUBOs (Sub vs. LNS, qbsolv, Atobe, UNC). |
| `random_experiment/` | Generality / applicability boundary on connected random graphs (degree sweep). |
| `embedding_experiment/` | Minor-embedding (qubit-savings) study: full graph vs. decomposed pieces on the D-Wave Advantage (Pegasus) topology. |
| `qpu_experiment/` | Validation on a **real** D-Wave Advantage QPU: the pieces embed and anneal on hardware. |
| `EXPERIMENTS_AND_FINDINGS.md` | Consolidated write-up of all experiments and results. |

Each folder is self-contained (it carries its own copy of the decomposition
modules) and has its own `README.md` with detailed options.

## Requirements

```bash
pip install -r requirements.txt   # numpy, dwave-ocean-sdk (dwave-samplers, minorminer, dwave-system), ...
```

Python 3.10+ is recommended.

## Running the experiments

```bash
# Quality on King's graphs
python kings_experiment/run_kings.py          # then: python kings_experiment/summarize_kings.py

# Generality on random graphs
python random_experiment/run_random.py        # then: python random_experiment/summarize_random.py

# Embedding / qubit savings (classical minor-embedding, no QPU time)
python embedding_experiment/measure_qubit_savings.py

# Real-QPU validation (needs a D-Wave Leap token; see below)
python qpu_experiment/qpu_validation.py --dry           # classical check, 0 QPU time
python qpu_experiment/qpu_validation.py --pilot         # smallest instance on the QPU, then stop
python qpu_experiment/qpu_validation.py --repeats 3     # full run (budget-guarded, resumable with --resume)
```

See each folder's `README.md` for the full set of options.

## Notes

- **QUBO instances are regenerated deterministically** from fixed seeds by the run
  scripts, so the generated `graph/` instances are not checked in. Re-running a
  script reproduces the exact same instances used in the paper.
- **Included data:** consolidated results are provided
  (`kings_experiment/results_atobefixed.ndjson`, `random_experiment/results_sa/`,
  `qpu_experiment/qpu_results.json`) so the summaries and tables can be reproduced
  without re-running every experiment.
- **Real-QPU experiment** requires a D-Wave Leap API token, supplied via the
  `DWAVE_API_TOKEN` environment variable (never hard-code it). It uses a
  QPU-annealing solver (Pegasus / Advantage), **not** a hybrid solver. Run `--dry`
  first (no QPU time) and `--pilot` before a full run; the full run is budget-
  guarded and stops before exhausting the configured QPU-time budget.
