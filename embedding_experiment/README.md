# embedding_experiment — physical-qubit savings (why decomposition is necessary)

Minor-embeds the QUBO interaction graph onto a real D-Wave QPU topology
(**Pegasus** = Advantage, **Zephyr** = Advantage2) with `minorminer`, and compares:

- **FULL** — embed the entire N-variable graph in one solver call.
- **DECOMPOSED** — embed each budget-`B` subproblem separately.

The headline metric is the **physical qubits required in a single solver call**
(what must fit on the QPU), reported with the max chain length. Minor-embedding
depends only on graph *connectivity*, not on the QUBO coefficients.

## Headline result (King's, Pegasus / Advantage, 5640 qubits, B = 150)

| Size | FULL graph | Decomposed (per-call max) | Result |
|---|---|---|---|
| 1225 | 2730 qubits, chain 6, 33% success | **226 qubits, chain 3** | **12.1× fewer qubits/call** |
| 2500 | **no embedding found** (infeasible) | **239 qubits, chain 3** (all pieces embed) | **infeasible → feasible** |

At 1225 the full graph already needs ~half the QPU and is hard to find; at **2500 it
does not embed at all**, while every budget piece embeds comfortably. This is the
quantitative answer to *"why is decomposition necessary?"* and the defense of the
UNC-under-SA loss in the King's experiment — UNC's whole-graph solve cannot run on
the target hardware.

## Run

```bash
pip install minorminer dwave-networkx networkx numpy

# King's, Advantage (Pegasus). Use a generous timeout/seeds for a robust claim.
python measure_qubit_savings.py --benchmark kings --sizes 35 50 --budget 150 \
    --target pegasus --timeout 120 --seeds 5

# Advantage2 (Zephyr):
python measure_qubit_savings.py --benchmark kings --sizes 50 --budget 150 \
    --target zephyr --timeout 120 --seeds 5 --no-full   # once full is known to fail

# Your method's real decomposition (instead of the built-in geometric stand-in):
#   dump {"nodes":[...], "edges":[[i,j],...], "subproblems":[[...],[...]]}
python measure_qubit_savings.py --from-json my_instance.json --target pegasus
```

## Notes

- `find_embedding` is a stochastic heuristic; a failure within the time budget is
  reported as "no embedding within T s" — a legitimate, citable result. Run several
  `--seeds` and report the success rate.
- The target is the *ideal* hardware graph; real QPUs have ~5% inoperable qubits, so
  these are optimistic (lower-bound) qubit counts.
- `--decomp geometric` is a fast grid separator stand-in; `--decomp multilevel` uses
  the reproduced paper method (`qubo_decompose.py`); `--from-json` plugs in the real
  `calculateGraph` decomposition for the final paper numbers.

## Files

- `measure_qubit_savings.py` — the embedding driver.
- `qubo_decompose.py` — reproduced multilevel nested-dissection decomposition.
