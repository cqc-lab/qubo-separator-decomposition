# QPU experiment (Table IV)

Runs the proposed pipeline on a live D-Wave Advantage QPU (`Advantage_system6`,
5612 working qubits, Pegasus topology) and compares it with annealing the whole
graph directly, on King's graphs of side `L ∈ {25, 30, 35, 40, 45, 50}`
(625–2500 variables), instance seed 52, `B = 150`, 1000 reads per call.

## Protocol

**Decomposition.** The low-energy pool is computed classically (off the QPU); the
separator is found and its variables frequency-fixed as in the classical
experiments; every piece sub-QUBO of the conditioning step is then minor-embedded
(`minorminer`, one embedding per piece) and annealed on the QPU, and the pieces
are composed into a full solution. The number of QPU calls equals the number of
conditioning solves, `Σ_C 2^{|R_C|}`.

**Whole graph.** The full interaction graph is minor-embedded with 20 `minorminer`
seeds (600 s each); the embedding with the smallest maximum chain length is kept.
It is then annealed as many times as the decomposition made QPU calls (same
`num_reads` per call) and the best sample over all calls is reported, together
with the chain-break fraction of the call that produced it. At 2500 variables no
embedding was found in 20 seeds.

Chain strength: uniform torque compensation (prefactor 1); chain-break
resolution: majority vote.

## Files

| File | Contents |
|---|---|
| `qpu_validation.py` | The experiment script (decomposition runs, whole-graph runs, embedding probes). |
| `qpu_results.json` | Decomposition results (QPU-conditioned energy per repeat, classical reference, chain statistics, QPU time). |
| `qpu_wholegraph.json` | Whole-graph results (best energy, matched call count, qubits, max chain length, chain-break fraction at the best sample). |

## Commands

```bash
export DWAVE_API_TOKEN=...                      # never hard-code the token

python qpu_validation.py --dry --sizes 25       # classical dry run of the whole pipeline, 0 QPU time
python qpu_validation.py --pilot                # smallest instance on the QPU, then stop
python qpu_validation.py --sizes 25,30,35,40,45,50 --repeats 3 --resume          # decomposition on the QPU (Table IV, ours)
python qpu_validation.py --whole-graph --sizes 25,30,35,40,45,50 --embed-seeds 20 --phase1-timeout 600   # whole graph (Table IV)
python qpu_validation.py --decomp-embed-probe --sizes 25,30,35,40,45,50   # qubits per call / chain length of the pieces (no QPU time)
```

Use a QPU annealing solver (`Advantage_system6`); hybrid solvers would solve the
whole problem themselves and defeat the purpose. `--sizes` takes grid side
lengths `L`.

## Same-instance classical references

Energies on the seed-52 instances used for Table IV: best energy of the classical
pool (off-QPU, Tabu, `num_reads=10`) / the same conditioning step run with the
classical Tabu sub-solver instead of the QPU (`classical_energy` in the JSON files) /
QPU-conditioned result (mean over repeats) / whole-graph anneal.

| vars | pool best | classical conditioning | QPU conditioning | whole-graph QPU |
|---|---|---|---|---|
| 625 | -32040.7 | -32161.1 | -32147.5 | -31313.8 |
| 900 | -45394.5 | -45822.9 | -45681.8 | -43736.4 |
| 1225 | -61119.3 | -61929.0 | -61877.5 | -58969.4 |
| 1600 | -80766.7 | -81965.5 | -81853.3 | -77516.1 |
| 2025 | -103830.5 | -105711.4 | -105548.0 | -100824.9 |
| 2500 | -131283.4 | -133139.1 | -132818.7 | no embedding found |

## Size-limited hybrid baselines under the same QPU budget

`qpu_hybrid_baseline.py` gives two budgeted baselines exactly the resources of the
decomposition run: the same classical pool (identical seeds, hence the same best
pooled solution as starting point) and the same number of QPU calls of at most
`B` variables with the same `num_reads`.

| Baseline | Use of the QPU calls |
|---|---|
| `lns` | random-block local search from the pool best; a block is re-solved on the QPU with the rest clamped and accepted if the energy improves |
| `qbsolv` | qbsolv-style impact-ordered blocks from the pool best, with perturbation when a full pass stalls |

`qpu_multi_instance.py` repeats the 2500-variable comparison (decomposition
against `qbsolv`, and `lns` on seed 52) on four further instances (seeds 53–56,
one run each) under a hard cap on the total QPU access time, kept in a persistent
ledger across invocations.

| File | Contents |
|---|---|
| `qpu_hybrid_baseline.py`, `qpu_hybrid.json` | Hybrid baselines on the seed-52 instances. |
| `qpu_multi_instance.py`, `qpu_multi.json` | Decomposition and baselines on seeds 53–56 at 2500 variables, and `lns` on seed 52. |

```bash
python qpu_hybrid_baseline.py --dry                 # classical stand-in for the QPU, 0 QPU time: validates call counts
python qpu_hybrid_baseline.py --max-seconds 95      # real run with a hard stop
python qpu_multi_instance.py --validate             # 0 QPU time: reproduces the seed-52 decomposition
python qpu_multi_instance.py --dry                  # 0 QPU time: exact call counts per instance
python qpu_multi_instance.py --cap-seconds 140      # real run
```

In the JSON files `energy_start_pool` is the best pooled solution, `energy_final`
the result after the QPU calls, and `classical_conditioning` the decomposition's
conditioning step run with the classical Tabu sub-solver on the same instance.
