# Exact configuration grouping in quantum Monte Carlo: code and data

This repository contains the programs, numerical data and verification logs that accompany the series of papers *Exact configuration grouping in quantum Monte Carlo* by Amir Kalev and Itay Hen:

| Paper | Title |
|---|---|
| I | Sign curing beyond shallow circuits |
| II | Hidden-spin grouping beyond sign-free product bases |
| III | When orbital sums cure fermionic exchange signs |
| IV | Discovering positive classes of closed quantum walks |
| V | Sampling positive histories with signed transfer matrices |
| VI | Exponential gain and residual signs in the honeycomb fermion model |

The manuscripts are not part of this repository. The paths that the papers cite (for example `supplement/validation/three.py`) are relative to the repository root.

## Layout

- `pmr_grouping_reproduce.py`: the spin-model records of Paper II, which the source of Paper II also embeds.
- `certify_lattice_sign.py`: the exact-integer certificate for the lattice sign bound of Paper II. It requires only the Python standard library.
- `supplement/`: the samplers, exact checks, data and logs for Papers I–V.
- `supplement/validation/`: the validation suite.
- `supplement/audit/`: the compass sampler and its spectral and interval checks.
- `supplement/sources/`: the solvers and finite tests, grouped by topic.
- `supplement/honeycomb/`: everything for Paper VI. Its own `README.md` gives the protocol.

## Requirements

- Python 3.11 or newer, with NumPy, SciPy, SymPy, mpmath and Matplotlib.
- Bash and GNU C++17 with OpenMP.

Keep assertions enabled, and set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. Reproduction overwrites derived files, so work in a separate copy.

## Reproduction

Validation suite:

```sh
sha256sum -c SHA256SUMS
bash supplement/validation/reproduce.sh
(cd supplement/honeycomb && python3 analyze.py run2*.txt && python3 analyze.py run3*.txt)
```

The validation command does the following:
- checks the proofs at finite size;
- regenerates both prefix tables;
- replays the rotated two-unit run;
- recomputes small thermal controls;
- analyzes the archived simulation data.

The two honeycomb commands reanalyze the archived samples. For a full rerun of the simulations, which overwrites the data and takes considerably longer, use the following commands:

```sh
bash supplement/validation/reproduce.sh full
bash supplement/honeycomb/reproduce.sh
```

The study designs and seeds are listed in `supplement/validation/PLAN.txt`. The other runs in `supplement/validation/` are produced as follows:
- `closeout.sh` regenerates the independent probes and the three-unit fermion data;
- `three.py` compares both with their controls;
- `parity.py` and `bondtrace.py` contain the parity and word checks;
- `orthants.py` contains the forest test;
- `square.sh` runs only the parity-lattice experiment.

Analytic bounds and chain simulations of Papers I and II:

```sh
python3 supplement/interval_sign.py
python3 supplement/trace_bounds.py --full
python3 supplement/analyze_chain.py
python3 supplement/comparison.py
python3 supplement/unrestricted.py
python3 supplement/product_gauge.py
```

The file `supplement/chains.npz` holds every retained sweep. To regenerate the chains and probes, use the following commands:

```sh
bash supplement/run_chain.sh
python3 supplement/analyze_chain.py > supplement/chain_results.txt
bash supplement/run_probe.sh > supplement/probe_results.txt
python3 supplement/comparison.py > supplement/comparison.txt
```

Compass sampler and its checks (Papers IV and V):

```sh
cd supplement/audit
python3 checks.py
python3 adversarial.py
python3 benchmark.py
c++ -O3 -std=c++17 compass.cpp -o compass
./compass > replicas.txt
```

Further examples and checks:

```sh
c++ -O3 -std=c++17 supplement/block_mc.cpp -o block_mc && ./block_mc
python3 supplement/experiments.py
python3 supplement/exact_cure.py
python3 supplement/triangle.py
python3 supplement/rotation.py
(cd supplement/sources/discovery && python3 models.py)
(cd supplement/sources/efficient && python3 demo.py && python3 sample.py)
python3 pmr_grouping_reproduce.py > my_records.json
python3 certify_lattice_sign.py
python3 supplement/stress.py
bash supplement/rerun.sh
```

The reference outputs share the stems of the scripts and have the extension `.txt`. Each script sets its random seeds internally. Random variates, timings and the outcome of local optimization can vary between compilers, standard libraries and processors.

## Integrity

`SHA256SUMS` covers every distributed file except itself.

## License

The code is released under the MIT License (see `LICENSE`).

## Optional native v37 spin updates

Set UPMR_GENERAL to the absolute path of [upmr-qmc/general at 6d869d9](https://github.com/itay-hen/upmr-qmc/tree/6d869d9e96a62937ef8e0679addfbe8b5e99cd71/general) from [upmr-qmc PR 1](https://github.com/itay-hen/upmr-qmc/pull/1). The default build is independent of this checkout. The [shared spin-½ API](https://github.com/itay-hen/upmr-qmc/blob/6d869d9e96a62937ef8e0679addfbe8b5e99cd71/general/SPIN_HALF.md) evaluates the physical PMR modulus at the requested β with packed XOR flips and parity masks. It supports local and subcycle moves, both re-rooting laws, reversal, exchange, relation refresh, worm and rotation, both block samplers, clusters, bridges, split/join, composite edits and Euler tours.

Compile closed_proposal.cpp as a separate C++17 translation unit. Add -DPMR_V37 and the include path to the host, then link v37.o. No network access is needed at run time.

    c++ -O3 -std=c++17 -c "$UPMR_GENERAL/closed_proposal.cpp" -o v37.o

The default host draw uses the mixture. To choose a particular kernel compile the host C++ code with e.g. -DPMR_SPIN_MOVE=timed, -DPMR_SPIN_MOVE=confluent or -DPMR_SPIN_MOVE=supported_worm. Missing supports and open endpoints give self-loops. Keep the ordinary updates for connectivity. A different host measure requires the full target ratio and the reverse proposal correction from the engine. The tests below exercise small models. Measure the slow observable separately before choosing a production schedule.

In supplement/chain_mc.cpp, a pair of ungrouped probe spins is selected at fixed surrounding block histories. The engine uses the physical flip rate and β, then draws conditional times. Only the change in the exterior action remains in the Metropolis test. Rejection leaves both cache columns intact. The path storage bound is unchanged. Grouped block histories and stochastic series expansion retain their own updates.

    python3 supplement/v37_ed.py "$UPMR_GENERAL"

This compares the two-probe conditional at fixed exterior fields with ED and exercises full-chain cache assertions.
