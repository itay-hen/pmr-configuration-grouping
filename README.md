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

## Optional v37 proposals

Use the [UPMR general source at 516ad80](https://github.com/itay-hen/upmr-qmc/tree/516ad8072888e6a75753be344e20125e0c0623ae/general) from [UPMR PR 1](https://github.com/itay-hen/upmr-qmc/pull/1). Set UPMR_GENERAL to that directory's absolute path. The standard build stays independent of it.

The engine supplies word proposals including separated pairs, subcycles, re-rooting, reversal, exchange, group refresh, worms and open rotation. It also offers the timed and no-times blocks, exchange clusters, bridges, split/join, Euler tours and composite edits where applicable. These are proposals from an auxiliary law, with a correction to the local target. Keep native updates for connectivity. The small-system tests do not measure speedup.

Compile the host with -DPMR_V37 and add the UPMR include directory. Build the auxiliary object separately without host macros and link it into the final executable.

    c++ -O2 -std=c++17 -c "$UPMR_GENERAL/closed_proposal.cpp" -o v37.o

In supplement/chain_mc.cpp, one pair of ungrouped spin probes is selected per sweep. Reconstruct the joint ordered word at fixed block histories, propose on the two probes, and assign sorted uniform event times. Their factorial density cancels the auxiliary word factorial. The physical ratio retains the action change and (beta0 h) to the change in order. Rejected candidates leave both cache columns unchanged. Existing support limits are retained. Grouped block histories and the separate stochastic series expansion have their own update laws.

    python3 supplement/v37_ed.py "$UPMR_GENERAL"

The test checks a two-probe conditional at fixed exterior fields against ED and exercises the full-chain cache assertions. The ED comparison covers the conditional two-probe subsystem.
