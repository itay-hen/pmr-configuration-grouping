# Average sign on tori of up to 72 sites

Program and data for the section "Dependence on the volume" of Paper VI (v7). Spinless t-V model on the honeycomb lattice, V/t = 2, filling 1/3.

- `tori.cpp`: directed-worm stochastic series expansion for the unsigned reference, with exact tile contraction of each sampled record. Build: `clang++ -std=c++17 -O3 tori.cpp -o tori`.
- `run.py`: production driver with all seeds (writes to `out/`).
- `data/tiles_beta.txt`: the production data. Columns: chain, then block means of Y, |Y|, fraction Y<0, matching letters, letters, and sweeps per measurement. Eight chains of 20 blocks of 300 records.
- `analyze.py`: averages, errors and decay per site; output in `results.txt`. The columns s0, Dm/D0 and sm are the raw average sign, the relative denominator and the grouped average sign.
- `exact.py`, `geometry.py`, `validate.py`: comparison with full diagonalization at low filling.
- `validation.txt`: the comparisons quoted in Appendix F of the paper.
