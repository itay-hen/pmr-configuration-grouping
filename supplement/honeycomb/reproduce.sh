#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}
python3 make.py
python3 certificate.py >certificate.txt
python3 witness.py >witness.txt
python3 local.py >local.txt
g++ -std=c++17 -O3 -march=native -fopenmp bridge.cpp -o bridge
g++ -std=c++17 -O3 -fopenmp cross.cpp -o cross
for v in 1 2 3;do
    ./bridge 2 "$v" 256 >"run2$v.txt"
    ./bridge 3 "$v" 40 >"run3$v.txt"
done
python3 analyze.py run2*.txt >small.txt
python3 analyze.py run3*.txt >diagnostics.txt
python3 verify.py >verify.txt
python3 fig.py

