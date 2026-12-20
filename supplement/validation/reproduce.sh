#!/usr/bin/env bash
# Run on a working copy. Default rechecks the evidence using stored replica means.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ ${1:-check} == full ]]; then
  python3 extend.py --run > extra.txt
  bash run_fermions.sh
  bash closeout.sh
  bash square.sh
  c++ -O3 -std=c++17 fixed.cpp -o fixed
  for n in 2 4 16 32; do ./fixed "$n" > "fixed$n.txt"; done
fi
python3 arms.py
python3 extend.py
python3 transverse.py
python3 pairs.py
python3 dimers.py
python3 certificate.py
python3 prefix.py
python3 prefix.py --rotate
python3 paths.py
python3 paths.py --rotate
python3 replay.py
python3 reference.py
python3 parity.py
python3 bondtrace.py
python3 orthants.py
python3 three.py
python3 square_setup.py
python3 square_report.py
