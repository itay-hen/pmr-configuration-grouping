#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
python3 square_setup.py >square_control.txt
g++ -O3 -std=c++17 square.cpp -o square
pids=()
for pair in "2 2000" "3 2000" "4 600" "8 300" "16 150"; do
  set -- $pair
  ./square "$1" "$2" >"square$1.txt" & pids+=($!)
done
for p in "${pids[@]}";do wait "$p";done
python3 square_report.py > square_results.txt
